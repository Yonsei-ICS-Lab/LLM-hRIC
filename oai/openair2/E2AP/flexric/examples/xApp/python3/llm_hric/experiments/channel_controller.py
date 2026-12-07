import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import threading
import time

from ..schema import connect_db, init_schema


LOG = logging.getLogger("llm_hric.channel_controller")


def now_ms() -> int:
    return int(time.time() * 1000)


def _telnet_command(command: str, host: str = "127.0.0.1", port: int = 9090) -> str:
    chunks = []
    with socket.create_connection((host, int(port)), timeout=3) as sock:
        sock.settimeout(0.3)
        for payload in (b"\n", command.encode("utf-8") + b"\n"):
            sock.sendall(payload)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    break
                if not data:
                    break
                chunks.append(data)
    return b"".join(chunks).decode("utf-8", errors="replace")


class ChannelController:
    TRANSITIONS = {
        "good": (("good", 0.70), ("medium", 0.25), ("poor", 0.05)),
        "medium": (("good", 0.20), ("medium", 0.60), ("poor", 0.20)),
        "poor": (("good", 0.05), ("medium", 0.30), ("poor", 0.65)),
    }

    def __init__(self, cfg: dict, command_runner=None):
        self.cfg = cfg
        self.settings = cfg.get("rfsim_channel", {})
        self.python = str(self.settings.get("netns_python", sys.executable))
        self.pythonpath = str(Path(__file__).resolve().parents[2])
        self.command_runner = command_runner or subprocess.run
        self.model_ids: dict[str, int] = {}
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def send(self, ue: dict, command: str) -> str:
        result = self.command_runner(
            [
                "sudo", "-n", "ip", "netns", "exec", str(ue["netns"]),
                "env", f"PYTHONPATH={self.pythonpath}", self.python,
                "-m", "llm_hric.experiments.channel_controller",
                "--netns-client", "--command", command,
                "--port", str(int(self.settings.get("telnet_port", 9090))),
            ],
            text=True, capture_output=True, timeout=10, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"channel command failed for {ue['ue_id']}: {result.stderr.strip()}")
        output = result.stdout
        if re.search(r"(?:unknown command|command not found|invalid parameter|failed|error)", output, re.IGNORECASE):
            raise RuntimeError(f"channel command was rejected for {ue['ue_id']}: {output.strip()}")
        return output

    @staticmethod
    def parse_model_id(output: str, model_name: str) -> int:
        match = re.search(rf"model\s+(\d+)\s+{re.escape(model_name)}\s+type", output)
        if not match:
            raise RuntimeError(f"channel model {model_name} not found in telnet output")
        return int(match.group(1))

    def discover(self, ue: dict) -> int:
        output = self.send(ue, "channelmod show current")
        model_name = str(self.settings.get("model_name", "rfsimu_channel_enB0"))
        model_id = self.parse_model_id(output, model_name)
        self.model_ids[str(ue["ue_id"])] = model_id
        return model_id

    def apply(self, ue: dict, state: str, level: dict) -> str:
        model_id = self.model_ids.get(str(ue["ue_id"]))
        if model_id is None:
            model_id = self.discover(ue)
        responses = []
        if level.get("path_loss_db") is not None:
            responses.append(self.send(ue, f"channelmod modify {model_id} ploss {float(level['path_loss_db'])}"))
        if level.get("noise_power_db") is not None:
            responses.append(self.send(ue, f"channelmod modify {model_id} noise_power_dB {float(level['noise_power_db'])}"))
        LOG.info("channel ue=%s state=%s noise=%s pathloss=%s", ue["ue_id"], state, level.get("noise_power_db"), level.get("path_loss_db"))
        return "\n".join(responses)

    def _window_metrics(self, start_ms: int) -> dict[str, dict]:
        metrics = {}
        with connect_db(self.cfg["db_path"]) as conn:
            init_schema(conn)
            for ue in self.cfg.get("ue_catalog", []):
                ue_id = str(ue["ue_id"])
                th = conn.execute(
                    "SELECT AVG(dl_th_mbps) FROM ue_slice_throughput WHERE ue_id=? AND ts_ms>=?",
                    (ue_id, int(start_ms)),
                ).fetchone()[0]
                bler = conn.execute(
                    "SELECT AVG(dl_bler) FROM mac_ue_stats_raw WHERE ue_id=? AND ts_ms>=?",
                    (ue_id, int(start_ms)),
                ).fetchone()[0]
                metrics[ue_id] = {"dl_th_mbps": float(th or 0), "bler": float(bler or 0)}
        return metrics

    def calibrate(self) -> dict:
        candidates = [float(value) for value in self.settings.get("noise_candidates_db", [-35, -30, -25, -20, -15])]
        sample_s = float(self.settings.get("calibration_sample_s", 10))
        samples: dict[float, dict] = {}
        ues = self.cfg.get("ue_catalog", [])
        for noise in candidates:
            for ue in ues:
                self.apply(ue, "calibration", {"noise_power_db": noise, "path_loss_db": 0})
            start = now_ms()
            time.sleep(sample_s)
            samples[noise] = self._window_metrics(start)
        profile = {"model": self.settings.get("model", "TDL_A"), "candidates": samples, "ues": {}}
        targets = {
            "good": (0.80, 1.01, 0.00, 0.02),
            "medium": (0.55, 0.80, 0.02, 0.08),
            "poor": (0.30, 0.55, 0.08, 0.20),
        }
        for ue in ues:
            ue_id = str(ue["ue_id"])
            baseline = max(samples[value][ue_id]["dl_th_mbps"] for value in candidates)
            if baseline <= 0:
                raise RuntimeError(f"channel calibration has zero baseline throughput for {ue_id}")
            profile["ues"][ue_id] = {}
            for state, (min_ratio, max_ratio, min_bler, max_bler) in targets.items():
                matches = []
                for noise in candidates:
                    metric = samples[noise][ue_id]
                    ratio = metric["dl_th_mbps"] / baseline
                    if min_ratio <= ratio <= max_ratio and min_bler <= metric["bler"] <= max_bler:
                        matches.append((abs(ratio - (min_ratio + max_ratio) / 2), noise, metric))
                if not matches:
                    raise RuntimeError(f"no {state} channel level found for {ue_id}")
                _, noise, metric = min(matches)
                profile["ues"][ue_id][state] = {
                    "noise_power_db": noise,
                    "path_loss_db": 0,
                    "measured_dl_th_mbps": metric["dl_th_mbps"],
                    "measured_bler": metric["bler"],
                }
        return profile

    @staticmethod
    def _draw_state(rng: random.Random, current: str) -> str:
        point = rng.random()
        cumulative = 0.0
        for state, probability in ChannelController.TRANSITIONS[current]:
            cumulative += probability
            if point <= cumulative:
                return state
        return current

    def generate_trace(self, seed: int, phase: str, duration_s: int, profile: dict) -> dict:
        rng = random.Random(f"{seed}:{phase}:dynamic-channel-v1")
        period_s = int(self.settings.get("event_period_s", 5))
        ues = self.cfg.get("ue_catalog", [])
        states = {str(ue["ue_id"]): "medium" for ue in ues}
        events = []
        for event_index, offset_s in enumerate(range(0, int(duration_s), period_s)):
            for _ in range(100):
                candidate = {ue_id: self._draw_state(rng, state) for ue_id, state in states.items()}
                poor = sum(state == "poor" for state in candidate.values())
                slice_ok = True
                for sd in ("0xffffff", "0x123456"):
                    members = [str(ue["ue_id"]) for ue in ues if str(ue["sd"]).lower() == sd]
                    slice_ok &= any(candidate[ue_id] != "poor" for ue_id in members)
                if poor <= 2 and slice_ok:
                    states = candidate
                    break
            for ue in ues:
                ue_id = str(ue["ue_id"])
                state = states[ue_id]
                events.append({
                    "event_index": event_index, "offset_s": offset_s,
                    "ue_id": ue_id, "netns": ue["netns"], "state": state,
                    "level": profile["ues"][ue_id][state],
                })
        encoded = json.dumps(events, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"seed": seed, "phase": phase, "period_s": period_s, "events": events, "sha256": hashlib.sha256(encoded).hexdigest()}

    def _record_event(self, run_id: str, phase: str, trace_hash: str, event: dict, planned_ts: int, applied_ts: int | None, success: bool, response: str) -> None:
        level = event["level"]
        with connect_db(self.cfg["db_path"]) as conn:
            init_schema(conn)
            conn.execute(
                """INSERT INTO channel_events(
                     run_id,trace_hash,phase,event_index,planned_ts_ms,applied_ts_ms,
                     ue_id,netns,model_name,channel_state,noise_power_db,path_loss_db,
                     command_success,response_text)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (run_id, trace_hash, phase, event["event_index"], planned_ts, applied_ts,
                 event["ue_id"], event["netns"], self.settings.get("model_name", "rfsimu_channel_enB0"),
                 event["state"], level.get("noise_power_db"), level.get("path_loss_db"), int(success), response),
            )
            conn.commit()

    def start_trace(self, trace: dict, run_id: str) -> None:
        self.stop_trace()
        self.stop_event.clear()

        def run():
            start_mono = time.monotonic()
            start_wall = now_ms()
            grouped: dict[int, list[dict]] = {}
            for event in trace["events"]:
                grouped.setdefault(int(event["event_index"]), []).append(event)
            for event_index in sorted(grouped):
                events = grouped[event_index]
                offset_s = float(events[0]["offset_s"])
                if self.stop_event.wait(max(0.0, start_mono + offset_s - time.monotonic())):
                    return
                for event in events:
                    ue = next(item for item in self.cfg["ue_catalog"] if item["ue_id"] == event["ue_id"])
                    planned = start_wall + int(offset_s * 1000)
                    try:
                        response = self.apply(ue, event["state"], event["level"])
                        self._record_event(run_id, trace["phase"], trace["sha256"], event, planned, now_ms(), True, response)
                    except Exception as exc:
                        self._record_event(run_id, trace["phase"], trace["sha256"], event, planned, None, False, str(exc))
                        LOG.exception("channel event failed ue=%s", event["ue_id"])

        self.thread = threading.Thread(target=run, name=f"channel-trace-{trace['phase']}", daemon=True)
        self.thread.start()

    def stop_trace(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.thread = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--netns-client", action="store_true")
    parser.add_argument("--command")
    parser.add_argument("--port", type=int, default=9090)
    args = parser.parse_args()
    if args.netns_client:
        if not args.command:
            raise SystemExit("--command is required")
        print(_telnet_command(args.command, port=args.port))
        return
    raise SystemExit("channel_controller is normally started by experiment_runner")


if __name__ == "__main__":
    main()
