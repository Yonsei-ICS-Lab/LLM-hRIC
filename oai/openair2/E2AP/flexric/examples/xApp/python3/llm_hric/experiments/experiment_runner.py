import argparse
import copy
import importlib.metadata
import json
import os
import math
from pathlib import Path
import random
import shutil
import sqlite3
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import torch

from ..a1_policy_server import put_intent
from ..async_ddpg import ActorSnapshotWatcher, async_training_enabled, insert_replay_transition, set_runtime_state
from ..config import apply_llm_backend, load_config, normalize_sd, redact_secrets
from ..ddpg_rc_agent import (
    ARMS,
    DDPGAgent,
    _training_context_for,
    reward_components,
    run_controller,
    state_vector,
)
from ..policy import now_ms
from ..ric_sm_db_writer import load_rnti_slice_map
from ..schema import connect_db, init_schema
from .channel_controller import ChannelController
from .traffic_controller import TrafficController
from .dynamics_report import export_dynamics


LLM_HRIC_DIR = Path(__file__).resolve().parents[1]
STACK_SCRIPT = LLM_HRIC_DIR / "run_e2e_rfsim.sh"
STACK_PID_DIR = Path("/tmp/llm_hric/e2e_rfsim/pids")


def _command_ok(command: list[str]) -> bool:
    return subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def preflight(cfg: dict, require_gpu: bool = True) -> list[str]:
    errors = []
    if len(cfg.get("ue_catalog", [])) != 5:
        errors.append("ue_catalog must contain exactly five UEs")
    identities = {(ue["ue_id"], normalize_sd(ue["sd"])) for ue in cfg.get("ue_catalog", [])}
    if len(identities) != 5:
        errors.append("UE IDs and slice mappings must be unique")
    for ue in cfg.get("ue_catalog", []):
        if not _command_ok(["sudo", "-n", "ip", "netns", "exec", ue["netns"], "ip", "addr", "show", "oaitun_ue1"]):
            errors.append(f"{ue['netns']} has no oaitun_ue1")
    if cfg.get("rfsim_channel", {}).get("enabled"):
        try:
            channel = ChannelController(cfg)
            for ue in cfg.get("ue_catalog", []):
                channel.discover(ue)
        except Exception as exc:
            errors.append(f"RFSimulator channel telnet is unavailable: {exc}")
    if not Path(cfg["control"].get("actuator_socket", "")).exists():
        errors.append("persistent RC actuator socket is missing")
    try:
        with socket.create_connection((cfg.get("a1", {}).get("host", "127.0.0.1"), int(cfg.get("a1", {}).get("port", 8088))), timeout=1):
            pass
    except OSError:
        errors.append("A1-like HTTP server is unavailable")
    if require_gpu and not _command_ok(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]):
        errors.append("NVIDIA driver/GPU is unavailable")
    for package in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"Python package {package} is missing")
    if require_gpu:
        try:
            import torch
            if not torch.cuda.is_available():
                errors.append("PyTorch in the selected Python environment cannot access CUDA")
        except Exception as exc:
            errors.append(f"PyTorch CUDA check failed: {exc}")
    model_dir = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it"
    if require_gpu and not model_dir.exists():
        errors.append("local Gemma E2B snapshot is missing")
    db = Path(cfg["db_path"])
    if not db.exists():
        errors.append(f"monitor DB does not exist: {db}")
    else:
        with connect_db(str(db)) as conn:
            init_schema(conn)
            rows = conn.execute("SELECT COUNT(DISTINCT ue_id), MAX(ts_ms) FROM ue_slice_throughput WHERE ue_id != 'slice-total'").fetchone()
            if int(rows[0] or 0) != 5:
                errors.append(f"monitor DB contains {int(rows[0] or 0)} mapped UEs, expected 5")
            if int(rows[1] or 0) < now_ms() - 5000:
                errors.append("monitor summary is stale")
            mac_ts = conn.execute("SELECT MAX(ts_ms) FROM mac_ue_stats_raw").fetchone()[0]
            if int(mac_ts or 0) < now_ms() - 5000:
                errors.append("MAC raw monitor data is stale")
            expected_mapping = {
                (mapping.rnti, mapping.ue_id, mapping.sd)
                for mapping in load_rnti_slice_map(cfg).values()
            }
            observed_mapping = {
                (str(row["rnti"]), str(row["ue_id"]), normalize_sd(row["sd"]))
                for row in conn.execute(
                    """SELECT DISTINCT rnti,ue_id,sd FROM mac_ue_stats_raw
                       WHERE ue_id IS NOT NULL AND ts_ms >= ?""",
                    (now_ms() - 5000,),
                )
            }
            if len(expected_mapping) != 5 or observed_mapping != expected_mapping:
                errors.append(
                    f"runtime RNTI/UE/slice mapping mismatch: expected={sorted(expected_mapping)} "
                    f"observed={sorted(observed_mapping)}"
                )
            kpm_ts = conn.execute("SELECT MAX(ts_ms) FROM kpm_measurements_raw").fetchone()[0]
            if int(kpm_ts or 0) < now_ms() - 15000:
                errors.append("E2SM-KPM raw monitor data is stale")
    return errors


def runtime_health_errors(
    cfg: dict,
    traffic: TrafficController | None = None,
    expected_intent: str | None = None,
) -> list[str]:
    errors = []
    # UE lifecycle is part of the environment, not an infrastructure failure.
    # Keep only components required to observe and actuate the RAN as fatal.
    for name in ("gnb", "rc_slice_actuator"):
        path = STACK_PID_DIR / f"{name}.pid"
        try:
            pid = int(path.read_text().strip())
            os.kill(pid, 0)
        except PermissionError:
            # Root-owned softmodems are alive but not signalable by the runner.
            pass
        except (OSError, ValueError):
            errors.append(f"{name} process is not running")
    if not Path(cfg["control"].get("actuator_socket", "")).exists():
        errors.append("persistent RC actuator socket disappeared")
    try:
        with connect_db(cfg["db_path"]) as conn:
            latest = {
                "network_state": conn.execute("SELECT MAX(ts_ms) FROM network_state").fetchone()[0],
                "MAC raw": conn.execute("SELECT MAX(ts_ms) FROM mac_ue_stats_raw").fetchone()[0],
                "KPM raw": conn.execute("SELECT MAX(ts_ms) FROM kpm_measurements_raw").fetchone()[0],
            }
            if expected_intent is not None:
                row = conn.execute(
                    "SELECT intent FROM intent_inputs WHERE active=1 ORDER BY ts_ms DESC LIMIT 1"
                ).fetchone()
                active_intent = str(row["intent"]) if row else None
                if active_intent != expected_intent:
                    errors.append("active intent changed outside the experiment protocol")
        current = now_ms()
        limits = {"network_state": 5000, "MAC raw": 5000, "KPM raw": 15000}
        for source, timestamp in latest.items():
            if int(timestamp or 0) < current - limits[source]:
                errors.append(f"{source} is stale")
    except sqlite3.Error as exc:
        errors.append(f"monitor DB health query failed: {exc}")
    return errors


class RuntimeWatchdog:
    def __init__(
        self,
        cfg: dict,
        traffic: TrafficController,
        interval_s: float = 2.0,
        expected_intent: str | None = None,
    ):
        self.cfg = cfg
        self.traffic = traffic
        self.interval_s = interval_s
        self.last_check = 0.0
        self.last_sudo_refresh = 0.0
        self.expected_intent = expected_intent
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.failure: Exception | None = None
        self.thread: threading.Thread | None = None
        self.last_active_ues: tuple[str, ...] | None = None

    def set_expected_intent(self, intent: str | None) -> None:
        with self.lock:
            self.expected_intent = intent

    def _perform_check(self) -> None:
        current = time.monotonic()
        if current - self.last_sudo_refresh >= 60.0:
            # Refresh the cached credential; with NOPASSWD rules next to a password rule, sudo's default
            # verifypw=all refuses "-v" without a password although every command runs without one,
            # so fall back to checking that sudo still works non-interactively.
            if not _command_ok(["sudo", "-n", "-v"]) and not _command_ok(["sudo", "-n", "true"]):
                raise RuntimeError("runtime watchdog failed: sudo is no longer usable without a password")
            self.last_sudo_refresh = current
        with self.lock:
            expected_intent = self.expected_intent
        errors = runtime_health_errors(self.cfg, self.traffic, expected_intent)
        if errors:
            raise RuntimeError("runtime watchdog failed: " + "; ".join(errors))
        active = []
        for index in range(1, len(self.cfg.get("ue_catalog", [])) + 1):
            path = STACK_PID_DIR / f"nrUE{index}.pid"
            try:
                pid = int(path.read_text().strip())
                os.kill(pid, 0)
                active.append(f"ue{index}")
            except PermissionError:
                active.append(f"ue{index}")
            except (OSError, ValueError):
                pass
        topology = tuple(active)
        if self.last_active_ues is not None and topology != self.last_active_ues:
            print(
                f"UE topology changed: active={list(topology)} previous={list(self.last_active_ues)}; "
                "continuing RIC control with current slice state",
                flush=True,
            )
        self.last_active_ues = topology

    def _run(self) -> None:
        while not self.stop_event.wait(self.interval_s):
            try:
                self._perform_check()
            except Exception as exc:
                self.failure = exc
                self.stop_event.set()
                return

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="llm-hric-watchdog", daemon=True)
        self.thread.start()

    def check(self, force: bool = False) -> None:
        if force:
            self._perform_check()
            return
        if self.failure is not None:
            raise self.failure

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(2.0, self.interval_s + 1.0))


def restart_stack(clean_db: bool = True, dynamic_channel: bool = False) -> None:
    env = os.environ.copy()
    env.update(
        {
            "UE_MODE": "multi", "UE_COUNT": "5", "START_LLM_HRIC": "1", "START_DDPG": "0",
            "START_GUIDANCE": "1", "START_KPM_MONITOR": "1", "START_GRAFANA": env.get("START_GRAFANA", "0"),
            "LLM_HRIC_PYTHON": sys.executable,
            "RFSIM_DYNAMIC_CHANNEL": "1" if dynamic_channel else "0",
        }
    )
    # Formal runs must not inherit an unmanaged softmodem/RIC left behind by a
    # stale PID file. The launcher cleanup path also removes those processes.
    subprocess.run([str(STACK_SCRIPT), "cleanup"], cwd=LLM_HRIC_DIR, env=env, check=True)
    if clean_db:
        for suffix in ("", "-wal", "-shm"):
            Path(f"/tmp/llm_hric/llm_hric.sqlite3{suffix}").unlink(missing_ok=True)
        Path("/tmp/llm_hric/rc_slice_ctrl.sock").unlink(missing_ok=True)
    subprocess.run([str(STACK_SCRIPT), "start"], cwd=LLM_HRIC_DIR, env=env, check=True)


def wait_for_preflight(cfg: dict, timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    errors = []
    while time.monotonic() < deadline:
        errors = preflight(cfg, require_gpu=True)
        if not errors:
            return
        time.sleep(3)
    raise RuntimeError("stack did not pass preflight:\n- " + "\n- ".join(errors))


def _set_intent(cfg: dict, intent: str, policy_constraints: dict | None = None) -> int:
    scope = {"slices": cfg["slice_catalog"]}
    if policy_constraints:
        scope["policy_constraints"] = policy_constraints
    payload = {"intent": intent, "scope": scope, "valid_for_ms": cfg["period_ms"]["llm"]}
    if cfg.get("a1", {}).get("transport") == "http":
        host = cfg["a1"].get("host", "127.0.0.1")
        port = int(cfg["a1"].get("port", 8088))
        request = urllib.request.Request(
            f"http://{host}:{port}/a1-p/intents/slice-prb-intent",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))
        return int(result["version"])
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        return put_intent(conn, "slice-prb-intent", payload)


def _wait_for_guidance(cfg: dict, intent: str, timeout_s: int = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with connect_db(cfg["db_path"]) as conn:
            row = conn.execute("SELECT intent FROM a1_policy_summary WHERE active = 1 ORDER BY ts_ms DESC LIMIT 1").fetchone()
        if row and row[0] == intent:
            return
        time.sleep(1)
    raise TimeoutError("LLM guidance did not update for the active intent")


def _switch_intent_while_controlling(
    cfg: dict,
    agent: DDPGAgent,
    arm: str,
    run_id: str,
    intent: str,
    policy: dict,
    train: bool,
    watchdog: RuntimeWatchdog,
    health_check,
) -> None:
    """Generate a new A1 policy without pausing the near-RT controller."""
    completed = threading.Event()
    errors = []

    def update_policy() -> None:
        try:
            _set_intent(cfg, intent, policy)
            _wait_for_guidance(cfg, intent)
        except Exception as exc:
            errors.append(exc)
        finally:
            completed.set()

    # intent_inputs changes before the corresponding A1 policy is ready. The
    # watchdog keeps checking every other subsystem while this expected,
    # bounded transition is in progress.
    watchdog.set_expected_intent(None)
    worker = threading.Thread(target=update_policy, name="a1-intent-switch", daemon=True)
    worker.start()
    run_controller(
        cfg,
        agent,
        arm,
        True,
        train,
        run_id,
        max_steps=None,
        phase="intent_switch",
        health_check=health_check,
        stop_event=completed,
    )
    worker.join(timeout=1)
    if errors:
        raise errors[0]
    watchdog.set_expected_intent(intent)


def _active_guidance(cfg: dict) -> dict:
    with connect_db(cfg["db_path"]) as conn:
        row = conn.execute(
            "SELECT payload_json,version FROM a1_policies WHERE active=1 ORDER BY ts_ms DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise RuntimeError("active A1 guidance is unavailable")
    payload = json.loads(row["payload_json"])
    payload["_version"] = int(row["version"])
    return payload


def _calibration(
    cfg: dict,
    agent: DDPGAgent,
    arm: str,
    run_id: str,
    steps: int,
    health_check=None,
) -> dict:
    start = now_ms()
    sweep = [25, 35, 50, 65, 75]
    base, remainder = divmod(steps, len(sweep))
    for index, ratio in enumerate(sweep):
        cfg.setdefault("experiment", {})["fixed_slice_a_ratio"] = ratio
        run_controller(
            cfg, agent, arm, True, False, run_id,
            base + int(index < remainder),
            phase="calibration", health_check=health_check,
        )
    cfg.get("experiment", {}).pop("fixed_slice_a_ratio", None)
    with connect_db(cfg["db_path"]) as conn:
        total_rows = conn.execute("SELECT ts_ms, SUM(dl_th_mbps) FROM network_state WHERE ts_ms >= ? GROUP BY ts_ms", (start,)).fetchall()
        rows = conn.execute(
            "SELECT action_json,next_state_json FROM experiment_steps WHERE run_id=? AND phase='calibration' ORDER BY step",
            (run_id,),
        ).fetchall()
    totals = sorted(float(row[1] or 0) for row in total_rows)
    if not totals:
        raise RuntimeError("calibration produced no cell-throughput samples")
    position = (len(totals) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(totals) - 1)
    fraction = position - low
    capacity = totals[low] * (1.0 - fraction) + totals[high] * fraction
    samples = {ratio: {"1:ffffff": [], "1:123456": []} for ratio in sweep}
    for row in rows:
        action = json.loads(row[0])["fused_action"]
        ratio = min(sweep, key=lambda item: abs(item - int(action["prb_ratio"]["1:ffffff"])))
        state = json.loads(row[1]).get("slices", {})
        for key in samples[ratio]:
            samples[ratio][key].append(float(state.get(key, {}).get("dl_th_mbps") or 0))

    def percentile(values: list[float], quantile: float) -> float:
        ordered = sorted(values)
        if not ordered:
            return 0.0
        return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * quantile)))]

    target_ratios = {"intent_1": 65, "intent_2": 35}
    protected_keys = {"intent_1": "1:123456", "intent_2": "1:ffffff"}
    priority_min_ratio = 55
    policies = {}
    for intent_key, target_ratio in target_ratios.items():
        protected_key = protected_keys[intent_key]
        protected_p10 = percentile(samples[target_ratio][protected_key], 0.10)
        floor = 0.90 * protected_p10
        if floor <= 0:
            raise RuntimeError(f"calibration produced no protected throughput for {intent_key}")
        safe_ratios = [
            ratio for ratio, item in samples.items()
            if percentile(item[protected_key], 0.10) >= floor
            and ((intent_key == "intent_1" and ratio >= priority_min_ratio)
                 or (intent_key == "intent_2" and ratio <= 100 - priority_min_ratio))
        ]
        if not safe_ratios or target_ratio not in safe_ratios:
            raise RuntimeError(
                f"calibration cannot satisfy {intent_key}: target={target_ratio}, floor={floor:.2f}, safe={safe_ratios}"
            )
        if intent_key == "intent_1":
            a_min, a_max = priority_min_ratio, max(safe_ratios)
        else:
            a_min, a_max = min(safe_ratios), 100 - priority_min_ratio
        policies[intent_key] = {
            "sla_floor_mbps": floor,
            "cell_capacity_mbps": capacity,
            "priority_min_ratio": priority_min_ratio,
            "priority_slice": next(key for key in samples[target_ratio] if key != protected_key),
            "protected_slice": protected_key,
            "preferred_ratio": {"1:ffffff": target_ratio, "1:123456": 100 - target_ratio},
            "bounds": {
                "1:ffffff": {"min_prb": a_min, "max_prb": a_max},
                "1:123456": {"min_prb": 100 - a_max, "max_prb": 100 - a_min},
            },
            "protected_p10_at_target": protected_p10,
            "safe_sweep_ratios": safe_ratios,
        }
    return {
        "profile_version": 2,
        "summary_semantics": "indication_interval_v1",
        "capacity_mbps": capacity,
        "policies": policies,
        "sweep": samples,
    }


def _phase_steps(spec: dict, phase: str, period_ms: int) -> int:
    seconds_key = {
        "calibration": "calibration_s", "training": "training_s",
        "intent1_eval": "evaluation_s", "intent2_eval": "reverse_evaluation_s",
    }[phase]
    legacy_key = {
        "calibration": "calibration_steps", "training": "training_steps",
        "intent1_eval": "evaluation_steps", "intent2_eval": "reverse_evaluation_steps",
    }[phase]
    if seconds_key in spec:
        return int(round(float(spec[seconds_key]) * 1000 / period_ms))
    return int(spec[legacy_key])


def _traffic_duration_s(spec: dict, period_ms: int) -> int:
    del period_ms
    return max(3600, int(spec.get("traffic_max_duration_s", 86400)))


def _prepare_channel_profile(controller: ChannelController, results_root: Path, seed: int) -> dict:
    path = results_root / f"seed-{seed}-channel-profile.json"
    if path.exists():
        profile = json.loads(path.read_text())
    else:
        profile = controller.calibrate()
        path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    for ue in controller.cfg.get("ue_catalog", []):
        controller.apply(ue, "medium", profile["ues"][ue["ue_id"]]["medium"])
    return profile


def _channel_trace(
    controller: ChannelController,
    results_root: Path,
    seed: int,
    phase: str,
    duration_s: int,
    profile: dict,
) -> dict:
    path = results_root / f"seed-{seed}-channel-trace-{phase}.json"
    if path.exists():
        trace = json.loads(path.read_text())
    else:
        trace = controller.generate_trace(seed, phase, duration_s, profile)
        path.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
    return trace


def round_floor(policy: dict, decimals: int = 2) -> dict:
    """Copy of a calibrated policy whose sla_floor_mbps is what the intent text states: rounded UP
    to `decimals` (never looser than calibrated), so the LLM's text and the reward/SLA floor agree."""
    out = dict(policy)
    scale = 10 ** int(decimals)
    out["sla_floor_mbps"] = math.ceil(round(float(policy["sla_floor_mbps"]) * scale, 6)) / scale
    if int(decimals) == 0:
        out["sla_floor_mbps"] = int(out["sla_floor_mbps"])
    return out


def _intent_text(template: str, policy: dict, decimals: int = 2) -> str:
    return template.format(
        floor_mbps=f"{float(policy['sla_floor_mbps']):.{int(decimals)}f}",
        priority_ratio=int(policy["priority_min_ratio"]),
    )


def _prefill_calibration_replay(
    cfg: dict,
    agent: DDPGAgent,
    arm: str,
    run_id: str,
    guidances: list[dict],
    capacity_mbps: float,
) -> None:
    if arm not in ("ddpg_only", "llm_guided_ddpg"):
        return
    async_mode = async_training_enabled(cfg)
    with connect_db(cfg["db_path"]) as conn:
        rows = conn.execute(
            """SELECT * FROM experiment_steps
               WHERE run_id=? AND phase='calibration' ORDER BY step""",
            (run_id,),
        ).fetchall()
    if not rows:
        raise RuntimeError("calibration replay prefill has no real transitions")
    agent.sla_history.clear()
    agent.consecutive_violations = 0
    agent.guided_weight = 0.0
    segment = max(1, len(rows) // 5)
    half_segment = max(1, segment // 2)
    for index, row in enumerate(rows):
        transition_valid = bool(row["transition_valid"] or 0)
        guidance_index = (index % segment) // half_segment
        guidance_index = min(guidance_index, len(guidances) - 1)
        next_index = min(((index + 1) % segment) // half_segment, len(guidances) - 1)
        guidance = guidances[guidance_index]
        next_guidance = guidances[next_index]
        state = json.loads(row["state_json"])
        next_state = json.loads(row["next_state_json"])
        action_record = json.loads(row["action_json"])
        ratios = action_record["fused_action"]["prb_ratio"]
        raw_state = state_vector(
            state, guidance, cfg["slice_catalog"], arm == "llm_guided_ddpg", capacity_mbps,
        )
        raw_next_state = state_vector(
            next_state, next_guidance, cfg["slice_catalog"], arm == "llm_guided_ddpg", capacity_mbps,
        )
        components = reward_components(
            next_state, guidance, ratios, None, cfg["slice_catalog"], capacity_mbps, cfg.get("reward"),
        )
        context = _training_context_for(cfg, agent, arm, guidance)
        next_context = _training_context_for(cfg, agent, arm, next_guidance)
        action = float(action_record["fused_action"]["executed_action"])
        done = guidance_index != next_index
        if async_mode:
            insert_replay_transition(cfg, {
                "run_id": run_id, "arm": arm, "phase": "calibration",
                "state_ts_ms": int(row["state_ts_ms"]), "action_ts_ms": int(row["action_ts_ms"]),
                "next_state_ts_ms": int(row["next_state_ts_ms"]),
                "raw_state": raw_state.tolist(), "commanded_action": action,
                "raw_reward": float(components["reward"]), "raw_next_state": raw_next_state.tolist(),
                "done": done, "context": context, "next_context": next_context,
                "policy_version": guidance_index + 1,
                "action_response_ts_ms": int(row["action_response_ts_ms"] or 0),
                "effect_coverage": float(row["effect_coverage"] or 0),
                "transition_valid": transition_valid, "provenance": next_state.get("quality", {}),
            })
        if transition_valid:
            if not async_mode:
                agent.observe_transition_stats(
                    raw_state, raw_next_state, float(components["reward"]),
                    int(row["state_ts_ms"]), int(row["next_state_ts_ms"]),
                )
            agent.valid_transitions += 1
            if not async_mode:
                agent.buffer.add(
                    raw_state, torch.tensor([action], dtype=torch.float32),
                    float(components["reward"]), raw_next_state, done,
                    low=context["low"], high=context["high"], teacher=context["teacher"],
                    execution_weight=context["execution_weight"], teacher_mask=context["teacher_mask"],
                    next_low=next_context["low"], next_high=next_context["high"],
                    next_teacher=next_context["teacher"], next_execution_weight=next_context["execution_weight"],
                    policy_version=guidance_index + 1,
                    action_response_ts_ms=int(row["action_response_ts_ms"] or 0),
                    effect_coverage=float(row["effect_coverage"] or 0),
                    provenance=next_state.get("quality", {}),
                )
            if done:
                agent.reward_scaler.reset_episode()
    if async_mode:
        return
    critic_updates = min(agent.learning_starts, len(agent.buffer))
    for _ in range(critic_updates):
        agent.train_step(guided=arm == "llm_guided_ddpg", allow_actor=False)
    for _ in range(max(0, len(agent.buffer) - agent.learning_starts)):
        agent.train_step(guided=arm == "llm_guided_ddpg", allow_actor=True)
    agent.sla_history.clear()
    agent.consecutive_violations = 0
    agent.guided_weight = 0.0
    agent.save()


def _backup_db(source: str, destination: Path) -> None:
    with sqlite3.connect(source) as src, sqlite3.connect(destination) as dst:
        # Pin a WAL read snapshot so continuous monitor writes cannot restart backup.
        src.execute("BEGIN")
        src.execute("SELECT count(*) FROM sqlite_master").fetchone()
        src.backup(dst)


def _start_async_learner(
    cfg: dict,
    run_id: str,
    arm: str,
    checkpoint: Path,
    snapshot_dir: Path,
    seed: int,
    result_dir: Path,
) -> tuple[subprocess.Popen, object]:
    effective_config = result_dir / "effective_config.json"
    # the guidance service runs with LLM_BACKEND (run_e2e_rfsim.sh); record that backend, not the base llm block
    recorded = apply_llm_backend(cfg, os.environ.get("LLM_BACKEND")) if os.environ.get("LLM_BACKEND") else cfg
    effective_config.write_text(json.dumps(redact_secrets(recorded), indent=2, sort_keys=True) + "\n")
    log_handle = (result_dir / "ddpg_async_learner.log").open("w", buffering=1)
    command = [
        sys.executable, "-u", "-m", "llm_hric.ddpg_async_learner",
        "--config", str(effective_config),
        "--run-id", run_id, "--arm", arm,
        "--checkpoint", str(checkpoint), "--snapshot-dir", str(snapshot_dir),
        "--seed", str(seed),
    ]
    process = subprocess.Popen(command, cwd=LLM_HRIC_DIR.parent, stdout=log_handle, stderr=subprocess.STDOUT)
    return process, log_handle


def _stop_async_learner(process: subprocess.Popen | None, log_handle) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if log_handle is not None:
        log_handle.close()


def _prune_actor_snapshots(snapshot_dir: Path | None) -> None:
    """Keep only the final served actor snapshot of a finished run (the one serving_actor.json
    names). Intermediate versions only matter while training; their accept/reject history stays
    in the run DB (ddpg_actor_versions)."""
    manifest = snapshot_dir / "serving_actor.json" if snapshot_dir else None
    if manifest is None or not manifest.is_file():
        return
    final = Path(json.loads(manifest.read_text()).get("snapshot_path", ""))
    for path in snapshot_dir.glob("actor-v*.pt*"):
        if path.resolve() != final.resolve():
            path.unlink(missing_ok=True)


def _learner_health_check(process: subprocess.Popen | None, base_check):
    def check():
        base_check()
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"async DDPG learner exited with code {process.returncode}")
    return check


def _wait_for_actor_snapshot(snapshot_dir: Path, process: subprocess.Popen, timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    manifest = snapshot_dir / "serving_actor.json"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"async DDPG learner exited with code {process.returncode}")
        if manifest.exists():
            return
        time.sleep(0.5)
    raise TimeoutError("async DDPG learner did not publish an Actor snapshot")


def _git_metadata() -> dict:
    repo = Path(__file__).resolve().parents[8]
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], text=True, capture_output=True, check=False
        ).stdout.strip()
    return {
        "revision": run("rev-parse", "HEAD"),
        "status": run("status", "--short"),
        "diff_stat": run("diff", "--stat"),
    }


def _environment_metadata(cfg: dict) -> dict:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    packages = {}
    for package in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.executable,
        "python_version": sys.version,
        "gpu": gpu.stdout.strip(),
        "gpu_check_rc": gpu.returncode,
        "packages": packages,
        "llm_provider": cfg.get("llm", {}).get("provider"),
        "llm_model": cfg.get("llm", {}).get("model"),
    }


def _archive_logs(result_dir: Path) -> None:
    source = Path("/tmp/llm_hric/e2e_rfsim/logs")
    destination = result_dir / "logs"
    destination.mkdir(exist_ok=True)
    if source.exists():
        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path, destination / path.name)


def _validate_run(
    cfg: dict,
    run_id: str,
    spec: dict,
    result_dir: Path,
    phases: tuple[str, ...] = ("calibration", "training", "intent1_eval", "intent2_eval"),
) -> dict:
    period_ms = int(cfg["period_ms"]["ddpg"])
    expected = {phase: _phase_steps(spec, phase, period_ms) for phase in phases}
    with connect_db(cfg["db_path"]) as conn:
        arm_row = conn.execute("SELECT arm FROM experiment_runs WHERE run_id=?", (run_id,)).fetchone()
        run_arm = str(arm_row[0]) if arm_row else ""
        counts = {
            row["phase"]: int(row["count"])
            for row in conn.execute(
                "SELECT phase,COUNT(*) count FROM experiment_steps WHERE run_id=? GROUP BY phase",
                (run_id,),
            )
        }
        total, applied = conn.execute(
            "SELECT COUNT(*),COALESCE(SUM(apply_success),0) FROM experiment_steps WHERE run_id=?",
            (run_id,),
        ).fetchone()
        valid, covered = conn.execute(
            """SELECT COALESCE(SUM(transition_valid),0),
                      COALESCE(SUM(CASE WHEN effect_coverage>=0.8 THEN 1 ELSE 0 END),0)
                 FROM experiment_steps WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        latencies = sorted(float(row[0]) for row in conn.execute(
            "SELECT control_latency_ms FROM experiment_steps WHERE run_id=? AND control_latency_ms IS NOT NULL",
            (run_id,),
        ))
        mapped = int(conn.execute(
            "SELECT COUNT(DISTINCT ue_id) FROM ue_slice_throughput WHERE ue_id!='slice-total'"
        ).fetchone()[0])
        run_window = conn.execute(
            "SELECT MIN(state_ts_ms),MAX(next_state_ts_ms) FROM experiment_steps WHERE run_id=?",
            (run_id,),
        ).fetchone()
        active_windows = conn.execute(
            """SELECT SUM(CASE WHEN active_ues=5 THEN 1 ELSE 0 END) full_windows,COUNT(*) total_windows
                 FROM (
                   SELECT ts_ms,SUM(ue_count) active_ues FROM network_state
                    WHERE ts_ms BETWEEN ? AND ? GROUP BY ts_ms
                 )""",
            (int(run_window[0] or 0), int(run_window[1] or 0)),
        ).fetchone()
        five_ue_coverage = float(active_windows[0] or 0) / max(1, int(active_windows[1] or 0))
        traffic_db = conn.execute(
            """SELECT COUNT(*) total,COALESCE(SUM(success),0) successful,
                      COUNT(DISTINCT trace_hash) traces,
                      AVG(applied_ts_ms-planned_ts_ms) mean_delay,
                      MAX(applied_ts_ms-planned_ts_ms) max_delay
                 FROM traffic_events WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        tick_rows = conn.execute(
            """SELECT tick_id,phase,jitter_ms,elapsed_periods,state_fresh,skip_reason,
                      action_issued,action_ts_ms
                 FROM controller_ticks WHERE run_id=?
                  AND phase IN ('training','intent_switch','intent1_eval','intent2_eval')
                ORDER BY tick_id""",
            (run_id,),
        ).fetchall()
        actor_versions = int(conn.execute(
            "SELECT COUNT(*) FROM ddpg_actor_versions WHERE run_id=? AND accepted=1", (run_id,)
        ).fetchone()[0])
        channel_failures = int(conn.execute(
            "SELECT COUNT(*) FROM channel_events WHERE run_id=? AND command_success=0", (run_id,)
        ).fetchone()[0])
        channel_ues = int(conn.execute(
            "SELECT COUNT(DISTINCT ue_id) FROM channel_events WHERE run_id=?", (run_id,)
        ).fetchone()[0])
        channel_total, channel_reflected = conn.execute(
            """SELECT COUNT(*),COALESCE(SUM(
                   CASE WHEN applied_ts_ms IS NOT NULL
                     AND EXISTS(
                       SELECT 1 FROM mac_ue_stats_raw m
                        WHERE m.ue_id=channel_events.ue_id
                          AND m.ts_ms BETWEEN channel_events.applied_ts_ms AND channel_events.applied_ts_ms+1000
                          AND m.dl_bler IS NOT NULL AND m.wb_cqi IS NOT NULL)
                     AND EXISTS(
                       SELECT 1 FROM ue_slice_throughput u
                        WHERE u.ue_id=channel_events.ue_id
                          AND u.ts_ms BETWEEN channel_events.applied_ts_ms AND channel_events.applied_ts_ms+1000
                          AND u.dl_th_mbps IS NOT NULL)
                   THEN 1 ELSE 0 END),0)
               FROM channel_events WHERE run_id=?""",
            (run_id,),
        ).fetchone()
    for phase, count in expected.items():
        if counts.get(phase, 0) != count:
            raise RuntimeError(f"{phase} has {counts.get(phase, 0)} transitions, expected {count}")
    success_rate = float(applied) / max(1, int(total))
    if success_rate < float(spec.get("min_apply_success_rate", 0.99)):
        raise RuntimeError(f"RC apply success rate {success_rate:.4f} is below 0.99")
    allow_ue_churn = bool(spec.get("allow_ue_churn", True))
    if not allow_ue_churn and mapped != 5:
        raise RuntimeError(f"summary contains {mapped} mapped UEs, expected 5")
    if allow_ue_churn and mapped < 1:
        raise RuntimeError("summary contains no mapped UE observations")
    coverage_rate = float(covered) / max(1, int(total))
    if coverage_rate < 0.95:
        raise RuntimeError(f"only {coverage_rate:.2%} transitions have effect_coverage >= 0.8")
    latency_p99 = latencies[min(len(latencies) - 1, int((len(latencies) - 1) * 0.99))] if latencies else float("inf")
    if latency_p99 >= 20.0:
        raise RuntimeError(f"RC control latency p99={latency_p99:.2f} ms is not below 20 ms")
    def percentile(values: list[float], quantile: float) -> float:
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * quantile))] if ordered else 0.0

    tick_jitters = [float(row["jitter_ms"]) for row in tick_rows]
    tick_p95 = percentile(tick_jitters, 0.95)
    tick_p99 = percentile(tick_jitters, 0.99)
    action_times = [int(row["action_ts_ms"]) for row in tick_rows if int(row["action_issued"])]
    fresh_action_intervals = [float(b - a) for a, b in zip(action_times, action_times[1:])]
    action_interval_p95 = percentile(fresh_action_intervals, 0.95)
    action_interval_p99 = percentile(fresh_action_intervals, 0.99)
    stale_skips = sum(
        str(row["skip_reason"] or "") in ("no_state", "stale_age", "state_not_advanced")
        for row in tick_rows
    )
    stale_skip_rate = float(stale_skips) / max(1, len(tick_rows))
    missed_tick_rate = float(sum(int(row["elapsed_periods"]) > 1 for row in tick_rows)) / max(1, len(tick_rows))
    async_run = async_training_enabled(cfg) and run_arm in ("ddpg_only", "llm_guided_ddpg")
    if async_run and not tick_rows:
        raise RuntimeError("controller tick telemetry is missing")
    max_tick_p95 = float(spec.get("max_controller_tick_jitter_p95_ms", 20))
    max_tick_p99 = float(spec.get("max_controller_tick_jitter_p99_ms", 50))
    max_action_p95 = float(spec.get("max_fresh_action_interval_p95_ms", 130))
    max_stale_rate = float(spec.get("max_stale_skip_rate", 0.05))
    if async_run and tick_p95 > max_tick_p95:
        raise RuntimeError(f"controller tick jitter p95={tick_p95:.2f} ms exceeds {max_tick_p95:.2f} ms")
    if async_run and tick_p99 > max_tick_p99:
        raise RuntimeError(f"controller tick jitter p99={tick_p99:.2f} ms exceeds {max_tick_p99:.2f} ms")
    if async_run and action_interval_p95 > max_action_p95:
        raise RuntimeError(
            f"fresh-state action interval p95={action_interval_p95:.2f} ms exceeds {max_action_p95:.2f} ms"
        )
    if async_run and stale_skip_rate > max_stale_rate:
        raise RuntimeError(f"controller stale-skip rate {stale_skip_rate:.2%} exceeds {max_stale_rate:.2%}")
    if cfg.get("rfsim_channel", {}).get("enabled"):
        if channel_failures:
            raise RuntimeError(f"dynamic channel has {channel_failures} failed telnet commands")
        if channel_ues != 5:
            raise RuntimeError(f"dynamic channel events cover {channel_ues} UEs, expected 5")
        reflection_rate = float(channel_reflected) / max(1, int(channel_total))
        if reflection_rate < 1.0:
            raise RuntimeError(
                f"only {reflection_rate:.2%} channel events have BLER/CQI/TH samples within 1 s"
            )
    else:
        reflection_rate = float("nan")
    try:
        traffic = json.loads((result_dir / "traffic_summary.json").read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"traffic summary is unavailable: {exc}") from exc
    valid_traffic = [
        ue_id for ue_id, row in traffic.get("ues", {}).items()
        if not row.get("error") and float(row.get("estimated_received_mbps", 0)) > 0
    ]
    min_valid_traffic = int(spec.get("min_valid_traffic_ues", 1 if allow_ue_churn else 5))
    if len(valid_traffic) < min_valid_traffic:
        raise RuntimeError(f"iperf produced valid results for {len(valid_traffic)} UEs, expected 5")
    traffic_success_rate = float(traffic_db[1] or 0) / max(1, int(traffic_db[0] or 0))
    if traffic_success_rate < float(spec.get("min_traffic_event_success_rate", 0.99)):
        raise RuntimeError(f"traffic event success rate {traffic_success_rate:.2%} is below requirement")
    dynamic_success_rate = float(
        traffic.get("dynamic_segment_success_rate", traffic.get("burst_segment_success_rate", 1.0))
    )
    minimum_dynamic_success = float(
        spec.get("min_dynamic_segment_success_rate", spec.get("min_burst_segment_success_rate", 0.95))
    )
    if dynamic_success_rate < minimum_dynamic_success:
        raise RuntimeError(
            f"only {dynamic_success_rate:.2%} dynamic traffic segments matched the requested egress rate"
        )
    minimum_five_ue_coverage = float(spec.get("primary_five_ue_coverage", 0.90))
    data_quality = "primary" if five_ue_coverage >= minimum_five_ue_coverage else "degraded"
    return {
        "phase_steps": counts,
        "apply_success_rate": success_rate,
        "mapped_ues": mapped,
        "valid_transitions": int(valid),
        "effect_coverage_rate": coverage_rate,
        "control_latency_p99_ms": latency_p99,
        "controller_tick_p95_ms": tick_p95,
        "controller_tick_p99_ms": tick_p99,
        "fresh_state_action_interval_p95_ms": action_interval_p95,
        "fresh_state_action_interval_p99_ms": action_interval_p99,
        "controller_stale_skip_rate": stale_skip_rate,
        "controller_missed_tick_rate": missed_tick_rate,
        "accepted_actor_versions": actor_versions,
        "channel_event_failures": channel_failures,
        "channel_event_ues": channel_ues,
        "channel_reflection_rate": reflection_rate,
        "valid_iperf_ues": valid_traffic,
        "five_ue_coverage": five_ue_coverage,
        "data_quality": data_quality,
        "traffic_event_count": int(traffic_db[0] or 0),
        "traffic_event_success_rate": traffic_success_rate,
        "dynamic_segment_success_rate": dynamic_success_rate,
        "burst_segment_success_rate": dynamic_success_rate,
        "traffic_trace_count": int(traffic_db[2] or 0),
        "traffic_event_apply_delay_mean_ms": float(traffic_db[3] or 0),
        "traffic_event_apply_delay_max_ms": float(traffic_db[4] or 0),
    }


def _completed_pairs(results_root: Path) -> set[tuple[str, str, int]]:
    completed = set()
    if not results_root.exists():
        return completed
    for path in results_root.rglob("manifest.json"):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if manifest.get("mode") == "eval_checkpoint":
            # Frozen-policy re-evaluations never mask real training runs.
            continue
        if manifest.get("status") in ("complete", "degraded"):
            scenario = str(manifest.get("scenario", "default"))
            scenario_spec = next(
                (
                    item for item in manifest.get("spec", {}).get("traffic_scenarios", [])
                    if str(item.get("id")) == scenario
                ),
                {},
            )
            validation = manifest.get("validation") or {}
            if float(scenario_spec.get("period_s", 0)) > 0 and not (
                "dynamic_segment_success_rate" in validation or "burst_segment_success_rate" in validation
            ):
                # Dynamic runs produced by the legacy host-side docker-exec
                # termination path did not prove that burst traffic ran.
                # They remain archived but must be retried by --resume.
                continue
            completed.add((
                scenario,
                str(manifest.get("arm")),
                int(manifest.get("seed")),
            ))
    return completed


def run_experiment(
    cfg: dict,
    spec: dict,
    arm: str,
    seed: int,
    results_root: Path,
    scenario: dict | None = None,
    eval_checkpoint: str | None = None,
) -> Path:
    cfg = copy.deepcopy(cfg)
    if eval_checkpoint:
        # Frozen-policy re-evaluation: no learner, no exploration, no training.
        cfg.setdefault("ddpg", {}).setdefault("async_training", {})["enabled"] = False
    scenario = copy.deepcopy(scenario or {
        "id": "uniform",
        "period_s": 0,
        "phases": [
            {"1:ffffff": float(spec["offered_load_mbps_per_ue"]),
             "1:123456": float(spec["offered_load_mbps_per_ue"])}
        ],
    })
    scenario_id = str(scenario["id"])
    run_tag = f"{arm}-evalck" if eval_checkpoint else arm
    run_id = f"{spec['name']}-{scenario_id}-{run_tag}-seed{seed}-{now_ms()}"
    scenario_root = results_root / scenario_id
    result_dir = scenario_root / run_id
    result_dir.mkdir(parents=True)
    checkpoint = result_dir / "ddpg.pt"
    if eval_checkpoint:
        # Work on a copy so the source checkpoint can never be touched.
        shutil.copy2(eval_checkpoint, checkpoint)
    snapshot_dir = result_dir / "actor_snapshots"
    async_mode = async_training_enabled(cfg) and arm in ("ddpg_only", "llm_guided_ddpg")
    if async_mode:
        cfg.setdefault("ddpg", {}).setdefault("async_training", {})["snapshot_dir"] = str(snapshot_dir)
        torch.set_num_threads(max(1, int(cfg["ddpg"]["async_training"].get("controller_torch_num_threads", 1))))
    random.seed(seed)
    start_ts = now_ms()
    git = _git_metadata()
    environment = _environment_metadata(cfg)
    run_config = dict(spec)
    run_config["traffic_scenario"] = scenario
    run_config["reward"] = cfg.get("reward", {})
    run_config["ddpg"] = dict(cfg.get("ddpg", {}), checkpoint=str(checkpoint))
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        conn.execute(
            """INSERT INTO experiment_runs(
                 run_id,arm,seed,start_ts_ms,intent,status,config_json,git_revision,scenario)
               VALUES(?,?,?,?,?,'running',?,?,?)""",
            (run_id, arm, seed, start_ts, spec["intent_1"], json.dumps(run_config, sort_keys=True), git["revision"], scenario_id),
        )
        conn.commit()
    traffic = TrafficController(
        cfg,
        str(result_dir),
        int(spec.get("offered_load_mbps_per_ue", 30)),
        scenario=scenario,
        run_id=run_id,
    )
    learner_process = None
    learner_log = None
    channel_controller = ChannelController(cfg) if cfg.get("rfsim_channel", {}).get("enabled") else None
    channel_profile = None
    channel_trace_hashes = {}
    status = "failed"
    failure = None
    validation = None
    try:
        bootstrap_intent = spec["intent_1"].format(floor_mbps="10.00", priority_ratio=55)
        _set_intent(cfg, bootstrap_intent)
        _wait_for_guidance(cfg, bootstrap_intent)
        traffic.verify_reachability()
        traffic.start_servers()
        period_ms = int(cfg["period_ms"]["ddpg"])
        traffic.start_clients(_traffic_duration_s(spec, period_ms))
        watchdog = RuntimeWatchdog(cfg, traffic, expected_intent=bootstrap_intent)
        settle_deadline = time.monotonic() + int(spec["settle_s"])
        while time.monotonic() < settle_deadline:
            watchdog.check(force=True)
            time.sleep(1)
        watchdog.start()
        if channel_controller is not None:
            channel_profile = _prepare_channel_profile(channel_controller, scenario_root, seed)
        agent = DDPGAgent(cfg, str(checkpoint), seed=seed)
        if eval_checkpoint and not agent.loaded_checkpoint:
            raise RuntimeError(f"eval checkpoint failed to load: {eval_checkpoint}")
        profile = _calibration(
            cfg, agent, arm, run_id, _phase_steps(spec, "calibration", period_ms), health_check=watchdog.check,
        )
        profile_path = scenario_root / f"seed-{seed}-calibration-profile.json"
        if profile_path.exists():
            existing_profile = json.loads(profile_path.read_text())
            if int(existing_profile.get("profile_version", 0)) == int(profile["profile_version"]):
                shared_profile = existing_profile
            else:
                profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
                shared_profile = profile
        else:
            profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
            shared_profile = profile
        cfg.setdefault("experiment", {})["capacity_mbps"] = float(shared_profile["capacity_mbps"])
        # intent_floor_decimals (spec, default 2 as in v5): the floor in the intent text; the policy
        # floor (reward / SLA) is rounded up the same way so both say the same number.
        floor_decimals = int(spec.get("intent_floor_decimals", 2))
        policy_1 = round_floor(shared_profile["policies"]["intent_1"], floor_decimals)
        policy_2 = round_floor(shared_profile["policies"]["intent_2"], floor_decimals)
        intent_1 = _intent_text(spec["intent_1"], policy_1, floor_decimals)
        intent_2 = _intent_text(spec["intent_2"], policy_2, floor_decimals)
        if not eval_checkpoint:
            calibration_guidance = []
            for intent, policy in ((intent_1, policy_1), (intent_2, policy_2)):
                _switch_intent_while_controlling(
                    cfg, agent, arm, run_id, intent, policy, False, watchdog, watchdog.check,
                )
                calibration_guidance.append(_active_guidance(cfg))
            _prefill_calibration_replay(
                cfg, agent, arm, run_id, calibration_guidance, float(shared_profile["capacity_mbps"]),
            )
        if async_mode:
            set_runtime_state(cfg, run_id, arm, "training", True, True)
            learner_process, learner_log = _start_async_learner(
                cfg, run_id, arm, checkpoint, snapshot_dir, seed, result_dir,
            )
            # Start watching immediately, but keep control independent from
            # learner progress. Until a validated snapshot arrives, the
            # controller safely continues with its initial serving Actor (and
            # the LLM teacher in the guided arm).
            agent.snapshot_watcher = ActorSnapshotWatcher(cfg, run_id, snapshot_dir, agent)
            if cfg["ddpg"]["async_training"].get("require_initial_snapshot", True):
                snapshot_timeout = int(cfg["ddpg"]["async_training"].get("initial_snapshot_timeout_s", 90))
                _wait_for_actor_snapshot(
                    snapshot_dir,
                    learner_process,
                    snapshot_timeout,
                )
                initial_version = agent.snapshot_watcher.wait_and_swap(agent, snapshot_timeout)
                set_runtime_state(cfg, run_id, arm, "training", True, True, serving_version=initial_version)
        controller_health = _learner_health_check(learner_process, watchdog.check)
        if not eval_checkpoint:
            training_steps = _phase_steps(spec, "training", period_ms)
            if channel_controller is not None:
                trace = _channel_trace(
                    channel_controller, scenario_root, seed, "training", int(spec["training_s"]), channel_profile,
                )
                channel_trace_hashes["training"] = trace["sha256"]
                channel_controller.start_trace(trace, run_id)
            block_steps = max(1, int(round(float(spec.get("training_intent_switch_s", 60)) * 1000 / period_ms)))
            completed = 0
            block = 0
            while completed < training_steps:
                active_intent = intent_1 if block % 2 == 0 else intent_2
                active_policy = policy_1 if block % 2 == 0 else policy_2
                if async_mode:
                    set_runtime_state(cfg, run_id, arm, "training", True, True)
                _switch_intent_while_controlling(
                    cfg, agent, arm, run_id, active_intent, active_policy,
                    arm in ("ddpg_only", "llm_guided_ddpg"), watchdog, controller_health,
                )
                count = min(block_steps, training_steps - completed)
                run_controller(cfg, agent, arm, True, arm in ("ddpg_only", "llm_guided_ddpg"), run_id, count, phase="training", health_check=controller_health)
                completed += count
                block += 1
            if channel_controller is not None:
                channel_controller.stop_trace()
        if async_mode:
            set_runtime_state(cfg, run_id, arm, "intent1_eval", False, False, serving_version=agent.actor_version)
            time.sleep(max(0.2, cfg["ddpg"]["async_training"].get("learner_poll_ms", 100) / 500.0))
            frozen_version = agent.snapshot_watcher.freeze(agent)
            set_runtime_state(cfg, run_id, arm, "intent1_eval", False, False, serving_version=frozen_version)
        _switch_intent_while_controlling(
            cfg, agent, arm, run_id, intent_1, policy_1, False, watchdog, controller_health,
        )
        if channel_controller is not None:
            trace = _channel_trace(
                channel_controller, scenario_root, seed + 10000, "intent1_eval", int(spec["evaluation_s"]), channel_profile,
            )
            channel_trace_hashes["intent1_eval"] = trace["sha256"]
            channel_controller.start_trace(trace, run_id)
        run_controller(cfg, agent, arm, True, False, run_id, _phase_steps(spec, "intent1_eval", period_ms), phase="intent1_eval", health_check=controller_health)
        if channel_controller is not None:
            channel_controller.stop_trace()
        _switch_intent_while_controlling(
            cfg, agent, arm, run_id, intent_2, policy_2, False, watchdog, controller_health,
        )
        if channel_controller is not None:
            trace = _channel_trace(
                channel_controller, scenario_root, seed + 20000, "intent2_eval", int(spec["reverse_evaluation_s"]), channel_profile,
            )
            channel_trace_hashes["intent2_eval"] = trace["sha256"]
            channel_controller.start_trace(trace, run_id)
        if async_mode:
            set_runtime_state(cfg, run_id, arm, "intent2_eval", False, False, serving_version=agent.actor_version)
        run_controller(cfg, agent, arm, True, False, run_id, _phase_steps(spec, "intent2_eval", period_ms), phase="intent2_eval", health_check=controller_health)
        if channel_controller is not None:
            channel_controller.stop_trace()
        allow_ue_churn = bool(spec.get("allow_ue_churn", True))
        if not allow_ue_churn:
            traffic.assert_clients_alive()
        traffic.wait_clients(timeout_s=0, require_all=not allow_ue_churn)
        validation_phases = (
            ("calibration", "intent1_eval", "intent2_eval") if eval_checkpoint
            else ("calibration", "training", "intent1_eval", "intent2_eval")
        )
        validation = _validate_run(cfg, run_id, spec, result_dir, phases=validation_phases)
        status = "degraded" if validation.get("data_quality") == "degraded" else "complete"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if "watchdog" in locals():
            watchdog.close()
        if channel_controller is not None:
            channel_controller.stop_trace()
        if hasattr(locals().get("agent", None), "snapshot_watcher"):
            agent.snapshot_watcher.close()
        _stop_async_learner(learner_process, learner_log)
        _prune_actor_snapshots(locals().get("snapshot_dir"))
        traffic.stop()
        end_ts = now_ms()
        with connect_db(cfg["db_path"]) as conn:
            conn.execute("UPDATE experiment_runs SET end_ts_ms=?,status=? WHERE run_id=?", (end_ts, status, run_id))
            conn.commit()
        _backup_db(cfg["db_path"], result_dir / "llm_hric.sqlite3")
        with sqlite3.connect(result_dir / "llm_hric.sqlite3") as archived:
            export_dynamics(archived, run_id, result_dir)
        _archive_logs(result_dir)
        (result_dir / "manifest.json").write_text(
            json.dumps({
                "run_id": run_id, "scenario": scenario_id, "arm": arm, "seed": seed, "status": status,
                "mode": "eval_checkpoint" if eval_checkpoint else "experiment",
                "eval_checkpoint_source": eval_checkpoint,
                "failure": failure, "start_ts_ms": start_ts, "end_ts_ms": end_ts,
                "spec": spec, "git": git, "environment": environment,
                "reward": cfg.get("reward", {}),
                "ddpg": run_config["ddpg"],
                "calibration_profile": locals().get("shared_profile"),
                "channel_profile": channel_profile,
                "channel_trace_hashes": channel_trace_hashes,
                "validation": validation,
            }, indent=2, sort_keys=True) + "\n"
        )
    return result_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--spec", default=str(Path(__file__).with_name("five_ue_ablation_v3_2_1.json")))
    parser.add_argument("--results", default="/tmp/llm_hric/experiments")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allow-no-gpu", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--scenario", help="run only one traffic scenario id")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--eval-checkpoint",
        help="path to a trained ddpg.pt; skip training and run the frozen-policy "
             "evaluation protocol (requires --arm; use a dedicated --results dir)",
    )
    parser.add_argument("--manage-stack", action="store_true", help="restart and clean the rfsim stack before every arm/seed")
    parser.add_argument("--resume", action="store_true", help="skip completed arm/seed pairs in the results directory")
    parser.add_argument("--fail-fast", action="store_true", help="stop after archiving the first failed run")
    args = parser.parse_args()
    cfg = load_config(args.config)
    spec = json.loads(Path(args.spec).read_text())
    dynamic_channel = str(spec.get("channel_profile", "static_awgn")) == "dynamic_tdl_a"
    cfg.setdefault("rfsim_channel", {})["enabled"] = dynamic_channel
    periods = cfg.setdefault("period_ms", {})
    periods["ddpg"] = int(spec.get("control_period_ms", periods.get("ddpg", 100)))
    periods["llm"] = int(spec.get("rapp_period_ms", periods.get("llm", 10000)))
    monitor = cfg.setdefault("monitor", {})
    monitor["summary_period_ms"] = int(
        spec.get("monitor_summary_period_ms", monitor.get("summary_period_ms", 50))
    )
    control = cfg.setdefault("control", {})
    control["min_prb"] = int(spec.get("operational_min_prb", control.get("min_prb", 10)))
    control["max_prb"] = int(spec.get("operational_max_prb", control.get("max_prb", 90)))
    ddpg = cfg.setdefault("ddpg", {})
    ddpg["cell_prbs"] = int(spec.get("cell_prbs", ddpg.get("cell_prbs", 106)))
    ddpg["model_version"] = int(spec.get("ddpg_model_version", ddpg.get("model_version", 4)))
    # Per-spec controller settings (e.g. max_ddpg_weight) so a training run does not have to edit
    # the shared config.yaml that the live demo deploys with.
    ddpg.update(spec.get("ddpg_overrides", {}))
    # Exploration must finish decaying well before the frozen evaluation phases:
    # tie the noise schedule to the spec's training budget so a longer
    # training_s automatically leaves a low-noise exploitation tail.
    ddpg["exploration_noise_decay_steps"] = int(spec.get(
        "exploration_noise_decay_steps",
        max(1, round(0.4 * _phase_steps(spec, "training", periods["ddpg"]))),
    ))
    if args.preflight:
        errors = preflight(cfg, require_gpu=not args.allow_no_gpu)
        if errors:
            raise SystemExit("Preflight failed:\n- " + "\n- ".join(errors))
        print("preflight OK")
        return
    if not args.manage_stack:
        errors = preflight(cfg, require_gpu=not args.allow_no_gpu)
        if errors:
            raise SystemExit("Preflight failed:\n- " + "\n- ".join(errors))
    if args.eval_checkpoint:
        if not args.arm:
            raise SystemExit("--eval-checkpoint requires --arm (the arm the checkpoint was trained for)")
        if not Path(args.eval_checkpoint).is_file():
            raise SystemExit(f"--eval-checkpoint not found: {args.eval_checkpoint}")
    arms = [args.arm] if args.arm else list(spec["arms"])
    seeds = [args.seed] if args.seed is not None else list(spec["seeds"])
    scenarios = list(spec.get("traffic_scenarios") or [{
        "id": "uniform",
        "period_s": 0,
        "phases": [{
            "1:ffffff": float(spec.get("offered_load_mbps_per_ue", 30)),
            "1:123456": float(spec.get("offered_load_mbps_per_ue", 30)),
        }],
    }])
    scenario_ids = [str(item.get("id")) for item in scenarios]
    if len(set(scenario_ids)) != len(scenario_ids) or any(not value for value in scenario_ids):
        raise SystemExit("traffic_scenarios must have unique non-empty ids")
    if args.scenario:
        scenarios = [item for item in scenarios if str(item.get("id")) == args.scenario]
        if not scenarios:
            raise SystemExit(
                f"unknown traffic scenario {args.scenario!r}; available: {', '.join(scenario_ids)}"
            )
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    completed = _completed_pairs(results) if args.resume else set()
    (results / "campaign.json").write_text(json.dumps({
        "spec": spec,
        "python": sys.executable,
        "created_or_resumed_ts_ms": now_ms(),
        "resume": args.resume,
        "fail_fast": args.fail_fast,
    }, indent=2, sort_keys=True) + "\n")
    failures = []
    for seed in seeds:
        for scenario in scenarios:
            scenario_id = str(scenario["id"])
            ordered = list(arms)
            random.Random(f"{seed}:{scenario_id}").shuffle(ordered)
            for arm in ordered:
                key = (scenario_id, arm, int(seed))
                if key in completed and not args.eval_checkpoint:
                    print(f"SKIP completed {scenario_id}/{arm}/seed{seed}")
                    continue
                if args.manage_stack:
                    restart_stack(clean_db=True, dynamic_channel=dynamic_channel)
                    wait_for_preflight(cfg)
                try:
                    print(run_experiment(
                        cfg, spec, arm, seed, results,
                        scenario=scenario, eval_checkpoint=args.eval_checkpoint,
                    ))
                except Exception as exc:
                    failures.append(f"{scenario_id}/{arm}/seed{seed}: {exc}")
                    print(f"FAILED {failures[-1]}", file=sys.stderr)
                    if args.fail_fast:
                        raise SystemExit("Experiment stopped after failure:\n- " + failures[-1])
    if failures:
        raise SystemExit("Experiment completed with failures:\n- " + "\n- ".join(failures))


if __name__ == "__main__":
    main()
