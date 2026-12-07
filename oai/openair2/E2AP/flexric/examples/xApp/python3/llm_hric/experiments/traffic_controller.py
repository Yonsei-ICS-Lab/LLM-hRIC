import argparse
import copy
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

from ..config import load_config, slice_key
from ..schema import connect_db, init_schema


def _catalog_slice_key(ue: dict) -> str:
    if "sst" in ue and "sd" in ue:
        return slice_key(ue["sst"], ue["sd"])
    subnet = str(ue.get("pdu_subnet", ""))
    if subnet.startswith("12.1.1."):
        return "1:ffffff"
    if subnet.startswith("12.1.2."):
        return "1:123456"
    return str(ue.get("slice_key", "default"))


def normalize_traffic_scenario(raw: dict | None, offered_mbps: float, ues: list[dict]) -> dict:
    """Validate a deterministic per-slice traffic trace and derive its hash."""
    keys = sorted({_catalog_slice_key(ue) for ue in ues})
    if raw is None:
        raw = {
            "id": "uniform",
            "period_s": 0,
            "phases": [{key: float(offered_mbps) for key in keys}],
        }
    scenario = copy.deepcopy(raw)
    scenario["id"] = str(scenario.get("id") or "unnamed")
    phases = scenario.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ValueError(f"traffic scenario {scenario['id']} requires at least one phase")
    normalized = []
    for index, phase in enumerate(phases):
        if not isinstance(phase, dict) or set(phase) != set(keys):
            raise ValueError(
                f"traffic scenario {scenario['id']} phase {index} must define exactly {keys}"
            )
        values = {key: float(phase[key]) for key in keys}
        if any(value < 0 for value in values.values()):
            raise ValueError(f"traffic scenario {scenario['id']} contains a negative rate")
        total = sum(
            values[_catalog_slice_key(ue)]
            for ue in ues
        )
        if abs(total - float(scenario.get("total_offered_mbps", total))) > 1e-6:
            raise ValueError(
                f"traffic scenario {scenario['id']} phase {index} total {total} Mbps does not match "
                f"{scenario.get('total_offered_mbps')} Mbps"
            )
        normalized.append(values)
    period_s = float(scenario.get("period_s", 0))
    if len(normalized) > 1 and period_s <= 0:
        raise ValueError(f"dynamic traffic scenario {scenario['id']} requires period_s > 0")
    scenario["period_s"] = period_s
    scenario["phases"] = normalized
    scenario["total_offered_mbps"] = sum(
        normalized[0][_catalog_slice_key(ue)] for ue in ues
    )
    canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":"))
    scenario["trace_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return scenario


class TrafficController:
    def __init__(
        self,
        cfg: dict,
        result_dir: str,
        offered_mbps: int = 100,
        dry_run: bool = False,
        scenario: dict | None = None,
        run_id: str = "standalone",
    ):
        self.cfg = cfg
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.offered_mbps = int(offered_mbps)
        self.dry_run = dry_run
        self.ues = copy.deepcopy(cfg["ue_catalog"])
        self.scenario = normalize_traffic_scenario(scenario, offered_mbps, self.ues)
        self.run_id = str(run_id)
        self.phase_rates = self.scenario["phases"]
        self.base_rates = {
            key: min(float(phase[key]) for phase in self.phase_rates)
            for key in self.phase_rates[0]
        }
        self.peak_rates = {
            key: max(float(phase[key]) for phase in self.phase_rates)
            for key in self.phase_rates[0]
        }
        self.dynamic_traffic = len(self.phase_rates) > 1
        self.clients: list[tuple[str, subprocess.Popen]] = []
        self.servers: list[tuple[str, subprocess.Popen]] = []
        self.client_returncodes: dict[str, int] = {}
        self.client_duration_s = 0
        self.measurement_duration_s: float | None = None
        self.clients_started_monotonic = 0.0
        self.forced_clients: set[str] = set()
        self.forced_servers: set[str] = set()
        self.tun_by_ue = {
            item["ue_id"]: item["ifname"]
            for item in cfg.get("monitor", {}).get("tun_interfaces", [])
        }
        self.rx_start: dict[str, int] = {}
        self.rx_end: dict[str, int] = {}
        self.traffic_events: list[dict] = []
        self.traffic_lock = threading.Lock()
        self.scheduler_stop = threading.Event()
        self.scheduler_thread: threading.Thread | None = None
        self.shaper_dev: str | None = None
        self.shaper_active = False
        self.shaper_classes = {
            ue["ue_id"]: f"1:{100 + index}"
            for index, ue in enumerate(self.ues, 1)
        }
        self.shaper_phase_index: int | None = None
        self.shaper_phase_started_monotonic = 0.0
        self.shaper_phase_started_ts_ms = 0
        self.shaper_start_counters: dict[str, int] = {}
        self.shaper_segments: list[dict] = []

    def _run(self, command: list[str], **kwargs):
        if self.dry_run:
            print(json.dumps(command))
            return None
        check = kwargs.pop("check", True)
        return subprocess.run(command, check=check, **kwargs)

    def _ping_with_retry(self, command: list[str], attempts: int = 5) -> bool:
        if self.dry_run:
            self._run(command)
            return True
        for _ in range(attempts):
            result = self._run(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                return True
            time.sleep(1)
        return False

    def verify_reachability(self) -> None:
        traffic_cfg = self.cfg.get("traffic", {})
        container = traffic_cfg.get("ext_dn_container", "rfsim5g-oai-ext-dn")
        ext_dn_ip = traffic_cfg.get("ext_dn_ip", "192.168.72.135")
        route_gateway = traffic_cfg.get("route_gateway", "192.168.72.134")
        route_dev = traffic_cfg.get("route_dev", "eth0")
        attempts = int(traffic_cfg.get("ping_attempts", 5))
        self.discover_pdu_ips(self.tun_by_ue)

        for subnet in sorted({ue["pdu_subnet"] for ue in self.ues}):
            self._run(
                ["docker", "exec", container, "ip", "route", "replace", subnet, "via", route_gateway, "dev", route_dev]
            )

        for ue in self.ues:
            ifname = self.tun_by_ue.get(ue["ue_id"], "oaitun_ue1")
            warmup = [
                "sudo", "-n", "ip", "netns", "exec", ue["netns"],
                "ping", "-I", ifname, "-c", "1", "-W", "2", ext_dn_ip,
            ]
            if not self._ping_with_retry(warmup, attempts):
                raise RuntimeError(
                    f"uplink warm-up failed for {ue['ue_id']} ({ue['netns']}/{ifname}, PDU {ue['pdu_ip']})"
                )
            downlink = ["docker", "exec", container, "ping", "-c", "1", "-W", "2", ue["pdu_ip"]]
            if not self._ping_with_retry(downlink, attempts):
                raise RuntimeError(
                    f"downlink reachability failed for {ue['ue_id']} at {ue['pdu_ip']} after {attempts} attempts"
                )

    def discover_pdu_ips(self, tun_by_ue: dict[str, str] | None = None) -> None:
        if self.dry_run:
            return
        tun_by_ue = tun_by_ue or {}
        discovered = set()
        for ue in self.ues:
            ifname = tun_by_ue.get(ue["ue_id"], "oaitun_ue1")
            result = self._run(
                [
                    "sudo", "-n", "ip", "netns", "exec", ue["netns"],
                    "ip", "-j", "addr", "show", ifname,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                addresses = json.loads(result.stdout)
                ipv4 = [
                    item["local"]
                    for interface in addresses
                    for item in interface.get("addr_info", [])
                    if item.get("family") == "inet"
                ]
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"cannot parse PDU address for {ue['ue_id']}: {exc}") from exc
            expected = ipaddress.ip_network(ue["pdu_subnet"])
            matches = [address for address in ipv4 if ipaddress.ip_address(address) in expected]
            if len(matches) != 1:
                raise RuntimeError(
                    f"{ue['ue_id']} has PDU addresses {ipv4}, expected exactly one in {expected}"
                )
            if matches[0] in discovered:
                raise RuntimeError(f"duplicate PDU address discovered: {matches[0]}")
            discovered.add(matches[0])
            ue["pdu_ip"] = matches[0]
            print(f"discovered {ue['ue_id']} PDU IP {ue['pdu_ip']} in {ue['netns']}/{ifname}", flush=True)

    @staticmethod
    def _ue_slice(ue: dict) -> str:
        return _catalog_slice_key(ue)

    def _iperf_client_command(
        self,
        ue: dict,
        port: int,
        rate_mbps: float,
        duration_s: float,
        *,
        json_output: bool = True,
        hard_timeout_s: float | None = None,
    ) -> list[str]:
        command = [
            "docker", "exec", self.cfg.get("traffic", {}).get("ext_dn_container", "rfsim5g-oai-ext-dn"),
        ]
        if hard_timeout_s is not None:
            command.extend(["timeout", "--signal=KILL", f"{hard_timeout_s:g}s"])
        command.extend([
            "iperf3", "-c", ue["pdu_ip"], "-p", str(port),
            "-u", "-b", f"{rate_mbps:g}M", "-t", f"{duration_s:g}", "-i", "1",
        ])
        command.append("--json" if json_output else "--forceflush")
        return command

    @property
    def _ext_dn_container(self) -> str:
        return str(self.cfg.get("traffic", {}).get("ext_dn_container", "rfsim5g-oai-ext-dn"))

    def _tc(self, *args: str, check: bool = True, capture: bool = False):
        kwargs = {"check": check}
        if capture:
            kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return self._run(["docker", "exec", self._ext_dn_container, "tc", *args], **kwargs)

    def _tc_batch(self, commands: list[str]) -> None:
        self._run(
            ["docker", "exec", "-i", self._ext_dn_container, "tc", "-batch", "-"],
            input="\n".join(commands) + "\n", text=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

    @staticmethod
    def _parse_tc_class_bytes(output: str) -> dict[str, int]:
        return {
            f"1:{class_id.lower()}": int(byte_count)
            for class_id, byte_count in re.findall(
                r"class\s+htb\s+1:([0-9a-fA-F]+)[^\n]*\n\s*Sent\s+(\d+)\s+bytes",
                output,
            )
        }

    def _read_shaper_counters(self) -> dict[str, int]:
        if not self.shaper_active:
            return {}
        result = self._tc("-s", "class", "show", "dev", str(self.shaper_dev), capture=True)
        if self.dry_run or result is None:
            return {ue["ue_id"]: 0 for ue in self.ues}
        by_class = self._parse_tc_class_bytes(result.stdout)
        return {
            ue["ue_id"]: int(by_class.get(self.shaper_classes[ue["ue_id"]], 0))
            for ue in self.ues
        }

    def _setup_dynamic_shaper(self) -> None:
        if not self.dynamic_traffic or self.shaper_active:
            return
        traffic_cfg = self.cfg.get("traffic", {})
        self.shaper_dev = str(traffic_cfg.get("dynamic_shaper_dev", traffic_cfg.get("route_dev", "eth0")))
        dev = self.shaper_dev
        root_rate = str(traffic_cfg.get("dynamic_shaper_root_rate", "1000mbit"))
        self._tc("qdisc", "replace", "dev", dev, "root", "handle", "1:", "htb", "default", "999", "r2q", "100")
        self._tc("class", "replace", "dev", dev, "parent", "1:", "classid", "1:1", "htb", "rate", root_rate, "ceil", root_rate)
        self._tc("class", "replace", "dev", dev, "parent", "1:1", "classid", "1:999", "htb", "rate", root_rate, "ceil", root_rate)
        queue_limit = str(int(traffic_cfg.get("dynamic_shaper_queue_packets", 100)))
        initial = self.phase_rates[0]
        for index, ue in enumerate(self.ues, 1):
            classid = self.shaper_classes[ue["ue_id"]]
            handle = f"{100 + index}:"
            rate = max(0.1, float(initial[self._ue_slice(ue)]))
            rate_arg = f"{rate:g}mbit"
            self._tc("class", "replace", "dev", dev, "parent", "1:1", "classid", classid, "htb", "rate", rate_arg, "ceil", rate_arg)
            self._tc("qdisc", "replace", "dev", dev, "parent", classid, "handle", handle, "pfifo", "limit", queue_limit)
            self._tc(
                "filter", "add", "dev", dev, "protocol", "ip", "parent", "1:",
                "prio", str(100 + index), "u32", "match", "ip", "dst", f"{ue['pdu_ip']}/32",
                "flowid", classid,
            )
        self.shaper_active = True

    def _set_shaper_phase(self, phase_index: int) -> list[dict]:
        phase = self.phase_rates[phase_index]
        commands = []
        events = []
        for ue in self.ues:
            key = self._ue_slice(ue)
            rate = float(phase[key])
            classid = self.shaper_classes[ue["ue_id"]]
            detail = {"backend": "tc_htb", "classid": classid, "dev": self.shaper_dev}
            rate_arg = f"{max(0.1, rate):g}mbit"
            commands.append(
                f"class change dev {self.shaper_dev} parent 1:1 classid {classid} "
                f"htb rate {rate_arg} ceil {rate_arg}"
            )
            events.append({"ue": ue, "rate": rate, "success": True, "detail": detail})
        try:
            self._tc_batch(commands)
        except subprocess.CalledProcessError as exc:
            for event in events:
                event["success"] = False
                event["detail"]["error"] = str(exc)
        return events

    def _begin_shaper_segment(self, phase_index: int) -> None:
        self.shaper_phase_index = int(phase_index)
        self.shaper_phase_started_monotonic = time.monotonic()
        self.shaper_phase_started_ts_ms = int(time.time() * 1000)
        self.shaper_start_counters = self._read_shaper_counters()

    def _finalize_shaper_segment(self, end_monotonic: float | None = None) -> None:
        if not self.shaper_active or self.shaper_phase_index is None:
            return
        end_monotonic = float(end_monotonic or time.monotonic())
        elapsed_s = max(0.0, end_monotonic - self.shaper_phase_started_monotonic)
        counters = self._read_shaper_counters()
        phase = self.phase_rates[self.shaper_phase_index]
        min_duration = max(0.1, float(self.scenario["period_s"]) * 0.8)
        min_rate_coverage = float(self.cfg.get("traffic", {}).get("dynamic_shaper_min_rate_coverage", 0.8))
        max_rate_coverage = float(self.cfg.get("traffic", {}).get("dynamic_shaper_max_rate_coverage", 1.25))
        end_ts_ms = int(time.time() * 1000)
        for ue in self.ues:
            ue_id = ue["ue_id"]
            expected_mbps = float(phase[self._ue_slice(ue)])
            delta_bytes = max(0, int(counters.get(ue_id, 0)) - int(self.shaper_start_counters.get(ue_id, 0)))
            actual_mbps = delta_bytes * 8.0 / elapsed_s / 1e6 if elapsed_s > 0 else 0.0
            coverage = actual_mbps / expected_mbps if expected_mbps > 0 else 1.0
            valid = elapsed_s >= min_duration and min_rate_coverage <= coverage <= max_rate_coverage
            self.shaper_segments.append({
                "phase_index": self.shaper_phase_index,
                "ue_id": ue_id,
                "slice_key": self._ue_slice(ue),
                "start_ts_ms": self.shaper_phase_started_ts_ms,
                "end_ts_ms": end_ts_ms,
                "duration_s": elapsed_s,
                "expected_mbps": expected_mbps,
                "actual_egress_mbps": actual_mbps,
                "rate_coverage": coverage,
                "delta_bytes": delta_bytes,
                "valid": bool(valid),
            })

    def _close_shaper_segment(self) -> None:
        self._finalize_shaper_segment()
        self.shaper_phase_index = None

    def _teardown_dynamic_shaper(self) -> None:
        if not self.shaper_active:
            return
        self._tc("qdisc", "del", "dev", str(self.shaper_dev), "root", check=False)
        self.shaper_active = False
        self.shaper_phase_index = None

    def _record_event(self, event: dict) -> None:
        self._record_events([event])

    def _record_events(self, events: list[dict]) -> None:
        with self.traffic_lock:
            self.traffic_events.extend(dict(event) for event in events)
        if self.dry_run:
            return
        try:
            with connect_db(self.cfg["db_path"]) as conn:
                init_schema(conn)
                conn.executemany(
                    """INSERT INTO traffic_events(
                         run_id,scenario,trace_hash,phase_index,ue_id,slice_key,offered_mbps,
                         base_mbps,burst_mbps,wire_burst_mbps,burst_active_s,
                         planned_ts_ms,applied_ts_ms,success,detail)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        (
                            self.run_id, self.scenario["id"], self.scenario["trace_hash"],
                            int(event["phase_index"]), event["ue_id"], event["slice_key"],
                            float(event["offered_mbps"]), float(event["base_mbps"]),
                            float(event["burst_mbps"]), float(event.get("wire_burst_mbps", 0)),
                            float(event.get("burst_active_s", 0)), int(event["planned_ts_ms"]),
                            int(event["applied_ts_ms"]), int(event["success"]), event.get("detail"),
                        )
                        for event in events
                    ],
                )
                conn.commit()
        except Exception as exc:
            print(f"traffic event DB write failed: {exc}", flush=True)

    def _close_process(self, process: subprocess.Popen, timeout_s: float = 2.0) -> None:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout_s)
        output = getattr(process, "_llm_hric_output", None)
        if output is not None and not output.closed:
            output.close()

    def _stop_container_iperf_client(self, ue: dict) -> None:
        if self.dry_run:
            return
        pattern = f"iperf3 -c {ue['pdu_ip']} -p {int(ue['iperf_port'])}"
        self._run(
            ["docker", "exec", self._ext_dn_container, "pkill", "-TERM", "-f", pattern],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _apply_phase(self, phase_index: int, planned_monotonic: float) -> None:
        phase = self.phase_rates[phase_index]
        period_s = max(1.0, float(self.scenario.get("period_s", 5.0)))
        planned_ts_ms = int(time.time() * 1000 + (planned_monotonic - time.monotonic()) * 1000)
        phase_events = []
        if self.dynamic_traffic:
            self._finalize_shaper_segment()
            applied = self._set_shaper_phase(phase_index)
        else:
            applied = [
                {"ue": ue, "rate": float(phase[self._ue_slice(ue)]), "success": True, "detail": {"backend": "iperf3"}}
                for ue in self.ues
            ]
        for item in applied:
            ue = item["ue"]
            key = self._ue_slice(ue)
            offered = float(item["rate"])
            base = float(self.base_rates[key])
            burst = max(0.0, offered - base)
            applied_ts_ms = int(time.time() * 1000)
            phase_events.append({
                "phase_index": phase_index,
                "ue_id": ue["ue_id"],
                "slice_key": key,
                "offered_mbps": offered,
                "base_mbps": base,
                "burst_mbps": burst,
                "wire_burst_mbps": burst,
                "burst_active_s": period_s if burst > 0 else 0.0,
                "planned_ts_ms": planned_ts_ms,
                "applied_ts_ms": applied_ts_ms,
                "success": bool(item["success"]),
                "detail": json.dumps(item["detail"], sort_keys=True),
            })
        self._record_events(phase_events)
        if self.dynamic_traffic:
            self._begin_shaper_segment(phase_index)

    def _traffic_scheduler(self) -> None:
        period_s = float(self.scenario["period_s"])
        phase_index = 1 % len(self.phase_rates)
        deadline = self.clients_started_monotonic + period_s
        while not self.scheduler_stop.is_set():
            delay = deadline - time.monotonic()
            if delay > 0 and self.scheduler_stop.wait(delay):
                break
            self._apply_phase(phase_index, deadline)
            phase_index = (phase_index + 1) % len(self.phase_rates)
            deadline += period_s
            if time.monotonic() > deadline:
                skipped = int((time.monotonic() - deadline) // period_s) + 1
                phase_index = (phase_index + skipped) % len(self.phase_rates)
                deadline += skipped * period_s

    def start_servers(self) -> None:
        self.servers = []
        for ue in self.ues:
            ports = [("base", int(ue["iperf_port"]))]
            for stream, port in ports:
                output_path = self.result_dir / f"{ue['ue_id']}_{stream}_iperf_server.log"
                command = [
                    "sudo", "-n", "ip", "netns", "exec", ue["netns"], "iperf3", "-s", "-B", ue["pdu_ip"],
                    "-p", str(port), "--forceflush",
                ]
                if self.dry_run:
                    print(json.dumps(command))
                    continue
                output = output_path.open("wb")
                process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
                process._llm_hric_output = output
                self.servers.append((f"{ue['ue_id']}:{stream}", process))
        if not self.dry_run:
            time.sleep(1)
            failed = [ue_id for ue_id, process in self.servers if process.poll() is not None]
            if failed:
                raise RuntimeError(f"iperf servers failed to start: {', '.join(failed)}")

    def start_clients(self, duration_s: int) -> None:
        self.clients = []
        self.client_returncodes = {}
        self.client_duration_s = int(duration_s)
        self.measurement_duration_s = None
        self.forced_clients = set()
        self.forced_servers = set()
        self.rx_start = self._read_tun_rx_bytes()
        if self.dynamic_traffic:
            self._setup_dynamic_shaper()
        for ue in self.ues:
            output_path = self.result_dir / f"{ue['ue_id']}_iperf.json"
            source_rate = float(
                self.peak_rates[self._ue_slice(ue)]
                if self.dynamic_traffic else self.base_rates[self._ue_slice(ue)]
            )
            command = self._iperf_client_command(ue, int(ue["iperf_port"]), source_rate, duration_s)
            if self.dry_run:
                print(json.dumps(command))
                continue
            output = output_path.open("wb")
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            process._llm_hric_output = output
            self.clients.append((ue["ue_id"], process))
        self.clients_started_monotonic = time.monotonic()
        if self.dynamic_traffic:
            self._apply_phase(0, self.clients_started_monotonic)
            self.scheduler_stop.clear()
            self.scheduler_thread = threading.Thread(
                target=self._traffic_scheduler, name=f"traffic-{self.scenario['id']}", daemon=True
            )
            self.scheduler_thread.start()
        else:
            self._apply_phase(0, self.clients_started_monotonic)

    def stop(self) -> None:
        self.scheduler_stop.set()
        if self.scheduler_thread is not None and self.scheduler_thread is not threading.current_thread():
            self.scheduler_thread.join(timeout=max(2.0, float(self.scenario.get("period_s", 0)) + 2.0))
        self.scheduler_thread = None
        self._close_shaper_segment()
        for ue_id, process in self.clients:
            ue = next(item for item in self.ues if item["ue_id"] == ue_id)
            self._stop_container_iperf_client(ue)
            self._close_process(process, timeout_s=5)
        self.clients = []
        for _, process in self.servers:
            self._close_process(process, timeout_s=5)
        self.servers = []
        self._teardown_dynamic_shaper()
        for ue in self.ues:
            if not self.dry_run:
                for port in (int(ue["iperf_port"]), int(ue["iperf_port"]) + 1000):
                    subprocess.run(
                        ["sudo", "-n", "ip", "netns", "exec", ue["netns"], "pkill", "-f", f"iperf3 -s.*{port}"],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

    def assert_clients_alive(self) -> None:
        failed = [ue_id for ue_id, process in self.clients if process.poll() is not None]
        if failed:
            raise RuntimeError(f"iperf clients ended before the experiment: {', '.join(failed)}")

    def wait_clients(self, timeout_s: int = 90, require_all: bool = True) -> None:
        control_grace_s = float(self.cfg.get("traffic", {}).get("control_grace_s", 15))
        expected_end = self.clients_started_monotonic + self.client_duration_s
        deadline = min(time.monotonic() + timeout_s, expected_end + control_grace_s)
        # Keep the phase scheduler alive while clients are still running, so a
        # dynamic scenario continues to switch phases and record segments for
        # the whole measured interval. Stopping it first would freeze the
        # traffic on phase 0 and leave every segment short and invalid.
        while any(process.poll() is None for _, process in self.clients) and time.monotonic() < deadline:
            time.sleep(0.2)
        self.scheduler_stop.set()
        if self.scheduler_thread is not None:
            self.scheduler_thread.join(timeout=max(2.0, float(self.scenario.get("period_s", 0)) + 2.0))
        self.scheduler_thread = None
        self._close_shaper_segment()
        for ue_id, process in self.clients:
            if process.poll() is None:
                self.forced_clients.add(ue_id)
                ue = next(item for item in self.ues if item["ue_id"] == ue_id)
                self._stop_container_iperf_client(ue)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            rc = process.returncode
            self.client_returncodes[ue_id] = rc
            if not process._llm_hric_output.closed:
                process._llm_hric_output.close()
        self.clients = []
        elapsed_s = max(0.001, time.monotonic() - self.clients_started_monotonic)
        self.measurement_duration_s = min(float(self.client_duration_s), elapsed_s)
        self.rx_end = self._read_tun_rx_bytes()
        self._write_receiver_counters()
        for ue_id, process in self.servers:
            if process.poll() is None:
                self.forced_servers.add(ue_id)
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if not process._llm_hric_output.closed:
                process._llm_hric_output.close()
        self.servers = []
        summary = self.summarize_results()
        self._teardown_dynamic_shaper()
        invalid = [ue_id for ue_id, row in summary["ues"].items() if row.get("error")]
        if invalid and require_all:
            details = ", ".join(
                f"{ue_id} client_rc={self.client_returncodes.get(ue_id)}: {summary['ues'][ue_id]['error']}"
                for ue_id in invalid
            )
            raise RuntimeError(f"iperf receiver results are invalid: {details}")

    @staticmethod
    def _load_json_prefix(path: Path) -> tuple[dict, str]:
        text = path.read_text(encoding="utf-8")
        start = text.find("{")
        if start < 0:
            raise ValueError("no JSON object found")
        payload, end = json.JSONDecoder().raw_decode(text[start:])
        return payload, text[start + end:].strip()

    def _read_tun_rx_bytes(self) -> dict[str, int]:
        if self.dry_run:
            return {}
        counters = {}
        for ue in self.ues:
            ifname = self.tun_by_ue.get(ue["ue_id"], "oaitun_ue1")
            result = self._run(
                [
                    "sudo", "-n", "ip", "netns", "exec", ue["netns"],
                    "cat", f"/sys/class/net/{ifname}/statistics/rx_bytes",
                ],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if result.returncode == 0 and result.stdout.strip():
                counters[ue["ue_id"]] = int(result.stdout.strip())
        return counters

    def _write_receiver_counters(self) -> None:
        payload = {
            "duration_s": self.measurement_duration_s or self.client_duration_s,
            "ues": {
                ue["ue_id"]: {
                    "start_rx_bytes": self.rx_start.get(ue["ue_id"]),
                    "end_rx_bytes": self.rx_end.get(ue["ue_id"]),
                    "delta_rx_bytes": max(
                        0, self.rx_end.get(ue["ue_id"], 0) - self.rx_start.get(ue["ue_id"], 0)
                    ),
                }
                for ue in self.ues
            },
        }
        (self.result_dir / "ue_receiver_counters.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @staticmethod
    def _server_interval_stats(payload: dict, expected_duration_s: float | None = None) -> tuple[float, float, float]:
        intervals = payload.get("intervals") or []
        received_bytes = sum(float((row.get("sum") or {}).get("bytes", 0) or 0) for row in intervals)
        duration_s = max(
            [float((row.get("sum") or {}).get("end", 0) or 0) for row in intervals] or [0.0]
        )
        end_sum = (payload.get("end", {}).get("sum") or {})
        loss_percent = float(end_sum.get("lost_percent", 0.0) or 0.0)
        measurement_duration_s = float(expected_duration_s or duration_s)
        received_mbps = received_bytes * 8.0 / measurement_duration_s / 1e6 if measurement_duration_s > 0 else 0.0
        if received_mbps <= 0:
            received_mbps = float(end_sum.get("bits_per_second", 0.0) or 0.0) / 1e6
            measurement_duration_s = measurement_duration_s or float(end_sum.get("seconds", 0.0) or 0.0)
        return received_mbps, loss_percent, measurement_duration_s

    def summarize_results(self) -> dict:
        mean_by_slice = {
            key: sum(float(phase[key]) for phase in self.phase_rates) / len(self.phase_rates)
            for key in self.phase_rates[0]
        }
        peak_by_slice = {
            key: max(float(phase[key]) for phase in self.phase_rates)
            for key in self.phase_rates[0]
        }
        with self.traffic_lock:
            events = list(self.traffic_events)
        delays = [max(0, int(row["applied_ts_ms"]) - int(row["planned_ts_ms"])) for row in events]
        summary = {
            "scenario": self.scenario["id"],
            "trace_hash": self.scenario["trace_hash"],
            "traffic_backend": "tc_htb" if self.dynamic_traffic else "iperf3",
            "period_s": self.scenario["period_s"],
            "total_offered_mbps": self.scenario["total_offered_mbps"],
            "phase_rates": self.phase_rates,
            "event_count": len(events),
            "event_success_rate": sum(bool(row["success"]) for row in events) / len(events) if events else 1.0,
            "event_apply_delay_mean_ms": sum(delays) / len(delays) if delays else 0.0,
            "event_apply_delay_max_ms": max(delays) if delays else 0.0,
            "ues": {},
            "slices": {},
        }
        measurement_duration_s = float(self.measurement_duration_s or self.client_duration_s or 0)
        if self.dynamic_traffic:
            (self.result_dir / "traffic_shaper_segments.json").write_text(
                json.dumps(self.shaper_segments, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        for ue in self.ues:
            key = self._ue_slice(ue)
            expected_sender_mbps = float(mean_by_slice[key])
            client_path = self.result_dir / f"{ue['ue_id']}_iperf.json"
            try:
                client = {}
                client_trailing = None
                client_parse_warning = None
                try:
                    client, client_trailing = self._load_json_prefix(client_path)
                except (OSError, ValueError, TypeError) as exc:
                    client_parse_warning = f"client JSON unavailable: {exc}"
                client_end = client.get("end", {})
                sender_stats = client_end.get("sum_sent") or client_end.get("sum") or {}
                base_sender_mbps = float(sender_stats.get("bits_per_second", self.base_rates[key] * 1e6)) / 1e6
                if self.dynamic_traffic:
                    shaper_rows = [row for row in self.shaper_segments if row["ue_id"] == ue["ue_id"]]
                    segment_valid = sum(bool(row["valid"]) for row in shaper_rows)
                    segment_sender_bits = sum(float(row["delta_bytes"]) * 8.0 for row in shaper_rows)
                    segment_duration = sum(float(row["duration_s"]) for row in shaper_rows)
                else:
                    segment_valid = 0
                    segment_sender_bits = 0.0
                    segment_duration = 0.0
                sender_mbps = expected_sender_mbps

                server_payload = {}
                server_warning = None
                legacy_server_path = self.result_dir / f"{ue['ue_id']}_iperf_server.json"
                if legacy_server_path.exists():
                    try:
                        server_payload, trailing = self._load_json_prefix(legacy_server_path)
                        server_warning = trailing or server_payload.get("error")
                    except (OSError, ValueError, TypeError) as exc:
                        server_warning = str(exc)

                start_rx = self.rx_start.get(ue["ue_id"])
                end_rx = self.rx_end.get(ue["ue_id"])
                delta_rx = max(0, end_rx - start_rx) if start_rx is not None and end_rx is not None else 0
                if delta_rx > 0 and measurement_duration_s > 0:
                    received_mbps = delta_rx * 8.0 / measurement_duration_s / 1e6
                    loss_percent = max(0.0, 100.0 * (1.0 - received_mbps / sender_mbps)) if sender_mbps > 0 else 0.0
                    duration_s = measurement_duration_s
                    result_source = "tun_rx_bytes"
                elif server_payload and not server_payload.get("error"):
                    received_mbps, loss_percent, duration_s = self._server_interval_stats(
                        server_payload, measurement_duration_s or None
                    )
                    result_source = "iperf_server_json"
                else:
                    received_mbps = 0.0
                    loss_percent = 100.0 if sender_mbps > 0 else 0.0
                    duration_s = measurement_duration_s
                    result_source = "unavailable"
                error = None if result_source in ("tun_rx_bytes", "iperf_server_json") else "no receiver throughput available"
                if received_mbps <= 0:
                    error = error or "no receiver throughput available"
                summary["ues"][ue["ue_id"]] = {
                    "pdu_ip": ue["pdu_ip"],
                    "slice_key": key,
                    "start_epoch_s": client.get("start", {}).get("timestamp", {}).get("timesecs"),
                    "duration_s": duration_s,
                    "mean_offered_mbps": round(expected_sender_mbps, 3),
                    "peak_offered_mbps": round(float(peak_by_slice[key]), 3),
                    "base_sender_mbps": round(float(self.base_rates[key]), 3),
                    "source_sender_mbps": round(base_sender_mbps, 3),
                    "sender_mbps": round(sender_mbps, 3),
                    "estimated_received_mbps": round(received_mbps, 3),
                    "loss_percent": round(loss_percent, 3),
                    "tun_rx_bytes": delta_rx,
                    "valid_dynamic_segments": segment_valid,
                    "valid_burst_segments": segment_valid,
                    "dynamic_egress_mbits": round(segment_sender_bits / 1e6, 3),
                    "burst_sender_mbits": round(segment_sender_bits / 1e6, 3),
                    "burst_sender_duration_s": round(segment_duration, 3),
                    "client_exit_code": self.client_returncodes.get(ue["ue_id"]),
                    "client_warning": client_trailing or client.get("error") or client_parse_warning or (
                        "terminated after UDP duration and control grace" if ue["ue_id"] in self.forced_clients else None
                    ),
                    "server_warning": (
                        server_warning or (
                            "terminated after control grace"
                            if ue["ue_id"] in self.forced_servers or f"{ue['ue_id']}:base" in self.forced_servers
                            else None
                        )
                    ),
                    "result_source": result_source,
                    "error": error,
                }
            except (OSError, ValueError, TypeError) as exc:
                summary["ues"][ue["ue_id"]] = {"pdu_ip": ue["pdu_ip"], "error": str(exc)}
        for key in mean_by_slice:
            rows = [row for row in summary["ues"].values() if row.get("slice_key") == key]
            summary["slices"][key] = {
                "mean_offered_mbps": round(sum(float(row.get("mean_offered_mbps", 0)) for row in rows), 3),
                "peak_offered_mbps": round(sum(float(row.get("peak_offered_mbps", 0)) for row in rows), 3),
                "received_mbps": round(sum(float(row.get("estimated_received_mbps", 0)) for row in rows), 3),
                "ue_count": len(rows),
            }
        if self.dynamic_traffic:
            period_s = float(self.scenario["period_s"])
            full_phases = int(measurement_duration_s // period_s) if period_s > 0 else 0
            remainder_s = measurement_duration_s - full_phases * period_s
            if remainder_s >= period_s * 0.8:
                full_phases += 1
            expected_segments = full_phases * len(self.ues)
        else:
            expected_segments = 0
        valid_segments = sum(int(row.get("valid_dynamic_segments", 0)) for row in summary["ues"].values())
        dynamic_success_rate = min(1.0, valid_segments / expected_segments) if expected_segments else 1.0
        summary["observed_dynamic_segments"] = len(self.shaper_segments)
        summary["expected_dynamic_segments"] = expected_segments
        summary["valid_dynamic_segments"] = valid_segments
        summary["dynamic_segment_success_rate"] = dynamic_success_rate
        summary["expected_burst_segments"] = expected_segments
        summary["valid_burst_segments"] = valid_segments
        summary["burst_segment_success_rate"] = dynamic_success_rate
        output = self.result_dir / "traffic_summary.json"
        output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--result-dir", default="/tmp/llm_hric/traffic")
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--offered-mbps", type=int, default=100)
    parser.add_argument("--scenario-json", help="JSON file containing one traffic scenario object")
    parser.add_argument("--run-id", default="standalone")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scenario = json.loads(Path(args.scenario_json).read_text()) if args.scenario_json else None
    controller = TrafficController(
        load_config(args.config), args.result_dir, args.offered_mbps, args.dry_run, scenario, args.run_id
    )
    # The GUI stops open-ended runs with SIGTERM: exit through finally so the iperf3 clients in
    # the ext-dn container and the UE-side servers are cleaned up too.
    def _on_sigterm(signum, frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        controller.stop()
        controller.verify_reachability()
        controller.start_servers()
        controller.start_clients(args.duration_s)
        controller.wait_clients(timeout_s=args.duration_s + 30, require_all=not args.dry_run)
    finally:
        controller.stop()


if __name__ == "__main__":
    main()
