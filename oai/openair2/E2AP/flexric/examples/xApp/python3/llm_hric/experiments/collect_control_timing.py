"""Restart the RFSimulator stack and collect loaded-Actor control timing under UDP load."""

import argparse
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid

from ..config import load_config, redact_secrets
from ..ai_policy import extract_guidance_bounds
from ..a1_policy_server import put_intent
from ..schema import connect_db, init_schema
from ..ddpg_rc_agent import DDPGAgent, fetch_guidance_and_state, run_controller, _require_fresh_state
from .traffic_controller import TrafficController


DEFAULT_CHECKPOINT = "/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/five-ue-traffic-v5-balanced-llm_guided_ddpg-seed1-1786111635876/ddpg.pt"


def build_test_intent(cfg, profile, intent_key):
    policy = copy.deepcopy(profile['policies'][intent_key])
    bounds = extract_guidance_bounds({'bounds': policy['bounds']}, cfg['slice_catalog'])
    priority, protected = policy['priority_slice'], policy['protected_slice']
    minimum = float(policy['priority_min_ratio'])
    floor = float(policy['sla_floor_mbps'])
    if (priority not in bounds or protected not in bounds or priority == protected
            or not 50 < minimum <= 100 or not 0 < floor < float('inf')
            or bounds[priority]['min_prb'] < minimum):
        raise ValueError('Calibration must supply feasible, directional bounds and a positive SLA floor')
    intent = (f"Maximize total DL throughput, prioritize slice {priority}, "
              f"and keep aggregate DL throughput of slice {protected} at or above {floor} Mbps.")
    return {'intent_id': 'slice-prb-intent', 'intent': intent,
            'scope': {'slices': cfg['slice_catalog'], 'policy_constraints': policy},
            'valid_for_ms': cfg['period_ms']['llm']}


def snapshot(db, destination):
    if Path(db).exists():
        with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(destination) as target:
                source.backup(target, pages=1000, sleep=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration-profile", required=True,
                        help="Explicitly selected calibration profile; verify applicability to current load")
    parser.add_argument("--intent-key", required=True, choices=['intent_1', 'intent_2'])
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--stabilize-s", type=int, default=30)
    parser.add_argument("--measurement-timeout-s", type=int, default=120)
    args = parser.parse_args()
    if args.samples < 50 or args.stabilize_s < 30 or args.measurement_timeout_s < 10:
        parser.error("require samples >= 50, stabilize-s >= 30 and timeout >= 10")
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    cfg = load_config()
    profile_path = Path(args.calibration_profile).resolve(strict=True)
    profile_bytes = profile_path.read_bytes()
    intent_payload = build_test_intent(cfg, json.loads(profile_bytes), args.intent_key)
    subprocess.run(["sudo", "-n", "true"], check=True)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg["control"]["measure_timing"] = True
    cfg["ddpg"]["async_training"]["enabled"] = False
    agent = DDPGAgent(cfg, str(checkpoint), seed=1)
    if not agent.loaded_checkpoint:
        raise RuntimeError("A trained checkpoint must be loaded")
    run_id = "timing-" + uuid.uuid4().hex
    root = Path(__file__).resolve().parents[1]
    script = root / "run_e2e_rfsim.sh"
    logs = Path("/tmp/llm_hric/e2e_rfsim/logs")
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(run_id=run_id, checkpoint=str(checkpoint),
                    intent_key=args.intent_key, intent_payload=intent_payload,
                    calibration_profile=str(profile_path),
                    calibration_sha256=hashlib.sha256(profile_bytes).hexdigest(),
                    checkpoint_sha256=checkpoint_hash,
                    actor_version=int(agent.actor_version), offered_mbps_per_ue=30,
                    stabilization_s=args.stabilize_s, requested_valid_samples=args.samples,
                    training=False, async_actor_updates=False, started_ms=int(time.time()*1000))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "config.json").write_text(json.dumps(redact_secrets(cfg), indent=2))
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(output / "controller.log"),
                                                     logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    env = dict(os.environ, UE_COUNT="5", START_LLM_HRIC="1", START_DDPG="0",
               START_GUIDANCE="1", START_KPM_MONITOR="1", START_GRAFANA="0",
               DDPG_CHECKPOINT=str(checkpoint))
    snapshot(cfg["db_path"], output / "previous.sqlite3")
    if logs.exists():
        shutil.copytree(logs, output / "previous-logs")
    with (output / "stack.log").open("w") as stream:
        subprocess.run(["bash", str(script), "stop"], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        with connect_db(cfg['db_path']) as conn:
            init_schema(conn)
            intent_version = put_intent(conn, 'slice-prb-intent', intent_payload)
            conn.commit()
        manifest['intent_version'] = intent_version
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        env['LLM_INTENT'] = intent_payload['intent']
        subprocess.run(["bash", str(script), "start"], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    ready_deadline = time.monotonic() + 180
    while True:
        guidance, state = fetch_guidance_and_state(cfg)
        counts = sorted(row.get("ue_count", 0) for row in state["slices"].values())
        with sqlite3.connect(cfg["db_path"]) as conn:
            kpm_ts = conn.execute("SELECT max(ts_ms) FROM kpm_measurements_raw").fetchone()[0] or 0
        ready = (counts == [2, 3] and guidance.get("_ts_ms", 0) > manifest["started_ms"]
                 and guidance.get('intent_version') == intent_version
                 and int(time.time()*1000) - kpm_ts < 10000)
        if ready:
            _require_fresh_state(cfg, state)
            break
        if time.monotonic() > ready_deadline:
            raise RuntimeError("Readiness timeout: require new guidance, KPM and five mapped UEs")
        time.sleep(1)
    traffic = TrafficController(cfg, str(output / "traffic"), offered_mbps=30, run_id=run_id)
    stop = threading.Event()
    reached = False
    initial_actor = int(agent.actor_version)
    try:
        traffic.verify_reachability()
        traffic.start_servers()
        traffic.start_clients(args.stabilize_s + args.measurement_timeout_s + 15)
        stable_deadline = time.monotonic() + args.stabilize_s
        while time.monotonic() < stable_deadline:
            traffic.assert_clients_alive()
            time.sleep(0.5)
        manifest["measurement_start_ms"] = int(time.time()*1000)
        deadline = time.monotonic() + args.measurement_timeout_s

        def health_check():
            nonlocal reached
            traffic.assert_clients_alive()
            active, _ = fetch_guidance_and_state(cfg)
            if active.get('intent_version') != intent_version:
                raise RuntimeError('Intent changed during the measurement')
            if int(agent.actor_version) != initial_actor:
                raise RuntimeError("Serving Actor changed during frozen evaluation")
            with sqlite3.connect(cfg["db_path"]) as conn:
                valid = conn.execute("SELECT count(*) FROM control_measurements WHERE run_id=? AND valid=1",
                                     (run_id,)).fetchone()[0]
            if valid >= args.samples:
                reached = True
                stop.set()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Measurement timeout: {valid}/{args.samples} valid samples")

        run_controller(cfg, agent, "llm_guided_ddpg", True, False, run_id=run_id,
                       phase="evaluation", health_check=health_check, stop_event=stop)
        manifest["measurement_end_ms"] = int(time.time()*1000)
        traffic.wait_clients(timeout_s=args.measurement_timeout_s + 30, require_all=True)
        manifest["traffic_verified"] = True
    finally:
        traffic.stop()
        snapshot(cfg["db_path"], output / "result.sqlite3")
        if logs.exists():
            shutil.copytree(logs, output / "logs")
        manifest["sample_target_reached"] = reached
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with (output / "summary.json").open("w") as stream:
            subprocess.run([sys.executable, "-m", "llm_hric.control_timing", "--db", str(output / "result.sqlite3"),
                            "--run-id", run_id, "--phase", "evaluation", "--arm", "llm_guided_ddpg",
                            "--output", str(output / "control_timing.csv")], stdout=stream, check=True)
    if not reached:
        raise RuntimeError("Insufficient valid samples")
    print(f"Collected >= {args.samples} valid samples. Evidence: {output}. Stack remains running; controller and traffic stopped.")


if __name__ == "__main__":
    main()
