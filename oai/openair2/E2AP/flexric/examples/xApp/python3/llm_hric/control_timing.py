"""Control-request audit validation and read-only CSV export."""

import argparse
import csv
import json
import math
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sqlite3
import statistics
import time


def emit_stage(logger, run_id, control_id, event, **fields):
    if logger is not None:
        marker = {
            "decision_start": "T0",
            "decision_done": "T1",
            "actuator_request_done": "T5",
        }.get(event)
        response = fields.get("response") or {}
        if event == "actuator_request_done":
            if response.get("t5_ns"):
                fields["mono_ns"] = response["t5_ns"]
                fields["wall_ns"] = response.get("t5_wall_ns")
            else:
                marker = None
        mono_ns = time.monotonic_ns()
        wall_ns = time.time_ns()
        logger.info("%s", json.dumps({
            "run_id": run_id, "control_id": control_id,
            "event": f"{event}({marker})" if marker else event,
            "mono_ns": mono_ns, "wall_ns": wall_ns, **fields,
        }, sort_keys=True))


def observation_logger(path):
    """Keep control timing JSON separate from the normal service log."""
    path = Path(path).resolve()
    logger = logging.getLogger(f"llm_hric.observation_timing.{path}")
    if not logger.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=20 * 1024 * 1024, backupCount=3)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def finalize_timing(trace):
    times = [trace.get(f"t{i}_ns", 0) for i in range(6)]
    present = all(isinstance(t, int) and t > 0 for t in times)
    # Only compare clocks belonging to the same process. T4 may be on another host.
    trace["valid"] = bool(trace.get("success") and trace.get("status") == "APPLIED_ACK"
                          and present and times[0] <= times[1] <= times[5]
                          and times[2] <= times[3])
    trace["response_time_ms"] = ((times[5] - times[0]) / 1e6
                                  if times[0] > 0 and times[5] >= times[0] else None)


def summarize(traces):
    values = sorted(t["response_time_ms"] for t in traces if t["valid"])
    attempts = [t for t in traces if t.get("apply_requested", True)]
    return {
        "recorded_rows": len(traces), "recorded_attempts": len(attempts), "valid_samples": len(values),
        "invalid_samples": len(traces) - len(values),
        "apply_success_rate": (sum(bool(t.get("success")) and t.get("status") == "APPLIED_ACK"
                                   for t in attempts) / len(attempts) if attempts else None),
        "mean_ms": statistics.mean(values) if values else None,
        "max_ms": max(values) if values else None,
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1] if values else None,
        "p99_ms": values[math.ceil(len(values) * 0.99) - 1] if values else None,
        "percentile_method": "nearest-rank",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--phase")
    parser.add_argument("--arm")
    args = parser.parse_args()
    uri = Path(args.db).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute("SELECT trace_json FROM control_measurements WHERE run_id=? ORDER BY ts_ms,control_id",
                            (args.run_id,)).fetchall()
    traces = []
    for (payload,) in rows:
        trace = json.loads(payload)
        if args.phase is not None and trace.get("phase") != args.phase:
            continue
        if args.arm is not None and trace.get("arm") != args.arm:
            continue
        finalize_timing(trace)
        traces.append(trace)
    fields = ["run_id", "control_id", "phase", "arm", "training", "actor_version", "guidance_version",
              "state_ts_ms", "clock"]
    fields += [f"t{i}{suffix}" for i in range(6) for suffix in ("_ns", "_wall_ns")]
    fields += ["observation_read_done_ns", "observation_read_done_wall_ns"]
    fields += ["response_time_ms", "apply_requested", "success", "status", "valid", "error", "before_policy", "policy"]
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for trace in traces:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in trace.items()})
    print(json.dumps(summarize(traces), indent=2))


if __name__ == "__main__":
    main()
