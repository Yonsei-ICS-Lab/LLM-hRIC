import argparse
import bisect
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def jain(values: list[float]) -> float:
    values = [max(0.0, float(value)) for value in values]
    denominator = len(values) * sum(value * value for value in values)
    return (sum(values) ** 2 / denominator) if denominator else 0.0


def _step_metrics(rows: list[sqlite3.Row], early_limit: int = 300) -> dict[str, float]:
    rewards = [float(row["reward"]) for row in rows]
    early = rows[:early_limit]
    components = [json.loads(row["reward_components_json"]) for row in rows]
    early_components = [json.loads(row["reward_components_json"]) for row in early]
    total_th = [item["normalized_total_dl_th"] for item in components]
    protected_th = [item["protected_slice_dl_th_mbps"] for item in components]
    priority_th = [float(item.get("priority_slice_dl_th_mbps", 0.0)) for item in components]
    normalized_priority_th = [float(item.get("normalized_priority_slice_dl_th", 0.0)) for item in components]
    violations = [item["normalized_sla_deficit"] > 0 for item in early_components]
    intent_violations = [
        not bool(item.get("intent_satisfied", item.get("normalized_sla_deficit", 0) == 0))
        for item in early_components
    ]
    actions = [json.loads(row["action_json"]) for row in rows]
    actor_outputs = [
        float(item.get("ddpg_action", {}).get("actor_output"))
        for item in actions if item.get("ddpg_action", {}).get("actor_output") is not None
    ]
    actor_saturation = [value <= 0.02 or value >= 0.98 for value in actor_outputs]
    action_bins = {min(9, int(max(0.0, min(0.999999, value)) * 10)) for value in actor_outputs}
    slice_a_prbs = [
        float(item.get("fused_action", {}).get("slice_a_prbs"))
        for item in actions if item.get("fused_action", {}).get("slice_a_prbs") is not None
    ]
    boundary = []
    for item in actions:
        action = item.get("fused_action", {})
        context = item.get("training_context", {})
        cell_prbs = float(item.get("cell_prbs", 106))
        if action.get("slice_a_prbs") is None or context.get("low") is None or context.get("high") is None:
            continue
        value = float(action["slice_a_prbs"])
        low = round(float(context["low"]) * cell_prbs)
        high = round(float(context["high"]) * cell_prbs)
        boundary.append(value <= low + 0.5 or value >= high - 0.5)
    scaled_rewards = [float(item.get("scaled_reward", item.get("reward", 0.0))) for item in components]
    reward_stds = [float(item.get("reward_running_std", 1.0)) for item in components]
    final_target = statistics.mean(total_th[-60:]) if total_th else 0.0
    convergence = float("nan")
    threshold = 0.9 * final_target
    for index in range(max(0, len(total_th) - 59)):
        if statistics.mean(total_th[index:index + 60]) >= threshold:
            convergence = float(index)
            break
    return {
        "steps": float(len(rows)),
        "early_sla_violation_rate": sum(violations) / max(1, len(violations)),
        "early_intent_violation_rate": sum(intent_violations) / max(1, len(intent_violations)),
        "early_cumulative_reward": sum(float(row["reward"]) for row in early),
        "mean_reward": statistics.mean(rewards) if rewards else float("nan"),
        "mean_scaled_reward": statistics.mean(scaled_rewards) if scaled_rewards else float("nan"),
        "mean_reward_running_std": statistics.mean(reward_stds) if reward_stds else float("nan"),
        "mean_actor_output": statistics.mean(actor_outputs) if actor_outputs else float("nan"),
        "actor_saturation_rate": sum(actor_saturation) / len(actor_saturation) if actor_saturation else float("nan"),
        "action_bin_coverage": len(action_bins) / 10.0 if actor_outputs else float("nan"),
        "mean_slice_a_prbs": statistics.mean(slice_a_prbs) if slice_a_prbs else float("nan"),
        "action_boundary_rate": sum(boundary) / len(boundary) if boundary else float("nan"),
        "mean_normalized_total_dl_th": statistics.mean(total_th) if total_th else float("nan"),
        "protected_p5_dl_th_mbps": percentile(protected_th, 0.05),
        "priority_mean_dl_th_mbps": statistics.mean(priority_th) if priority_th else float("nan"),
        "mean_normalized_priority_slice_dl_th": statistics.mean(normalized_priority_th) if normalized_priority_th else float("nan"),
        "sla_satisfaction_rate": sum(item["normalized_sla_deficit"] == 0 for item in components) / max(1, len(components)),
        "sla_deficit_auc": sum(max(0.0, float(item["normalized_sla_deficit"])) for item in components),
        "intent_satisfaction_rate": sum(
            bool(item.get("intent_satisfied", item.get("normalized_sla_deficit", 0) == 0)) for item in components
        ) / max(1, len(components)),
        "mean_bler": statistics.mean(item["mean_dl_bler"] for item in components) if components else float("nan"),
        "mean_action_churn": statistics.mean(item["normalized_action_churn"] for item in components) if components else float("nan"),
        "apply_success_rate": sum(int(row["apply_success"]) for row in rows) / max(1, len(rows)),
        "trainable_transition_rate": sum(int(row["transition_valid"] or 0) for row in rows) / max(1, len(rows)),
        "mean_effect_coverage": statistics.mean(float(row["effect_coverage"] or 0) for row in rows) if rows else float("nan"),
        "mean_td_error": statistics.mean(
            float(item["td_error"]) for item in components if item.get("td_error") is not None
        ) if any(item.get("td_error") is not None for item in components) else float("nan"),
        "mean_control_latency_ms": statistics.mean(
            float(row["control_latency_ms"]) for row in rows if row["control_latency_ms"] is not None
        ) if any(row["control_latency_ms"] is not None for row in rows) else float("nan"),
        "steps_to_90pct_final": convergence,
    }


def _phase_window(rows: list[sqlite3.Row]) -> tuple[int, int] | None:
    if not rows:
        return None
    return min(int(row["state_ts_ms"]) for row in rows), max(int(row["next_state_ts_ms"]) for row in rows)


def _observed_metrics(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    prefix: str,
    cell_prbs: float,
) -> dict[str, float]:
    window = _phase_window(rows)
    if window is None:
        return {}
    start_ms, end_ms = window
    ue_rows = conn.execute(
        """SELECT ue_id,AVG(dl_th_mbps) value FROM ue_slice_throughput
           WHERE ts_ms BETWEEN ? AND ? AND ue_id!='slice-total' GROUP BY ue_id""",
        (start_ms, end_ms),
    ).fetchall()
    slice_rows = conn.execute(
        """SELECT ts_ms,sd,dl_th_mbps,prb_used,bler,dl_buffer_bytes,wb_cqi,channel_valid FROM network_state
           WHERE ts_ms BETWEEN ? AND ? ORDER BY ts_ms,sd""",
        (start_ms, end_ms),
    ).fetchall()
    throughput_by_slice: dict[str, list[float]] = {}
    prb_by_ts: dict[int, dict[str, float]] = {}
    bler = []
    total_by_ts: dict[int, float] = {}
    buffers = []
    cqi = []
    channel_valid = []
    for row in slice_rows:
        sd = str(row["sd"])
        throughput_by_slice.setdefault(sd, []).append(float(row["dl_th_mbps"] or 0))
        total_by_ts[int(row["ts_ms"])] = total_by_ts.get(int(row["ts_ms"]), 0.0) + float(row["dl_th_mbps"] or 0)
        prb_by_ts.setdefault(int(row["ts_ms"]), {})[sd] = float(row["prb_used"] or 0)
        if row["bler"] is not None:
            bler.append(float(row["bler"]))
        if row["dl_buffer_bytes"] is not None:
            buffers.append(float(row["dl_buffer_bytes"]))
        channel_valid.append(int(row["channel_valid"] or 0))
        if int(row["channel_valid"] or 0) and row["wb_cqi"] is not None:
            cqi.append(float(row["wb_cqi"]))
    shares: dict[str, list[float]] = {}
    for values in prb_by_ts.values():
        total = sum(max(0.0, value) for value in values.values())
        if total <= 0:
            continue
        for sd, value in values.items():
            shares.setdefault(sd, []).append(max(0.0, value) / total)
    kpm = [
        float(row[1]) / cell_prbs for row in conn.execute(
            """SELECT ts_ms,SUM(value) FROM kpm_measurements_raw
               WHERE ts_ms BETWEEN ? AND ? AND measurement='RRU.PrbTotDl'
                 AND reliable=1 AND value IS NOT NULL
               GROUP BY ts_ms""",
            (start_ms, end_ms),
        ).fetchall() if row[1] is not None
    ]
    result = {
        f"{prefix}_ue_jain_fairness": jain([row["value"] for row in ue_rows]),
        f"{prefix}_slice_jain_fairness": jain([
            statistics.mean(values) for values in throughput_by_slice.values()
        ]),
        f"{prefix}_mean_total_dl_th_mbps": statistics.mean(total_by_ts.values()) if total_by_ts else float("nan"),
        f"{prefix}_p5_total_dl_th_mbps": percentile(list(total_by_ts.values()), 0.05),
        f"{prefix}_p50_total_dl_th_mbps": percentile(list(total_by_ts.values()), 0.50),
        f"{prefix}_p95_total_dl_th_mbps": percentile(list(total_by_ts.values()), 0.95),
        f"{prefix}_mean_bler_observed": statistics.mean(bler) if bler else float("nan"),
        f"{prefix}_mean_rlc_buffer_bytes": statistics.mean(buffers) if buffers else float("nan"),
        f"{prefix}_mean_wb_cqi": statistics.mean(cqi) if cqi else float("nan"),
        f"{prefix}_channel_valid_coverage": statistics.mean(channel_valid) if channel_valid else 0.0,
        f"{prefix}_kpm_dl_prb_utilization": statistics.mean(kpm) if kpm else float("nan"),
    }
    for sd in ("0xffffff", "0x123456"):
        key = sd.removeprefix("0x")
        values = throughput_by_slice.get(sd, [])
        result[f"{prefix}_slice_{key}_mean_dl_th_mbps"] = statistics.mean(values) if values else float("nan")
        result[f"{prefix}_slice_{key}_p5_dl_th_mbps"] = percentile(values, 0.05)
        slice_shares = shares.get(sd, [])
        result[f"{prefix}_slice_{key}_mean_prb_share"] = statistics.mean(slice_shares) if slice_shares else float("nan")
    return result


def _traffic_metrics(db_path: Path) -> dict[str, float | str]:
    path = db_path.parent / "traffic_summary.json"
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"iperf_valid_ues": 0.0, "iperf_mean_received_mbps": float("nan"), "iperf_mean_loss_percent": float("nan")}
    rows = [
        item for item in payload.get("ues", {}).values()
        if not item.get("error") and item.get("estimated_received_mbps") is not None
    ]
    if "dynamic_segment_success_rate" in payload:
        burst_success_rate = float(payload["dynamic_segment_success_rate"])
    elif "burst_segment_success_rate" in payload:
        burst_success_rate = float(payload["burst_segment_success_rate"])
    elif len(payload.get("phase_rates", [])) > 1:
        # Legacy dynamic summaries only counted process launches. They cannot
        # prove that container-side burst streams produced interval data.
        burst_success_rate = 0.0
    else:
        burst_success_rate = 1.0
    result = {
        "traffic_scenario": str(payload.get("scenario", "default")),
        "traffic_trace_hash": str(payload.get("trace_hash", "")),
        "traffic_event_success_rate": float(payload.get("event_success_rate", float("nan"))),
        "traffic_event_apply_delay_mean_ms": float(payload.get("event_apply_delay_mean_ms", float("nan"))),
        "traffic_event_apply_delay_max_ms": float(payload.get("event_apply_delay_max_ms", float("nan"))),
        "burst_segment_success_rate": burst_success_rate,
        "dynamic_segment_success_rate": burst_success_rate,
        "iperf_valid_ues": float(len(rows)),
        "iperf_mean_received_mbps": statistics.mean(float(item["estimated_received_mbps"]) for item in rows) if rows else float("nan"),
        "iperf_mean_loss_percent": statistics.mean(float(item["loss_percent"]) for item in rows) if rows else float("nan"),
        "iperf_ue_jain_fairness": jain([float(item["estimated_received_mbps"]) for item in rows]),
    }
    for key, row in payload.get("slices", {}).items():
        suffix = key.split(":", 1)[-1]
        result[f"traffic_slice_{suffix}_offered_mbps"] = float(row.get("mean_offered_mbps", 0))
        result[f"traffic_slice_{suffix}_received_mbps"] = float(row.get("received_mbps", 0))
    return result


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(str(row[1]) == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _async_channel_metrics(conn: sqlite3.Connection, run_id: str, rows: list[sqlite3.Row], spec: dict) -> dict[str, float]:
    training = [row for row in rows if row["phase"] == "training"]
    tick_rows = []
    if _table_exists(conn, "controller_ticks"):
        tick_rows = conn.execute(
            """SELECT * FROM controller_ticks WHERE run_id=?
                 AND phase IN ('training','intent_switch','intent1_eval','intent2_eval')
                ORDER BY tick_id""",
            (run_id,),
        ).fetchall()
    action_times = (
        [int(row["action_ts_ms"]) for row in tick_rows if int(row["action_issued"])]
        if tick_rows else [int(row["action_ts_ms"]) for row in training]
    )
    intervals = [float(current - previous) for previous, current in zip(action_times, action_times[1:])]
    jitters = [float(row["jitter_ms"]) for row in tick_rows]
    expected_period_ms = float(spec.get("control_period_ms", 100))
    actions = [json.loads(row["action_json"]) for row in training]
    swap_latencies = [
        float(action["actor_swap_ms"]) for action in actions
        if action.get("actor_swap_ms") is not None
    ]
    serving_versions = [int(action.get("serving_actor_version", 0)) for action in actions]
    result = {
        "controller_tick_mean_ms": statistics.mean(jitters) if jitters else float("nan"),
        "controller_tick_p95_ms": percentile(jitters, 0.95),
        "controller_tick_p99_ms": percentile(jitters, 0.99),
        "fresh_state_action_interval_mean_ms": statistics.mean(intervals) if intervals else float("nan"),
        "fresh_state_action_interval_p95_ms": percentile(intervals, 0.95),
        "fresh_state_action_interval_p99_ms": percentile(intervals, 0.99),
        "controller_stale_skip_rate": (
            sum(str(row["skip_reason"] or "") in ("no_state", "stale_age", "state_not_advanced") for row in tick_rows)
            / len(tick_rows) if tick_rows else float("nan")
        ),
        "controller_missed_tick_rate": (
            sum(int(row["elapsed_periods"]) > 1 for row in tick_rows) / len(tick_rows)
            if tick_rows else (
                sum(value > 1.5 * expected_period_ms for value in intervals) / len(intervals)
                if intervals else float("nan")
            )
        ),
        "actor_swap_count": float(len(swap_latencies)),
        "actor_swap_max_ms": max(swap_latencies) if swap_latencies else float("nan"),
        "serving_actor_versions_seen": float(len(set(serving_versions))),
    }
    for phase in ("intent1_eval", "intent2_eval"):
        versions = {
            int(json.loads(row["action_json"]).get("serving_actor_version", 0))
            for row in rows if row["phase"] == phase
        }
        result[f"{phase}_actor_versions"] = float(len(versions))

    if _table_exists(conn, "ddpg_replay_transitions"):
        replay = conn.execute(
            """SELECT COUNT(*) total,COALESCE(SUM(transition_valid),0) valid,
                      AVG(created_ts_ms-next_state_ts_ms) replay_age_ms
                 FROM ddpg_replay_transitions WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        result.update({
            "async_replay_rows": float(replay["total"] or 0),
            "async_valid_replay_rows": float(replay["valid"] or 0),
            "async_replay_insert_age_ms": float(replay["replay_age_ms"] or 0),
        })
    if _table_exists(conn, "ddpg_runtime_state"):
        runtime = conn.execute("SELECT * FROM ddpg_runtime_state WHERE run_id=?", (run_id,)).fetchone()
        if runtime:
            for column, key in (
                ("learner_cursor", "learner_cursor"),
                ("replay_valid_count", "learner_replay_valid_count"),
                ("pending_updates", "learner_pending_updates"),
                ("learner_train_steps", "learner_train_steps"),
                ("learner_actor_updates", "learner_actor_updates"),
            ):
                if column in runtime.keys():
                    result[key] = float(runtime[column] or 0)
    if _table_exists(conn, "ddpg_actor_versions"):
        versions = conn.execute(
            """SELECT COUNT(*) total,COALESCE(SUM(accepted),0) accepted,
                      MAX(CASE WHEN accepted=1 THEN version END) latest
                 FROM ddpg_actor_versions WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        result.update({
            "actor_candidates": float(versions["total"] or 0),
            "actor_versions_accepted": float(versions["accepted"] or 0),
            "actor_versions_rejected": float((versions["total"] or 0) - (versions["accepted"] or 0)),
            "latest_actor_version": float(versions["latest"] or 0),
        })
    if _table_exists(conn, "ddpg_learner_updates"):
        updates = conn.execute(
            """SELECT COUNT(*) count,MIN(ts_ms) first_ts,MAX(ts_ms) last_ts,
                      AVG(td_error) td_error,AVG(ABS(predicted_q-target_q)) q_gap,
                      AVG(pending_updates) queue_depth,MAX(replay_size) replay_size
                 FROM ddpg_learner_updates WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        span_s = max(0.001, (float(updates["last_ts"] or 0) - float(updates["first_ts"] or 0)) / 1000.0)
        result.update({
            "learner_updates": float(updates["count"] or 0),
            "learner_update_rate_hz": float(updates["count"] or 0) / span_s if updates["count"] else 0.0,
            "learner_mean_td_error": float(updates["td_error"] or 0),
            "learner_mean_q_target_gap": float(updates["q_gap"] or 0),
            "learner_mean_queue_depth": float(updates["queue_depth"] or 0),
            "learner_max_replay_size": float(updates["replay_size"] or 0),
        })
    if not _table_exists(conn, "channel_events"):
        return result
    events = conn.execute(
        "SELECT * FROM channel_events WHERE run_id=? ORDER BY planned_ts_ms,ue_id", (run_id,)
    ).fetchall()
    if not events:
        result.update({
            "channel_events": 0.0, "channel_command_success_rate": float("nan"),
            "channel_apply_delay_p95_ms": float("nan"), "channel_trace_count": 0.0,
            "channel_sla_recovery_mean_s": float("nan"),
        })
        return result
    delays = [
        float(row["applied_ts_ms"] - row["planned_ts_ms"])
        for row in events if row["applied_ts_ms"] is not None
    ]
    result.update({
        "channel_events": float(len(events)),
        "channel_command_success_rate": sum(int(row["command_success"]) for row in events) / len(events),
        "channel_apply_delay_p95_ms": percentile(delays, 0.95),
        "channel_trace_count": float(len({row["trace_hash"] for row in events})),
        "channel_poor_event_rate": sum(row["channel_state"] == "poor" for row in events) / len(events),
    })
    by_change = {}
    for row in events:
        by_change.setdefault((row["phase"], int(row["event_index"])), []).append(row)
    recoveries = []
    for (phase, _), event_rows in by_change.items():
        applied = max(int(row["applied_ts_ms"] or row["planned_ts_ms"]) for row in event_rows)
        phase_rows = [row for row in rows if row["phase"] == phase and int(row["next_state_ts_ms"]) >= applied]
        consecutive = 0
        for row in phase_rows:
            satisfied = bool(json.loads(row["reward_components_json"]).get("intent_satisfied", False))
            consecutive = consecutive + 1 if satisfied else 0
            if consecutive >= 5:
                recoveries.append((int(row["next_state_ts_ms"]) - applied) / 1000.0)
                break
    result["channel_sla_recovery_mean_s"] = statistics.mean(recoveries) if recoveries else float("nan")
    return result


def _five_ue_coverage(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> float:
    window = _phase_window(rows)
    if window is None:
        return 0.0
    grouped = conn.execute(
        """SELECT ts_ms,SUM(ue_count) ue_count FROM network_state
             WHERE ts_ms BETWEEN ? AND ? GROUP BY ts_ms ORDER BY ts_ms""",
        window,
    ).fetchall()
    if not grouped:
        return 0.0
    return sum(int(row["ue_count"] or 0) == 5 for row in grouped) / len(grouped)


def _traffic_event_metrics(
    conn: sqlite3.Connection,
    run_id: str,
    rows: list[sqlite3.Row],
) -> dict[str, float | str]:
    if not _table_exists(conn, "traffic_events"):
        return {"traffic_events": 0.0, "traffic_step_sla_recovery_mean_s": float("nan")}
    events = conn.execute(
        """SELECT planned_ts_ms,MIN(applied_ts_ms) applied_ts_ms,
                  AVG(applied_ts_ms-planned_ts_ms) delay_ms,
                  MIN(success) success,MIN(trace_hash) trace_hash
             FROM traffic_events WHERE run_id=?
            GROUP BY planned_ts_ms ORDER BY planned_ts_ms""",
        (run_id,),
    ).fetchall()
    recoveries = []
    for event in events[1:]:
        applied = int(event["applied_ts_ms"])
        candidates = [row for row in rows if int(row["next_state_ts_ms"]) >= applied]
        consecutive = 0
        for row in candidates:
            components = json.loads(row["reward_components_json"])
            satisfied = bool(components.get("intent_satisfied", components.get("normalized_sla_deficit", 1) == 0))
            consecutive = consecutive + 1 if satisfied else 0
            if consecutive >= 5:
                recoveries.append(max(0.0, (int(row["next_state_ts_ms"]) - applied) / 1000.0))
                break
            if int(row["next_state_ts_ms"]) - applied > 10000:
                break
    return {
        "traffic_events": float(len(events)),
        "traffic_trace_count": float(len({str(row["trace_hash"]) for row in events})),
        "traffic_event_success_rate_db": (
            sum(int(row["success"] or 0) for row in events) / len(events) if events else float("nan")
        ),
        "traffic_event_apply_delay_mean_ms_db": (
            statistics.mean(float(row["delay_ms"] or 0) for row in events) if events else float("nan")
        ),
        "traffic_step_sla_recovery_mean_s": statistics.mean(recoveries) if recoveries else float("nan"),
        "traffic_step_recovery_coverage": len(recoveries) / max(1, len(events) - 1),
    }


def collect_run(db_path: Path) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    results = []
    for run in conn.execute("SELECT * FROM experiment_runs WHERE status IN ('complete','degraded')"):
        spec = json.loads(run["config_json"])
        cell_prbs = float(spec.get("cell_prbs", 106))
        rows = conn.execute("SELECT * FROM experiment_steps WHERE run_id=? AND phase != 'calibration' ORDER BY step", (run["run_id"],)).fetchall()
        training_rows = [row for row in rows if row["phase"] == "training"]
        evaluation_rows = [row for row in rows if row["phase"] == "intent1_eval"]
        reverse_rows = [row for row in rows if row["phase"] == "intent2_eval"]
        metrics = _step_metrics(evaluation_rows or rows)
        early_metrics = _step_metrics(training_rows[:300])
        training_metrics = _step_metrics(training_rows)
        metrics["early_sla_violation_rate"] = early_metrics["early_sla_violation_rate"]
        metrics["early_cumulative_reward"] = early_metrics["early_cumulative_reward"]
        metrics["training_steps_to_90pct_final"] = training_metrics["steps_to_90pct_final"]
        for key, value in training_metrics.items():
            metrics[f"training_{key}"] = value
        recovery = float("nan")
        consecutive = 0
        for index, row in enumerate(reverse_rows):
            deficit = json.loads(row["reward_components_json"])["normalized_sla_deficit"]
            consecutive = consecutive + 1 if deficit == 0 else 0
            if consecutive >= 5:
                recovery = float(index - 4)
                break
        metrics["intent_switch_recovery_steps"] = recovery
        metrics.update(
            {
                "run_id": run["run_id"], "arm": run["arm"], "seed": int(run["seed"]),
                "scenario": str(run["scenario"] if "scenario" in run.keys() else spec.get("traffic_scenario", {}).get("id", "default")),
                "run_status": str(run["status"]),
                "training_steps": float(len(training_rows)),
                "intent1_eval_steps": float(len(evaluation_rows)),
                "intent2_eval_steps": float(len(reverse_rows)),
                "offered_load_mbps_per_ue": float(spec.get("offered_load_mbps_per_ue", 100)),
                "protocol_version": float(spec.get("protocol_version", 2)),
            }
        )
        intent1_metrics = _step_metrics(evaluation_rows)
        intent2_metrics = _step_metrics(reverse_rows)
        for key, value in intent1_metrics.items():
            metrics[f"intent1_{key}"] = value
        for key, value in intent2_metrics.items():
            metrics[f"intent2_{key}"] = value
        metrics.update(_observed_metrics(conn, evaluation_rows, "intent1", cell_prbs))
        metrics.update(_observed_metrics(conn, reverse_rows, "intent2", cell_prbs))
        metrics.update(_async_channel_metrics(conn, run["run_id"], rows, spec))
        metrics["five_ue_coverage"] = _five_ue_coverage(conn, rows)
        traffic_metrics = _traffic_metrics(db_path)
        metrics.update(traffic_metrics)
        metrics["primary_comparison"] = float(
            run["status"] == "complete"
            and metrics["five_ue_coverage"] >= float(spec.get("primary_five_ue_coverage", 0.9))
            and float(metrics.get("dynamic_segment_success_rate", 0)) >= float(
                spec.get("min_dynamic_segment_success_rate", spec.get("min_burst_segment_success_rate", 0.95))
            )
        )
        metrics.update(_traffic_event_metrics(conn, run["run_id"], rows))
        results.append(metrics)
    conn.close()
    return results


def paired_bootstrap(rows: list[dict], metric: str, arm_a: str, arm_b: str, samples: int = 10000) -> dict:
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], {})[row["arm"]] = row
    diffs = []
    for pair in by_seed.values():
        if arm_a not in pair or arm_b not in pair or metric not in pair[arm_a] or metric not in pair[arm_b]:
            continue
        value_a = float(pair[arm_a][metric])
        value_b = float(pair[arm_b][metric])
        if math.isfinite(value_a) and math.isfinite(value_b):
            diffs.append(value_a - value_b)
    if not diffs:
        return {"mean_difference": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = random.Random(42)
    means = [statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(samples)]
    return {
        "mean_difference": statistics.mean(diffs),
        "ci_low": percentile(means, 0.025),
        "ci_high": percentile(means, 0.975),
        "n": len(diffs),
    }


def _bootstrap_mean_ci(values: list[float], samples: int = 5000) -> tuple[float, float, float]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return float("nan"), float("nan"), float("nan")
    mean = statistics.mean(clean)
    if len(clean) == 1:
        return mean, mean, mean
    rng = random.Random(42)
    means = [statistics.mean(rng.choice(clean) for _ in clean) for _ in range(samples)]
    return mean, percentile(means, 0.025), percentile(means, 0.975)


def write_learning_curves(db_paths: list[Path], output_dir: Path) -> None:
    curve_rows = []
    for db_path in db_paths:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        scenario_sql = "scenario" if _column_exists(conn, "experiment_runs", "scenario") else "'default' AS scenario"
        for run in conn.execute(
            f"SELECT run_id,arm,seed,{scenario_sql} FROM experiment_runs WHERE status IN ('complete','degraded')"
        ):
            updates = {}
            if _table_exists(conn, "ddpg_learner_updates"):
                updates = {
                    int(row["train_step"]): row for row in conn.execute(
                        "SELECT * FROM ddpg_learner_updates WHERE run_id=? ORDER BY train_step", (run["run_id"],)
                    )
                }
            rewards = []
            violations = []
            for row in conn.execute(
                """SELECT step,reward,reward_components_json,action_json FROM experiment_steps
                     WHERE run_id=? AND phase='training' ORDER BY step""",
                (run["run_id"],),
            ):
                components = json.loads(row["reward_components_json"])
                action = json.loads(row["action_json"])
                rewards.append(float(components.get("raw_reward", row["reward"])))
                violations.append(float(components.get("normalized_sla_deficit", 0) > 0))
                window = min(100, len(rewards))
                learner = updates.get(int(row["step"]))
                ddpg = action.get("ddpg_action", {})
                fused = action.get("fused_action", {})
                llm = action.get("llm_action", {})
                normalization = action.get("state_normalization", {})
                curve_rows.append({
                    "scenario": str(run["scenario"]), "arm": run["arm"], "seed": int(run["seed"]),
                    "step": int(row["step"]),
                    "raw_reward": rewards[-1],
                    "scaled_reward": float(components.get("scaled_reward", row["reward"])),
                    "reward_10s_rolling": statistics.mean(rewards[-window:]),
                    "sla_violation_10s_rolling": statistics.mean(violations[-window:]),
                    "actor_output": ddpg.get("actor_output"),
                    "slice_a_prbs": fused.get("slice_a_prbs"),
                    "llm_target_ratio": (llm.get("prb_ratio") or {}).get("1:ffffff"),
                    "ddpg_candidate_ratio": (ddpg.get("prb_ratio") or {}).get("1:ffffff"),
                    "applied_ratio": (fused.get("prb_ratio") or {}).get("1:ffffff"),
                    "fusion_weight": action.get("ddpg_weight"),
                    "state_mean_abs": statistics.mean(abs(float(v)) for v in normalization.get("mean", [])) if normalization.get("mean") else None,
                    "state_std_mean": statistics.mean(float(v) for v in normalization.get("std", [])) if normalization.get("std") else None,
                    "critic_loss": learner["critic_loss"] if learner else None,
                    "td_error": learner["td_error"] if learner else None,
                    "predicted_q": learner["predicted_q"] if learner else None,
                    "target_q": learner["target_q"] if learner else None,
                    "bc_loss": learner["bc_loss"] if learner else None,
                    "bc_weight": learner["bc_weight"] if learner else None,
                    "replay_size": learner["replay_size"] if learner else None,
                    "learner_queue_depth": learner["pending_updates"] if learner else None,
                })
        conn.close()
    path = output_dir / "ddpg_learning_curves.csv"
    fields = [
        "scenario", "arm", "seed", "step", "raw_reward", "scaled_reward", "reward_10s_rolling",
        "sla_violation_10s_rolling", "actor_output", "slice_a_prbs", "llm_target_ratio",
        "ddpg_candidate_ratio", "applied_ratio", "fusion_weight", "state_mean_abs", "state_std_mean",
        "critic_loss", "td_error", "predicted_q", "target_q", "bc_loss", "bc_weight", "replay_size",
        "learner_queue_depth",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(curve_rows)
    if not curve_rows:
        return
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return
    for scenario in sorted({row["scenario"] for row in curve_rows}):
        subset = [row for row in curve_rows if row["scenario"] == scenario]
        figure, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
        series = [
            ("reward_10s_rolling", "Raw reward (10 s mean)"),
            ("sla_violation_10s_rolling", "SLA violation (10 s rate)"),
            ("actor_output", "Actor output"),
            ("slice_a_prbs", "Slice A PRBs"),
            ("td_error", "TD error"),
            ("learner_queue_depth", "Learner queue depth"),
        ]
        for axis, (metric, label) in zip(axes.flat, series):
            for arm in ("llm_guided_ddpg", "ddpg_only"):
                by_step = {}
                for row in subset:
                    value = row.get(metric)
                    if row["arm"] == arm and value is not None and math.isfinite(float(value)):
                        by_step.setdefault(int(row["step"]), []).append(float(value))
                steps = sorted(by_step)
                if not steps:
                    continue
                means = [statistics.mean(by_step[step]) for step in steps]
                half_widths = [
                    1.96 * statistics.stdev(by_step[step]) / math.sqrt(len(by_step[step]))
                    if len(by_step[step]) > 1 else 0.0
                    for step in steps
                ]
                lows = [mean - half for mean, half in zip(means, half_widths)]
                highs = [mean + half for mean, half in zip(means, half_widths)]
                axis.plot(steps, means, label=arm)
                axis.fill_between(steps, lows, highs, alpha=0.15)
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
        axes[0, 0].legend(loc="best")
        axes[-1, 0].set_xlabel("Training step")
        axes[-1, 1].set_xlabel("Training step")
        figure.suptitle(f"DDPG training: {scenario} (seed envelope)")
        figure.tight_layout()
        figure.savefig(output_dir / f"{scenario}_ddpg_learning.png", dpi=160)
        figure.savefig(output_dir / f"{scenario}_ddpg_learning.svg")
        plt.close(figure)


def write_traffic_event_aligned(db_paths: list[Path], output_dir: Path) -> None:
    aligned = []
    for db_path in db_paths:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        if not _table_exists(conn, "traffic_events"):
            conn.close()
            continue
        scenario_sql = "scenario" if _column_exists(conn, "experiment_runs", "scenario") else "'default' AS scenario"
        for run in conn.execute(
            f"SELECT run_id,arm,seed,{scenario_sql} FROM experiment_runs WHERE status IN ('complete','degraded')"
        ):
            events = conn.execute(
                """SELECT planned_ts_ms,MIN(applied_ts_ms) applied_ts_ms,MIN(phase_index) phase_index
                     FROM traffic_events WHERE run_id=? GROUP BY planned_ts_ms ORDER BY planned_ts_ms""",
                (run["run_id"],),
            ).fetchall()[1:]
            steps = conn.execute(
                "SELECT action_ts_ms,action_json,reward_components_json,phase FROM experiment_steps WHERE run_id=? ORDER BY action_ts_ms",
                (run["run_id"],),
            ).fetchall()
            step_times = [int(row["action_ts_ms"]) for row in steps]
            for event_index, event in enumerate(events):
                event_ms = int(event["applied_ts_ms"])
                network = conn.execute(
                    """SELECT ((ts_ms-?)/250)*250 delta_ms,sd,
                              AVG(dl_th_mbps) dl_th_mbps,AVG(dl_buffer_bytes) dl_buffer_bytes,
                              AVG(prb_used) prb_used
                         FROM network_state WHERE ts_ms BETWEEN ? AND ?
                        GROUP BY delta_ms,sd ORDER BY delta_ms,sd""",
                    (event_ms, event_ms - 1000, event_ms + 3000),
                ).fetchall()
                for state in network:
                    target = event_ms + int(state["delta_ms"])
                    position = bisect.bisect_right(step_times, target) - 1
                    action = json.loads(steps[position]["action_json"]) if position >= 0 else {}
                    ratio = (action.get("fused_action", {}).get("prb_ratio", {}) or {}).get(
                        "1:ffffff" if str(state["sd"]) == "0xffffff" else "1:123456"
                    )
                    aligned.append({
                        "scenario": str(run["scenario"]), "arm": run["arm"], "seed": int(run["seed"]),
                        "event_index": event_index, "traffic_phase": int(event["phase_index"]),
                        "event_ts_ms": event_ms, "delta_ms": int(state["delta_ms"]), "sd": str(state["sd"]),
                        "dl_th_mbps": float(state["dl_th_mbps"] or 0),
                        "dl_buffer_bytes": float(state["dl_buffer_bytes"] or 0),
                        "prb_used": float(state["prb_used"] or 0),
                        "commanded_prb_ratio": ratio,
                        "control_phase": steps[position]["phase"] if position >= 0 else None,
                        "priority_slice": (
                            json.loads(steps[position]["reward_components_json"]).get("priority_slice")
                            if position >= 0 else None
                        ),
                    })
        conn.close()
    fields = [
        "scenario", "arm", "seed", "event_index", "traffic_phase", "event_ts_ms", "delta_ms", "sd",
        "dl_th_mbps", "dl_buffer_bytes", "prb_used", "commanded_prb_ratio", "control_phase", "priority_slice",
    ]
    with (output_dir / "traffic_event_aligned.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aligned)
    phase_metrics = []
    grouped = {}
    for row in aligned:
        key = (
            row["scenario"], row["arm"], row["seed"], row["traffic_phase"],
            row["control_phase"], row["priority_slice"], row["sd"],
        )
        grouped.setdefault(key, []).append(row)
    for key, group in grouped.items():
        phase_metrics.append({
            "scenario": key[0], "arm": key[1], "seed": key[2], "traffic_phase": key[3],
            "control_phase": key[4], "priority_slice": key[5], "sd": key[6], "samples": len(group),
            "mean_dl_th_mbps": statistics.mean(row["dl_th_mbps"] for row in group),
            "p5_dl_th_mbps": percentile([row["dl_th_mbps"] for row in group], 0.05),
            "mean_dl_buffer_bytes": statistics.mean(row["dl_buffer_bytes"] for row in group),
            "mean_prb_used": statistics.mean(row["prb_used"] for row in group),
            "mean_commanded_prb_ratio": statistics.mean(float(row["commanded_prb_ratio"] or 0) for row in group),
        })
    phase_fields = [
        "scenario", "arm", "seed", "traffic_phase", "control_phase", "priority_slice", "sd", "samples",
        "mean_dl_th_mbps", "p5_dl_th_mbps", "mean_dl_buffer_bytes", "mean_prb_used",
        "mean_commanded_prb_ratio",
    ]
    with (output_dir / "traffic_phase_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=phase_fields)
        writer.writeheader()
        writer.writerows(phase_metrics)
    if not aligned:
        return
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return
    for scenario in sorted({row["scenario"] for row in aligned}):
        figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        for arm in ("llm_guided_ddpg", "llm_only", "ddpg_only"):
            subset = [row for row in aligned if row["scenario"] == scenario and row["arm"] == arm]
            by_delta = {}
            for row in subset:
                by_delta.setdefault(row["delta_ms"], []).append(row)
            x = sorted(by_delta)
            if not x:
                continue
            axes[0].plot(x, [statistics.mean(v["dl_th_mbps"] for v in by_delta[t]) for t in x], label=arm)
            axes[1].plot(x, [statistics.mean(v["dl_buffer_bytes"] for v in by_delta[t]) for t in x], label=arm)
            axes[2].plot(x, [statistics.mean(float(v["commanded_prb_ratio"] or 0) for v in by_delta[t]) for t in x], label=arm)
        axes[0].set_ylabel("Slice DL TH (Mbps)")
        axes[1].set_ylabel("RLC buffer (bytes)")
        axes[2].set_ylabel("Commanded PRB (%)")
        axes[2].set_xlabel("Time from traffic phase switch (ms)")
        for axis in axes:
            axis.axvline(0, color="#333", linestyle="--", linewidth=1)
            axis.grid(alpha=0.25)
        axes[0].legend(loc="best")
        figure.suptitle(f"Traffic-event aligned response: {scenario}")
        figure.tight_layout()
        figure.savefig(output_dir / f"{scenario}_traffic_event_response.png", dpi=160)
        figure.savefig(output_dir / f"{scenario}_traffic_event_response.svg")
        plt.close(figure)


def write_outputs(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "run_metrics.csv"
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        # Compatibility for older analysis consumers.
        (output_dir / "metrics.csv").write_text(csv_path.read_text())

    def finite_mean(group: list[dict], key: str) -> float:
        values = [float(row[key]) for row in group if key in row and isinstance(row[key], (int, float)) and math.isfinite(float(row[key]))]
        return statistics.mean(values) if values else float("nan")

    primary = [row for row in rows if float(row.get("primary_comparison", 0)) == 1.0]
    scenarios = sorted({str(row.get("scenario", "default")) for row in rows})
    arms = ["llm_guided_ddpg", "llm_only", "ddpg_only"]
    summary_metrics = [
        "early_sla_violation_rate", "early_cumulative_reward",
        "intent1_intent_satisfaction_rate", "intent2_intent_satisfaction_rate",
        "intent1_mean_total_dl_th_mbps", "intent2_mean_total_dl_th_mbps",
        "intent1_protected_p5_dl_th_mbps", "intent2_protected_p5_dl_th_mbps",
        "traffic_step_sla_recovery_mean_s", "iperf_mean_received_mbps",
        "iperf_mean_loss_percent", "five_ue_coverage",
        "training_actor_saturation_rate", "learner_mean_td_error",
    ]
    summary_rows = []
    for scenario in scenarios:
        for arm in arms:
            group = [row for row in primary if row.get("scenario") == scenario and row.get("arm") == arm]
            if not group:
                continue
            item = {"scenario": scenario, "arm": arm, "runs": len(group)}
            for metric in summary_metrics:
                item[metric] = finite_mean(group, metric)
            summary_rows.append(item)
    with (output_dir / "scenario_arm_summary.csv").open("w", newline="") as handle:
        fieldnames = ["scenario", "arm", "runs"] + summary_metrics
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    pair_defs = [
        ("llm_guided_ddpg", "ddpg_only"),
        ("llm_guided_ddpg", "llm_only"),
        ("llm_only", "ddpg_only"),
    ]
    comparison_metrics = [
        "early_sla_violation_rate", "early_cumulative_reward",
        "intent1_intent_satisfaction_rate", "intent2_intent_satisfaction_rate",
        "intent1_mean_total_dl_th_mbps", "intent2_mean_total_dl_th_mbps",
        "traffic_step_sla_recovery_mean_s", "intent1_sla_deficit_auc", "intent2_sla_deficit_auc",
    ]
    comparison_rows = []
    for scenario in scenarios:
        subset = [row for row in primary if row.get("scenario") == scenario]
        for arm_a, arm_b in pair_defs:
            for metric in comparison_metrics:
                result = paired_bootstrap(subset, metric, arm_a, arm_b)
                comparison_rows.append({
                    "scenario": scenario, "arm_a": arm_a, "arm_b": arm_b, "metric": metric,
                    **result,
                })
    with (output_dir / "paired_comparisons.csv").open("w", newline="") as handle:
        fields = ["scenario", "arm_a", "arm_b", "metric", "mean_difference", "ci_low", "ci_high", "n"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison_rows)
    (output_dir / "paired_bootstrap.json").write_text(json.dumps(comparison_rows, indent=2, allow_nan=True) + "\n")

    def scenario_report(scenario: str) -> list[str]:
        all_rows = [row for row in rows if row.get("scenario") == scenario]
        report_rows = [row for row in primary if row.get("scenario") == scenario]
        degraded = len(all_rows) - len(report_rows)
        lines = [
            f"# Traffic Scenario: {scenario}", "",
            "Only runs with at least 90% five-UE coverage enter the primary paired comparison.", "",
            f"Primary runs: {len(report_rows)}; degraded/audit-only runs: {degraded}.", "",
            "| Arm | Runs | Intent 1 satisfaction | Intent 2 satisfaction | I1 total TH | I2 total TH | Early SLA violation | Early reward AUC | Traffic recovery |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in arms:
            group = [row for row in report_rows if row["arm"] == arm]
            if not group:
                continue
            lines.append(
                f"| {arm} | {len(group)} | {finite_mean(group, 'intent1_intent_satisfaction_rate'):.4f} | "
                f"{finite_mean(group, 'intent2_intent_satisfaction_rate'):.4f} | "
                f"{finite_mean(group, 'intent1_mean_total_dl_th_mbps'):.3f} | "
                f"{finite_mean(group, 'intent2_mean_total_dl_th_mbps'):.3f} | "
                f"{finite_mean(group, 'early_sla_violation_rate'):.4f} | "
                f"{finite_mean(group, 'early_cumulative_reward'):.3f} | "
                f"{finite_mean(group, 'traffic_step_sla_recovery_mean_s'):.3f} s |"
            )
        lines.extend(["", "## Paired Comparisons", ""])
        for item in comparison_rows:
            if item["scenario"] != scenario:
                continue
            lines.append(
                f"- `{item['arm_a']} - {item['arm_b']}` / `{item['metric']}`: "
                f"{item['mean_difference']:.4f}, 95% CI [{item['ci_low']:.4f}, {item['ci_high']:.4f}], n={item['n']}"
            )
        return lines

    report = [
        "# Five-UE LLM-hRIC Traffic Scenario Results", "",
        "The three traffic scenarios are analyzed independently. Cross-scenario claims use equal-weight macro averages, not pooled windows.", "",
    ]
    for scenario in scenarios:
        lines = scenario_report(scenario)
        scenario_dir = output_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        (scenario_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
        report.extend(lines + [""])
    report.extend(["## Macro Average", "", "Each available scenario contributes one equal-weight arm mean.", ""])
    for arm in arms:
        arm_summaries = [row for row in summary_rows if row["arm"] == arm]
        if arm_summaries:
            report.append(
                f"- `{arm}`: intent satisfaction="
                f"{statistics.mean((row['intent1_intent_satisfaction_rate'] + row['intent2_intent_satisfaction_rate']) / 2 for row in arm_summaries):.4f}, "
                f"total DL TH={statistics.mean((row['intent1_mean_total_dl_th_mbps'] + row['intent2_mean_total_dl_th_mbps']) / 2 for row in arm_summaries):.3f} Mbps"
            )
    (output_dir / "REPORT.md").write_text("\n".join(report) + "\n")


def write_comparison_plots(rows: list[dict], output_dir: Path) -> None:
    if not rows:
        return
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return

    arm_order = ["llm_guided_ddpg", "llm_only", "ddpg_only"]
    colors = ["#e8684a", "#61d9a0", "#f6bd16"]
    for scenario in sorted({str(row.get("scenario", "default")) for row in rows}):
        primary = [
            row for row in rows
            if str(row.get("scenario", "default")) == scenario and float(row.get("primary_comparison", 0)) == 1
        ]
        grouped = {arm: [row for row in primary if row["arm"] == arm] for arm in arm_order}
        if not any(grouped.values()):
            continue

        def draw_metric(axis, metric: str, title: str, ylabel: str, percent: bool = False) -> None:
            summaries = [_bootstrap_mean_ci([row[metric] for row in grouped[arm] if metric in row]) for arm in arm_order]
            means = [item[0] for item in summaries]
            errors = [
                [max(0.0, item[0] - item[1]) if math.isfinite(item[0]) else 0 for item in summaries],
                [max(0.0, item[2] - item[0]) if math.isfinite(item[0]) else 0 for item in summaries],
            ]
            axis.bar(range(len(arm_order)), means, color=colors, yerr=errors, capsize=4)
            axis.set_title(title)
            axis.set_ylabel(ylabel)
            axis.set_xticks(range(len(arm_order)), [name.replace("_", "\n") for name in arm_order])
            if percent:
                axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.25)

        figure, axes = plt.subplots(2, 3, figsize=(15, 8))
        draw_metric(axes[0, 0], "early_sla_violation_rate", "Early SLA violation", "Fraction", True)
        draw_metric(axes[0, 1], "early_cumulative_reward", "Early reward AUC", "Reward")
        draw_metric(axes[0, 2], "intent1_mean_total_dl_th_mbps", "Intent 1 total DL TH", "Mbps")
        draw_metric(axes[1, 0], "intent1_intent_satisfaction_rate", "Intent 1 satisfaction", "Fraction", True)
        draw_metric(axes[1, 1], "traffic_step_sla_recovery_mean_s", "Traffic-step recovery", "Seconds")
        draw_metric(axes[1, 2], "intent2_intent_satisfaction_rate", "Intent 2 satisfaction", "Fraction", True)
        figure.suptitle(f"Five-UE policy comparison: {scenario} (seed 95% interval)")
        figure.tight_layout()
        figure.savefig(output_dir / f"{scenario}_performance_comparison.png", dpi=160)
        figure.savefig(output_dir / f"{scenario}_performance_comparison.svg")
        plt.close(figure)


def write_plots(db_paths: list[Path], output_dir: Path) -> None:
    trajectories: dict[str, list[tuple[int, float, float, float]]] = {}
    for db_path in db_paths:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        for run in conn.execute("SELECT run_id,arm FROM experiment_runs WHERE status='complete'"):
            for row in conn.execute("SELECT step,reward,reward_components_json,action_json FROM experiment_steps WHERE run_id=? AND phase='training' ORDER BY step", (run["run_id"],)):
                components = json.loads(row["reward_components_json"])
                action = json.loads(row["action_json"])
                ratio = action.get("fused_action", {}).get("prb_ratio", {}).get("1:ffffff", 0)
                trajectories.setdefault(run["arm"], []).append(
                    (int(row["step"]), float(row["reward"]), float(components["normalized_sla_deficit"] > 0), float(ratio))
                )
        conn.close()
    if not trajectories:
        return
    colors = {"static_equal": "#5b8ff9", "llm_only": "#61d9a0", "ddpg_only": "#f6bd16", "llm_guided_ddpg": "#e8684a"}
    panels = [("Reward", 1), ("SLA violation", 2), ("PRB 1:ffffff", 3)]
    width, height, left, right = 1000, 900, 80, 30
    panel_height = 240
    max_step = max(step for values in trajectories.values() for step, *_ in values) or 1
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    for panel_index, (label, value_index) in enumerate(panels):
        top = 50 + panel_index * 275
        all_values = [item[value_index] for values in trajectories.values() for item in values]
        low = min(all_values) if value_index == 1 else 0.0
        high = max(all_values) if value_index == 1 else (1.0 if value_index == 2 else 100.0)
        if high <= low:
            high = low + 1.0
        svg.append(f'<text x="{left}" y="{top - 12}" font-family="sans-serif" font-size="18">{label}</text>')
        svg.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + panel_height}" stroke="#333"/>')
        svg.append(f'<line x1="{left}" y1="{top + panel_height}" x2="{width - right}" y2="{top + panel_height}" stroke="#333"/>')
        for arm, values in sorted(trajectories.items()):
            by_step = {}
            for item in values:
                by_step.setdefault(item[0], []).append(item[value_index])
            points = []
            for step in sorted(by_step):
                x = left + step / max_step * (width - left - right)
                value = statistics.mean(by_step[step])
                y = top + panel_height - (value - low) / (high - low) * panel_height
                points.append(f"{x:.1f},{y:.1f}")
            svg.append(f'<polyline fill="none" stroke="{colors.get(arm, "#666")}" stroke-width="2" points="{" ".join(points)}"/>')
    legend_x = left
    for arm in sorted(trajectories):
        svg.append(f'<rect x="{legend_x}" y="{height - 35}" width="14" height="14" fill="{colors.get(arm, "#666")}"/>')
        svg.append(f'<text x="{legend_x + 20}" y="{height - 23}" font-family="sans-serif" font-size="13">{arm}</text>')
        legend_x += 210
    svg.append('</svg>')
    (output_dir / "learning_and_policy_trajectories.svg").write_text("\n".join(svg) + "\n")

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return
    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for arm, values in sorted(trajectories.items()):
        by_step = {}
        for step, reward, violation, ratio in values:
            by_step.setdefault(step, []).append((reward, violation, ratio))
        steps = sorted(by_step)
        axes[0].plot(steps, [statistics.mean(v[0] for v in by_step[s]) for s in steps], label=arm)
        axes[1].plot(steps, [statistics.mean(v[1] for v in by_step[s]) for s in steps], label=arm)
        axes[2].plot(steps, [statistics.mean(v[2] for v in by_step[s]) for s in steps], label=arm)
    axes[0].set_ylabel("Reward")
    axes[1].set_ylabel("SLA violation")
    axes[2].set_ylabel("PRB 1:ffffff")
    axes[2].set_xlabel("Training step")
    axes[0].legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_dir / "learning_and_policy_trajectories.png", dpi=150)
    plt.close(figure)


def write_v3_diagnostics(db_paths: list[Path], output_dir: Path) -> None:
    values: dict[str, list[tuple[int, float, float, float, float]]] = {}
    state_stats: dict[str, list[tuple[int, float, float]]] = {}
    for db_path in db_paths:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        for run in conn.execute("SELECT run_id,arm FROM experiment_runs WHERE status='complete'"):
            for row in conn.execute(
                "SELECT step,reward,reward_components_json,action_json FROM experiment_steps "
                "WHERE run_id=? AND phase='training' ORDER BY step", (run["run_id"],)
            ):
                action = json.loads(row["action_json"])
                ddpg = action.get("ddpg_action", {})
                fused = action.get("fused_action", {})
                components = json.loads(row["reward_components_json"])
                if ddpg.get("actor_output") is not None and fused.get("slice_a_prbs") is not None:
                    values.setdefault(run["arm"], []).append((
                        int(row["step"]), float(ddpg["actor_output"]), float(fused["slice_a_prbs"]),
                        float(components.get("raw_reward", row["reward"])),
                        float(components.get("scaled_reward", row["reward"])),
                    ))
                normalization = action.get("state_normalization", {})
                means = normalization.get("mean", [])
                stds = normalization.get("std", [])
                if means and stds:
                    state_stats.setdefault(run["arm"], []).append((
                        int(row["step"]), statistics.mean(abs(float(v)) for v in means),
                        statistics.mean(float(v) for v in stds),
                    ))
        conn.close()
    if not values:
        return
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    colors = {"ddpg_only": "#f6bd16", "llm_guided_ddpg": "#e8684a"}
    for arm, rows in sorted(values.items()):
        by_step: dict[int, list[tuple[float, float, float, float]]] = {}
        for step, actor, prbs, raw, scaled in rows:
            by_step.setdefault(step, []).append((actor, prbs, raw, scaled))
        steps = sorted(by_step)
        color = colors.get(arm)
        axes[0, 0].plot(steps, [statistics.mean(v[0] for v in by_step[s]) for s in steps], label=arm, color=color)
        axes[0, 1].plot(steps, [statistics.mean(v[1] for v in by_step[s]) for s in steps], label=arm, color=color)
        axes[1, 0].plot(steps, [statistics.mean(v[2] for v in by_step[s]) for s in steps], label=f"{arm} raw", color=color)
        axes[1, 0].plot(steps, [statistics.mean(v[3] for v in by_step[s]) for s in steps], label=f"{arm} scaled", color=color, linestyle="--")
    for arm, rows in sorted(state_stats.items()):
        by_step = {}
        for step, mean_abs, mean_std in rows:
            by_step.setdefault(step, []).append((mean_abs, mean_std))
        steps = sorted(by_step)
        axes[1, 1].plot(steps, [statistics.mean(v[1] for v in by_step[s]) for s in steps], label=arm, color=colors.get(arm))
    axes[0, 0].set_ylabel("Actor output [0,1]")
    axes[0, 0].set_ylim(-0.02, 1.02)
    axes[0, 1].set_ylabel("Executed Slice A PRBs")
    axes[0, 1].axhline(106, color="#999", linewidth=1, linestyle=":")
    axes[1, 0].set_ylabel("Reward")
    axes[1, 1].set_ylabel("Mean state running std")
    for axis in axes.flat:
        axis.set_xlabel("Training step")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle("DDPG v3 action, reward scaling, and state normalization")
    figure.tight_layout()
    figure.savefig(output_dir / "ddpg_v3_diagnostics.png", dpi=160)
    figure.savefig(output_dir / "ddpg_v3_diagnostics.svg")
    plt.close(figure)


def write_async_channel_diagnostics(db_paths: list[Path], output_dir: Path) -> None:
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib.pyplot as plt
    except Exception:
        return
    jitter: dict[str, list[float]] = {}
    learner_diagnostics: dict[str, list[tuple[int, float, float, float]]] = {}
    dynamic_seen = set()
    for db_path in db_paths:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        for run in conn.execute("SELECT run_id,arm,seed FROM experiment_runs WHERE status='complete'"):
            if _table_exists(conn, "controller_ticks"):
                values = [float(row[0]) for row in conn.execute(
                    "SELECT jitter_ms FROM controller_ticks WHERE run_id=? ORDER BY tick_id",
                    (run["run_id"],),
                )]
                jitter.setdefault(run["arm"], []).extend(values)
            if _table_exists(conn, "ddpg_learner_updates"):
                for update in conn.execute(
                    """SELECT train_step,td_error,ABS(predicted_q-target_q) q_gap,pending_updates
                         FROM ddpg_learner_updates WHERE run_id=? ORDER BY train_step""",
                    (run["run_id"],),
                ):
                    learner_diagnostics.setdefault(run["arm"], []).append((
                        int(update["train_step"]), float(update["td_error"] or 0),
                        float(update["q_gap"] or 0), float(update["pending_updates"] or 0),
                    ))
            if not _table_exists(conn, "channel_events"):
                continue
            events = conn.execute(
                "SELECT * FROM channel_events WHERE run_id=? ORDER BY planned_ts_ms,ue_id", (run["run_id"],)
            ).fetchall()
            if not events or run["arm"] in dynamic_seen:
                continue
            dynamic_seen.add(run["arm"])
            start_ms = min(int(row["planned_ts_ms"]) for row in events)
            end_ms = max(int(row["planned_ts_ms"]) for row in events) + 5000
            state_value = {"poor": 0.0, "medium": 1.0, "good": 2.0}
            by_event = {}
            for row in events:
                by_event.setdefault(int(row["planned_ts_ms"]), []).append(state_value[row["channel_state"]])
            channel_x = [(timestamp - start_ms) / 1000.0 for timestamp in sorted(by_event)]
            channel_y = [statistics.mean(by_event[timestamp]) for timestamp in sorted(by_event)]
            network = conn.execute(
                """SELECT ts_ms,SUM(dl_th_mbps) th,AVG(bler) bler FROM network_state
                   WHERE ts_ms BETWEEN ? AND ? GROUP BY ts_ms ORDER BY ts_ms""",
                (start_ms, end_ms),
            ).fetchall()
            cqi = conn.execute(
                """SELECT (ts_ms/100)*100 bucket,AVG(wb_cqi) cqi FROM mac_ue_stats_raw
                   WHERE ts_ms BETWEEN ? AND ? AND wb_cqi IS NOT NULL GROUP BY bucket ORDER BY bucket""",
                (start_ms, end_ms),
            ).fetchall()
            actions = conn.execute(
                """SELECT action_ts_ms,action_json FROM experiment_steps
                   WHERE run_id=? AND action_ts_ms BETWEEN ? AND ? ORDER BY action_ts_ms""",
                (run["run_id"], start_ms, end_ms),
            ).fetchall()
            figure, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
            axes[0].step(channel_x, channel_y, where="post")
            axes[0].set_ylabel("Channel\n0 poor, 2 good")
            axes[1].plot([(int(row["ts_ms"]) - start_ms) / 1000 for row in network], [float(row["th"] or 0) for row in network])
            axes[1].set_ylabel("DL TH Mbps")
            axes[2].plot([(int(row["ts_ms"]) - start_ms) / 1000 for row in network], [float(row["bler"] or 0) for row in network])
            axes[2].set_ylabel("BLER")
            axes[3].plot([(int(row["bucket"]) - start_ms) / 1000 for row in cqi], [float(row["cqi"] or 0) for row in cqi])
            axes[3].set_ylabel("WB CQI")
            axes[4].step(
                [(int(row["action_ts_ms"]) - start_ms) / 1000 for row in actions],
                [float(json.loads(row["action_json"])["fused_action"]["prb_ratio"]["1:ffffff"]) for row in actions],
                where="post",
            )
            axes[4].set_ylabel("Slice A PRB %")
            axes[4].set_xlabel("Seconds from first channel event")
            for axis in axes:
                axis.grid(alpha=0.25)
            figure.suptitle(f"Dynamic channel trajectory: {run['arm']} seed {run['seed']}")
            figure.tight_layout()
            name = f"dynamic_channel_{run['arm']}_seed{run['seed']}"
            figure.savefig(output_dir / f"{name}.png", dpi=160)
            figure.savefig(output_dir / f"{name}.svg")
            plt.close(figure)
        conn.close()
    if jitter:
        figure, axis = plt.subplots(figsize=(10, 5))
        for arm, values in sorted(jitter.items()):
            if values:
                axis.hist(values, bins=50, range=(0, 300), alpha=0.45, density=True, label=arm)
        axis.axvline(0, color="#333", linestyle="--", linewidth=1, label="scheduled tick")
        axis.set_xlabel("Controller wake-up jitter (ms)")
        axis.set_ylabel("Density")
        axis.set_title("Near-RT controller timing, independent of learner updates")
        axis.legend(loc="best")
        axis.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(output_dir / "controller_tick_jitter.png", dpi=160)
        figure.savefig(output_dir / "controller_tick_jitter.svg")
        plt.close(figure)
    if learner_diagnostics:
        figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        for arm, rows in sorted(learner_diagnostics.items()):
            by_step = {}
            for step, td_error, q_gap, queue_depth in rows:
                by_step.setdefault(step, []).append((td_error, q_gap, queue_depth))
            steps = sorted(by_step)
            axes[0].plot(steps, [statistics.mean(value[0] for value in by_step[step]) for step in steps], label=arm)
            axes[1].plot(steps, [statistics.mean(value[1] for value in by_step[step]) for step in steps], label=arm)
            axes[2].plot(steps, [statistics.mean(value[2] for value in by_step[step]) for step in steps], label=arm)
        axes[0].set_ylabel("TD error")
        axes[1].set_ylabel("|Q - target Q|")
        axes[2].set_ylabel("Pending updates")
        axes[2].set_xlabel("Learner update step")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend(loc="best")
        figure.suptitle("Asynchronous learner diagnostics")
        figure.tight_layout()
        figure.savefig(output_dir / "async_learner_diagnostics.png", dpi=160)
        figure.savefig(output_dir / "async_learner_diagnostics.svg")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="/tmp/llm_hric/experiments")
    parser.add_argument("--output", default="/tmp/llm_hric/experiments/analysis")
    args = parser.parse_args()
    rows = []
    db_paths = list(Path(args.results).rglob("llm_hric.sqlite3"))
    for db_path in db_paths:
        rows.extend(collect_run(db_path))
    output_dir = Path(args.output)
    write_outputs(rows, output_dir)
    write_learning_curves(db_paths, output_dir)
    write_traffic_event_aligned(db_paths, output_dir)
    write_comparison_plots(rows, output_dir)
    print(Path(args.output) / "REPORT.md")


if __name__ == "__main__":
    main()
