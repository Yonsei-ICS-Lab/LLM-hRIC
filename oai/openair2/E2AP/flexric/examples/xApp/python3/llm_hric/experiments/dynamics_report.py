"""Export all evaluation actions, including negative evidence of adaptation."""
import csv
import json
from collections import Counter
from pathlib import Path


def export_dynamics(conn, run_id: str, output: Path) -> dict:
    limits = conn.execute(
        "SELECT min(ts_ms), max(ts_ms) FROM control_measurements WHERE run_id=?",
        (run_id,),
    ).fetchone()
    fields = ["control_id", "phase", "ts_ms", "state_ts_ms", "guidance_version",
              "actor_version", "actor_output", "ddpg_weight", "ratio_a", "ratio_b",
              "dl_a_mbps", "dl_b_mbps", "buffer_a_bytes", "buffer_b_bytes",
              "valid", "status", "response_time_ms"]
    counts = Counter()
    previous = None
    changes = weighted = count = 0
    with (output / "dynamic_actions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for ts, state_json, action_json in conn.execute(
            "SELECT ts_ms,state_json,action_json FROM ddpg_actions "
            "WHERE ts_ms BETWEEN ? AND ? ORDER BY ts_ms,rowid", tuple(limits),
        ):
            action = json.loads(action_json)
            timing = action.get("control_timing", {})
            if timing.get("run_id") != run_id:
                continue
            phase = timing.get("phase", action.get("phase"))
            if phase not in ("intent1_eval", "intent2_eval"):
                continue
            slices = json.loads(state_json).get("slices", {})
            fused = action.get("fused_action", {})
            ratios = fused.get("prb_ratio", {})
            row = {key: timing.get(key) for key in fields}
            row.update(phase=phase, ts_ms=ts,
                       actor_output=action.get("ddpg_action", {}).get("actor_output"),
                       ddpg_weight=fused.get("ddpg_weight"),
                       ratio_a=ratios.get("1:ffffff"), ratio_b=ratios.get("1:123456"))
            for suffix, key in (("a", "1:ffffff"), ("b", "1:123456")):
                state = slices.get(key, {})
                row[f"dl_{suffix}_mbps"] = state.get("dl_th_mbps")
                row[f"buffer_{suffix}_bytes"] = state.get("dl_buffer_bytes")
            writer.writerow(row)
            count += 1
            if row["valid"]:
                counts[f"{row['ratio_a']}/{row['ratio_b']}"] += 1
                weighted += float(row["ddpg_weight"] or 0) > 0
                if (previous and previous["valid"] and row["phase"] == previous["phase"]
                        and row["guidance_version"] == previous["guidance_version"]
                        and row["actor_version"] == previous["actor_version"]
                        and row["state_ts_ms"] != previous["state_ts_ms"]
                        and float(row["ddpg_weight"] or 0) > 0
                        and row["ddpg_weight"] == previous["ddpg_weight"]
                        and row["actor_output"] != previous["actor_output"]
                        and row["ratio_a"] != previous["ratio_a"]):
                    changes += 1
            previous = row
    summary = dict(run_id=run_id, evaluation_requests=count,
                   valid_ratio_counts=dict(counts), valid_positive_weight_requests=weighted,
                   fixed_guidance_weight_actor_state_action_changes=changes,
                   state_dependent_action_evidence_observed=changes > 0,
                   note="Observational evidence, not a causal proof or timing certification. "
                        "Calibration and intent-switch changes are excluded.")
    (output / "dynamic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
