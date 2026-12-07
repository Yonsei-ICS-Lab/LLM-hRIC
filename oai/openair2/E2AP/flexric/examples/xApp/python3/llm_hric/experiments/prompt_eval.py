"""Offline evaluation of the LLM rAPP prompt versions on replayed network states.

Each condition (prompt version x intent) is run against the same set of real network states,
replayed from a historical LLM-hRIC database, with the model, decoding and output parsing of
the live guidance service. It answers: does the LLM output put the priority slice where the
intent asks, and how stable is that output?

The live guidance service must be stopped first (the model needs the GPU memory):

    cd .../examples/xApp/python3
    /home/ics1/anaconda3/bin/python -m llm_hric.experiments.prompt_eval \\
        --db /home/ics1/llm_hric_results/db_archive/llm_hric-20261019-before-retention.sqlite3 \\
        --output /tmp/llm_hric/prompt_eval --states 12
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

from ..ai_policy import extract_llm_action
from ..config import load_config, slice_key
from ..llm_client import make_llm_client
from ..llm_guidance_service import _policy_context, build_prompt, latest_network_state

FREE_INTENTS = {
    "free_prioritize_A": "prioritize slice 0xffffff while keeping slice 0x123456 above 30 Mbps",
    "free_prioritize_B": "prioritize slice 0x123456 while keeping slice 0xffffff above 30 Mbps",
}


def sample_states(db: str, n: int, seed: int, window_ms: int, window_count: int) -> list[dict]:
    """n loaded states (both slices carrying traffic) spread over the DB, plus one idle state."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    loaded = [r[0] for r in conn.execute(
        """SELECT ts_ms FROM network_state GROUP BY ts_ms / 30000
           HAVING MIN(dl_th_mbps) > 5 AND COUNT(DISTINCT sd) = 2 ORDER BY ts_ms""").fetchall()]
    idle = [r[0] for r in conn.execute(
        "SELECT ts_ms FROM network_state GROUP BY ts_ms / 30000 HAVING MAX(dl_th_mbps) < 0.5 ORDER BY ts_ms").fetchall()]
    rng = random.Random(seed)
    picks = sorted(rng.sample(loaded, min(n, len(loaded))))
    states = [{"label": f"loaded@{t}", "state": latest_network_state(conn, window_ms, window_count, end_ts_ms=t)} for t in picks]
    if idle:
        t = idle[len(idle) // 2]
        states.append({"label": f"idle@{t}", "state": latest_network_state(conn, window_ms, window_count, end_ts_ms=t)})
    return states


def calibrated_intents(profile_path: str) -> dict[str, tuple[str, dict]]:
    prof = json.loads(Path(profile_path).read_text())
    out = {}
    for key in ("intent_1", "intent_2"):
        pol = prof["policies"][key]
        text = (f"Maximize total DL throughput, prioritize slice {pol['priority_slice']}, "
                f"and keep aggregate DL throughput of slice {pol['protected_slice']} at or above {float(pol['sla_floor_mbps'])} Mbps.")
        out[f"calibrated_{key}"] = (text, pol)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", required=True, help="historical LLM-hRIC DB to replay network states from")
    parser.add_argument("--output", required=True)
    parser.add_argument("--states", type=int, default=12, help="number of loaded states (one idle state is added)")
    parser.add_argument("--versions", default="v1,v2")
    parser.add_argument("--calibration-profile",
                        default="/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/seed-1-calibration-profile.json")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config()
    llm_cfg = cfg.get("llm", {})
    catalog = cfg["slice_catalog"]
    keys = [slice_key(s["sst"], s["sd"]) for s in catalog]
    states = sample_states(args.db, args.states, args.seed, int(llm_cfg.get("state_window_ms", 10000)),
                           int(llm_cfg.get("state_window_count", 3)))
    intents = {k: (v, {}) for k, v in FREE_INTENTS.items()}
    intents.update(calibrated_intents(args.calibration_profile))
    gap = int(llm_cfg.get("priority_min_gap_prb", 20))
    client = make_llm_client(cfg)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for version in args.versions.split(","):
        for name, (intent, constraints) in intents.items():
            ctx = _policy_context(intent, constraints, catalog)
            priority = ctx["priority_slice"]
            required = int(-(-ctx["priority_min_ratio"] // 1)) if ctx["priority_min_ratio"] > 50 else (100 + gap + 1) // 2
            for st in states:
                prompt = build_prompt(intent, st["state"], catalog, gap, constraints, version)
                t0 = time.monotonic()
                raw = client.complete(prompt)
                latency = time.monotonic() - t0
                rec = {"version": version, "intent": name, "state": st["label"], "latency_s": round(latency, 2),
                       "priority_slice": priority, "required_share": required}
                try:
                    action = extract_llm_action(raw, catalog, source="eval",
                                                bound_tolerance_prb=int(llm_cfg.get("guidance_bound_tolerance_prb", 15)))
                    share = int(action["prb_ratio"][priority])
                    rec.update(ok=True, share=share, ratio=action["prb_ratio"], reason=(raw.get("action") or {}).get("reason"))
                    if constraints:
                        b = constraints["bounds"][priority]
                        rec["within_calibrated_bounds"] = b["min_prb"] <= share <= b["max_prb"]
                except (ValueError, KeyError, TypeError) as exc:
                    rec.update(ok=False, error=str(exc)[:200])
                records.append(rec)
                print(f"{version} {name:20s} {st['label']:24s} -> {rec.get('ratio', rec.get('error'))}", flush=True)

    summary = []
    for version in args.versions.split(","):
        for name in intents:
            rs = [r for r in records if r["version"] == version and r["intent"] == name]
            ok = [r for r in rs if r["ok"]]
            shares = [r["share"] for r in ok]
            row = {
                "version": version, "intent": name, "n": len(rs), "parse_ok_pct": round(100 * len(ok) / len(rs), 1) if rs else None,
                "required_share": rs[0]["required_share"] if rs else None,
                "share_mean": round(statistics.mean(shares), 1) if shares else None,
                "share_min": min(shares) if shares else None, "share_max": max(shares) if shares else None,
                "meets_required_pct": round(100 * sum(s >= rs[0]["required_share"] for s in shares) / len(shares), 1) if shares else None,
                "even_50_pct": round(100 * sum(s == 50 for s in shares) / len(shares), 1) if shares else None,
                "distinct_outputs": len(Counter(shares)),
            }
            within = [r["within_calibrated_bounds"] for r in ok if "within_calibrated_bounds" in r]
            if within:
                row["within_calibrated_bounds_pct"] = round(100 * sum(within) / len(within), 1)
            summary.append(row)

    (out_dir / "records.json").write_text(json.dumps(records, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    cols = ["version", "intent", "n", "parse_ok_pct", "required_share", "share_mean", "share_min", "share_max",
            "meets_required_pct", "even_50_pct", "distinct_outputs", "within_calibrated_bounds_pct"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in summary]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
