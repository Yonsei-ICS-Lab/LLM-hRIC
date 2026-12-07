"""Offline study: can the LLM itself turn an intent into a correct PRB split, without the calibrated
projection (hard bounds) the rAPP applies today?

Every variant gets the same intents (the exact training intent texts, plus the free-text presets),
NO policy constraints, and the same real network states replayed from a training database. The
LLM output is parsed exactly like the live service does, and nothing is projected afterwards.

Variants (prompt only; model, decoding and parsing are the live ones):
  v1   the training prompt (its JSON example is a 50/50 split with the first slice key first)
  v1n  v1 with a value-free example ("<integer>") - isolates the anchoring effect of the 50/50 example
  v3   reason-then-allocate: the output JSON first names the priority/protected slice, the floor,
       the measured Mbps per 1% PRB of the protected slice and the share it therefore needs, and
       only then the split. Natural-language guidance only - no bounds, no projection.
  v4   v3 plus two worked examples, one per direction, with different numbers (symmetric few-shot)
  v1fsN  v1 plus N worked examples per direction taken from logged DeepSeek decisions
       (llm.backends.deepseek.exchange_log, --fewshot-from/--fewshot-to window): the intent, the
       prompt-form state and DeepSeek's answer. Only answers within 2 points of the floor oracle are
       used, spread over the protected slice's measured throughput (in-context learning from the API model).
  v1fsr  v1 plus ONE retrieved example: the logged DeepSeek decision whose intent text is most similar
       (difflib ratio) to the query intent, so the examples never point in opposite directions.

Metrics per (variant, intent):
  direction_ok   priority slice gets more PRBs than the protected slice
  prio_share     PRB % given to the priority slice
  floor_ok_est   protected share * measured Mbps-per-% of the protected slice >= floor
  oracle_err     |prio_share - oracle|; oracle = 100 - share the protected slice needs for its
                 floor + 10 % margin (from the same measured state), clipped to the 10..90 % range

This only reads the database and loads the model; it does not touch the live services, but the
model needs the GPU memory the live guidance service holds, so stop that service first.

    cd .../examples/xApp/python3
    /home/ics1/anaconda3/bin/python -m llm_hric.experiments.intent_prompt_study --dry-run      # prompts + oracle only
    /home/ics1/anaconda3/bin/python -m llm_hric.experiments.intent_prompt_study --output /tmp/llm_hric/intent_prompt_study
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

from ..ai_policy import extract_llm_action
from ..config import load_config, slice_key
from ..llm_guidance_service import (_compact_state, _compact_state_v2, _policy_context, build_prompt,
                                    extract_option_action, latest_network_state, prb_options)

DEFAULT_DB = ("/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/"
              "five-ue-traffic-v5-balanced-llm_only-seed1-1786106411076/llm_hric.sqlite3")
DEFAULT_PROFILE = "/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/seed-1-calibration-profile.json"
TEMPLATE = ("Maximize total DL throughput, prioritize slice {p}, and keep aggregate DL throughput of slice {q} "
            "at or above {floor} Mbps.")
MIN_PRB, MAX_PRB, MARGIN = 10, 90, 1.10
VARIANTS = ("v1", "v1n", "v3", "v4", "opt", "opt_rev")  # plus v1fs<N>, see make_prompt
OPTION_VARIANTS = {"opt": "fixed", "opt_rev": "reversed"}  # live "options" prompt, option order


# ------------------------------------------------------------------ prompts
def prompt_v1n(intent: str, state: list[dict], keys: list[str]) -> str:
    shape = ('{"control_type":"prb","action":{"prb_ratio":{' + ",".join(f'"{k}":<integer>' for k in keys)
             + '},"confidence":<0..1>,"reason":"<at most four words>"}}')
    return (
        "You are an O-RAN rAPP. Return exactly one minified JSON object and no markdown. "
        "Choose integer DL PRB ratios for the listed slice keys. "
        "The ratios must be 0..100 and sum exactly 100. "
        "Choose a preferred ratio that protects the throughput floor while maximizing the priority slice. "
        f"Intent: {intent}. "
        f"Slice keys: {','.join(keys)}. "
        f"Three ordered 10-second state windows JSON (oldest first): {json.dumps(state, separators=(',', ':'))}. "
        f"Required JSON shape (replace every <...> with your value): {shape}. "
        "Use numbers, not strings. Keep action.reason to at most four words."
    )


_REASON_RULES = (
    "Work it out in the JSON fields, in order: "
    "priority_slice = the slice the intent says to prioritize; "
    "protected_slice = the slice that must stay at or above the throughput floor; "
    "floor_mbps = that floor; "
    "mbps_per_pct = the protected slice's dl_mbps divided by its prb_share*100 in the newest window "
    "(throughput it gets per 1% of PRBs); "
    "protected_pct = floor_mbps*1.1/mbps_per_pct rounded up (10% safety margin), at least 10; "
    "prb_ratio: give the protected slice protected_pct and the priority slice all the rest (at most 90). "
    "The two ratios are integers and sum to 100. "
)


def _shape_v3(keys: list[str]) -> str:
    return ('{"priority_slice":"<key>","protected_slice":"<key>","floor_mbps":<number>,"mbps_per_pct":<number>,'
            '"protected_pct":<integer>,"prb_ratio":{' + ",".join(f'"{k}":<integer>' for k in keys) + '}}')


def prompt_v3(intent: str, state: list[dict], keys: list[str]) -> str:
    return (
        "You are an O-RAN rAPP that converts a network intent into a DL PRB split between two slices. "
        "Return exactly one minified JSON object and no markdown. "
        f"Intent: {intent.rstrip('.')}. Slice keys: {','.join(keys)}. "
        "Three 10-second state windows, oldest first, times relative to now "
        "(dl_mbps = DL throughput, prb_share = fraction of used PRBs, buf_mb = RLC buffer): "
        f"{json.dumps(state, separators=(',', ':'))}. "
        + _REASON_RULES
        + f"Output JSON shape, replace every <...> with your value: {_shape_v3(keys)}."
    )


def _example(p: str, q: str, floor: float, q_mbps: float, q_share: float) -> str:
    per = round(q_mbps / (q_share * 100), 2)
    need = max(MIN_PRB, math.ceil(floor * MARGIN / per))
    return json.dumps({"priority_slice": p, "protected_slice": q, "floor_mbps": floor, "mbps_per_pct": per,
                       "protected_pct": need, "prb_ratio": {p: min(MAX_PRB, 100 - need), q: max(MIN_PRB, need)}},
                      separators=(",", ":"))


def prompt_v4(intent: str, state: list[dict], keys: list[str]) -> str:
    a, b = keys[0], keys[1]
    ex1 = (f"Example 1 - intent: prioritize slice {b}, keep slice {a} at or above 20.0 Mbps; "
           f"newest window: {a} dl_mbps 45.0 prb_share 0.50 -> {_example(b, a, 20.0, 45.0, 0.50)}. ")
    ex2 = (f"Example 2 - intent: prioritize slice {a}, keep slice {b} at or above 30.0 Mbps; "
           f"newest window: {b} dl_mbps 48.0 prb_share 0.40 -> {_example(a, b, 30.0, 48.0, 0.40)}. ")
    return prompt_v3(intent, state, keys).replace("Output JSON shape", ex1 + ex2 + "Now the real case. Output JSON shape", 1)


def _rounded(state: list[dict]) -> list[dict]:
    return [{**w, "slices": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in item.items()}
                             for item in w.get("slices", [])]} for w in state]


def load_fewshot(pattern: str, t0: int, t1: int, per_direction: int, seed: int = 1,
                 pool_only: bool = False) -> list[dict]:
    """Logged DeepSeek decisions usable as worked examples (see v1fsN in the module docstring)."""
    by_priority: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            rec = json.loads(line)
            if not (t0 <= rec.get("ts_ms", 0) <= t1) or rec.get("status") != "published" or not rec.get("state"):
                continue
            if rec.get("prompt_version") != "v1" or not all(w.get("available") for w in rec["state"]):
                continue
            ctx = rec.get("policy_context") or {}
            p, q, floor = ctx.get("priority_slice"), ctx.get("protected_slice"), float(ctx.get("sla_floor_mbps") or 0)
            newest = {item["k"]: item for item in rec["state"][-1]["slices"]}
            if not p or not q or floor < 15 or not newest.get(q, {}).get("prb_share"):
                continue
            per_pct = newest[q]["dl"] / (newest[q]["prb_share"] * 100)
            oracle = max(MIN_PRB, min(MAX_PRB, 100 - max(MIN_PRB, math.ceil(floor * MARGIN / per_pct))))
            answer = rec["raw_output"]["action"]["prb_ratio"]
            if abs(int(answer[p]) - oracle) > 2:
                continue
            by_priority.setdefault(p, []).append({"intent": rec["intent"], "state": _rounded(rec["state"]),
                                                  "answer": rec["raw_output"], "q_dl": newest[q]["dl"]})
    if pool_only:
        return [shot for p in sorted(by_priority) for shot in by_priority[p]]
    shots = []
    for p in sorted(by_priority):
        pool = sorted(by_priority[p], key=lambda e: e["q_dl"])
        # spread over the protected slice's throughput range instead of near-duplicate states
        picks = [pool[round(i * (len(pool) - 1) / max(1, per_direction - 1))] for i in range(per_direction)] \
            if per_direction > 1 else [pool[len(pool) // 2]]
        shots.extend(picks)
    random.Random(seed).shuffle(shots)  # no fixed A-then-B order to copy
    return shots


FEWSHOT: list[dict] = []
FEWSHOT_POOL: list[dict] = []


def retrieve_shot(intent: str, raw_state: list[dict]) -> dict:
    import difflib
    text = intent.lower()
    best = max(difflib.SequenceMatcher(None, text, shot["intent"].lower()).ratio() for shot in FEWSHOT_POOL)
    close = [shot for shot in FEWSHOT_POOL
             if difflib.SequenceMatcher(None, text, shot["intent"].lower()).ratio() >= best - 1e-9]
    return close[len(close) // 2]


def prompt_v1fs(intent: str, raw_state: list[dict], catalog: list[dict], shots: list[dict]) -> str:
    base = build_prompt(intent, raw_state, catalog, 0, {}, "v1")
    lines = ["Worked examples from an expert controller on this network (same format; the answers trade "
             "the priority slice against the protected slice's floor using the measured throughput per PRB share):"]
    for i, shot in enumerate(shots, 1):
        lines.append(f"Example {i} - Intent: {shot['intent']} State windows: "
                     f"{json.dumps(shot['state'], separators=(',', ':'))} Answer: "
                     f"{json.dumps(shot['answer'], separators=(',', ':'))}")
    lines.append("Now the real case.")
    return base.replace(" Intent: ", " " + " ".join(lines) + " Intent: ", 1)


def make_prompt(variant: str, intent: str, raw_state: list[dict], catalog: list[dict]) -> str:
    keys = [slice_key(s["sst"], s["sd"]) for s in catalog]
    if variant == "v1":
        return build_prompt(intent, raw_state, catalog, 0, {}, "v1")
    if variant == "v1fsr":
        return prompt_v1fs(intent, raw_state, catalog, [retrieve_shot(intent, raw_state)])
    if variant.startswith("v1fs"):
        per_direction = int(variant[4:] or 1)
        shots = [s for s in FEWSHOT if s["per_direction"] == per_direction]
        return prompt_v1fs(intent, raw_state, catalog, shots)
    if variant == "v1n":
        return prompt_v1n(intent, _compact_state(raw_state, catalog), keys)
    if variant == "v3":
        return prompt_v3(intent, _compact_state_v2(raw_state, catalog), keys)
    if variant == "v4":
        return prompt_v4(intent, _compact_state_v2(raw_state, catalog), keys)
    raise ValueError(variant)


# ------------------------------------------------------------------ data
def sample_states(db: str, n: int, seed: int, window_ms: int, window_count: int) -> list[dict]:
    conn = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    loaded = [r[0] for r in conn.execute(
        """SELECT MAX(ts_ms) FROM network_state GROUP BY ts_ms / 30000
           HAVING MIN(dl_th_mbps) > 5 AND COUNT(DISTINCT sd) = 2 ORDER BY ts_ms""").fetchall()]
    picks = sorted(random.Random(seed).sample(loaded, min(n, len(loaded))))
    return [{"label": f"t{t}", "state": latest_network_state(conn, window_ms, window_count, end_ts_ms=t)} for t in picks]


def protected_rate(state: list[dict], key: str) -> tuple[float, float] | None:
    """(dl_mbps, prb_share) of `key` in the newest available window."""
    for window in reversed(state):
        for item in window.get("slices", []):
            if str(item.get("key")) == key and item.get("available") and item.get("mean_prb_usage_share"):
                return float(item["mean_dl_th_mbps"] or 0), float(item["mean_prb_usage_share"])
    return None


def oracle_prio_share(state: list[dict], protected: str, floor: float) -> int | None:
    rate = protected_rate(state, protected)
    if not rate or rate[1] <= 0 or rate[0] <= 0:
        return None
    per_pct = rate[0] / (rate[1] * 100)
    need = max(MIN_PRB, math.ceil(floor * MARGIN / per_pct))
    return max(MIN_PRB, min(MAX_PRB, 100 - need))


def intents(profile_path: str) -> dict[str, tuple[str, str, str, float]]:
    """name -> (text, priority, protected, floor). The training texts (floor %.2f), no constraints."""
    pol = json.loads(Path(profile_path).read_text())["policies"]
    out = {}
    for key in ("intent_1", "intent_2"):
        p, q, f = pol[key]["priority_slice"], pol[key]["protected_slice"], float(pol[key]["sla_floor_mbps"])
        name = f"train_prioritize_{'A' if p.endswith('ffffff') else 'B'}"
        out[name] = (TEMPLATE.format(p=p, q=q, floor=f"{f:.2f}"), p, q, f)
    out["free_prioritize_A"] = ("prioritize slice 0xffffff while keeping slice 0x123456 above 30 Mbps", "1:ffffff", "1:123456", 30.0)
    out["free_prioritize_B"] = ("prioritize slice 0x123456 while keeping slice 0xffffff above 30 Mbps", "1:123456", "1:ffffff", 30.0)
    # Intents a keyword/regex parser cannot handle (expected direction only; floor unknown -> 0).
    out["implicit_B_video"] = ("Slice 1:123456 is carrying a 20-person HD video conference right now, "
                               "while slice 1:ffffff only sends IoT telemetry.", "1:123456", "1:ffffff", 0.0)
    out["slight_A"] = ("Give slice 0xffffff a slight edge over slice 0x123456.", "1:ffffff", "1:123456", 0.0)
    out["equal"] = ("Treat both slices the same; neither should be favoured.", None, None, 0.0)
    out["fast_B_no_starve"] = ("Make slice 1:123456 as fast as possible, but do not starve slice 1:ffffff.", "1:123456", "1:ffffff", 0.0)
    return out


# ------------------------------------------------------------------ run
def parse_ratio(raw: dict, catalog: list[dict]) -> dict[str, int]:
    """Live parser first (action.prb_ratio); v3/v4 put prb_ratio at the top level, which it also accepts."""
    return extract_llm_action(raw, catalog, source="study", bound_tolerance_prb=10)["prb_ratio"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--states", type=int, default=12)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--output", default="/tmp/llm_hric/intent_prompt_study")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="build prompts and oracle only; do not load the model")
    ap.add_argument("--api-model", help="use an OpenAI-compatible API model instead of the local one, e.g. deepseek-flash")
    ap.add_argument("--api-base-url", default="https://api.deepseek.com")
    ap.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--reasoning-effort", help="low|high|max for reasoning API models")
    ap.add_argument("--fewshot-log", default="/home/ics1/llm_hric_results/llm_exchanges/deepseek-*.jsonl")
    ap.add_argument("--fewshot-from", type=int, default=0, help="ts_ms window of the logged decisions to draw from")
    ap.add_argument("--fewshot-to", type=int, default=2**62)
    args = ap.parse_args()

    cfg = load_config()
    if args.api_model:
        cfg["llm"].update(provider="openai", model=args.api_model, base_url=args.api_base_url,
                          api_key_env=args.api_key_env, timeout_s=60, reasoning_effort=args.reasoning_effort)
    catalog = cfg["slice_catalog"]
    llm = cfg.get("llm", {})
    states = sample_states(args.db, args.states, args.seed, int(llm.get("state_window_ms", 10000)), int(llm.get("state_window_count", 3)))
    its = intents(args.profile)
    variants = args.variants.split(",")
    for v in variants:
        if v == "v1fsr":
            FEWSHOT_POOL.extend(load_fewshot(args.fewshot_log, args.fewshot_from, args.fewshot_to, 1, args.seed,
                                             pool_only=True))
        elif v.startswith("v1fs"):
            n = int(v[4:] or 1)
            for shot in load_fewshot(args.fewshot_log, args.fewshot_from, args.fewshot_to, n, args.seed):
                FEWSHOT.append({**shot, "per_direction": n})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for name, (text, p, q, f) in its.items():
            ors = [oracle_prio_share(s["state"], q, f) for s in states] if q and f else "-"
            print(f"{name:20s} floor {f:6.2f}  oracle priority share per state: {ors}")
        for v in variants:
            pr = (build_prompt(its["train_prioritize_A"][0], states[0]["state"], catalog, 0, {}, "options",
                               prb_options({"llm": {"prb_options_order": OPTION_VARIANTS[v]}}, catalog))
                  if v in OPTION_VARIANTS else make_prompt(v, its["train_prioritize_A"][0], states[0]["state"], catalog))
            (out / f"prompt_{v}.txt").write_text(pr)
            print(f"{v}: {len(pr)} chars -> {out / f'prompt_{v}.txt'}")
        return

    from ..llm_client import make_llm_client
    client = make_llm_client(cfg)
    records = []
    for v in variants:
        for name, (text, p, q, f) in its.items():
            if v not in OPTION_VARIANTS and p is None:
                continue  # numeric variants need a priority slice
            for s in states:
                oracle = oracle_prio_share(s["state"], q, f) if q and f else None
                rate = protected_rate(s["state"], q) if q else None
                t0 = time.monotonic()
                rec = {"variant": v, "intent": name, "state": s["label"], "priority": p, "oracle": oracle}
                if v in OPTION_VARIANTS:
                    opts = prb_options({"llm": {"prb_options_order": OPTION_VARIANTS[v]}}, catalog)
                    try:
                        raw = client.complete(build_prompt(text, s["state"], catalog, 0, {}, "options", opts))
                        rec["latency_s"] = round(time.monotonic() - t0, 2)
                        rec["raw"] = raw
                        act = extract_option_action(raw, opts)
                        opt = act["option"]
                        share = int(act["prb_ratio"][p]) if p else None
                        rec.update(ok=True, option=opt, ratio=act["prb_ratio"], prio_share=share,
                                   direction_ok=(opt == "balanced") if p is None else opt.endswith(p))
                        if rate and rate[1] > 0 and f:
                            low_q = act["bounds"][q]["min_prb"]  # worst case inside the chosen range
                            rec["floor_ok_est"] = act["bounds"][q]["max_prb"] * rate[0] / (rate[1] * 100) >= f
                            rec["floor_ok_worst"] = low_q * rate[0] / (rate[1] * 100) >= f
                        if oracle is not None:
                            rec["oracle_err"] = abs(int(act["prb_ratio"][p]) - oracle)
                    except Exception as exc:  # noqa: BLE001
                        rec.update(ok=False, error=str(exc)[:200], latency_s=round(time.monotonic() - t0, 2))
                    records.append(rec)
                    print(f"{v:7s} {name:20s} {s['label']:16s} -> {rec.get('option', rec.get('error'))}", flush=True)
                    continue
                try:
                    raw = client.complete(make_prompt(v, text, s["state"], catalog))
                    rec["latency_s"] = round(time.monotonic() - t0, 2)
                    rec["raw"] = raw
                    ratio = parse_ratio(raw, catalog)
                    share = int(ratio[p])
                    rec.update(ok=True, ratio=ratio, prio_share=share, direction_ok=share > int(ratio[q]))
                    if rate and rate[1] > 0:
                        rec["floor_ok_est"] = int(ratio[q]) * rate[0] / (rate[1] * 100) >= f
                    if oracle is not None:
                        rec["oracle_err"] = abs(share - oracle)
                except Exception as exc:  # noqa: BLE001 - a parse/generation failure is a result
                    rec.update(ok=False, error=str(exc)[:200], latency_s=round(time.monotonic() - t0, 2))
                records.append(rec)
                print(f"{v:3s} {name:20s} {s['label']:16s} -> {rec.get('ratio', rec.get('error'))} (oracle prio {oracle})", flush=True)

    rows = []
    for v in variants:
        for name in its:
            rs = [r for r in records if r["variant"] == v and r["intent"] == name]
            if not rs:
                continue
            ok = [r for r in rs if r.get("ok")]
            pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
            rows.append({
                "variant": v, "intent": name, "n": len(rs), "parse_ok_%": pct([r.get("ok", False) for r in rs]),
                "direction_ok_%": pct([r["direction_ok"] for r in ok]),
                "prio_share_mean": round(statistics.mean(r["prio_share"] for r in ok), 1) if ok and ok[0]["prio_share"] is not None else None,
                "oracle_mean": round(statistics.mean(r["oracle"] for r in ok if r["oracle"] is not None), 1) if any(r["oracle"] is not None for r in ok) else None,
                "oracle_err_mean": round(statistics.mean(r["oracle_err"] for r in ok if "oracle_err" in r), 1) if any("oracle_err" in r for r in ok) else None,
                "floor_ok_est_%": pct([r["floor_ok_est"] for r in ok if "floor_ok_est" in r]),
                "outputs": dict(Counter(r.get("option", r["prio_share"]) for r in ok).most_common(4)),
                "latency_s_mean": round(statistics.mean(r["latency_s"] for r in rs), 2) if rs else None,
            })
    (out / "records.json").write_text(json.dumps(records, indent=2, default=str))
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
