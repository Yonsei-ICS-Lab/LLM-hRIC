import argparse
import copy
import hashlib
import json
import logging
import time
from pathlib import Path
import urllib.request

from .a1_policy_server import get_active_intent, get_active_policy, put_intent, put_policy
from .ai_policy import extract_guidance_bounds, extract_llm_action, intent_priority_slice, project_prb_ratios
from .config import apply_llm_backend, load_config, slice_key
from .llm_client import make_llm_client
from .policy import now_ms
from .schema import connect_db, init_schema


_CLIENT_CACHE = {}
LOG = logging.getLogger(__name__)


def _policy_context(intent: str, constraints: dict, slice_catalog: list[dict]) -> dict:
    """Resolve natural-language semantics once in the rAPP for near-RT consumers."""
    keys = [slice_key(item["sst"], item["sd"]) for item in slice_catalog]
    priority = constraints.get("priority_slice") or intent_priority_slice(intent, slice_catalog)
    protected = constraints.get("protected_slice")
    if protected is None and priority in keys and len(keys) == 2:
        protected = next(key for key in keys if key != priority)
    floor = constraints.get("sla_floor_mbps")
    if floor is None:
        import re

        match = re.search(
            r"(?:above|at or above|>=)\s*([0-9]+(?:\.[0-9]+)?)\s*Mbps",
            intent,
            flags=re.IGNORECASE,
        )
        floor = float(match.group(1)) if match else 0.0
    return {
        "priority_slice": priority,
        "protected_slice": protected,
        "sla_floor_mbps": max(0.0, float(floor or 0.0)),
        "priority_min_ratio": max(0.0, min(100.0, float(constraints.get("priority_min_ratio", 0.0)))),
        "cell_capacity_mbps": max(0.0, float(constraints.get("cell_capacity_mbps", 0.0))),
    }


def cached_llm_client(cfg: dict):
    llm_cfg = cfg.get("llm", {})
    key = (llm_cfg.get("provider", "mock"), llm_cfg.get("model", "mock-llm"), llm_cfg.get("base_url", ""))
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = make_llm_client(cfg)
    return _CLIENT_CACHE[key]


def latest_network_state(conn, window_ms: int = 10000, window_count: int = 3, end_ts_ms: int | None = None) -> list[dict]:
    """Return ordered, non-overlapping slice aggregates ending at the latest summary
    (or at the latest summary at/before end_ts_ms, used to replay historical states offline)."""
    if end_ts_ms is None:
        latest = conn.execute("SELECT MAX(ts_ms) FROM network_state").fetchone()[0]
    else:
        latest = conn.execute("SELECT MAX(ts_ms) FROM network_state WHERE ts_ms <= ?", (int(end_ts_ms),)).fetchone()[0]
    if latest is None:
        return []
    window_ms = max(1, int(window_ms))
    window_count = max(1, int(window_count))
    start = int(latest) - window_ms * window_count
    rows = [dict(row) for row in conn.execute(
        """SELECT * FROM network_state
           WHERE ts_ms > ? AND ts_ms <= ?
           ORDER BY ts_ms,plmn,sst,sd""",
        (start, int(latest)),
    ).fetchall()]
    by_ts: dict[int, list[dict]] = {}
    for row in rows:
        by_ts.setdefault(int(row["ts_ms"]), []).append(row)
    prb_share: dict[tuple[int, str, int, str], float] = {}
    for ts_ms, timestamp_rows in by_ts.items():
        total = sum(max(0.0, float(row.get("prb_used") or 0.0)) for row in timestamp_rows)
        for row in timestamp_rows:
            key = (ts_ms, str(row["plmn"]), int(row["sst"]), str(row["sd"]))
            prb_share[key] = max(0.0, float(row.get("prb_used") or 0.0)) / total if total > 0 else 0.0

    windows = []
    for index in range(window_count):
        end_ms = int(latest) - (window_count - index - 1) * window_ms
        start_ms = end_ms - window_ms
        bucket = [row for row in rows if start_ms < int(row["ts_ms"]) <= end_ms]
        grouped: dict[tuple[str, int, str], list[dict]] = {}
        for row in bucket:
            grouped.setdefault((str(row["plmn"]), int(row["sst"]), str(row["sd"])), []).append(row)
        slices = []
        for (plmn, sst, sd), samples in sorted(grouped.items()):
            samples.sort(key=lambda row: int(row["ts_ms"]))
            timestamps = sorted({int(row["ts_ms"]) for row in samples})
            intervals = [right - left for left, right in zip(timestamps, timestamps[1:]) if right > left]
            typical_interval = sorted(intervals)[len(intervals) // 2] if intervals else 0
            covered_ms = (timestamps[-1] - timestamps[0] + typical_interval) if timestamps else 0
            available = bool(timestamps and covered_ms >= 0.8 * window_ms)

            def mean(field: str) -> float | None:
                values = [float(row[field]) for row in samples if row.get(field) is not None]
                return sum(values) / len(values) if values else None

            shares = [
                prb_share[(int(row["ts_ms"]), str(row["plmn"]), int(row["sst"]), str(row["sd"]))]
                for row in samples
            ]
            mean_dl = mean("dl_th_mbps")
            mean_buffer = mean("dl_buffer_bytes")
            available = bool(available and mean_dl is not None and mean_buffer is not None and shares)
            slices.append({
                "key": slice_key(sst, sd),
                "plmn": plmn,
                "sst": sst,
                "sd": sd,
                "ue_count": int(samples[-1].get("ue_count") or 0),
                "mean_dl_th_mbps": mean_dl,
                "mean_prb_usage_share": sum(shares) / len(shares) if shares else None,
                "mean_dl_buffer_bytes": mean_buffer,
                "sample_count": len(samples),
                "available": available,
            })
        windows.append({
            "index": index,
            "start_ts_ms": start_ms,
            "end_ts_ms": end_ms,
            "available": bool(slices) and all(item["available"] for item in slices),
            "slices": slices,
        })
    return windows


def _compact_state(state: list[dict], slice_catalog: list[dict]) -> list[dict]:
    allowed = {slice_key(s["sst"], s["sd"]) for s in slice_catalog}
    compact = []
    for window in state:
        slices = []
        by_key = {str(item.get("key")): item for item in window.get("slices", [])}
        for key in sorted(allowed):
            item = by_key.get(key)
            slices.append({
                "k": key,
                "ue": item.get("ue_count") if item else None,
                "dl": item.get("mean_dl_th_mbps") if item else None,
                "prb_share": item.get("mean_prb_usage_share") if item else None,
                "rlc_buf_bytes": item.get("mean_dl_buffer_bytes") if item else None,
                "available": bool(item and item.get("available")),
            })
        complete = all(key in by_key and bool(by_key[key].get("available")) for key in allowed)
        compact.append({
            "i": int(window.get("index", len(compact))),
            "start_ms": window.get("start_ts_ms"),
            "end_ms": window.get("end_ts_ms"),
            "available": bool(window.get("available")) and complete,
            "slices": slices,
        })
    return compact


PROMPT_VERSIONS = ("v1", "v2", "options")

# Option-selection guidance (prompt "options"): the LLM does not write PRB numbers - it picks one
# of these predefined allocation options; the rAPP turns the option into guidance bounds and the
# near-RT controller decides the exact split inside them. Ranges are the first slice key's share
# (%); the other slice gets the rest. Override with llm.prb_options in config.yaml.
DEFAULT_PRB_OPTIONS = (
    ("strong", 0, (65, 80)),
    ("moderate", 0, (55, 65)),
    ("balanced", None, (45, 55)),
    ("moderate", 1, (35, 45)),
    ("strong", 1, (20, 35)),
)


def prb_options(cfg: dict, slice_catalog: list[dict]) -> list[dict]:
    """[{id, text, bounds{key: {min_prb, max_prb}}, ratio{key: int}}] for two slices."""
    keys = [slice_key(s["sst"], s["sd"]) for s in slice_catalog]
    if len(keys) != 2:
        raise ValueError("option-selection guidance supports exactly two slices")
    a, b = keys
    configured = (cfg.get("llm") or {}).get("prb_options")
    spec = [(o["strength"], o.get("prioritize"), tuple(o["first_slice_pct"])) for o in configured] if configured else [
        (strength, None if idx is None else keys[idx], rng) for strength, idx, rng in DEFAULT_PRB_OPTIONS]
    options = []
    for strength, prio, (lo, hi) in spec:
        lo, hi = int(lo), int(hi)
        opt_id = "balanced" if prio is None else f"{strength}_{prio}"
        mid = (lo + hi + 1) // 2
        share = {a: (lo, hi), b: (100 - hi, 100 - lo)}
        first = prio or a  # describe the prioritized slice first
        other = b if first == a else a
        text = ("keep the slices balanced" if prio is None else f"{strength}ly prioritize slice {prio}")
        options.append({
            "id": opt_id,
            "text": (f"{text}: {first} gets {share[first][0]}-{share[first][1]}% of the PRBs, "
                     f"{other} gets {share[other][0]}-{share[other][1]}%"),
            "bounds": {a: {"min_prb": lo, "max_prb": hi}, b: {"min_prb": 100 - hi, "max_prb": 100 - lo}},
            "ratio": {a: mid, b: 100 - mid},
        })
    if (cfg.get("llm") or {}).get("prb_options_order") == "reversed":
        options.reverse()
    return options


def _build_prompt_options(intent: str, compact: list[dict], slice_catalog: list[dict], options: list[dict]) -> str:
    """Factorized choice: the LLM answers two short questions (which slice, how strongly) instead of
    picking an id from a list - a small model picked by list position, not by intent."""
    keys = [slice_key(s["sst"], s["sd"]) for s in slice_catalog]
    if options and options[0]["id"].endswith(keys[-1]):
        keys = keys[::-1]  # reversed option order: list the slice keys in the same order
    listing = " ".join(f"{o['text']}." for o in options)
    return (
        "You are an O-RAN rAPP. Read the operator intent and the recent network state and decide how the DL PRBs "
        "should be shared between the two slices. Return exactly one minified JSON object and no markdown. "
        f"Intent: {intent.rstrip('.')}. "
        f"Slice keys: {','.join(keys)}. "
        "Three 10-second state windows, oldest first, times relative to now "
        f"(dl_mbps = DL throughput, prb_share = fraction of used PRBs, buf_mb = RLC buffer): "
        f"{json.dumps(compact, separators=(',', ':'))}. "
        f"Allocation choices: {listing} "
        "Answer two questions. priority_slice: which slice key the intent wants to favour, or none if the intent "
        "treats them equally. strength: strong if the intent wants that slice favoured as much as possible, moderate "
        "if it only wants a slight or bounded preference or the other slice still needs a throughput floor it could "
        "miss with the strong choice. "
        f'Output JSON shape: {{"priority_slice":"<{"|".join(keys)}|none>","strength":"<strong|moderate>",'
        '"confidence":<0..1>,"reason":"<at most four words>"}.'
    )


_OPTION_STATE: dict = {}


def confirm_option(intent_version, chosen: str, confirm_rounds: int = 2) -> tuple[str, bool]:
    """(option to publish, held). Within one intent version a changed choice must repeat for
    confirm_rounds consecutive rounds before it replaces the active option; the first choice after
    an intent change is used at once. Smooths single-round flips; it never restricts which option
    the LLM may pick."""
    st = _OPTION_STATE
    if st.get("intent_version") != intent_version or "active" not in st:
        st.clear()
        st.update(intent_version=intent_version, active=chosen, candidate=None, streak=0)
        return chosen, False
    if chosen == st["active"]:
        st.update(candidate=None, streak=0)
        return chosen, False
    st["streak"] = st["streak"] + 1 if st.get("candidate") == chosen else 1
    st["candidate"] = chosen
    if st["streak"] >= max(1, int(confirm_rounds)):
        st.update(active=chosen, candidate=None, streak=0)
        return chosen, False
    return st["active"], True


def log_exchange(cfg: dict, record: dict) -> None:
    """Append one LLM call (input + raw output + what was executed) to llm.exchange_log (JSONL), if set.
    Kept outside the DB (which experiment runs recreate) so a teacher model's answers can later be
    mined as few-shot examples. {date} in the path expands to YYYYMMDD."""
    path = (cfg.get("llm") or {}).get("exchange_log")
    if not path:
        return
    try:
        target = Path(str(path).replace("{date}", time.strftime("%Y%m%d"))).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    except OSError as exc:  # never let logging break the control loop
        LOG.warning("exchange log write failed: %s", exc)


def extract_option_action(guidance: dict, options: list[dict], source: str = "llm") -> dict:
    """The llm_action for the chosen option: its range as bounds, its midpoint as the ratio."""
    if not isinstance(guidance, dict):
        raise ValueError("LLM guidance must be a JSON object")
    chosen = str(guidance.get("option", (guidance.get("action") or {}).get("option", ""))).strip().strip('"')
    if not chosen and "priority_slice" in guidance:
        prio = str(guidance.get("priority_slice") or "none").strip()
        strength = str(guidance.get("strength") or "moderate").strip().lower()
        chosen = "balanced" if prio.lower() in ("none", "", "null", "balanced") else f"{strength}_{prio}"
    match = next((o for o in options if o["id"] == chosen), None)
    if match is None:
        raise ValueError(f"LLM chose unknown option {chosen!r}; expected one of {[o['id'] for o in options]}")
    try:
        confidence = max(0.0, min(1.0, float(guidance.get("confidence", 1.0))))
    except (TypeError, ValueError):
        confidence = 1.0
    return {"control_type": "prb", "prb_ratio": dict(match["ratio"]), "bounds": json.loads(json.dumps(match["bounds"])),
            "confidence": confidence, "reason": str(guidance.get("reason", "")), "source": source, "option": match["id"]}


def _compact_state_v2(state: list[dict], slice_catalog: list[dict]) -> list[dict]:
    """Like _compact_state, but without wall-clock timestamps and with values at a stable resolution.

    Absolute start/end timestamps changed every call, so two prompts for the same network state
    were never identical; with greedy decoding that alone flipped a small model between answers.
    Windows are labelled relative to the newest one instead ("-30s..-20s")."""
    allowed = sorted({slice_key(s["sst"], s["sd"]) for s in slice_catalog})
    newest_end = max((int(w.get("end_ts_ms") or 0) for w in state), default=0)
    compact = []
    for window in state:
        by_key = {str(item.get("key")): item for item in window.get("slices", [])}
        ago_start = round((newest_end - int(window.get("start_ts_ms") or 0)) / 1000)
        ago_end = round((newest_end - int(window.get("end_ts_ms") or 0)) / 1000)
        slices = []
        for key in allowed:
            item = by_key.get(key) or {}
            dl = item.get("mean_dl_th_mbps")
            share = item.get("mean_prb_usage_share")
            buf = item.get("mean_dl_buffer_bytes")
            slices.append({
                "k": key,
                "ue": item.get("ue_count"),
                "dl_mbps": None if dl is None else round(float(dl), 1),
                "prb_share": None if share is None else round(float(share), 2),
                "buf_mb": None if buf is None else round(float(buf) / 1e6, 1),
                "available": bool(item.get("available")),
            })
        compact.append({
            "window": f"-{ago_start}s..-{ago_end}s" if ago_end else f"-{ago_start}s..now",
            "available": bool(window.get("available")) and all(key in by_key and by_key[key].get("available") for key in allowed),
            "slices": slices,
        })
    return compact


def _priority_rule(intent: str, slice_catalog: list[dict], policy_constraints: dict, priority_min_gap_prb: int) -> str:
    """Explicit minimum share for the priority slice (prompt v2). Calibrated constraints win."""
    keys = [slice_key(s["sst"], s["sd"]) for s in slice_catalog]
    ctx = _policy_context(intent, policy_constraints, slice_catalog)
    priority = ctx["priority_slice"]
    if priority not in keys or len(keys) != 2:
        return ""
    other = next(key for key in keys if key != priority)
    if ctx["priority_min_ratio"] > 50:
        min_ratio = int(-(-ctx["priority_min_ratio"] // 1))
    else:
        gap = max(0, min(100, int(priority_min_gap_prb)))
        min_ratio = (100 + gap + 1) // 2
    if min_ratio <= 50:
        return ""
    return (f"Slice {priority} has priority: give it at least {min_ratio}% of the PRBs "
            f"(at least {2 * min_ratio - 100} points more than {other}). ")


def prompt_state(state: list[dict], slice_catalog: list[dict], prompt_version: str) -> list[dict]:
    """The network state exactly as the given prompt version embeds it."""
    return _compact_state(state, slice_catalog) if prompt_version == "v1" else _compact_state_v2(state, slice_catalog)


def rebuild_prompt(record: dict, cfg: dict) -> str:
    """The exact prompt of a logged LLM call (llm.exchange_log record): fixed text from the code,
    dynamic parts (intent, prompt-form state, constraints, params) from the record."""
    options = prb_options(cfg, cfg["slice_catalog"]) if record["prompt_version"] == "options" else None
    return build_prompt(record["intent"], [], cfg["slice_catalog"], int(record.get("priority_min_gap_prb", 0)),
                        record.get("prompt_constraints") or {}, record["prompt_version"], options,
                        compact_state=record["state"])


def build_prompt(
    intent: str,
    state: list[dict],
    slice_catalog: list[dict],
    priority_min_gap_prb: int = 0,
    policy_constraints: dict | None = None,
    prompt_version: str = "v1",
    options: list[dict] | None = None,
    compact_state: list[dict] | None = None,
) -> str:
    """compact_state: the state already in the version's prompt form (prompt_state()); used to
    rebuild a logged prompt without the raw state."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt_version {prompt_version!r}; expected one of {PROMPT_VERSIONS}")
    compact = compact_state if compact_state is not None else prompt_state(state, slice_catalog, prompt_version)
    if prompt_version == "options":
        if not options:
            raise ValueError("prompt 'options' needs the PRB option list")
        return _build_prompt_options(intent, compact, slice_catalog, options)
    if prompt_version == "v2":
        return _build_prompt_v2(intent, compact, slice_catalog, priority_min_gap_prb, policy_constraints or {})
    keys = [slice_key(s["sst"], s["sd"]) for s in slice_catalog]
    compact_state = compact
    example_ratio = {key: 100 // len(keys) for key in keys}
    if keys:
        example_ratio[keys[0]] += 100 - sum(example_ratio.values())
    example = {
        "control_type": "prb",
        "action": {
            "prb_ratio": example_ratio,
            "confidence": 0.8,
            "reason": "short",
        },
    }
    return (
        "You are an O-RAN rAPP. Return exactly one minified JSON object and no markdown. "
        "Choose integer DL PRB ratios for the listed slice keys. "
        "The ratios must be 0..100 and sum exactly 100. "
        "Choose a preferred ratio that protects the throughput floor while maximizing the priority slice. "
        f"Intent: {intent}. "
        f"Slice keys: {','.join(keys)}. "
        f"Three ordered 10-second state windows JSON (oldest first): {json.dumps(compact_state, separators=(',', ':'))}. "
        f"Calibrated policy constraints JSON: {json.dumps(policy_constraints or {}, separators=(',', ':'))}. "
        f"Required JSON shape example: {json.dumps(example, separators=(',', ':'))}. "
        "Return only control_type and action using that exact compact shape. "
        "Replace the example ratios with your chosen action. Use numbers, not strings. "
        "Keep action.reason to at most four words."
    )


def _build_prompt_v2(intent: str, compact: list[dict], slice_catalog: list[dict],
                     priority_min_gap_prb: int, policy_constraints: dict) -> str:
    """Prompt v2: relative state windows, a value-free output shape (v1's 50/50 example anchored the
    first slice's value), and the priority requirement stated explicitly."""
    keys = [slice_key(s["sst"], s["sd"]) for s in slice_catalog]
    shape = ('{"control_type":"prb","action":{"prb_ratio":{'
             + ",".join(f'"{key}":<integer>' for key in keys)
             + '},"confidence":<0..1>,"reason":"<at most four words>"}}')
    constraints = (f"Calibrated policy constraints JSON: {json.dumps(policy_constraints, separators=(',', ':'))}. "
                   if policy_constraints else "")
    return (
        "You are an O-RAN rAPP. Return exactly one minified JSON object and no markdown. "
        "Choose integer DL PRB ratios for the listed slice keys. "
        "The ratios must be 0..100 and sum exactly 100. "
        "Choose a preferred ratio that protects the throughput floor while maximizing the priority slice. "
        f"Intent: {intent}. "
        + _priority_rule(intent, slice_catalog, policy_constraints, priority_min_gap_prb)
        + f"Slice keys: {','.join(keys)}. "
        "Three 10-second state windows, oldest first, times relative to now "
        f"(dl_mbps = DL throughput, buf_mb = RLC buffer): {json.dumps(compact, separators=(',', ':'))}. "
        + constraints
        + f"Output JSON shape, replace every <...> with your value: {shape}. "
        "Use numbers, not strings."
    )


def publish_policy(cfg: dict, policy_id: str, payload: dict) -> None:
    if cfg.get("a1", {}).get("transport") != "http":
        with connect_db(cfg["db_path"]) as conn:
            init_schema(conn)
            put_policy(conn, policy_id, payload)
        return
    body = json.dumps(payload, sort_keys=True).encode("utf-8")
    host = cfg["a1"].get("host", "127.0.0.1")
    port = int(cfg["a1"].get("port", 8088))
    request = urllib.request.Request(
        f"http://{host}:{port}/a1-p/policies/{policy_id}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"A1 policy POST failed with HTTP {response.status}")


def run_once(cfg: dict, intent_payload: dict) -> dict:
    intent = str(intent_payload["intent"])
    client = cached_llm_client(cfg)
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        state = latest_network_state(
            conn,
            int(cfg.get("llm", {}).get("state_window_ms", 10000)),
            int(cfg.get("llm", {}).get("state_window_count", 3)),
        )
        intent_constraints = intent_payload.get("scope", {}).get("policy_constraints", {})
        # llm.use_calibrated_constraints=false (e.g. the DeepSeek backend): the LLM neither sees the
        # calibrated bounds nor gets projected onto them - its own split is the guidance. The intent's
        # constraints still define the policy context (priority, protected slice, floor) for the reward.
        use_cal = bool(cfg.get("llm", {}).get("use_calibrated_constraints", True))
        policy_constraints = intent_constraints if use_cal else {}
        prompt_version = str(cfg.get("llm", {}).get("prompt_version", "v1"))
        options = prb_options(cfg, cfg["slice_catalog"]) if prompt_version == "options" else None
        prompt = build_prompt(
            intent,
            state,
            cfg["slice_catalog"],
            int(cfg.get("llm", {}).get("priority_min_gap_prb", 30)),
            policy_constraints,
            prompt_version,
            options,
        )
        policy_id = cfg["control"]["policy_id"]
        call_started = time.time()
        guidance = client.complete(prompt)
        exchange = {
            "ts_ms": int(call_started * 1000), "latency_s": round(time.time() - call_started, 3),
            "backend": cfg.get("llm", {}).get("backend"), "model": cfg.get("llm", {}).get("model"),
            "prompt_version": prompt_version, "intent": intent, "intent_version": intent_payload.get("_version"),
            # dynamic parts only - the fixed prompt text is rebuilt by rebuild_prompt(record, cfg)
            "prompt_constraints": policy_constraints,
            "priority_min_gap_prb": int(cfg.get("llm", {}).get("priority_min_gap_prb", 30)),
            "state": prompt_state(state, cfg["slice_catalog"], prompt_version),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "raw_output": copy.deepcopy(guidance),
        }
        try:
            if options is not None:
                # Option selection: the LLM's choice is the guidance (its range = bounds); no
                # calibrated projection - the near-RT controller decides inside the range.
                llm_action = extract_option_action(guidance, options, source=cfg.get("llm", {}).get("provider", "llm"))
                chosen = llm_action["option"]
                published, held = confirm_option(intent_payload.get("_version"), chosen,
                                                  int(cfg.get("llm", {}).get("option_confirm_rounds", 2)))
                if held:
                    match = next(o for o in options if o["id"] == published)
                    llm_action.update(option=published, prb_ratio=dict(match["ratio"]),
                                      bounds=json.loads(json.dumps(match["bounds"])))
                llm_action["option_chosen"], llm_action["option_held"] = chosen, held
                raw_preferred_ratio = dict(llm_action["prb_ratio"])
            else:
                llm_action = extract_llm_action(
                    guidance,
                    cfg["slice_catalog"],
                    source=cfg.get("llm", {}).get("provider", "llm"),
                    bound_tolerance_prb=int(cfg.get("llm", {}).get("guidance_bound_tolerance_prb", 15)),
                )
                raw_preferred_ratio = dict(llm_action["prb_ratio"])
                if policy_constraints:
                    safe_bounds = extract_guidance_bounds(
                        {"bounds": policy_constraints.get("bounds", {})}, cfg["slice_catalog"]
                    )
                    llm_action["prb_ratio"] = project_prb_ratios(
                        llm_action["prb_ratio"], safe_bounds, cfg["slice_catalog"]
                    )
                    llm_action["bounds"] = safe_bounds
        except ValueError as exc:
            active = get_active_policy(conn, policy_id)
            print(f"Rejecting invalid LLM action: {exc}", flush=True)
            log_exchange(cfg, {**exchange, "status": "rejected", "error": str(exc)})
            if active is not None:
                return active
            raise
        guidance = dict(guidance)
        guidance["preferred_ratio"] = raw_preferred_ratio
        guidance["a1_target_ratio"] = dict(llm_action["prb_ratio"])
        guidance["bounds"] = llm_action["bounds"]
        guidance["policy_context"] = _policy_context(intent, intent_constraints, cfg["slice_catalog"])
        guidance["calibrated_constraints_applied"] = bool(policy_constraints)
        guidance["prompt_version"] = prompt_version
        guidance["llm_backend"] = cfg.get("llm", {}).get("backend")
        if options is not None:
            guidance["option"] = llm_action["option"]
            guidance["option_chosen"] = llm_action["option_chosen"]
            guidance["option_held"] = llm_action["option_held"]
        a1_payload = {
            "policy_id": policy_id,
            "intent": intent,
            "scope": intent_payload.get("scope", {"slices": cfg["slice_catalog"]}),
            "guidance": guidance,
            "llm_action": llm_action,
            "valid_for_ms": int(intent_payload.get("valid_for_ms", cfg["period_ms"]["llm"])),
            "intent_version": int(intent_payload.get("_version", 0)),
        }
        conn.execute(
            "INSERT INTO llm_guidance(ts_ms, policy_id, intent, guidance_json, model, prompt_hash, prompt) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (
                now_ms(),
                policy_id,
                intent,
                json.dumps(guidance, sort_keys=True),
                cfg["llm"]["model"],
                hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                prompt,  # shown in the GUI's Experiment log tab
            ),
        )
        conn.commit()
    publish_policy(cfg, policy_id, a1_payload)
    log_exchange(cfg, {**exchange, "status": "published", "executed_ratio": llm_action.get("prb_ratio"),
                       "bounds": llm_action.get("bounds"), "policy_context": guidance.get("policy_context"),
                       "option": guidance.get("option")})
    return a1_payload


def ensure_seed_intent(cfg: dict, intent_id: str, intent: str, *, replace: bool = False) -> dict:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        active = get_active_intent(conn, intent_id)
        if active is not None and (not replace or active.get("intent") == intent):
            return active
        payload = {
            "intent_id": intent_id,
            "intent": intent,
            "scope": {"slices": cfg["slice_catalog"]},
            "valid_for_ms": cfg["period_ms"]["llm"],
        }
        put_intent(conn, intent_id, payload)
        return get_active_intent(conn, intent_id) or payload


def latest_intent(cfg: dict, intent_id: str) -> dict | None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        return get_active_intent(conn, intent_id)


def _next_future_deadline(deadline: float, now: float, period_s: float) -> float:
    if now < deadline:
        return deadline
    elapsed_periods = int((now - deadline) / period_s) + 1
    return deadline + max(1, elapsed_periods) * period_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--intent-id", default="slice-prb-intent")
    parser.add_argument("--intent", help="Explicit startup intent; replaces different persisted intent text")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--backend", help="LLM backend from llm.backends in the config (default: llm.backend)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = apply_llm_backend(load_config(args.config), args.backend)
    LOG.info("LLM backend=%s model=%s prompt_version=%s", cfg["llm"]["backend"], cfg["llm"].get("model"),
             cfg["llm"].get("prompt_version", "v1"))
    ensure_seed_intent(cfg, args.intent_id,
                       args.intent or "maximize weighted slice throughput while respecting fairness",
                       replace=args.intent is not None)
    last_intent_version = None
    period_s = max(0.001, cfg["period_ms"]["llm"] / 1000.0)
    next_periodic_run = time.monotonic()
    poll_s = max(0.05, float(cfg.get("llm", {}).get("intent_poll_ms", 200)) / 1000.0)
    while True:
        cycle_started = time.monotonic()
        try:
            intent_payload = latest_intent(cfg, args.intent_id)
            version = intent_payload.get("_version") if intent_payload else None
            due = cycle_started >= next_periodic_run
            changed = version != last_intent_version
            if intent_payload is not None and (changed or due):
                guidance = run_once(cfg, intent_payload)
                LOG.info("published policy=%s llm_action=%s", guidance.get("policy_id"), guidance.get("llm_action"))
                last_intent_version = version
                cycle_completed = time.monotonic()
                if due or cycle_completed >= next_periodic_run:
                    next_periodic_run = _next_future_deadline(next_periodic_run, cycle_completed, period_s)
        except Exception:
            LOG.exception("LLM guidance cycle failed; preserving the last active A1 policy")
            if args.once:
                raise
        if args.once:
            return
        time.sleep(poll_s)


if __name__ == "__main__":
    main()
