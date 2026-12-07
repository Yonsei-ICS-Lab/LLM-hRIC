from __future__ import annotations

from .config import slice_key


def _slice_keys(slice_catalog: list[dict]) -> list[str]:
    return [slice_key(item["sst"], item["sd"]) for item in slice_catalog]


def intent_priority_slice(intent: str, slice_catalog: list[dict]) -> str | None:
    import re

    text = str(intent).lower()
    for key in _slice_keys(slice_catalog):
        sst, sd = key.split(":", 1)
        pattern = (
            rf"(?:prioriti[sz]e\s+(?:the\s+)?(?:slice\s+)?|priority\s+(?:slice\s+)?)"
            rf"(?:(?:{re.escape(sst)}):)?(?:0x)?{re.escape(sd)}\b"
        )
        if re.search(pattern, text):
            return key
    return None


def enforce_intent_priority(
    action: dict,
    intent: str,
    slice_catalog: list[dict],
    min_gap_prb: int = 30,
    bound_tolerance_prb: int = 10,
) -> dict:
    """Turn qualitative priority into an auditable two-slice PRB guardrail."""
    keys = _slice_keys(slice_catalog)
    priority = intent_priority_slice(intent, slice_catalog)
    if priority is None or len(keys) != 2:
        return action
    other = next(key for key in keys if key != priority)
    ratios = project_prb_ratios(
        action.get("prb_ratio", {}),
        {key: {"min_prb": 0, "max_prb": 100} for key in keys},
        slice_catalog,
    )
    gap = max(0, min(100, int(min_gap_prb)))
    required_priority = (100 + gap + 1) // 2
    if ratios[priority] < required_priority:
        ratios[priority] = required_priority
        ratios[other] = 100 - required_priority
    tolerance = max(0, min(49, int(bound_tolerance_prb)))
    bounds = {
        key: {
            "min_prb": max(0, ratios[key] - tolerance),
            "max_prb": min(100, ratios[key] + tolerance),
        }
        for key in keys
    }
    result = dict(action)
    result["prb_ratio"] = ratios
    result["bounds"] = bounds
    result["priority_slice"] = priority
    result["priority_min_gap_prb"] = gap
    return result


def _coerce_ratio_map(raw: object, slice_catalog: list[dict]) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise ValueError("LLM action ratio must be a JSON object")

    allowed = set(_slice_keys(slice_catalog))
    ratios: dict[str, int] = {}
    for key, value in raw.items():
        key = str(key)
        if key not in allowed:
            raise ValueError(f"LLM action contains unknown slice key {key}")
        try:
            ratio = int(round(float(value)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"LLM action ratio for {key} is not numeric") from exc
        if ratio < 0 or ratio > 100:
            raise ValueError(f"LLM action ratio for {key} is outside 0..100")
        ratios[key] = ratio

    for key in allowed:
        ratios.setdefault(key, 0)
    if sum(ratios.values()) > 100:
        raise ValueError(f"LLM action total ratio exceeds 100: {sum(ratios.values())}")
    return {key: ratios[key] for key in _slice_keys(slice_catalog)}


def extract_llm_action(
    guidance: dict,
    slice_catalog: list[dict],
    source: str = "gemma",
    bound_tolerance_prb: int = 15,
) -> dict:
    """Extract and validate a PRB action from an LLM JSON response.

    Accepted shapes:
    - {"action": {"prb_ratio": {"1:ffffff": 70, ...}, "confidence": 0.8}}
    - {"llm_action": {"prb_ratio": ...}}
    - {"prb_ratio": ...}
    - {"preferred_ratio": ...}
    """
    if not isinstance(guidance, dict):
        raise ValueError("LLM guidance must be a JSON object")

    action = guidance.get("llm_action")
    if not isinstance(action, dict):
        action = guidance.get("action")
    if not isinstance(action, dict):
        action = guidance

    ratio_obj = action.get("prb_ratio")
    if ratio_obj is None:
        ratio_obj = action.get("preferred_ratio")
    if ratio_obj is None:
        ratio_obj = guidance.get("preferred_ratio")

    ratios = _coerce_ratio_map(ratio_obj, slice_catalog)
    confidence_raw = action.get("confidence", guidance.get("confidence", 1.0))
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 1.0
    confidence = max(0.0, min(1.0, confidence))

    bounds_source = dict(guidance)
    if isinstance(action.get("bounds"), dict):
        bounds_source["bounds"] = action["bounds"]
    raw_bounds = extract_guidance_bounds(bounds_source, slice_catalog)
    tolerance = max(0, min(100, int(bound_tolerance_prb)))
    target_bounds = {
        key: {
            "min_prb": max(0, ratio - tolerance),
            "max_prb": min(100, ratio + tolerance),
        }
        for key, ratio in ratios.items()
    }
    bounds = {
        key: {
            "min_prb": max(raw_bounds[key]["min_prb"], target_bounds[key]["min_prb"]),
            "max_prb": min(raw_bounds[key]["max_prb"], target_bounds[key]["max_prb"]),
        }
        for key in ratios
    }
    feasible = (
        all(bounds[key]["min_prb"] <= ratios[key] <= bounds[key]["max_prb"] for key in ratios)
        and sum(item["min_prb"] for item in bounds.values()) <= 100
        and sum(item["max_prb"] for item in bounds.values()) >= 100
    )
    if not feasible:
        bounds = target_bounds
    return {
        "control_type": "prb",
        "prb_ratio": ratios,
        "confidence": confidence,
        "reason": str(action.get("reason", guidance.get("reason", ""))),
        "source": source,
        "bounds": bounds,
    }


def extract_guidance_bounds(guidance: dict, slice_catalog: list[dict]) -> dict[str, dict[str, int]]:
    body = guidance.get("guidance", guidance) if isinstance(guidance, dict) else {}
    if not isinstance(body, dict):
        body = {}
    raw = body.get("bounds", guidance.get("bounds", {}) if isinstance(guidance, dict) else {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("LLM guidance bounds must be a JSON object")

    keys = _slice_keys(slice_catalog)
    bounds: dict[str, dict[str, int]] = {}
    for key in keys:
        item = raw.get(key, {})
        if not isinstance(item, dict):
            raise ValueError(f"LLM bounds for {key} must be an object")
        min_prb = int(item.get("min_prb", 0))
        max_prb = int(item.get("max_prb", 100))
        if not 0 <= min_prb <= max_prb <= 100:
            raise ValueError(f"invalid LLM PRB bounds for {key}: {min_prb}..{max_prb}")
        bounds[key] = {"min_prb": min_prb, "max_prb": max_prb}
    if sum(item["min_prb"] for item in bounds.values()) > 100:
        raise ValueError("sum of LLM min_prb bounds exceeds 100")
    if sum(item["max_prb"] for item in bounds.values()) < 100:
        raise ValueError("sum of LLM max_prb bounds is below 100")
    return bounds


def project_prb_ratios(
    ratios: dict[str, float],
    bounds: dict[str, dict[str, int]],
    slice_catalog: list[dict],
) -> dict[str, int]:
    """Project ratios to integer per-slice bounds while using all 100 PRBs."""
    keys = _slice_keys(slice_catalog)
    values = {
        key: max(bounds[key]["min_prb"], min(bounds[key]["max_prb"], int(round(float(ratios.get(key, 0))))))
        for key in keys
    }
    total = sum(values.values())
    while total < 100:
        candidates = [key for key in keys if values[key] < bounds[key]["max_prb"]]
        if not candidates:
            raise ValueError("PRB bounds cannot reach a total allocation of 100")
        key = max(candidates, key=lambda item: (float(ratios.get(item, 0)) - values[item], -keys.index(item)))
        values[key] += 1
        total += 1
    while total > 100:
        candidates = [key for key in keys if values[key] > bounds[key]["min_prb"]]
        if not candidates:
            raise ValueError("PRB bounds cannot reduce allocation to 100")
        key = max(candidates, key=lambda item: (values[item] - float(ratios.get(item, 0)), -keys.index(item)))
        values[key] -= 1
        total -= 1
    return values


def ddpg_weight_for_steps(train_steps: int, warmup_steps: int, ramp_steps: int, max_ddpg_weight: float) -> float:
    if train_steps < warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return max(0.0, min(1.0, max_ddpg_weight))
    progress = (train_steps - warmup_steps) / ramp_steps
    return max(0.0, min(max_ddpg_weight, progress * max_ddpg_weight))


def normalize_ratio_sum(ratios: dict[str, float], slice_catalog: list[dict]) -> dict[str, int]:
    keys = _slice_keys(slice_catalog)
    rounded = {key: max(0, min(100, int(round(float(ratios.get(key, 0)))))) for key in keys}
    total = sum(rounded.values())
    if total <= 100:
        return rounded
    scale = 100.0 / total
    scaled = {key: int(rounded[key] * scale) for key in keys}
    remainder = 100 - sum(scaled.values())
    for key in keys:
        if remainder <= 0:
            break
        if rounded[key] > 0:
            scaled[key] += 1
            remainder -= 1
    return scaled


def fuse_prb_ratios(llm_ratios: dict[str, int], ddpg_ratios: dict[str, int], ddpg_weight: float, slice_catalog: list[dict]) -> dict[str, int]:
    ddpg_weight = max(0.0, min(1.0, ddpg_weight))
    llm_weight = 1.0 - ddpg_weight
    fused = {}
    for key in _slice_keys(slice_catalog):
        fused[key] = llm_weight * float(llm_ratios.get(key, 0)) + ddpg_weight * float(ddpg_ratios.get(key, 0))
    return normalize_ratio_sum(fused, slice_catalog)
