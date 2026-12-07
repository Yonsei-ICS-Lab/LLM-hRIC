import json
import os
import time
from pathlib import Path

from .config import normalize_sd, slice_key


def now_ms() -> int:
    return int(time.time() * 1000)


def validate_prb_policy(policy: dict) -> dict:
    entries = policy.get("policies")
    if not isinstance(entries, list) or not entries:
        raise ValueError("policy must contain a non-empty policies list")

    total = 0
    normalized = []
    for entry in entries:
        plmn = str(entry["plmn"])
        if not plmn.isdigit() or len(plmn) not in (5, 6):
            raise ValueError(f"invalid PLMN {plmn}")
        sst = int(entry["sst"])
        if sst < 0 or sst > 255:
            raise ValueError(f"invalid SST {sst}")
        sd = normalize_sd(entry["sd"])
        min_prb = int(entry.get("min_prb", 0))
        max_prb = int(entry.get("max_prb", 100))
        dedicated_prb = int(entry["dedicated_prb"])
        if not (0 <= min_prb <= dedicated_prb <= max_prb <= 100):
            raise ValueError(f"invalid PRB ratio for {sst}/{sd}")
        total += dedicated_prb
        normalized.append(
            {
                "plmn": plmn,
                "sst": sst,
                "sd": sd,
                "min_prb": min_prb,
                "max_prb": max_prb,
                "dedicated_prb": dedicated_prb,
            }
        )
    if total > 100:
        raise ValueError("sum of dedicated_prb exceeds 100")
    return {"policies": normalized}


def write_prb_policy_file(path: str, policy: dict) -> dict:
    normalized = validate_prb_policy(policy)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    return normalized


def policy_from_ratios(
    slice_catalog: list[dict],
    ratios: dict[str, int],
    min_prb: int = 0,
    max_prb: int = 100,
    bounds: dict[str, dict[str, int]] | None = None,
) -> dict:
    policies = []
    for item in slice_catalog:
        key = slice_key(item["sst"], item["sd"])
        item_bounds = (bounds or {}).get(key, {})
        policies.append(
            {
                "plmn": str(item["plmn"]),
                "sst": int(item["sst"]),
                "sd": normalize_sd(item["sd"]),
                "min_prb": int(item_bounds.get("min_prb", min_prb)),
                "max_prb": int(item_bounds.get("max_prb", max_prb)),
                "dedicated_prb": int(ratios.get(key, 0)),
            }
        )
    return validate_prb_policy({"policies": policies})
