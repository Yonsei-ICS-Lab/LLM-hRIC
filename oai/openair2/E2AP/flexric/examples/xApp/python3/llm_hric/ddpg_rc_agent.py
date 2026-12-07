import argparse
from collections import deque
import hashlib
import json
import logging
import math
from pathlib import Path
import queue
import random
import re
import subprocess
import threading
import time
import uuid

import torch
from torch import nn
import torch.nn.functional as F

from .a1_policy_server import get_active_policy
from .async_ddpg import ActorSnapshotWatcher, async_training_enabled, insert_replay_transition
from .ai_policy import (
    extract_guidance_bounds,
    extract_llm_action,
    intent_priority_slice,
    project_prb_ratios,
)
from .config import load_config, normalize_sd, slice_key
from .control_timing import finalize_timing, observation_logger, emit_stage
from .gui_state import insert_applied_prb_policy
from .policy import now_ms, policy_from_ratios, write_prb_policy_file
from .rc_actuator import RcActuatorError, apply_policy
from .schema import connect_db, init_schema


ARMS = ("static_equal", "llm_only", "ddpg_only", "llm_guided_ddpg")
LOG = logging.getLogger(__name__)


class ControllerTickRecorder:
    """Write controller timing telemetry without blocking the decision loop."""

    _STOP = object()

    def __init__(self, cfg: dict, run_id: str | None):
        self.cfg = cfg
        self.run_id = run_id
        self.items = queue.Queue()
        self.error: Exception | None = None
        self.thread = None
        if run_id:
            self.thread = threading.Thread(target=self._run, name=f"controller-ticks-{run_id}", daemon=True)
            self.thread.start()

    def submit(self, row: dict) -> None:
        if self.thread is not None:
            self.items.put(row)

    def _write(self, rows: list[dict]) -> None:
        with connect_db(self.cfg["db_path"]) as conn:
            init_schema(conn)
            conn.executemany(
                """INSERT INTO controller_ticks(
                     run_id,phase,scheduled_ts_ms,wake_ts_ms,jitter_ms,elapsed_periods,
                     state_ts_ms,state_fresh,skip_reason,action_issued,action_ts_ms,policy_version)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        self.run_id, row["phase"], row["scheduled_ts_ms"], row["wake_ts_ms"],
                        row["jitter_ms"], row["elapsed_periods"], row.get("state_ts_ms"),
                        int(row.get("state_fresh", False)), row.get("skip_reason"),
                        int(row.get("action_issued", False)), row.get("action_ts_ms"),
                        row.get("policy_version"),
                    )
                    for row in rows
                ],
            )
            conn.commit()

    def _run(self) -> None:
        batch = []
        try:
            while True:
                try:
                    item = self.items.get(timeout=0.1)
                except queue.Empty:
                    item = None
                if item is self._STOP:
                    if batch:
                        self._write(batch)
                    return
                if item is not None:
                    batch.append(item)
                if len(batch) >= 32 or (batch and item is None):
                    self._write(batch)
                    batch.clear()
        except Exception as exc:  # surfaced to the runner on close
            self.error = exc

    def close(self) -> None:
        if self.thread is None:
            return
        self.items.put(self._STOP)
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError("controller tick recorder did not stop")
        if self.error is not None:
            raise RuntimeError(f"controller tick recorder failed: {self.error}") from self.error


def _state_age_ms(state: dict) -> int | None:
    ts_ms = int(state.get("ts_ms") or 0)
    if ts_ms <= 0:
        return None
    return max(0, now_ms() - ts_ms)


def _require_fresh_state(cfg: dict, state: dict) -> None:
    max_age_ms = int(cfg.get("ddpg", {}).get("max_state_age_ms", 0))
    if max_age_ms <= 0:
        return
    age_ms = _state_age_ms(state)
    if age_ms is None:
        raise RuntimeError("network_state is unavailable")
    if max_age_ms > 0 and age_ms > max_age_ms:
        raise RuntimeError(f"network_state is stale: age_ms={age_ms} limit_ms={max_age_ms}")


def _slice_order(slice_catalog: list[dict]) -> list[str]:
    return [slice_key(item["sst"], item["sd"]) for item in slice_catalog]


def _guidance_payload(guidance: dict) -> dict:
    body = guidance.get("guidance", guidance)
    return body if isinstance(body, dict) else {}


def _policy_context(guidance: dict) -> dict:
    body = _guidance_payload(guidance)
    candidates = (
        body.get("policy_context"),
        guidance.get("policy_context"),
        guidance.get("scope", {}).get("policy_constraints") if isinstance(guidance.get("scope"), dict) else None,
    )
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate:
            return candidate
    return {}


def _preferred_ratios(guidance: dict, slice_catalog: list[dict]) -> dict[str, float]:
    preferred = _guidance_payload(guidance).get("preferred_ratio", {})
    if not isinstance(preferred, dict):
        preferred = {}
    count = max(1, len(slice_catalog))
    return {key: float(preferred.get(key, 100 / count)) for key in _slice_order(slice_catalog)}


def _fairness_floor_mbps(guidance: dict) -> float:
    context = _policy_context(guidance)
    if context.get("sla_floor_mbps") is not None:
        return max(0.0, float(context["sla_floor_mbps"]))
    text = " ".join(
        str(value)
        for value in (
            guidance.get("intent", ""),
            _guidance_payload(guidance).get("objective", ""),
            json.dumps(_guidance_payload(guidance).get("constraints", {}), sort_keys=True),
        )
    )
    match = re.search(r"(?:above|at or above|>=)\s*([0-9]+(?:\.[0-9]+)?)\s*Mbps", text, flags=re.IGNORECASE)
    return float(match.group(1)) if match else 0.0


def _priority_min_ratio(guidance: dict) -> float:
    context = _policy_context(guidance)
    if context.get("priority_min_ratio") is not None:
        return max(0.0, min(100.0, float(context["priority_min_ratio"])))
    text = " ".join(
        str(value)
        for value in (
            guidance.get("intent", ""),
            _guidance_payload(guidance).get("objective", ""),
            json.dumps(_guidance_payload(guidance).get("constraints", {}), sort_keys=True),
        )
    )
    match = re.search(
        r"(?:allocate|assign|reserve).*?(?:at least|>=)\s*([0-9]+(?:\.[0-9]+)?)\s*%.*?(?:priority|prioritized)",
        text,
        flags=re.IGNORECASE,
    )
    return max(0.0, min(100.0, float(match.group(1)))) if match else 0.0


def _protected_slice(guidance: dict, slice_catalog: list[dict]) -> str | None:
    explicit = _policy_context(guidance).get("protected_slice")
    if explicit in _slice_order(slice_catalog):
        return str(explicit)
    intent = str(guidance.get("intent", "")).lower()
    keys = _slice_order(slice_catalog)
    for key in keys:
        sd = key.split(":", 1)[1]
        if re.search(rf"(?:keep|maintain).*?(?:0x)?{re.escape(sd)}.*?(?:above|at or above|>=)", intent):
            return key
    return keys[-1] if keys else None


def _priority_slice(guidance: dict, slice_catalog: list[dict]) -> str | None:
    explicit = _policy_context(guidance).get("priority_slice")
    if explicit in _slice_order(slice_catalog):
        return str(explicit)
    return intent_priority_slice(str(guidance.get("intent", "")), slice_catalog)


def latest_state(conn, slice_catalog: list[dict]) -> dict:
    rows = {}
    timestamps = []
    for item in slice_catalog:
        sd = normalize_sd(item["sd"])
        fetched = conn.execute(
            "SELECT * FROM network_state WHERE sst = ? AND sd = ? ORDER BY ts_ms DESC LIMIT 1",
            (int(item["sst"]), sd),
        ).fetchone()
        row = dict(fetched) if fetched else {}
        if fetched:
            timestamps.append(int(fetched["ts_ms"]))
        applied_row = conn.execute(
            "SELECT dedicated_prb FROM applied_prb_policy WHERE sst = ? AND sd = ? AND applied = 1 ORDER BY ts_ms DESC LIMIT 1",
            (int(item["sst"]), sd),
        ).fetchone()
        row["applied_prb_ratio"] = int(applied_row["dedicated_prb"]) if applied_row else 0
        rows[slice_key(item["sst"], item["sd"])] = row
    state_ts = min(timestamps) if len(timestamps) == len(slice_catalog) else 0
    provenance = []
    if state_ts:
        provenance = [dict(row) for row in conn.execute(
            "SELECT * FROM ue_metric_provenance WHERE ts_ms = ? ORDER BY ue_id", (state_ts,)
        ).fetchall()]
    quality = {
        "window_start_ms": min((int(row["window_start_ms"]) for row in provenance), default=state_ts),
        "window_end_ms": max((int(row["window_end_ms"]) for row in provenance), default=state_ts),
        "computed_ts_ms": max((int(row["computed_ts_ms"]) for row in provenance), default=state_ts),
        "mapped_ues": sum(int(row.get("mapping_valid", 0)) for row in provenance),
        "counter_reset": any(int(row.get("counter_reset", 0)) for row in provenance),
        "sources_valid": bool(provenance) and all(
            int(row.get("mapping_valid", 0)) and int(row.get("source_sample_count", 0)) > 0
            for row in provenance
        ),
        "provenance": provenance,
    }
    return {"ts_ms": state_ts, "slices": rows, "quality": quality}


def _llm_action_payload(guidance: dict, slice_catalog: list[dict]) -> dict:
    try:
        return extract_llm_action(guidance, slice_catalog, source="a1")
    except ValueError:
        preferred = _preferred_ratios(guidance, slice_catalog)
        return {
            "control_type": "prb",
            "prb_ratio": {key: int(value) for key, value in preferred.items()},
            "confidence": 0.0,
            "source": "fallback",
            "bounds": _global_bounds(slice_catalog, 0, 100),
        }


def _global_bounds(slice_catalog: list[dict], min_prb: int, max_prb: int) -> dict[str, dict[str, int]]:
    count = len(slice_catalog)
    if not 0 <= min_prb <= max_prb <= 100:
        raise ValueError(f"invalid operational PRB bounds: {min_prb}..{max_prb}")
    if count * min_prb > 100 or count * max_prb < 100:
        raise ValueError(f"infeasible operational PRB bounds for {count} slices: {min_prb}..{max_prb}")
    return {key: {"min_prb": min_prb, "max_prb": max_prb} for key in _slice_order(slice_catalog)}


def _intersect_bounds(
    primary: dict[str, dict[str, int]],
    operational: dict[str, dict[str, int]],
    slice_catalog: list[dict],
) -> dict[str, dict[str, int]]:
    """Constrain policy guidance by the non-LLM RAN survival envelope."""
    bounds = {
        key: {
            "min_prb": max(int(primary[key]["min_prb"]), int(operational[key]["min_prb"])),
            "max_prb": min(int(primary[key]["max_prb"]), int(operational[key]["max_prb"])),
        }
        for key in _slice_order(slice_catalog)
    }
    if any(item["min_prb"] > item["max_prb"] for item in bounds.values()):
        raise ValueError("LLM PRB bounds do not intersect the operational safety bounds")
    if sum(item["min_prb"] for item in bounds.values()) > 100:
        raise ValueError("intersected PRB minimum bounds exceed 100")
    if sum(item["max_prb"] for item in bounds.values()) < 100:
        raise ValueError("intersected PRB maximum bounds are below 100")
    return bounds


def state_vector(
    state: dict,
    guidance: dict,
    slice_catalog: list[dict],
    guidance_enabled: bool = True,
    capacity_mbps: float = 100.0,
) -> torch.Tensor:
    llm_action = _llm_action_payload(guidance, slice_catalog) if guidance_enabled else {}
    llm_ratios = llm_action.get("prb_ratio", {})
    priority = _priority_slice(guidance, slice_catalog)
    protected = _protected_slice(guidance, slice_catalog)
    floor = _fairness_floor_mbps(guidance)
    protected_row = state.get("slices", {}).get(protected or "", {})
    protected_th = float(protected_row.get("dl_th_mbps") or 0)
    protected_ue_count = protected_row.get("ue_count")
    sla_applicable = floor > 0 and (protected_ue_count is None or int(protected_ue_count) > 0)
    sla_deficit = max(0.0, floor - protected_th) / max(floor, 1.0) if sla_applicable else 0.0
    values = []
    prb_total = sum(
        max(0.0, float(state.get("slices", {}).get(key, {}).get("prb_used") or 0))
        for key in _slice_order(slice_catalog)
    )
    for key in _slice_order(slice_catalog):
        row = state.get("slices", {}).get(key, {})
        channel_valid = bool(row.get("channel_valid"))
        wb_cqi = float(row.get("wb_cqi") or 0.0) if channel_valid else 0.0
        dl_bler = float(row.get("bler") or 0.0) if channel_valid else 0.0
        values.extend(
            [
                float(row.get("dl_th_mbps") or 0),
                float(row.get("ue_count") or 0),
                max(0.0, float(row.get("prb_used") or 0)) / prb_total if prb_total > 0 else 0.0,
                math.log1p(max(0.0, float(row.get("dl_buffer_bytes") or 0.0))),
                max(0.0, min(1.0, wb_cqi / 15.0)),
                max(0.0, min(1.0, dl_bler)),
                float(channel_valid),
                float(llm_ratios.get(key, 0)) / 100.0,
                float(row.get("applied_prb_ratio") or 0) / 100.0,
                float(key == priority),
                float(key == protected),
            ]
        )
    values.extend([
        max(0.0, floor / max(float(capacity_mbps), 1.0)),
        max(0.0, min(1.0, sla_deficit)),
    ])
    return torch.tensor(values, dtype=torch.float32)


def ratios_from_action(
    action: torch.Tensor,
    slice_catalog: list[dict],
    min_prb: int,
    max_prb: int,
    bounds: dict[str, dict[str, int]] | None = None,
) -> dict[str, int]:
    if len(slice_catalog) != 2 or action.numel() != 1:
        raise ValueError("DDPG v3 requires exactly two slices and one complementary action")
    effective_bounds = bounds or _global_bounds(slice_catalog, min_prb, max_prb)
    allocation = prb_allocation_from_action(action, slice_catalog, effective_bounds, 106)
    return allocation["ratios"]


def feasible_slice_a_prbs(
    bounds: dict[str, dict[str, int]], slice_catalog: list[dict], cell_prbs: int
) -> tuple[int, int]:
    if len(slice_catalog) != 2:
        raise ValueError("complementary PRB allocation requires exactly two slices")
    if cell_prbs <= 0:
        raise ValueError("cell_prbs must be positive")
    key_a, key_b = _slice_order(slice_catalog)
    a_min = max(
        math.ceil(int(bounds[key_a]["min_prb"]) * cell_prbs / 100),
        cell_prbs - math.floor(int(bounds[key_b]["max_prb"]) * cell_prbs / 100),
    )
    a_max = min(
        math.floor(int(bounds[key_a]["max_prb"]) * cell_prbs / 100),
        cell_prbs - math.ceil(int(bounds[key_b]["min_prb"]) * cell_prbs / 100),
    )
    if a_min > a_max:
        raise ValueError(f"PRB bounds have no integer allocation for a {cell_prbs}-PRB cell")
    return a_min, a_max


def ratios_from_slice_a_prbs(slice_a_prbs: int, slice_catalog: list[dict], cell_prbs: int) -> dict[str, int]:
    key_a, key_b = _slice_order(slice_catalog)
    slice_a_prbs = max(0, min(cell_prbs, int(slice_a_prbs)))
    ratio_a = int(round(100.0 * slice_a_prbs / cell_prbs))
    return {key_a: ratio_a, key_b: 100 - ratio_a}


def prb_allocation_from_action(
    action: torch.Tensor,
    slice_catalog: list[dict],
    bounds: dict[str, dict[str, int]],
    cell_prbs: int,
) -> dict:
    low, high = feasible_slice_a_prbs(bounds, slice_catalog, cell_prbs)
    actor_output = max(0.0, min(1.0, float(action.detach().reshape(-1)[0])))
    slice_a_prbs = int(round(low + actor_output * (high - low)))
    return {
        "actor_output": actor_output,
        "slice_a_prbs": slice_a_prbs,
        "slice_b_prbs": cell_prbs - slice_a_prbs,
        "executed_action": slice_a_prbs / cell_prbs,
        "feasible_min_prbs": low,
        "feasible_max_prbs": high,
        "ratios": ratios_from_slice_a_prbs(slice_a_prbs, slice_catalog, cell_prbs),
    }


def reward_components(
    next_state: dict,
    guidance: dict,
    ratios: dict[str, int],
    previous_ratios: dict[str, int] | None,
    slice_catalog: list[dict],
    capacity_mbps: float = 100.0,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    reward_weights = {
        "total_throughput": 1.0,
        "priority_throughput": 0.5,
        "sla_violation": 1.0,
        "sla_deficit": 2.0,
        "bler": 0.2,
        "action_churn": 0.1,
        "priority_shortfall": 1.0,
    }
    if weights:
        reward_weights.update({key: float(value) for key, value in weights.items() if key in reward_weights})
    keys = _slice_order(slice_catalog)
    total_th = sum(float(next_state.get("slices", {}).get(key, {}).get("dl_th_mbps") or 0) for key in keys)
    mean_bler = sum(float(next_state.get("slices", {}).get(key, {}).get("bler") or 0) for key in keys) / max(1, len(keys))
    floor = _fairness_floor_mbps(guidance)
    protected = _protected_slice(guidance, slice_catalog)
    protected_row = next_state.get("slices", {}).get(protected or "", {})
    protected_th = float(protected_row.get("dl_th_mbps") or 0)
    priority = _priority_slice(guidance, slice_catalog)
    priority_th = float(next_state.get("slices", {}).get(priority or "", {}).get("dl_th_mbps") or 0)
    protected_ue_count = protected_row.get("ue_count")
    sla_applicable = floor > 0 and (protected_ue_count is None or int(protected_ue_count) > 0)
    sla_deficit = max(0.0, floor - protected_th) / max(floor, 1.0) if sla_applicable else 0.0
    priority_min_ratio = _priority_min_ratio(guidance)
    priority_ratio = float(ratios.get(priority or "", 0))
    priority_shortfall = max(0.0, priority_min_ratio - priority_ratio) / 100.0
    churn = 0.0
    if previous_ratios:
        churn = sum(abs(int(ratios.get(key, 0)) - int(previous_ratios.get(key, 0))) for key in keys) / 100.0
    normalized_th = total_th / max(capacity_mbps, 1.0)
    normalized_priority_th = priority_th / max(capacity_mbps, 1.0)
    sla_satisfied = not sla_applicable or protected_th >= floor
    positive_utility = (
        reward_weights["total_throughput"] * normalized_th
        + reward_weights["priority_throughput"] * normalized_priority_th
    )
    common_cost = (
        reward_weights["bler"] * mean_bler
        + reward_weights["action_churn"] * churn
        + reward_weights["priority_shortfall"] * priority_shortfall
    )
    if sla_satisfied:
        reward = positive_utility - common_cost
        violation_penalty = 0.0
    else:
        violation_penalty = reward_weights["sla_violation"] + reward_weights["sla_deficit"] * sla_deficit
        reward = -violation_penalty - common_cost
    return {
        "reward": reward,
        "normalized_total_dl_th": normalized_th,
        "normalized_priority_slice_dl_th": normalized_priority_th,
        "normalized_sla_deficit": sla_deficit,
        "sla_satisfied": sla_satisfied,
        "sla_applicable": sla_applicable,
        "positive_utility": positive_utility if sla_satisfied else 0.0,
        "sla_violation_penalty": violation_penalty,
        "mean_dl_bler": mean_bler,
        "normalized_action_churn": churn,
        "protected_slice_dl_th_mbps": protected_th,
        "protected_slice": protected,
        "priority_slice_dl_th_mbps": priority_th,
        "priority_slice": priority,
        "priority_min_ratio": priority_min_ratio,
        "priority_action_ratio": priority_ratio,
        "normalized_priority_shortfall": priority_shortfall,
        "intent_satisfied": bool(sla_satisfied and priority_shortfall <= 0),
        "sla_floor_mbps": floor,
        "reward_weights": reward_weights,
    }


def reward_for(
    state: dict,
    guidance: dict,
    ratios: dict[str, int],
    slice_catalog: list[dict],
    weights: dict[str, float] | None = None,
) -> float:
    return reward_components(state, guidance, ratios, None, slice_catalog, weights=weights)["reward"]


class ReplayBuffer:
    def __init__(self, capacity: int, action_bins: int = 10):
        self.items = deque(maxlen=capacity)
        self.action_bins = int(action_bins)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done: bool = False,
        low: float = 0.0,
        high: float = 1.0,
        teacher: float = 0.5,
        execution_weight: float = 1.0,
        teacher_mask: float = 0.0,
        next_low: float | None = None,
        next_high: float | None = None,
        next_teacher: float | None = None,
        next_execution_weight: float | None = None,
        policy_version: int = 0,
        action_response_ts_ms: int = 0,
        effect_coverage: float = 1.0,
        provenance: dict | None = None,
    ) -> None:
        self.items.append({
            "raw_state": state.detach().cpu(), "commanded_action": action.detach().cpu(),
            "raw_reward": float(reward), "raw_next_state": next_state.detach().cpu(),
            "done": bool(done), "low": float(low),
            "high": float(high), "teacher": float(teacher), "execution_weight": float(execution_weight),
            "teacher_mask": float(teacher_mask), "policy_version": int(policy_version),
            "next_low": float(low if next_low is None else next_low),
            "next_high": float(high if next_high is None else next_high),
            "next_teacher": float(teacher if next_teacher is None else next_teacher),
            "next_execution_weight": float(execution_weight if next_execution_weight is None else next_execution_weight),
            "action_response_ts_ms": int(action_response_ts_ms), "effect_coverage": float(effect_coverage),
            "provenance": provenance or {},
        })

    def _action_bins(self) -> list[list[dict]]:
        bins: dict[int, list[dict]] = {}
        for item in self.items:
            action = max(0.0, min(0.999999, float(item["commanded_action"].reshape(-1)[0])))
            bins.setdefault(int(action * self.action_bins), []).append(item)
        return list(bins.values())

    def _balanced_rows(self, batch_size: int, active: list[list[dict]] | None = None) -> list[dict]:
        active = list(self._action_bins() if active is None else active)
        rows = []
        while active and len(rows) < min(batch_size, len(self.items)):
            random.shuffle(active)
            for bucket in list(active):
                if len(rows) >= min(batch_size, len(self.items)):
                    break
                rows.append(random.choice(bucket))
        return rows

    def sample(self, batch_size: int):
        return self._collate(self._balanced_rows(batch_size))

    def sample_batches(self, batch_size: int, count: int) -> list[dict]:
        # Binning walks the whole replay (O(N)); doing it once per catch-up round
        # instead of once per gradient step keeps the learner ahead of 10 Hz replay.
        active = self._action_bins()
        return [self._collate(self._balanced_rows(batch_size, active)) for _ in range(count)]

    @staticmethod
    def _collate(rows: list[dict]) -> dict:
        tensor = lambda key: torch.tensor([float(row[key]) for row in rows], dtype=torch.float32).unsqueeze(1)
        return {
            "states": torch.stack([row["raw_state"] for row in rows]),
            "actions": torch.stack([row["commanded_action"] for row in rows]),
            "rewards": tensor("raw_reward"),
            "next_states": torch.stack([row["raw_next_state"] for row in rows]),
            "dones": tensor("done"), "lows": tensor("low"), "highs": tensor("high"),
            "teachers": tensor("teacher"), "execution_weights": tensor("execution_weight"),
            "teacher_masks": tensor("teacher_mask"),
            "next_lows": tensor("next_low"), "next_highs": tensor("next_high"),
            "next_teachers": tensor("next_teacher"),
            "next_execution_weights": tensor("next_execution_weight"),
        }

    def __len__(self) -> int:
        return len(self.items)


class RunningMeanStd:
    def __init__(self, shape=(), epsilon: float = 1e-8, clip: float | None = None, min_std: float = 0.0):
        self.mean = torch.zeros(shape, dtype=torch.float64)
        self.m2 = torch.zeros(shape, dtype=torch.float64)
        self.count = 0
        self.epsilon = float(epsilon)
        self.clip = clip
        self.min_std = float(min_std)

    @property
    def variance(self) -> torch.Tensor:
        return self.m2 / self.count if self.count > 1 else torch.ones_like(self.mean)

    @property
    def std(self) -> torch.Tensor:
        return torch.clamp(torch.sqrt(self.variance + self.epsilon), min=self.min_std)

    def update(self, value: torch.Tensor | float) -> None:
        sample = torch.as_tensor(value, dtype=torch.float64)
        self.count += 1
        delta = sample - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (sample - self.mean)

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        normalized = (value.to(torch.float64) - self.mean) / self.std
        if self.clip is not None:
            normalized = torch.clamp(normalized, -float(self.clip), float(self.clip))
        return normalized.to(torch.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "m2": self.m2, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean = torch.as_tensor(state["mean"], dtype=torch.float64).clone()
        self.m2 = torch.as_tensor(state["m2"], dtype=torch.float64).clone()
        self.count = int(state["count"])


class RewardScaler:
    def __init__(self, gamma: float = 0.95, epsilon: float = 1e-8, clip: float = 10.0):
        self.gamma = float(gamma)
        self.clip = float(clip)
        self.discounted_return = 0.0
        self.return_rms = RunningMeanStd(epsilon=epsilon)
        self.frozen = False

    def scale(self, reward: float, update: bool) -> float:
        if update and not self.frozen:
            self.discounted_return = self.gamma * self.discounted_return + float(reward)
            self.return_rms.update(self.discounted_return)
        scaled = float(reward) / float(self.return_rms.std)
        return max(-self.clip, min(self.clip, scaled))

    def freeze(self) -> None:
        self.frozen = True

    def reset_episode(self) -> None:
        self.discounted_return = 0.0

    def state_dict(self) -> dict:
        return {"discounted_return": self.discounted_return, "return_rms": self.return_rms.state_dict(), "frozen": self.frozen}

    def load_state_dict(self, state: dict) -> None:
        self.discounted_return = float(state.get("discounted_return", 0.0))
        self.return_rms.load_state_dict(state["return_rms"])
        self.frozen = bool(state.get("frozen", False))


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 1, hidden_width: int = 128, max_action: float = 1.0):
        super().__init__()
        self.max_action = float(max_action)
        self.l1 = nn.Linear(state_dim, hidden_width)
        self.l2 = nn.Linear(hidden_width, hidden_width)
        self.l3 = nn.Linear(hidden_width, action_dim)

    def forward(self, state):
        return self.max_action * torch.sigmoid(self.pre_activation(state))

    def pre_activation(self, state):
        state = F.relu(self.l1(state))
        state = F.relu(self.l2(state))
        return self.l3(state)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 1, hidden_width: int = 128):
        super().__init__()
        self.l1 = nn.Linear(state_dim + action_dim, hidden_width)
        self.l2 = nn.Linear(hidden_width, hidden_width)
        self.l3 = nn.Linear(hidden_width, 1)

    def forward(self, state, action):
        value = F.relu(self.l1(torch.cat([state, action], dim=-1)))
        value = F.relu(self.l2(value))
        return self.l3(value)


class DDPGAgent:
    def __init__(self, cfg: dict, checkpoint: str | None = None, seed: int = 1):
        self.cfg = cfg
        self.slice_catalog = cfg["slice_catalog"]
        self.state_feature_version = 3
        self.state_dim = len(self.slice_catalog) * 11 + 2
        if len(self.slice_catalog) != 2:
            raise ValueError("DDPG v4 complementary action requires exactly two configured slices")
        self.action_dim = 1
        self.seed = int(seed)
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        ddpg_cfg = cfg.get("ddpg", {})
        self.model_version = int(ddpg_cfg.get("model_version", 4))
        self.replay_schema_version = 3
        if self.model_version != 4:
            raise ValueError(f"unsupported DDPG model_version={self.model_version}; expected 4")
        self.gamma = float(ddpg_cfg.get("gamma", 0.995))
        self.tau = float(ddpg_cfg.get("tau", 0.005))
        self.noise_start = float(ddpg_cfg.get("exploration_noise_start", ddpg_cfg.get("exploration_noise", 0.08)))
        self.noise_end = float(ddpg_cfg.get("exploration_noise_end", 0.02))
        self.noise_decay_steps = max(1, int(ddpg_cfg.get("exploration_noise_decay_steps", 10000)))
        self.batch_size = int(ddpg_cfg.get("batch_size", 128))
        self.critic_learning_starts = int(ddpg_cfg.get("critic_learning_starts", 128))
        self.learning_starts = int(ddpg_cfg.get("learning_starts", 512))
        self.actor_update_interval = max(1, int(ddpg_cfg.get("actor_update_interval", 1)))
        self.normalization_freeze_transitions = int(
            ddpg_cfg.get("normalization_freeze_transitions", self.learning_starts)
        )
        self.cell_prbs = int(ddpg_cfg.get("cell_prbs", 106))
        self.gradient_clip_norm = float(ddpg_cfg.get("gradient_clip_norm", 1.0))
        hidden_width = int(ddpg_cfg.get("hidden_width", 128))
        max_action = float(ddpg_cfg.get("max_action", 1.0))
        # TD3-style stabilizers (all default to off/neutral when unset):
        # clipped double-Q, target policy smoothing, and a pre-activation
        # saturation penalty that keeps gradients alive at the sigmoid bounds.
        self.target_policy_noise = float(ddpg_cfg.get("target_policy_noise", 0.0))
        self.target_policy_noise_clip = float(
            ddpg_cfg.get("target_policy_noise_clip", 2.5 * self.target_policy_noise)
        )
        self.saturation_logit_limit = float(ddpg_cfg.get("actor_saturation_logit_limit", 2.944))
        self.saturation_penalty_weight = float(ddpg_cfg.get("actor_saturation_penalty_weight", 0.0))
        self.checkpoint = checkpoint or ddpg_cfg.get("checkpoint", "/tmp/llm_hric/ddpg_prb.pt")
        self.actor = Actor(self.state_dim, self.action_dim, hidden_width, max_action)
        self.critic = Critic(self.state_dim, self.action_dim, hidden_width)
        self.critic2 = Critic(self.state_dim, self.action_dim, hidden_width)
        self.target_actor = Actor(self.state_dim, self.action_dim, hidden_width, max_action)
        self.target_critic = Critic(self.state_dim, self.action_dim, hidden_width)
        self.target_critic2 = Critic(self.state_dim, self.action_dim, hidden_width)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(ddpg_cfg.get("actor_lr", 1e-4)))
        self.critic_opt = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.critic2.parameters()),
            lr=float(ddpg_cfg.get("critic_lr", 5e-4)),
        )
        self.buffer = ReplayBuffer(int(ddpg_cfg.get("replay_size", 100000)), int(ddpg_cfg.get("action_bins", 10)))
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        self.loaded_checkpoint = False
        self.train_steps = 0
        self.actor_update_steps = 0
        state_norm = ddpg_cfg.get("state_normalization", {})
        self.state_rms = RunningMeanStd(
            self.state_dim,
            epsilon=float(state_norm.get("epsilon", 1e-8)),
            clip=float(state_norm.get("clip", 5.0)),
            min_std=float(state_norm.get("min_std", 0.05)),
        )
        normalized_indices = []
        for offset in range(0, len(self.slice_catalog) * 11, 11):
            normalized_indices.extend((offset, offset + 1, offset + 3))
        self.state_rms_mask = torch.zeros(self.state_dim, dtype=torch.bool)
        self.state_rms_mask[normalized_indices] = True
        reward_scaling = ddpg_cfg.get("reward_scaling", {})
        self.reward_scaler = RewardScaler(
            gamma=float(reward_scaling.get("gamma", self.gamma)),
            epsilon=float(reward_scaling.get("epsilon", 1e-8)),
            clip=float(reward_scaling.get("clip", 10.0)),
        )
        self.last_state_stats_ts = None
        self.stats_frozen = False
        self.valid_transitions = 0
        self.sla_history = deque(maxlen=int(ddpg_cfg.get("sla_window", 30)))
        self.consecutive_violations = 0
        self.guided_weight = 0.0
        self.safety_update_steps = 0
        self.last_replay_transition_id = 0
        self.actor_version = 0
        self.load_if_available()

    def load_if_available(self) -> None:
        path = Path(self.checkpoint)
        if not path.exists():
            return
        data = torch.load(path, map_location="cpu")
        version = int(data.get("model_version", 0))
        if version != self.model_version:
            raise RuntimeError(
                f"incompatible DDPG checkpoint {path}: model_version={version}, expected {self.model_version}; "
                "use a new v4 checkpoint"
            )
        feature_version = int(data.get("state_feature_version", 0))
        if feature_version != self.state_feature_version:
            raise RuntimeError(
                f"incompatible DDPG checkpoint {path}: state_feature_version={feature_version}, "
                f"expected {self.state_feature_version}; use a new intent-aware checkpoint"
            )
        if int(data.get("replay_schema_version", 0)) != self.replay_schema_version:
            raise RuntimeError(
                f"incompatible DDPG checkpoint {path}: replay_schema_version="
                f"{data.get('replay_schema_version', 0)}, expected {self.replay_schema_version}; use a v4 checkpoint"
            )
        if int(data.get("state_dim", self.state_dim)) != self.state_dim or int(data.get("action_dim", self.action_dim)) != self.action_dim:
            raise RuntimeError(f"incompatible DDPG checkpoint dimensions in {path}")
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.critic2.load_state_dict(data.get("critic2", data["critic"]))
        self.target_actor.load_state_dict(data.get("target_actor", data["actor"]))
        self.target_critic.load_state_dict(data.get("target_critic", data["critic"]))
        self.target_critic2.load_state_dict(data.get("target_critic2", data.get("critic2", data["critic"])))
        if data.get("actor_opt"):
            self.actor_opt.load_state_dict(data["actor_opt"])
        if data.get("critic_opt"):
            self.critic_opt.load_state_dict(data["critic_opt"])
        for item in data.get("replay", []):
            if not isinstance(item, dict):
                raise RuntimeError(f"incompatible raw replay item in DDPG checkpoint {path}")
            self.buffer.items.append(item)
        self.train_steps = int(data.get("train_steps", 0))
        self.actor_update_steps = int(data.get("actor_update_steps", 0))
        self.state_rms.load_state_dict(data["state_rms"])
        self.reward_scaler.load_state_dict(data["reward_scaler"])
        self.last_state_stats_ts = data.get("last_state_stats_ts")
        self.stats_frozen = bool(data.get("stats_frozen", False))
        self.valid_transitions = int(data.get("valid_transitions", len(self.buffer)))
        self.sla_history.extend(data.get("sla_history", []))
        self.consecutive_violations = int(data.get("consecutive_violations", 0))
        self.guided_weight = float(data.get("guided_weight", 0.0))
        self.safety_update_steps = int(data.get("safety_update_steps", 0))
        self.last_replay_transition_id = int(data.get("last_replay_transition_id", 0))
        self.actor_version = int(data.get("actor_version", 0))
        if data.get("python_random_state"):
            random.setstate(data["python_random_state"])
        if data.get("torch_random_state") is not None:
            torch.set_rng_state(data["torch_random_state"])
        self.loaded_checkpoint = True

    def save(self, include_replay: bool = True) -> None:
        # Serializing the replay buffer dominates checkpoint size (hundreds of
        # MB late in a long run); periodic mid-run checkpoints can skip it and
        # only the final shutdown save needs the full training state.
        path = Path(self.checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_version": self.model_version,
                "replay_schema_version": self.replay_schema_version,
                "state_feature_version": self.state_feature_version,
                "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic2": self.critic2.state_dict(),
                "target_actor": self.target_actor.state_dict(), "target_critic": self.target_critic.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "replay": list(self.buffer.items) if include_replay else [],
                "state_dim": self.state_dim, "action_dim": self.action_dim,
                "train_steps": self.train_steps, "actor_update_steps": self.actor_update_steps, "seed": self.seed,
                "state_rms": self.state_rms.state_dict(), "reward_scaler": self.reward_scaler.state_dict(),
                "last_state_stats_ts": self.last_state_stats_ts,
                "stats_frozen": self.stats_frozen, "valid_transitions": self.valid_transitions,
                "sla_history": list(self.sla_history), "consecutive_violations": self.consecutive_violations,
                "guided_weight": self.guided_weight,
                "safety_update_steps": self.safety_update_steps,
                "last_replay_transition_id": self.last_replay_transition_id,
                "actor_version": self.actor_version,
                "python_random_state": random.getstate(), "torch_random_state": torch.get_rng_state(),
            },
            path,
        )

    def normalize_state(self, vector: torch.Tensor, update: bool, observation_ts: int | None = None) -> torch.Tensor:
        if update and not self.stats_frozen and (observation_ts is None or observation_ts != self.last_state_stats_ts):
            self.state_rms.update(vector)
            self.last_state_stats_ts = observation_ts
        return self.normalize_state_batch(vector)

    def normalize_state_batch(self, vector: torch.Tensor) -> torch.Tensor:
        normalized = self.state_rms.normalize(vector)
        mask = self.state_rms_mask.to(vector.device)
        return torch.where(mask, normalized, vector)

    def observe_transition_stats(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        reward: float,
        state_ts_ms: int | None = None,
        next_state_ts_ms: int | None = None,
    ) -> None:
        if self.stats_frozen:
            return
        if state_ts_ms is None or state_ts_ms != self.last_state_stats_ts:
            self.state_rms.update(state)
            self.last_state_stats_ts = state_ts_ms
        if next_state_ts_ms is None or next_state_ts_ms != self.last_state_stats_ts:
            self.state_rms.update(next_state)
            self.last_state_stats_ts = next_state_ts_ms
        self.reward_scaler.scale(reward, update=True)
        if self.valid_transitions + 1 >= self.normalization_freeze_transitions:
            self.stats_frozen = True
            self.reward_scaler.freeze()

    def update_guided_safety(self, sla_satisfied: bool, *, observation_valid: bool = True) -> None:
        # Missing/failed effect observations are not evidence of SLA failure or success.
        if not observation_valid:
            return
        self.safety_update_steps += 1
        self.sla_history.append(bool(sla_satisfied))
        if sla_satisfied:
            self.consecutive_violations = 0
        else:
            self.consecutive_violations += 1
        max_weight = float(self.cfg.get("ddpg", {}).get("max_ddpg_weight", 0.4))
        fallback_windows = int(self.cfg.get("ddpg", {}).get("sla_fallback_windows", 5))
        update_interval = max(1, int(self.cfg.get("ddpg", {}).get("guided_weight_update_interval", 10)))
        if self.cfg.get("ddpg", {}).get("guided_weight_schedule", "sla") == "progress":
            self.guided_weight = self.scheduled_guided_weight()
            return
        if self.consecutive_violations >= fallback_windows:
            self.guided_weight = max(0.0, self.guided_weight - 0.1)
        elif (
            self.safety_update_steps % update_interval == 0
            and len(self.sla_history) == self.sla_history.maxlen
            and sum(self.sla_history) / len(self.sla_history) >= 0.95
        ):
            self.guided_weight = min(max_weight, self.guided_weight + 0.01)

    def scheduled_guided_weight(self) -> float:
        # Training-progress ramp: LLM-only execution (weight 0) for the warm-up
        # transitions, then a linear ramp to max_ddpg_weight, independent of SLA.
        ddpg_cfg = self.cfg.get("ddpg", {})
        max_weight = float(ddpg_cfg.get("max_ddpg_weight", 0.4))
        warmup = int(ddpg_cfg.get("guided_weight_warmup_transitions", 5000))
        ramp = max(1, int(ddpg_cfg.get("guided_weight_ramp_transitions", 20000)))
        progress = (self.valid_transitions - warmup) / ramp
        return max_weight * max(0.0, min(1.0, progress))

    def sla_fallback_active(self) -> bool:
        ddpg_cfg = self.cfg.get("ddpg", {})
        if not ddpg_cfg.get("guided_weight_sla_fallback", True):
            return False
        return self.consecutive_violations >= int(ddpg_cfg.get("sla_fallback_windows", 5))

    def act(self, vector: torch.Tensor, explore: bool) -> torch.Tensor:
        with torch.no_grad():
            action = self.actor(vector.unsqueeze(0)).squeeze(0)
        if explore:
            progress = min(1.0, self.valid_transitions / self.noise_decay_steps)
            noise = self.noise_start + progress * (self.noise_end - self.noise_start)
            action = action + torch.randn_like(action) * noise
        return torch.clamp(action, 0.0, 1.0)

    def act_logits(self, vector: torch.Tensor, explore: bool) -> torch.Tensor:
        return self.act(vector, explore)

    @staticmethod
    def _executed_action(actor_output, lows, highs, teachers, execution_weights):
        candidate = lows + actor_output * (highs - lows)
        executed = (1.0 - execution_weights) * teachers + execution_weights * candidate
        # Match the controller's integer-PRB adapter: teacher/fused actions are
        # always constrained to the feasible interval before being commanded.
        return torch.minimum(torch.maximum(executed, lows), highs)

    def bc_weight(self) -> float:
        ddpg_cfg = self.cfg.get("ddpg", {})
        full_weight_steps = int(ddpg_cfg.get("bc_full_weight_actor_steps", 500))
        decay_steps = int(ddpg_cfg.get("bc_decay_actor_steps", 1000))
        if self.actor_update_steps < full_weight_steps:
            return 1.0
        minimum = float(ddpg_cfg.get("min_bc_weight", 0.1))
        if decay_steps <= 0:
            return minimum
        progress = (self.actor_update_steps - full_weight_steps) / decay_steps
        return max(minimum, 1.0 - progress * (1.0 - minimum))

    def train_step(
        self, guided: bool = False, allow_actor: bool = True, batch: dict | None = None,
    ) -> dict[str, float] | None:
        if len(self.buffer) < max(self.critic_learning_starts, self.batch_size):
            return None
        if batch is None:
            batch = self.buffer.sample(self.batch_size)
        states = self.normalize_state_batch(batch["states"])
        next_states = self.normalize_state_batch(batch["next_states"])
        actions, dones = batch["actions"], batch["dones"]
        rewards = torch.clamp(batch["rewards"] / float(self.reward_scaler.return_rms.std), -self.reward_scaler.clip, self.reward_scaler.clip)
        lows, highs = batch["lows"], batch["highs"]
        teachers, execution_weights, teacher_masks = batch["teachers"], batch["execution_weights"], batch["teacher_masks"]
        with torch.no_grad():
            next_actor_output = self.target_actor(next_states)
            if self.target_policy_noise > 0:
                smoothing = torch.clamp(
                    torch.randn_like(next_actor_output) * self.target_policy_noise,
                    -self.target_policy_noise_clip, self.target_policy_noise_clip,
                )
                next_actor_output = torch.clamp(next_actor_output + smoothing, 0.0, 1.0)
            next_actions = self._executed_action(
                next_actor_output, batch["next_lows"], batch["next_highs"],
                batch["next_teachers"], batch["next_execution_weights"]
            )
            next_q = torch.min(
                self.target_critic(next_states, next_actions),
                self.target_critic2(next_states, next_actions),
            )
            targets = rewards + self.gamma * (1.0 - dones) * next_q
        critic_loss = F.mse_loss(self.critic(states, actions), targets) + F.mse_loss(self.critic2(states, actions), targets)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + list(self.critic2.parameters()), self.gradient_clip_norm
        )
        self.critic_opt.step()
        actor_loss = bc_loss = q_loss = None
        update_actor = (self.train_steps + 1) % self.actor_update_interval == 0
        if allow_actor and update_actor and len(self.buffer) >= self.learning_starts:
            actor_logits = self.actor.pre_activation(states)
            actor_output = self.actor.max_action * torch.sigmoid(actor_logits)
            actor_candidates = lows + actor_output * (highs - lows)
            actor_actions = self._executed_action(actor_output, lows, highs, teachers, execution_weights)
            q_loss = -self.critic(states, actor_actions).mean()
            bc_weight = self.bc_weight() if guided else 0.0
            bc_denominator = torch.clamp(teacher_masks.sum(), min=1.0)
            bc_loss = (((actor_candidates - teachers) ** 2) * teacher_masks).sum() / bc_denominator
            saturation_loss = (
                torch.clamp(actor_logits.abs() - self.saturation_logit_limit, min=0.0) ** 2
            ).mean()
            actor_loss = q_loss + bc_weight * bc_loss + self.saturation_penalty_weight * saturation_loss
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip_norm)
            self.actor_opt.step()
            self.actor_update_steps += 1
            self._soft_update(self.actor, self.target_actor)
        self._soft_update(self.critic, self.target_critic)
        self._soft_update(self.critic2, self.target_critic2)
        self.train_steps += 1
        predicted_q = self.critic(states, actions).detach()
        result = {
            "critic_loss": float(critic_loss.detach()),
            "td_error": float(torch.mean(torch.abs(predicted_q - targets))),
            "predicted_q": float(predicted_q.mean()),
            "target_q": float(targets.mean()),
        }
        if actor_loss is not None:
            result.update({"actor_loss": float(actor_loss.detach()), "actor_q_loss": float(q_loss.detach()), "bc_loss": float(bc_loss.detach()), "bc_weight": bc_weight, "saturation_loss": float(saturation_loss.detach())})
        return result

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for src, dst in zip(source.parameters(), target.parameters()):
            dst.data.copy_(self.tau * src.data + (1.0 - self.tau) * dst.data)


def fetch_guidance_and_state(cfg: dict) -> tuple[dict, dict]:
    policy_id = cfg["control"]["policy_id"]
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        guidance = get_active_policy(conn, policy_id)
        state = latest_state(conn, cfg["slice_catalog"])
    if guidance is None:
        guidance = {"policy_id": policy_id, "guidance": {"control_type": "prb", "preferred_ratio": {}}}
    return guidance, state


def _select_action(
    cfg: dict,
    agent: DDPGAgent,
    arm: str,
    guidance: dict,
    state: dict,
    explore: bool,
    update_stats: bool = False,
) -> tuple[dict, dict, torch.Tensor, torch.Tensor]:
    catalog = cfg["slice_catalog"]
    keys = _slice_order(catalog)
    control = cfg["control"]
    global_bounds = _global_bounds(catalog, int(control.get("min_prb", 10)), int(control.get("max_prb", 90)))
    llm_action = _llm_action_payload(guidance, catalog)
    llm_ratios = {key: int(llm_action.get("prb_ratio", {}).get(key, 0)) for key in keys}
    raw_vector = state_vector(
        state,
        guidance,
        catalog,
        guidance_enabled=arm == "llm_guided_ddpg",
        capacity_mbps=float(cfg.get("experiment", {}).get("capacity_mbps", 100.0)),
    )
    vector = agent.normalize_state(raw_vector, update=update_stats, observation_ts=int(state.get("ts_ms") or 0))
    actor_output = agent.act(vector, explore=explore)
    cell_prbs = int(cfg.get("ddpg", {}).get("cell_prbs", agent.cell_prbs))
    ddpg_allocation = prb_allocation_from_action(actor_output, catalog, global_bounds, cell_prbs)
    ddpg_ratios = ddpg_allocation["ratios"]
    bounds = global_bounds
    ddpg_weight = 0.0
    key_a = keys[0]
    llm_projected = project_prb_ratios(llm_ratios, global_bounds, catalog)
    llm_a_prbs = int(round(llm_projected[key_a] * cell_prbs / 100.0))
    final_a_prbs = ddpg_allocation["slice_a_prbs"]
    execution_weight = 1.0
    if arm == "static_equal":
        fixed_ratio = float(cfg.get("experiment", {}).get("fixed_slice_a_ratio", 50.0))
        final_a_prbs = int(round(cell_prbs * fixed_ratio / 100.0))
        ratios = ratios_from_slice_a_prbs(final_a_prbs, catalog, cell_prbs)
        execution_weight = 0.0
    elif arm == "llm_only":
        bounds = _intersect_bounds(extract_guidance_bounds(guidance, catalog), global_bounds, catalog)
        llm_projected = project_prb_ratios(llm_ratios, bounds, catalog)
        low, high = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
        llm_a_prbs = max(low, min(high, int(round(llm_projected[key_a] * cell_prbs / 100.0))))
        final_a_prbs = llm_a_prbs
        ratios = ratios_from_slice_a_prbs(final_a_prbs, catalog, cell_prbs)
        execution_weight = 0.0
    elif arm == "ddpg_only":
        ratios = ddpg_ratios
    elif arm == "llm_guided_ddpg":
        bounds = _intersect_bounds(extract_guidance_bounds(guidance, catalog), global_bounds, catalog)
        ddpg_allocation = prb_allocation_from_action(actor_output, catalog, bounds, cell_prbs)
        ddpg_ratios = ddpg_allocation["ratios"]
        llm_projected = project_prb_ratios(llm_ratios, bounds, catalog)
        low, high = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
        llm_a_prbs = max(low, min(high, int(round(llm_projected[key_a] * cell_prbs / 100.0))))
        ddpg_cfg = cfg.get("ddpg", {})
        ddpg_weight = agent.guided_weight if agent.valid_transitions >= agent.learning_starts else 0.0
        if agent.sla_fallback_active():
            ddpg_weight = 0.0
        execution_weight = ddpg_weight
        # During critic warm-up, collect real responses around the teacher while
        # retaining the LLM guardrail. The commanded action is what enters replay.
        teacher_exploration = 0
        if explore and agent.valid_transitions < agent.learning_starts:
            teacher_exploration = random.randint(-2, 2)
        final_a_prbs = int(round((1.0 - ddpg_weight) * llm_a_prbs + ddpg_weight * ddpg_allocation["slice_a_prbs"]))
        final_a_prbs += teacher_exploration
        final_a_prbs = max(low, min(high, final_a_prbs))
        ratios = ratios_from_slice_a_prbs(final_a_prbs, catalog, cell_prbs)
    else:
        raise ValueError(f"unsupported arm {arm}")
    calibration_ratio = cfg.get("experiment", {}).get("fixed_slice_a_ratio")
    if calibration_ratio is not None:
        bounds = global_bounds
        low, high = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
        final_a_prbs = max(low, min(high, int(round(cell_prbs * float(calibration_ratio) / 100.0))))
        ratios = ratios_from_slice_a_prbs(final_a_prbs, catalog, cell_prbs)
        execution_weight = 1.0
        ddpg_weight = 1.0
    low_prbs, high_prbs = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
    actual_action = torch.tensor([final_a_prbs / cell_prbs], dtype=torch.float32)
    record = {
        "arm": arm,
        "llm_action": llm_action,
        "ddpg_action": {
            "control_type": "prb", "prb_ratio": ddpg_ratios, "source": "ddpg",
            "actor_output": float(actor_output[0]), "slice_a_prbs": ddpg_allocation["slice_a_prbs"],
            "slice_b_prbs": ddpg_allocation["slice_b_prbs"], "train_steps": agent.train_steps,
            "saturated": bool(float(actor_output[0]) <= 0.02 or float(actor_output[0]) >= 0.98),
            "action_bin": min(agent.buffer.action_bins - 1, int(float(actor_output[0]) * agent.buffer.action_bins)),
        },
        "fused_action": {
            "control_type": "prb", "prb_ratio": ratios, "source": arm, "ddpg_weight": ddpg_weight,
            "slice_a_prbs": final_a_prbs, "slice_b_prbs": cell_prbs - final_a_prbs,
            "executed_action": final_a_prbs / cell_prbs,
        },
        "bounds": bounds,
        "operational_bounds": global_bounds,
        "cell_prbs": cell_prbs,
        "training_context": {
            "low": low_prbs / cell_prbs, "high": high_prbs / cell_prbs,
            "teacher": llm_a_prbs / cell_prbs, "execution_weight": execution_weight,
            "teacher_mask": 1.0 if arm == "llm_guided_ddpg" and calibration_ratio is None else 0.0,
        },
        "raw_state_vector": raw_vector.tolist(),
        "state_normalization": {
            "count": agent.state_rms.count,
            "mean": agent.state_rms.mean.tolist(),
            "std": agent.state_rms.std.tolist(),
            "frozen": agent.stats_frozen,
        },
        "reward_scaling": {
            "running_std": float(agent.reward_scaler.return_rms.std),
            "frozen": agent.reward_scaler.frozen,
        },
    }
    return ratios, record, vector, actual_action


def _training_context_for(cfg: dict, agent: DDPGAgent, arm: str, guidance: dict) -> dict[str, float]:
    catalog = cfg["slice_catalog"]
    control = cfg["control"]
    cell_prbs = int(cfg.get("ddpg", {}).get("cell_prbs", agent.cell_prbs))
    bounds = _global_bounds(catalog, int(control.get("min_prb", 10)), int(control.get("max_prb", 90)))
    teacher = 0.5
    execution_weight = 1.0
    teacher_mask = 0.0
    if arm == "llm_guided_ddpg":
        bounds = _intersect_bounds(extract_guidance_bounds(guidance, catalog), bounds, catalog)
        llm_action = _llm_action_payload(guidance, catalog)
        projected = project_prb_ratios(llm_action.get("prb_ratio", {}), bounds, catalog)
        low, high = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
        teacher_prbs = int(round(projected[_slice_order(catalog)[0]] * cell_prbs / 100.0))
        teacher = max(low, min(high, teacher_prbs)) / cell_prbs
        execution_weight = agent.guided_weight if agent.valid_transitions >= agent.learning_starts else 0.0
        if agent.sla_fallback_active():
            execution_weight = 0.0
        teacher_mask = 1.0
    low, high = feasible_slice_a_prbs(bounds, catalog, cell_prbs)
    return {
        "low": low / cell_prbs,
        "high": high / cell_prbs,
        "teacher": teacher,
        "execution_weight": execution_weight,
        "teacher_mask": teacher_mask,
    }


def transition_is_trainable(
    applied: bool,
    quality: dict,
    active_ues: int,
    effect_coverage: float,
    min_effect_coverage: float = 0.8,
) -> bool:
    return bool(
        applied
        and active_ues > 0
        and int(quality.get("mapped_ues", 0)) == active_ues
        and not bool(quality.get("counter_reset", True))
        and bool(quality.get("sources_valid", False))
        and float(effect_coverage) >= float(min_effect_coverage)
    )


def _apply(cfg: dict, action: dict, apply: bool, control_id=None) -> tuple[bool, dict | None]:
    if not apply:
        return False, None
    socket_path = cfg["control"].get("actuator_socket")
    if socket_path:
        try:
            kwargs = {"request_id": control_id} if control_id else {}
            response = apply_policy(socket_path, cfg["control"]["policy_file"], float(cfg["control"].get("actuator_timeout_s", 5)), **kwargs)
            return True, response
        except (OSError, ValueError, RcActuatorError) as exc:
            return False, {**getattr(exc, "response", {}), "error": str(exc)}
    if control_id:
        return False, {"error": "control timing requires the persistent actuator socket"}
    try:
        subprocess.run([cfg["control"]["rc_xapp"], "--policy-file", cfg["control"]["policy_file"], "--once"], check=True)
        return True, None
    except subprocess.CalledProcessError as exc:
        return False, {"error": str(exc), "returncode": exc.returncode}


def run_once(
    cfg: dict,
    agent: DDPGAgent,
    mode: str,
    apply: bool = False,
    continue_training: bool = False,
    arm: str | None = None,
) -> dict:
    """Compatibility one-shot: select/apply one action without fabricating an RL transition."""
    arm = arm or "llm_guided_ddpg"
    guidance, state = fetch_guidance_and_state(cfg)
    _require_fresh_state(cfg, state)
    ratios, record, _, _ = _select_action(
        cfg, agent, arm, guidance, state, explore=mode == "train", update_stats=mode == "train"
    )
    bounds = record["bounds"]
    action = policy_from_ratios(cfg["slice_catalog"], ratios, bounds=bounds)
    write_prb_policy_file(cfg["control"]["policy_file"], action)
    applied, response = _apply(cfg, action, apply and mode == "deploy")
    record["policy"] = action
    if response:
        record["actuator"] = response
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        ts_ms = now_ms()
        conn.execute(
            "INSERT INTO ddpg_actions(ts_ms, policy_id, state_json, action_json, reward, applied) VALUES(?, ?, ?, ?, NULL, ?)",
            (ts_ms, cfg["control"]["policy_id"], json.dumps(state, sort_keys=True), json.dumps(record, sort_keys=True), int(applied)),
        )
        insert_applied_prb_policy(conn, ts_ms, cfg["control"]["policy_id"], action, applied)
        conn.commit()
    return action


def _record_transition(cfg: dict, pending: dict, next_state: dict, components: dict, step: int, run_id: str | None, phase: str) -> None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        conn.execute(
            """UPDATE ddpg_actions
               SET reward = ?, raw_reward = ?, scaled_reward = ?, reward_running_std = ?
               WHERE ts_ms = ? AND policy_id = ?""",
            (
                components["reward"], components["raw_reward"], components["scaled_reward"],
                components["reward_running_std"], pending["action_ts_ms"], cfg["control"]["policy_id"],
            ),
        )
        if run_id:
            conn.execute(
                """INSERT OR REPLACE INTO experiment_steps(
                     run_id, step, state_ts_ms, action_ts_ms, next_state_ts_ms,
                     state_json, action_json, next_state_json, reward, reward_components_json,
                     apply_success, control_latency_ms, phase, raw_reward, scaled_reward, reward_running_std,
                     action_response_ts_ms,effect_coverage,transition_valid,policy_version)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id, step, pending["state"]["ts_ms"], pending["action_ts_ms"], next_state["ts_ms"],
                    json.dumps(pending["state"], sort_keys=True), json.dumps(pending["record"], sort_keys=True),
                    json.dumps(next_state, sort_keys=True), components["reward"], json.dumps(components, sort_keys=True),
                    int(pending["applied"]), pending.get("control_latency_ms"), phase,
                    components["raw_reward"], components["scaled_reward"], components["reward_running_std"],
                    pending["action_response_ts_ms"], pending["effect_coverage"], int(pending["transition_valid"]),
                    pending["policy_version"],
                ),
            )
        conn.commit()


def _aggregate_reward_states(states: list[dict], weights: list[float] | None = None) -> dict:
    if not states:
        raise ValueError("cannot aggregate an empty reward-state window")
    if weights is None:
        weights = [1.0] * len(states)
    if len(weights) != len(states) or sum(weights) <= 0:
        raise ValueError("reward-state weights must match states and have positive mass")
    qualities = [state.get("quality", {}) for state in states]
    result = {
        "ts_ms": int(states[-1]["ts_ms"]),
        "slices": {},
        "quality": {
            "window_start_ms": min((int(row.get("window_start_ms", states[0]["ts_ms"])) for row in qualities), default=0),
            "window_end_ms": max((int(row.get("window_end_ms", states[-1]["ts_ms"])) for row in qualities), default=0),
            "computed_ts_ms": max((int(row.get("computed_ts_ms", 0)) for row in qualities), default=0),
            "mapped_ues": min((int(row.get("mapped_ues", 0)) for row in qualities), default=0),
            "counter_reset": any(bool(row.get("counter_reset", False)) for row in qualities),
            "sources_valid": all(bool(row.get("sources_valid", False)) for row in qualities),
            "provenance": [item for row in qualities for item in row.get("provenance", [])],
        },
    }
    keys = set().union(*(state.get("slices", {}).keys() for state in states))
    for key in keys:
        rows = [state.get("slices", {}).get(key, {}) for state in states]
        aggregate = dict(rows[-1])
        for field in ("dl_th_mbps", "ul_th_mbps", "prb_used", "bler", "latency_ms"):
            values = [(float(row[field]), weight) for row, weight in zip(rows, weights) if row.get(field) is not None]
            total_weight = sum(weight for _, weight in values)
            aggregate[field] = sum(value * weight for value, weight in values) / total_weight if total_weight else None
        aggregate["ue_count"] = max((int(row.get("ue_count") or 0) for row in rows), default=0)
        result["slices"][key] = aggregate
    return result


def _effect_window_states(cfg: dict, start_ms: int, end_ms: int) -> tuple[list[dict], list[float], float]:
    period_ms = int(cfg.get("monitor", {}).get("summary_period_ms", cfg["period_ms"]["ddpg"]))
    if end_ms <= start_ms:
        return [], [], 0.0
    # The SM monitor writes provenance rows with ts_ms == window_end_ms, so every window that
    # overlaps (start_ms, end_ms) has ts_ms in (start_ms, end_ms + window length). Bounding
    # ts_ms lets SQLite use idx_ue_metric_provenance_ts instead of scanning the whole table;
    # the overlap predicates below still decide which rows qualify.
    max_window_ms = int(cfg.get("ddpg", {}).get("max_provenance_window_ms", 60_000))
    with connect_db(cfg["db_path"]) as conn:
        provenance_rows = conn.execute(
            """SELECT * FROM ue_metric_provenance
               WHERE ts_ms > ? AND ts_ms < ?
                 AND window_end_ms > ? AND window_start_ms < ?
               ORDER BY ts_ms, ue_id""",
            (start_ms - 1000, end_ms + max_window_ms, start_ms, end_ms),
        ).fetchall()
        timestamps = sorted({int(row["ts_ms"]) for row in provenance_rows})
        rows = []
        if timestamps:
            placeholders = ",".join("?" for _ in timestamps)
            rows = conn.execute(
                f"SELECT * FROM network_state WHERE ts_ms IN ({placeholders}) ORDER BY ts_ms, sst, sd",
                timestamps,
            ).fetchall()
    by_ts: dict[int, dict] = {}
    for row in rows:
        ts_ms = int(row["ts_ms"])
        key = slice_key(row["sst"], row["sd"])
        by_ts.setdefault(ts_ms, {})[key] = dict(row)
    provenance_by_ts: dict[int, list[dict]] = {}
    for row in provenance_rows:
        provenance_by_ts.setdefault(int(row["ts_ms"]), []).append(dict(row))

    expected_keys = set(_slice_order(cfg["slice_catalog"]))
    states = []
    weights = []
    covered_ms = 0.0
    for ts_ms, slices in sorted(by_ts.items()):
        if set(slices) != expected_keys:
            continue
        provenance = provenance_by_ts.get(ts_ms, [])
        window_start = min((int(row["window_start_ms"]) for row in provenance), default=ts_ms - period_ms)
        window_end = max((int(row["window_end_ms"]) for row in provenance), default=ts_ms)
        overlap_ms = max(0, min(end_ms, window_end) - max(start_ms, window_start))
        if overlap_ms <= 0:
            continue
        quality = {
            "window_start_ms": window_start,
            "window_end_ms": window_end,
            "computed_ts_ms": max((int(row["computed_ts_ms"]) for row in provenance), default=ts_ms),
            "mapped_ues": sum(int(row.get("mapping_valid", 0)) for row in provenance),
            "counter_reset": any(int(row.get("counter_reset", 0)) for row in provenance),
            "sources_valid": bool(provenance) and all(
                int(row.get("mapping_valid", 0)) and int(row.get("source_sample_count", 0)) > 0
                for row in provenance
            ),
            "provenance": provenance,
        }
        states.append({"ts_ms": ts_ms, "slices": slices, "quality": quality})
        weights.append(float(overlap_ms))
        covered_ms += overlap_ms
    return states, weights, min(1.0, covered_ms / max(1, end_ms - start_ms))


def trained_ddpg_weight(checkpoint: str | None, cfg: dict) -> float:
    """max_ddpg_weight the checkpoint was trained with (effective_config.json next to it, which
    includes spec ddpg_overrides), so deploy fuses LLM and TD3 as in training; else the config's."""
    default = float(cfg.get("ddpg", {}).get("max_ddpg_weight", 0.4))
    trained = Path(checkpoint).with_name("effective_config.json") if checkpoint else None
    if trained is None or not trained.is_file():
        return default
    try:
        return float(json.loads(trained.read_text()).get("ddpg", {}).get("max_ddpg_weight", default))
    except (OSError, ValueError, TypeError):
        return default


def serving_checkpoint(path: str, cfg: dict) -> str:
    """Return a replay-free copy of a trained checkpoint for deploy (evaluation) runs.

    Trained checkpoints carry the whole replay buffer (~138k small tensors). torch.load's
    weights-only unpickler restores those one by one in Python, which made every deploy start
    take ~1 minute although evaluation never touches the replay. The copy keeps everything else
    (actor/critics, normalization, guided-weight state, RNG) and is cached by source path,
    size and mtime, so it is rebuilt only when the source checkpoint changes. The source file
    is never modified."""
    src = Path(path)
    if not src.is_file():
        return path
    cache_dir = Path(cfg.get("ddpg", {}).get("serving_cache_dir", "~/.cache/llm_hric/serving_checkpoints")).expanduser()
    st = src.stat()
    key = hashlib.sha1(f"{src.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]
    dst = cache_dir / f"{src.parent.name}-{key}.pt"
    if dst.is_file():
        return str(dst)
    t0 = time.monotonic()
    LOG.info("building replay-free serving copy of %s (one-off, can take a minute)", src)
    data = torch.load(src, map_location="cpu")
    data["replay"] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(dst)
    LOG.info("serving copy %s ready in %.1f s", dst, time.monotonic() - t0)
    return str(dst)


def _transition_version(arm: str, guidance: dict) -> int:
    if arm == "ddpg_only":
        return int(guidance.get("intent_version", 0))
    return int(guidance.get("_version", 0))


def run_controller(
    cfg: dict,
    agent: DDPGAgent,
    arm: str,
    apply: bool,
    train: bool,
    run_id: str | None = None,
    max_steps: int | None = None,
    phase: str = "control",
    health_check=None,
    stop_event: threading.Event | None = None,
) -> None:
    pending_queue = deque()
    measure_timing = bool(cfg.get("control", {}).get("measure_timing", False))
    observation_log = observation_logger(cfg.get("control", {}).get(
        "observation_timing_log",
        "/tmp/llm_hric/e2e_rfsim/logs/ddpg_observation_timing.log",
    )) if measure_timing else None
    timing_run_id = run_id or uuid.uuid4().hex
    stage_log = observation_logger(cfg.get("control", {}).get(
        "stage_timing_log", "/tmp/llm_hric/e2e_rfsim/logs/ddpg_stage_events.log",
    )) if measure_timing else None
    previous_ratios = None
    completed_steps = 0
    issued_actions = 0
    last_state_ts = 0
    step_offset = 0
    if run_id:
        with connect_db(cfg["db_path"]) as conn:
            row = conn.execute("SELECT COALESCE(MAX(step), -1) + 1 FROM experiment_steps WHERE run_id = ?", (run_id,)).fetchone()
            step_offset = int(row[0])
    capacity = float(cfg.get("experiment", {}).get("capacity_mbps", 100.0))
    period_s = max(0.001, int(cfg["period_ms"]["ddpg"]) / 1000.0)
    ddpg_cfg = cfg.get("ddpg", {})
    async_mode = async_training_enabled(cfg) and bool(run_id) and arm in ("ddpg_only", "llm_guided_ddpg")
    if async_mode and not hasattr(agent, "snapshot_watcher"):
        snapshot_dir = ddpg_cfg.get("async_training", {}).get("snapshot_dir")
        if not snapshot_dir:
            raise ValueError("ddpg.async_training.snapshot_dir is required in async mode")
        agent.snapshot_watcher = ActorSnapshotWatcher(cfg, run_id, snapshot_dir, agent)
    checkpoint_interval = max(1, int(ddpg_cfg.get("checkpoint_interval_transitions", 250)))
    observation_horizon_ms = max(
        1,
        int(ddpg_cfg.get("transition_observation_ms", cfg["period_ms"]["ddpg"])),
    )
    next_decision_tick = time.monotonic()
    last_wait_log = 0.0
    last_actor_swap_ms = None
    tick_recorder = ControllerTickRecorder(cfg, run_id)
    wall_clock_offset_ms = now_ms() - time.monotonic() * 1000.0
    LOG.info(
        "controller started arm=%s train=%s apply=%s ric_period=%.3fs observation_horizon_ms=%d",
        arm, train, apply, period_s, observation_horizon_ms,
    )
    agent.reward_scaler.reset_episode()
    while max_steps is None or completed_steps < max_steps:
        if stop_event is not None and stop_event.is_set() and not pending_queue:
            break
        now_monotonic = time.monotonic()
        if now_monotonic < next_decision_tick:
            time.sleep(min(0.01, next_decision_tick - now_monotonic))
            continue

        # Keep the near-RT controller on its own wall-clock schedule. Missing or
        # stale RAN observations skip this RIC tick; they never delay or drive the
        # gNB scheduler/slot timing.
        scheduled_tick = next_decision_tick
        wake_ts_ms = now_ms()
        elapsed_periods = max(1, int((now_monotonic - scheduled_tick) / period_s) + 1)
        next_decision_tick += elapsed_periods * period_s
        tick_row = {
            "phase": phase,
            "scheduled_ts_ms": int(round(wall_clock_offset_ms + scheduled_tick * 1000.0)),
            "wake_ts_ms": wake_ts_ms,
            "jitter_ms": max(0.0, (now_monotonic - scheduled_tick) * 1000.0),
            "elapsed_periods": elapsed_periods,
            "state_ts_ms": None,
            "state_fresh": False,
            "skip_reason": None,
            "action_issued": False,
            "action_ts_ms": None,
            "policy_version": None,
        }
        if health_check is not None:
            try:
                health_check()
            except Exception:
                tick_row["skip_reason"] = "health_failure"
                tick_recorder.submit(tick_row)
                tick_recorder.close()
                raise
        if async_mode:
            swap_started = time.perf_counter_ns()
            version = agent.snapshot_watcher.swap_if_ready(agent)
            if version is not None:
                agent.actor_version = version
                last_actor_swap_ms = (time.perf_counter_ns() - swap_started) / 1_000_000.0
                LOG.info("serving Actor swapped to version=%d in %.3f ms", version, last_actor_swap_ms)
        control_id = uuid.uuid4().hex if measure_timing else None

        def stage(event, **fields):
            emit_stage(stage_log, timing_run_id, control_id, event, phase=phase, arm=arm, **fields)

        stage("observation_read_start")
        guidance, state = fetch_guidance_and_state(cfg)
        observation_read_done_ns = time.monotonic_ns()
        observation_read_done_wall_ns = time.time_ns()
        stage("observation_read_done", mono_ns=observation_read_done_ns,
              wall_ns=observation_read_done_wall_ns, state_ts_ms=state.get("ts_ms"))
        if not state.get("ts_ms"):
            stage("control_skipped", reason="no_state")
            tick_row["skip_reason"] = "no_state"
            tick_recorder.submit(tick_row)
            if time.monotonic() - last_wait_log >= 10:
                LOG.warning("skipping RIC tick: no network_state summary")
                last_wait_log = time.monotonic()
            continue
        state_age_ms = _state_age_ms(state)
        max_state_age_ms = int(ddpg_cfg.get("max_state_age_ms", 0))
        if max_state_age_ms > 0 and state_age_ms is not None and state_age_ms > max_state_age_ms:
            stage("control_skipped", reason="stale_age")
            tick_row["state_ts_ms"] = int(state["ts_ms"])
            tick_row["skip_reason"] = "stale_age"
            tick_recorder.submit(tick_row)
            if time.monotonic() - last_wait_log >= 10:
                LOG.warning("skipping RIC tick: stale network_state age_ms=%s limit_ms=%s", state_age_ms, max_state_age_ms)
                last_wait_log = time.monotonic()
            continue
        if int(state["ts_ms"]) <= last_state_ts:
            stage("control_skipped", reason="state_not_advanced")
            tick_row["state_ts_ms"] = int(state["ts_ms"])
            tick_row["skip_reason"] = "state_not_advanced"
            tick_recorder.submit(tick_row)
            LOG.debug("skipping RIC tick: network_state has not advanced ts_ms=%s", state["ts_ms"])
            continue
        last_state_ts = int(state["ts_ms"])
        tick_row["state_ts_ms"] = last_state_ts
        tick_row["state_fresh"] = True

        stage("effect_windows_start", pending_count=len(pending_queue))
        for pending in pending_queue:
            if not pending["effect_ready"] and int(state["ts_ms"]) >= pending["effect_end_ts_ms"]:
                effect_states, effect_weights, effect_coverage = _effect_window_states(
                    cfg, pending["action_response_ts_ms"], pending["effect_end_ts_ms"]
                )
                pending["effect_states"] = effect_states
                pending["effect_weights"] = effect_weights
                pending["effect_coverage"] = effect_coverage
                pending["effect_ready"] = True
        stage("effect_windows_done")

        if pending_queue and pending_queue[0]["effect_ready"]:
            stage("reward_replay_start")
            pending = pending_queue.popleft()
            reward_state = _aggregate_reward_states(pending["effect_states"], pending["effect_weights"])
            components = reward_components(
                reward_state, pending["guidance"], pending["ratios"], pending["previous_ratios"],
                cfg["slice_catalog"], capacity, cfg.get("reward"),
            )
            raw_reward = float(components["reward"])
            components.update({
                "raw_reward": raw_reward,
                "scaled_reward": agent.reward_scaler.scale(raw_reward, update=False),
                "reward_running_std": float(agent.reward_scaler.return_rms.std),
                "transition_observation_ms": observation_horizon_ms,
                "observation_start_ts_ms": pending["action_response_ts_ms"],
                "observation_end_ts_ms": pending["effect_end_ts_ms"],
            })
            next_quality = reward_state.get("quality", {})
            active_ues = sum(
                int(row.get("ue_count") or 0) for row in reward_state.get("slices", {}).values()
            )
            transition_valid = transition_is_trainable(
                pending["applied"], next_quality, active_ues, pending["effect_coverage"],
                float(ddpg_cfg.get("min_effect_coverage", 0.8)),
            )
            pending["transition_valid"] = transition_valid
            next_policy_version = _transition_version(arm, guidance)
            done = next_policy_version != pending["policy_version"]
            if arm == "llm_guided_ddpg":
                # An idle cell (traffic stopped) leaves the protected slice below its floor with no
                # demand; that is not an SLA violation and must not drive the DDPG weight to 0.
                cell_th = sum(float(row.get("dl_th_mbps") or 0) for row in reward_state.get("slices", {}).values())
                demand = cell_th >= float(ddpg_cfg.get("safety_min_cell_mbps", 1.0))
                agent.update_guided_safety(
                    bool(components["intent_satisfied"]),
                    observation_valid=transition_valid and demand and not done and phase != "calibration",
                )
            if train and arm in ("ddpg_only", "llm_guided_ddpg"):
                next_raw_vector = state_vector(
                    state, guidance, cfg["slice_catalog"], arm == "llm_guided_ddpg", capacity,
                )
                raw_state_vector = torch.tensor(pending["record"]["raw_state_vector"], dtype=torch.float32)
                context = pending["record"]["training_context"]
                next_context = _training_context_for(cfg, agent, arm, guidance)
                if transition_valid:
                    if not async_mode:
                        agent.observe_transition_stats(
                            raw_state_vector, next_raw_vector, raw_reward,
                            int(pending["state"]["ts_ms"]), int(state["ts_ms"]),
                        )
                    agent.valid_transitions += 1
                if async_mode:
                    if phase != "calibration":
                        insert_replay_transition(cfg, {
                            "run_id": run_id, "arm": arm, "phase": phase,
                            "state_ts_ms": pending["state"]["ts_ms"],
                            "action_ts_ms": pending["action_ts_ms"],
                            "next_state_ts_ms": state["ts_ms"],
                            "raw_state": raw_state_vector.tolist(),
                            "commanded_action": float(pending["actual_action"].reshape(-1)[0]),
                            "raw_reward": raw_reward,
                            "raw_next_state": next_raw_vector.tolist(),
                            "done": done, "context": context, "next_context": next_context,
                            "policy_version": pending["policy_version"],
                            "action_response_ts_ms": pending["action_response_ts_ms"],
                            "effect_coverage": pending["effect_coverage"],
                            "transition_valid": transition_valid, "provenance": next_quality,
                        })
                elif transition_valid:
                    agent.buffer.add(
                        raw_state_vector, pending["actual_action"], raw_reward, next_raw_vector, done=done,
                        low=context["low"], high=context["high"], teacher=context["teacher"],
                        execution_weight=context["execution_weight"], teacher_mask=context["teacher_mask"],
                        next_low=next_context["low"], next_high=next_context["high"],
                        next_teacher=next_context["teacher"], next_execution_weight=next_context["execution_weight"],
                        policy_version=pending["policy_version"], action_response_ts_ms=pending["action_response_ts_ms"],
                        effect_coverage=pending["effect_coverage"], provenance=next_quality,
                    )
                    losses = agent.train_step(guided=arm == "llm_guided_ddpg")
                    if losses:
                        components.update(losses)
                    if agent.valid_transitions % checkpoint_interval == 0:
                        agent.save()
            _record_transition(cfg, pending, state, components, step_offset + completed_steps, run_id, phase)
            stage("reward_replay_done")
            if done:
                agent.reward_scaler.reset_episode()
            completed_steps += 1
            if max_steps is not None and completed_steps >= max_steps:
                stage("control_skipped", reason="phase_complete")
                tick_row["skip_reason"] = "phase_complete"
                tick_recorder.submit(tick_row)
                break

        stopping = stop_event is not None and stop_event.is_set()
        if not stopping and (max_steps is None or issued_actions < max_steps):
            explore = train and arm in ("ddpg_only", "llm_guided_ddpg")
            timing = None
            if measure_timing:
                timing = {"run_id": timing_run_id, "control_id": control_id,
                          "observation_read_done_ns": observation_read_done_ns,
                          "observation_read_done_wall_ns": observation_read_done_wall_ns,
                          "phase": phase, "arm": arm, "actor_version": int(agent.actor_version),
                          "guidance_version": _transition_version(arm, guidance),
                          "state_ts_ms": int(state["ts_ms"]), "clock": "CLOCK_MONOTONIC",
                          "before_policy": previous_ratios, "training": bool(train),
                          "apply_requested": bool(apply)}
                timing["t0_wall_ns"] = time.time_ns()
                timing["t0_ns"] = time.monotonic_ns()
                stage("decision_start", mono_ns=timing["t0_ns"], wall_ns=timing["t0_wall_ns"])
            ratios, record, vector, actual_action = _select_action(
                cfg, agent, arm, guidance, state, explore=explore, update_stats=False
            )
            record["phase"] = phase
            record["serving_actor_version"] = int(agent.actor_version)
            record["actor_swap_ms"] = last_actor_swap_ms
            last_actor_swap_ms = None
            action = policy_from_ratios(cfg["slice_catalog"], ratios, bounds=record["bounds"])
            if timing is not None:
                timing["t1_ns"] = time.monotonic_ns()
                timing["t1_wall_ns"] = time.time_ns()
                timing["policy"] = action
                stage("decision_done", mono_ns=timing["t1_ns"], wall_ns=timing["t1_wall_ns"], ratios=ratios)
            stage("policy_file_write_start")
            write_prb_policy_file(cfg["control"]["policy_file"], action)
            stage("policy_file_write_done")
            action_ts_ms = now_ms()
            if timing is not None:
                stage("actuator_request_start", apply_requested=bool(apply))
                applied, response = _apply(cfg, action, apply, timing["control_id"])
                stage("actuator_request_done", success=bool(applied), response=response)
                timing.update({k: v for k, v in (response or {}).items()
                               if k.startswith("t") or k in ("status", "error")})
                timing["success"] = bool(applied)
                finalize_timing(timing)
                observation_log.info("%s", json.dumps(timing, sort_keys=True))
                record["control_timing"] = timing
                LOG.info("[CTRL-TS] %s", json.dumps(timing, sort_keys=True))
            else:
                applied, response = _apply(cfg, action, apply)
            action_response_ts_ms = int((response or {}).get("response_ts_ms", now_ms()))
            effect_end_ts_ms = action_response_ts_ms + observation_horizon_ms
            LOG.info("action arm=%s ratios=%s applied=%s state_ts_ms=%s", arm, ratios, applied, state["ts_ms"])
            record["policy"] = action
            if response:
                record["actuator"] = response
            latency = response.get("client_latency_ms") if response else None
            stage("action_db_write_start")
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                if timing is not None:
                    conn.execute("INSERT INTO control_measurements(run_id,control_id,ts_ms,valid,trace_json) VALUES(?,?,?,?,?)",
                                 (timing_run_id, timing["control_id"], action_ts_ms,
                                  int(timing["valid"]), json.dumps(timing, sort_keys=True)))
                conn.execute(
                    "INSERT INTO ddpg_actions(ts_ms, policy_id, state_json, action_json, reward, applied) VALUES(?, ?, ?, ?, NULL, ?)",
                    (action_ts_ms, cfg["control"]["policy_id"], json.dumps(state, sort_keys=True), json.dumps(record, sort_keys=True), int(applied)),
                )
                insert_applied_prb_policy(conn, action_ts_ms, cfg["control"]["policy_id"], action, applied)
                conn.commit()
            stage("action_db_write_done")
            pending_queue.append({
                "state": state, "guidance": guidance, "ratios": ratios, "record": record,
                "vector": vector, "actual_action": actual_action, "action_ts_ms": action_ts_ms,
                "applied": applied, "control_latency_ms": latency, "action_response_ts_ms": action_response_ts_ms,
                "effect_end_ts_ms": effect_end_ts_ms, "effect_coverage": 0.0, "transition_valid": False,
                "effect_states": [], "effect_weights": [], "effect_ready": False,
                "policy_version": _transition_version(arm, guidance), "previous_ratios": previous_ratios,
            })
            previous_ratios = ratios
            issued_actions += 1
            tick_row["action_issued"] = True
            tick_row["action_ts_ms"] = action_ts_ms
            tick_row["policy_version"] = _transition_version(arm, guidance)
            tick_recorder.submit(tick_row)
            stage("control_done", success=bool(applied))
        else:
            tick_row["skip_reason"] = "stop_drain" if stopping else "action_limit"
            stage("control_skipped", reason=tick_row["skip_reason"])
            tick_recorder.submit(tick_row)

    if train and arm in ("ddpg_only", "llm_guided_ddpg") and not async_mode:
        agent.save()
    tick_recorder.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--mode", choices=["train", "deploy"], default="deploy")
    parser.add_argument("--arm", choices=ARMS, default="llm_guided_ddpg")
    parser.add_argument("--checkpoint")
    parser.add_argument("--continue-training", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run-id")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.mode == "deploy" and args.arm in ("ddpg_only", "llm_guided_ddpg"):
        checkpoint = args.checkpoint or cfg.get("ddpg", {}).get("checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            parser.error(f"deploy requires an existing trained checkpoint: {checkpoint}")
    checkpoint = args.checkpoint
    if args.mode == "deploy" and not args.continue_training:
        # the weight schedule reads max_ddpg_weight from cfg: use the checkpoint's trained value
        cfg.setdefault("ddpg", {})["max_ddpg_weight"] = trained_ddpg_weight(checkpoint, cfg)
    deploy_weight = float(cfg.get("ddpg", {}).get("max_ddpg_weight", 0.4))
    if args.mode == "deploy" and not args.continue_training and checkpoint:
        # Evaluation never reads the replay buffer: load the replay-free copy (seconds, not a minute).
        checkpoint = serving_checkpoint(checkpoint, cfg)
    agent = DDPGAgent(cfg, checkpoint, seed=args.seed)
    if args.mode == "deploy" and not args.continue_training and args.arm == "llm_guided_ddpg":
        # Evaluating a trained policy: start at the full DDPG share instead of re-ramping from the
        # checkpoint's weight (+0.01 per 10 SLA-clean windows), which made every restart behave
        # like llm_only for minutes. The SLA fallback in update_guided_safety still lowers it.
        # experiment_runner builds its own agent and is not affected.
        agent.guided_weight = deploy_weight
        LOG.info("deploy mode: llm_guided_ddpg starts at full DDPG weight %.2f", agent.guided_weight)
    if args.once:
        action = run_once(cfg, agent, args.mode, args.apply, args.continue_training, arm=args.arm)
        print(json.dumps(action, sort_keys=True))
        return
    train = args.mode == "train" or args.continue_training
    run_controller(cfg, agent, args.arm, args.apply, train, args.run_id, args.max_steps)


if __name__ == "__main__":
    main()
