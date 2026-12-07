import json
import sqlite3
from typing import Any

from .config import normalize_sd


def _guidance(payload: dict[str, Any]) -> dict[str, Any]:
    guidance = payload.get("guidance", {})
    return guidance if isinstance(guidance, dict) else {}


def upsert_a1_policy_summary(conn: sqlite3.Connection, policy_id: str, version: int, ts_ms: int, payload: dict[str, Any]) -> None:
    guidance = _guidance(payload)
    llm_action = payload.get("llm_action", {})
    if not isinstance(llm_action, dict):
        llm_action = {}
    preferred_ratio = guidance.get("preferred_ratio", llm_action.get("prb_ratio", {}))
    if not isinstance(preferred_ratio, dict):
        preferred_ratio = {}
    conn.execute("UPDATE a1_policy_summary SET active = 0 WHERE policy_id = ?", (policy_id,))
    conn.execute(
        """
        INSERT OR REPLACE INTO a1_policy_summary(
          policy_id, version, ts_ms, intent, control_type, objective, preferred_ratio_json, llm_action_json, active
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (
            policy_id,
            version,
            ts_ms,
            payload.get("intent"),
            guidance.get("control_type"),
            guidance.get("objective"),
            json.dumps(preferred_ratio, sort_keys=True),
            json.dumps(llm_action, sort_keys=True),
        ),
    )


def insert_applied_prb_policy(conn: sqlite3.Connection, ts_ms: int, policy_id: str, action: dict[str, Any], applied: bool) -> None:
    for entry in action.get("policies", []):
        conn.execute(
            """
            INSERT INTO applied_prb_policy(ts_ms, policy_id, plmn, sst, sd, dedicated_prb, applied)
            VALUES(?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_ms,
                policy_id,
                str(entry["plmn"]),
                int(entry["sst"]),
                normalize_sd(entry["sd"]),
                int(entry["dedicated_prb"]),
                int(applied),
            ),
        )


def insert_slice_total_throughput(conn: sqlite3.Connection, ts_ms: int, item: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO ue_slice_throughput(ts_ms, plmn, sst, sd, ue_id, rnti, dl_th_mbps, ul_th_mbps)
        VALUES(?, ?, ?, ?, 'slice-total', NULL, ?, ?)
        """,
        (
            ts_ms,
            str(item["plmn"]),
            int(item["sst"]),
            normalize_sd(item["sd"]),
            item.get("dl_th_mbps"),
            item.get("ul_th_mbps"),
        ),
    )
