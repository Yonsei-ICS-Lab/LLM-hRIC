import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import torch

from .schema import connect_db, init_schema


def now_ms() -> int:
    return int(time.time() * 1000)


def async_training_enabled(cfg: dict) -> bool:
    return bool(cfg.get("ddpg", {}).get("async_training", {}).get("enabled", False))


def async_config(cfg: dict) -> dict:
    return cfg.get("ddpg", {}).get("async_training", {})


def config_fingerprint(cfg: dict) -> str:
    payload = {
        "slice_catalog": cfg.get("slice_catalog", []),
        "state_feature_version": cfg.get("ddpg", {}).get("state_feature_version", 3),
        "model_version": cfg.get("ddpg", {}).get("model_version", 4),
        "hidden_width": cfg.get("ddpg", {}).get("hidden_width", 128),
        "action_dim": cfg.get("ddpg", {}).get("action_dim", 1),
        "cell_prbs": cfg.get("ddpg", {}).get("cell_prbs", 106),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def set_runtime_state(
    cfg: dict,
    run_id: str,
    arm: str,
    phase: str,
    training_enabled: bool,
    publishing_enabled: bool,
    serving_version: int | None = None,
) -> None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        current = conn.execute(
            "SELECT serving_version FROM ddpg_runtime_state WHERE run_id=?", (run_id,)
        ).fetchone()
        version = int(serving_version if serving_version is not None else (current[0] if current else 0))
        conn.execute(
            """INSERT INTO ddpg_runtime_state(
                 run_id,arm,phase,training_enabled,publishing_enabled,serving_version,updated_ts_ms)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(run_id) DO UPDATE SET
                 arm=excluded.arm, phase=excluded.phase,
                 training_enabled=excluded.training_enabled,
                 publishing_enabled=excluded.publishing_enabled,
                 serving_version=excluded.serving_version,
                 updated_ts_ms=excluded.updated_ts_ms""",
            (run_id, arm, phase, int(training_enabled), int(publishing_enabled), version, now_ms()),
        )
        conn.commit()


def get_runtime_state(cfg: dict, run_id: str) -> dict | None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        row = conn.execute("SELECT * FROM ddpg_runtime_state WHERE run_id=?", (run_id,)).fetchone()
    return dict(row) if row else None


def update_learner_runtime(cfg: dict, run_id: str, agent, pending_updates: int) -> None:
    timestamp = now_ms()
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        conn.execute(
            """UPDATE ddpg_runtime_state SET
                 learner_cursor=?, replay_valid_count=?, pending_updates=?,
                 learner_train_steps=?, learner_actor_updates=?,
                 learner_heartbeat_ts_ms=?, updated_ts_ms=?
               WHERE run_id=?""",
            (
                int(agent.last_replay_transition_id), int(agent.valid_transitions),
                int(pending_updates), int(agent.train_steps), int(agent.actor_update_steps),
                timestamp, timestamp, run_id,
            ),
        )
        conn.commit()


def next_actor_version(cfg: dict, run_id: str, fallback: int = 1) -> int:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        row = conn.execute(
            "SELECT COALESCE(MAX(version), ?) + 1 FROM ddpg_actor_versions WHERE run_id=?",
            (int(fallback) - 1, run_id),
        ).fetchone()
    return int(row[0])


def record_learner_updates(cfg: dict, run_id: str, rows: list[dict]) -> None:
    if not rows:
        return
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        conn.executemany(
            """INSERT OR REPLACE INTO ddpg_learner_updates(
                 run_id,train_step,ts_ms,critic_loss,td_error,predicted_q,target_q,
                 actor_loss,actor_q_loss,bc_loss,bc_weight,replay_size,pending_updates)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    run_id, int(row["train_step"]), int(row["ts_ms"]),
                    row.get("critic_loss"), row.get("td_error"), row.get("predicted_q"), row.get("target_q"),
                    row.get("actor_loss"), row.get("actor_q_loss"), row.get("bc_loss"), row.get("bc_weight"),
                    int(row["replay_size"]), int(row["pending_updates"]),
                )
                for row in rows
            ],
        )
        conn.commit()


def insert_replay_transition(cfg: dict, payload: dict) -> int:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        cursor = conn.execute(
            """INSERT INTO ddpg_replay_transitions(
                 run_id,arm,phase,state_ts_ms,action_ts_ms,next_state_ts_ms,
                 raw_state_json,commanded_action,raw_reward,raw_next_state_json,done,
                 context_json,next_context_json,policy_version,action_response_ts_ms,
                 effect_coverage,transition_valid,provenance_json,created_ts_ms)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                payload.get("run_id"), payload["arm"], payload["phase"],
                int(payload["state_ts_ms"]), int(payload["action_ts_ms"]), int(payload["next_state_ts_ms"]),
                json.dumps(payload["raw_state"], separators=(",", ":")),
                float(payload["commanded_action"]), float(payload["raw_reward"]),
                json.dumps(payload["raw_next_state"], separators=(",", ":")), int(bool(payload["done"])),
                json.dumps(payload["context"], sort_keys=True, separators=(",", ":")),
                json.dumps(payload["next_context"], sort_keys=True, separators=(",", ":")),
                int(payload["policy_version"]), int(payload["action_response_ts_ms"]),
                float(payload["effect_coverage"]), int(bool(payload["transition_valid"])),
                json.dumps(payload.get("provenance", {}), sort_keys=True, separators=(",", ":")),
                int(payload.get("created_ts_ms", now_ms())),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def replay_rows_after(cfg: dict, run_id: str, transition_id: int, limit: int = 1024) -> list[dict]:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        rows = conn.execute(
            """SELECT * FROM ddpg_replay_transitions
               WHERE run_id=? AND transition_id>? ORDER BY transition_id LIMIT ?""",
            (run_id, int(transition_id), int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def replay_item_from_row(row: dict) -> dict:
    context = json.loads(row["context_json"])
    next_context = json.loads(row["next_context_json"])
    return {
        "raw_state": torch.tensor(json.loads(row["raw_state_json"]), dtype=torch.float32),
        "commanded_action": torch.tensor([float(row["commanded_action"])], dtype=torch.float32),
        "raw_reward": float(row["raw_reward"]),
        "raw_next_state": torch.tensor(json.loads(row["raw_next_state_json"]), dtype=torch.float32),
        "done": bool(row["done"]),
        "low": float(context["low"]), "high": float(context["high"]),
        "teacher": float(context["teacher"]),
        "execution_weight": float(context["execution_weight"]),
        "teacher_mask": float(context["teacher_mask"]),
        "next_low": float(next_context["low"]), "next_high": float(next_context["high"]),
        "next_teacher": float(next_context["teacher"]),
        "next_execution_weight": float(next_context["execution_weight"]),
        "policy_version": int(row["policy_version"]),
        "action_response_ts_ms": int(row["action_response_ts_ms"]),
        "effect_coverage": float(row["effect_coverage"]),
        "provenance": json.loads(row["provenance_json"]),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SnapshotPublisher:
    def __init__(self, cfg: dict, run_id: str, snapshot_dir: str | Path):
        self.cfg = cfg
        self.run_id = run_id
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.snapshot_dir / "serving_actor.json"

    def publish(self, agent, version: int, metrics: dict) -> dict:
        snapshot_path = self.snapshot_dir / f"actor-v{version:06d}.pt"
        temp_path = snapshot_path.with_suffix(".pt.tmp")
        payload = {
            "model_version": agent.model_version,
            "state_feature_version": agent.state_feature_version,
            "state_dim": agent.state_dim,
            "action_dim": agent.action_dim,
            "config_fingerprint": config_fingerprint(self.cfg),
            "actor": agent.target_actor.state_dict(),
            "state_rms": agent.state_rms.state_dict(),
            "train_steps": agent.train_steps,
            "actor_update_steps": agent.actor_update_steps,
            "valid_transitions": agent.valid_transitions,
            "version": int(version),
        }
        torch.save(payload, temp_path)
        os.replace(temp_path, snapshot_path)
        digest = _sha256(snapshot_path)
        manifest = {
            "run_id": self.run_id,
            "version": int(version),
            "snapshot_path": str(snapshot_path),
            "sha256": digest,
            "created_ts_ms": now_ms(),
            "train_steps": agent.train_steps,
            "actor_update_steps": agent.actor_update_steps,
            "metrics": metrics,
        }
        manifest_tmp = self.manifest_path.with_suffix(".json.tmp")
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(manifest_tmp, self.manifest_path)
        return manifest


class ActorSnapshotWatcher:
    def __init__(self, cfg: dict, run_id: str, snapshot_dir: str | Path, agent_template):
        self.cfg = cfg
        self.run_id = run_id
        self.manifest_path = Path(snapshot_dir) / "serving_actor.json"
        self.poll_s = max(0.05, float(async_config(cfg).get("snapshot_poll_ms", 500)) / 1000.0)
        self.current_version = 0
        self.frozen = False
        self.actor_template = copy.deepcopy(agent_template.actor).eval()
        self.state_rms_template = copy.deepcopy(agent_template.state_rms)
        self.pending: tuple[dict, dict, Any, Any] | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"actor-snapshot-{run_id}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        seen_version = 0
        while not self.stop_event.wait(self.poll_s):
            if self.frozen:
                continue
            try:
                manifest = json.loads(self.manifest_path.read_text())
                version = int(manifest["version"])
                if version <= seen_version or manifest.get("run_id") != self.run_id:
                    continue
                path = Path(manifest["snapshot_path"])
                if _sha256(path) != manifest["sha256"]:
                    continue
                payload = torch.load(path, map_location="cpu")
                if payload.get("config_fingerprint") != config_fingerprint(self.cfg):
                    continue
                standby_actor = copy.deepcopy(self.actor_template).eval()
                standby_actor.load_state_dict(payload["actor"])
                standby_state_rms = copy.deepcopy(self.state_rms_template)
                standby_state_rms.load_state_dict(payload["state_rms"])
                with self.lock:
                    self.pending = (manifest, payload, standby_actor, standby_state_rms)
                seen_version = version
            except (OSError, ValueError, KeyError, RuntimeError):
                continue

    def swap_if_ready(self, agent) -> int | None:
        if self.frozen:
            return None
        with self.lock:
            item = self.pending
            self.pending = None
        if item is None:
            return None
        manifest, payload, standby_actor, standby_state_rms = item
        agent.actor = standby_actor
        agent.state_rms = standby_state_rms
        agent.stats_frozen = True
        agent.train_steps = int(payload.get("train_steps", agent.train_steps))
        agent.actor_update_steps = int(payload.get("actor_update_steps", agent.actor_update_steps))
        self.current_version = int(manifest["version"])
        agent.actor_version = self.current_version
        return self.current_version

    def freeze(self, agent) -> int:
        version = self.swap_if_ready(agent)
        if version is not None:
            agent.actor_version = version
        self.frozen = True
        return int(agent.actor_version)

    def wait_and_swap(self, agent, timeout_s: float) -> int:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            version = self.swap_if_ready(agent)
            if version is not None:
                return int(version)
            time.sleep(min(0.02, self.poll_s))
        raise TimeoutError("validated serving Actor was not preloaded before the controller deadline")

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2)


def record_actor_version(
    cfg: dict,
    run_id: str,
    version: int,
    accepted: bool,
    reason: str,
    metrics: dict,
    agent,
    manifest: dict | None = None,
) -> None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        conn.execute(
            """INSERT OR REPLACE INTO ddpg_actor_versions(
                 run_id,version,created_ts_ms,snapshot_path,snapshot_sha256,
                 train_steps,actor_update_steps,accepted,reason,metrics_json)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id, int(version), now_ms(),
                manifest.get("snapshot_path") if manifest else None,
                manifest.get("sha256") if manifest else None,
                int(agent.train_steps), int(agent.actor_update_steps), int(bool(accepted)),
                reason, json.dumps(metrics, sort_keys=True),
            ),
        )
        if accepted:
            conn.execute(
                "UPDATE ddpg_runtime_state SET serving_version=?,updated_ts_ms=? WHERE run_id=?",
                (int(version), now_ms(), run_id),
            )
        conn.commit()
