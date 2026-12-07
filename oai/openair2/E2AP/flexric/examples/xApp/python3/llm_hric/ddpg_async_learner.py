import argparse
import copy
import logging
import signal
import threading
import time

import torch

from .async_ddpg import (
    SnapshotPublisher,
    async_config,
    get_runtime_state,
    next_actor_version,
    record_actor_version,
    record_learner_updates,
    replay_item_from_row,
    replay_rows_after,
    update_learner_runtime,
)
from .config import load_config
from .ddpg_rc_agent import DDPGAgent


LOG = logging.getLogger("llm_hric.ddpg_async_learner")


class AsyncLearner:
    def __init__(self, cfg: dict, run_id: str, arm: str, checkpoint: str, snapshot_dir: str, seed: int):
        self.cfg = cfg
        self.run_id = run_id
        self.arm = arm
        self.settings = async_config(cfg)
        self.agent = DDPGAgent(cfg, checkpoint=checkpoint, seed=seed)
        self.publisher = SnapshotPublisher(cfg, run_id, snapshot_dir)
        self.serving_actor = copy.deepcopy(self.agent.actor).eval()
        self.stop_event = threading.Event()
        self.pending_updates = 0
        self.last_publish_actor_step = self.agent.actor_update_steps
        self.last_publish_monotonic = 0.0
        self.last_checkpoint_step = self.agent.train_steps
        self.next_candidate_version = next_actor_version(
            cfg, run_id, max(1, self.agent.actor_version + 1)
        )
        self.consecutive_rejections = 0

    def ingest(self) -> int:
        rows = replay_rows_after(
            self.cfg,
            self.run_id,
            self.agent.last_replay_transition_id,
            int(self.settings.get("ingest_batch_size", 2048)),
        )
        valid = 0
        for row in rows:
            self.agent.last_replay_transition_id = int(row["transition_id"])
            if not int(row["transition_valid"]):
                continue
            item = replay_item_from_row(row)
            self.agent.observe_transition_stats(
                item["raw_state"], item["raw_next_state"], item["raw_reward"],
                int(row["state_ts_ms"]), int(row["next_state_ts_ms"]),
            )
            self.agent.buffer.items.append(item)
            self.agent.valid_transitions += 1
            valid += 1
            if item["done"]:
                self.agent.reward_scaler.reset_episode()
        self.pending_updates += valid
        return len(rows)

    def _candidate_metrics(self) -> tuple[bool, str, dict]:
        holdout_size = min(int(self.settings.get("promotion_holdout_size", 1024)), len(self.agent.buffer))
        if holdout_size == 0:
            return False, "empty holdout", {}
        rows = list(self.agent.buffer.items)[-holdout_size:]
        raw_states = torch.stack([row["raw_state"] for row in rows])
        states = self.agent.normalize_state_batch(raw_states)
        lows = torch.tensor([[float(row["low"])] for row in rows], dtype=torch.float32)
        highs = torch.tensor([[float(row["high"])] for row in rows], dtype=torch.float32)
        teachers = torch.tensor([[float(row["teacher"])] for row in rows], dtype=torch.float32)
        execution_weights = torch.tensor(
            [[float(row["execution_weight"])] for row in rows], dtype=torch.float32
        )
        with torch.no_grad():
            candidate = self.agent.target_actor(states)
            serving = self.serving_actor(states)
            candidate_executed = self.agent._executed_action(
                candidate, lows, highs, teachers, execution_weights
            )
            serving_executed = self.agent._executed_action(
                serving, lows, highs, teachers, execution_weights
            )
            candidate_q = self.agent.critic(states, candidate_executed).mean().item()
            serving_q = self.agent.critic(states, serving_executed).mean().item()
        finite = all(torch.isfinite(param).all().item() for param in self.agent.target_actor.parameters())
        finite = finite and torch.isfinite(candidate).all().item()
        saturation = ((candidate <= 0.05) | (candidate >= 0.95)).float().mean().item()
        action_shift = torch.abs(candidate_executed - serving_executed).mean().item()
        projected_legal = bool(
            torch.all(candidate_executed >= lows - 1e-6).item()
            and torch.all(candidate_executed <= highs + 1e-6).item()
            and torch.all(candidate_executed >= 0.0).item()
            and torch.all(candidate_executed <= 1.0).item()
        )
        q_drop = serving_q - candidate_q
        metrics = {
            "holdout_size": holdout_size,
            "finite": bool(finite),
            "saturation_rate": saturation,
            "mean_action_shift": action_shift,
            "candidate_q": candidate_q,
            "serving_q": serving_q,
            "q_drop": q_drop,
            "candidate_action_min": candidate.min().item(),
            "candidate_action_max": candidate.max().item(),
            "projected_action_legal": projected_legal,
        }
        if not finite:
            return False, "non-finite Actor parameters or outputs", metrics
        if saturation > float(self.settings.get("max_promotion_saturation", 0.40)):
            return False, "Actor saturation exceeds promotion limit", metrics
        if q_drop > float(self.settings.get("max_promotion_q_drop", 0.02)):
            return False, "candidate Q is below serving Actor", metrics
        if action_shift > float(self.settings.get("max_promotion_action_shift", 0.20)):
            return False, "candidate action shift exceeds promotion limit", metrics
        if not (0.0 <= metrics["candidate_action_min"] <= metrics["candidate_action_max"] <= 1.0):
            return False, "candidate output is outside normalized action range", metrics
        if not projected_legal:
            return False, "candidate projection violates operational or LLM bounds", metrics
        return True, "accepted", metrics

    def maybe_publish(self, publishing_enabled: bool) -> None:
        if not publishing_enabled:
            return
        actor_delta = self.agent.actor_update_steps - self.last_publish_actor_step
        if actor_delta < int(self.settings.get("publish_every_actor_updates", 50)):
            return
        if time.monotonic() - self.last_publish_monotonic < float(self.settings.get("publish_min_interval_s", 5)):
            return
        accepted, reason, metrics = self._candidate_metrics()
        # Quality gates can reject every candidate while the critic is still
        # drifting, starving the controller on a stale/near-random serving
        # Actor. After enough consecutive rejections, force-sync the latest
        # candidate as long as it is finite and legally projected.
        force_after = int(self.settings.get("force_promotion_after_rejections", 0))
        if (
            not accepted
            and force_after > 0
            and self.consecutive_rejections + 1 >= force_after
            and metrics.get("finite")
            and metrics.get("projected_action_legal")
            and 0.0 <= metrics.get("candidate_action_min", 1.0) <= metrics.get("candidate_action_max", 0.0) <= 1.0
        ):
            accepted = True
            metrics["forced"] = True
            reason = f"forced promotion after {self.consecutive_rejections + 1} consecutive rejections: {reason}"
        version = self.next_candidate_version
        self.next_candidate_version += 1
        self.last_publish_actor_step = self.agent.actor_update_steps
        self.last_publish_monotonic = time.monotonic()
        manifest = None
        if accepted:
            self.consecutive_rejections = 0
            manifest = self.publisher.publish(self.agent, version, metrics)
            self.serving_actor.load_state_dict(self.agent.target_actor.state_dict())
            self.agent.actor_version = version
        else:
            self.consecutive_rejections += 1
        record_actor_version(self.cfg, self.run_id, version, accepted, reason, metrics, self.agent, manifest)
        LOG.info("Actor candidate version=%d accepted=%s reason=%s metrics=%s", version, accepted, reason, metrics)

    def train_available(self, training_enabled: bool, publishing_enabled: bool) -> None:
        min_replay = int(self.settings.get("min_replay_transitions", 1000))
        if not training_enabled or len(self.agent.buffer) < min_replay:
            return
        max_updates = int(self.settings.get("max_catchup_updates", 32))
        updates = min(max_updates, self.pending_updates)
        diagnostics = []
        batches = self.agent.buffer.sample_batches(self.agent.batch_size, updates) if updates else []
        for index, batch in enumerate(batches):
            result = self.agent.train_step(guided=self.arm == "llm_guided_ddpg", batch=batch)
            if result:
                diagnostics.append({
                    **result,
                    "train_step": self.agent.train_steps,
                    "ts_ms": int(time.time() * 1000),
                    "replay_size": len(self.agent.buffer),
                    "pending_updates": self.pending_updates - index - 1,
                })
        record_learner_updates(self.cfg, self.run_id, diagnostics)
        self.pending_updates -= updates
        self.maybe_publish(publishing_enabled)
        checkpoint_interval = int(self.settings.get("checkpoint_every_updates", 250))
        if self.agent.train_steps - self.last_checkpoint_step >= checkpoint_interval:
            self.agent.save(include_replay=False)
            self.last_checkpoint_step = self.agent.train_steps

    def run(self) -> None:
        poll_s = max(0.02, float(self.settings.get("learner_poll_ms", 100)) / 1000.0)
        LOG.info("async learner started run_id=%s arm=%s checkpoint=%s", self.run_id, self.arm, self.agent.checkpoint)
        while not self.stop_event.is_set():
            ingested = self.ingest()
            runtime = get_runtime_state(self.cfg, self.run_id)
            if runtime is None:
                time.sleep(poll_s)
                continue
            self.train_available(bool(runtime["training_enabled"]), bool(runtime["publishing_enabled"]))
            update_learner_runtime(self.cfg, self.run_id, self.agent, self.pending_updates)
            if ingested == 0 and self.pending_updates == 0:
                self.stop_event.wait(poll_s)
        self.agent.save()
        LOG.info("async learner stopped train_steps=%d actor_updates=%d", self.agent.train_steps, self.agent.actor_update_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-hRIC asynchronous DDPG learner")
    parser.add_argument("--config")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", choices=("ddpg_only", "llm_guided_ddpg"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--snapshot-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    torch.set_num_threads(max(1, int(async_config(cfg).get("torch_num_threads", 2))))
    learner = AsyncLearner(cfg, args.run_id, args.arm, args.checkpoint, args.snapshot_dir, args.seed)

    def stop(_signum, _frame):
        learner.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    learner.run()


if __name__ == "__main__":
    main()
