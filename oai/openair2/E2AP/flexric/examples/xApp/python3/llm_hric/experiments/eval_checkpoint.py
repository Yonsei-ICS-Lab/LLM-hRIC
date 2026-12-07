"""Offline evaluation of a trained DDPG checkpoint against recorded run data.

Loads a saved agent (ddpg.pt) and replays the run's recorded states through the
deterministic policy (no exploration noise), reporting per-intent allocation
behaviour, Q values, and agreement with the actions that were executed live.
Reads only archived artifacts; the RAN stack does not need to be running.

Usage:
  python -m llm_hric.experiments.eval_checkpoint \
    --checkpoint <run_dir>/ddpg.pt --db <run_dir>/llm_hric.sqlite3 \
    [--phase training|calibration|all] [--limit 20000] [--plot out.png]
"""

import argparse
import json
import sqlite3
import statistics as st

import torch

from ..config import load_config
from ..ddpg_rc_agent import DDPGAgent


def load_transitions(db_path: str, phase: str, limit: int) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    where = "transition_valid=1"
    if phase != "all":
        where += f" AND phase='{phase}'"
    rows = conn.execute(
        f"""SELECT raw_state_json, commanded_action, raw_reward, context_json, phase
              FROM ddpg_replay_transitions WHERE {where}
             ORDER BY transition_id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return [
        {
            "raw_state": json.loads(row["raw_state_json"]),
            "commanded": float(row["commanded_action"]),
            "reward": float(row["raw_reward"]),
            "context": json.loads(row["context_json"]),
        }
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--db", required=True, help="archived llm_hric.sqlite3 of the run")
    parser.add_argument("--phase", default="training", choices=["training", "calibration", "all"])
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--plot", help="write a policy-response histogram PNG here")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = DDPGAgent(cfg, checkpoint=args.checkpoint, seed=1)
    if not agent.loaded_checkpoint:
        raise SystemExit(f"checkpoint not found or incompatible: {args.checkpoint}")
    print(
        f"loaded checkpoint: train_steps={agent.train_steps} actor_updates={agent.actor_update_steps} "
        f"valid_transitions={agent.valid_transitions} actor_version={agent.actor_version}"
    )

    transitions = load_transitions(args.db, args.phase, args.limit)
    if not transitions:
        raise SystemExit("no valid transitions found in the DB for the requested phase")
    print(f"replaying {len(transitions)} recorded states (phase={args.phase})")

    states = torch.tensor([t["raw_state"] for t in transitions], dtype=torch.float32)
    lows = torch.tensor([[t["context"]["low"]] for t in transitions])
    highs = torch.tensor([[t["context"]["high"]] for t in transitions])
    teachers = torch.tensor([[t["context"]["teacher"]] for t in transitions])
    exec_w = torch.tensor([[t["context"]["execution_weight"]] for t in transitions])
    commanded = torch.tensor([[t["commanded"]] for t in transitions])

    with torch.no_grad():
        normalized = agent.normalize_state_batch(states)
        raw_out = agent.actor(normalized)
        executed = agent._executed_action(raw_out, lows, highs, teachers, exec_w)
        q_values = agent.critic(normalized, executed).squeeze(1)

    # slice A "is_priority" flag sits at per-slice feature index 9
    intent1_mask = states[:, 9] > 0.5
    saturation = float(((raw_out <= 0.05) | (raw_out >= 0.95)).float().mean())
    diff = (executed - commanded).abs().squeeze(1)
    cell_prbs = agent.cell_prbs

    print(f"\ndeterministic policy vs live actions: mean|diff|={float(diff.mean()) * cell_prbs:.2f} PRBs "
          f"(p95={float(diff.quantile(0.95)) * cell_prbs:.2f}), actor saturation={saturation:.3f}")
    for name, mask in (("intent_1 (priority=slice A)", intent1_mask), ("intent_2 (priority=slice B)", ~intent1_mask)):
        if not bool(mask.any()):
            continue
        alloc = executed.squeeze(1)[mask] * 100.0
        rewards = [t["reward"] for t, m in zip(transitions, mask.tolist()) if m]
        print(
            f"  {name:28s} n={int(mask.sum()):6d}  alloc_A={float(alloc.mean()):5.1f}%±{float(alloc.std()):4.1f} "
            f"[{float(alloc.min()):5.1f},{float(alloc.max()):5.1f}]  "
            f"Q={float(q_values[mask].mean()):6.3f}  recorded_reward={st.mean(rewards):6.3f}"
        )

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        alloc_all = executed.squeeze(1) * 100.0
        ax.hist(alloc_all[intent1_mask].numpy(), bins=40, alpha=0.6, label="intent_1 (priority A)")
        ax.hist(alloc_all[~intent1_mask].numpy(), bins=40, alpha=0.6, label="intent_2 (priority B)")
        ax.axvline(55, color="gray", linestyle="--", linewidth=1, label="priority_min_ratio=55")
        ax.axvline(45, color="gray", linestyle=":", linewidth=1)
        ax.set_xlabel("deterministic slice-A allocation (% of cell PRBs)")
        ax.set_ylabel("recorded states")
        ax.set_title("Trained DDPG policy response by intent")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
