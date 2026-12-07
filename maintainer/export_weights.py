#!/usr/bin/env python3
"""Export a trained TD3 ("ddpg") checkpoint for distribution.

The full checkpoint written at the end of training also stores the replay buffer (~150 MB of
recorded transitions). The exported file keeps everything the agent needs to act and to continue
learning (actor/critics, targets, optimizers, state and reward normalizers, counters, RNG state)
and drops only the replay buffer, exactly as the agent's own slim checkpoints do.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

SECRET_KEYS = {"api_key", "token", "hf_token", "password"}


def scrub(node):
    if isinstance(node, dict):
        return {k: scrub(v) for k, v in node.items() if k not in SECRET_KEYS}
    if isinstance(node, list):
        return [scrub(v) for v in node]
    return node


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    data = torch.load(a.run / "ddpg.pt", map_location="cpu", weights_only=False)
    replay_len = len(data.get("replay", []))
    data["replay"] = []
    a.output.mkdir(parents=True, exist_ok=True)
    out = a.output / "ddpg.pt"
    torch.save(data, out)

    # deploy mode reads max_ddpg_weight from effective_config.json next to the checkpoint
    eff = scrub(json.loads((a.run / "effective_config.json").read_text()))
    (a.output / "effective_config.json").write_text(json.dumps(eff, indent=2) + "\n")
    shutil.copy2(a.calibration, a.output / "calibration-profile.json")

    manifest = json.loads((a.run / "manifest.json").read_text())
    info = {
        "name": a.output.name,
        "source_run_id": a.run.name,
        "spec": (manifest.get("spec") or {}).get("name"),
        "arm": manifest.get("arm"),
        "scenario": manifest.get("scenario"),
        "seed": manifest.get("seed"),
        "status": manifest.get("status"),
        "train_steps": data.get("train_steps"),
        "actor_update_steps": data.get("actor_update_steps"),
        "valid_transitions": data.get("valid_transitions"),
        "actor_version": data.get("actor_version"),
        "model_version": data.get("model_version"),
        "state_feature_version": data.get("state_feature_version"),
        "max_ddpg_weight": eff.get("ddpg", {}).get("max_ddpg_weight"),
        "replay_transitions_removed": replay_len,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (a.output / "WEIGHT_INFO.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
