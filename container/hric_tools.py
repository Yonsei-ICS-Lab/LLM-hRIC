#!/usr/bin/env python3
"""Helpers behind the `llm-hric` command (run inside the container with PYTHONPATH set).

  intent-text {1|2}          calibrated intent text of the v10 protocol for the shipped weights
  set-intent {1|2|"text"}    publish an intent on the A1-like server (1/2 include the calibrated policy)
  scenario-json NAME OUT     write one traffic scenario of the v10 spec to OUT
  offered-mbps               offered load per UE of the v10 spec
  latest-run ROOT            newest run directory below ROOT (manifest.json)
  summarize RUN_DIR          evaluation summary of a finished run
"""
import json
import os
import sqlite3
import statistics as st
import sys
from pathlib import Path

LLM_DIR = Path("/oai/openair2/E2AP/flexric/examples/xApp/python3/llm_hric")
SPEC = Path(os.environ.get("LLM_HRIC_SPEC", LLM_DIR / "experiments/five_ue_traffic_scenarios_v10_gemma_options.json"))
WEIGHTS = Path(os.environ.get("LLM_HRIC_WEIGHTS", "/opt/llm-hric/weights/v10-gemma-options-llm_guided_ddpg-seed1"))
SLICE_A = "1:ffffff"


def _spec() -> dict:
    return json.loads(SPEC.read_text())


def _policy(n: int) -> dict:
    from llm_hric.experiments.experiment_runner import round_floor
    profile = json.loads((WEIGHTS / "calibration-profile.json").read_text())
    return round_floor(profile["policies"][f"intent_{n}"], int(_spec().get("intent_floor_decimals", 2)))


def intent_text(n: int) -> str:
    from llm_hric.experiments.experiment_runner import _intent_text
    spec = _spec()
    return _intent_text(spec[f"intent_{n}"], _policy(n), int(spec.get("intent_floor_decimals", 2)))


def set_intent(arg: str) -> None:
    from llm_hric.config import load_config
    from llm_hric.experiments.experiment_runner import _set_intent
    cfg = load_config()
    if arg in ("1", "2"):
        text, policy = intent_text(int(arg)), _policy(int(arg))
    else:
        text, policy = arg, None
    _set_intent(cfg, text, policy)
    print(f"intent published: {text}")


def scenario_json(name: str, out: str) -> None:
    for scenario in _spec()["traffic_scenarios"]:
        if scenario["id"] == name:
            Path(out).write_text(json.dumps(scenario) + "\n")
            return
    raise SystemExit(f"unknown traffic scenario {name}")


def latest_run(root: str) -> None:
    runs = sorted(Path(root).rglob("manifest.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no run below {root}")
    print(runs[-1].parent)


def _share_a(value):
    return value.get(SLICE_A) if isinstance(value, dict) else value


def summarize(run_dir: str) -> None:
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    print(f"run       {run.name}")
    print(f"status    {manifest.get('status')}  (mode {manifest.get('mode')}, arm {manifest.get('arm')}, seed {manifest.get('seed')})")
    if manifest.get("failure"):
        print(f"failure   {manifest['failure']}")
    db = run / "llm_hric.sqlite3"
    if not db.exists():
        return
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        print(f"{'phase':<14}{'steps':>7}{'intent sat. %':>15}{'total DL Mbps':>15}{'Slice-A PRB %':>15}")
        for phase in ("intent1_eval", "intent2_eval"):
            sat, thr, share = [], [], []
            for action, rc in c.execute(
                    "select action_json, reward_components_json from experiment_steps where phase=?", (phase,)):
                r = json.loads(rc)
                if r.get("intent_satisfied") is not None:
                    sat.append(float(r["intent_satisfied"]))
                thr.append(float(r.get("priority_slice_dl_th_mbps") or 0) + float(r.get("protected_slice_dl_th_mbps") or 0))
                a = _share_a(json.loads(action).get("fused_action", {}).get("prb_ratio"))
                if isinstance(a, (int, float)):
                    share.append(float(a))
            if not thr:
                continue
            mean = lambda v: f"{st.mean(v):.2f}" if v else "-"
            print(f"{phase:<14}{len(thr):>7}{mean([100 * s for s in sat]):>15}{mean(thr):>15}{mean(share):>15}")
    if (run / "ddpg.pt").exists() and manifest.get("mode") != "eval_checkpoint":
        print(f"trained weights: {run / 'ddpg.pt'}")


def main() -> None:
    cmd, *args = sys.argv[1:] or ["help"]
    if cmd == "intent-text":
        print(intent_text(int(args[0])))
    elif cmd == "set-intent":
        set_intent(" ".join(args))
    elif cmd == "scenario-json":
        scenario_json(args[0], args[1])
    elif cmd == "offered-mbps":
        print(int(_spec()["offered_load_mbps_per_ue"]))
    elif cmd == "latest-run":
        latest_run(args[0])
    elif cmd == "summarize":
        summarize(args[0])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
