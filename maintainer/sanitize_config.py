#!/usr/bin/env python3
"""Write the container copy of llm_hric/config.yaml.

* removes every literal API key (the DeepSeek backend reads DEEPSEEK_API_KEY from the environment);
* drops the deepseek_replay backend, whose replay logs are experiment data and are not shipped;
* rewrites host paths to the container layout (/oai, /opt/venv, /results).
Everything that defines the control problem (periods, slices, UEs, reward, TD3 settings, prompt)
is copied unchanged, so the container runs the configuration the weights were trained with.
"""
import json
import sys
from pathlib import Path

HOST_OAI = "/home/ics1/openairinterface5g"
SECRET_KEYS = {"api_key", "token", "hf_token", "password"}


def scrub(node):
    if isinstance(node, dict):
        return {k: scrub(v) for k, v in node.items() if k not in SECRET_KEYS}
    if isinstance(node, list):
        return [scrub(v) for v in node]
    if isinstance(node, str):
        return node.replace(HOST_OAI, "/oai").replace("/home/ics1/anaconda3/bin/python", "/opt/venv/bin/python")
    return node


def main(src: str, dst: str) -> None:
    cfg = json.loads(Path(src).read_text())  # config.yaml is stored as JSON
    cfg = scrub(cfg)
    backends = cfg.get("llm", {}).get("backends", {})
    backends.pop("deepseek_replay", None)
    if "deepseek" in backends:
        backends["deepseek"]["api_key_env"] = "DEEPSEEK_API_KEY"
        backends["deepseek"]["exchange_log"] = "/results/llm_exchanges/deepseek-{date}.jsonl"
    leftover = [s for s in json.dumps(cfg).split('"') if s.startswith("/home/")]
    if leftover:
        raise SystemExit(f"host paths left in config: {sorted(set(leftover))}")
    Path(dst).write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
