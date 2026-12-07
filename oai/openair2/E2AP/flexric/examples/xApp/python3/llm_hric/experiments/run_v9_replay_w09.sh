#!/usr/bin/env bash
# v9: train the LLM-guided TD3 (arm llm_guided_ddpg) with the TD3 weight ramped 0 -> 0.9, in the background.
# The LLM rApp makes NO API calls: backend deepseek_replay (config.yaml llm.backends) answers every v1 prompt
# with a logged DeepSeek decision from /home/ics1/llm_hric_results/llm_exchanges/deepseek-*.jsonl
# (same intent direction, nearest floor, nearest network state; the recorded call latency is replayed).
# max_ddpg_weight 0.9 comes from the spec's ddpg_overrides; config.yaml keeps 0.4 for the deployed v8 checkpoint.
#
#   bash run_v9_replay_w09.sh                         # balanced, seed 1
#   SCENARIO=slice_b_heavy SEED=2 bash run_v9_replay_w09.sh
#
# 1. stops the running RAN stack (the runner restarts it itself),
# 2. moves the live DB into db_archive (rename, same disk - instant),
# 3. starts experiment_runner with LLM_BACKEND=deepseek_replay under nohup.
set -euo pipefail

SCENARIO="${SCENARIO:-balanced}"
SEED="${SEED:-1}"
ARM="${ARM:-llm_guided_ddpg}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_HRIC_DIR="$(dirname "$HERE")"
PY3_DIR="$(dirname "$LLM_HRIC_DIR")"
PYTHON=/home/ics1/anaconda3/bin/python
RESULTS=/home/ics1/llm_hric_results/five-ue-traffic-v9-replay-w09
ARCHIVE=/home/ics1/llm_hric_results/db_archive
LIVE_DB=/tmp/llm_hric/llm_hric.sqlite3

sudo -n true 2>/dev/null || sudo -v   # the runner restarts gNB/UEs with sudo

if pgrep -f "llm_hric.experiments.experiment_runner" >/dev/null; then
  echo "an experiment_runner is already running:"; pgrep -af "llm_hric.experiments.experiment_runner"; exit 1
fi

echo "== stopping the RAN stack"
(cd "$LLM_HRIC_DIR" && ./run_e2e_rfsim.sh stop)

if [[ -f "$LIVE_DB" ]]; then
  mkdir -p "$ARCHIVE"
  dest="$ARCHIVE/llm_hric-$(date +%Y%m%d-%H%M)-before-v9-${SCENARIO}-${ARM}.sqlite3"
  echo "== archiving the live DB to $dest"
  for s in "" -wal -shm; do
    [[ -f "$LIVE_DB$s" ]] && mv "$LIVE_DB$s" "$dest$s"
  done
fi

mkdir -p "$RESULTS"
log="$RESULTS/train-${SCENARIO}-${ARM}-seed${SEED}-$(date +%Y%m%d-%H%M).log"
echo "== starting training: scenario=$SCENARIO arm=$ARM seed=$SEED (LLM_BACKEND=deepseek_replay)"
cd "$PY3_DIR"
PYTHONPATH="$PY3_DIR" LLM_BACKEND=deepseek_replay nohup "$PYTHON" -u -m llm_hric.experiments.experiment_runner \
  --spec llm_hric/experiments/five_ue_traffic_scenarios_v9_replay_w09.json \
  --results "$RESULTS" --manage-stack --seed "$SEED" --scenario "$SCENARIO" --arm "$ARM" --fail-fast \
  > "$log" 2>&1 &
echo "pid $!"
echo "log: $log"
echo "follow:  tail -f $log"
