#!/usr/bin/env bash
# Baselines for the v9 (DeepSeek replay) and v10 (Gemma options) LLM-guided TD3 runs: arms llm_only and
# ddpg_only (xApp only), run one after another in the background with the same spec, LLM backend and
# results directory as the run they are compared with. Same protocol as the llm_guided_ddpg run:
# calibration (the seed's calibration profile in that directory is reused, so the intent floors match),
# 1 h training, intent 1 / intent 2 evaluation. About 80 min per run.
#
#   bash run_baselines.sh                                  # v9 + v10, llm_only + ddpg_only, balanced, seed 1
#   VERSIONS=v10 ARMS=llm_only bash run_baselines.sh
#
# Each run stops the RAN stack (the runner restarts it itself) and first moves the live DB into db_archive.
# Follow: tail -f /home/ics1/llm_hric_results/baselines-<date>.log
set -euo pipefail

VERSIONS="${VERSIONS:-v9 v10}"
ARMS="${ARMS:-llm_only ddpg_only}"
SCENARIO="${SCENARIO:-balanced}"
SEED="${SEED:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_HRIC_DIR="$(dirname "$HERE")"
PY3_DIR="$(dirname "$LLM_HRIC_DIR")"
PYTHON=/home/ics1/anaconda3/bin/python
ARCHIVE=/home/ics1/llm_hric_results/db_archive
LIVE_DB=/tmp/llm_hric/llm_hric.sqlite3

declare -A SPEC=(
  [v9]=five_ue_traffic_scenarios_v9_replay_w09.json
  [v10]=five_ue_traffic_scenarios_v10_gemma_options.json
)
declare -A RESULTS=(
  [v9]=/home/ics1/llm_hric_results/five-ue-traffic-v9-replay-w09
  [v10]=/home/ics1/llm_hric_results/five-ue-traffic-v10-gemma-options
)
declare -A BACKEND=([v9]=deepseek_replay [v10]=gemma)

for v in $VERSIONS; do
  [[ -n "${SPEC[$v]:-}" ]] || { echo "unknown version $v (v9 | v10)"; exit 1; }
done
for a in $ARMS; do
  [[ "$a" == llm_only || "$a" == ddpg_only ]] || { echo "unknown arm $a (llm_only | ddpg_only)"; exit 1; }
done

sudo -n true 2>/dev/null || sudo -v   # the runner restarts gNB/UEs with sudo

if pgrep -f "llm_hric.experiments.experiment_runner" >/dev/null; then
  echo "an experiment_runner is already running:"; pgrep -af "llm_hric.experiments.experiment_runner"; exit 1
fi

run_all() {
  for v in $VERSIONS; do
    for arm in $ARMS; do
      echo "== $(date '+%F %T') $v $arm: stopping the RAN stack"
      (cd "$LLM_HRIC_DIR" && ./run_e2e_rfsim.sh stop) || true
      if [[ -f "$LIVE_DB" ]]; then
        mkdir -p "$ARCHIVE"
        dest="$ARCHIVE/llm_hric-$(date +%Y%m%d-%H%M)-before-$v-${SCENARIO}-${arm}.sqlite3"
        echo "== archiving the live DB to $dest"
        for s in "" -wal -shm; do
          [[ -f "$LIVE_DB$s" ]] && mv "$LIVE_DB$s" "$dest$s"
        done
      fi
      log="${RESULTS[$v]}/train-${SCENARIO}-${arm}-seed${SEED}-$(date +%Y%m%d-%H%M).log"
      echo "== $(date '+%F %T') $v $arm: LLM_BACKEND=${BACKEND[$v]}, log $log"
      if (cd "$PY3_DIR" && PYTHONPATH="$PY3_DIR" LLM_BACKEND="${BACKEND[$v]}" "$PYTHON" -u -m llm_hric.experiments.experiment_runner \
            --spec "llm_hric/experiments/${SPEC[$v]}" --results "${RESULTS[$v]}" --manage-stack \
            --seed "$SEED" --scenario "$SCENARIO" --arm "$arm" --fail-fast > "$log" 2>&1); then
        echo "== $(date '+%F %T') $v $arm: done"
      else
        echo "== $(date '+%F %T') $v $arm: FAILED (exit $?), see $log"
      fi
    done
  done
  echo "== $(date '+%F %T') all baseline runs finished"
}

out=/home/ics1/llm_hric_results/baselines-$(date +%Y%m%d-%H%M).log
nohup bash -c "$(declare -p VERSIONS ARMS SCENARIO SEED LLM_HRIC_DIR PY3_DIR PYTHON ARCHIVE LIVE_DB SPEC RESULTS BACKEND); $(declare -f run_all); run_all" \
  > "$out" 2>&1 &
echo "pid $! — $(wc -w <<< "$VERSIONS") version(s) × $(wc -w <<< "$ARMS") arm(s), about 80 min per run"
echo "follow:  tail -f $out"
