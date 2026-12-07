#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE="$(dirname -- "$HERE")"
export PYTHONPATH="$(dirname -- "$PACKAGE")${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${LLM_HRIC_PYTHON:-/home/ics1/anaconda3/bin/python}"
CHECKPOINT="${DDPG_CHECKPOINT:-/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/five-ue-traffic-v5-balanced-llm_guided_ddpg-seed1-1786111635876/ddpg.pt}"
OUTPUT="${1:-/home/ics1/llm_hric_results/dynamic-eval-$(date +%Y%m%d-%H%M%S)}"
[[ -f "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ ! -e "$OUTPUT" ]] || { echo "Output already exists: $OUTPUT" >&2; exit 1; }
sudo -v
mkdir -p "$OUTPUT/previous"
sha256sum "$CHECKPOINT" > "$OUTPUT/checkpoint.sha256"

# Stop writers before moving the database together with its WAL/SHM files.
bash "$PACKAGE/run_e2e_rfsim.sh" cleanup
for suffix in "" -wal -shm; do
    file="/tmp/llm_hric/llm_hric.sqlite3${suffix}"
    if [[ -e "$file" ]]; then mv -- "$file" "$OUTPUT/previous/"; fi
done
if [[ -d /tmp/llm_hric/e2e_rfsim/logs ]]; then
    cp -a /tmp/llm_hric/e2e_rfsim/logs "$OUTPUT/previous/"
fi

# A finite, fresh-stack run avoids inheriting the old RIC's exhausted 16-bit IDs.
# Do not leave a controller issuing requests indefinitely after this experiment.
trap 'bash "$PACKAGE/run_e2e_rfsim.sh" stop' EXIT
"$PYTHON" -u -m llm_hric.experiments.experiment_runner \
    --spec "$HERE/five_ue_traffic_scenarios_v5.json" \
    --results "$OUTPUT" --arm llm_guided_ddpg --seed 1 \
    --scenario slice_a_heavy --eval-checkpoint "$CHECKPOINT" \
    --manage-stack --fail-fast 2>&1 | tee "$OUTPUT/experiment.log"
