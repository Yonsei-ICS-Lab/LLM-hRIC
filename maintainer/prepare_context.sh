#!/usr/bin/env bash
# Maintainer tool: refresh the repository from the LLM-hRIC testbed host.
#
#   OAI_SRC=<testbed OAI tree> WEIGHT_RUN=<training run dir> maintainer/prepare_context.sh
#
# Rewrites, at the repository root:
#   oai/                      OAI + FlexRIC + llm_hric source (no build trees, logs, results, GUI)
#   weights/<name>/ddpg.pt    trained TD3 weights without the replay buffer
#   core/                     OAI 5GC configuration used by docker-compose.yml
#   grafana/                  runtime monitor provisioning
# The testbed source tree is only read; nothing in it is modified.
set -euo pipefail

TOOLS="$(cd "$(dirname "$0")" && pwd)"
HERE="$(dirname "$TOOLS")"
OAI_SRC="${OAI_SRC:-/home/ics1/openairinterface5g}"
HOST_PYTHON="${HOST_PYTHON:-/home/ics1/anaconda3/bin/python}"
WEIGHT_NAME="${WEIGHT_NAME:-v10-gemma-options-llm_guided_ddpg-seed1}"
WEIGHT_RUN="${WEIGHT_RUN:-$HOME/llm_hric_results/five-ue-traffic-v10-gemma-options/balanced/five-ue-traffic-v10-gemma-options-balanced-llm_guided_ddpg-seed1-1793619938421}"
LLM_REL="openair2/E2AP/flexric/examples/xApp/python3/llm_hric"

[[ -d "$OAI_SRC/$LLM_REL" ]] || { echo "OAI source not found: $OAI_SRC" >&2; exit 1; }
[[ -f "$WEIGHT_RUN/ddpg.pt" ]] || { echo "checkpoint not found: $WEIGHT_RUN/ddpg.pt" >&2; exit 1; }

echo "[1/5] copying source tree from $OAI_SRC"
mkdir -p "$HERE/oai"
# configure/build outputs of the bundled SWIG source (git-ignored by SWIG itself)
SWIG_IGNORED="$(mktemp)"; trap 'rm -f "$SWIG_IGNORED"' EXIT
if git -C "$OAI_SRC/openair2/E2AP/flexric/swig" rev-parse >/dev/null 2>&1; then
  git -C "$OAI_SRC/openair2/E2AP/flexric/swig" ls-files --others --ignored --exclude-standard --directory \
    | sed 's|^|/openair2/E2AP/flexric/swig/|' > "$SWIG_IGNORED"
fi
rsync -a --delete --delete-excluded \
  --exclude '/cmake_targets/ran_build/' \
  --exclude '/cmake_targets/log/' \
  --exclude '/openair2/E2AP/flexric/build/' \
  --exclude '/openair2/E2AP/flexric/log.txt' \
  --exclude '/openair2/E2AP/flexric/compile_commands.json' \
  --exclude '/openair2/E2AP/flexric/swig/swig' \
  --exclude '/openair2/E2AP/flexric/swig/Source/eswig' \
  --exclude '/semantic_obj_dec_oai/' \
  --exclude '/doc/llm_hric_slicing_demo_paper/' \
  --exclude "/$LLM_REL/web/" \
  --exclude '*.mp4' \
  --exclude '*.o' \
  --exclude '*.pt' \
  --exclude '*.sqlite3*' \
  --exclude '*.jsonl' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.git/' \
  --exclude '.git' \
  --exclude-from "$SWIG_IGNORED" \
  "$OAI_SRC/" "$HERE/oai/"
# FlexRIC's .gitignore ignores *.py; let git see new Python files of the xApps and llm_hric
printf '# added by maintainer/prepare_context.sh: FlexRIC ignores *.py, the LLM-hRIC code is Python\n!*.py\n' \
  > "$HERE/oai/openair2/E2AP/flexric/examples/xApp/python3/.gitignore"

echo "[2/5] writing container config.yaml (secrets removed, container paths)"
"$HOST_PYTHON" "$TOOLS/sanitize_config.py" \
  "$OAI_SRC/$LLM_REL/config.yaml" "$HERE/oai/$LLM_REL/config.yaml"

echo "[3/5] exporting trained weights: $WEIGHT_NAME"
"$HOST_PYTHON" "$TOOLS/export_weights.py" \
  --run "$WEIGHT_RUN" \
  --calibration "$(dirname "$WEIGHT_RUN")/seed-1-calibration-profile.json" \
  --output "$HERE/weights/$WEIGHT_NAME"

echo "[4/5] copying 5GC and Grafana configuration"
mkdir -p "$HERE/core" "$HERE/grafana"
for f in oai_db.sql mini_nonrf_config.yaml mysql-healthcheck.sh; do
  install -m 0644 "$OAI_SRC/ci-scripts/yaml_files/5g_rfsimulator/$f" "$HERE/core/$f"
done
chmod 0755 "$HERE/core/mysql-healthcheck.sh"
rsync -a --delete --exclude docker-compose.yml "$OAI_SRC/$LLM_REL/grafana/" "$HERE/grafana/"

echo "[5/5] scanning for secrets"
if grep -rIlE 'sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}' "$HERE/oai" "$HERE/weights" "$HERE/core" "$HERE/grafana" 2>/dev/null; then
  echo "refusing: the files above contain what looks like an API key or token" >&2
  exit 1
fi
echo "ready: oai/ $(du -sh "$HERE/oai" | cut -f1), weights/ $(du -sh "$HERE/weights" | cut -f1)"
