#!/usr/bin/env bash
# Host-side helper for the LLM-hRIC Docker deployment. Run `./llm-hric.sh help`.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="${LLM_HRIC_IMAGE:-$(grep -s '^LLM_HRIC_IMAGE=' .env | cut -d= -f2- || true)}"
IMAGE="${IMAGE:-llm-hric:1.0}"

usage() {
  cat <<EOF
./llm-hric.sh <command>

Host side
  build                 build the image from this repository (~1 h the first time)
  load <image.tar.gz>   load a prebuilt image tarball (docker load)
  up [--monitor]        start the 5GC containers and the LLM-hRIC container (+ Grafana on :3000)
  down                  stop the stack and remove the containers (results/ and volumes are kept)
  shell                 bash inside the LLM-hRIC container

Inside the LLM-hRIC container (same as 'llm-hric <command>' there)
  model                 download the Gemma rApp model once (needs HF_TOKEN in .env)
  check                 GPU / model / weights / 5GC check
  demo [options]        live closed loop with the trained weights and balanced traffic
  intent {1|2|"text"}   switch the intent of a running demo
  eval [options]        test a frozen checkpoint with the training protocol (~15 min)
  train [options]       train a new model (~80 min per run)
  summary [RUN_DIR]     summary of the newest (or given) eval/train run in results/
  status | logs | stop
EOF
}

host_checks() {
  command -v docker >/dev/null || { echo "docker is not installed" >&2; exit 1; }
  docker compose version >/dev/null 2>&1 || { echo "the docker compose plugin is required" >&2; exit 1; }
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: ./llm-hric.sh build (or ./llm-hric.sh load <image.tar.gz>)" >&2; exit 1; }
  [[ -e /proc/net/sctp ]] || lsmod 2>/dev/null | grep -q '^sctp' \
    || echo "note: SCTP kernel module not loaded; if the gNB cannot reach the AMF run: sudo modprobe sctp" >&2
  [[ -f .env ]] || { cp .env.example .env; echo "created .env from .env.example (set HF_TOKEN there)"; }
  mkdir -p results
}

in_container() {
  local tty=()
  [[ -t 0 && -t 1 ]] && tty=(-it) || tty=(-T)
  local rc=0
  docker compose exec "${tty[@]}" llm-hric llm-hric "$@" || rc=$?
  # the container runs as root: hand ./results back to the host user
  docker compose exec -T llm-hric chown -R "$(id -u):$(id -g)" /results >/dev/null 2>&1 || true
  return $rc
}

case "${1:-help}" in
  build) shift; docker build -t "$IMAGE" "$@" . ;;
  load) shift; [[ $# -eq 1 ]] || { usage; exit 2; }; docker load -i "$1" ;;
  up) shift
    host_checks
    if [[ "${1:-}" == "--monitor" ]]; then docker compose --profile monitor up -d; else docker compose up -d; fi
    echo "stack containers are up. Next: ./llm-hric.sh model (first time), then ./llm-hric.sh demo" ;;
  down) docker compose exec -T llm-hric llm-hric stop >/dev/null 2>&1 || true
        docker compose --profile monitor down ;;
  shell) docker compose exec llm-hric bash ;;
  model|check|demo|intent|eval|train|summary|status|logs|stop) in_container "$@" ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
