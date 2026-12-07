#!/usr/bin/env bash
# Host-side helper for the LLM-hRIC Docker deployment. Run `./llm-hric.sh help`.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="${LLM_HRIC_IMAGE:-$(grep -s '^LLM_HRIC_IMAGE=' .env | cut -d= -f2- || true)}"
IMAGE="${IMAGE:-llm-hric:1.0}"

usage() {
  cat <<EOF
./llm-hric.sh <command>

One command
  quickstart [--no-monitor] [demo options]
                        check the host, build the image if missing, start the stack, download Gemma
                        if missing, run the check and start the demo

Host side
  build                 build the image from this repository (~1 h the first time)
  load <image.tar.gz>   load a prebuilt image tarball (docker load)
  up [--monitor]        start the 5GC containers and the LLM-hRIC container (+ Grafana on :3000)
  down                  stop the stack and remove the containers (results/ and volumes are kept)
  shell                 bash inside the LLM-hRIC container

Inside the LLM-hRIC container (same as 'llm-hric <command>' there)
  model                 download the Gemma rApp model once (~10 GB)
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
  [[ -f .env ]] || { cp .env.example .env; echo "created .env from .env.example"; }
  mkdir -p results
}

env_value() {  # value of KEY from the environment, else from .env
  local v="${!1:-}"
  [[ -n "$v" ]] || v="$(grep -s "^$1=" .env | tail -1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//' || true)"
  printf '%s' "$v"
}

qs_step() { echo; echo "==> $*"; }
qs_fail() { echo; echo "quickstart stopped: $*" >&2; exit 1; }

quickstart() {
  local monitor=1 demo_args=()
  while (( $# )); do
    case "$1" in
      --no-monitor) monitor=0; shift ;;
      *) demo_args+=("$1"); shift ;;
    esac
  done

  qs_step "1/6 host prerequisites"
  command -v docker >/dev/null || qs_fail "Docker is not installed (https://docs.docker.com/engine/install/)"
  docker info >/dev/null 2>&1 || qs_fail "cannot talk to the Docker daemon (is it running, and is $(id -un) in the docker group?)"
  docker compose version >/dev/null 2>&1 || qs_fail "the docker compose plugin is required"
  [[ -f .env ]] || { cp .env.example .env; echo "created .env from .env.example"; }
  local backend; backend="$(env_value LLM_BACKEND)"; backend="${backend:-gemma}"
  if [[ "$backend" == gemma ]]; then
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 \
      || qs_fail "no working NVIDIA driver on the host (nvidia-smi fails; after a driver update, reboot)"
    docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L >/dev/null 2>&1 \
      || qs_fail "Docker cannot use the GPU. Install the NVIDIA Container Toolkit, then run:
  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
Check with: docker run --rm --gpus all ubuntu:22.04 nvidia-smi"
    echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    # the model is public; an optional HF_TOKEN only raises rate limits, but a wrong one breaks the download
    local token; token="$(env_value HF_TOKEN)"
    if [[ -n "$token" ]] && command -v curl >/dev/null \
       && [[ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $token" https://huggingface.co/api/whoami-v2 || true)" == 401 ]]; then
      qs_fail "HF_TOKEN in .env is not a valid Hugging Face token (leave it empty: the model is public)"
    fi
  else
    echo "LLM_BACKEND=$backend: GPU and Gemma are not needed"
    [[ "$backend" != deepseek || -n "$(env_value DEEPSEEK_API_KEY)" ]] || qs_fail "LLM_BACKEND=deepseek needs DEEPSEEK_API_KEY in .env"
  fi
  if [[ ! -e /proc/net/sctp ]] && ! lsmod 2>/dev/null | grep -q '^sctp'; then
    echo "loading the SCTP kernel module (gNB <-> AMF) ..."
    sudo modprobe sctp || qs_fail "SCTP is not available; run: sudo modprobe sctp"
  fi
  local foreign
  foreign="$(docker ps -a --filter name=rfsim5g- --format '{{.Names}} {{.Label "com.docker.compose.project"}}' | awk '$2 != "llm-hric" {print $1}')"
  [[ -z "$foreign" ]] || qs_fail "another OAI RFsim deployment uses the same container names and subnets:
$foreign
Stop and remove it first (docker compose down in its directory)"

  qs_step "2/6 image $IMAGE"
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "image present"
  else
    echo "building from source (about 1 h on 8 cores, once) ..."
    docker build -t "$IMAGE" . || qs_fail "image build failed (see the output above)"
  fi

  qs_step "3/6 start the 5GC and the LLM-hRIC container"
  mkdir -p results
  if (( monitor )); then docker compose --profile monitor up -d; else docker compose up -d; fi
  local i
  for i in $(seq 60); do
    [[ "$(docker inspect -f '{{.State.Running}}' llm-hric 2>/dev/null)" == true ]] && break
    sleep 2
  done
  [[ "$(docker inspect -f '{{.State.Running}}' llm-hric 2>/dev/null)" == true ]] || qs_fail "the llm-hric container did not start (docker compose logs llm-hric)"

  if [[ "$backend" == gemma ]]; then
    qs_step "4/6 Gemma rApp model"
    if ! docker compose exec -T llm-hric /opt/venv/bin/python /opt/llm-hric/download_gemma.py --check; then
      echo "downloading (~10 GB, once) ..."
      in_container model || qs_fail "model download failed"
    fi
  else
    qs_step "4/6 Gemma rApp model: skipped (LLM_BACKEND=$backend)"
  fi

  qs_step "5/6 check"
  in_container check || qs_fail "check found problems (see above)"

  qs_step "6/6 demo"
  in_container demo "${demo_args[@]}" || qs_fail "demo did not start (./llm-hric.sh logs)"
  echo
  echo "LLM-hRIC is running."
  echo "  ./llm-hric.sh intent 2     switch to the second intent"
  echo "  ./llm-hric.sh logs         controller and rApp logs"
  (( monitor )) && echo "  http://localhost:$(env_value GRAFANA_PORT | grep . || echo 3000)    Grafana runtime monitor"
  echo "  ./llm-hric.sh stop         stop the demo;  ./llm-hric.sh down   stop everything"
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
  quickstart) shift; quickstart "$@" ;;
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
