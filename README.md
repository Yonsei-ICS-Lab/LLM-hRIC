# LLM-hRIC on OAI — Docker deployment

This repository runs the LLM-hRIC intent-driven slicing testbed on any Linux machine with an NVIDIA GPU:

- an OAI 5G core (MySQL, AMF, SMF, UPF, ext-dn);
- an OAI gNB with the E2 agent and five nrUEs over the RFsimulator, in two slices (UE1–3 on slice 1:ffffff, UE4–5 on slice 1:123456);
- a FlexRIC near-RT RIC with the monitoring, KPM and RC (PRB-quota) xApps;
- the LLM rApp (Gemma 4 E2B, 4-bit) behind an A1-like policy server;
- the TD3-style near-RT controller with its asynchronous learner.

The repository contains the full source (OAI + FlexRIC + LLM-hRIC, under `oai/`), the Docker build, and one trained controller weight (`weights/`). With it you can run the live closed loop, re-test the weight with the training protocol, and train new models. It contains no training data, run databases or analysis outputs.

## Requirements

| Item | Requirement |
|---|---|
| OS / CPU | Linux x86_64. CPU with AVX2 (Intel Haswell / AMD Zen or newer). 8+ cores recommended: five RFsim UEs plus the gNB are CPU-heavy. |
| Memory / disk | 16 GB RAM (32 GB recommended). About 45 GB free disk: ~8 GB image plus ~15 GB build cache, ~10 GB Gemma model, 5GC images. |
| GPU | NVIDIA GPU with ≥ 8 GB memory. Driver supporting CUDA 12.6 (R560 or newer recommended). |
| Software | Docker Engine 24+ with the `docker compose` plugin, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). |
| Network | Internet for the image build (Ubuntu, PyTorch and OAI dependencies) and on first start: Docker Hub images (OAI 5GC, MySQL, Grafana), the Gemma download, and the Grafana SQLite plugin. |
| Model | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) (Apache-2.0) is downloaded from Hugging Face on first start; no account or token is needed. |

The stack uses the same container names and subnets as the OAI RFsim tutorial: `rfsim5g-*`, `192.168.71.128/26` and `192.168.72.128/26`. Stop any other OAI RFsim deployment on the machine first.

To check that Docker can reach the GPU:

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

## Quick start

```bash
git clone https://github.com/Yonsei-ICS-Lab/LLM-hRIC.git
cd LLM-hRIC
./llm-hric.sh quickstart
```

`quickstart` runs every step and stops with an explanation at the first missing prerequisite:
1. checks Docker, GPU access from Docker (NVIDIA Container Toolkit), the SCTP kernel module (loaded with `sudo modprobe sctp` if needed), and other OAI RFsim deployments that would clash;
2. builds the image `llm-hric:1.0` if it is not there (about 1 h on 8 cores, once);
3. starts the 5G core, the LLM-hRIC container and Grafana (`--no-monitor` to skip Grafana);
4. downloads the Gemma rApp model into a Docker volume if it is not there (~10 GB, once);
5. runs `check`;
6. starts the demo: the live closed loop with the trained weights, balanced traffic and Intent 1.

Run it again at any time; finished steps are skipped. Options other than `--no-monitor` are passed to `demo`. Then:

```bash
./llm-hric.sh intent 2      # switch to "prioritize slice 1:123456"
./llm-hric.sh logs          # controller and rApp logs; Grafana: http://localhost:3000
./llm-hric.sh eval --shipped-calibration    # reproduce the paper's evaluation (~15 min)
./llm-hric.sh stop          # stop the demo
./llm-hric.sh down          # stop everything (the model volume and results/ are kept)
```

The same, step by step:

```bash
./llm-hric.sh build         # build the image (once)
./llm-hric.sh up --monitor  # start the 5G core, the LLM-hRIC container and Grafana
./llm-hric.sh model         # download the Gemma rApp model (once)
./llm-hric.sh check
./llm-hric.sh demo
```

`.env` (created from `.env.example`) holds optional settings: `HF_TOKEN` (not needed; the model is public), `LLM_BACKEND`, `DEEPSEEK_API_KEY`, the image tag and the Grafana port.

`./llm-hric.sh shell` opens a shell in the container. There, the same commands are available as `llm-hric <command>`.

If someone gives you a prebuilt image tarball (made with `maintainer/export_bundle.sh`), load it first with `./llm-hric.sh load llm-hric-image-1.0.tar.gz`; `quickstart` then skips the build.

## Commands

| Command | What it does | Duration |
|---|---|---|
| `demo [--checkpoint P] [--arm A] [--duration-s S] [--no-traffic]` | Restarts the stack (5GC, RIC, gNB, 5 UEs, rApp, controller) and runs the controller in deploy mode: no learning, weights unchanged. Applies balanced traffic and Intent 1 of the training protocol. | until `stop` |
| `intent {1\|2\|"text"}` | Switches the intent of a running demo. `1` and `2` are the two calibrated training intents; any other text is sent to the rApp as is. | seconds |
| `eval [--checkpoint P] [--seed N] [--shipped-calibration]` | Tests a frozen checkpoint with the training protocol, then prints intent satisfaction, throughput and Slice-A PRB share per intent. Steps: fresh stack, 100 s calibration on this machine, 180 s with each intent. With `--shipped-calibration`, the intents and SLA floors come from the calibration of the training machine instead (results in `results/eval-shipped-calibration/`). | ~15 min |
| `train [--seed N] [--arm A] [--scenario S]` | Trains a new model with the v10 protocol: calibration, LLM-guided warm-up, progress-scheduled hand-over to TD3, and evaluation. The new weights are written to `results/train/<scenario>/<run>/ddpg.pt`. | ~80 min |
| `summary [RUN_DIR]` | Summary of the newest (or given) run under `results/`. | — |
| `check`, `status`, `logs`, `stop` | Health check, process status, recent logs, stop the RAN/RIC processes. | — |

Arms:
- `llm_guided_ddpg` — LLM-guided TD3 (default);
- `ddpg_only` — TD3 without LLM guidance;
- `llm_only` — the LLM range midpoint is executed directly.

Traffic scenarios: `balanced` (default), `slice_a_heavy`, `slice_b_heavy`.

To use a model you trained:

```bash
./llm-hric.sh eval --checkpoint /results/train/balanced/<run>/ddpg.pt
./llm-hric.sh demo --checkpoint /results/train/balanced/<run>/ddpg.pt
```

Paths given to `--checkpoint` are container paths. The host folder `./results` appears as `/results` inside the container.

## Shipped weights

`/opt/llm-hric/weights/v10-gemma-options-llm_guided_ddpg-seed1/`:

| File | Content |
|---|---|
| `ddpg.pt` | Final TD3 checkpoint of the v10 campaign: balanced scenario, LLM-guided arm, seed 1, 42,702 learner updates, maximum execution weight 0.9. It holds the actor, twin critics, target networks, optimizer state and state/reward normalizers. The 42,705-transition replay buffer is removed. |
| `effective_config.json` | Configuration the weights were trained with. Deploy mode reads `max_ddpg_weight` from it. |
| `calibration-profile.json` | Calibration of the training machine (cell capacity 127.3 Mbps). It sets the protected-slice floors in the demo intents: 20 Mbps for Intent 1, 25 Mbps for Intent 2. |
| `WEIGHT_INFO.json` | Source run, counters, and SHA-256 of `ddpg.pt`. |

The weights were trained with the Gemma rApp and the option-selection prompt (`prompt_version: options`), on the balanced traffic of the v10 protocol. Use the same backend and traffic when you deploy them. The `deepseek` backend (`LLM_BACKEND=deepseek` and `DEEPSEEK_API_KEY` in `.env`) uses a different prompt and needs its own trained model.

RFsim throughput depends on the CPU. On a different machine the cell capacity, and therefore a fair protected-slice floor, differs from the training machine.
- `eval` and `train` calibrate on the current machine, as the training protocol does. The protected-slice floor is derived from the measured capacity, so a faster machine gets higher floors. The shipped weights keep the 67/33 PRB split they learned and do not raise it for a higher floor. Intent satisfaction can therefore be lower than in the paper even though the controller behaves the same.
- `eval --shipped-calibration` uses the training machine's floors (20/25 Mbps). This is the setting to compare with the paper's numbers.
- `demo` uses the shipped floors. If they are unreachable on your machine, use `eval`, or send your own intent text with `intent`.

## Where things are

| Location | Content |
|---|---|
| `./results` (host) = `/results` (container) | `eval/`, `eval-shipped-calibration/` and `train/` runs. Each run has `manifest.json`, `ddpg.pt` (train), its SQLite database, and logs. |
| volume `llm-hric-runtime` = `/tmp/llm_hric` | Live database, logs (`e2e_rfsim/logs/`), and the actuator socket. Grafana reads the database from here. |
| volume `hf-cache` = `/root/.cache/huggingface` | Gemma model, pinned to revision `70af34e2`. |
| `/oai` (container) | OAI + FlexRIC source and build. The LLM-hRIC code is in `/oai/openair2/E2AP/flexric/examples/xApp/python3/llm_hric`. |

## How the containers fit together

```text
 rfsim5g-mysql / -oai-amf / -oai-smf / -oai-upf   192.168.71.131-134   (5GC, public net)
 rfsim5g-oai-ext-dn                                192.168.72.135       (iperf3 traffic source)
 llm-hric (privileged)                             192.168.71.140
   ├─ nr-softmodem (gNB, E2 agent) ── N2/N3 ──► AMF / UPF
   ├─ nr-uesoftmodem ×5 in network namespaces ue1..ue5 (RFsim)
   ├─ FlexRIC nearRT-RIC + xApps (MAC/RLC/PDCP/GTP monitor, KPM, RC PRB quota)
   ├─ A1-like policy server, LLM rApp (Gemma, GPU), TD3 controller + learner
   └─ /var/run/docker.sock: restarts the 5GC containers per run and drives iperf3 in ext-dn
 llm-hric-grafana (optional)                       :3000
```

The LLM-hRIC container is privileged. It needs this to create UE network namespaces, TUN devices and iptables rules. It also mounts the Docker socket to restart the 5GC containers and run the traffic generator in `ext-dn`. Run it only on a testbed machine.

## Troubleshooting

- **`could not select device driver "nvidia"`** — the NVIDIA Container Toolkit is missing or Docker was not restarted after installing it. After installing, run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
- **`nvidia-smi` fails with "Driver/library version mismatch"** — the host driver was updated without a reboot. Reboot the host.
- **gNB does not connect to the AMF** — load SCTP on the host: `sudo modprobe sctp`.
- **`network ... was found but has incorrect label`** — an earlier OAI deployment left networks with the same name. Remove them with `docker network rm rfsim5g-oai-public-net rfsim5g-oai-traffic-net` (only while nothing uses them).
- **A UE does not attach / the runner preflight reports `ueN has no oaitun_ue1`** — run `./llm-hric.sh stop`, then start again. RFsim attach can fail occasionally under CPU load. Fewer background processes and more cores help.
- Logs: `./llm-hric.sh logs`. Full logs are in `/tmp/llm_hric/e2e_rfsim/logs/` inside the container.

## Repository layout

| Path | Content |
|---|---|
| `Dockerfile` | Two-stage build: OAI gNB/nrUE with the E2 agent and FlexRIC (build stage), then the runtime with the Python environment (PyTorch 2.11.0 CUDA 12.6, Transformers, bitsandbytes). |
| `docker-compose.yml`, `core/` | OAI 5GC (MySQL, AMF, SMF, UPF, ext-dn) and the LLM-hRIC container. |
| `llm-hric.sh` | Host-side helper (`build`, `up`, `down`, and the container commands). |
| `container/` | Container entrypoint, the `llm-hric` CLI, the Gemma downloader, and the build-time patches. |
| `oai/` | OAI + FlexRIC source used by the build. The LLM-hRIC code is in `oai/openair2/E2AP/flexric/examples/xApp/python3/llm_hric/`; the v10 training protocol is `experiments/five_ue_traffic_scenarios_v10_gemma_options.json` there. |
| `weights/` | The shipped trained weights (see above). |
| `grafana/` | Provisioning of the optional runtime monitor. |
| `maintainer/` | Tools that refresh `oai/`, `weights/`, `core/` and `grafana/` from the testbed host, and write offline image bundles. |

## Development

Change the code under `oai/` (for example the controller, prompts or reward in `llm_hric/`), then rebuild with `./llm-hric.sh build` and restart with `./llm-hric.sh down && ./llm-hric.sh up`. Changes outside the OAI/FlexRIC C code only rebuild the last image layers.

The OAI and FlexRIC trees carry their own `.gitignore` files, which ignore patterns such as `build*` and `*.py`. All files the build needs are tracked, and Python files under `examples/xApp/python3/` are re-included. If you add a file elsewhere and `git status` does not show it, add it with `git add -f`.

Build arguments (`./llm-hric.sh build --build-arg NAME=value`):
- `OAI_MARCH` (default `haswell`): CPU baseline of the gNB/UE binaries.
- `TORCH_CUDA` (default `cu126`): CUDA build of PyTorch 2.11.0.
- `BUILD_JOBS` (default 8).

Build-time adaptations:
- **CPU baseline:** the image pins the instruction set instead of `-march=native`.
- **Launcher, Python:** `run_e2e_rfsim.sh` takes its Python interpreter from the environment.
- **Launcher, 5GC:** with `CORE_MODE=external`, the launcher manages the 5GC containers by name.

These are applied to the copy inside the image (`container/patch_sources.py`), not to `oai/`. Every replacement must match exactly once, so the build fails rather than silently diverging if the source changes. Control logic, prompts, reward, traffic and TD3 settings are unchanged.

### Maintainers

`maintainer/prepare_context.sh` refreshes the repository from the testbed host (`OAI_SRC`, `WEIGHT_RUN`). It only reads the testbed tree. It leaves out build trees, logs, experiment results and the web GUI, and it removes every API key from `config.yaml`. `maintainer/export_bundle.sh 1.0` writes `dist/llm-hric-1.0/`: the image tarball plus the files needed to run it on a machine without this repository.

## Reference

L. Bao, S. Yun, J. Lee, and T. Q. S. Quek, "LLM-hRIC: LLM-empowered Hierarchical RAN Intelligent Control for O-RAN," *IEEE Communications Magazine*, vol. 64, no. 10, pp. 90–96, 2026. DOI: 10.1109/MCOM.001.2500315.
