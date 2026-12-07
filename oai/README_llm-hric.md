# LLM-hRIC Prototype

This repository provides a prototype implementation of **LLM-hRIC**, an LLM-empowered hierarchical RAN intelligent control framework for O-RAN.

The prototype is built on **OpenAirInterface (OAI)** and **FlexRIC** and demonstrates a closed-loop RAN control workflow in which:

- a large language model (LLM) interprets high-level network intents and generates control guidance;
- an A1-like interface transfers the guidance from the non-RT control layer to the near-RT control layer;
- a DDPG-based controller combines the LLM guidance with real-time RAN measurements;
- a FlexRIC RC xApp applies PRB allocation policies to the OAI gNB;
- Grafana visualizes network states, intents, policies, and control actions.

The current prototype focuses on **PRB allocation between network slices**.

Power, MCS, and handover are reserved in the schema for later controllers.

### Result showing
<video width="640" height="360" controls>
  <source src="/home/ics1/openairinterface5g/Recording 2026-07-24 170949.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

Project path:

```text
/openair2/E2AP/flexric/examples/xApp/python3/llm_hric
```

---

## Architecture and Workflow

The closed-loop control workflow is:

```text
                    High-Level Network Intent
                              │
                              ▼
                    ┌───────────────────┐
                    │   LLM-based rAPP  │
                    │      (Gemma)      │
                    └─────────┬─────────┘
                              │
                         A1 Guidance
                              │
                              ▼
                    ┌───────────────────┐
                    │  A1-like Policy   │
                    │      Server       │
                    └─────────┬─────────┘
                              │
                              ▼
RAN Measurements ──► ┌───────────────────┐
                     │   DDPG Controller │
                     │   near-RT Logic   │
                     └─────────┬─────────┘
                               │
                          PRB Policy
                               │
                               ▼
                     ┌───────────────────┐
                     │ FlexRIC RC xApp   │
                     └─────────┬─────────┘
                               │ E2
                               ▼
                     ┌───────────────────┐
                     │      OAI gNB      │
                     └─────────┬─────────┘
                               │
                         RAN Execution
                               │
                               └──────────► New Measurements
```

The main components are:

- `xapp_mac_rlc_pdcp_gtp_moni.py`  
  Collects MAC/RLC/PDCP/GTP measurements from FlexRIC and stores the network state in SQLite.

- `xapp_kpm_moni`  
  Collects standard E2SM-KPM measurements.

- `llm_guidance_service.py`  
  Reads recent RAN states and network intents and generates LLM-based control guidance.

- `a1_policy_server.py`  
  Provides an A1-like interface for publishing and retrieving policies.

- `ddpg_rc_agent.py`  
  Uses RAN state and high-level guidance to determine PRB allocation.

- `xapp_rc_slice_ctrl`  
  Applies PRB policies to the OAI gNB through FlexRIC E2SM-RC control.

- `grafana/`  
  Visualizes network measurements, active intents, A1 policies, and PRB control actions.

The control loop operates across two time scales:

```text
LLM/rAPP        : long-term intent interpretation and guidance
DDPG/near-RT   : fast RAN state-based control
```

This allows the LLM to provide high-level semantic guidance while the near-RT controller reacts to rapidly changing network conditions.

---

## First-time build

Please follow OAI turitor to build your RAN environemtn

## Running the Prototype

### Environment 
The provided launcher starts the OAI 5G Core, nearRT-RIC, gNB, five UEs, LLM-hRIC services, and Grafana.
The five-UE setup contains two network slices:

```text
Slice A: S-NSSAI 1:ffffff
  UE1
  UE2
  UE3

Slice B: S-NSSAI 1:123456
  UE4
  UE5
```


### 1. Start evaluation
#### Start the framework
```bash
cd /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3/llm_hric

sudo -v

UE_MODE=multi \
UE_COUNT=5 \
START_LLM_HRIC=1 \
START_GRAFANA=1 \
DDPG_MODE=deploy \
DDPG_ARM=llm_guided_ddpg \
DDPG_APPLY=1 \
DDPG_CONTINUE_TRAINING=0 \
DDPG_CHECKPOINT=/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/five-ue-traffic-v5-balanced-llm_guided_ddpg-seed1-1786111635876/ddpg.pt \
./run_e2e_rfsim.sh start
```

#### Start the UE traffic
```bash
cd /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3
export PYTHONPATH="$PWD"
sudo -v

/home/ics1/anaconda3/bin/python -u \
  -m llm_hric.experiments.traffic_controller \
  --duration-s 300 \
  --offered-mbps 30 \
  --result-dir "/tmp/llm_hric/traffic/manual-$(date +%Y%m%d-%H%M%S)"
```

Check the system status:

```bash
./run_e2e_rfsim.sh status
```
```bash
tail -F /tmp/llm_hric/e2e_rfsim/logs/llm_hric_ddpg.log
```


#### Submit a network intent

For example, prioritize Slice A while protecting the throughput of Slice B:

```bash
curl -X POST http://127.0.0.1:8088/a1-p/intents/slice-prb-intent \
  -H 'Content-Type: application/json' \
  -d '{
        "intent":
        "prioritize slice 0xffffff while keeping slice 0x123456 above 30 Mbps",
        "valid_for_ms":1000
      }'
```

The LLM-based rAPP converts the natural-language intent and recent RAN measurements into structured guidance.

The near-RT DDPG controller then determines the executable PRB allocation and applies it through the FlexRIC RC xApp.

A new intent can be submitted without restarting the RAN.

---

### 2. Traing a new model
```bash
cd /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3/llm_hric

sudo -v

UE_MODE=multi \
UE_COUNT=5 \
START_LLM_HRIC=1 \
START_GRAFANA=1 \
DDPG_MODE=train \
DDPG_ARM=llm_guided_ddpg \
DDPG_APPLY=1 \
DDPG_CHECKPOINT=/tmp/llm_hric/ddpg_prb_v4.pt \
./run_e2e_rfsim.sh start
```
#### Check the training log
```bash
tail -F /tmp/llm_hric/e2e_rfsim/logs/llm_hric_ddpg.log
```


### 3. Restart monitor if the GUI has problem

Grafana provides real-time visualization of the LLM-hRIC control process.

Start Grafana with:

```bash
cd /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3/llm_hric/grafana

docker compose up -d
```

Open:

```text
http://127.0.0.1:3000
```

and select:

```text
LLM-hRIC Runtime Monitor
```

The dashboard displays:

- active network intent;
- LLM-generated A1 policy;
- UE and slice throughput;
- RAN KPI measurements;
- DDPG decisions;
- applied PRB allocation;
- controller and measurement timing.

The complete runtime path can therefore be observed as:

```text
Intent
  ↓
LLM Guidance
  ↓
A1 Policy
  ↓
DDPG Decision
  ↓
RC PRB Action
  ↓
RAN KPI Change
```

---

## Experiment

The prototype includes a five-UE network slicing experiment for evaluating hierarchical LLM/RL control.

Four control schemes can be compared:

| Method | Description |
|---|---|
| `static_equal` | Fixed equal PRB allocation |
| `llm_only` | PRB allocation directly guided by the LLM |
| `ddpg_only` | DDPG control without LLM guidance |
| `llm_guided_ddpg` | DDPG control initialized and constrained by LLM guidance |

The main comparison investigates whether high-level LLM guidance can improve the learning and adaptation of the near-RT RL controller while maintaining network performance and SLA requirements.

### Traffic scenarios

The prototype also supports multiple traffic conditions:

| Scenario | Description |
|---|---|
| `balanced` | Similar traffic demand across the two slices |
| `slice_a_heavy` | Higher and dynamically changing demand in Slice A |
| `slice_b_heavy` | Higher and dynamically changing demand in Slice B |

The traffic conditions change independently of the RIC control loop, allowing the controller to be evaluated under varying RAN loads.

---

### Run an experiment

For example, the v5 experiment configuration can be executed with:

```bash
cd /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3

export PYTHONPATH="$PWD"
export RESULTS=/tmp/llm_hric/experiments/five-ue-traffic-v5

mkdir -p "$RESULTS"
sudo -v

START_GRAFANA=1 \
/home/ics1/anaconda3/bin/python -u \
  -m llm_hric.experiments.experiment_runner \
  --spec llm_hric/experiments/five_ue_traffic_scenarios_v5.json \
  --results "$RESULTS" \
  --manage-stack \
  --seed 1 \
  --resume \
  --fail-fast
```

A specific traffic scenario and controller can also be selected:

```bash
START_GRAFANA=1 \
/home/ics1/anaconda3/bin/python -u \
  -m llm_hric.experiments.experiment_runner \
  --spec llm_hric/experiments/five_ue_traffic_scenarios_v5.json \
  --results "$RESULTS" \
  --manage-stack \
  --seed 1 \
  --scenario balanced \
  --arm llm_guided_ddpg \
  --fail-fast
```

After the experiment, generate the results with:

```bash
/home/ics1/anaconda3/bin/python \
  -m llm_hric.experiments.analyze_results \
  --results "$RESULTS" \
  --output "$RESULTS/analysis"
```

The analysis includes metrics such as:

- slice and UE throughput;
- SLA satisfaction;
- PRB allocation;
- RL reward;
- controller timing;
- RC control latency;
- policy trajectories;
- performance under different traffic scenarios.

This experiment demonstrates the complete closed-loop workflow:

```text
OAI/FlexRIC RAN
      ↓
RAN Measurements
      ↓
LLM Intent Interpretation
      ↓
A1 Guidance
      ↓
DDPG near-RT Control
      ↓
E2SM-RC PRB Allocation
      ↓
RAN Performance
```

---

## Reference

If you use this prototype, please cite the original LLM-hRIC paper:

> L. Bao, S. Yun, J. Lee, and T. Q. S. Quek,  
> “LLM-hRIC: LLM-empowered Hierarchical RAN Intelligent Control for O-RAN,”  
> *IEEE Communications Magazine*, 2026.  
> DOI: `10.1109/MCOM.001.2500315`  
> arXiv: `2504.18062`

### Observation-to-control timestamps

With `control.measure_timing=true`, the controller records
`observation_read_done_ns` immediately after `fetch_guidance_and_state()` returns,
followed by `observation_read_done_wall_ns`. These represent the controller's
completed database read, not the monitor callback arrival or the summary window.

Each subsequent control attempt is appended as one JSON line to
`/tmp/llm_hric/e2e_rfsim/logs/ddpg_observation_timing.log`. Override the path with
`control.observation_timing_log`. The file rotates at 20 MiB with three backups.
The entry includes `control_id`, both observation timestamps, `state_ts_ms`,
`t0` through `t5`, and the control outcome. Skipped ticks do not produce entries.
The observation fields are also retained in database traces and timing CSV exports.

```bash
tail -F /tmp/llm_hric/e2e_rfsim/logs/ddpg_observation_timing.log
```

For successful controls on the same host, compute observation-read-to-gNB-update
latency as `(t4_ns - observation_read_done_ns) / 1e6` milliseconds. T4 marks
successful installation of the gNB policy, not its first radio transmission.
Do not subtract monotonic timestamps across different hosts. Restart the
controller process to load this instrumentation; historical records do not
contain the new fields. Logging happens after the actuator response.

### Live per-stage events

With `control.measure_timing=true`, `control.stage_timing_log` defaults to
`/tmp/llm_hric/e2e_rfsim/logs/ddpg_stage_events.log`. Each stage writes and flushes
one JSON line immediately, without waiting for the control request to finish.
The file rotates at 20 MiB with three backups. Restart the controller to load
the new instrumentation; no RAN restart is required.

```bash
tail -F /tmp/llm_hric/e2e_rfsim/logs/ddpg_stage_events.log
```

Events cover `observation_read_start/done`, `effect_windows_start/done`,
`reward_replay_start/done` (when a transition is ready), `decision_start/done`,
`policy_file_write_start/done`, `actuator_request_start/done`,
`action_db_write_start/done`, and `control_done`. Skipped ticks emit
`control_skipped` with a reason. Each tick has one `control_id`, shared with its
completed timing trace, plus `run_id`, `phase`, `arm`, `mono_ns` and `wall_ns`.
Event names directly label matching timing points: `decision_start(T0)`,
`decision_done(T1)` and `actuator_request_done(T5)`. For T5 the outer timestamp
is the actual socket receipt timestamp. If T5 is unavailable, the response
event keeps its original name. Other stages retain their names because they
do not correspond to T0--T5. T2/T3/T4 occur in the actuator/gNB, not at Python
stage boundaries; Python request start must not be mislabeled as T2.
Subtract adjacent `mono_ns` values within one process and divide by 1e6 for ms.
An unmatched start event identifies the last entered stage, not necessarily a
crash. Immediate file logging adds some overhead to the measured control path.

`actuator_request_done` contains the returned timestamps; it is not a live gNB
event. To see T4 at the gNB as it happens, use a second terminal:

```bash
tail -F /tmp/llm_hric/e2e_rfsim/logs/gnb.log | grep --line-buffered '\[CTRL-TS\]'
```

BibTeX:

```bibtex
@article{bao2026llmhric,
  author  = {Lingyan Bao and Sinwoong Yun and Jemin Lee and Tony Q. S. Quek},
  title   = {{LLM-hRIC}: {LLM}-empowered Hierarchical {RAN} Intelligent Control for {O-RAN}},
  journal = {IEEE Communications Magazine},
  year    = {2026},
  doi     = {10.1109/MCOM.001.2500315}
}
```
