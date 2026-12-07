# T0-T5 control timing

## Loaded-Actor UDP retest

The RIC ACK forwarder now deep-copies `control_outcome`; restart nearRT-RIC and
its clients before measuring. A compiled handler regression test covers the
previous outcome-loss bug and independent payload ownership.

Run this in a local terminal (not as root), with the Anaconda base environment:

```bash
export PYTHONPATH=/home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3
sudo -v
/home/ics1/anaconda3/bin/python -m llm_hric.experiments.collect_control_timing \
  --calibration-profile /absolute/path/to/current-load-calibration-profile.json \
  --intent-key intent_1 \
  --output "/home/ics1/llm_hric_results/timing-$(date +%Y%m%d-%H%M%S)"
```

This explicitly loads the retained balanced v5 checkpoint (Actor 256), backs
up the prior database/logs, restarts the stack, waits for new guidance/KPM and
five mapped UEs, then sends 30 Mbps/UE downlink UDP. After at least 30 seconds
of stabilization it measures until at least 50 valid samples (120-second
measurement timeout). Training and Actor snapshot updates are disabled. The
traffic finishes naturally to retain receiver results. New evidence includes
checkpoint hash, manifest, controller log, SQLite snapshot, CSV and statistics.
Guidance versions may change and are recorded per request. This is a single
intent retest, not automatic certification. The network stack remains running
afterward; the measurement controller and traffic are stopped.

Missing deploy checkpoints now fail instead of using an initialized Actor.

### Intent-dependent measurements

The collector requires an explicit `--calibration-profile` and `--intent-key`
(`intent_1` or `intent_2`). It publishes that profile's priority/protected slice,
SLA floor and feasible bounds as a new intent version before starting guidance.
It waits for guidance for that exact version and rejects intent changes during
measurement. Use separate result directories for the two conditions; the
default is 50 valid requests per invocation, not 50 total across both.

The original timing-only run omitted these calibrated constraints and reused
the persisted intent. Guidance versions 754/755 both requested 50/50. Low Actor
mixing weights plus integer PRB rounding kept all 50 commands at 50/50 despite
changing Actor outputs. This was not proof that the Actor was constant.

The previous v5 profile at
`/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/seed-1-calibration-profile.json`
has A bounds 55-65 for intent_1 and 35-45 for intent_2. Its SLA floors are
21.95136 and 28.55808 Mbps. It can be explicitly selected to reproduce the old
constraint logic, but its applicability to the current 30 Mbps/UE load must
be revalidated; it does not establish a 30 Mbps protected-slice guarantee.
The collector does not automatically recalibrate the network.

The service now honors explicitly supplied `--intent` text when it differs
from the persisted text. This creates a new unconstrained intent instead of
reusing bounds belonging to the old intent. Without `--intent`, persisted
intent is retained. Calibrated payloads should be published through the
collector/A1 intent interface, not encoded as arbitrary PRB overrides.

Raw LLM preferred ratios remain recorded separately from projected A1 targets.
Directional allocation with calibrated bounds demonstrates constraint-aware
intent execution, not unassisted LLM preference or guaranteed radio throughput.

`control.measure_timing` enables instrumentation in `run_controller` (the normal
continuous controller). The compatibility `--once` path is not instrumented.
Each attempt has a UUID `control_id`; the same value travels through the Unix
socket, E42/E2SM-RC request, gNB outcome, and controller response.

| Field | Location and boundary |
| --- | --- |
| t0_ns | Controller, immediately before `_select_action` (includes preprocessing, Actor inference and projection for DDPG arms) |
| t1_ns | Controller, policy generated, before writing the policy file |
| t2_ns | Persistent RC xApp, complete socket request parsed, before reading the policy file |
| t3_ns | xApp E42 API, before dispatching the control-request handler; includes subsequent encoding and SCTP send |
| t4_ns | gNB, immediately after successful MAC slice-policy state update returns |
| t5_ns | Controller, complete socket response received, before JSON parsing |

Times are integer `CLOCK_MONOTONIC` nanoseconds. Every boundary also records
`tN_wall_ns` using the Unix real-time clock for log matching. The reported
`response_time_ms = (t5_ns - t0_ns) / 1e6` uses one controller clock. Do not
subtract clocks on different hosts/time namespaces to estimate intermediate
network delays. T4 proves policy-state application, not first scheduling or
first packet using that policy. The LLM guidance-generation loop is outside
T0-T5. `before_policy` is the previous controller command, not MAC readback.

## Protocol and storage

Action 6 uses private research parameters 65000-65003 for the correlation ID,
application status and T4 clocks. These are NOT standardized O-RAN RAN
parameters. Rebuild both gNB and RC xApp/SDK together. The appended
`sm_ans_xapp_t.trace` changes the C ABI; rebuild other consumers of the shared
xApp API as well. Untraced requests retain their original format.

A traced request requires exactly one connected E2 node. Success requires a
matching E2 Control ACK outcome that explicitly confirms MAC application. A
bare ACK, E2 failure, timeout or mismatched ID is not a valid sample. All six
timestamps must be present, with local ordering checks. Invalid attempts are
retained; requests lost on process termination may only appear in component
logs and need reconciliation. Successful tracing is not by itself certification.

The controller emits `[CTRL-TS]` JSON and writes `control_measurements` in the
configured SQLite database (default `/tmp/llm_hric/llm_hric.sqlite3`). RC xApp and
gNB emit `[CTRL-TS]` lines too. Old databases/logs do not contain retroactive
T0-T5 samples. Existing actuator `client_latency_ms` keeps its old meaning.

## Start and export

Run from a terminal with sudo access. The default checkpoint
`/tmp/llm_hric/ddpg_prb_v4.pt` is currently absent; choose and hash a validated
checkpoint explicitly. Back up existing logs/database before restarting.

The retained v5 balanced checkpoint loaded successfully with Actor version 256:
`/home/ics1/llm_hric_results/five-ue-traffic-v5/balanced/five-ue-traffic-v5-balanced-llm_guided_ddpg-seed1-1786111635876/ddpg.pt`.
Load compatibility does not establish suitability for a new test intent.

```bash
export PYTHONPATH=/home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3
export DDPG_CHECKPOINT=/absolute/path/to/validated/ddpg.pt
sudo -v
UE_COUNT=5 START_LLM_HRIC=1 DDPG_APPLY=1 DDPG_MODE=deploy DDPG_CONTINUE_TRAINING=0 \
  bash "$PYTHONPATH/llm_hric/run_e2e_rfsim.sh" start
```

The controller logs the generated `run_id`. After stabilization, use that ID
for export (the standalone controller uses phase `control`):

```bash
/home/ics1/anaconda3/bin/python -m llm_hric.control_timing \
  --db /tmp/llm_hric/llm_hric.sqlite3 --run-id ACTUAL_RUN_ID \
  --phase control --arm llm_guided_ddpg --output /tmp/llm_hric/control_timing.csv
```

Export retains invalid rows and prints mean, max, nearest-rank p95/p99, valid
sample count and apply success rate. No-apply rows are excluded from the apply
success-rate denominator. Frozen evaluation, validated Actor/guidance versions,
traffic conditions, stabilization, sample selection and restart/stale-state
audits remain test-procedure requirements; this exporter does not enforce them.
`--max-steps 50` limits attempts, not valid samples. Do not claim 50 valid samples
or a 1000 ms acceptance result until the collected evidence demonstrates it.

## Verification performed on 2026-09-21

- Restored root `/home/ics1/openairinterface5g` matches launcher/config paths.
- gNB, persistent RC xApp and Python SDK rebuilt; SDK import passed.
- Python regression tests and C request/outcome ASN.1 round-trip tests passed.
- PDCP plugin preflight passed.
- Full five-UE runtime/E2 control verification remains pending: the available
  noninteractive session cannot satisfy the host's sudo password requirement.
