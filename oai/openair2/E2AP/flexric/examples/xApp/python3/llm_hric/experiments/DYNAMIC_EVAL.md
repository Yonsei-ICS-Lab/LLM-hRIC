# Frozen Actor dynamic-load re-evaluation

Run from a terminal with working sudo authentication:

```bash
bash /home/ics1/openairinterface5g/openair2/E2AP/flexric/examples/xApp/python3/llm_hric/experiments/run_dynamic_eval.sh
```

This is a separate diagnostic experiment, not a replacement for the existing
50-request timing dataset. It stops the old stack, archives its logs and closed
database (including WAL/SHM), then restarts five UEs, RIC, monitor, KPM, guidance
and the persistent actuator. The runner owns the only near-RT controller.

The default is the existing V5 balanced seed-1 Actor checkpoint. Set
`DDPG_CHECKPOINT` to select another validated checkpoint. Its SHA-256 is recorded;
evaluation uses a copy and does not train or replace the Actor.

The existing V5 `slice_a_heavy` protocol is reused without changing its data:

| Alternating phase | Slice A per UE (3 UEs) | Slice B per UE (2 UEs) |
| --- | --- | --- |
| 0 | 36 Mbps | 21 Mbps |
| 1 | 44 Mbps | 9 Mbps |

Phases alternate every 5 seconds, total offered rate 150 Mbps. The protocol
stabilizes for 30 seconds, calibrates protected-slice floors using current
measurements, and evaluates Intent 1 and Intent 2 for nominally 180 seconds each.
Calibration, guidance waits and startup add time. Old V5 floors are not reused
because each invocation creates a fresh results directory.

`dynamic_actions.csv` records every evaluation request, including failed ones.
`dynamic_summary.json` reports state/action changes between consecutive valid
requests with the SAME guidance version, Actor version and positive fusion weight.
This separates state-sensitive Actor behavior from intent changes and weight ramping.
The traffic event trace and archived database provide load-phase evidence.
No positive result is guaranteed: zero observed changes must be reported as such.

SLA fallback remains enabled. Invalid effect observations, policy transitions and
calibration do not update the fusion safety history. Real SLA violations still
reduce Actor influence; this must not be bypassed to manufacture changing PRBs.

## Known runtime limitation

The old RIC log ends in `find_xapp_map_ric_id: ric_req_id > 0` assertion failure.
Forwarded requests currently truncate an increasing request counter to 16 bits;
starting at 1021 reaches zero after roughly 64,515 allocated IDs. Simply skipping
zero is insufficient because wrapped IDs can collide with live subscriptions.
This script uses a fresh RIC and a bounded experiment, then stops the stack.
It does NOT fix long-running ID allocation; do not treat it as an unattended
continuous-service reliability fix.

Runtime recovery and new radio measurements require sudo privileges. Unit tests
alone do not establish restored collection, nonzero live weights or changing PRBs.
