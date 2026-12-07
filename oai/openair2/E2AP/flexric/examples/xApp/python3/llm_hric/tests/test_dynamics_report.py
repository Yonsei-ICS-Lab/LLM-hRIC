import json
import sqlite3

from llm_hric.experiments.dynamics_report import export_dynamics


def test_only_fixed_guidance_weight_valid_state_changes_count(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE control_measurements(run_id TEXT, ts_ms INTEGER)")
    conn.execute("CREATE TABLE ddpg_actions(ts_ms INTEGER,state_json TEXT,action_json TEXT)")
    # Guidance changes, weight ramping and failed ACKs must not count as state evidence.
    samples = [(1, .4, 60, True), (1, .4, 61, True), (2, .4, 62, True),
               (2, .3, 63, True), (2, .3, 64, False), (2, .3, 65, True)]
    for index, (guidance, weight, ratio, valid) in enumerate(samples):
        conn.execute("INSERT INTO control_measurements VALUES ('test', ?)", (index,))
        action = {
            "phase": "intent1_eval",
            "control_timing": dict(run_id="test", control_id=str(index),
                                   state_ts_ms=index, guidance_version=guidance,
                                   actor_version=256, valid=valid),
            "ddpg_action": {"actor_output": index / 10},
            "fused_action": {"ddpg_weight": weight,
                             "prb_ratio": {"1:ffffff": ratio, "1:123456": 100-ratio}},
        }
        conn.execute("INSERT INTO ddpg_actions VALUES (?,?,?)",
                     (index, json.dumps({"slices": {}}), json.dumps(action)))
    result = export_dynamics(conn, "test", tmp_path)
    assert result["evaluation_requests"] == 6
    assert result["valid_positive_weight_requests"] == 5
    assert result["fixed_guidance_weight_actor_state_action_changes"] == 1
    assert result["state_dependent_action_evidence_observed"]
    conn.close()


def test_missing_measurements_are_not_positive_evidence(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE control_measurements(run_id TEXT,ts_ms INTEGER)")
    conn.execute("CREATE TABLE ddpg_actions(ts_ms INTEGER,state_json TEXT,action_json TEXT)")
    result = export_dynamics(conn, "missing", tmp_path)
    assert result["evaluation_requests"] == 0
    assert not result["state_dependent_action_evidence_observed"]
    conn.close()
