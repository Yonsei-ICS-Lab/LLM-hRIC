import sqlite3
from pathlib import Path
import time


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS control_measurements(
      run_id TEXT NOT NULL,
      control_id TEXT PRIMARY KEY,
      ts_ms INTEGER NOT NULL,
      valid INTEGER NOT NULL,
      trace_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS network_state(
      ts_ms INTEGER NOT NULL,
      plmn TEXT NOT NULL,
      sst INTEGER NOT NULL,
      sd TEXT NOT NULL,
      ue_count INTEGER,
      dl_th_mbps REAL,
      ul_th_mbps REAL,
      prb_used REAL,
      bler REAL,
      latency_ms REAL,
      dl_buffer_bytes REAL,
      wb_cqi REAL,
      channel_valid INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_network_state_ts
    ON network_state(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_network_state_slice_ts
    ON network_state(sst, sd, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS llm_guidance(
      ts_ms INTEGER NOT NULL,
      policy_id TEXT NOT NULL,
      intent TEXT,
      guidance_json TEXT NOT NULL,
      model TEXT,
      prompt_hash TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS intent_inputs(
      intent_id TEXT NOT NULL,
      version INTEGER NOT NULL,
      ts_ms INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      intent TEXT NOT NULL,
      active INTEGER NOT NULL,
      PRIMARY KEY(intent_id, version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_intent_inputs_active
    ON intent_inputs(intent_id, active, version)
    """,
    """
    CREATE TABLE IF NOT EXISTS a1_policies(
      policy_id TEXT NOT NULL,
      version INTEGER NOT NULL,
      ts_ms INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      active INTEGER NOT NULL,
      PRIMARY KEY(policy_id, version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_a1_policies_active
    ON a1_policies(policy_id, active, version)
    """,
    """
    CREATE TABLE IF NOT EXISTS ddpg_actions(
      ts_ms INTEGER NOT NULL,
      policy_id TEXT NOT NULL,
      state_json TEXT NOT NULL,
      action_json TEXT NOT NULL,
      reward REAL,
      applied INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS a1_policy_summary(
      policy_id TEXT NOT NULL,
      version INTEGER NOT NULL,
      ts_ms INTEGER NOT NULL,
      intent TEXT,
      control_type TEXT,
      objective TEXT,
      preferred_ratio_json TEXT,
      llm_action_json TEXT,
      active INTEGER NOT NULL,
      PRIMARY KEY(policy_id, version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_a1_policy_summary_active
    ON a1_policy_summary(policy_id, active, version)
    """,
    """
    CREATE TABLE IF NOT EXISTS applied_prb_policy(
      ts_ms INTEGER NOT NULL,
      policy_id TEXT NOT NULL,
      plmn TEXT NOT NULL,
      sst INTEGER NOT NULL,
      sd TEXT NOT NULL,
      dedicated_prb INTEGER NOT NULL,
      applied INTEGER NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_applied_prb_policy_ts
    ON applied_prb_policy(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_applied_prb_policy_slice_ts
    ON applied_prb_policy(sst, sd, applied, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS ue_slice_throughput(
      ts_ms INTEGER NOT NULL,
      plmn TEXT NOT NULL,
      sst INTEGER NOT NULL,
      sd TEXT NOT NULL,
      ue_id TEXT NOT NULL,
      rnti TEXT,
      dl_th_mbps REAL,
      ul_th_mbps REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ue_slice_throughput_ts
    ON ue_slice_throughput(ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS ue_metric_provenance(
      ts_ms INTEGER NOT NULL,
      window_start_ms INTEGER NOT NULL,
      window_end_ms INTEGER NOT NULL,
      computed_ts_ms INTEGER NOT NULL,
      ue_id TEXT,
      rnti TEXT NOT NULL,
      dl_source TEXT NOT NULL,
      ul_source TEXT NOT NULL,
      source_sample_count INTEGER NOT NULL,
      counter_reset INTEGER NOT NULL,
      mapping_valid INTEGER NOT NULL,
      PRIMARY KEY(ts_ms, rnti)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ue_metric_provenance_ts
    ON ue_metric_provenance(ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS mac_ue_stats_raw(
      ts_ms INTEGER NOT NULL,
      recv_ts_ms INTEGER NOT NULL,
      rnti TEXT NOT NULL,
      ue_id TEXT,
      plmn TEXT,
      sst INTEGER,
      sd TEXT,
      dl_aggr_tbs REAL,
      ul_aggr_tbs REAL,
      dl_aggr_bytes_sdus REAL,
      ul_aggr_bytes_sdus REAL,
      dl_aggr_prb REAL,
      ul_aggr_prb REAL,
      dl_sched_rb REAL,
      ul_sched_rb REAL,
      dl_bler REAL,
      ul_bler REAL,
      pusch_snr REAL,
      pucch_snr REAL,
      wb_cqi REAL,
      dl_mcs1 REAL,
      ul_mcs1 REAL,
      bsr REAL,
      phr REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mac_ue_stats_raw_ts
    ON mac_ue_stats_raw(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mac_ue_stats_raw_rnti_ts
    ON mac_ue_stats_raw(rnti, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS rlc_rb_stats_raw(
      ts_ms INTEGER NOT NULL,
      recv_ts_ms INTEGER NOT NULL,
      rnti TEXT NOT NULL,
      ue_id TEXT,
      plmn TEXT,
      sst INTEGER,
      sd TEXT,
      rbid TEXT NOT NULL,
      txsdu_bytes REAL,
      rxsdu_bytes REAL,
      txbuf_occ_bytes REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rlc_rb_stats_raw_ts
    ON rlc_rb_stats_raw(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rlc_rb_stats_raw_rnti_ts
    ON rlc_rb_stats_raw(rnti, ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rlc_rb_stats_raw_rnti_rbid_ts
    ON rlc_rb_stats_raw(rnti, rbid, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS pdcp_rb_stats_raw(
      ts_ms INTEGER NOT NULL,
      recv_ts_ms INTEGER NOT NULL,
      rnti TEXT NOT NULL,
      ue_id TEXT,
      plmn TEXT,
      sst INTEGER,
      sd TEXT,
      rbid TEXT NOT NULL,
      txsdu_bytes REAL,
      rxsdu_bytes REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_pdcp_rb_stats_raw_ts
    ON pdcp_rb_stats_raw(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_pdcp_rb_stats_raw_rnti_ts
    ON pdcp_rb_stats_raw(rnti, ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_pdcp_rb_stats_raw_rnti_rbid_ts
    ON pdcp_rb_stats_raw(rnti, rbid, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS gtp_tunnel_stats_raw(
      ts_ms INTEGER NOT NULL,
      recv_ts_ms INTEGER NOT NULL,
      rnti TEXT NOT NULL,
      ue_id TEXT,
      plmn TEXT,
      sst INTEGER,
      sd TEXT,
      qfi REAL,
      teidgnb REAL,
      teidupf REAL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gtp_tunnel_stats_raw_ts
    ON gtp_tunnel_stats_raw(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gtp_tunnel_stats_raw_rnti_ts
    ON gtp_tunnel_stats_raw(rnti, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS kpm_measurements_raw(
      ts_ms INTEGER NOT NULL,
      recv_ts_ms INTEGER NOT NULL,
      node_id TEXT NOT NULL,
      scope TEXT NOT NULL,
      ue_id_type TEXT,
      ue_id TEXT,
      measurement TEXT NOT NULL,
      value_type TEXT NOT NULL,
      value REAL,
      unit TEXT,
      labels_json TEXT,
      reliable INTEGER NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_kpm_measurements_raw_ts
    ON kpm_measurements_raw(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_kpm_measurements_raw_ue_ts
    ON kpm_measurements_raw(ue_id, ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_kpm_measurements_raw_name_ts
    ON kpm_measurements_raw(measurement, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS experiment_runs(
      run_id TEXT PRIMARY KEY,
      arm TEXT NOT NULL,
      seed INTEGER NOT NULL,
      start_ts_ms INTEGER NOT NULL,
      end_ts_ms INTEGER,
      intent TEXT,
      status TEXT NOT NULL,
      config_json TEXT NOT NULL,
      git_revision TEXT,
      scenario TEXT NOT NULL DEFAULT 'default'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS experiment_steps(
      run_id TEXT NOT NULL,
      step INTEGER NOT NULL,
      state_ts_ms INTEGER NOT NULL,
      action_ts_ms INTEGER NOT NULL,
      next_state_ts_ms INTEGER NOT NULL,
      state_json TEXT NOT NULL,
      action_json TEXT NOT NULL,
      next_state_json TEXT NOT NULL,
      reward REAL NOT NULL,
      reward_components_json TEXT NOT NULL,
      apply_success INTEGER NOT NULL,
      control_latency_ms REAL,
      phase TEXT NOT NULL DEFAULT 'control',
      PRIMARY KEY(run_id, step)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_experiment_steps_run_ts
    ON experiment_steps(run_id, next_state_ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS traffic_events(
      event_id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL,
      scenario TEXT NOT NULL,
      trace_hash TEXT NOT NULL,
      phase_index INTEGER NOT NULL,
      ue_id TEXT NOT NULL,
      slice_key TEXT NOT NULL,
      offered_mbps REAL NOT NULL,
      base_mbps REAL NOT NULL,
      burst_mbps REAL NOT NULL,
      wire_burst_mbps REAL,
      burst_active_s REAL,
      planned_ts_ms INTEGER NOT NULL,
      applied_ts_ms INTEGER NOT NULL,
      success INTEGER NOT NULL,
      detail TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_traffic_events_run_ts
    ON traffic_events(run_id, applied_ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS controller_ticks(
      tick_id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL,
      phase TEXT NOT NULL,
      scheduled_ts_ms INTEGER NOT NULL,
      wake_ts_ms INTEGER NOT NULL,
      jitter_ms REAL NOT NULL,
      elapsed_periods INTEGER NOT NULL,
      state_ts_ms INTEGER,
      state_fresh INTEGER NOT NULL,
      skip_reason TEXT,
      action_issued INTEGER NOT NULL,
      action_ts_ms INTEGER,
      policy_version INTEGER
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_controller_ticks_run_id
    ON controller_ticks(run_id, tick_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ddpg_replay_transitions(
      transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT,
      arm TEXT NOT NULL,
      phase TEXT NOT NULL,
      state_ts_ms INTEGER NOT NULL,
      action_ts_ms INTEGER NOT NULL,
      next_state_ts_ms INTEGER NOT NULL,
      raw_state_json TEXT NOT NULL,
      commanded_action REAL NOT NULL,
      raw_reward REAL NOT NULL,
      raw_next_state_json TEXT NOT NULL,
      done INTEGER NOT NULL,
      context_json TEXT NOT NULL,
      next_context_json TEXT NOT NULL,
      policy_version INTEGER NOT NULL,
      action_response_ts_ms INTEGER NOT NULL,
      effect_coverage REAL NOT NULL,
      transition_valid INTEGER NOT NULL,
      provenance_json TEXT NOT NULL,
      created_ts_ms INTEGER NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ddpg_replay_run_id
    ON ddpg_replay_transitions(run_id, transition_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ddpg_replay_valid_id
    ON ddpg_replay_transitions(run_id, transition_valid, transition_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ddpg_runtime_state(
      run_id TEXT PRIMARY KEY,
      arm TEXT NOT NULL,
      phase TEXT NOT NULL,
      training_enabled INTEGER NOT NULL,
      publishing_enabled INTEGER NOT NULL,
      serving_version INTEGER NOT NULL DEFAULT 0,
      learner_cursor INTEGER NOT NULL DEFAULT 0,
      replay_valid_count INTEGER NOT NULL DEFAULT 0,
      pending_updates INTEGER NOT NULL DEFAULT 0,
      learner_train_steps INTEGER NOT NULL DEFAULT 0,
      learner_actor_updates INTEGER NOT NULL DEFAULT 0,
      learner_heartbeat_ts_ms INTEGER,
      updated_ts_ms INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ddpg_actor_versions(
      run_id TEXT NOT NULL,
      version INTEGER NOT NULL,
      created_ts_ms INTEGER NOT NULL,
      snapshot_path TEXT,
      snapshot_sha256 TEXT,
      train_steps INTEGER NOT NULL,
      actor_update_steps INTEGER NOT NULL,
      accepted INTEGER NOT NULL,
      reason TEXT,
      metrics_json TEXT NOT NULL,
      PRIMARY KEY(run_id, version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ddpg_actor_versions_ts
    ON ddpg_actor_versions(run_id, created_ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS ddpg_learner_updates(
      run_id TEXT NOT NULL,
      train_step INTEGER NOT NULL,
      ts_ms INTEGER NOT NULL,
      critic_loss REAL,
      td_error REAL,
      predicted_q REAL,
      target_q REAL,
      actor_loss REAL,
      actor_q_loss REAL,
      bc_loss REAL,
      bc_weight REAL,
      replay_size INTEGER NOT NULL,
      pending_updates INTEGER NOT NULL,
      PRIMARY KEY(run_id, train_step)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ddpg_learner_updates_ts
    ON ddpg_learner_updates(run_id, ts_ms)
    """,
    """
    CREATE TABLE IF NOT EXISTS channel_events(
      event_id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT,
      trace_hash TEXT NOT NULL,
      phase TEXT NOT NULL,
      event_index INTEGER NOT NULL,
      planned_ts_ms INTEGER NOT NULL,
      applied_ts_ms INTEGER,
      ue_id TEXT NOT NULL,
      netns TEXT NOT NULL,
      model_name TEXT NOT NULL,
      channel_state TEXT NOT NULL,
      noise_power_db REAL,
      path_loss_db REAL,
      command_success INTEGER NOT NULL,
      response_text TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_channel_events_run_ts
    ON channel_events(run_id, planned_ts_ms)
    """,
    # The DDPG controller updates its last action by (ts_ms, policy_id) every tick. Without
    # this index that UPDATE scanned the whole table inside a write transaction, holding the
    # DB write lock long enough to make the SM monitor and KPM xApp drop measurements.
    """
    CREATE INDEX IF NOT EXISTS idx_ddpg_actions_ts_policy
    ON ddpg_actions(ts_ms, policy_id)
    """,
    # Time indexes used by db_retention.py to prune old rows in small batches.
    """
    CREATE INDEX IF NOT EXISTS idx_control_measurements_ts
    ON control_measurements(ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_controller_ticks_scheduled_ts
    ON controller_ticks(scheduled_ts_ms)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_llm_guidance_ts
    ON llm_guidance(ts_ms)
    """,
)


def connect_db(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    deadline = time.monotonic() + 5.0
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            break
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                conn.close()
                raise
            time.sleep(0.05)
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        except sqlite3.OperationalError:
            # Several LLM-hRIC services initialize the same DB concurrently.
            # A competing process may have added the column after our PRAGMA.
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in cols:
                raise


def init_schema(conn: sqlite3.Connection) -> None:
    for stmt in SCHEMA:
        conn.execute(stmt)
    _ensure_column(conn, "a1_policy_summary", "llm_action_json", "TEXT")
    _ensure_column(conn, "llm_guidance", "prompt", "TEXT")
    _ensure_column(conn, "network_state", "dl_buffer_bytes", "REAL")
    _ensure_column(conn, "network_state", "wb_cqi", "REAL")
    _ensure_column(conn, "network_state", "channel_valid", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "rlc_rb_stats_raw", "txbuf_occ_bytes", "REAL")
    _ensure_column(conn, "experiment_runs", "scenario", "TEXT NOT NULL DEFAULT 'default'")
    _ensure_column(conn, "traffic_events", "wire_burst_mbps", "REAL")
    _ensure_column(conn, "traffic_events", "burst_active_s", "REAL")
    _ensure_column(conn, "experiment_steps", "phase", "TEXT NOT NULL DEFAULT 'control'")
    _ensure_column(conn, "ddpg_actions", "raw_reward", "REAL")
    _ensure_column(conn, "ddpg_actions", "scaled_reward", "REAL")
    _ensure_column(conn, "ddpg_actions", "reward_running_std", "REAL")
    _ensure_column(conn, "experiment_steps", "raw_reward", "REAL")
    _ensure_column(conn, "experiment_steps", "scaled_reward", "REAL")
    _ensure_column(conn, "experiment_steps", "reward_running_std", "REAL")
    _ensure_column(conn, "experiment_steps", "action_response_ts_ms", "INTEGER")
    _ensure_column(conn, "experiment_steps", "effect_coverage", "REAL")
    _ensure_column(conn, "experiment_steps", "transition_valid", "INTEGER NOT NULL DEFAULT 1")
    _ensure_column(conn, "experiment_steps", "policy_version", "INTEGER")
    _ensure_column(conn, "ddpg_runtime_state", "learner_cursor", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "ddpg_runtime_state", "replay_valid_count", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "ddpg_runtime_state", "pending_updates", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "ddpg_runtime_state", "learner_train_steps", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "ddpg_runtime_state", "learner_actor_updates", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, "ddpg_runtime_state", "learner_heartbeat_ts_ms", "INTEGER")
    conn.commit()
