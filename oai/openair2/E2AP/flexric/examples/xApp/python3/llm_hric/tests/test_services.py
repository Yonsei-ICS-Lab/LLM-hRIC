import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import torch

from llm_hric.a1_policy_server import get_active_policy, put_policy
from llm_hric.async_ddpg import (
    ActorSnapshotWatcher,
    SnapshotPublisher,
    get_runtime_state,
    insert_replay_transition,
    replay_item_from_row,
    replay_rows_after,
    set_runtime_state,
    update_learner_runtime,
)
from llm_hric.ai_policy import (
    ddpg_weight_for_steps,
    enforce_intent_priority,
    extract_guidance_bounds,
    extract_llm_action,
    fuse_prb_ratios,
    project_prb_ratios,
)
from llm_hric.ddpg_rc_agent import (
    Actor,
    DDPGAgent,
    ReplayBuffer,
    RewardScaler,
    RunningMeanStd,
    _intersect_bounds,
    _select_action,
    _training_context_for,
    feasible_slice_a_prbs,
    prb_allocation_from_action,
    reward_components,
    run_controller,
    run_once as ddpg_run_once,
    state_vector,
    trained_ddpg_weight,
    transition_is_trainable,
)
from llm_hric.ddpg_async_learner import AsyncLearner
from llm_hric.llm_guidance_service import _next_future_deadline, build_prompt, latest_network_state
from llm_hric.llm_guidance_service import run_once as llm_run_once
from llm_hric.llm_client import MockLLMClient, _build_transformers_model_kwargs, _extract_json, _normalize_max_memory, make_llm_client
from llm_hric.monitor_bridge import run_once as monitor_run_once
from llm_hric.ric_sm_db_writer import RicSmDbWriter, load_rnti_slice_map
from llm_hric.rc_actuator import apply_policy
from llm_hric.experiments.analyze_results import collect_run, jain, paired_bootstrap
from llm_hric.experiments.experiment_runner import (
    RuntimeWatchdog,
    _calibration,
    _completed_pairs,
    _prune_actor_snapshots,
    _traffic_duration_s,
    restart_stack,
)
from llm_hric.experiments.traffic_controller import TrafficController, normalize_traffic_scenario
from llm_hric.experiments.channel_controller import ChannelController
from llm_hric.schema import connect_db, init_schema


class Obj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def base_cfg(tmp_path):
    return {
        "db_path": str(tmp_path / "hric.sqlite3"),
        "period_ms": {"llm": 1000, "ddpg": 100},
        "llm": {"provider": "mock", "model": "mock-llm"},
        "control": {
            "policy_id": "slice-prb-guidance",
            "policy_file": str(tmp_path / "current_prb_policy.json"),
            "rc_xapp": "/bin/true",
            "min_prb": 0,
            "max_prb": 100,
        },
        "slice_catalog": [
            {"plmn": "20899", "sst": 1, "sd": "0xffffff"},
            {"plmn": "20899", "sst": 1, "sd": "0x123456"},
        ],
        "ue_catalog": [
            {"ue_id": f"ue{index}", "sst": 1, "sd": "0xffffff" if index <= 3 else "0x123456"}
            for index in range(1, 6)
        ],
        "monitor": {"summary_period_ms": 50},
        "ddpg": {"checkpoint": str(tmp_path / "ddpg_prb.pt")},
    }


class ServicesTest(unittest.TestCase):
    def test_experiment_intents_are_distinct_and_monitor_is_faster_than_controller(self):
        spec_path = Path(__file__).resolve().parents[1] / "experiments" / "five_ue_architecture_smoke_static.json"
        spec = json.loads(spec_path.read_text())
        self.assertNotEqual(spec["intent_1"], spec["intent_2"])
        self.assertIn("1:ffffff", spec["intent_1"])
        self.assertIn("1:123456", spec["intent_2"])
        self.assertLess(spec["monitor_summary_period_ms"], spec["control_period_ms"])

    def test_guided_training_context_clamps_teacher_to_integer_prb_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({"cell_prbs": 106, "learning_starts": 512})
            cfg["control"].update({"min_prb": 10, "max_prb": 90})
            guidance = {
                "guidance": {
                    "preferred_ratio": {"1:ffffff": 55, "1:123456": 45},
                    "bounds": {
                        "1:ffffff": {"min_prb": 55, "max_prb": 65},
                        "1:123456": {"min_prb": 35, "max_prb": 45},
                    },
                },
                "llm_action": {"prb_ratio": {"1:ffffff": 55, "1:123456": 45}},
            }
            context = _training_context_for(cfg, DDPGAgent(cfg, seed=1), "llm_guided_ddpg", guidance)
            self.assertGreaterEqual(context["teacher"], context["low"])
            self.assertLessEqual(context["teacher"], context["high"])
            self.assertAlmostEqual(context["teacher"], 59 / 106)

    def test_executed_action_is_clamped_to_feasible_interval(self):
        actor = torch.tensor([[0.5], [0.5]])
        lows = torch.tensor([[59 / 106], [38 / 106]])
        highs = torch.tensor([[68 / 106], [47 / 106]])
        teachers = torch.tensor([[58 / 106], [48 / 106]])
        weights = torch.zeros_like(actor)
        executed = DDPGAgent._executed_action(actor, lows, highs, teachers, weights)
        self.assertTrue(torch.all(executed >= lows))
        self.assertTrue(torch.all(executed <= highs))

    def test_async_replay_and_runtime_state_are_persistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"]["async_training"] = {"enabled": True}
            set_runtime_state(cfg, "run-1", "ddpg_only", "training", True, True)
            transition_id = insert_replay_transition(cfg, {
                "run_id": "run-1", "arm": "ddpg_only", "phase": "training",
                "state_ts_ms": 1000, "action_ts_ms": 1010, "next_state_ts_ms": 1100,
                "raw_state": [1.0, 2.0], "commanded_action": 0.6,
                "raw_reward": 1.5, "raw_next_state": [2.0, 3.0], "done": False,
                "context": {"low": 0.0, "high": 1.0, "teacher": 0.5, "execution_weight": 1.0, "teacher_mask": 0.0},
                "next_context": {"low": 0.0, "high": 1.0, "teacher": 0.5, "execution_weight": 1.0},
                "policy_version": 3, "action_response_ts_ms": 1020,
                "effect_coverage": 1.0, "transition_valid": True,
                "provenance": {"mapped_ues": 5},
            })
            self.assertEqual(transition_id, 1)
            rows = replay_rows_after(cfg, "run-1", 0)
            item = replay_item_from_row(rows[0])
            self.assertEqual(item["raw_state"].tolist(), [1.0, 2.0])
            self.assertAlmostEqual(float(item["commanded_action"][0]), 0.6, places=5)
            agent = DDPGAgent(cfg, seed=1)
            agent.last_replay_transition_id = transition_id
            agent.valid_transitions = 1
            agent.train_steps = 2
            agent.actor_update_steps = 1
            update_learner_runtime(cfg, "run-1", agent, pending_updates=4)
            runtime = get_runtime_state(cfg, "run-1")
            self.assertEqual(runtime["learner_cursor"], 1)
            self.assertEqual(runtime["pending_updates"], 4)
            self.assertEqual(runtime["learner_train_steps"], 2)

    def test_actor_snapshot_is_verified_swapped_and_freezable(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            snapshot_dir = Path(tmp) / "snapshots"
            cfg["ddpg"]["async_training"] = {"enabled": True, "snapshot_poll_ms": 10}
            learner_agent = DDPGAgent(cfg, seed=3)
            controller_agent = DDPGAgent(cfg, seed=4)
            publisher = SnapshotPublisher(cfg, "run-1", snapshot_dir)
            watcher = ActorSnapshotWatcher(cfg, "run-1", snapshot_dir, controller_agent)
            try:
                publisher.publish(learner_agent, 1, {"saturation_rate": 0.0})
                deadline = time.monotonic() + 2
                version = None
                while version is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                    version = watcher.swap_if_ready(controller_agent)
                self.assertEqual(version, 1)
                self.assertEqual(watcher.freeze(controller_agent), 1)
                with torch.no_grad():
                    for parameter in learner_agent.target_actor.parameters():
                        parameter.add_(0.1)
                publisher.publish(learner_agent, 2, {"saturation_rate": 0.0})
                time.sleep(0.05)
                self.assertIsNone(watcher.swap_if_ready(controller_agent))
            finally:
                watcher.close()

    def test_dynamic_channel_trace_is_deterministic_and_constrained(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            for index, ue in enumerate(cfg["ue_catalog"], start=1):
                ue["netns"] = f"ue{index}"
            cfg["rfsim_channel"] = {"event_period_s": 5}
            controller = ChannelController(cfg)
            profile = {
                "ues": {
                    ue["ue_id"]: {
                        state: {"noise_power_db": -30, "path_loss_db": 0}
                        for state in ("good", "medium", "poor")
                    }
                    for ue in cfg["ue_catalog"]
                }
            }
            first = controller.generate_trace(7, "training", 30, profile)
            second = controller.generate_trace(7, "training", 30, profile)
            self.assertEqual(first["sha256"], second["sha256"])
            grouped = {}
            for event in first["events"]:
                grouped.setdefault(event["event_index"], {})[event["ue_id"]] = event["state"]
            for states in grouped.values():
                self.assertLessEqual(sum(value == "poor" for value in states.values()), 2)
                self.assertTrue(any(states[f"ue{index}"] != "poor" for index in (1, 2, 3)))
                self.assertTrue(any(states[f"ue{index}"] != "poor" for index in (4, 5)))
            output = "model 3 rfsimu_channel_enB0 type TDL_A:\n"
            self.assertEqual(controller.parse_model_id(output, "rfsimu_channel_enB0"), 3)

    def test_async_learner_consumes_real_replay_and_publishes_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = base_cfg(root)
            cfg["ddpg"].update({
                "batch_size": 2,
                "critic_learning_starts": 2,
                "learning_starts": 2,
                "normalization_freeze_transitions": 4,
                "actor_update_interval": 2,
                "async_training": {
                    "enabled": True,
                    "min_replay_transitions": 4,
                    "max_catchup_updates": 4,
                    "publish_every_actor_updates": 1,
                    "publish_min_interval_s": 0,
                    "promotion_holdout_size": 4,
                    "max_promotion_saturation": 1.0,
                    "max_promotion_q_drop": 100.0,
                    "max_promotion_action_shift": 1.0,
                },
            })
            set_runtime_state(cfg, "run-1", "ddpg_only", "training", True, True)
            state_dim = len(cfg["slice_catalog"]) * 11 + 2
            for index in range(4):
                insert_replay_transition(cfg, {
                    "run_id": "run-1", "arm": "ddpg_only", "phase": "training",
                    "state_ts_ms": 1000 + index * 100,
                    "action_ts_ms": 1010 + index * 100,
                    "next_state_ts_ms": 1100 + index * 100,
                    "raw_state": [float(index)] * state_dim,
                    "commanded_action": 0.25 + index * 0.15,
                    "raw_reward": float(index + 1),
                    "raw_next_state": [float(index + 1)] * state_dim,
                    "done": False,
                    "context": {"low": 0.0, "high": 1.0, "teacher": 0.5, "execution_weight": 1.0, "teacher_mask": 0.0},
                    "next_context": {"low": 0.0, "high": 1.0, "teacher": 0.5, "execution_weight": 1.0},
                    "policy_version": 1, "action_response_ts_ms": 1020 + index * 100,
                    "effect_coverage": 1.0, "transition_valid": True,
                    "provenance": {"mapped_ues": 5},
                })
            learner = AsyncLearner(
                cfg, "run-1", "ddpg_only", str(root / "learner.pt"), str(root / "snapshots"), 1
            )
            self.assertEqual(learner.ingest(), 4)
            learner.train_available(True, True)
            self.assertEqual(learner.agent.train_steps, 4)
            self.assertTrue((root / "snapshots" / "serving_actor.json").exists())
            with connect_db(cfg["db_path"]) as conn:
                update_count = conn.execute(
                    "SELECT COUNT(*) FROM ddpg_learner_updates WHERE run_id='run-1'"
                ).fetchone()[0]
            self.assertEqual(update_count, 4)

    def test_llm_periodic_deadline_skips_missed_cycles(self):
        self.assertEqual(_next_future_deadline(10.0, 8.0, 10.0), 10.0)
        self.assertEqual(_next_future_deadline(10.0, 10.0, 10.0), 20.0)
        self.assertEqual(_next_future_deadline(10.0, 35.0, 10.0), 40.0)

    def test_a1_put_get_policy(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "a1.sqlite3"
            payload = {"policy_id": "slice-prb-guidance", "guidance": {"control_type": "prb"}}
            with connect_db(str(db)) as conn:
                init_schema(conn)
                version = put_policy(conn, "slice-prb-guidance", payload)
                active = get_active_policy(conn, "slice-prb-guidance")
                summary = conn.execute("SELECT * FROM a1_policy_summary WHERE active = 1").fetchone()
            self.assertEqual(version, 1)
            self.assertEqual(active["guidance"]["control_type"], "prb")
            self.assertEqual(summary["policy_id"], "slice-prb-guidance")
            self.assertEqual(summary["control_type"], "prb")

    def test_mock_llm_writes_guidance(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            payload = llm_run_once(cfg, {"intent": "prioritize eMBB"})
            self.assertEqual(payload["guidance"]["control_type"], "prb")
            with connect_db(cfg["db_path"]) as conn:
                count = conn.execute("SELECT COUNT(*) FROM llm_guidance").fetchone()[0]
                active = get_active_policy(conn, "slice-prb-guidance")
                summary = conn.execute("SELECT * FROM a1_policy_summary WHERE active = 1").fetchone()
            self.assertEqual(count, 1)
            self.assertEqual(active["intent"], "prioritize eMBB")
            self.assertIn("llm_action", active)
            self.assertEqual(active["llm_action"]["control_type"], "prb")
            self.assertEqual(summary["intent"], "prioritize eMBB")
            self.assertIsNotNone(summary["llm_action_json"])

    def test_llm_policy_uses_calibrated_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            bounds = {
                "1:ffffff": {"min_prb": 55, "max_prb": 60},
                "1:123456": {"min_prb": 40, "max_prb": 45},
            }
            payload = llm_run_once(cfg, {
                "intent": "allocate at least 55% of DL PRBs to priority slice 1:ffffff",
                "scope": {"policy_constraints": {"bounds": bounds}},
            })
            self.assertEqual(payload["llm_action"]["bounds"], bounds)
            self.assertEqual(payload["guidance"]["preferred_ratio"]["1:ffffff"], 70)
            self.assertEqual(payload["guidance"]["a1_target_ratio"]["1:ffffff"], 60)
            self.assertEqual(payload["llm_action"]["prb_ratio"]["1:ffffff"], 60)
            self.assertEqual(payload["guidance"]["policy_context"]["priority_slice"], "1:ffffff")
            self.assertEqual(payload["guidance"]["policy_context"]["protected_slice"], "1:123456")
            with connect_db(cfg["db_path"]) as conn:
                summary = conn.execute(
                    "SELECT preferred_ratio_json,llm_action_json FROM a1_policy_summary WHERE active=1"
                ).fetchone()
            self.assertEqual(json.loads(summary["preferred_ratio_json"])["1:ffffff"], 70)
            self.assertEqual(json.loads(summary["llm_action_json"])["prb_ratio"]["1:ffffff"], 60)

    def test_mock_llm_derives_slice_ratio_from_intent(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        prompt = build_prompt("prioritize slice 0xffffff", [], cfg["slice_catalog"])
        guidance = MockLLMClient().complete(prompt)
        self.assertEqual(guidance["preferred_ratio"], {"1:ffffff": 70, "1:123456": 30})
        self.assertNotIn('"bounds"', prompt)
        self.assertNotIn('"constraints"', prompt)
        self.assertLess(len(prompt), 1200)

    def test_llm_state_keeps_three_ordered_ten_second_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                for ts_ms in range(1000, 30001, 1000):
                    window_value = float((ts_ms - 1) // 10000 + 1)
                    for sd, ue_count, prb, buffer_bytes in (
                        ("0xffffff", 3, 30.0, 1000.0 * window_value),
                        ("0x123456", 2, 70.0, 2000.0 * window_value),
                    ):
                        conn.execute(
                            """INSERT INTO network_state(
                                 ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,
                                 prb_used,bler,latency_ms,dl_buffer_bytes,wb_cqi,channel_valid)
                               VALUES(?,'20899',1,?,?,?,0,?,0.01,NULL,?,10,1)""",
                            (ts_ms, sd, ue_count, 10.0 * window_value, prb, buffer_bytes),
                        )
                conn.commit()
                windows = latest_network_state(conn, window_ms=10000, window_count=3)
            self.assertEqual([window["index"] for window in windows], [0, 1, 2])
            self.assertTrue(all(window["available"] for window in windows))
            first_a = next(item for item in windows[0]["slices"] if item["key"] == "1:ffffff")
            last_a = next(item for item in windows[2]["slices"] if item["key"] == "1:ffffff")
            self.assertEqual(first_a["ue_count"], 3)
            self.assertAlmostEqual(first_a["mean_prb_usage_share"], 0.3)
            self.assertAlmostEqual(first_a["mean_dl_buffer_bytes"], 1000.0)
            self.assertAlmostEqual(last_a["mean_dl_buffer_bytes"], 3000.0)

    def test_state_vector_uses_projected_a1_target_and_global_sla_features_once(self):
        cfg = base_cfg(Path("/tmp"))
        state = {"ts_ms": 1000, "slices": {
            "1:ffffff": {
                "dl_th_mbps": 40, "ue_count": 3, "prb_used": 60,
                "dl_buffer_bytes": 999, "wb_cqi": 12, "bler": 0.1,
                "channel_valid": 1, "applied_prb_ratio": 55,
            },
            "1:123456": {
                "dl_th_mbps": 15, "ue_count": 2, "prb_used": 40,
                "dl_buffer_bytes": None, "wb_cqi": None, "bler": None,
                "channel_valid": 0, "applied_prb_ratio": 45,
            },
        }}
        guidance = {
            "intent": "legacy display text must not override machine policy context",
            "guidance": {"preferred_ratio": {"1:ffffff": 80, "1:123456": 20}},
            "llm_action": {
                "prb_ratio": {"1:ffffff": 60, "1:123456": 40},
                "confidence": 0.2,
            },
        }
        guidance["guidance"]["policy_context"] = {
            "priority_slice": "1:ffffff",
            "protected_slice": "1:123456",
            "sla_floor_mbps": 30,
            "priority_min_ratio": 55,
        }
        vector = state_vector(state, guidance, cfg["slice_catalog"], True, capacity_mbps=120)
        self.assertEqual(len(vector), 24)
        self.assertAlmostEqual(float(vector[4]), 0.8)
        self.assertAlmostEqual(float(vector[5]), 0.1)
        self.assertEqual(float(vector[6]), 1.0)
        self.assertAlmostEqual(float(vector[7]), 0.6)
        self.assertEqual(float(vector[11 + 4]), 0.0)
        self.assertEqual(float(vector[11 + 6]), 0.0)
        self.assertAlmostEqual(float(vector[11 + 7]), 0.4)
        self.assertAlmostEqual(float(vector[22]), 0.25)
        self.assertAlmostEqual(float(vector[23]), 0.5)

    def test_state_normalization_only_changes_throughput_ue_count_and_buffer(self):
        cfg = base_cfg(Path("/tmp"))
        cfg["ddpg"]["checkpoint"] = "/tmp/nonexistent-ddpg-v4-selective-normalization.pt"
        agent = DDPGAgent(cfg, seed=7)
        first = torch.zeros(agent.state_dim)
        second = torch.arange(agent.state_dim, dtype=torch.float32) + 10.0
        agent.state_rms.update(first)
        agent.state_rms.update(second)
        normalized = agent.normalize_state_batch(second)

        normalized_indices = {0, 1, 3, 11, 12, 14}
        for index in range(agent.state_dim):
            if index in normalized_indices:
                self.assertNotAlmostEqual(float(normalized[index]), float(second[index]))
            else:
                self.assertAlmostEqual(float(normalized[index]), float(second[index]))

    def test_llm_json_extractor_accepts_fenced_json(self):
        content = '```json\n{"control_type":"prb","preferred_ratio":{"1:ffffff":70}}\n```'
        self.assertEqual(_extract_json(content)["preferred_ratio"]["1:ffffff"], 70)

    def test_llm_json_extractor_closes_truncated_containers(self):
        content = '{"control_type":"prb","action":{"prb_ratio":{"1:ffffff":55,"1:123456":45}'
        parsed = _extract_json(content)
        self.assertEqual(parsed["action"]["prb_ratio"]["1:ffffff"], 55)

    def test_transformers_provider_can_fallback_to_mock(self):
        cfg = {
            "llm": {
                "provider": "transformers",
                "model": "google/gemma-4-E4B-it",
                "model_class": "AutoModelForMultimodalLM",
                "allow_fallback": True,
            }
        }
        with patch("llm_hric.llm_client.TransformersClient", side_effect=RuntimeError("missing transformers")):
            client = make_llm_client(cfg)
        self.assertIsInstance(client, MockLLMClient)
        guidance = client.complete("{}")
        self.assertIn("missing transformers", guidance["objective"])

    def test_make_transformers_client_passes_runtime_options(self):
        cfg = {
            "llm": {
                "provider": "transformers",
                "model": "google/gemma-4-E4B-it",
                "max_new_tokens": 48,
                "max_time_s": 10,
                "temperature": 0.0,
                "quantization": "8bit",
                "bnb_cpu_offload": True,
            }
        }
        with patch("llm_hric.llm_client.TransformersClient") as ctor:
            make_llm_client(cfg)
        args = ctor.call_args.args
        self.assertEqual(args[5], 48)
        self.assertEqual(args[6], 10.0)
        self.assertEqual(args[10], "8bit")
        self.assertTrue(args[13])

    def test_transformers_provider_require_real_model_disables_fallback(self):
        cfg = {
            "llm": {
                "provider": "transformers",
                "model": "google/gemma-4-E4B-it",
                "allow_fallback": True,
                "require_real_model": True,
            }
        }
        with patch("llm_hric.llm_client.TransformersClient", side_effect=RuntimeError("cuda oom")):
            with self.assertRaisesRegex(RuntimeError, "cuda oom"):
                make_llm_client(cfg)

    def test_normalize_max_memory_converts_json_gpu_keys(self):
        self.assertEqual(_normalize_max_memory({"0": "7GiB", "cpu": "24GiB"}), {0: "7GiB", "cpu": "24GiB"})

    def test_transformers_model_kwargs_support_quantization_and_offload(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.bfloat16 = "bf16"
        bnb_cfg = Mock(return_value="bnb4")
        transformers = Mock(BitsAndBytesConfig=bnb_cfg)
        kwargs = _build_transformers_model_kwargs(
            torch,
            transformers,
            torch_dtype="auto",
            device_map="auto",
            quantization="4bit",
            max_memory={0: "7GiB", "cpu": "24GiB"},
            offload_folder="/tmp/llm_hric/offload",
        )
        self.assertEqual(kwargs["device_map"], "auto")
        self.assertEqual(kwargs["max_memory"], {0: "7GiB", "cpu": "24GiB"})
        self.assertEqual(kwargs["offload_folder"], "/tmp/llm_hric/offload")
        self.assertEqual(kwargs["quantization_config"], "bnb4")
        bnb_cfg.assert_called_once()

        bnb_cfg.reset_mock()
        kwargs = _build_transformers_model_kwargs(
            torch,
            transformers,
            torch_dtype="auto",
            device_map="auto",
            quantization="8bit",
            max_memory={"0": "5GiB", "cpu": "24GiB"},
            offload_folder="/tmp/llm_hric/offload",
            bnb_cpu_offload=True,
        )
        self.assertEqual(kwargs["max_memory"], {0: "5GiB", "cpu": "24GiB"})
        self.assertEqual(kwargs["quantization_config"], "bnb4")
        bnb_cfg.assert_called_once_with(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True)

    def test_transformers_quantization_reports_missing_bitsandbytes(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.bfloat16 = "bf16"
        transformers = Mock(BitsAndBytesConfig=Mock(return_value="bnb4"))
        with patch("llm_hric.llm_client.importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError("bitsandbytes")):
            with self.assertRaisesRegex(RuntimeError, "bitsandbytes is required for 4bit quantization"):
                _build_transformers_model_kwargs(torch, transformers, quantization="4bit")

    def test_llm_action_parser_validates_slice_ratios(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        guidance = {
            "control_type": "prb",
            "preferred_ratio": {"1:ffffff": 60, "1:123456": 40},
            "action": {"prb_ratio": {"1:ffffff": 70, "1:123456": 30}, "confidence": 0.8, "reason": "favor slice 1"},
        }
        action = extract_llm_action(guidance, cfg["slice_catalog"], source="gemma")
        self.assertEqual(action["prb_ratio"], {"1:ffffff": 70, "1:123456": 30})
        self.assertEqual(action["confidence"], 0.8)
        with self.assertRaises(ValueError):
            extract_llm_action({"action": {"prb_ratio": {"1:bad": 100}}}, cfg["slice_catalog"])
        with self.assertRaises(ValueError):
            extract_llm_action({"action": {"prb_ratio": {"1:ffffff": 80, "1:123456": 40}}}, cfg["slice_catalog"])

    def test_ddpg_weight_and_ratio_fusion(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        self.assertEqual(ddpg_weight_for_steps(99, 100, 900, 0.7), 0.0)
        self.assertAlmostEqual(ddpg_weight_for_steps(550, 100, 900, 0.7), 0.35)
        fused = fuse_prb_ratios({"1:ffffff": 80, "1:123456": 20}, {"1:ffffff": 20, "1:123456": 80}, 0.5, cfg["slice_catalog"])
        self.assertEqual(fused, {"1:ffffff": 50, "1:123456": 50})

    def test_llm_bounds_validation_and_projection(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        guidance = {
            "preferred_ratio": {"1:ffffff": 70, "1:123456": 30},
            "bounds": {
                "1:ffffff": {"min_prb": 55, "max_prb": 85},
                "1:123456": {"min_prb": 15, "max_prb": 45},
            },
        }
        bounds = extract_guidance_bounds(guidance, cfg["slice_catalog"])
        self.assertEqual(project_prb_ratios({"1:ffffff": 95, "1:123456": 5}, bounds, cfg["slice_catalog"]), {
            "1:ffffff": 85,
            "1:123456": 15,
        })
        with self.assertRaises(ValueError):
            extract_guidance_bounds({"bounds": {
                "1:ffffff": {"min_prb": 60, "max_prb": 80},
                "1:123456": {"min_prb": 50, "max_prb": 70},
            }}, cfg["slice_catalog"])

    def test_llm_action_narrows_broad_bounds_around_target(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        guidance = {
            "action": {"prb_ratio": {"1:ffffff": 70, "1:123456": 30}},
            "bounds": {
                "1:ffffff": {"min_prb": 30, "max_prb": 70},
                "1:123456": {"min_prb": 30, "max_prb": 70},
            },
        }
        action = extract_llm_action(guidance, cfg["slice_catalog"])
        self.assertEqual(action["bounds"], {
            "1:ffffff": {"min_prb": 55, "max_prb": 70},
            "1:123456": {"min_prb": 30, "max_prb": 45},
        })
        projected = project_prb_ratios(
            {"1:ffffff": 0, "1:123456": 100},
            action["bounds"],
            cfg["slice_catalog"],
        )
        self.assertEqual(projected, {"1:ffffff": 55, "1:123456": 45})

    def test_intent_priority_guardrail_enforces_direction(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        action = enforce_intent_priority(
            {
                "control_type": "prb",
                "prb_ratio": {"1:ffffff": 51, "1:123456": 49},
                "confidence": 0.9,
            },
            "Maximize throughput, prioritize slice 1:ffffff, and keep slice 1:123456 above 30 Mbps.",
            cfg["slice_catalog"],
            min_gap_prb=30,
            bound_tolerance_prb=10,
        )
        self.assertEqual(action["prb_ratio"], {"1:ffffff": 65, "1:123456": 35})
        self.assertEqual(action["bounds"], {
            "1:ffffff": {"min_prb": 55, "max_prb": 75},
            "1:123456": {"min_prb": 25, "max_prb": 45},
        })
        worst_case = project_prb_ratios(
            {"1:ffffff": 0, "1:123456": 100},
            action["bounds"],
            cfg["slice_catalog"],
        )
        self.assertEqual(worst_case, {"1:ffffff": 55, "1:123456": 45})

        reverse = enforce_intent_priority(
            action,
            "prioritize slice 1:123456 and keep slice 1:ffffff above 30 Mbps",
            cfg["slice_catalog"],
            min_gap_prb=30,
            bound_tolerance_prb=10,
        )
        self.assertEqual(reverse["prb_ratio"], {"1:ffffff": 35, "1:123456": 65})

    def test_ddpg_only_state_masks_guidance(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        state = {"ts_ms": 1000, "slices": {
            "1:ffffff": {"dl_th_mbps": 10, "ue_count": 3},
            "1:123456": {"dl_th_mbps": 20, "ue_count": 2},
        }}
        guidance = {
            "intent": (
                "prioritize slice 1:ffffff and keep aggregate DL throughput of "
                "slice 1:123456 at or above 15 Mbps"
            ),
            "preferred_ratio": {"1:ffffff": 80, "1:123456": 20},
            "action": {"prb_ratio": {"1:ffffff": 80, "1:123456": 20}, "confidence": 0.9},
        }
        vector = state_vector(state, guidance, cfg["slice_catalog"], guidance_enabled=False)
        self.assertEqual(float(vector[7]), 0.0)
        self.assertEqual(float(vector[11 + 7]), 0.0)
        self.assertEqual(len(vector), 24)
        self.assertEqual(float(vector[9]), 1.0)
        self.assertEqual(float(vector[10]), 0.0)
        self.assertEqual(float(vector[11 + 9]), 0.0)
        self.assertEqual(float(vector[11 + 10]), 1.0)
        reverse_guidance = dict(guidance)
        reverse_guidance["intent"] = (
            "prioritize slice 1:123456 and keep aggregate DL throughput of "
            "slice 1:ffffff at or above 15 Mbps"
        )
        reverse_vector = state_vector(state, reverse_guidance, cfg["slice_catalog"], guidance_enabled=False)
        self.assertEqual(float(reverse_vector[9]), 0.0)
        self.assertEqual(float(reverse_vector[10]), 1.0)
        self.assertFalse(torch.equal(vector, reverse_vector))

    def test_ddpg_only_respects_operational_bounds_without_llm_guidance(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        cfg["control"].update({"min_prb": 10, "max_prb": 90})
        agent = DDPGAgent(cfg, checkpoint="/tmp/nonexistent-operational-bounds.pt", seed=1)
        agent.act = Mock(return_value=torch.tensor([0.0]))
        state = {"ts_ms": 1000, "slices": {
            "1:ffffff": {"dl_th_mbps": 10, "ue_count": 3},
            "1:123456": {"dl_th_mbps": 20, "ue_count": 2},
        }}
        guidance = {
            "intent": "prioritize slice 1:ffffff",
            "action": {"prb_ratio": {"1:ffffff": 80, "1:123456": 20}, "confidence": 1.0},
        }
        ratios, record, vector, _ = _select_action(cfg, agent, "ddpg_only", guidance, state, explore=False)
        self.assertEqual(ratios, {"1:ffffff": 10, "1:123456": 90})
        self.assertEqual(record["bounds"], record["operational_bounds"])
        self.assertEqual(float(vector[7]), 0.0)
        self.assertEqual(float(vector[11 + 7]), 0.0)

    def test_llm_bounds_are_intersected_with_operational_bounds(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        operational = {
            "1:ffffff": {"min_prb": 10, "max_prb": 90},
            "1:123456": {"min_prb": 10, "max_prb": 90},
        }
        guidance = {
            "1:ffffff": {"min_prb": 0, "max_prb": 100},
            "1:123456": {"min_prb": 25, "max_prb": 45},
        }
        self.assertEqual(_intersect_bounds(guidance, operational, cfg["slice_catalog"]), {
            "1:ffffff": {"min_prb": 10, "max_prb": 90},
            "1:123456": {"min_prb": 25, "max_prb": 45},
        })

    def test_reward_uses_post_action_state_and_churn(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        guidance = {"intent": "keep slice 0x123456 at or above 30 Mbps"}
        next_state = {"slices": {
            "1:ffffff": {"dl_th_mbps": 70, "bler": 0.1},
            "1:123456": {"dl_th_mbps": 20, "bler": 0.1},
        }}
        components = reward_components(
            next_state,
            guidance,
            {"1:ffffff": 70, "1:123456": 30},
            {"1:ffffff": 50, "1:123456": 50},
            cfg["slice_catalog"],
            capacity_mbps=100,
        )
        self.assertAlmostEqual(components["normalized_total_dl_th"], 0.9)
        self.assertAlmostEqual(components["normalized_sla_deficit"], 1 / 3)
        self.assertAlmostEqual(components["normalized_action_churn"], 0.4)
        self.assertFalse(components["sla_satisfied"])
        self.assertLess(components["reward"], 0.0)
        self.assertEqual(components["positive_utility"], 0.0)

    def test_sla_gate_rewards_priority_only_after_protected_slice_is_satisfied(self):
        cfg = base_cfg(Path("/tmp"))
        guidance = {
            "intent": (
                "prioritize slice 1:ffffff and keep aggregate DL throughput of "
                "slice 1:123456 at or above 30 Mbps"
            )
        }
        violating_low_priority = {"slices": {
            "1:ffffff": {"dl_th_mbps": 20, "bler": 0.0},
            "1:123456": {"dl_th_mbps": 20, "bler": 0.0},
        }}
        violating_high_priority = {"slices": {
            "1:ffffff": {"dl_th_mbps": 80, "bler": 0.0},
            "1:123456": {"dl_th_mbps": 20, "bler": 0.0},
        }}
        low = reward_components(
            violating_low_priority, guidance, {"1:ffffff": 50, "1:123456": 50}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        high = reward_components(
            violating_high_priority, guidance, {"1:ffffff": 80, "1:123456": 20}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        self.assertAlmostEqual(low["reward"], high["reward"])
        self.assertEqual(low["positive_utility"], 0.0)
        satisfied_low = reward_components(
            {"slices": {
                "1:ffffff": {"dl_th_mbps": 20, "bler": 0.0},
                "1:123456": {"dl_th_mbps": 30, "bler": 0.0},
            }}, guidance, {"1:ffffff": 40, "1:123456": 60}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        satisfied_high = reward_components(
            {"slices": {
                "1:ffffff": {"dl_th_mbps": 50, "bler": 0.0},
                "1:123456": {"dl_th_mbps": 30, "bler": 0.0},
            }}, guidance, {"1:ffffff": 60, "1:123456": 40}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        self.assertTrue(satisfied_high["sla_satisfied"])
        self.assertGreater(satisfied_high["reward"], satisfied_low["reward"])

    def test_shared_reward_tracks_intent_priority_without_llm_ratios(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        state = {"slices": {
            "1:ffffff": {"dl_th_mbps": 40, "bler": 0.0},
            "1:123456": {"dl_th_mbps": 30, "bler": 0.0},
        }}
        guidance = {
            "intent": (
                "Maximize total DL throughput, prioritize slice 1:ffffff, "
                "and keep aggregate DL throughput of slice 1:123456 at or above 20 Mbps."
            )
        }
        components = reward_components(
            state, guidance, {"1:ffffff": 60, "1:123456": 40}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        self.assertEqual(components["priority_slice"], "1:ffffff")
        self.assertEqual(components["protected_slice"], "1:123456")
        self.assertAlmostEqual(components["normalized_priority_slice_dl_th"], 0.4)
        self.assertAlmostEqual(components["reward"], 0.9)
        self.assertNotIn("preferred_ratio", guidance)

        reverse = dict(guidance)
        reverse["intent"] = (
            "Maximize total DL throughput, prioritize slice 1:123456, "
            "and keep aggregate DL throughput of slice 1:ffffff at or above 20 Mbps."
        )
        reverse_components = reward_components(
            state, reverse, {"1:ffffff": 40, "1:123456": 60}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        self.assertEqual(reverse_components["priority_slice"], "1:123456")
        self.assertEqual(reverse_components["protected_slice"], "1:ffffff")
        self.assertAlmostEqual(reverse_components["reward"], 0.85)

    def test_reward_weights_are_auditable_and_configurable(self):
        from pathlib import Path

        cfg = base_cfg(Path("/tmp"))
        components = reward_components(
            {"slices": {
                "1:ffffff": {"dl_th_mbps": 50, "bler": 0.0},
                "1:123456": {"dl_th_mbps": 50, "bler": 0.0},
            }},
            {"intent": "prioritize slice 1:ffffff"},
            {"1:ffffff": 75, "1:123456": 25},
            {"1:ffffff": 25, "1:123456": 75},
            cfg["slice_catalog"],
            capacity_mbps=100,
            weights={"priority_throughput": 1.0, "action_churn": 0.2},
        )
        self.assertEqual(components["reward_weights"]["priority_throughput"], 1.0)
        self.assertAlmostEqual(components["normalized_action_churn"], 1.0)
        self.assertAlmostEqual(components["reward"], 1.3)

    def test_schema_contains_kpm_and_experiment_tables(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            with connect_db(str(Path(tmp) / "schema.sqlite3")) as conn:
                init_schema(conn)
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"kpm_measurements_raw", "experiment_runs", "experiment_steps"}.issubset(tables))

    def test_grafana_kpm_freshness_and_ue_slice_queries(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "grafana" / "dashboards" / "llm-hric-dashboard.json"
        dashboard = json.loads(dashboard_path.read_text())
        panels = {panel["title"]: panel for panel in dashboard["panels"]}
        expected = {
            "A1 Update Age",
            "DDPG Decision Age",
            "KPM Update Interval",
            "KPM Last Seen Age",
            "DL TH by UE and Slice",
            "Current UE / Slice Mapping",
        }
        self.assertTrue(expected.issubset(panels))
        self.assertEqual(dashboard["refresh"], "500ms")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "grafana.sqlite3")
            now_ms = int(time.time() * 1000)
            with connect_db(db_path) as conn:
                init_schema(conn)
                for panel in dashboard["panels"]:
                    for target in panel.get("targets", []):
                        conn.execute(target["queryText"]).fetchall()
                # Every KPM indication writes many measurement rows. The interval
                # must compare grouped indications, not adjacent table rows.
                conn.executemany(
                    "INSERT INTO kpm_measurements_raw VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (1000, now_ms - 1000, "node", "node", None, None, "m1", "real", 1.0, "", "{}", 1),
                        (1000, now_ms - 999, "node", "node", None, None, "m2", "real", 2.0, "", "{}", 1),
                        (2000, now_ms, "node", "node", None, None, "m1", "real", 3.0, "", "{}", 1),
                        (2000, now_ms + 1, "node", "node", None, None, "m2", "real", 4.0, "", "{}", 1),
                    ],
                )
                conn.execute(
                    "INSERT INTO a1_policy_summary VALUES(?,?,?,?,?,?,?,?,?)",
                    ("policy", 1, now_ms, "intent", "prb", "objective", "{}", "{}", 1),
                )
                conn.execute(
                    "INSERT INTO ddpg_actions(ts_ms,policy_id,state_json,action_json,reward,applied) VALUES(?,?,?,?,?,?)",
                    (now_ms, "policy", "{}", "{}", 0.0, 1),
                )
                for index in range(1, 6):
                    sd = "0xffffff" if index <= 3 else "0x123456"
                    conn.execute(
                        "INSERT INTO ue_slice_throughput VALUES(?,'20899',1,?,?,?,?,0)",
                        (now_ms, sd, f"ue{index}", f"0x{index:04x}", float(index)),
                    )
                conn.commit()

                def query(title):
                    return conn.execute(panels[title]["targets"][0]["queryText"]).fetchall()

                self.assertEqual(query("KPM Update Interval")[0][0], 1000)
                self.assertGreaterEqual(query("KPM Last Seen Age")[0][0], 0)
                self.assertGreaterEqual(query("A1 Update Age")[0][0], 0)
                self.assertGreaterEqual(query("DDPG Decision Age")[0][0], 0)
                mapping = query("Current UE / Slice Mapping")
                self.assertEqual(len(mapping), 5)
                self.assertEqual({row[0] for row in mapping}, {f"ue{i}" for i in range(1, 6)})
                self.assertEqual({row[5] for row in mapping}, {"1:ffffff", "1:123456"})
                ue_series = query("DL TH by UE and Slice")
                self.assertEqual(
                    {row[1] for row in ue_series},
                    {
                        "ue1 | 1:ffffff",
                        "ue2 | 1:ffffff",
                        "ue3 | 1:ffffff",
                        "ue4 | 1:123456",
                        "ue5 | 1:123456",
                    },
                )

                # Every dashboard query must also be valid against the current schema.
                for panel in dashboard["panels"]:
                    for target in panel.get("targets", []):
                        conn.execute(target["queryText"]).fetchall()

    def test_launcher_rejects_stale_pdcp_plugin(self):
        launcher = Path(__file__).resolve().parents[1] / "run_e2e_rfsim.sh"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stale_plugin = tmp_path / "libpdcp_sm.so"
            stale_plugin.write_text("rb->txpdu_pkts <= rb->txpdu_bytes")
            env = {
                **dict(os.environ),
                "USE_SUDO": "0",
                "RUN_DIR": str(tmp_path / "run"),
                "PDCP_SM_BUILD": str(stale_plugin),
            }
            result = subprocess.run(
                [str(launcher), "check-pdcp-plugin"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing stale PDCP SM plugin", result.stderr)
            self.assertIn("cmake --build build --target pdcp_sm", result.stderr)

    def test_schema_initialization_is_concurrent_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "concurrent.sqlite3")

            def initialize(_):
                with connect_db(db_path) as conn:
                    init_schema(conn)

            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(initialize, range(32)))
            with connect_db(db_path) as conn:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(ddpg_actions)")}
            self.assertTrue({"raw_reward", "scaled_reward", "reward_running_std"}.issubset(columns))

    def test_ddpg_training_persists_replay_and_optimizer(self):
        from pathlib import Path
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({"batch_size": 2, "replay_size": 8, "critic_learning_starts": 2, "learning_starts": 2})
            agent = DDPGAgent(cfg, seed=7)
            state = torch.zeros(agent.state_dim)
            action = torch.zeros(agent.action_dim)
            agent.buffer.add(state, action, 1.0, state + 0.1)
            agent.buffer.add(state + 0.1, action + 0.1, 0.5, state + 0.2)
            self.assertIsNotNone(agent.train_step())
            agent.save()
            restored = DDPGAgent(cfg, seed=7)
            self.assertTrue(restored.loaded_checkpoint)
            self.assertEqual(len(restored.buffer), 2)
            self.assertEqual(restored.train_steps, 1)

    def test_replay_preserves_raw_values_and_balances_action_bins(self):
        buffer = ReplayBuffer(32, action_bins=4)
        for action in (0.01, 0.02, 0.03, 0.30, 0.55, 0.80):
            raw = torch.tensor([10.0, 20.0])
            buffer.add(raw, torch.tensor([action]), 7.5, raw + 1.0)
        batch = buffer.sample(4)
        self.assertTrue(torch.all(batch["states"][:, 0] == 10.0))
        self.assertTrue(torch.all(batch["rewards"] == 7.5))
        self.assertGreaterEqual(len({int(float(value) * 4) for value in batch["actions"][:, 0]}), 3)

    def test_transition_training_gate_rejects_bad_causality_or_provenance(self):
        quality = {"mapped_ues": 5, "counter_reset": False, "sources_valid": True}
        self.assertTrue(transition_is_trainable(True, quality, 5, 0.9))
        self.assertFalse(transition_is_trainable(False, quality, 5, 0.9))
        self.assertFalse(transition_is_trainable(True, quality, 5, 0.79))
        self.assertFalse(transition_is_trainable(True, dict(quality, mapped_ues=4), 5, 0.9))
        self.assertFalse(transition_is_trainable(True, dict(quality, counter_reset=True), 5, 0.9))

    def test_transition_training_gate_tracks_current_active_ues(self):
        quality = {"mapped_ues": 4, "counter_reset": False, "sources_valid": True}
        self.assertTrue(transition_is_trainable(True, quality, 4, 0.9))
        self.assertFalse(transition_is_trainable(True, quality, 5, 0.9))

    def test_empty_protected_slice_makes_sla_not_applicable(self):
        cfg = base_cfg(Path("/tmp"))
        guidance = {"intent": "prioritize slice 1:ffffff and keep slice 1:123456 at or above 30 Mbps"}
        state = {"slices": {
            "1:ffffff": {"ue_count": 2, "dl_th_mbps": 40, "bler": 0.0},
            "1:123456": {"ue_count": 0, "dl_th_mbps": 0, "bler": 0.0},
        }}
        result = reward_components(
            state, guidance, {"1:ffffff": 80, "1:123456": 20}, None,
            cfg["slice_catalog"], capacity_mbps=100,
        )
        self.assertFalse(result["sla_applicable"])
        self.assertTrue(result["sla_satisfied"])
        self.assertEqual(result["normalized_sla_deficit"], 0.0)

    def test_guided_weight_requires_sla_and_falls_back_after_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({
                "sla_window": 3, "max_ddpg_weight": 0.4,
                "guided_weight_update_interval": 1, "sla_fallback_windows": 3,
            })
            agent = DDPGAgent(cfg)
            for _ in range(3):
                agent.update_guided_safety(True)
            self.assertGreater(agent.guided_weight, 0.0)
            for _ in range(3):
                agent.update_guided_safety(False)
            self.assertEqual(agent.consecutive_violations, 3)
            self.assertEqual(agent.guided_weight, 0.0)

    def test_replay_llm_matches_direction_floor_and_nearest_state(self):
        def record(ts, prio, prot, floor, prot_dl, answer):
            return {"ts_ms": ts, "status": "published", "prompt_version": "v1", "latency_s": 3.0,
                    "intent": f"prioritize slice {prio}, keep slice {prot} at or above {floor} Mbps.",
                    "policy_context": {"priority_slice": prio, "protected_slice": prot, "sla_floor_mbps": floor},
                    "state": [{"available": True, "slices": [
                        {"k": prot, "dl": prot_dl, "prb_share": 0.3}, {"k": prio, "dl": 60.0, "prb_share": 0.7}]}],
                    "raw_output": {"control_type": "prb", "action": {"prb_ratio": {prio: answer, prot: 100 - answer}}}}
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "deepseek-1.jsonl"
            rows = [record(1, "1:ffffff", "1:123456", 25.0, 20.0, 76), record(2, "1:ffffff", "1:123456", 25.0, 35.0, 70),
                    record(3, "1:123456", "1:ffffff", 29.0, 30.0, 66), record(4, "1:ffffff", "1:123456", 10.0, 35.0, 90)]
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            client = make_llm_client({"llm": {"provider": "replay", "replay_log": str(Path(tmp) / "deepseek-*.jsonl"),
                                              "replay_latency": False}})

            def prompt(intent, prot, prot_dl):
                state = [{"available": True, "slices": [{"k": prot, "dl": prot_dl, "prb_share": 0.3}]}]
                return (f"rAPP. Intent: {intent}. Slice keys: 1:ffffff,1:123456. Three ordered 10-second state "
                        f"windows JSON (oldest first): {json.dumps(state)}. Calibrated policy constraints JSON: {{}}.")
            out = client.complete(prompt("prioritize slice 1:ffffff and keep slice 1:123456 at or above 26 Mbps",
                                         "1:123456", 33.0))
            self.assertEqual(out["action"]["prb_ratio"]["1:ffffff"], 70)  # floor 25 beats 10, nearest state 35
            self.assertEqual(client.last_source_ts_ms, 2)
            out = client.complete(prompt("prioritize slice 0x123456 while keeping slice 0xffffff above 30 Mbps",
                                         "1:ffffff", 30.0))
            self.assertEqual(out["action"]["prb_ratio"]["1:123456"], 66)
            with self.assertRaises(ValueError):
                client.complete("no v1 prompt here")

    def test_progress_schedule_ramps_weight_independent_of_sla(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({
                "max_ddpg_weight": 0.4, "guided_weight_schedule": "progress",
                "guided_weight_warmup_transitions": 100, "guided_weight_ramp_transitions": 200,
                "guided_weight_sla_fallback": False, "sla_fallback_windows": 3,
            })
            agent = DDPGAgent(cfg)
            agent.valid_transitions = 50
            agent.update_guided_safety(False)
            self.assertEqual(agent.guided_weight, 0.0)
            agent.valid_transitions = 200
            for _ in range(5):
                agent.update_guided_safety(False)
            self.assertAlmostEqual(agent.guided_weight, 0.2)
            self.assertFalse(agent.sla_fallback_active())
            agent.valid_transitions = 1000
            agent.update_guided_safety(True)
            self.assertAlmostEqual(agent.guided_weight, 0.4)

    def test_deploy_weight_comes_from_the_checkpoints_training_config(self):
        cfg = {"ddpg": {"max_ddpg_weight": 0.4}}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ddpg.pt"
            self.assertEqual(trained_ddpg_weight(str(ckpt), cfg), 0.4)  # no training config next to it
            (Path(tmp) / "effective_config.json").write_text(json.dumps({"ddpg": {"max_ddpg_weight": 0.9}}))
            self.assertEqual(trained_ddpg_weight(str(ckpt), cfg), 0.9)
        self.assertEqual(trained_ddpg_weight(None, cfg), 0.4)

    def test_finished_run_keeps_only_the_final_served_actor_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            snaps = Path(tmp)
            for name in ("actor-v000001.pt", "actor-v000002.pt", "actor-v000003.pt.tmp"):
                (snaps / name).write_bytes(b"x")
            (snaps / "serving_actor.json").write_text(json.dumps({"snapshot_path": str(snaps / "actor-v000002.pt")}))
            _prune_actor_snapshots(snaps)
            self.assertEqual(sorted(p.name for p in snaps.iterdir()), ["actor-v000002.pt", "serving_actor.json"])
        _prune_actor_snapshots(None)  # run without async training: nothing to prune

    def test_sample_batches_bins_once_and_trains_on_given_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            agent = DDPGAgent(cfg)
            state = torch.zeros(agent.state_dim)
            for index in range(300):
                agent.buffer.add(state, torch.tensor([(index % 10) / 10]), 0.1, state)
            calls = []
            original = agent.buffer._action_bins
            agent.buffer._action_bins = lambda: calls.append(1) or original()
            batches = agent.buffer.sample_batches(agent.batch_size, 4)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(batches), 4)
            self.assertEqual(batches[0]["states"].shape[0], min(agent.batch_size, 300))
            self.assertIsNotNone(agent.train_step(batch=batches[0]))
            self.assertEqual(len(calls), 1)

    def test_guided_safety_ignores_invalid_observations_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({"sla_window": 3, "guided_weight_update_interval": 1})
            agent = DDPGAgent(cfg)
            for satisfied in (False, True):
                for _ in range(40):
                    agent.update_guided_safety(satisfied, observation_valid=False)
            self.assertEqual(agent.safety_update_steps, 0)
            self.assertEqual(len(agent.sla_history), 0)
            self.assertEqual(agent.consecutive_violations, 0)
            for _ in range(3):
                agent.update_guided_safety(True)
            self.assertGreater(agent.guided_weight, 0)
            previous = agent.guided_weight
            for _ in range(40):
                agent.update_guided_safety(False, observation_valid=False)
            self.assertEqual(agent.guided_weight, previous)

    def test_bc_weight_depends_on_actor_updates_not_critic_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({
                "bc_full_weight_actor_steps": 2,
                "bc_decay_actor_steps": 2,
                "min_bc_weight": 0.1,
            })
            agent = DDPGAgent(cfg)
            agent.train_steps = 1000
            self.assertEqual(agent.bc_weight(), 1.0)
            agent.actor_update_steps = 3
            self.assertAlmostEqual(agent.bc_weight(), 0.55)

    def test_reward_tracks_priority_ratio_separately_from_sla(self):
        cfg = base_cfg(Path("/tmp"))
        state = {
            "slices": {
                "1:ffffff": {"dl_th_mbps": 50, "bler": 0.0},
                "1:123456": {"dl_th_mbps": 50, "bler": 0.0},
            }
        }
        guidance = {
            "intent": (
                "Maximize throughput, allocate at least 55% of DL PRBs to priority slice 1:ffffff, "
                "and keep slice 1:123456 at or above 30 Mbps."
            )
        }
        equal = reward_components(state, guidance, {"1:ffffff": 50, "1:123456": 50}, None, cfg["slice_catalog"])
        prioritized = reward_components(state, guidance, {"1:ffffff": 60, "1:123456": 40}, None, cfg["slice_catalog"])
        self.assertTrue(equal["sla_satisfied"])
        self.assertFalse(equal["intent_satisfied"])
        self.assertTrue(prioritized["intent_satisfied"])
        self.assertGreater(prioritized["reward"], equal["reward"])

    def test_ddpg_v3_actor_and_complementary_prb_adapter(self):
        actor = Actor(4, action_dim=1, hidden_width=16, max_action=1.0)
        outputs = actor(torch.randn(128, 4))
        self.assertTrue(torch.all(outputs >= 0.0))
        self.assertTrue(torch.all(outputs <= 1.0))
        catalog = base_cfg(Path("/tmp"))["slice_catalog"]
        bounds = {
            "1:ffffff": {"min_prb": 10, "max_prb": 90},
            "1:123456": {"min_prb": 10, "max_prb": 90},
        }
        low, high = feasible_slice_a_prbs(bounds, catalog, 106)
        self.assertEqual((low, high), (11, 95))
        allocation = prb_allocation_from_action(torch.tensor([0.25]), catalog, bounds, 106)
        self.assertEqual(allocation["slice_a_prbs"] + allocation["slice_b_prbs"], 106)
        self.assertEqual(sum(allocation["ratios"].values()), 100)
        self.assertAlmostEqual(allocation["executed_action"], allocation["slice_a_prbs"] / 106)

    def test_running_state_standardization_freeze_and_restore(self):
        rms = RunningMeanStd(2, epsilon=1e-8, clip=5.0)
        rms.update(torch.tensor([1.0, 10.0]))
        rms.update(torch.tensor([3.0, 14.0]))
        normalized = rms.normalize(torch.tensor([2.0, 12.0]))
        self.assertTrue(torch.allclose(normalized, torch.zeros(2), atol=1e-6))
        restored = RunningMeanStd(2)
        restored.load_state_dict(rms.state_dict())
        self.assertEqual(restored.count, 2)
        self.assertTrue(torch.allclose(restored.normalize(torch.tensor([3.0, 14.0])), rms.normalize(torch.tensor([3.0, 14.0]))))

    def test_reward_scaler_uses_discounted_return_std_without_mean_subtraction(self):
        scaler = RewardScaler(gamma=0.5, epsilon=1e-8, clip=100.0)
        first = scaler.scale(2.0, update=True)
        second = scaler.scale(2.0, update=True)
        self.assertAlmostEqual(first, 2.0, places=5)
        self.assertAlmostEqual(float(scaler.return_rms.mean), 2.5)
        self.assertAlmostEqual(second, 4.0, places=4)
        count = scaler.return_rms.count
        scaler.reset_episode()
        self.assertEqual(scaler.discounted_return, 0.0)
        self.assertEqual(scaler.return_rms.count, count)
        scaler.scale(1.0, update=False)
        self.assertEqual(scaler.return_rms.count, count)

    def test_v2_checkpoint_is_rejected_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.pt"
            torch.save({"model_version": 2}, path)
            cfg = base_cfg(Path(tmp))
            with self.assertRaisesRegex(RuntimeError, "model_version=2"):
                DDPGAgent(cfg, str(path), seed=1)

    def test_rc_actuator_client_matches_request_response(self):
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.recv.side_effect = [b'{"request_id":"abc","success":true,"sent_ts_ms":1,"response_ts_ms":2}\n']
        with patch("llm_hric.rc_actuator.uuid.uuid4", return_value=Mock(hex="abc")), patch(
            "llm_hric.rc_actuator.socket.socket", return_value=client
        ):
            response = apply_policy("/tmp/actuator.sock", "/tmp/policy.json")
            self.assertTrue(response["success"])
            self.assertGreaterEqual(response["client_latency_ms"], 0)

    def test_experiment_metrics_pair_by_seed(self):
        rows = []
        for seed in range(1, 6):
            rows.append({"seed": seed, "arm": "llm_guided_ddpg", "early_cumulative_reward": 10 + seed})
            rows.append({"seed": seed, "arm": "ddpg_only", "early_cumulative_reward": 5 + seed})
        result = paired_bootstrap(rows, "early_cumulative_reward", "llm_guided_ddpg", "ddpg_only", samples=100)
        self.assertEqual(result["n"], 5)
        self.assertEqual(result["mean_difference"], 5)
        self.assertAlmostEqual(jain([10, 10, 10]), 1.0)

    def test_experiment_resume_skips_only_complete_pairs(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, status, arm, seed in (
                ("complete", "complete", "llm_only", 1),
                ("failed", "failed", "ddpg_only", 1),
            ):
                directory = root / name
                directory.mkdir()
                (directory / "manifest.json").write_text(json.dumps({
                    "status": status, "arm": arm, "seed": seed,
                }))
            self.assertEqual(_completed_pairs(root), {("default", "llm_only", 1)})

    def test_experiment_resume_retries_legacy_dynamic_traffic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "traffic_scenarios": [
                    {"id": "balanced", "period_s": 0},
                    {"id": "slice_a_heavy", "period_s": 5},
                ],
            }
            for scenario, validation in (
                ("balanced", {}),
                ("slice_a_heavy", {}),
                ("slice_a_heavy", {"burst_segment_success_rate": 1.0}),
            ):
                suffix = "validated" if validation else "legacy"
                directory = root / f"{scenario}-{suffix}"
                directory.mkdir()
                (directory / "manifest.json").write_text(json.dumps({
                    "status": "complete", "scenario": scenario,
                    "arm": "llm_only", "seed": 1,
                    "spec": spec, "validation": validation,
                }))
            self.assertEqual(
                _completed_pairs(root),
                {("balanced", "llm_only", 1), ("slice_a_heavy", "llm_only", 1)},
            )

            (root / "slice_a_heavy-validated" / "manifest.json").unlink()
            self.assertEqual(_completed_pairs(root), {("balanced", "llm_only", 1)})

    def test_managed_restart_cleans_unmanaged_processes(self):
        with patch("llm_hric.experiments.experiment_runner.subprocess.run") as run:
            restart_stack(clean_db=False)
        self.assertEqual(run.call_args_list[0].args[0][-1], "cleanup")
        self.assertEqual(run.call_args_list[1].args[0][-1], "start")

    def test_runtime_watchdog_refreshes_sudo_noninteractively(self):
        watchdog = RuntimeWatchdog({}, Mock(), interval_s=0)
        with patch(
            "llm_hric.experiments.experiment_runner._command_ok", return_value=True
        ) as command_ok, patch(
            "llm_hric.experiments.experiment_runner.runtime_health_errors", return_value=[]
        ):
            watchdog.check(force=True)
        command_ok.assert_called_once_with(["sudo", "-n", "-v"])

    def test_runtime_watchdog_accepts_nopasswd_sudo_when_validate_needs_a_password(self):
        # sudoers with both "(ALL) ALL" and "(ALL) NOPASSWD: ALL": "sudo -n -v" fails, "sudo -n true" works
        watchdog = RuntimeWatchdog({}, Mock(), interval_s=0)
        with patch(
            "llm_hric.experiments.experiment_runner._command_ok", side_effect=lambda cmd: cmd[-1] == "true"
        ) as command_ok, patch(
            "llm_hric.experiments.experiment_runner.runtime_health_errors", return_value=[]
        ):
            watchdog.check(force=True)
        self.assertEqual([c.args[0] for c in command_ok.call_args_list], [["sudo", "-n", "-v"], ["sudo", "-n", "true"]])

    def test_runtime_watchdog_health_check_is_not_on_controller_thread(self):
        entered = threading.Event()
        release = threading.Event()

        def slow_health(*_args):
            entered.set()
            release.wait(1)
            return []

        watchdog = RuntimeWatchdog({}, Mock(), interval_s=0.01)
        with patch(
            "llm_hric.experiments.experiment_runner._command_ok", return_value=True
        ), patch(
            "llm_hric.experiments.experiment_runner.runtime_health_errors", side_effect=slow_health
        ):
            watchdog.start()
            self.assertTrue(entered.wait(1))
            started = time.monotonic()
            watchdog.check()
            self.assertLess(time.monotonic() - started, 0.05)
            release.set()
            watchdog.close()

    def test_formal_traffic_is_runner_lifetime_controlled(self):
        spec = {
            "settle_s": 30,
            "calibration_s": 100,
            "training_s": 600,
            "evaluation_s": 180,
            "reverse_evaluation_s": 180,
            "intent_switch_wait_s": 10,
            "traffic_max_duration_s": 86400,
        }
        self.assertEqual(_traffic_duration_s(spec, 100), 86400)

    def test_v4_traffic_scenarios_are_slice_uniform_and_total_150(self):
        spec_path = Path(__file__).resolve().parents[1] / "experiments" / "five_ue_traffic_scenarios_v4.json"
        spec = json.loads(spec_path.read_text())
        catalog = [
            {"ue_id": f"ue{index}", "sst": 1, "sd": "0xffffff" if index <= 3 else "0x123456"}
            for index in range(1, 6)
        ]
        for raw in spec["traffic_scenarios"]:
            scenario = normalize_traffic_scenario(raw, 30, catalog)
            for phase in scenario["phases"]:
                rates = [phase["1:ffffff"]] * 3 + [phase["1:123456"]] * 2
                self.assertAlmostEqual(sum(rates), 150.0)
                self.assertEqual(len(set(rates[:3])), 1)
                self.assertEqual(len(set(rates[3:])), 1)

    def test_dynamic_traffic_trace_and_peak_source_commands_are_deterministic(self):
        catalog = [
            {
                "ue_id": f"ue{index}", "netns": f"ue{index}", "pdu_ip": f"12.1.1.{index + 1}",
                "pdu_subnet": "12.1.1.0/24", "iperf_port": 5200 + index,
                "sst": 1, "sd": "0xffffff",
            }
            for index in range(1, 4)
        ] + [
            {
                "ue_id": f"ue{index}", "netns": f"ue{index}", "pdu_ip": f"12.1.2.{index - 2}",
                "pdu_subnet": "12.1.2.0/24", "iperf_port": 5200 + index,
                "sst": 1, "sd": "0x123456",
            }
            for index in range(4, 6)
        ]
        raw = {
            "id": "slice_a_heavy", "period_s": 5, "total_offered_mbps": 150,
            "phases": [
                {"1:ffffff": 36, "1:123456": 21},
                {"1:ffffff": 44, "1:123456": 9},
            ],
        }
        first = normalize_traffic_scenario(raw, 30, catalog)
        second = normalize_traffic_scenario(raw, 30, catalog)
        self.assertEqual(first["trace_hash"], second["trace_hash"])
        with tempfile.TemporaryDirectory() as tmp:
            controller = TrafficController({"ue_catalog": catalog}, tmp, scenario=raw, dry_run=True)
            ue1 = controller.ues[0]
            source = controller._iperf_client_command(
                ue1, 5201, controller.peak_rates["1:ffffff"], 60
            )
            self.assertIn("44M", source)
            self.assertIn("5201", source)
            self.assertTrue(controller.dynamic_traffic)
            self.assertEqual(controller.base_rates["1:ffffff"], 36)
            self.assertEqual(controller.peak_rates["1:ffffff"], 44)

    def test_tc_class_counter_parser_and_dynamic_segment_validation(self):
        output = """class htb 1:101 root rate 36Mbit ceil 36Mbit\n Sent 22500000 bytes 1 pkt\nclass htb 1:102 root rate 21Mbit ceil 21Mbit\n Sent 13125000 bytes 1 pkt\n"""
        self.assertEqual(
            TrafficController._parse_tc_class_bytes(output),
            {"1:101": 22_500_000, "1:102": 13_125_000},
        )

        catalog = [
            {
                "ue_id": "ue1", "netns": "ue1", "pdu_ip": "12.1.1.2",
                "pdu_subnet": "12.1.1.0/24", "iperf_port": 5201,
                "sst": 1, "sd": "0xffffff",
            },
            {
                "ue_id": "ue2", "netns": "ue2", "pdu_ip": "12.1.2.2",
                "pdu_subnet": "12.1.2.0/24", "iperf_port": 5202,
                "sst": 1, "sd": "0x123456",
            },
        ]
        raw = {
            "id": "dynamic", "period_s": 5,
            "phases": [{"1:ffffff": 36, "1:123456": 21}, {"1:ffffff": 44, "1:123456": 13}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            controller = TrafficController({"ue_catalog": catalog}, tmp, scenario=raw, dry_run=True)
            controller.shaper_active = True
            controller.shaper_phase_index = 0
            controller.shaper_phase_started_monotonic = 10.0
            controller.shaper_phase_started_ts_ms = 1000
            controller.shaper_start_counters = {"ue1": 0, "ue2": 0}
            controller._read_shaper_counters = Mock(
                return_value={"ue1": 22_500_000, "ue2": 13_125_000}
            )

            controller._finalize_shaper_segment(15.0)

            self.assertEqual(len(controller.shaper_segments), 2)
            self.assertTrue(all(row["valid"] for row in controller.shaper_segments))
            self.assertAlmostEqual(controller.shaper_segments[0]["actual_egress_mbps"], 36.0)
            self.assertAlmostEqual(controller.shaper_segments[1]["actual_egress_mbps"], 21.0)

    def test_traffic_summary_validates_flushed_burst_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "ue_catalog": [{
                    "ue_id": "ue1", "netns": "ue1", "pdu_ip": "12.1.1.2",
                    "pdu_subnet": "12.1.1.0/24", "iperf_port": 5201,
                    "sst": 1, "sd": "0xffffff",
                }],
            }
            scenario = {
                "id": "dynamic", "period_s": 5,
                "phases": [{"1:ffffff": 20}, {"1:ffffff": 30}],
            }
            controller = TrafficController(cfg, str(root), scenario=scenario)
            controller.client_duration_s = 10
            controller.measurement_duration_s = 10
            controller.client_returncodes = {"ue1": 0}
            controller.rx_start = {"ue1": 0}
            controller.rx_end = {"ue1": 25_000_000}
            (root / "ue1_iperf.json").write_text(json.dumps({
                "start": {"timestamp": {"timesecs": 100}},
                "end": {"sum": {"seconds": 10, "bits_per_second": 20e6}},
            }))
            controller.shaper_segments = [
                {
                    "ue_id": "ue1", "valid": True, "delta_bytes": 6_250_000,
                    "duration_s": 5.0, "phase_index": 0, "slice_key": "1:ffffff",
                    "start_ts_ms": 0, "end_ts_ms": 5000, "expected_mbps": 20,
                    "actual_egress_mbps": 10, "rate_coverage": 0.5,
                },
                {
                    "ue_id": "ue1", "valid": False, "delta_bytes": 0,
                    "duration_s": 5.0, "phase_index": 1, "slice_key": "1:ffffff",
                    "start_ts_ms": 5000, "end_ts_ms": 10000, "expected_mbps": 30,
                    "actual_egress_mbps": 0, "rate_coverage": 0,
                },
            ]

            summary = controller.summarize_results()

            self.assertEqual(summary["valid_burst_segments"], 1)
            self.assertEqual(summary["expected_burst_segments"], 2)
            self.assertEqual(summary["burst_segment_success_rate"], 0.5)

    def test_traffic_discovers_runtime_pdu_ip(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "ue_catalog": [{
                    "ue_id": "ue2", "netns": "ue2", "pdu_ip": "12.1.1.3",
                    "pdu_subnet": "12.1.1.0/24", "iperf_port": 5202,
                }],
            }
            controller = TrafficController(cfg, str(Path(tmp)))
            payload = json.dumps([{
                "ifname": "oaitun_ue1",
                "addr_info": [{"family": "inet", "local": "12.1.1.4", "prefixlen": 24}],
            }])
            controller._run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=payload, stderr=""))
            controller.discover_pdu_ips({"ue2": "oaitun_ue1"})
            self.assertEqual(controller.ues[0]["pdu_ip"], "12.1.1.4")

    def test_traffic_uses_server_result_when_client_control_socket_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "ue_catalog": [{
                    "ue_id": "ue1", "netns": "ue1", "pdu_ip": "12.1.1.2",
                    "pdu_subnet": "12.1.1.0/24", "iperf_port": 5201,
                }],
            }
            controller = TrafficController(cfg, str(root), offered_mbps=100)
            controller.client_returncodes = {"ue1": 1}
            client = {
                "start": {"timestamp": {"timesecs": 100}},
                "end": {"sum": {"seconds": 60, "bits_per_second": 100e6}},
            }
            server = {
                "start": {"timestamp": {"timesecs": 100}},
                "end": {
                    "sum": {"seconds": 60, "bits_per_second": 20e6, "lost_percent": 80},
                    "streams": [{"udp": {"seconds": 60}}],
                },
            }
            (root / "ue1_iperf.json").write_text(
                json.dumps(client) + "\niperf3: error - control socket has closed unexpectedly\n"
            )
            (root / "ue1_iperf_server.json").write_text(json.dumps(server))

            summary = controller.summarize_results()["ues"]["ue1"]

            self.assertEqual(summary["sender_mbps"], 100.0)
            self.assertEqual(summary["estimated_received_mbps"], 20.0)
            self.assertEqual(summary["loss_percent"], 80.0)
            self.assertEqual(summary["client_exit_code"], 1)
            self.assertIn("control socket has closed", summary["client_warning"])
            self.assertIsNone(summary["error"])

    def test_traffic_uses_tun_counter_when_server_json_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "ue_catalog": [{
                    "ue_id": "ue1", "netns": "ue1", "pdu_ip": "12.1.1.2",
                    "pdu_subnet": "12.1.1.0/24", "iperf_port": 5201,
                }],
            }
            controller = TrafficController(cfg, str(root), offered_mbps=100)
            controller.client_duration_s = 60
            controller.client_returncodes = {"ue1": 1}
            controller.rx_start = {"ue1": 1000}
            controller.rx_end = {"ue1": 150_001_000}
            client = {
                "start": {"timestamp": {"timesecs": 100}},
                "end": {"sum": {"seconds": 60, "bits_per_second": 100e6}},
            }
            (root / "ue1_iperf.json").write_text(
                json.dumps(client) + "\niperf3: error - control socket has closed unexpectedly\n"
            )
            (root / "ue1_iperf_server.json").write_text(json.dumps({
                "error": "interrupt - the server has terminated",
            }))

            summary = controller.summarize_results()["ues"]["ue1"]

            self.assertEqual(summary["result_source"], "tun_rx_bytes")
            self.assertEqual(summary["estimated_received_mbps"], 20.0)
            self.assertEqual(summary["loss_percent"], 80.0)
            self.assertIn("server has terminated", summary["server_warning"])
            self.assertIsNone(summary["error"])

    def test_traffic_terminates_hung_control_socket_after_data_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "traffic": {"control_grace_s": 0},
                "ue_catalog": [{
                    "ue_id": "ue1", "netns": "ue1", "pdu_ip": "12.1.1.2",
                    "pdu_subnet": "12.1.1.0/24", "iperf_port": 5201,
                }],
            }
            controller = TrafficController(cfg, str(root), offered_mbps=100)
            controller.client_duration_s = 30
            controller.clients_started_monotonic = 0
            controller.rx_start = {"ue1": 1000}
            controller._read_tun_rx_bytes = Mock(return_value={"ue1": 75_001_000})
            controller._stop_container_iperf_client = Mock()
            output = Mock()
            output.closed = False
            process = Mock()
            process.poll.return_value = None
            process.returncode = -15
            process._llm_hric_output = output
            controller.clients = [("ue1", process)]
            (root / "ue1_iperf.json").write_text("")

            controller.wait_clients(timeout_s=1)

            controller._stop_container_iperf_client.assert_called_once()
            self.assertIn("ue1", controller.forced_clients)
            row = json.loads((root / "traffic_summary.json").read_text())["ues"]["ue1"]
            self.assertEqual(row["result_source"], "tun_rx_bytes")
            self.assertEqual(row["estimated_received_mbps"], 20.0)
            self.assertIsNone(row["error"])

    def test_rnti_mapping_uses_ue_identity_not_attach_order(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            catalog = []
            actual = ["e533", "32ad", "861c", "1761", "ae2e"]
            for index, rnti in enumerate(actual, 1):
                sd = "0xffffff" if index <= 3 else "0x123456"
                catalog.append({"index": index, "ue_id": f"ue{index}", "sst": 1, "sd": sd})
                (logs / f"nrUE{index}.log").write_text(f"UE 0 RNTI {rnti} stats sfn: 1.0\n")
            # Deliberately use an attach order different from ue_catalog order.
            attach_order = ["e533", "861c", "1761", "32ad", "ae2e"]
            (logs / "gnb.log").write_text("\n".join(
                f"UE RNTI {rnti} CU-UE-ID {cu_id}" for cu_id, rnti in enumerate(attach_order, 1)
            ))
            cfg = {
                "monitor": {
                    "auto_rnti_from_gnb_log": True,
                    "gnb_log": str(logs / "gnb.log"),
                    "nrue_log_dir": str(logs),
                },
                "slice_catalog": [{"plmn": "20899"}],
                "ue_catalog": catalog,
            }
            mapping = load_rnti_slice_map(cfg)
            self.assertEqual(mapping["0x32ad"].ue_id, "ue2")
            self.assertEqual(mapping["0x1761"].ue_id, "ue4")
            self.assertEqual(mapping["0x1761"].sd, "0x123456")

    def test_calibration_uses_p95_instead_of_peak(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)

            step = 0

            def insert_samples(*_args, **_kwargs):
                nonlocal step
                timestamp = int(time.time() * 1000) + 100
                ratio = int(cfg["experiment"]["fixed_slice_a_ratio"])
                with connect_db(cfg["db_path"]) as conn:
                    for index in range(4):
                        a = 40.0
                        b = 920.0 if ratio == 75 and index == 3 else 40.0
                        ts_ms = timestamp + step
                        conn.execute(
                            """INSERT INTO network_state(
                                 ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                               VALUES(?,'20899',1,'0xffffff',3,?,0,50,0.01,NULL)""",
                            (ts_ms, a),
                        )
                        conn.execute(
                            """INSERT INTO network_state(
                                 ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                               VALUES(?,'20899',1,'0x123456',2,?,0,50,0.01,NULL)""",
                            (ts_ms, b),
                        )
                        action = {"fused_action": {"prb_ratio": {"1:ffffff": ratio, "1:123456": 100 - ratio}}}
                        next_state = {"slices": {"1:ffffff": {"dl_th_mbps": a}, "1:123456": {"dl_th_mbps": b}}}
                        conn.execute(
                            """INSERT INTO experiment_steps(
                                 run_id,step,state_ts_ms,action_ts_ms,next_state_ts_ms,state_json,
                                 action_json,next_state_json,reward,reward_components_json,apply_success,phase)
                               VALUES('run',?,?,?,?,?,?,?,?,?,1,'calibration')""",
                            (step, ts_ms - 1, ts_ms - 1, ts_ms, "{}", json.dumps(action),
                             json.dumps(next_state), 0.0, "{}"),
                        )
                        step += 1
                    conn.commit()

            with patch("llm_hric.experiments.experiment_runner.run_controller", side_effect=insert_samples):
                profile = _calibration(cfg, Mock(), "static_equal", "run", 20)
            self.assertEqual(profile["profile_version"], 2)
            self.assertEqual(profile["summary_semantics"], "indication_interval_v1")
            self.assertLess(profile["capacity_mbps"], 300.0)
            self.assertGreaterEqual(profile["capacity_mbps"], 80.0)

    def test_analysis_uses_evaluation_phase_windows(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "run" / "llm_hric.sqlite3"
            db.parent.mkdir()
            with connect_db(str(db)) as conn:
                init_schema(conn)
                conn.execute(
                    """INSERT INTO experiment_runs(
                       run_id,arm,seed,start_ts_ms,end_ts_ms,intent,status,config_json,git_revision,scenario)
                       VALUES('run','llm_only',1,0,10000,'intent','complete','{}','rev','balanced')"""
                )
                components = {
                    "reward": 1.0, "normalized_total_dl_th": 1.0,
                    "protected_slice_dl_th_mbps": 40.0,
                    "normalized_sla_deficit": 0.0, "mean_dl_bler": 0.01,
                    "normalized_action_churn": 0.0,
                }
                for step, phase, start in ((0, "calibration", 1000), (1, "intent1_eval", 5000)):
                    conn.execute(
                        """INSERT INTO experiment_steps(
                           run_id,step,state_ts_ms,action_ts_ms,next_state_ts_ms,state_json,
                           action_json,next_state_json,reward,reward_components_json,
                           apply_success,control_latency_ms,phase)
                           VALUES('run',?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            step, start, start + 10, start + 1000, "{}", "{}",
                            "{}", 1.0, json.dumps(components), 1, 2.0, phase,
                        ),
                    )
                for ts_ms, value in ((1500, 1000.0), (5500, 20.0)):
                    for ue_id, sd in (("ue1", "0xffffff"), ("ue2", "0x123456")):
                        conn.execute(
                            "INSERT INTO ue_slice_throughput VALUES(?,'20899',1,?,?,NULL,?,0)",
                            (ts_ms, sd, ue_id, value),
                        )
                    for sd in ("0xffffff", "0x123456"):
                        conn.execute(
                            """INSERT INTO network_state(
                                 ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                               VALUES(?,'20899',1,?,1,?,0,50,0.01,NULL)""",
                            (ts_ms, sd, value),
                        )
                conn.commit()
            rows = collect_run(db)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["intent1_mean_total_dl_th_mbps"], 40.0)

    def test_controller_transition_waits_for_new_summary(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["period_ms"]["ddpg"] = 10
            cfg["ddpg"].update({
                "batch_size": 2, "replay_size": 8, "critic_learning_starts": 2,
                "learning_starts": 2, "min_effect_coverage": 0.8,
            })
            payload = {
                "policy_id": "slice-prb-guidance",
                "intent": "keep slice 0x123456 at or above 1 Mbps",
                "guidance": {
                    "control_type": "prb",
                    "preferred_ratio": {"1:ffffff": 60, "1:123456": 40},
                    "bounds": {
                        "1:ffffff": {"min_prb": 40, "max_prb": 80},
                        "1:123456": {"min_prb": 20, "max_prb": 60},
                    },
                },
                "llm_action": {"prb_ratio": {"1:ffffff": 60, "1:123456": 40}, "confidence": 0.9},
            }
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                put_policy(conn, "slice-prb-guidance", payload)
                base_ts = int(time.time() * 1000) // 100 * 100
                for sd, count in (("0xffffff", 3), ("0x123456", 2)):
                    conn.execute(
                        """INSERT INTO network_state(
                             ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                           VALUES(?,'20899',1,?,?,10,0,50,0.01,NULL)""",
                        (base_ts, sd, count),
                    )
                conn.commit()

            stop = threading.Event()

            def advance_state():
                ts_ms = base_ts + 100
                while not stop.is_set():
                    with connect_db(cfg["db_path"]) as conn:
                        for sd, count in (("0xffffff", 3), ("0x123456", 2)):
                            conn.execute(
                                """INSERT INTO network_state(
                                     ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                                   VALUES(?,'20899',1,?,?,20,0,50,0.01,NULL)""",
                                (ts_ms, sd, count),
                            )
                        for index in range(1, 6):
                            conn.execute(
                                """INSERT INTO ue_metric_provenance VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                                (ts_ms, ts_ms - 100, ts_ms, ts_ms + 1, f"ue{index}", f"0x{index:04x}",
                                 "rlc", "rlc", 10, 0, 1),
                            )
                        conn.commit()
                    ts_ms += 100
                    time.sleep(0.03)

            thread = threading.Thread(target=advance_state)
            thread.start()
            agent = DDPGAgent(cfg, seed=3)
            try:
                with patch(
                    "llm_hric.ddpg_rc_agent._apply",
                    side_effect=lambda *_: (True, {"client_latency_ms": 1.0, "response_ts_ms": int(time.time() * 1000)}),
                ):
                    run_controller(cfg, agent, "llm_guided_ddpg", True, True, "test-run", 2, phase="training")
            finally:
                stop.set()
                thread.join(2)
            with connect_db(cfg["db_path"]) as conn:
                rows = conn.execute(
                    "SELECT state_ts_ms,next_state_ts_ms,effect_coverage FROM experiment_steps WHERE run_id='test-run' ORDER BY step"
                ).fetchall()
                ticks = conn.execute(
                    "SELECT jitter_ms,state_fresh,skip_reason,action_issued FROM controller_ticks WHERE run_id='test-run'"
                ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertGreaterEqual(len(ticks), 2)
            self.assertTrue(all(row["jitter_ms"] >= 0 for row in ticks))
            self.assertGreaterEqual(sum(row["action_issued"] for row in ticks), 2)
            self.assertTrue(all(row["next_state_ts_ms"] > row["state_ts_ms"] for row in rows))
            self.assertTrue(all(row["effect_coverage"] >= 0.8 for row in rows))
            self.assertEqual(len(agent.buffer), 2)
            replay_action = float(agent.buffer.items[0]["commanded_action"][0])
            with connect_db(cfg["db_path"]) as conn:
                first_record = json.loads(conn.execute(
                    "SELECT action_json FROM experiment_steps WHERE run_id='test-run' ORDER BY step LIMIT 1"
                ).fetchone()[0])
            self.assertAlmostEqual(
                replay_action,
                float(first_record["fused_action"]["slice_a_prbs"]) / 106.0,
                places=6,
            )

    def test_ddpg_wall_clock_skips_stale_snapshot_without_reapplying(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["period_ms"]["ddpg"] = 10
            cfg["ddpg"].update({"transition_observation_ms": 10, "max_state_age_ms": 1000})
            payload = {
                "policy_id": "slice-prb-guidance",
                "intent": "prioritize slice 1:ffffff",
                "guidance": {"control_type": "prb", "preferred_ratio": {"1:ffffff": 60, "1:123456": 40}},
                "llm_action": {"prb_ratio": {"1:ffffff": 60, "1:123456": 40}, "confidence": 0.9},
            }
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                put_policy(conn, "slice-prb-guidance", payload)
                ts_ms = int(time.time() * 1000)
                for sd, count in (("0xffffff", 3), ("0x123456", 2)):
                    conn.execute(
                        """INSERT INTO network_state(
                             ts_ms,plmn,sst,sd,ue_count,dl_th_mbps,ul_th_mbps,prb_used,bler,latency_ms)
                           VALUES(?,'20899',1,?,?,10,0,50,0.01,NULL)""",
                        (ts_ms, sd, count),
                    )
                conn.commit()

            ticks = 0

            def stop_after_four_ric_ticks():
                nonlocal ticks
                ticks += 1
                if ticks >= 4:
                    raise RuntimeError("test stop")

            agent = DDPGAgent(cfg, seed=3)
            with patch(
                "llm_hric.ddpg_rc_agent._apply",
                return_value=(True, {"client_latency_ms": 1.0, "response_ts_ms": int(time.time() * 1000)}),
            ) as apply_mock:
                with self.assertRaisesRegex(RuntimeError, "test stop"):
                    run_controller(
                        cfg,
                        agent,
                        "llm_guided_ddpg",
                        True,
                        False,
                        max_steps=2,
                        health_check=stop_after_four_ric_ticks,
                    )
            self.assertEqual(ticks, 4)
            self.assertEqual(apply_mock.call_count, 1)

    def test_ddpg_warmup_uses_llm_action(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["ddpg"].update({"warmup_steps": 100, "ramp_steps": 900, "max_ddpg_weight": 0.7})
            payload = {
                "policy_id": "slice-prb-guidance",
                "guidance": {"control_type": "prb", "preferred_ratio": {"1:ffffff": 50, "1:123456": 50}},
                "llm_action": {"control_type": "prb", "prb_ratio": {"1:ffffff": 80, "1:123456": 20}, "confidence": 0.9},
            }
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                put_policy(conn, "slice-prb-guidance", payload)
            agent = DDPGAgent(cfg, cfg["ddpg"]["checkpoint"])
            action = ddpg_run_once(cfg, agent, "deploy", apply=False)
            self.assertEqual([p["dedicated_prb"] for p in action["policies"]], [80, 20])

    def test_ddpg_action_adapter_writes_policy_file(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            payload = {
                "policy_id": "slice-prb-guidance",
                "guidance": {
                    "control_type": "prb",
                    "preferred_ratio": {"1:ffffff": 20, "1:123456": 80},
                },
            }
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                put_policy(conn, "slice-prb-guidance", payload)
            agent = DDPGAgent(cfg, cfg["ddpg"]["checkpoint"])
            action = ddpg_run_once(cfg, agent, "deploy", apply=False)
            self.assertEqual([p["dedicated_prb"] for p in action["policies"]], [20, 80])
            with open(cfg["control"]["policy_file"], encoding="utf-8") as f:
                self.assertEqual(json.loads(f.read()), action)
            with connect_db(cfg["db_path"]) as conn:
                rows = conn.execute(
                    "SELECT sd, dedicated_prb, applied FROM applied_prb_policy ORDER BY sd"
                ).fetchall()
            self.assertEqual([(row["sd"], row["dedicated_prb"], row["applied"]) for row in rows], [
                ("0x123456", 80, 0),
                ("0xffffff", 20, 0),
            ])

    def test_ddpg_apply_failure_records_unapplied_action(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            payload = {
                "policy_id": "slice-prb-guidance",
                "guidance": {"control_type": "prb", "preferred_ratio": {"1:ffffff": 60, "1:123456": 40}},
            }
            with connect_db(cfg["db_path"]) as conn:
                init_schema(conn)
                put_policy(conn, "slice-prb-guidance", payload)
            agent = DDPGAgent(cfg, cfg["ddpg"]["checkpoint"])
            failure = subprocess.CalledProcessError(134, [cfg["control"]["rc_xapp"], "--once"])
            with patch("llm_hric.ddpg_rc_agent.subprocess.run", side_effect=failure):
                action = ddpg_run_once(cfg, agent, "deploy", apply=True)
            self.assertEqual([p["dedicated_prb"] for p in action["policies"]], [60, 40])
            with connect_db(cfg["db_path"]) as conn:
                applied = conn.execute("SELECT applied FROM ddpg_actions ORDER BY ts_ms DESC LIMIT 1").fetchone()[0]
            self.assertEqual(applied, 0)

    def test_monitor_writes_slice_total_throughput_fallback(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            monitor_run_once(cfg)
            with connect_db(cfg["db_path"]) as conn:
                rows = conn.execute(
                    "SELECT sd, ue_id, dl_th_mbps FROM ue_slice_throughput ORDER BY sd"
                ).fetchall()
            self.assertEqual([(row["sd"], row["ue_id"], row["dl_th_mbps"]) for row in rows], [
                ("0x123456", "slice-total", None),
                ("0xffffff", "slice-total", None),
            ])

    def test_ric_sm_writer_rejects_unknown_rnti(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {"source": "flexric_sm", "rnti_slice_map": []}
            writer = RicSmDbWriter(cfg, period_ms=1)
            try:
                writer.observe_mac(Obj(tstamp=1_000_000_000_000, ue_stats=[Obj(rnti=0x1234, dl_aggr_bytes_sdus=100)]))
                writer.flush(1001)
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                ue_count = conn.execute("SELECT COUNT(*) FROM ue_slice_throughput").fetchone()[0]
                state_count = conn.execute("SELECT COUNT(*) FROM network_state").fetchone()[0]
                active_count = conn.execute("SELECT COALESCE(SUM(ue_count),0) FROM network_state").fetchone()[0]
            self.assertEqual(ue_count, 0)
            self.assertGreater(state_count, 0)
            self.assertEqual(active_count, 0)

    def test_ric_sm_writer_keeps_unknown_rnti_in_raw_only(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {"source": "flexric_sm", "rnti_slice_map": []}
            writer = RicSmDbWriter(cfg, period_ms=1)
            try:
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_000_000_000,
                        ue_stats=[
                            Obj(
                                rnti=0x1234,
                                dl_aggr_tbs=100,
                                ul_aggr_tbs=50,
                                dl_aggr_bytes_sdus=0,
                                ul_aggr_bytes_sdus=0,
                                dl_aggr_prb=10,
                                dl_bler=0.1,
                            )
                        ],
                    )
                )
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                raw = conn.execute("SELECT rnti, ue_id, plmn, sd FROM mac_ue_stats_raw").fetchone()
                ue_count = conn.execute("SELECT COUNT(*) FROM ue_slice_throughput").fetchone()[0]
            self.assertEqual(raw["rnti"], "0x1234")
            self.assertIsNone(raw["ue_id"])
            self.assertIsNone(raw["plmn"])
            self.assertIsNone(raw["sd"])
            self.assertEqual(ue_count, 0)

    def test_ric_sm_writer_mac_delta_and_slice_aggregate(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                    {"rnti": "0x0002", "ue_id": "ue2", "plmn": "20899", "sst": 1, "sd": "0x123456"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=1)
            try:
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_000_000_000,
                        ue_stats=[
                            Obj(rnti=1, dl_aggr_bytes_sdus=1000, ul_aggr_bytes_sdus=500, dl_aggr_prb=10, dl_bler=0.1),
                            Obj(rnti=2, dl_aggr_bytes_sdus=2000, ul_aggr_bytes_sdus=1000, dl_aggr_prb=20, dl_bler=0.2),
                        ],
                    )
                )
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_001_000_000,
                        ue_stats=[
                            Obj(rnti=1, dl_aggr_bytes_sdus=2_001_000, ul_aggr_bytes_sdus=1_000_500, dl_aggr_prb=40, dl_bler=0.1),
                            Obj(rnti=2, dl_aggr_bytes_sdus=1_002_000, ul_aggr_bytes_sdus=501_000, dl_aggr_prb=35, dl_bler=0.2),
                        ],
                    )
                )
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                ue_rows = conn.execute(
                    "SELECT ue_id, sd, dl_th_mbps, ul_th_mbps FROM ue_slice_throughput WHERE dl_th_mbps > 0 ORDER BY ue_id"
                ).fetchall()
                state_rows = conn.execute(
                    "SELECT sd, ue_count, dl_th_mbps, prb_used, bler FROM network_state WHERE dl_th_mbps > 0 ORDER BY sd"
                ).fetchall()
            self.assertEqual(len(ue_rows), 2)
            self.assertAlmostEqual(ue_rows[0]["dl_th_mbps"], 16.0, places=3)
            self.assertAlmostEqual(ue_rows[1]["dl_th_mbps"], 8.0, places=3)
            self.assertEqual([(row["sd"], row["ue_count"]) for row in state_rows], [("0x123456", 1), ("0xffffff", 1)])
            self.assertEqual([(row["sd"], row["prb_used"]) for row in state_rows], [("0x123456", 15.0), ("0xffffff", 30.0)])
            with connect_db(cfg["db_path"]) as conn:
                raw_count = conn.execute("SELECT COUNT(*) FROM mac_ue_stats_raw").fetchone()[0]
                summary_ts = conn.execute("SELECT COUNT(DISTINCT ts_ms) FROM network_state").fetchone()[0]
            self.assertEqual(raw_count, 4)
            self.assertGreaterEqual(summary_ts, 1)

    def test_ric_sm_writer_summarizes_rlc_queue_gauge_and_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=1000)
            try:
                for ts_us, counter, queue_bytes in (
                    (1_000_000_000_000, 0, 100),
                    (1_000_001_000_000, 1000, 500),
                ):
                    writer.observe_mac(Obj(
                        tstamp=ts_us,
                        ue_stats=[Obj(
                            rnti=1, dl_aggr_bytes_sdus=counter, ul_aggr_bytes_sdus=0,
                            dl_aggr_prb=counter, dl_bler=0.05, wb_cqi=12,
                        )],
                    ))
                    writer.observe_bearers("rlc", Obj(
                        tstamp=ts_us,
                        rb_stats=[Obj(
                            rnti=1, rbid=1, txsdu_bytes=counter, rxsdu_bytes=0,
                            txbuf_occ_bytes=queue_bytes,
                        )],
                    ))
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                raw = conn.execute(
                    "SELECT txbuf_occ_bytes FROM rlc_rb_stats_raw ORDER BY ts_ms DESC LIMIT 1"
                ).fetchone()
                summary = conn.execute(
                    """SELECT dl_buffer_bytes,wb_cqi,bler,channel_valid FROM network_state
                       WHERE sd='0xffffff' ORDER BY ts_ms DESC LIMIT 1"""
                ).fetchone()
            self.assertEqual(raw["txbuf_occ_bytes"], 500)
            self.assertEqual(summary["dl_buffer_bytes"], 500)
            self.assertEqual(summary["wb_cqi"], 12)
            self.assertAlmostEqual(summary["bler"], 0.05)
            self.assertEqual(summary["channel_valid"], 1)

    def test_ric_sm_writer_preserves_jittered_indication_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=100)
            try:
                for ts_ms, counter in ((1_000, 0), (1_109, 109_000), (1_218, 218_000)):
                    writer.observe_mac(Obj(
                        tstamp=ts_ms,
                        ue_stats=[Obj(rnti=1, dl_aggr_bytes_sdus=counter, ul_aggr_bytes_sdus=0, dl_aggr_prb=counter)],
                    ))
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                rows = conn.execute(
                    "SELECT ts_ms,window_start_ms,window_end_ms FROM ue_metric_provenance ORDER BY ts_ms"
                ).fetchall()
            self.assertEqual(
                [(row["window_start_ms"], row["window_end_ms"]) for row in rows],
                [(900, 1000), (1000, 1109), (1109, 1218)],
            )

    def test_ric_sm_writer_pdcp_overrides_mac_throughput(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=1)
            try:
                writer.observe_mac(Obj(tstamp=1_000_000_000_000, ue_stats=[Obj(rnti=1, dl_aggr_bytes_sdus=0, ul_aggr_bytes_sdus=0)]))
                writer.observe_mac(Obj(tstamp=1_000_001_000_000, ue_stats=[Obj(rnti=1, dl_aggr_bytes_sdus=1_000_000, ul_aggr_bytes_sdus=500_000)]))
                writer.observe_bearers("pdcp", Obj(tstamp=1_000_000_000_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=0, rxsdu_bytes=0)]))
                writer.observe_bearers("pdcp", Obj(tstamp=1_000_001_000_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=2_000_000, rxsdu_bytes=1_000_000)]))
                writer.flush(1_000_001_000)
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                row = conn.execute(
                    "SELECT dl_th_mbps, ul_th_mbps FROM ue_slice_throughput WHERE dl_th_mbps IS NOT NULL ORDER BY ts_ms DESC LIMIT 1"
                ).fetchone()
            self.assertAlmostEqual(row["dl_th_mbps"], 16.0, places=3)
            self.assertAlmostEqual(row["ul_th_mbps"], 8.0, places=3)

    def test_ric_sm_writer_derives_summary_from_raw_with_pdcp_priority(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=1000)
            try:
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_000_000_000,
                        ue_stats=[
                            Obj(
                                rnti=1,
                                dl_aggr_tbs=0,
                                ul_aggr_tbs=0,
                                dl_aggr_bytes_sdus=0,
                                ul_aggr_bytes_sdus=0,
                                dl_aggr_prb=0,
                                dl_bler=0.1,
                            )
                        ],
                    )
                )
                writer.observe_bearers("rlc", Obj(tstamp=1_000_000_000_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=0, rxsdu_bytes=0)]))
                writer.observe_bearers("pdcp", Obj(tstamp=1_000_000_000_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=0, rxsdu_bytes=0)]))
                writer.observe_bearers("rlc", Obj(tstamp=1_000_000_500_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=1_000_000, rxsdu_bytes=500_000)]))
                writer.observe_bearers("pdcp", Obj(tstamp=1_000_000_500_000, rb_stats=[Obj(rnti=1, rbid=1, txsdu_bytes=2_000_000, rxsdu_bytes=1_000_000)]))
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_001_000_000,
                        ue_stats=[
                            Obj(
                                rnti=1,
                                dl_aggr_tbs=500_000,
                                ul_aggr_tbs=250_000,
                                dl_aggr_bytes_sdus=500_000,
                                ul_aggr_bytes_sdus=250_000,
                                dl_aggr_prb=40,
                                dl_bler=0.2,
                            )
                        ],
                    )
                )
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                raw_pdcp = conn.execute("SELECT COUNT(*) FROM pdcp_rb_stats_raw").fetchone()[0]
                row = conn.execute(
                    "SELECT ts_ms, dl_th_mbps, ul_th_mbps FROM ue_slice_throughput WHERE dl_th_mbps IS NOT NULL ORDER BY ts_ms DESC LIMIT 1"
                ).fetchone()
                state = conn.execute(
                    "SELECT prb_used, bler FROM network_state WHERE dl_th_mbps > 0 ORDER BY ts_ms DESC LIMIT 1"
                ).fetchone()
            self.assertEqual(raw_pdcp, 2)
            self.assertEqual(row["ts_ms"] % 1000, 0)
            self.assertAlmostEqual(row["dl_th_mbps"], 32.0, places=3)
            self.assertAlmostEqual(row["ul_th_mbps"], 16.0, places=3)
            self.assertEqual(state["prb_used"], 40.0)
            self.assertAlmostEqual(state["bler"], 0.2, places=3)

    def test_ric_sm_writer_uses_mac_tbs_fallback_and_ignores_counter_reset(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            cfg["monitor"] = {
                "source": "flexric_sm",
                "rnti_slice_map": [
                    {"rnti": "0x0001", "ue_id": "ue1", "plmn": "20899", "sst": 1, "sd": "0xffffff"},
                ],
            }
            writer = RicSmDbWriter(cfg, period_ms=1000)
            try:
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_000_000_000,
                        ue_stats=[Obj(rnti=1, dl_aggr_tbs=0, ul_aggr_tbs=0, dl_aggr_bytes_sdus=0, ul_aggr_bytes_sdus=0, dl_aggr_prb=0, dl_bler=0.1)],
                    )
                )
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_001_000_000,
                        ue_stats=[Obj(rnti=1, dl_aggr_tbs=1_000_000, ul_aggr_tbs=500_000, dl_aggr_bytes_sdus=0, ul_aggr_bytes_sdus=0, dl_aggr_prb=10, dl_bler=0.1)],
                    )
                )
                writer.observe_mac(
                    Obj(
                        tstamp=1_000_002_000_000,
                        ue_stats=[Obj(rnti=1, dl_aggr_tbs=10, ul_aggr_tbs=5, dl_aggr_bytes_sdus=0, ul_aggr_bytes_sdus=0, dl_aggr_prb=1, dl_bler=0.1)],
                    )
                )
            finally:
                writer.close()
            with connect_db(cfg["db_path"]) as conn:
                rows = conn.execute(
                    "SELECT ts_ms, dl_th_mbps, prb_used FROM network_state ORDER BY ts_ms"
                ).fetchall()
            positive = [row for row in rows if row["dl_th_mbps"] and row["dl_th_mbps"] > 0]
            self.assertEqual(len(positive), 1)
            self.assertAlmostEqual(positive[0]["dl_th_mbps"], 8.0, places=3)
            self.assertEqual([row["prb_used"] for row in rows if row["prb_used"] and row["prb_used"] < 0], [])


if __name__ == "__main__":
    unittest.main()
