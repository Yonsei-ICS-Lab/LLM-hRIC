import json
import csv
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from llm_hric.rc_actuator import apply_policy, RcActuatorError
from llm_hric.control_timing import finalize_timing, summarize, main, emit_stage, observation_logger
from llm_hric.schema import init_schema


class StageEventTests(unittest.TestCase):
    def test_timing_markers_preserve_exact_timestamps(self):
        logger = MagicMock()
        emit_stage(logger, "run", "id", "decision_start", mono_ns=100, wall_ns=200)
        row = json.loads(logger.info.call_args.args[1])
        self.assertEqual(row["event"], "decision_start(T0)")
        self.assertEqual(row["mono_ns"], 100)
        self.assertNotIn("timing_points", row)
        self.assertNotIn("timing_marker", row)
        emit_stage(logger, "run", "id", "decision_done", mono_ns=110)
        self.assertEqual(json.loads(logger.info.call_args.args[1])["event"], "decision_done(T1)")
        emit_stage(logger, "run", "id", "actuator_request_done",
                   response={f"t{i}_ns": i * 100 for i in range(2, 6)})
        row = json.loads(logger.info.call_args.args[1])
        self.assertEqual(row["event"], "actuator_request_done(T5)")
        self.assertEqual(row["mono_ns"], 500)
        emit_stage(logger, "run", "id", "actuator_request_done", response={})
        self.assertEqual(json.loads(logger.info.call_args.args[1])["event"], "actuator_request_done")

    def test_events_visible_before_control_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stages.log"
            logger = observation_logger(path)
            try:
                self.assertIs(logger, observation_logger(path))
                self.assertEqual(len(logger.handlers), 1)
                emit_stage(logger, "run", "control", "observation_read_done", mono_ns=123)
                first = json.loads(path.read_text())
                self.assertEqual(first["mono_ns"], 123)
                self.assertGreater(first["wall_ns"], 0)
                emit_stage(logger, "run", "control", "actuator_request_done", success=False)
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), 2)
                self.assertEqual({row["control_id"] for row in rows}, {"control"})
                self.assertFalse(rows[-1]["success"])
                emit_stage(None, "run", "control", "disabled")
                self.assertEqual(len(path.read_text().splitlines()), 2)
            finally:
                for handler in logger.handlers[:]:
                    handler.close()
                    logger.removeHandler(handler)


class TimingSummaryTests(unittest.TestCase):
    def trace(self):
        return {**{f"t{i}_ns": 1000000 * (i + 1) for i in range(6)},
                "status": "APPLIED_ACK", "success": True}

    def test_complete_trace(self):
        trace = self.trace()
        finalize_timing(trace)
        self.assertTrue(trace["valid"])
        self.assertEqual(trace["response_time_ms"], 5.0)

    def test_missing_t4_and_failure_excluded(self):
        traces = []
        for key, value in (("t4_ns", 0), ("success", False), ("status", "UNVERIFIED_ACK")):
            trace = self.trace()
            trace[key] = value
            finalize_timing(trace)
            self.assertFalse(trace["valid"])
            traces.append(trace)
        self.assertIsNone(summarize(traces)["mean_ms"])

    def test_out_of_order_local_timestamps_rejected(self):
        trace = self.trace()
        trace["t3_ns"] = trace["t2_ns"] - 1
        finalize_timing(trace)
        self.assertFalse(trace["valid"])

    def test_summary_keeps_failures_in_denominator(self):
        good = self.trace()
        bad = self.trace()
        bad["success"] = False
        finalize_timing(good)
        finalize_timing(bad)
        stats = summarize([good, bad])
        self.assertEqual(stats["valid_samples"], 1)
        self.assertEqual(stats["apply_success_rate"], 0.5)
        self.assertEqual(stats["p99_ms"], 5.0)

    def test_export_filters_run_and_preserves_integer_nanoseconds(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "test.sqlite3")
            output = str(Path(directory) / "result.csv")
            trace = self.trace()
            trace.update(run_id="wanted", control_id="a" * 32)
            with sqlite3.connect(db) as conn:
                init_schema(conn)
                for run_id in ("wanted", "other"):
                    conn.execute("INSERT INTO control_measurements VALUES (?,?,?,?,?)",
                                 (run_id, run_id, 1, 1, json.dumps(trace)))
            with patch("sys.argv", ["timing", "--db", db, "--output", output, "--run-id", "wanted"]), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                main()
            self.assertEqual(json.loads(stdout.getvalue())["valid_samples"], 1)
            with open(output, newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["t0_ns"], "1000000")


class ControlTimingTests(unittest.TestCase):
    def call(self, response):
        client = MagicMock()
        client.recv.return_value = (json.dumps(response) + "\n").encode()
        with patch("llm_hric.rc_actuator.socket.socket") as factory:
            factory.return_value.__enter__.return_value = client
            result = apply_policy("/unused", "/policy.json", request_id="a" * 32)
        sent = json.loads(client.sendall.call_args.args[0])
        self.assertEqual(sent["request_id"], "a" * 32)
        return result

    def test_preserves_request_id_and_records_controller_receive_time(self):
        result = self.call({"request_id": "a" * 32, "success": True})
        self.assertGreater(result["t5_ns"], 0)
        self.assertGreater(result["t5_wall_ns"], 0)

    def test_failure_keeps_receive_timestamp(self):
        with self.assertRaises(RcActuatorError) as caught:
            self.call({"request_id": "a" * 32, "success": False, "status": "MAC_REJECTED"})
        self.assertGreater(caught.exception.response["t5_ns"], 0)
        self.assertEqual(caught.exception.response["status"], "MAC_REJECTED")

    def test_mismatch_is_not_a_matched_response(self):
        with self.assertRaises(RcActuatorError):
            self.call({"request_id": "b" * 32, "success": True})


if __name__ == "__main__":
    unittest.main()
