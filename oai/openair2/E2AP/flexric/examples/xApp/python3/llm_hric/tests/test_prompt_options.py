import unittest

from llm_hric.llm_guidance_service import (_OPTION_STATE, build_prompt, confirm_option, extract_option_action, prb_options,
                                          prompt_state, rebuild_prompt)

CATALOG = [
    {"plmn": "20899", "sst": 1, "sd": "0xffffff"},
    {"plmn": "20899", "sst": 1, "sd": "0x123456"},
]
STATE = [{"start_ts_ms": 0, "end_ts_ms": 10000, "available": True, "slices": []}]


class PromptOptionsTest(unittest.TestCase):
    def test_default_options_cover_both_directions(self):
        opts = prb_options({}, CATALOG)
        self.assertEqual([o["id"] for o in opts],
                         ["strong_1:ffffff", "moderate_1:ffffff", "balanced", "moderate_1:123456", "strong_1:123456"])
        for o in opts:
            a, b = o["bounds"]["1:ffffff"], o["bounds"]["1:123456"]
            self.assertEqual(a["min_prb"] + b["max_prb"], 100)
            self.assertEqual(a["max_prb"] + b["min_prb"], 100)
            self.assertEqual(sum(o["ratio"].values()), 100)
            self.assertTrue(a["min_prb"] <= o["ratio"]["1:ffffff"] <= a["max_prb"])

    def test_reversed_order(self):
        opts = prb_options({"llm": {"prb_options_order": "reversed"}}, CATALOG)
        self.assertEqual(opts[0]["id"], "strong_1:123456")

    def test_prompt_lists_every_option_and_no_numeric_example(self):
        opts = prb_options({}, CATALOG)
        prompt = build_prompt("prioritize slice 1:123456", STATE, CATALOG, 0, {}, "options", opts)
        for o in opts:
            self.assertIn(o["text"], prompt)
        self.assertIn('"priority_slice"', prompt)
        self.assertNotIn('"prb_ratio"', prompt)

    def test_extract_option(self):
        opts = prb_options({}, CATALOG)
        act = extract_option_action({"option": "moderate_1:123456", "confidence": 0.7, "reason": "b first"}, opts)
        self.assertEqual(act["option"], "moderate_1:123456")
        self.assertEqual(act["bounds"]["1:123456"], {"min_prb": 55, "max_prb": 65})
        self.assertEqual(act["prb_ratio"], {"1:ffffff": 40, "1:123456": 60})
        with self.assertRaises(ValueError):
            extract_option_action({"option": "strong_A"}, opts)

    def test_extract_factorized_choice(self):
        opts = prb_options({}, CATALOG)
        self.assertEqual(extract_option_action({"priority_slice": "1:ffffff", "strength": "strong"}, opts)["option"], "strong_1:ffffff")
        self.assertEqual(extract_option_action({"priority_slice": "none", "strength": "strong"}, opts)["option"], "balanced")
        with self.assertRaises(ValueError):
            extract_option_action({"priority_slice": "1:999999", "strength": "strong"}, opts)

    def test_confirm_option_needs_two_rounds_within_an_intent(self):
        _OPTION_STATE.clear()
        self.assertEqual(confirm_option(1, "strong_1:123456"), ("strong_1:123456", False))  # first after intent: at once
        self.assertEqual(confirm_option(1, "strong_1:ffffff"), ("strong_1:123456", True))   # single flip held
        self.assertEqual(confirm_option(1, "strong_1:123456"), ("strong_1:123456", False))
        self.assertEqual(confirm_option(1, "moderate_1:123456"), ("strong_1:123456", True))
        self.assertEqual(confirm_option(1, "moderate_1:123456"), ("moderate_1:123456", False))  # confirmed
        self.assertEqual(confirm_option(2, "strong_1:ffffff"), ("strong_1:ffffff", False))  # new intent: at once

    def test_logged_dynamic_parts_rebuild_the_exact_prompt(self):
        state = [{"start_ts_ms": 1000, "end_ts_ms": 11000, "available": True, "slices": [
            {"key": "1:ffffff", "available": True, "ue_count": 3, "mean_dl_th_mbps": 41.2345, "mean_prb_usage_share": 0.447,
             "mean_dl_buffer_bytes": 1.5e8},
            {"key": "1:123456", "available": True, "ue_count": 2, "mean_dl_th_mbps": 52.1, "mean_prb_usage_share": 0.553,
             "mean_dl_buffer_bytes": 1e8}]}]
        cfg = {"slice_catalog": CATALOG}
        intent = "prioritize slice 1:123456, keep slice 1:ffffff at or above 29 Mbps."
        cons = {"bounds": {"1:123456": {"min_prb": 55, "max_prb": 65}}}
        for version, pc in (("v1", {}), ("v1", cons), ("v2", cons), ("options", {})):
            opts = prb_options(cfg, CATALOG) if version == "options" else None
            original = build_prompt(intent, state, CATALOG, 0, pc, version, opts)
            record = {"intent": intent, "prompt_version": version, "prompt_constraints": pc, "priority_min_gap_prb": 0,
                      "state": prompt_state(state, CATALOG, version)}
            self.assertEqual(rebuild_prompt(record, cfg), original, version)


if __name__ == "__main__":
    unittest.main()
