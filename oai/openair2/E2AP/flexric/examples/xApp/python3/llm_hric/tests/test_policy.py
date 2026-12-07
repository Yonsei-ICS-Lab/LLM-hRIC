import json
import unittest

from llm_hric.policy import policy_from_ratios, validate_prb_policy, write_prb_policy_file


class PolicyTest(unittest.TestCase):
    def test_validate_prb_policy_accepts_multiple_snssai(self):
        import tempfile
        from pathlib import Path

        policy = validate_prb_policy(
            {
                "policies": [
                    {"plmn": "20899", "sst": 1, "sd": "0xffffff", "min_prb": 0, "max_prb": 100, "dedicated_prb": 80},
                    {"plmn": "20899", "sst": 1, "sd": "0x123456", "min_prb": 0, "max_prb": 100, "dedicated_prb": 20},
                ]
            }
        )
        self.assertEqual(policy["policies"][0]["sd"], "0xffffff")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "policy.json"
            write_prb_policy_file(str(out), policy)
            self.assertEqual(json.loads(out.read_text()), policy)

    def test_validate_prb_policy_rejects_invalid_ratio(self):
        with self.assertRaises(ValueError):
            validate_prb_policy(
                {
                    "policies": [
                        {"plmn": "20899", "sst": 1, "sd": "0xffffff", "min_prb": 30, "max_prb": 100, "dedicated_prb": 20}
                    ]
                }
            )

    def test_policy_from_ratios_fills_catalog(self):
        policy = policy_from_ratios(
            [{"plmn": "20899", "sst": 1, "sd": "0xffffff"}, {"plmn": "20899", "sst": 1, "sd": "0x123456"}],
            {"1:ffffff": 60, "1:123456": 40},
        )
        self.assertEqual([p["dedicated_prb"] for p in policy["policies"]], [60, 40])


if __name__ == "__main__":
    unittest.main()
