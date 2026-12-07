import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from llm_hric.config import load_config
from llm_hric.llm_guidance_service import ensure_seed_intent
from llm_hric.experiments.collect_control_timing import build_test_intent


class TimingIntentTests(unittest.TestCase):
    def test_opposite_intents_change_final_policy_even_with_equal_llm_output(self):
        from llm_hric.tests.test_services import base_cfg
        from llm_hric.llm_guidance_service import run_once
        from llm_hric.ddpg_rc_agent import DDPGAgent, run_once as act
        with tempfile.TemporaryDirectory() as tmp:
            cfg = base_cfg(Path(tmp))
            agent = DDPGAgent(cfg)
            keys = ['1:ffffff', '1:123456']
            outputs = []
            for priority, protected in (keys, keys[::-1]):
                policy = {'priority_slice': priority, 'protected_slice': protected,
                          'priority_min_ratio': 55, 'sla_floor_mbps': 20,
                          'bounds': {priority: {'min_prb': 55, 'max_prb': 65},
                                     protected: {'min_prb': 35, 'max_prb': 45}}}
                payload = build_test_intent(cfg, {'policies': {'intent_1': policy}}, 'intent_1')
                client = Mock()
                client.complete.return_value = {'action': {'prb_ratio': dict.fromkeys(keys, 50)}}
                with patch('llm_hric.llm_guidance_service.cached_llm_client', return_value=client):
                    guidance = run_once(cfg, payload)
                self.assertEqual(guidance['guidance']['preferred_ratio'], dict.fromkeys(keys, 50))
                command = act(cfg, agent, 'deploy', apply=False)
                ratios = {p['sd']: p['dedicated_prb'] for p in command['policies']}
                self.assertGreater(ratios['0x' + priority.split(':')[1]], 50)
                outputs.append(ratios)
            self.assertNotEqual(outputs[0], outputs[1])

    def test_explicit_intent_replaces_old_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config()
            cfg['db_path'] = str(Path(tmp) / 'db.sqlite3')
            old = ensure_seed_intent(cfg, 'test', 'prioritize slice 1:ffffff')
            new = ensure_seed_intent(cfg, 'test', 'prioritize slice 1:123456', replace=True)
            self.assertGreater(new['_version'], old['_version'])
            self.assertEqual(new['intent'], 'prioritize slice 1:123456')
            again = ensure_seed_intent(cfg, 'test', new['intent'], replace=True)
            self.assertEqual(again['_version'], new['_version'])

    def test_profile_direction_and_floor_are_preserved(self):
        cfg = load_config()
        policy = {'priority_slice': '1:ffffff', 'protected_slice': '1:123456',
                  'priority_min_ratio': 55, 'sla_floor_mbps': 21.95136,
                  'bounds': {'1:ffffff': {'min_prb': 55, 'max_prb': 65},
                             '1:123456': {'min_prb': 35, 'max_prb': 45}}}
        profile = {'policies': {'intent_1': policy}}
        payload = build_test_intent(cfg, profile, 'intent_1')
        self.assertEqual(payload['scope']['policy_constraints'], policy)
        self.assertIn('21.95136', payload['intent'])
        bad = copy.deepcopy(profile)
        bad['policies']['intent_1']['bounds']['1:ffffff']['min_prb'] = 40
        with self.assertRaises(ValueError):
            build_test_intent(cfg, bad, 'intent_1')
