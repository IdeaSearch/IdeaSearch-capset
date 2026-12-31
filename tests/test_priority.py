import json
import unittest
from unittest.mock import patch

from library import rollout
from scripts import run, run2


def small_rollout(priority, dimension, threshold, timeout, start):
    return rollout(priority, 3, threshold, timeout, start)


class PriorityTests(unittest.TestCase):
    def test_bad_candidates_are_rejected(self):
        for module in (run, run2):
            for body in ("raise ValueError('bad')", "return float('nan')",
                         "return float('inf')", "return 'invalid'"):
                with self.subTest(module=module.__name__, body=body), patch.object(
                    module, "rollout", small_rollout
                ):
                    score, info = module.evaluate("def priority(*args): " + body)
                    self.assertEqual(score, 0)
                    self.assertFalse(json.loads(info)["success"])

    def test_candidate_helpers_and_valid_zero_priority(self):
        for module in (run, run2):
            with patch.object(module, "rollout", small_rollout):
                _, info = module.evaluate("def helper(): return 0\ndef priority(*args): return helper()")
                self.assertTrue(json.loads(info)["success"])
                self.assertEqual(json.loads(info)["max_capset_size"], 8)
