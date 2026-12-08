"""Regression tests for the decision layer and CEBaB replay."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .adapter import decision_inputs
from .demo import demo_cases
from .export_cebab import review_losses
from .policy import Candidate, LossPolicy, allocate, evaluate, split_cases
from .records import Case, read_cases, write_cases


class DecisionTests(unittest.TestCase):
    def test_group_split_and_jsonl_round_trip(self):
        cases = list(demo_cases("qa", 30, 42))
        train, test = split_cases(cases, 0.3, 42)
        self.assertFalse({case.group for case in train} & {case.group for case in test})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            write_cases(path, cases)
            self.assertEqual(read_cases(path), cases)

    def test_allocator_does_not_double_spend_or_cross_budget(self):
        choices = [
            [Candidate("predict", 1, 0), Candidate("verify:food", 0.4, 0.1),
             Candidate("clarify:food", 0.2, 0.2)],
            [Candidate("predict", 1, 0), Candidate("verify:food", 0.6, 0.1)],
        ]
        self.assertEqual(allocate(choices, 0), ["predict", "predict"])
        self.assertEqual(allocate(choices, 0.2), ["verify:food", "verify:food"])
        self.assertEqual(allocate([[Candidate("predict", 0.9, 0),
                                   Candidate("abstain", 0.3, 0)]], 0), ["abstain"])

    def test_test_losses_cannot_change_policy_estimates(self):
        train, test = split_cases(list(demo_cases("qa", 30, 42)), 0.3, 42)
        policy = LossPolicy("joint", {"retrieve": 0.06, "clarify": 0.12}, None)
        policy.fit(train)
        case = test[0]
        changed = Case(case.id, case.group, case.confidence, case.concepts,
                       {action: 1 - loss for action, loss in case.losses.items()})
        self.assertEqual(policy.candidates(case), policy.candidates(changed))

    def test_adapter_and_worker_disjoint_review(self):
        outputs = {
            "logits": [[0.2, -0.2]],
            "disagreement": [[0.02]],
            "ambiguity": [[0.7]],
            "credal_lower": [[0.1]],
            "credal_upper": [[0.4]],
        }
        weights = np.array([[-1], [1]])
        [(confidence, concepts)] = list(decision_inputs(outputs, weights, ["food"]))
        self.assertGreater(confidence, 0.5)
        self.assertEqual(concepts["food"].sensitivity, 2)
        row = {
            "review_workers": "{'a': '5', 'b': '5'}",
            "food_aspect_validation_workers": "{'a': 'Negative', 'c': 'Positive', 'd': 'unknown'}",
        }
        losses = review_losses(row, np.array([0.2, -0.2]), np.array([0.3]),
                               weights, np.array([0.5, -0.5]), ["food"], "binary")
        self.assertEqual(losses, {"predict": 1.0, "verify:food": 0.5})

    def test_end_to_end_metrics_and_decisions(self):
        for task, action in (("qa", "retrieve"), ("sentiment", "verify")):
            with self.subTest(task=task):
                report = evaluate(list(demo_cases(task, 30, 42)), [0, 0.15],
                                  {action: 0.06, "clarify": 0.12}, include_decisions=True)
                self.assertEqual(report["test_cases"], 18)
                for policies in report["policies"].values():
                    self.assertEqual(policies[0]["mean_loss"], report["always_predict"]["mean_loss"])
                    self.assertEqual(len(policies[1]["decisions"]), 18)
                    self.assertLessEqual(policies[1]["intervention_spend"], 0.15 + 1e-12)


if __name__ == "__main__":
    unittest.main()
