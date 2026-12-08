"""Regression tests for the real-data intervention protocols."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .chaosnli_experiment import partitions, reviewed_risk, vote_panels, vote_risk
from .demo import demo_cases
from .policy import evaluate
from .research_data import Claim, NLIExample, Subclaim, load_chaosnli, load_wice
from .wice_experiment import contexts


class ResearchTests(unittest.TestCase):
    def test_vote_panels_partition_counts_without_replacement(self):
        counts = np.array([53, 40, 7])
        review, evaluation = vote_panels(counts, np.random.default_rng(42))
        np.testing.assert_array_equal(review + evaluation, counts)
        self.assertEqual(sum(review), 50)
        self.assertEqual(sum(evaluation), 50)
        prior = np.array([0.3, 0.6, 0.1])
        direct = vote_risk(prior, evaluation)
        self.assertTrue(0 <= direct <= 1)
        self.assertTrue(0 <= reviewed_risk(prior, review, evaluation, 3) <= 1)

    def test_premise_group_is_not_split(self):
        items = [NLIExample(f"{i}-{j}", f"premise {i}", f"hypothesis {j}", (50, 25, 25))
                 for i in range(10) for j in range(2)]
        base, train, test = [{item.group for item in part} for part in partitions(items, 42)]
        self.assertFalse(base & train or train & test or test & base)

    def test_oracle_and_lexical_retrieval_share_initial_input(self):
        evidence = ("The red store was quiet.", "The store was on May Street.", "The sky was blue.")
        part = Subclaim("The red store was on May Street.", 2, ((1,),))
        claim = Claim("example", 2, evidence, (part,))
        oracle = contexts(claim, part, initial=0, extra=1, mode="oracle")
        lexical = contexts(claim, part, initial=0, extra=1, mode="lexical")
        self.assertEqual(oracle[0], lexical[0])
        self.assertNotEqual(oracle[0], oracle[1])
        no_gold = Subclaim(part.text, 0, ())
        self.assertEqual(contexts(claim, no_gold, 0, 1, "oracle"), [oracle[0], oracle[0]])

    def test_fixed_split_rejects_overlapping_groups(self):
        cases = list(demo_cases("qa", 4, 42))
        with self.assertRaisesRegex(ValueError, "groups overlap"):
            evaluate(cases[:3], [0], {"retrieve": 0.06, "clarify": 0.12}, test_cases=cases[3:])

    def test_read_native_formats(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data" / "entailment_retrieval"
            data = {
                "claim": {"meta": {"id": "test1"}, "label": "supported", "evidence": ["Red"]},
                "subclaim": {"meta": {"id": "test1-0"}, "label": "supported", "claim": "Red",
                             "evidence": ["Red"], "supporting_sentences": [[0]]},
            }
            for kind, row in data.items():
                target = source / kind / "test.jsonl"
                target.parent.mkdir(parents=True)
                target.write_text(json.dumps(row) + "\n", encoding="utf-8")
            claim, = load_wice(root, "test")
            self.assertEqual(claim.subclaims[0].evidence_sets, ((0,),))

            target = root / "chaos.jsonl"
            target.write_text(json.dumps({
                "uid": "q1", "label_count": [60, 40, 0], "label_counter": {"e": 60, "n": 40},
                "example": {"premise": "Red", "hypothesis": "Blue"},
            }) + "\n", encoding="utf-8")
            example, = load_chaosnli(target)
            self.assertEqual(example.votes, (60, 40, 0))


if __name__ == "__main__":
    unittest.main()
