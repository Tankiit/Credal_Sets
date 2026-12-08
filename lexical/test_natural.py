"""Tests for the human-authored natural-edit cohort builder."""

import json
import tempfile
import unittest
from pathlib import Path

from lexical import natural


def pair(edit_id="2027000001", original_id="2027", aspect="food", goal="Positive",
         old="The food was good.", new="The food was great.",
         old_concepts=None, new_concepts=None, old_label=3, new_label=4):
    return natural.NaturalPair(
        edit_id=edit_id,
        original_id=original_id,
        aspect=aspect,
        goal=goal,
        original_text=old,
        edited_text=new,
        original_label=old_label,
        edited_label=new_label,
        original_concepts=old_concepts
        if old_concepts is not None
        else [1, 0, 0, 0, 0, 0, 0, 0],
        edited_concepts=new_concepts
        if new_concepts is not None
        else [1, 0, 0, 0, 0, 0, 0, 0],
    )


LEX = {"good", "great", "bad", "terrible", "nasty"}
SCALES = {"s1": {"good": 0.0, "great": 1.0, "bad": 0.0, "terrible": 1.0}}


class FunnelTest(unittest.TestCase):
    def test_same_polarity_covered_item(self):
        record = natural.funnel_pair(pair(), LEX, SCALES, exclude_sources=set())
        self.assertIsNone(record["stage"])
        row = record["item"]
        self.assertEqual(row["item_id"], "nat-2027000001")
        self.assertEqual(row["source_id"], "2027")
        self.assertEqual(row["aspect"], "food")
        self.assertEqual(row["polarity_a"], "pos")
        self.assertEqual(row["polarity_b"], "pos")
        self.assertEqual(row["polarity"], "pos")
        self.assertEqual(row["family"], "good-great")
        self.assertEqual(row["word_a"], "good")
        self.assertEqual(row["word_b"], "great")
        self.assertEqual(row["start"], 13)
        self.assertEqual(row["end"], 17)
        self.assertEqual(row["anchor"], "good")
        self.assertEqual(row["a"], "The food was good.")
        self.assertEqual(row["b"], "The food was great.")
        self.assertEqual(row["label_a"], 3)
        self.assertEqual(row["label_b"], 4)
        self.assertEqual(row["split"], "test")
        self.assertTrue(row["scale_covered"])

    def test_reversal_item_marks_different_polarities(self):
        record = natural.funnel_pair(
            pair(
                new="The food was bad.",
                old_concepts=[1, 0, 0, 0, 0, 0, 0, 0],
                new_concepts=[0, 1, 0, 0, 0, 0, 0, 0],
                new_label=1,
            ),
            LEX,
            SCALES,
            exclude_sources=set(),
        )
        self.assertIsNone(record["stage"])
        row = record["item"]
        self.assertEqual(row["polarity_a"], "pos")
        self.assertEqual(row["polarity_b"], "neg")
        self.assertFalse(row["scale_covered"])
        self.assertIn("reversal", row["edit_class"])

    def test_multi_token_or_non_replacement_fails(self):
        for old, new in (
            ("The food was good.", "The food was very good."),  # insert
            ("The food was good.", "The food was."),  # delete
            ("Good food. Bad service.", "Great food. Poor service."),  # two ops
            ("The food was good.", "The food was good!!"),  # punctuation op
        ):
            record = natural.funnel_pair(pair(old=old, new=new), LEX, SCALES, set())
            self.assertEqual(record["stage"], "single_token", (old, new))

    def test_non_adjective_endpoint_fails(self):
        record = natural.funnel_pair(
            pair(new="The food was eaten."), LEX, SCALES, set()
        )
        self.assertEqual(record["stage"], "adjective_endpoints")

    def test_non_food_service_aspect_counted_then_excluded(self):
        record = natural.funnel_pair(
            pair(aspect="ambiance"), LEX, SCALES, set()
        )
        self.assertEqual(record["stage"], "aspect_scope")

    def test_unannotated_endpoint_fails(self):
        record = natural.funnel_pair(
            pair(
                old_concepts=[0, 0, 0, 0, 0, 0, 0, 0],
                new_concepts=[1, 0, 0, 0, 0, 0, 0, 0],
            ),
            LEX,
            SCALES,
            set(),
        )
        self.assertEqual(record["stage"], "annotated_both")

    def test_excluded_source(self):
        record = natural.funnel_pair(pair(), LEX, SCALES, exclude_sources={"2027"})
        self.assertEqual(record["stage"], "excluded_source")

    def test_scale_uncovered_same_polarity(self):
        record = natural.funnel_pair(
            pair(old="The food was bad.", new="The food was nasty.",
                 old_concepts=[0, 1, 0, 0, 0, 0, 0, 0],
                 new_concepts=[0, 1, 0, 0, 0, 0, 0, 0], new_label=1),
            LEX,
            SCALES,
            set(),
        )
        row = record["item"]
        self.assertEqual(row["polarity"], "neg")
        self.assertFalse(row["scale_covered"])
        self.assertIn("same_polarity", row["edit_class"])

    def test_fingerprint_is_stable(self):
        import hashlib

        row = natural.funnel_pair(pair(), LEX, SCALES, set())["item"]
        want = hashlib.sha256(
            (row["a"] + "\0" + row["b"] + "\0" + row["aspect"]).encode()
        ).hexdigest()
        self.assertEqual(row["fingerprint"], want)


class WriteTest(unittest.TestCase):
    def test_write_and_read_roundtrip(self):
        rows = [
            natural.funnel_pair(pair(edit_id=f"e{i}"), LEX, SCALES, set())["item"]
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.jsonl"
            natural.write_items(path, rows)
            back = natural.read_jsonl(path)
        self.assertEqual([r["item_id"] for r in back], ["nat-e0", "nat-e1", "nat-e2"])


class ScaleVotesTest(unittest.TestCase):
    def test_votes_mirror_baselines_orientation(self):
        # polarity orients the comparison: for neg pairs the sign flips.
        self.assertEqual(
            natural.scale_votes("good", "great", "pos", SCALES), {"s1": 1}
        )
        self.assertEqual(
            natural.scale_votes("good", "great", "neg", SCALES), {"s1": -1}
        )
        self.assertEqual(natural.scale_votes("good", "awful", "pos", SCALES), {})


if __name__ == "__main__":
    unittest.main()
