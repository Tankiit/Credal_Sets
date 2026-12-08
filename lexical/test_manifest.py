"""Tests for the deterministic held-out test-manifest generator."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lexical import manifest
from lexical.items import build


def original(oid, text, concepts):
    return {
        "text": text,
        "label": 3,
        "concepts": concepts,
        "info": {
            "id": oid + "000000",
            "original_id": oid,
            "is_original": True,
            "edit_goal": "None",
            "edit_type": "None",
        },
    }


FOOD_POS = [1, 0, 0, 0, 0, 0, 0, 0]
BOTH_POS = [1, 0, 1, 0, 0, 0, 0, 0]


def service_pos_row(oid, text):
    return original(oid, text, [0, 0, 1, 0, 0, 0, 0, 0])


class SentenceAspectTest(unittest.TestCase):
    def test_food_sentence(self):
        self.assertEqual(manifest.sentence_aspect("The food was good..I will return.", 13, 17), "food")

    def test_service_sentence(self):
        text = "Great service, friendly staff..Food was fine."
        self.assertEqual(manifest.sentence_aspect(text, 6, 13), "service")

    def test_both_lexicons_is_ambiguous(self):
        text = "Great food but slow service."
        self.assertIsNone(manifest.sentence_aspect(text, 6, 10))

    def test_no_lexicon_hit_is_ambiguous(self):
        self.assertIsNone(manifest.sentence_aspect("It was good..I will return.", 7, 11))

    def test_lexicon_requires_word_boundaries(self):
        # "price" contains "rice", "comfortable" contains "table": substrings
        # must not resolve the aspect.
        self.assertIsNone(manifest.sentence_aspect("Fair prices all around..", 5, 10))
        self.assertIsNone(manifest.sentence_aspect("The seats were comfortable..", 15, 26))


class FindAnchorTest(unittest.TestCase):
    def test_first_word_boundary_match(self):
        text = "A really good place with good vibes."
        self.assertEqual(manifest.find_anchor(text, ("good", "great")), ("good", 9, 13))

    def test_falls_back_to_second_word(self):
        self.assertEqual(manifest.find_anchor("What a great spot.", ("good", "great")), ("great", 7, 12))

    def test_no_subword_match(self):
        self.assertIsNone(manifest.find_anchor("An island view.", ("land",)))

    def test_case_insensitive(self):
        self.assertEqual(manifest.find_anchor("Good times.", ("good",)), ("Good", 0, 4))

    def test_earliest_occurrence_wins_over_word_order(self):
        text = "Good pizza..bad service though."
        self.assertEqual(manifest.find_anchor(text, ("bad", "good")), ("Good", 0, 4))
        text = "Said the bad pizza was good.."
        self.assertEqual(manifest.find_anchor(text, ("bad", "good")), ("bad", 9, 12))


class AssignTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            original("3001", "The pizza was good..Loved it.", FOOD_POS),
            original("3002", "Good food and the waiter was kind..Busy place.", BOTH_POS),
            original("2084", "A good spot.", FOOD_POS),
            original("3003", "A good spot..", FOOD_POS),
            original("3004", "Good, cheap, and tasty..", FOOD_POS),
            original("3005", "So good we returned..", FOOD_POS),
            service_pos_row("3006", "Good service..Nice place too."),
        ]
        self.families = {"good-great": ("good", "great", "food", "pos")}
        self.exclude = {"2084"}

    def test_skips_ambiguous_excluded_and_held_out_reviews(self):
        pool = manifest.eligible(
            self.rows, ("good", "great"), "food", "pos", exclude=self.exclude, held_out={"3005"}
        )
        self.assertEqual([r["source_id"] for r in pool], ["3001", "3003", "3004"])

    def test_aspect_locked_to_family(self):
        pool = manifest.eligible(
            self.rows, ("good", "great"), "service", "pos", exclude=self.exclude, held_out=set()
        )
        self.assertEqual([r["source_id"] for r in pool], ["3006"])

    def test_prefers_polarity_consistent_anchor(self):
        rows = self.rows + [
            original("3007", "Good pizza..bad service though.", [0, 1, 0, 0, 0, 0, 0, 0]),
            original("3008", "Only good thing was the pizza..", [0, 1, 0, 0, 0, 0, 0, 0]),
        ]
        pool = manifest.eligible(
            rows, ("awful", "bad"), "food", "neg", exclude=self.exclude, held_out=set()
        )
        got = {r["source_id"]: r for r in pool}
        # 3008 has no polarity-consistent word to anchor on: dropped, not anchored
        # on "good" (pilot anchors never cross polarity).
        self.assertEqual(set(got), {"3007"})
        self.assertEqual(got["3007"]["anchor"], "bad")
        self.assertEqual(got["3007"]["start"], 12)

    def test_prefers_polarity_consistent_anchor_positive(self):
        rows = [
            original("3009", "Bad ambiance but good, tasty food..", FOOD_POS),
        ]
        pool = manifest.eligible(rows, ("delicious", "tasty"), "food", "pos", exclude=set(), held_out=set())
        self.assertEqual(pool[0]["anchor"], "good")
        self.assertEqual(pool[0]["start"], 17)

    def test_orientation_counterbalances(self):
        chosen = manifest.assign(self.families, self.rows, per_family=3, seed=7,
                                 exclude=self.exclude, held_out=set())
        by_index = sorted(chosen, key=lambda c: c["context"])
        self.assertEqual(
            [c["word_a_is_first"] for c in by_index],
            [True, False, True],
        )
        self.assertEqual(len({c["source_id"] for c in chosen}), 3)
        self.assertTrue(all(c["aspect"] == "food" for c in chosen))
        # Endpoints are always the family pair; the anchor only picks the span.
        self.assertTrue(
            all({c["word_a"].casefold(), c["word_b"].casefold()} == {"good", "great"}
                for c in chosen)
        )
        self.assertTrue(
            all(c["anchor"].casefold() not in {"good", "great"} or
                c["word_a"] == c["anchor"] or c["word_b"] == c["anchor"]
                for c in chosen)
        )

    def test_fills_partial_pool_without_raising(self):
        chosen = manifest.assign(self.families, self.rows, per_family=6, seed=7,
                                 exclude=self.exclude, held_out=set())
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len({c["source_id"] for c in chosen}), 4)

    def test_empty_pool_raises(self):
        families = {"bad-awful": ("awful", "bad", "food", "neg")}
        with self.assertRaises(ValueError):
            manifest.assign(families, self.rows, per_family=3, seed=7,
                            exclude=self.exclude, held_out=set())

    def test_deterministic_given_seed(self):
        a = manifest.assign(self.families, self.rows, per_family=3, seed=7,
                            exclude=self.exclude, held_out=set())
        b = manifest.assign(self.families, self.rows, per_family=3, seed=7,
                            exclude=self.exclude, held_out=set())
        self.assertEqual([(c["source_id"], c["start"]) for c in a], [(c["source_id"], c["start"]) for c in b])


class ManifestRoundTripTest(unittest.TestCase):
    def test_csv_passes_items_build(self):
        rows = [
            original("3001", "The pizza was good..Loved it.", FOOD_POS),
            original("3003", "A good spot..", FOOD_POS),
            original("3004", "Good, cheap, and tasty..", FOOD_POS),
        ]
        families = {"good-great": ("good", "great", "food", "pos")}
        chosen = manifest.assign(families, rows, per_family=3, seed=7,
                                 exclude=set(), held_out=set())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            manifest.write_manifest(path, chosen)
            with open(path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f))
            self.assertEqual(
                header, ["source_id", "start", "end", "anchor", "word_a", "word_b", "aspect", "polarity", "family"]
            )
            originals = {r["info"]["original_id"]: r["text"] for r in rows}
            with patch("lexical.items.load_split", return_value=rows):
                items = build(path, "test")
            self.assertEqual(len(items), 3)
            self.assertTrue(all(i["aspect"] == "food" and i["polarity"] == "pos" for i in items))
            self.assertEqual(len({i["source_id"] for i in items}), 3)


class FamilySpecsTest(unittest.TestCase):
    def test_reads_pairs_and_polarity_from_pilot_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["source_id", "start", "end", "anchor", "word_a", "word_b", "aspect", "polarity", "family"])
                w.writerow(["1771", "9", "13", "good", "good", "great", "food", "pos", "good-great"])
                w.writerow(["1795", "0", "4", "Good", "Good", "Great", "food", "pos", "good-great"])
                w.writerow(["1765", "9", "17", "mediocre", "awful", "bad", "food", "neg", "bad-awful"])
            specs = manifest.family_specs(path)
            self.assertEqual(specs["good-great"], ("good", "great", "food", "pos"))
            self.assertEqual(specs["bad-awful"], ("awful", "bad", "food", "neg"))

    def test_parse_specs_reads_aspect_and_polarity(self):
        specs = manifest.parse_specs(["amazing-fantastic=amazing,fantastic,food,pos"])
        self.assertEqual(specs, {"amazing-fantastic": ("amazing", "fantastic", "food", "pos")})

    def test_rejects_mixed_polarity_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["source_id", "start", "end", "anchor", "word_a", "word_b", "aspect", "polarity", "family"])
                w.writerow(["1771", "9", "13", "good", "good", "great", "food", "pos", "good-great"])
                w.writerow(["1795", "0", "4", "Good", "Good", "Great", "food", "neg", "good-great"])
            with self.assertRaises(ValueError):
                manifest.family_specs(path)


class HeldOutTest(unittest.TestCase):
    def test_disjointness_against_items_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.jsonl"
            path.write_text(
                '{"source_id": "1771", "family": "good-great", "word_a": "good", "word_b": "great"}\n',
                encoding="utf-8",
            )
            # Familiar pairs intentionally reuse families/words; empty sets mean
            # "do not check". The primary cohort checks sources only.
            manifest.check_held_out({"3001"}, set(), set(), [path])
            with self.assertRaises(ValueError):
                manifest.check_held_out({"1771"}, set(), set(), [path])
            with self.assertRaises(ValueError):
                manifest.check_held_out({"3001"}, {"good-great"}, set(), [path])
            with self.assertRaises(ValueError):
                manifest.check_held_out({"3001"}, set(), {"good"}, [path])


if __name__ == "__main__":
    unittest.main()
