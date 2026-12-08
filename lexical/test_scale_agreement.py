"""Tests for agreement with published adjective orderings."""

import json
import tempfile
import unittest
from pathlib import Path

from lexical import scale_agreement as sa
from lexical.items import write_jsonl


class ClassifyTest(unittest.TestCase):
    def test_sign_with_tie_tolerance(self):
        self.assertEqual(sa.sign_of(0.5, 1e-6), 1)
        self.assertEqual(sa.sign_of(-0.5, 1e-6), -1)
        self.assertEqual(sa.sign_of(1e-9, 1e-6), 0)
        self.assertEqual(sa.sign_of(0.0, 1e-6), 0)


class AgreementTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        items = [
            {"item_id": "i1", "fingerprint": "f1", "source_id": "s1", "family": "good-great"},
            {"item_id": "i2", "fingerprint": "f2", "source_id": "s1", "family": "bad-awful"},
            {"item_id": "i3", "fingerprint": "f3", "source_id": "s2", "family": "good-great"},
        ]
        baselines = [
            {"item_id": "i1", "fingerprint": "f1", "rank": 1, "rank_status": "covered",
             "diffvec": 0.1},
            {"item_id": "i2", "fingerprint": "f2", "rank": None, "rank_status": "uncovered",
             "diffvec": -0.2},
            {"item_id": "i3", "fingerprint": "f3", "rank": 1, "rank_status": "covered",
             "diffvec": -0.5},
        ]
        sweep = []
        for run in ("runA", "runB"):
            sweep += [
                {"item_id": "i1", "fingerprint": "f1", "run": run, "mix": 0,
                 "aspect_score": 0.5, "full": 1.0},
                {"item_id": "i2", "fingerprint": "f2", "run": run, "mix": 0,
                 "aspect_score": -0.3, "full": 2.0},
                {"item_id": "i3", "fingerprint": "f3", "run": run, "mix": 0,
                 "aspect_score": -0.7, "full": -1.5},
            ]
        root = Path(self.dir.name)
        write_jsonl(root / "items.jsonl", items)
        write_jsonl(root / "baselines.jsonl", baselines)
        write_jsonl(root / "sweep.jsonl", sweep)
        self.args = sa.parse_args(
            [str(root / "items.jsonl"), str(root / "baselines.jsonl"),
             str(root / "sweep.jsonl"), str(root / "agreement.jsonl")]
        )

    def tearDown(self):
        self.dir.cleanup()

    def test_answer_key_is_rank_and_rank_is_not_scored(self):
        rows = sa.main(self.args)
        methods = {r["method"] for r in rows}
        self.assertEqual(methods, {"diffvec", "aspect_score", "full"})
        # i1: covered, key +1. diffvec +0.1 agrees; i2 uncovered everywhere;
        # i3 covered with diffvec -0.5 against key +1: a reversal.
        diffvec = next(r for r in rows if r["method"] == "diffvec" and r["family"] is None)
        self.assertEqual(diffvec["covered"], 2)
        self.assertEqual(diffvec["agree"], 1)
        self.assertEqual(diffvec["reverse"], 1)
        self.assertEqual(diffvec["run"], None)
        self.assertEqual(diffvec["total"], 3)
        # i2's aspect score is negative but i2 is not covered: excluded, not a
        # reversal. Both runs agree for i1 and reverse for i3.
        for run in ("runA", "runB"):
            row = next(r for r in rows if r["method"] == "aspect_score" and r["run"] == run
                       and r["family"] is None)
            self.assertEqual((row["eligible"], row["agree"], row["reverse"]), (2, 1, 1))
        full_b = next(r for r in rows if r["method"] == "full" and r["run"] == "runB"
                      and r["family"] is None)
        self.assertEqual((full_b["eligible"], full_b["agree"], full_b["reverse"]), (2, 1, 1))

    def test_per_pair_rows_group_by_family(self):
        rows = sa.main(self.args)
        pair_row = next(
            r for r in rows
            if r["family"] == "good-great" and r["method"] == "diffvec" and r["run"] is None
        )
        self.assertEqual((pair_row["covered"], pair_row["agree"], pair_row["reverse"]), (2, 1, 1))
        pair_aspect = next(
            r for r in rows
            if r["family"] == "good-great" and r["method"] == "aspect_score"
            and r["run"] == "runA"
        )
        self.assertEqual((pair_aspect["covered"], pair_aspect["agree"], pair_aspect["reverse"]),
                         (2, 1, 1))
        self.assertFalse(any(r["family"] == "bad-awful" for r in rows))

    def test_within_run_config_variance_raises(self):
        root = Path(self.dir.name)
        rows = sa.read_jsonl(root / "sweep.jsonl")
        # Add a second config for runA with a different aspect score: the
        # original mix-0 rows stay, so the within-run check has two configs.
        rows = rows + [dict(r, mix=1, aspect_score=0.9) for r in rows if r["run"] == "runA"]
        write_jsonl(root / "sweep2.jsonl", rows)
        args = sa.parse_args(
            [str(root / "items.jsonl"), str(root / "baselines.jsonl"),
             str(root / "sweep2.jsonl"), str(root / "x.jsonl")]
        )
        with self.assertRaises(ValueError):
            sa.main(args)

    def test_fingerprint_mismatch_raises(self):
        root = Path(self.dir.name)
        bad = [dict(r, fingerprint="zzz") for r in sa.read_jsonl(root / "baselines.jsonl")]
        write_jsonl(root / "bad.jsonl", bad)
        args = sa.parse_args(
            [str(root / "items.jsonl"), str(root / "bad.jsonl"),
             str(root / "sweep.jsonl"), str(root / "x.jsonl")]
        )
        with self.assertRaises(ValueError):
            sa.main(args)

    def test_output_is_jsonl(self):
        rows = sa.main(self.args)
        path = Path(self.args.out)
        back = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        self.assertEqual(len(back), len(rows))


if __name__ == "__main__":
    unittest.main()
