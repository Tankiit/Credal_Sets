"""Tests for the held-out headline architecture tables."""

import unittest
from pathlib import Path
import tempfile

from lexical import arch_table
from lexical.items import read_jsonl, write_jsonl


def sweep_row(item_id, fingerprint, run, mix, seed, full=2.0, target=1.0, other=3.0, twin_target=1.0):
    return {
        "item_id": item_id,
        "fingerprint": fingerprint,
        "run": run,
        "mix": mix,
        "rotate": 1.0,
        "twin_seed": seed,
        "full": full,
        "base": {"target": target, "other": other},
        "twin": {"target": twin_target},
    }


class MetricsTest(unittest.TestCase):
    def setUp(self):
        rows = []
        for run in ("r1", "r2"):
            for seed in (0, 1):
                for item_id, fp in (("i1", "f1"), ("i2", "f2")):
                    rows.append(
                        sweep_row(item_id, fp, run, 1.0, seed,
                                  twin_target=0.5 if seed == 0 else 1.5)
                    )
        rows.append(sweep_row("i1", "f1", "r1", 0.5, 0))  # distractor mix
        self.per_run = arch_table.item_metrics(
            [{"item_id": "i1", "fingerprint": "f1", "source_id": "s1"},
             {"item_id": "i2", "fingerprint": "f2", "source_id": "s2"}],
            rows,
        )

    def test_mix_filter_and_per_run_split(self):
        self.assertEqual(set(self.per_run), {"r1", "r2"})

    def test_quantities(self):
        m = self.per_run["r1"]
        # |T| = 2, |B−T| = 1, |O−T| − |B−T| = 1 − 1 = 0,
        # twin sensitivity mean(|0.5−1|, |1.5−1|) = 0.5 per item.
        self.assertEqual(m["abs_t"], [2.0, 2.0])
        self.assertEqual(m["base_err"], [1.0, 1.0])
        self.assertEqual(m["spec_adv"], [0.0, 0.0])
        self.assertEqual(m["twin_sens"], [0.5, 0.5])

    def test_base_quantities_invariant_across_seeds(self):
        # A corrupt row (different full at one seed) must raise.
        rows = [sweep_row("i1", "f1", "r1", 1.0, 0, full=2.0),
                sweep_row("i1", "f1", "r1", 1.0, 1, full=3.0)]
        with self.assertRaises(ValueError):
            arch_table.item_metrics(
                [{"item_id": "i1", "fingerprint": "f1", "source_id": "s1"}], rows
            )


class MainTest(unittest.TestCase):
    def test_writes_json_and_markdown(self):
        rows = []
        for seed in (0, 1):
            for item_id, fp in (("i1", "f1"), ("i2", "f2")):
                rows.append(sweep_row(item_id, fp, "r1", 1.0, seed,
                                      twin_target=0.5 if seed == 0 else 1.5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "items.jsonl",
                        [{"item_id": "i1", "fingerprint": "f1", "source_id": "s1"},
                         {"item_id": "i2", "fingerprint": "f2", "source_id": "s2"}])
            write_jsonl(root / "sweep.jsonl", rows)
            args = arch_table.parse_args(
                [str(root / "items.jsonl"), str(root / "sweep.jsonl"),
                 str(root / "arch.jsonl"), str(root / "arch.md")]
            )
            table = arch_table.main(args)
            self.assertEqual(len(table), 1)
            row = table[0]
            self.assertEqual(row["items"], 2)
            self.assertEqual(row["sources"], 2)
            self.assertAlmostEqual(row["base_err"]["mean"], 1.0)
            self.assertEqual(len(row["base_err"]["ci95"]), 2)
            md = (root / "arch.md").read_text()
            self.assertIn("r1", md)
            self.assertIn("specificity", md)


if __name__ == "__main__":
    unittest.main()
