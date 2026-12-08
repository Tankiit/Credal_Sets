"""Regression check for the randomized A/B display order. Uses artificial labels."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .annotate import aggregate, forms


class AnnotationTests(unittest.TestCase):
    def test_votes_survive_display_reversal(self):
        item = dict(
            item_id="test",
            fingerprint="fixture",
            aspect="service",
            a="A test.",
            b="Another test.",
        )
        with TemporaryDirectory() as root:
            folder = Path(root) / "forms"
            forms([item], folder, 3, 7)
            paths = sorted(folder.glob("*.csv"))
            for path in paths:
                with path.open(newline="") as f:
                    row = next(csv.DictReader(f))
                row["both_natural"] = "yes"
                row["more_favorable"] = "A" if row["A"] == item["b"] else "B"
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                    writer.writerow(row)
            result = aggregate([item], paths)[0]
            self.assertEqual(result["votes"], {"b": 3})
            self.assertEqual(result["majority"], "b")
