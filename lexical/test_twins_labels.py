"""Endpoint-specific median-overwrite labels for natural polarity reversals."""

import unittest

from lexical.twins import endpoint_polarities


class EndpointPolaritiesTest(unittest.TestCase):
    def test_pilot_items_fall_back_to_shared_polarity(self):
        items = [
            {"aspect": "food", "polarity": "pos"},
            {"aspect": "service", "polarity": "neg"},
        ]
        a, b = endpoint_polarities(items)
        self.assertEqual(a, ["pos", "neg"])
        self.assertEqual(b, ["pos", "neg"])

    def test_natural_reversal_has_opposite_endpoints(self):
        items = [
            {"aspect": "food", "polarity": "pos", "polarity_a": "pos", "polarity_b": "neg"},
            {"aspect": "food", "polarity": "pos", "polarity_a": "neg", "polarity_b": "pos"},
        ]
        a, b = endpoint_polarities(items)
        self.assertEqual(a, ["pos", "neg"])
        self.assertEqual(b, ["neg", "pos"])
        self.assertNotEqual(a, b)

    def test_natural_same_polarity_matches_shared(self):
        items = [
            {"aspect": "service", "polarity": "pos", "polarity_a": "pos", "polarity_b": "pos"},
        ]
        a, b = endpoint_polarities(items)
        self.assertEqual(a, b)

    def test_half_specified_endpoints_raise(self):
        with self.assertRaises(ValueError):
            endpoint_polarities([{"aspect": "food", "polarity": "pos", "polarity_a": "pos"}])
        with self.assertRaises(ValueError):
            endpoint_polarities([{"aspect": "food", "polarity": "pos", "polarity_b": "neg"}])


if __name__ == "__main__":
    unittest.main()
