import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from trackers.association import (
    overlap_ratio,
    associate_bottles_to_rejas,
    AssociationStabilizer,
    classify_bottles_to_rejas
)


class AssociationTests(unittest.TestCase):

    def test_bottle_inside_reja(self):
        bottle = (20, 20, 40, 60)
        reja = (0, 0, 100, 100)
        self.assertEqual(overlap_ratio(bottle, reja), 1.0)

    def test_bottle_partially_inside_reja(self):
        bottle = (80, 10, 120, 50)
        reja = (0, 0, 100, 100)
        self.assertAlmostEqual(overlap_ratio(bottle, reja), 0.5)

    def test_bottle_outside_rejas(self):
        bottles = {1: {"bbox": (200, 200, 240, 240)}}
        rejas = {10: {"bbox": (0, 0, 100, 100)}}

        assignments, counts = associate_bottles_to_rejas(bottles, rejas)

        self.assertIsNone(assignments[1])
        self.assertEqual(counts[10], 0)

    def test_bottle_assigned_to_correct_reja(self):
        bottles = {1: {"bbox": (20, 20, 40, 60)}}
        rejas = {
            10: {"bbox": (0, 0, 100, 100)},
            20: {"bbox": (120, 0, 220, 100)}
        }

        assignments, counts = associate_bottles_to_rejas(bottles, rejas)

        self.assertEqual(assignments[1], 10)
        self.assertEqual(counts[10], 1)
        self.assertEqual(counts[20], 0)

    def test_ambiguous_assignment_is_rejected(self):
        bottles = {1: {"bbox": (20, 20, 40, 60)}}
        rejas = {
            10: {"bbox": (0, 0, 100, 100)},
            20: {"bbox": (0, 0, 100, 100)}
        }

        assignments, counts = associate_bottles_to_rejas(bottles, rejas)

        self.assertIsNone(assignments[1])
        self.assertEqual(sum(counts.values()), 0)

    def test_stabilizer_keeps_recent_assignment(self):
        stabilizer = AssociationStabilizer(hold_seconds=0.5)
        bottles = {1: {"bbox": (20, 20, 40, 60)}}
        rejas = {10: {"bbox": (0, 0, 100, 100)}}

        first, _ = stabilizer.update({1: 10}, bottles, rejas)
        second, _ = stabilizer.update({1: None}, bottles, rejas)

        self.assertEqual(first[1], 10)
        self.assertEqual(second[1], 10)


    def test_classifies_bottle_outside(self):
        bottles = {1: {"bbox": (200, 200, 240, 240)}}
        rejas = {10: {"bbox": (0, 0, 100, 100)}}

        assignments, statuses, counts = classify_bottles_to_rejas(
            bottles, rejas
        )

        self.assertEqual(statuses[1], "outside")
        self.assertIsNone(assignments[1])
        self.assertEqual(counts[10], 0)

    def test_classifies_ambiguous_bottle(self):
        bottles = {1: {"bbox": (20, 20, 40, 60)}}
        rejas = {
            10: {"bbox": (0, 0, 100, 100)},
            20: {"bbox": (0, 0, 100, 100)}
        }

        assignments, statuses, counts = classify_bottles_to_rejas(
            bottles, rejas
        )

        self.assertEqual(statuses[1], "ambiguous")
        self.assertIsNone(assignments[1])
        self.assertEqual(sum(counts.values()), 0)

    def test_classifies_bottle_as_assigned(self):
        bottles = {1: {"bbox": (20, 20, 40, 60)}}
        rejas = {
            10: {"bbox": (0, 0, 100, 100)},
            20: {"bbox": (120, 0, 220, 100)}
        }

        assignments, statuses, counts = classify_bottles_to_rejas(
            bottles, rejas
        )

        self.assertEqual(statuses[1], "assigned")
        self.assertEqual(assignments[1], 10)
        self.assertEqual(counts[10], 1)



if __name__ == "__main__":
    unittest.main(verbosity=2)
