import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from trackers.bottle_tracker import BottleRegistry
from trackers.reja_tracker import RejaRegistry


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, ids=None, classes=None, coordinates=None):
        self.id = FakeTensor(ids) if ids is not None else None
        self.cls = FakeTensor(classes or [])
        self.xyxy = FakeTensor(coordinates or [])


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class TrackerTests(unittest.TestCase):

    def test_bottle_registers_correct_id(self):
        tracker = BottleRegistry()
        result = FakeResult(FakeBoxes(
            [15], [0], [[10, 20, 30, 60]]
        ))

        self.assertEqual(tracker.update(result, {0: "botella"}), 1)
        self.assertIn(15, tracker.get_tracks())

    def test_reja_registers_correct_id(self):
        tracker = RejaRegistry()
        result = FakeResult(FakeBoxes(
            [25], [1], [[0, 0, 100, 100]]
        ))

        self.assertEqual(tracker.update(result, {1: "reja"}), 1)
        self.assertIn(25, tracker.get_tracks())

    def test_bottle_ignores_reja_class(self):
        tracker = BottleRegistry()
        result = FakeResult(FakeBoxes(
            [25], [1], [[0, 0, 100, 100]]
        ))

        tracker.update(result, {0: "botella", 1: "reja"})
        self.assertEqual(tracker.get_tracks(), {})

    def test_reja_ignores_bottle_class(self):
        tracker = RejaRegistry()
        result = FakeResult(FakeBoxes(
            [15], [0], [[10, 20, 30, 60]]
        ))

        tracker.update(result, {0: "botella", 1: "reja"})
        self.assertEqual(tracker.get_tracks(), {})

    def test_bottle_keeps_id_when_temporarily_missing(self):
        tracker = BottleRegistry(memory_seconds=0.7)

        with patch("trackers.bottle_tracker.time.monotonic",
                   side_effect=[10.0, 10.2]):
            tracker.update(
                FakeResult(FakeBoxes([15], [0], [[10, 20, 30, 60]])),
                {0: "botella"}
            )
            tracker.update(FakeResult(FakeBoxes()), {0: "botella"})

        self.assertIn(15, tracker.get_tracks())

    def test_reja_keeps_id_when_temporarily_missing(self):
        tracker = RejaRegistry(memory_seconds=2.0)

        with patch("trackers.reja_tracker.time.monotonic",
                   side_effect=[10.0, 11.0]):
            tracker.update(
                FakeResult(FakeBoxes([25], [1], [[0, 0, 100, 100]])),
                {1: "reja"}
            )
            tracker.update(FakeResult(FakeBoxes()), {1: "reja"})

        self.assertIn(25, tracker.get_tracks())

    def test_bottle_expires_after_memory(self):
        tracker = BottleRegistry(memory_seconds=0.7)

        with patch("trackers.bottle_tracker.time.monotonic",
                   side_effect=[10.0, 10.8]):
            tracker.update(
                FakeResult(FakeBoxes([15], [0], [[10, 20, 30, 60]])),
                {0: "botella"}
            )
            tracker.update(FakeResult(FakeBoxes()), {0: "botella"})

        self.assertNotIn(15, tracker.get_tracks())

    def test_reja_expires_after_memory(self):
        tracker = RejaRegistry(memory_seconds=2.0)

        with patch("trackers.reja_tracker.time.monotonic",
                   side_effect=[10.0, 12.1]):
            tracker.update(
                FakeResult(FakeBoxes([25], [1], [[0, 0, 100, 100]])),
                {1: "reja"}
            )
            tracker.update(FakeResult(FakeBoxes()), {1: "reja"})

        self.assertNotIn(25, tracker.get_tracks())

    def test_reset_clears_trackers(self):
        tracker = BottleRegistry()
        tracker.update(
            FakeResult(FakeBoxes([15], [0], [[10, 20, 30, 60]])),
            {0: "botella"}
        )

        tracker.reset()
        self.assertEqual(tracker.get_tracks(), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
