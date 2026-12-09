import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from roi_filter import get_roi_keep_indices


class ROIFilterTests(unittest.TestCase):

    def setUp(self):
        self.polygon = [
            (0.2, 0.2),
            (0.8, 0.2),
            (0.8, 0.8),
            (0.2, 0.8)
        ]
        self.frame_shape = (100, 100, 3)

    def test_keeps_detection_inside_roi(self):
        boxes = [[40, 20, 60, 50]]
        self.assertEqual(
            get_roi_keep_indices(boxes, self.polygon, self.frame_shape),
            [0]
        )

    def test_discards_detection_outside_roi(self):
        boxes = [[0, 20, 10, 40]]
        self.assertEqual(
            get_roi_keep_indices(boxes, self.polygon, self.frame_shape),
            []
        )

    def test_keeps_detection_on_roi_boundary(self):
        boxes = [[10, 20, 30, 50]]
        self.assertEqual(
            get_roi_keep_indices(boxes, self.polygon, self.frame_shape),
            [0]
        )

    def test_roi_disabled_keeps_all_detections(self):
        boxes = [
            [0, 0, 10, 10],
            [40, 20, 60, 50],
            [90, 90, 100, 100]
        ]
        self.assertEqual(
            get_roi_keep_indices(boxes, None, self.frame_shape),
            [0, 1, 2]
        )

    def test_filters_multiple_detections(self):
        boxes = [
            [40, 20, 60, 50],
            [0, 20, 10, 40],
            [10, 20, 30, 50]
        ]
        self.assertEqual(
            get_roi_keep_indices(boxes, self.polygon, self.frame_shape),
            [0, 2]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
