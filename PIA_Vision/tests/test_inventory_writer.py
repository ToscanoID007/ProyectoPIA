import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from inventory_writer import InventoryWriter


class InventoryWriterTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_path = Path(self.temp_dir.name) / "current_count.json"
        self.writer = InventoryWriter(self.output_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_builds_expected_json_structure(self):
        rejas = {15: {}, 28: {}}
        counts = {15: 6, 28: 6}

        data = self.writer.build_inventory(counts, rejas)

        self.assertEqual(data, {
            "numero_cajas": 2,
            "numero_botellas": 12,
            "cajas": [
                {"id_caja": 15, "numero_botellas": 6},
                {"id_caja": 28, "numero_botellas": 6}
            ]
        })

    def test_preserves_real_tracker_ids(self):
        rejas = {42: {}, 105: {}}

        data = self.writer.build_inventory({}, rejas)

        ids = [caja["id_caja"] for caja in data["cajas"]]

        self.assertEqual(ids, [42, 105])

    def test_includes_boxes_without_bottles(self):
        rejas = {15: {}, 28: {}}

        data = self.writer.build_inventory({15: 2}, rejas)

        self.assertEqual(data["numero_cajas"], 2)
        self.assertEqual(data["numero_botellas"], 2)
        self.assertEqual(data["cajas"][1]["numero_botellas"], 0)

    def test_ignores_counts_without_active_box(self):
        rejas = {15: {}}
        counts = {15: 3, 99: 10}

        data = self.writer.build_inventory(counts, rejas)

        self.assertEqual(data["numero_botellas"], 3)
        self.assertEqual(len(data["cajas"]), 1)

    def test_saves_json_file(self):
        result = self.writer.save_if_changed(
            {15: 4}, {15: {}}
        )

        self.assertTrue(result)
        self.assertTrue(self.output_path.exists())

        saved = json.loads(
            self.output_path.read_text(encoding="utf-8")
        )

        self.assertEqual(saved["numero_botellas"], 4)

    def test_does_not_rewrite_unchanged_inventory(self):
        self.writer.save_if_changed({15: 4}, {15: {}})
        original_content = self.output_path.read_text(encoding="utf-8")

        result = self.writer.save_if_changed({15: 4}, {15: {}})

        self.assertFalse(result)
        self.assertEqual(
            self.output_path.read_text(encoding="utf-8"),
            original_content
        )

    def test_writes_when_inventory_changes(self):
        self.writer.save_if_changed({15: 4}, {15: {}})

        result = self.writer.save_if_changed({15: 5}, {15: {}})

        self.assertTrue(result)

        saved = json.loads(
            self.output_path.read_text(encoding="utf-8")
        )
        self.assertEqual(saved["numero_botellas"], 5)

    def test_does_not_rewrite_existing_identical_file(self):
        existing = {
            "numero_cajas": 1,
            "numero_botellas": 4,
            "cajas": [
                {"id_caja": 15, "numero_botellas": 4}
            ]
        }

        self.output_path.write_text(
            json.dumps(existing, indent=2),
            encoding="utf-8"
        )

        result = self.writer.save_if_changed({15: 4}, {15: {}})

        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
