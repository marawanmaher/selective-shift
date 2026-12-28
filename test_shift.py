import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from digits import features, nearest, read_archive
from selective import cutoff, outcomes, paired, summary, STATES


class Decisions(unittest.TestCase):
    def test_calibration_ties_and_ceiling(self):
        self.assertEqual(cutoff([.4, .5, .4, .1], .5), .4)
        self.assertEqual(cutoff(range(100), .07), 93)
        self.assertEqual(cutoff([1, 2, 3], .7), 1)
        self.assertEqual(cutoff([5], 1), -np.inf)

    def test_threshold_equality(self):
        states = outcomes([1, 2, 3], [1, 3, 3], [.8, .7, .6], .7)
        self.assertEqual(states.tolist(), ["correct", "wrong", "defer"])
        self.assertEqual(summary(states)["selective_error"], .5)

    def test_empty_acceptance(self):
        result = summary(["defer"])
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["selective_error"])

    def test_invalid(self):
        for values, target in [([], .8), ([np.nan], .8), ([.2], 0), ([.2], 1.1)]:
            with self.assertRaises(ValueError):
                cutoff(values, target)
        with self.assertRaises(ValueError):
            outcomes([0, 1], [1], [.5, .5], .5)
        with self.assertRaises(ValueError):
            paired(["defer"], ["correct", "wrong"])
        with self.assertRaises(ValueError):
            paired(["defer"], ["unknown"])

    def test_equal_totals_can_hide_switches(self):
        before = ["correct", "defer", "wrong"]
        after = ["defer", "correct", "wrong"]
        self.assertEqual(summary(before), summary(after))
        cross = paired(before, after)
        self.assertEqual(cross["defer_to_correct"], 1)
        self.assertEqual(cross["correct_to_defer"], 1)
        self.assertEqual(sum(cross.values()), 3)


class Inputs(unittest.TestCase):
    def test_zero_fill_before_pooling(self):
        image = np.zeros((1, 32, 32), dtype=np.uint8)
        image[0, 0, [0, 3, 31]] = 1
        self.assertEqual(features(image, 0)[0, :8].tolist(), [2, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(features(image, 1)[0, :8].tolist(), [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(features(image, -1)[0, :8].tolist(), [1, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(features(np.ones_like(image), 0).tolist(), [[16] * 64])

    def test_nearest_distinct_classes_with_ties(self):
        x = np.array([0, 0, 3, 3, 7, 9, 10, 14, 15, 16, 16])[:, None]
        y = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        label, score = nearest(x, y, np.array([[1], [3], [8]]))
        self.assertEqual(label.tolist(), [0, 1, 3])
        np.testing.assert_allclose(score, [.6, 0, 0])

    def test_tampered_data_fails_before_decompression(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "bad.zip"
            file.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "digest"):
                read_archive(file)


class Release(unittest.TestCase):
    def test_every_cell_and_transition(self):
        with Path(__file__).with_name("results.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cells = {(r["model"], r["split"], r["subset"], int(r["target_pct"]), int(r["dx"])): r
                 for r in rows}
        self.assertEqual(len(rows), 360)
        self.assertEqual(set(cells), set(product(
            ["clean", "augmented"], ["windep", "wdep"], ["all", "intact"],
            [70, 80, 90, 95, 100], range(-4, 5))))
        for key, row in cells.items():
            ref = cells[(*key[:-1], 0)]
            self.assertEqual(row["cutoff"], cells[(key[0], "windep", "all", key[3], 0)]["cutoff"])
            if key[2] == "intact":
                self.assertEqual(int(row["clipped"]), 0)
            if key[3] == 100:
                self.assertEqual(row["n"], row["accepted"])
                self.assertEqual(row["forced_errors"], row["errors"])
            for state in STATES:
                def count(r):
                    a, e = int(r["accepted"]), int(r["errors"])
                    return {"correct": a - e, "wrong": e, "defer": int(r["n"]) - a}[state]
                self.assertEqual(sum(int(row[f"{state}_to_{s}"]) for s in STATES), count(ref))
                self.assertEqual(sum(int(row[f"{s}_to_{state}"]) for s in STATES), count(row))


if __name__ == "__main__":
    unittest.main()
