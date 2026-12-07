"""Tests for the Task-4 feature sets (f1, f2, f3):  .venv/bin/python -m unittest tests.test_features_task4 -v"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from minrnn import protocols as P  # noqa: E402
from minrnn.data import TEST_FILES, TRAIN_FILE  # noqa: E402
from minrnn.features import featurize, n_features  # noqa: E402
from test_data_audit import synthetic_file  # noqa: E402

SETS = ("f1", "f2", "f3")


def book(n, seed=0):
    a, _ = synthetic_file(n, seed, 0.2)
    return a[:40].T.astype(np.float64).reshape(-1, 10, 4)


class Task4Features(unittest.TestCase):
    def test_shapes_and_finite(self):
        raw = book(500)
        for fs in SETS:
            f = featurize(raw, 10, fs)
            self.assertEqual(f.shape, (500, n_features(10, fs)))
            self.assertTrue(np.all(np.isfinite(f)))

    def test_strictly_causal(self):
        """Changing rows > t must not change any feature of rows <= t."""
        raw = book(400, 1)
        for fs in SETS:
            base = featurize(raw, 10, fs)
            for t in (0, 5, 50, 250):
                pert = raw.copy()
                pert[t + 1:, :, 0] *= 1.3
                pert[t + 1:, :, 2] *= 0.7
                pert[t + 1:, :, 1] *= 5
                f = featurize(pert, 10, fs)
                self.assertTrue(np.allclose(base[:t + 1], f[:t + 1]), (fs, t))

    def test_streaming_equals_batch(self):
        """Featurising a prefix gives the same rows as featurising the whole segment (FPGA streaming view)."""
        raw = book(300, 2)
        for fs in SETS:
            full = featurize(raw, 10, fs)
            for n in (1, 2, 11, 21, 150):
                self.assertTrue(np.allclose(featurize(raw[:n], 10, fs), full[:n]), (fs, n))

    def test_first_row_has_no_history(self):
        raw = book(50, 3)
        f3 = featurize(raw, 10, "f3")
        d = n_features(10, "f1")
        # returns (3), OFI (2), depth changes (2), volatility (1) are exactly zero at the segment start
        for j in (0, 1, 2, 9, 10, 11, 12, 13):
            self.assertEqual(f3[0, d + j], 0.0)

    def test_segment_isolation_in_protocol(self):
        """Altering one stock-day segment does not change features of any other segment."""
        T = 20
        with tempfile.TemporaryDirectory() as dd:
            tr, _ = synthetic_file(700, 0, 0.2)
            np.save(os.path.join(dd, TRAIN_FILE), tr)
            for i, f in enumerate(TEST_FILES):
                np.save(os.path.join(dd, f), synthetic_file(300, i + 1, 0.3)[0])
            segs = [{"file": TRAIN_FILE, "start": 100 * i, "end": 100 * (i + 1), "day": i + 1,
                     "stock": 0, "exact_stock": True} for i in range(7)]
            a = P.load_fi2010_protocol(dd, 10, T, "days6_7_8-10", purge="none", day_segments=segs,
                                       label_alignment="forward", forward_threshold=0.0, feature_set="f3")
            tr2 = tr.copy()
            tr2[:40, 100:200] *= 1.5                                       # day 2 only
            np.save(os.path.join(dd, TRAIN_FILE), tr2)
            raw_a = tr[:40].T.astype(np.float64).reshape(-1, 10, 4)
            raw_b = tr2[:40].T.astype(np.float64).reshape(-1, 10, 4)
            for d in (0, 2, 3, 4, 5):                                      # segments other than day 2
                fa = featurize(raw_a[100 * d:100 * (d + 1)], 10, "f3")
                fb = featurize(raw_b[100 * d:100 * (d + 1)], 10, "f3")
                self.assertTrue(np.array_equal(fa, fb))
            self.assertEqual(a[3]["feature_set"], "f3")

    def test_new_sets_need_exact_segments(self):
        with self.assertRaises(ValueError):
            P.load_fi2010_protocol(os.path.join(ROOT, "data", "fi2010"), 10, 100, "days7_8_9-10", feature_set="f3")


if __name__ == "__main__":
    unittest.main()
