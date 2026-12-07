"""Automated tests for the FI-2010 data audit.

    .venv/bin/python -m unittest tests.test_data_audit -v

Synthetic tests always run.  Tests marked [real data] need data/fi2010/*.npy and are skipped otherwise.
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "data_audit"))

import audit_lib as L  # noqa: E402
from minrnn import protocols as P  # noqa: E402
from minrnn.data import TEST_FILES, TRAIN_FILE, WindowedSplit, load_fi2010  # noqa: E402
from minrnn.features import apply_norm, fit_norm  # noqa: E402

DATA = os.path.join(ROOT, "data", "fi2010")
HAVE_DATA = all(os.path.exists(os.path.join(DATA, f)) for f in [TRAIN_FILE] + TEST_FILES)


def synthetic_file(n, seed, base_price, n_breaks=0):
    """45 x n array in the converted .npy layout: 40 LOB rows + 5 label rows (values 1/2/3).
    Price level jumps by +50% at each of the n_breaks evenly spaced 'stock' boundaries."""
    rng = np.random.default_rng(seed)
    a = np.zeros((45, n), np.float32)
    level = np.full(n, base_price)
    brk = [n * (i + 1) // (n_breaks + 1) for i in range(n_breaks)]
    for b in brk:
        level[b:] *= 1.5
    mid = level * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    for lv in range(10):
        a[4 * lv] = mid + 1e-4 * (lv + 1)
        a[4 * lv + 1] = rng.integers(1, 100, n) * 1e-5
        a[4 * lv + 2] = mid - 1e-4 * (lv + 1)
        a[4 * lv + 3] = rng.integers(1, 100, n) * 1e-5
    a[40:] = rng.integers(1, 4, (5, n))
    return a, brk


class SyntheticWindows(unittest.TestCase):
    def test_window_length_and_endpoint_label(self):
        T, n = 100, 1000
        X = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 3)   # row value == row index
        y = torch.arange(n) % 3
        s = WindowedSplit(X, y, T)
        self.assertEqual(len(s), n - T + 1)
        xb, yb = next(s.batches(len(s), False, "cpu"))
        self.assertEqual(xb.shape[1], T)
        last = xb[:, -1, 0].long()
        self.assertTrue(torch.equal(yb, last % 3))                # label = label of window end row
        self.assertTrue(torch.all(xb[:, -1, 0] - xb[:, 0, 0] == T - 1))   # consecutive rows only

    def test_windows_never_straddle_breaks(self):
        T, n, breaks = 10, 200, [37, 120]
        ends = L.windows_in_segments(n, T, breaks)
        self.assertFalse(L.crossing_windows(ends, T, breaks).any())
        expected = (37 - T + 1) + (120 - 37 - T + 1) + (200 - 120 - T + 1)
        self.assertEqual(len(ends), expected)
        for e in ends:
            rows = np.arange(e - T + 1, e + 1)
            self.assertEqual(len({int(np.searchsorted(breaks, r, "right")) for r in rows}), 1)

    def test_crossing_detection(self):
        ends = np.arange(9, 30)          # all windows of T=10 in 30 rows
        m = L.crossing_windows(ends, 10, [15])
        self.assertEqual(int(m.sum()), 9)                    # windows ending at 15..23
        self.assertTrue(m[ends.tolist().index(15)] and not m[ends.tolist().index(14)]
                        and not m[ends.tolist().index(24)])

    def test_segment_windows_matches_lib(self):
        a = P.segment_windows(500, 50, 7, [100, 333])[0]
        b = L.windows_in_segments(500, 50, [100, 333], purge=7)
        self.assertTrue(np.array_equal(a, b))


class SyntheticPurge(unittest.TestCase):
    def test_purge_removes_exactly_support_rows_per_segment(self):
        T, n, breaks = 20, 300, [100, 200]
        base = L.windows_in_segments(n, T, breaks, 0)
        for S in (0, 1, 3, 10):
            kept = L.windows_in_segments(n, T, breaks, S)
            self.assertEqual(len(base) - len(kept), 3 * S)
            cuts = [0] + breaks + [n]
            for e in kept:                           # every kept label's support stays in-segment
                seg_end = min(c for c in cuts if c > e)
                self.assertLess(e + S, seg_end)

    def test_support_crosses_boundary(self):
        ends = np.arange(80, 100)
        self.assertEqual(int(L.support_crosses(ends, 5, 100).sum()), 5)   # ends 95..99

    def test_purge_rows_modes(self):
        self.assertEqual(P.purge_rows(10, "empirical"), 1)
        self.assertEqual(P.purge_rows(50, "nominal"), 5)
        self.assertEqual(P.purge_rows(100, "conservative"), 100)
        self.assertEqual(P.purge_rows(20, "none"), 0)

    def test_label_support_recovery_synthetic(self):
        """A label built backward-shifted with (k, s) is recovered exactly by the probe."""
        rng = np.random.default_rng(1)
        mid = np.exp(np.cumsum(rng.normal(0, 1e-3, 5000)))
        k, s = 5, 4
        lab = L.classify(L.shifted(L.smoothed_return(mid, k), s), 0.0)
        best = max(((L.agreement(L.shifted(L.smoothed_return(mid, kk), ss), lab, 0.0)[0], kk, ss)
                    for kk in range(1, 8) for ss in range(0, 7)))
        self.assertEqual(best[1:], (k, s))
        self.assertAlmostEqual(best[0], 1.0)
        self.assertEqual(L.support_interval(k, s), (-4, 1))


class SyntheticNormalisation(unittest.TestCase):
    def test_apply_norm_uses_given_stats_only(self):
        rng = np.random.default_rng(0)
        tr = rng.normal(size=(1000, 4)).astype(np.float32)
        mu, sd = fit_norm(tr)
        va = rng.normal(50, 9, size=(300, 4)).astype(np.float32)
        z = apply_norm(va, mu, sd)
        self.assertTrue(np.allclose(z, (va - mu) / sd, atol=1e-5))
        self.assertGreater(abs(float(z.mean())), 10)        # not re-centred on validation data

    def test_protocol_loader_norm_independent_of_val_test(self):
        """Change validation/test files drastically: training mu/sd must not move."""
        with tempfile.TemporaryDirectory() as d:
            tr, _ = synthetic_file(3000, 0, 0.2, n_breaks=2)
            tests = [synthetic_file(800, i + 1, 0.3, n_breaks=1)[0] for i in range(3)]
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for f, a in zip(TEST_FILES, tests):
                np.save(os.path.join(d, f), a)
            out1 = P.load_fi2010_protocol(d, 10, 50, "days7_8_9-10", purge="nominal")
            for f, a in zip(TEST_FILES, tests):
                b = a.copy()
                b[:40] = b[:40] * 1000 + 7
                np.save(os.path.join(d, f), b)
            out2 = P.load_fi2010_protocol(d, 10, 50, "days7_8_9-10", purge="nominal")
            self.assertTrue(np.array_equal(out1[3]["mu"], out2[3]["mu"]))
            self.assertTrue(np.array_equal(out1[3]["sd"], out2[3]["sd"]))
            self.assertTrue(torch.equal(out1[0].X, out2[0].X))
            self.assertFalse(torch.equal(out1[1].X, out2[1].X))

    def test_historical_loader_norm_independent_of_val_and_test(self):
        """Historical loader: perturbing the last 20% of the train file and the test files leaves
        the training statistics unchanged."""
        with tempfile.TemporaryDirectory() as d:
            tr, _ = synthetic_file(2000, 0, 0.2)
            tests = [synthetic_file(500, i + 1, 0.3)[0] for i in range(3)]
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for f, a in zip(TEST_FILES, tests):
                np.save(os.path.join(d, f), a)
            mu1 = load_fi2010(d, 10, 50)[3]["mu"]
            tr2 = tr.copy()
            tr2[:40, 1600:] = tr2[:40, 1600:] * 50 + 3          # validation rows only
            np.save(os.path.join(d, TRAIN_FILE), tr2)
            for f, a in zip(TEST_FILES, tests):
                np.save(os.path.join(d, f), a * 9)
            mu2 = load_fi2010(d, 10, 50)[3]["mu"]
            self.assertTrue(np.array_equal(mu1, mu2))


class SyntheticProtocol(unittest.TestCase):
    def test_proposed_protocol_counts_and_partitions(self):
        T = 50
        with tempfile.TemporaryDirectory() as d:
            tr, brk = synthetic_file(3000, 0, 0.2, n_breaks=4)
            tests = [synthetic_file(800 + 100 * i, i + 1, 0.3, n_breaks=1) for i in range(3)]
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for f, (a, _) in zip(TEST_FILES, tests):
                np.save(os.path.join(d, f), a)
            self.assertEqual(P.candidate_stock_breaks(tr), brk)
            for h, mode in ((10, "nominal"), (100, "conservative"), (50, "none")):
                S = P.purge_rows(h, mode)
                trn, val, tst, info = P.load_fi2010_protocol(d, h, T, "days7_8_9-10", purge=mode)
                self.assertEqual(len(trn), 3000 - 5 * (T - 1) - 5 * S)
                self.assertEqual(len(val), 800 - 2 * (T - 1) - 2 * S)
                self.assertEqual(len(tst), (900 + 1000) - 4 * (T - 1) - 4 * S)
                self.assertEqual([r["source"] for r in info["segments"]["val"]], [TEST_FILES[0]])
                xb, yb = next(val.batches(len(val), False, "cpu"))
                self.assertEqual(xb.shape[1], T)

    def test_days6_requires_day_segments(self):
        with self.assertRaises(ValueError):
            P.load_fi2010_protocol(DATA, 10, 100, "days6_7_8-10")

    def test_days6_with_supplied_segments(self):
        T = 20
        with tempfile.TemporaryDirectory() as d:
            tr, _ = synthetic_file(700, 0, 0.2)
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for i, f in enumerate(TEST_FILES):
                np.save(os.path.join(d, f), synthetic_file(300, i + 1, 0.3)[0])
            segs = [{"file": TRAIN_FILE, "start": 100 * i, "end": 100 * (i + 1), "day": i + 1}
                    for i in range(7)]
            trn, val, tst, _ = P.load_fi2010_protocol(d, 10, T, "days6_7_8-10", purge="none",
                                                      day_segments=segs)
            self.assertEqual(len(trn), 6 * (100 - T + 1))
            self.assertEqual(len(val), 100 - T + 1)
            self.assertEqual(len(tst), 3 * (300 - T + 1))


class SyntheticRealignment(unittest.TestCase):
    def test_realigned_label_comes_from_t_plus_shift_within_segment(self):
        T = 20
        with tempfile.TemporaryDirectory() as d:
            tr, brk = synthetic_file(600, 0, 0.2, n_breaks=1)
            tr[40:] = (np.arange(600) % 3 + 1)[None, :]          # label value encodes its row
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for i, f in enumerate(TEST_FILES):
                np.save(os.path.join(d, f), synthetic_file(200, i + 1, 0.3)[0])
            for h in (10, 50, 100):
                s = P.REALIGN_SHIFT[h]
                trn, *_ = P.load_fi2010_protocol(d, h, T, "days7_8_9-10", purge="none",
                                                 label_alignment="realigned")
                ends = trn.index.numpy() + T - 1
                labs = trn.labels[trn.index].numpy()
                self.assertTrue(np.array_equal(labs, (ends + s) % 3))
                seg_end = np.where(ends < brk[0], brk[0], 600)
                self.assertTrue(np.all(ends + s < seg_end))
                self.assertEqual(len(trn), 600 - 2 * (T - 1) - 2 * s)

    def test_historical_rejects_realignment(self):
        with self.assertRaises(ValueError):
            P.load_fi2010_protocol(DATA, 10, 100, "historical", label_alignment="realigned")


class SyntheticForwardLabels(unittest.TestCase):
    def test_forward_labels_use_only_rows_t_to_t_plus_k_inside_segment(self):
        T = 20
        with tempfile.TemporaryDirectory() as d:
            tr, brk = synthetic_file(800, 0, 0.2, n_breaks=1)
            np.save(os.path.join(d, TRAIN_FILE), tr)
            for i, f in enumerate(TEST_FILES):
                np.save(os.path.join(d, f), synthetic_file(300, i + 1, 0.3)[0])
            for h in (10, 50):
                k = P.LABEL_ROW_K[h]
                trn, val, _, info = P.load_fi2010_protocol(d, h, T, "days7_8_9-10", purge="none",
                                                           label_alignment="forward", forward_threshold=1e-4)
                mid = 0.5 * (tr[0].astype(np.float64) + tr[2].astype(np.float64))
                ends = trn.index.numpy() + T - 1
                labs = trn.labels[trn.index].numpy()
                seg_end = np.where(ends < brk[0], brk[0], 800)
                self.assertTrue(np.all(ends + k < seg_end))            # support stays inside the segment
                ret = np.array([mid[e + 1:e + k + 1].mean() / mid[e] - 1 for e in ends])
                exp = np.where(ret > 1e-4, 0, np.where(ret < -1e-4, 2, 1))
                self.assertTrue(np.array_equal(labs, exp))
                self.assertEqual(len(trn), 800 - 2 * (T - 1) - 2 * k)

    def test_forward_threshold_fitted_on_training_only(self):
        T = 20
        with tempfile.TemporaryDirectory() as d:
            tr, _ = synthetic_file(800, 0, 0.2)
            np.save(os.path.join(d, TRAIN_FILE), tr)
            tests = [synthetic_file(300, i + 1, 0.3)[0] for i in range(3)]
            for f, a in zip(TEST_FILES, tests):
                np.save(os.path.join(d, f), a)
            th1 = P.load_fi2010_protocol(d, 100, T, "days7_8_9-10", label_alignment="forward")[3]["forward_threshold"]
            for f, a in zip(TEST_FILES, tests):
                b = a.copy()
                b[:40] *= np.linspace(1, 3, b.shape[1])[None, :].astype(np.float32)   # violent val/test trend
                np.save(os.path.join(d, f), b)
            th2 = P.load_fi2010_protocol(d, 100, T, "days7_8_9-10", label_alignment="forward")[3]["forward_threshold"]
            self.assertEqual(th1, th2)


class SyntheticIdentities(unittest.TestCase):
    def test_row_ids_and_window_hash(self):
        X = np.array([[1, 2], [3, 4], [1, 2], [5, 6], [3, 4], [5, 6]], np.float32)
        ids = L.row_ids(X)
        self.assertEqual(ids[0], ids[2])
        self.assertEqual(ids[1], ids[4])
        h = L.window_hashes(ids, 2)
        self.assertEqual(int(h[3]), int(L.window_hashes(ids[3:5], 2)[0]))
        self.assertNotEqual(int(h[0]), int(h[1]))
        # windows (rows 1,2)=(3,4),(1,2) vs (rows 4,5)=(3,4),(5,6): different
        self.assertNotEqual(int(h[1]), int(h[4]))

    def test_longest_shared_run(self):
        a = np.array([10, 11, 12, 13, 14, 15])
        b = np.array([99, 12, 13, 14, 98, 10])
        n, ia, ib, shared = L.longest_shared_run(a, b)
        self.assertEqual((n, ia, ib, shared), (3, 2, 1, 4))

    def test_mcc(self):
        m = L.metrics_from_confusion([[10, 0, 0], [0, 10, 0], [0, 0, 10]])
        self.assertAlmostEqual(m["mcc"], 1.0)
        m = L.metrics_from_confusion([[5, 5, 0], [5, 5, 0], [0, 0, 0]])
        self.assertAlmostEqual(m["mcc"], 0.0)


@unittest.skipUnless(HAVE_DATA, "real FI-2010 .npy files not present")
class RealData(unittest.TestCase):
    def test_historical_protocol_is_load_fi2010(self):
        """[real data] historical mode is bit-identical to minrnn.data.load_fi2010."""
        a = load_fi2010(DATA, 10, 100)
        b = P.load_fi2010_protocol(DATA, 10, 100, "historical")
        for s1, s2 in zip(a[:3], b[:3]):
            self.assertTrue(torch.equal(s1.index, s2.index))
            self.assertTrue(torch.equal(s1.X, s2.X))
            self.assertTrue(torch.equal(s1.labels, s2.labels))
        tab = P.historical_tables(DATA, 10, 100)
        self.assertEqual([len(s) for s in a[:3]],
                         [tab["train"]["n_windows"], tab["val"]["n_windows"], tab["test"]["n_windows"]])

    def test_labels_not_in_features_and_endpoint(self):
        """[real data] the 40 inputs are the LOB rows; labels come from row 40+idx at the window end."""
        tr = np.load(os.path.join(DATA, TRAIN_FILE))
        trn, val, _, info = load_fi2010(DATA, 50, 100)
        X = apply_norm(tr[:40].T.astype(np.float64).reshape(-1, 10, 4).reshape(-1, 40).astype(np.float32),
                       info["mu"], info["sd"])
        self.assertTrue(np.allclose(trn.X.numpy(), X[:len(trn.X)]))
        xb, yb = next(trn.batches(64, False, "cpu"))
        self.assertTrue(np.array_equal(yb.numpy(), tr[43, 99:99 + 64].astype(np.int64) - 1))

    def test_proposed_protocol_real(self):
        """[real data] proposed protocol: windows inside segments, val = day 8 only."""
        trn, val, tst, info = P.load_fi2010_protocol(DATA, 10, 100, "days7_8_9-10", purge="conservative")
        for name, sp in (("train", trn), ("val", val), ("test", tst)):
            ends = sp.index.numpy() + 99
            for seg in info["segments"][name]:
                lo, hi = seg["offset"], seg["offset"] + seg["n_rows"]
                e = ends[(ends >= lo) & (ends < hi)] - lo
                self.assertFalse(L.crossing_windows(e, 100, seg["cuts"][1:-1]).any())
                self.assertEqual(len(e), seg["n_windows"])
        self.assertEqual(info["segments"]["val"][0]["source"], TEST_FILES[0])


SEGS = os.path.join(ROOT, "data_official", "day_segments.json")


@unittest.skipUnless(HAVE_DATA and os.path.exists(SEGS), "official day segments not recovered")
class RecommendedProtocolReal(unittest.TestCase):
    def test_segments_cover_files_exactly(self):
        """[real data] recovered segments tile every local file exactly once; 5 stocks per day."""
        segs = P.load_day_segments(SEGS)
        for f in [TRAIN_FILE] + TEST_FILES:
            n = np.load(os.path.join(DATA, f), mmap_mode="r").shape[1]
            cov = np.zeros(n, int)
            for g in segs:
                if g["file"] == f:
                    cov[g["start"]:g["end"]] += 1
            self.assertTrue(np.all(cov == 1), f)
        for d in range(1, 11):
            self.assertEqual(sum(1 for g in segs if g["day"] == d), 5)

    def test_days6_realigned_conservative(self):
        """[real data] days 1-6 / 7 / 8-10: windows inside segments, purge and realignment respected."""
        segs = P.load_day_segments(SEGS)
        for h in (10, 100):
            trn, val, tst, info = P.load_fi2010_protocol(DATA, h, 100, "days6_7_8-10", purge="conservative",
                                                         day_segments=segs, label_alignment="realigned")
            S, sh = info["purge_rows"], info["label_shift_rows"]
            self.assertEqual((S, sh), (10 * P.LABEL_ROW_K[h], P.REALIGN_SHIFT[h]))
            self.assertTrue(all(" day 7" in r["source"] for r in info["segments"]["val"]))
            self.assertTrue(all(int(r["source"].split(" day ")[1].split()[0]) <= 6 for r in info["segments"]["train"]))
            for name, sp in (("train", trn), ("val", val), ("test", tst)):
                ends = sp.index.numpy() + 99
                for seg in info["segments"][name]:
                    lo, hi = seg["offset"], seg["offset"] + seg["n_rows"]
                    e = ends[(ends >= lo) & (ends < hi)]
                    self.assertEqual(len(e), max(0, seg["n_rows"] - 99 - max(S, sh)))
                    if len(e):
                        self.assertGreaterEqual(e.min() - 99, lo)
                        self.assertLess(e.max() + max(S, sh), hi)


if __name__ == "__main__":
    unittest.main()
