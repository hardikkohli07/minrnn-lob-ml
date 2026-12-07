"""
FI-2010 data-leakage and sequence-integrity audit.  Read-only with respect to data/ and existing
results; writes only to results/data_audit/.

    .venv/bin/python scripts/data_audit/run_audit.py            # ~1-2 min on an M-series Mac
    FI2010_AUDIT_CACHE=/some/scratch/dir  ... (optional cache of parsed text files)

No model is trained.  The only fitting is a small logistic-regression probe of the labels
(section B), which uses the raw files, not the project's models.
"""
import csv
import glob
import gzip
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import audit_lib as L  # noqa: E402
import fi2010_raw as R  # noqa: E402

OUT = os.path.join(ROOT, "results", "data_audit")
T = 100
HS = [10, 20, 30, 50, 100]
HS_HIST = [10, 20, 50, 100]          # horizons used by run_all.py / the historical experiments
LOG = []
EPS = 1e-9   # "zero" threshold above float round-off (one price tick is ~3e-4 relative)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"wrote {name}")


def mid_of(a):
    return 0.5 * (np.asarray(a[0], np.float64) + np.asarray(a[2], np.float64))


# =============================================================================== A provenance
def provenance(txt):
    log("== A. provenance")
    files = {}
    total = 0
    for n in R.FILES:
        a, b = txt[n], R.load_npy(n)
        P = a[[4 * i for i in range(10)] + [4 * i + 2 for i in range(10)]]
        V = a[[4 * i + 1 for i in range(10)] + [4 * i + 3 for i in range(10)]]
        files[n] = {
            "txt_sha256": R.sha256(os.path.join(R.TXT_DIR, n + ".txt")),
            "npy_sha256": R.sha256(os.path.join(R.NPY_DIR, n + ".npy")),
            "txt_shape": list(a.shape), "npy_shape": list(b.shape), "npy_dtype": str(b.dtype),
            "npy_lob_equals_float32_txt": bool(np.array_equal(b[:40], a[:40].astype(np.float32))),
            "npy_labels_equal_txt_rows_145_149": bool(np.array_equal(b[40:], a[144:149].astype(np.float32))),
            "max_abs_float32_rounding_error_lob": float(np.abs(b[:40].astype(np.float64) - a[:40]).max()),
            "label_values": {str(r + 1): sorted(np.unique(a[r]).tolist()) for r in range(144, 149)},
            "nan_count": int(np.isnan(a).sum()),
            "ask1_ge_bid1_frac": float(np.mean(a[0] >= a[2])),
            "ask_prices_nondecreasing_with_level": bool(np.all(np.diff(a[[4 * i for i in range(10)]], axis=0) >= 0)),
            "bid_prices_nonincreasing_with_level": bool(np.all(np.diff(a[[4 * i + 2 for i in range(10)]], axis=0) <= 0)),
            "prices_on_1e-4_grid": float(np.abs(P * 1e4 - np.round(P * 1e4)).max()) < 1e-6,
            "volumes_on_1e-5_grid": float(np.abs(V * 1e5 - np.round(V * 1e5)).max()) < 1e-6,
            "price_range": [float(P[P > 0].min()), float(P.max())],
            "volume_range": [float(V[V > 0].min()), float(V.max())],
            "constant_rows_among_41_144": [int(r + 1) for r in range(40, 144) if np.all(a[r] == a[r, 0])],
        }
        total += a.shape[1]
    obj = {
        "source_of_local_files": "DeepLOB authors' GitHub mirror (scripts/download_fi2010.py URL); data.zip "
                                 "and 'data 2.zip' in the repo root contain the same four .txt files",
        "official_release": "Ntakaris et al. (2018) J. Forecasting 37(8) doi:10.1002/for.2543; arXiv:1705.03233; "
                            "Fairdata/Etsin dataset 73eb48d7-4dbc-4a10-a52a-da745b47a649 "
                            "(doi:10.23729/0ee3ad4e-6b1d-4f02-9ba6-eac8d2c1d1d0)",
        "local_files_present": R.FILES,
        "official_files_not_present_locally": "all other folds (Train/Test_CF_1..6, Train_CF_8..9), Auction "
                                              "variants, Zscore/MinMax variants",
        "total_observations_in_four_files": total,
        "paper_stated_representation_count": 394337,
        "four_files_cover_entire_dataset_without_overlap_in_count": total == 394337,
        "files": files,
        "facts_from_paper": {
            "stocks": ["KESBV (Kesko)", "OUT1V (Outokumpu)", "SAMPO (Sampo)", "RTRKS (Rautaruukki)",
                       "WRT1V (Wartsila)"],
            "exchange": "NASDAQ OMX Nordic, Helsinki (ITCH feed)",
            "period": "10 consecutive trading days, 1-14 June 2010",
            "no_auction": "auction periods excluded; events 10:30-18:00 kept (paper Sec. 3.1)",
            "sampling": "each representation summarises 10 consecutive events (Sec. 3.4); ~4M events -> "
                        "394,337 representations; the paper does not state whether the 10-event blocks "
                        "are non-overlapping (4e6/10 ~ 4e5 is consistent with non-overlapping blocks)",
            "rows_1_40": "10 levels x (ask price, ask volume, bid price, bid volume); level ordering verified "
                         "empirically here (ask prices increase, bid prices decrease with level)",
            "rows_41_144": "hand-crafted features u2..u9 (Table 4); not used by this repository",
            "rows_145_149": "labels for horizons k = 1, 2, 3, 5, 10 (paper Eq. 8; row semantics not stated "
                            "in the paper, established by convention/DeepLOB code)",
            "label_formula": "l = (mean(m_{i+1..i+k}) - m_i) / m_i, threshold 0.002; classes 1 (>= 0.002), "
                             "2 (between), 3 (<= -0.002)",
            "class_mapping_used_here": "file value v -> class v-1: 0 = up, 1 = stationary, 2 = down",
            "decimal_precision": "x / 10^k with k the smallest integer giving |x| < 1 (Eq. 7); the paper does "
                                 "not say over which sample k is chosen",
            "cross_validation": "anchored day-based CV: train days 1..k, test day k+1 (9 folds implied)",
            "file_naming_inference": "Train_CF_7 = days 1-7; Test_CF_7/8/9 = days 8/9/10 (inferred from the "
                                     "anchored CV description and confirmed by the total count 394,337)",
        },
        "horizon_mapping": {
            "repository": "horizon 10/20/30/50/100 -> label row 145/146/147/148/149 (k = 1/2/3/5/10)",
            "literature": "DeepLOB and later papers call k = 1,2,3,5,10 horizons 10,20,30,50,100, i.e. one "
                          "stored row = 10 events",
            "verified_here": "see label_support_analysis.json: the label rows are NOT reproducible from the "
                             "stored mid-prices with the paper's forward definition and threshold",
        },
    }
    for n, f in files.items():
        log(f"  {n}: {f['txt_shape']} npy==float32(txt) {f['npy_lob_equals_float32_txt']} "
            f"labels equal {f['npy_labels_equal_txt_rows_145_149']}")
    log(f"  total observations {total} (paper: 394,337) -> {total == 394337}")
    dump("dataset_provenance.json", obj)
    return obj


# =============================================================================== B labels
def label_support(txt, segments):
    log("== B. label support")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    warnings.filterwarnings("ignore")
    res = {"definition_probe": {}, "paper_definition": {}, "saturation_probe": {}, "file_end_labels": {}}
    for n in R.FILES:
        a = txt[n]
        mid = mid_of(a)
        brk = segments[n]["candidate_breaks"]
        inside = np.ones(len(mid), bool)            # exclude rows within 20 of a candidate break
        for b in brk:
            inside[max(0, b - 20):b + 20] = False
        d, p = {}, {}
        for h in HS:
            k = L.K_ROWS[h]
            lab = a[L.LABEL_ROW[h]]
            maj = float(np.bincount(lab.astype(int)).max() / len(lab))
            grid = []
            for kk in range(1, 16):
                f = L.smoothed_return(mid, kk)
                for s in range(-3, 16):
                    r = L.shifted(f, s)
                    r[~inside] = np.nan
                    grid.append((L.agreement(r, lab, EPS)[0], kk, s))
            grid.sort(reverse=True)
            fwd = {}
            for kk in (k, 10 * k):
                r = L.smoothed_return(mid, kk)
                r[~inside] = np.nan
                ok = ~np.isnan(r)
                best_thr = max(((L.agreement(r, lab, th)[0], th) for th in
                                np.quantile(np.abs(r[ok]), np.linspace(0.02, 0.98, 49))))
                fwd[f"k_rows={kk}"] = {"agreement_thr_0.002": L.agreement(r, lab, 0.002)[0],
                                       "best_agreement": best_thr[0], "best_thr": float(best_thr[1])}
            bk, bs = grid[0][1], grid[0][2]
            d[str(h)] = {"label_row_1based": L.LABEL_ROW[h] + 1, "majority_class_rate": maj,
                         "best_fit": {"agreement": grid[0][0], "k_rows": bk, "shift_rows": bs,
                                      "support_rows_relative_to_t": list(L.support_interval(bk, bs)),
                                      "threshold": EPS},
                         "top5": [{"agreement": g[0], "k_rows": g[1], "shift_rows": g[2]} for g in grid[:5]]}
            p[str(h)] = fwd
            log(f"  {n[:20]} h={h}: best (k={bk}, shift={bs}) agree {grid[0][0]:.3f} support "
                f"{L.support_interval(bk, bs)}; forward k={k} thr.002 {fwd[f'k_rows={k}']['agreement_thr_0.002']:.3f} "
                f"(majority {maj:.3f})")
        res["definition_probe"][n] = d
        res["paper_definition"][n] = p
        # last rows of each file still carry labels: how is the label defined there?
        res["file_end_labels"][n] = {str(h): {"labels_present_in_last_k_rows": bool(
            np.all(np.isin(a[L.LABEL_ROW[h], -10 * L.K_ROWS[h]:], [1, 2, 3])))} for h in HS}

    # saturation: how well do mid-price changes in rows [t-20, t+h] predict the label?
    def lagmat(a, lo, hi):
        mid = mid_of(a)
        lr = np.zeros_like(mid)
        lr[1:] = np.log(mid[1:] / mid[:-1]) * 1e4
        t = np.arange(-lo, len(mid) - max(hi, 0))
        X = np.stack([lr[t + o] for o in range(lo, hi + 1)], 1)
        return np.sign(X) * np.log1p(np.abs(X)), t

    tr = txt[R.FILES[0]]
    te = {n: txt[n] for n in R.FILES[1:]}
    rng = np.random.default_rng(0)
    for h in HS:
        row = L.LABEL_ROW[h]
        out = {}
        for hh in [-1, 0, 1, 2, 3, 5, 10, 20, 50, 100]:
            Xa, ta = lagmat(tr, -20, hh)
            sel = rng.choice(len(ta), 60000, replace=False)
            clf = LogisticRegression(max_iter=400).fit(Xa[sel], tr[row, ta[sel]])
            accs, f1s, ns = [], [], []
            for n, a in te.items():
                Xb, tb = lagmat(a, -20, hh)
                pr = clf.predict(Xb)
                y = a[row, tb]
                accs.append(float(np.mean(pr == y)))
                f1s.append(float(f1_score(y, pr, average="macro")))
                ns.append(len(y))
            w = np.array(ns) / sum(ns)
            out[str(hh)] = {"test_accuracy": float(np.dot(accs, w)), "test_macro_f1": float(np.dot(f1s, w))}
        res["saturation_probe"][str(h)] = out
        log(f"  saturation h={h}: " + " ".join(f"[t-20,t{int(k):+d}] F1 {v['test_macro_f1']:.3f}"
                                              for k, v in out.items()))
    res["saturation_probe_method"] = (
        "multinomial logistic regression on signed-log mid-price changes (bps) of stored rows t-20..t+h; "
        "fit on 60,000 random rows of Train_CF_7, evaluated on Test_CF_7/8/9 (row-weighted). Offset -1 = "
        "only rows strictly before t; 0 = rows up to t (exactly what a window ending at t contains).")
    # same probe, but with the label for row t read from row t + s (minrnn.protocols REALIGN_SHIFT)
    from minrnn.protocols import REALIGN_SHIFT
    res["saturation_probe_realigned"] = {}
    for h in HS:
        row, s = L.LABEL_ROW[h], REALIGN_SHIFT[h]
        out = {}
        for hh in [0, 1, L.K_ROWS[h], L.K_ROWS[h] + 5]:
            Xa, ta = lagmat(tr, -20, hh)
            keep = ta + s < tr.shape[1]
            Xa, ta = Xa[keep], ta[keep]
            sel = rng.choice(len(ta), 60000, replace=False)
            clf = LogisticRegression(max_iter=400).fit(Xa[sel], tr[row, ta[sel] + s])
            accs, f1s, ns = [], [], []
            for n, a in te.items():
                Xb, tb = lagmat(a, -20, hh)
                kb = tb + s < a.shape[1]
                pr = clf.predict(Xb[kb])
                y = a[row, tb[kb] + s]
                accs.append(float(np.mean(pr == y)))
                f1s.append(float(f1_score(y, pr, average="macro")))
                ns.append(len(y))
            w = np.array(ns) / sum(ns)
            out[str(hh)] = {"test_accuracy": float(np.dot(accs, w)), "test_macro_f1": float(np.dot(f1s, w))}
        res["saturation_probe_realigned"][str(h)] = out
        log(f"  realigned h={h} (shift {s}): " + " ".join(f"[t-20,t{int(k):+d}] F1 {v['test_macro_f1']:.3f}"
                                                         for k, v in out.items()))
    sat = res["saturation_probe"]
    res["interpretation"] = {
        "paper_forward_definition_reproduced": False,
        "evidence": "With the paper's forward formula and thr 0.002 the agreement equals the majority-class "
                    "rate (threshold far too large for stored-row mid moves); even with the best threshold "
                    "forward returns agree on only ~0.5-0.7 of rows. A backward-shifted version with k = "
                    "1/2/3/5/10 stored rows, shift k-1 (k=1: shift 1) and a zero threshold (1e-9, above float round-off) agrees on 0.84-0.94.",
        "empirical_future_support_rows": 1,
        "empirical_future_support_evidence": "label predictability saturates once row t+1 is visible; adding "
                                             "rows t+2..t+100 does not improve the probe",
        "in_window_predictability_macro_f1": {h: sat[str(h)]["0"]["test_macro_f1"] for h in HS},
        "in_window_predictability_macro_f1_realigned": {
            h: res["saturation_probe_realigned"][str(h)]["0"]["test_macro_f1"] for h in HS},
        "status": "label support recovered empirically but NOT exactly (agreement < 100%); mechanism "
                  "(label computed on event-level data / snapshot alignment) UNRESOLVED",
    }
    dump("label_support_analysis.json", res)
    return res


# =============================================================================== C segments
def segment_analysis(txt):
    log("== C. segments")
    seg = {}
    for n in R.FILES:
        a = txt[n]
        mid = mid_of(a)
        lr = np.abs(np.diff(np.log(mid)))
        brk = (np.nonzero(lr > 0.03)[0] + 1).tolist()
        cuts = [0] + brk + [len(mid)]
        pieces = [{"start": c0, "end": c1, "n_rows": c1 - c0, "mid_first": float(mid[c0]),
                   "mid_last": float(mid[c1 - 1]), "mid_median": float(np.median(mid[c0:c1]))}
                  for c0, c1 in zip(cuts[:-1], cuts[1:])]
        q = np.sort(lr)[::-1]
        seg[n] = {"candidate_breaks": brk, "break_abs_log_jumps": [float(lr[b - 1]) for b in brk],
                  "largest_non_break_abs_log_jump": float(q[len(brk)]),
                  "pieces": pieces}
        log(f"  {n}: candidate breaks {brk}  (next-largest jump {q[len(brk)]:.4f})")
    # heuristic day-boundary candidates: within-piece jumps > 0.5% (single-day test pieces show ~none)
    for n in R.FILES:
        a = txt[n]
        mid = mid_of(a)
        lr = np.abs(np.diff(np.log(mid)))
        for p in seg[n]["pieces"]:
            j = lr[p["start"]:p["end"] - 1]
            p["within_piece_jumps_gt_0.5pct"] = (np.nonzero(j > 0.005)[0] + p["start"] + 1).tolist()
    n_day_cand = sum(len(p["within_piece_jumps_gt_0.5pct"]) for p in seg[R.FILES[0]]["pieces"])
    n_test_cand = sum(len(p["within_piece_jumps_gt_0.5pct"]) for n in R.FILES[1:] for p in seg[n]["pieces"])
    log(f"  within-piece jumps > 0.5%: Train_CF_7 {n_day_cand} (30 day boundaries expected if stock-major), "
        f"single-day test files {n_test_cand} in total")
    # structure inference
    tr = seg[R.FILES[0]]["pieces"]
    n_tr = int(txt[R.FILES[0]].shape[1] * 0.8)
    val_pieces = [dict(p, rows_in_val=max(0, p["end"] - max(p["start"], n_tr))) for p in tr
                  if p["end"] > n_tr]
    obj = {
        "confirmed_boundaries": {
            "file_boundaries": "Train_CF_7 | Test_CF_7 | Test_CF_8 | Test_CF_9 (days 1-7 | 8 | 9 | 10)",
            "historical_test_concatenation_boundaries_rows": np.cumsum(
                [txt[n].shape[1] for n in R.FILES[1:]])[:-1].tolist(),
        },
        "heuristic_candidates": seg,
        "heuristic_rule": "|log(mid_t / mid_{t-1})| > 3% between consecutive stored rows (one row = 10 events)",
        "inferred_structure": {
            "test_files": "each single-day file shows exactly 4 candidate breaks -> 5 pieces whose price "
                          "levels repeat in the same order every day (~0.27, ~0.13, ~0.17, ~0.13, ~0.36): "
                          "consistent with one segment per stock, stocks concatenated in a fixed order",
            "train_file": "only 5 candidate breaks for 7 days x 5 stocks: consistent with STOCK-MAJOR "
                          "ordering (all 7 days of stock 1, then stock 2, ...); the 6 pieces match the "
                          "5 test price levels with one extra break (row 61150, 3.4% jump between pieces "
                          "at the same ~0.12-0.13 level), most plausibly an overnight gap inside the second "
                          "stock. Day boundaries inside each stock cannot be located from these files.",
            "status": "UNRESOLVED (heuristic, strong): no stock or day identifiers are shipped",
        },
        "day_boundary_candidates": {
            "rule": "within-piece consecutive-row |log mid jump| > 0.5% (largest within-piece jump in the "
                    "single-day test files is 0.50%)",
            "train_file_count": n_day_cand, "single_day_test_files_count": n_test_cand,
            "expected_if_stock_major": "30 (5 stocks x 6 overnight boundaries), one of which may coincide "
                                       "with the 3.4% break at row 61150",
            "status": "UNRESOLVED (heuristic candidates only; listed per piece in heuristic_candidates)"},
        "historical_validation_composition": {
            "val_mid_range": [float(mid_of(txt[R.FILES[0]])[n_tr:].min()), float(mid_of(txt[R.FILES[0]])[n_tr:].max())],
            "train_mid_range": [float(mid_of(txt[R.FILES[0]])[:n_tr].min()), float(mid_of(txt[R.FILES[0]])[:n_tr].max())],
            "validation_rows": [n_tr, int(txt[R.FILES[0]].shape[1])],
            "pieces_overlapping_validation": val_pieces,
            "finding": "the last 20% of Train_CF_7 lies entirely inside the last candidate stock piece; "
                       "under stock-major ordering, validation = the later days of ONE stock, and "
                       "training contains the other four stocks on the same calendar days",
        },
    }
    return seg, obj


# =============================================================================== D duplicates
def duplicates(npy, segments):
    log("== D. duplicates")
    X = {n: np.ascontiguousarray(np.asarray(npy[n][:40]).T) for n in R.FILES}       # float32, as loaded
    allX = np.concatenate([X[n] for n in R.FILES])
    ids = L.row_ids(allX)
    offs = np.cumsum([0] + [len(X[n]) for n in R.FILES])
    fid = {n: ids[offs[i]:offs[i + 1]] for i, n in enumerate(R.FILES)}
    n_tr = int(len(X[R.FILES[0]]) * 0.8)
    parts = {"train": fid[R.FILES[0]][:n_tr], "val": fid[R.FILES[0]][n_tr:],
             "test": np.concatenate([fid[n] for n in R.FILES[1:]])}
    res = {"row_level": {}, "window_level": {}, "cross_file_runs": {}, "note": ""}
    tot_unique = int(len(np.unique(ids)))
    res["row_level"]["total_rows"] = int(len(ids))
    res["row_level"]["distinct_rows"] = tot_unique
    for n in R.FILES:
        f = fid[n]
        adj = int(np.sum(f[1:] == f[:-1]))
        u, c = np.unique(f, return_counts=True)
        res["row_level"][n] = {"rows": int(len(f)), "distinct": int(len(u)),
                               "rows_in_duplicate_groups": int(c[c > 1].sum()),
                               "adjacent_repeats (row t == row t-1)": adj,
                               "extra_copies_non_adjacent": int(len(f) - len(u) - adj)}
    names = list(parts)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = parts[names[i]], parts[names[j]]
            sh = np.intersect1d(a, b)
            res["row_level"][f"{names[i]}&{names[j]}"] = {
                "distinct_rows_shared": int(len(sh)),
                f"{names[i]}_rows_with_a_copy_in_{names[j]}": int(np.isin(a, sh).sum()),
                f"{names[j]}_rows_with_a_copy_in_{names[i]}": int(np.isin(b, sh).sum())}
    # windows (historical protocol: windows over each partition's contiguous rows)
    wh = {k: L.window_hashes(v, T) for k, v in parts.items()}
    for k, v in wh.items():
        u, c = np.unique(v, return_counts=True)
        res["window_level"][k] = {"windows": int(len(v)), "distinct_windows": int(len(u)),
                                  "windows_in_duplicate_groups": int(c[c > 1].sum())}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = wh[names[i]], wh[names[j]]
            sh = np.intersect1d(a, b)
            confirmed = 0
            for hsh in sh[:1000]:
                ia = int(np.nonzero(a == hsh)[0][0])
                ib = int(np.nonzero(b == hsh)[0][0])
                confirmed += L.window_equal(parts[names[i]], ia, parts[names[j]], ib, T)
            res["window_level"][f"{names[i]}&{names[j]}"] = {
                "shared_window_hashes": int(len(sh)), "exactly_verified": int(confirmed)}
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = fid[R.FILES[i]], fid[R.FILES[j]]
            run = L.longest_shared_run(a, b)
            res["cross_file_runs"][f"{R.FILES[i]} vs {R.FILES[j]}"] = {
                "distinct_rows_shared": run[3], "longest_consecutive_shared_run": run[0],
                "run_start_a": run[1], "run_start_b": run[2]}
    res["note"] = ("Identity = exact float32 bytes of the 40 LOB inputs (what the loader sees; z-scoring "
                   "is a per-feature bijection so duplicates are preserved). Isolated repeats are expected "
                   "(the visible 10-level book can be unchanged across 10 events). A copied block of source "
                   "observations would appear as a long run of consecutive shared rows and as shared "
                   "100-row windows.")
    for k, v in res["row_level"].items():
        log(f"  rows {k}: {v}")
    for k, v in res["window_level"].items():
        log(f"  windows {k}: {v}")
    for k, v in res["cross_file_runs"].items():
        log(f"  runs {k}: {v}")
    return res, X, fid


# =============================================================================== E/F windows
def class_dist(y):
    c = L.class_counts(y)
    n = sum(c)
    return c, [x / n if n else 0 for x in c]


def protocol_tables(npy, segments):
    log("== E/F. historical vs proposed protocols")
    from minrnn.protocols import purge_rows
    trn = np.asarray(npy[R.FILES[0]])
    tests = [np.asarray(npy[n]) for n in R.FILES[1:]]
    te = np.concatenate(tests, axis=1)
    n_file = trn.shape[1]
    n_tr = int(n_file * 0.8)
    test_bounds = np.cumsum([t.shape[1] for t in tests])[:-1].tolist()
    brk_tr = segments[R.FILES[0]]["candidate_breaks"]
    brk_te = []
    for i, n in enumerate(R.FILES[1:]):
        off = 0 if i == 0 else int(np.cumsum([t.shape[1] for t in tests])[i - 1])
        brk_te += [b + off for b in segments[n]["candidate_breaks"]]

    split_rows, class_rows = [], []
    hist = {"definition": {
        "train": f"Train_CF_7 rows [0, {n_tr})", "val": f"Train_CF_7 rows [{n_tr}, {n_file})",
        "test": "Test_CF_7 + Test_CF_8 + Test_CF_9 concatenated", "window": T, "stride": 1,
        "label_index": "window end row (t = start + 99)", "gap_between_train_and_val": 0,
        "purge": "none", "normalisation": "z-score fitted on train rows [0, n_tr) (all rows)",
        "class_weights": "none", "code": "minrnn/data.py:load_fi2010, train.py"},
        "per_horizon": {}}
    tr_ends = np.arange(T - 1, n_tr)
    va_ends = np.arange(n_tr + T - 1, n_file)
    te_ends = np.arange(T - 1, te.shape[1])
    cross = {
        "train_windows_crossing_candidate_stock_breaks": int(L.crossing_windows(tr_ends, T, [b for b in brk_tr if b < n_tr]).sum()),
        "val_windows_crossing_candidate_stock_breaks": int(L.crossing_windows(va_ends, T, [b for b in brk_tr if b >= n_tr]).sum()),
        "test_windows_crossing_day_file_boundaries (confirmed)": int(L.crossing_windows(te_ends, T, test_bounds).sum()),
        "test_windows_crossing_candidate_stock_breaks": int(L.crossing_windows(te_ends, T, brk_te).sum()),
        "test_windows_crossing_any": int(L.crossing_windows(te_ends, T, test_bounds + brk_te).sum()),
        "train_windows_crossing_train_val_boundary": 0,
        "val_windows_crossing_into_test": 0,
        "windows_crossing_unknown_day_boundaries_inside_Train_CF_7": "UNKNOWN (up to 99 per boundary; 30 internal day boundaries expected: 5 stocks x 6)",
    }
    hist["boundary_crossings"] = cross
    log(f"  historical crossings: {cross}")
    for h in HS:
        r = 40 + HS.index(h)
        ytr, yva, yte = trn[r, tr_ends] - 1, trn[r, va_ends] - 1, te[r, te_ends] - 1
        leak = {}
        for mode in ("empirical", "nominal", "conservative"):
            S = purge_rows(h, mode)
            leak[mode] = {"support_rows": S,
                          "train_labels_whose_support_reaches_validation_rows": int(L.support_crosses(tr_ends, S, n_tr).sum()),
                          "val_labels_whose_support_passes_end_of_Train_CF_7": int(L.support_crosses(va_ends, S, n_file).sum())}
        hist["per_horizon"][str(h)] = {"n_windows": {"train": len(tr_ends), "val": len(va_ends), "test": len(te_ends)},
                                       "label_support_crossing": leak}
        for part, y, ends in (("train", ytr, tr_ends), ("val", yva, va_ends), ("test", yte, te_ends)):
            c, f = class_dist(y)
            class_rows.append(["historical", "none", h, part, len(y), *c, *[round(x, 4) for x in f]])
            split_rows.append(["historical", "none", h, part, len(y), 0, "see historical_protocol.json"])

    # proposed protocol(s)
    from minrnn.protocols import load_fi2010_protocol
    prop = {"definition": {
        "name": "days7_8_9-10",
        "train": "Train_CF_7 (days 1-7)", "val": "Test_CF_7 (day 8)", "test": "Test_CF_8 + Test_CF_9 (days 9-10)",
        "window": T, "stride": 1,
        "segments": "windows built independently inside each file and each candidate stock piece "
                    "(heuristic breaks; treating a false candidate as a break only removes windows)",
        "purge": "last S labels of every segment dropped (S from purge mode); default 'conservative'",
        "normalisation": "z-score fitted only on training rows covered by a training window",
        "class_weights": "none (unchanged)", "features": "40 raw LOB inputs (unchanged)",
        "labels": "shipped label rows, class = value - 1 (unchanged)",
        "code": "minrnn/protocols.py:load_fi2010_protocol(protocol='days7_8_9-10')",
        "why_not_days_1-6/7/8-10": "day boundaries inside Train_CF_7 are not recoverable from the four "
                                   "local files (no day identifiers, stock-major ordering); protocol "
                                   "'days6_7_8-10' is implemented but needs day_segments from the official "
                                   "earlier folds"},
        "per_horizon": {}}
    for h in HS:
        prop["per_horizon"][str(h)] = {}
        base = None
        for mode in ("none", "empirical", "nominal", "conservative"):
            trs, vas, tes, info = load_fi2010_protocol(R.NPY_DIR, h, T, "days7_8_9-10", purge=mode)
            counts = {"train": len(trs), "val": len(vas), "test": len(tes)}
            if base is None:
                base = counts
            removed = {k: base[k] - v for k, v in counts.items()}
            prop["per_horizon"][str(h)][mode] = {"purge_rows": info["purge_rows"], "n_windows": counts,
                                                 "removed_by_purge": removed}
            for part, sp in (("train", trs), ("val", vas), ("test", tes)):
                y = sp.labels[sp.index].numpy()
                c, f = class_dist(y)
                class_rows.append(["days7_8_9-10", mode, h, part, len(y), *c, *[round(x, 4) for x in f]])
                split_rows.append(["days7_8_9-10", mode, h, part, len(y), removed[part],
                                   " + ".join(s["source"] for s in info["segments"][part])])
            if mode == "conservative":
                prop["per_horizon"][str(h)]["train_norm_mu_first4"] = info["mu"][0, :4].tolist()
        for mode in ("nominal", "conservative"):
            trs, vas, tes, info = load_fi2010_protocol(R.NPY_DIR, h, T, "days7_8_9-10", purge=mode,
                                                       label_alignment="realigned")
            counts = {"train": len(trs), "val": len(vas), "test": len(tes)}
            prop["per_horizon"][str(h)][f"realigned_{mode}"] = {
                "purge_rows": info["purge_rows"], "label_shift_rows": info["label_shift_rows"],
                "n_windows": counts, "removed_vs_unpurged_shipped": {k: base[k] - v for k, v in counts.items()}}
            for part, sp in (("train", trs), ("val", vas), ("test", tes)):
                y = sp.labels[sp.index].numpy()
                c, f = class_dist(y)
                class_rows.append(["days7_8_9-10+realigned", mode, h, part, len(y), *c, *[round(x, 4) for x in f]])
                split_rows.append(["days7_8_9-10+realigned", mode, h, part, len(y), base[part] - counts[part],
                                   " + ".join(s["source"] for s in info["segments"][part])])
        log(f"  proposed h={h}: " + "; ".join(f"{m}: {v['n_windows']}" for m, v in prop["per_horizon"][str(h)].items()
                                              if isinstance(v, dict) and "n_windows" in v))
    # corrected protocol with exact stock x day segments (needs data_official/day_segments.json)
    seg_path = os.path.join(ROOT, "data_official", "day_segments.json")
    corr = None
    if os.path.exists(seg_path):
        from minrnn.protocols import load_day_segments
        segs = load_day_segments(seg_path)
        corr = {"definition": {
            "name": "days6_7_8-10 (recommended)", "train": "days 1-6", "val": "day 7", "test": "days 8-10",
            "segments": "exact stock x day segments recovered from the official folds "
                        "(scripts/data_audit/recover_segments.py); day-10 stock boundaries heuristic",
            "labels": "realigned (row t+s, s = 1/1/2/4/9) -- recommended; shipped shown for comparison",
            "purge": "conservative (10k rows per segment end) -- default", "window": T, "stride": 1,
            "normalisation": "z-score on training rows covered by a training window",
            "code": "train.py --protocol days6_7_8-10 --label-alignment realigned --purge conservative"},
            "n_segments": {"train": sum(1 for g in segs if int(g["day"]) <= 6),
                           "val": sum(1 for g in segs if int(g["day"]) == 7),
                           "test": sum(1 for g in segs if int(g["day"]) >= 8)},
            "per_horizon": {}}
        for h in HS:
            corr["per_horizon"][str(h)] = {}
            base = None
            for align, mode in (("shipped", "none"), ("shipped", "conservative"),
                                ("realigned", "nominal"), ("realigned", "conservative")):
                trs, vas, tes, info = load_fi2010_protocol(R.NPY_DIR, h, T, "days6_7_8-10", purge=mode,
                                                           day_segments=segs, label_alignment=align)
                counts = {"train": len(trs), "val": len(vas), "test": len(tes)}
                if base is None:
                    base = counts
                key = f"{align}_{mode}"
                corr["per_horizon"][str(h)][key] = {
                    "purge_rows": info["purge_rows"], "label_shift_rows": info["label_shift_rows"],
                    "n_windows": counts, "removed_vs_unpurged": {k: base[k] - v for k, v in counts.items()}}
                for part, sp in (("train", trs), ("val", vas), ("test", tes)):
                    y = sp.labels[sp.index].numpy()
                    c, f = class_dist(y)
                    class_rows.append([f"days6_7_8-10+{align}", mode, h, part, len(y), *c, *[round(x, 4) for x in f]])
                    split_rows.append([f"days6_7_8-10+{align}", mode, h, part, len(y), base[part] - counts[part],
                                       f"{corr['n_segments'][part]} stock x day segments"])
            log(f"  corrected h={h}: " + "; ".join(f"{k}: {v['n_windows']}" for k, v in corr["per_horizon"][str(h)].items()))
        # exact crossing counts for the historical protocol
        tr_order = sorted((g for g in segs if g["file"] == R.FILES[0] + ".npy"), key=lambda g: g["start"])
        exact_tr = [g["start"] for g in tr_order][1:]
        te_bounds = []
        cum = [0] + np.cumsum([t.shape[1] for t in tests]).tolist()
        for i, n in enumerate(R.FILES[1:]):
            te_bounds += [cum[i] + g["start"] for g in segs if g["file"] == n + ".npy" and g["start"] > 0]
        hist["boundary_crossings_exact"] = {
            "train_windows_crossing_stock_or_day_boundaries": int(L.crossing_windows(tr_ends, T, [b for b in exact_tr if b < n_tr]).sum()),
            "val_windows_crossing_stock_or_day_boundaries": int(L.crossing_windows(va_ends, T, [b for b in exact_tr if b > n_tr]).sum()),
            "test_windows_crossing_stock_or_day_boundaries": int(L.crossing_windows(te_ends, T, te_bounds + test_bounds).sum()),
            "train_val_cut_row": n_tr,
            "train_val_cut_lies_inside": [dict(stock=g["stock"], day=g["day"], start=g["start"], end=g["end"])
                                          for g in tr_order if g["start"] < n_tr < g["end"]],
            "validation_segments": [dict(stock=g["stock"], day=g["day"], start=max(g["start"], n_tr), end=g["end"])
                                    for g in tr_order if g["end"] > n_tr],
            "note": "day-10 stock boundaries heuristic; all others exact"}
        log(f"  historical exact crossings: {hist['boundary_crossings_exact']}")
    with open(os.path.join(OUT, "split_statistics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "purge_mode", "horizon", "partition", "n_windows", "removed_by_purge", "sources"])
        w.writerows(split_rows)
    with open(os.path.join(OUT, "class_distributions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "purge_mode", "horizon", "partition", "n_windows", "n_up", "n_stationary",
                    "n_down", "frac_up", "frac_stationary", "frac_down"])
        w.writerows(class_rows)
    log("wrote split_statistics.csv, class_distributions.csv")
    if corr is not None:
        prop["recommended_corrected_protocol"] = corr
    return hist, prop, (tr_ends, va_ends, te_ends, n_tr, test_bounds, brk_tr, brk_te)


def window_tables(npy, ctx):
    """Per-window records: source file, start, end, label index, partition, day, candidate stock piece."""
    tr_ends, va_ends, te_ends, n_tr, test_bounds, brk_tr, brk_te = ctx
    path = os.path.join(OUT, "window_table_historical.csv.gz")
    lens = [np.asarray(npy[n]).shape[1] for n in R.FILES[1:]]
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partition", "start_source", "start_row", "end_source", "end_row", "label_row",
                    "day_start", "day_end", "piece_start", "piece_end", "crosses_day", "crosses_candidate_stock"])
        def piece(row, brk):
            return int(np.searchsorted(brk, row, "right"))
        for part, ends in (("train", tr_ends), ("val", va_ends)):
            for e in ends:
                s = e - T + 1
                ps, pe = piece(s, brk_tr), piece(e, brk_tr)
                w.writerow([part, R.FILES[0], s, R.FILES[0], e, e, "1-7", "1-7", ps, pe, "unknown", int(ps != pe)])
        cum = np.cumsum([0] + lens)
        for e in te_ends:
            s = e - T + 1
            fs, fe = int(np.searchsorted(cum, s, "right") - 1), int(np.searchsorted(cum, e, "right") - 1)
            ps, pe = piece(s, brk_te), piece(e, brk_te)
            w.writerow(["test", R.FILES[1 + fs], s - cum[fs], R.FILES[1 + fe], e - cum[fe], e - cum[fe],
                        8 + fs, 8 + fe, ps, pe, int(fs != fe), int(ps != pe)])
    log("wrote window_table_historical.csv.gz")
    # proposed (purge 'none'; columns say which horizons' conservative purge removes the window)
    from minrnn.protocols import candidate_stock_breaks, purge_rows
    path = os.path.join(OUT, "window_table_proposed.csv.gz")
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partition", "source", "start_row", "end_row", "label_row", "day", "piece",
                    "rows_to_segment_end", *[f"kept_conservative_h{h}" for h in HS],
                    *[f"kept_nominal_h{h}" for h in HS]])
        assign = [("train", "1-7"), ("val", 8), ("test", 9), ("test", 10)]
        for n, (part, day) in zip(R.FILES, assign):
            a = np.asarray(npy[n])
            brk = candidate_stock_breaks(a)
            cuts = [0] + brk + [a.shape[1]]
            for p, (c0, c1) in enumerate(zip(cuts[:-1], cuts[1:])):
                for e in range(c0 + T - 1, c1):
                    left = c1 - 1 - e
                    w.writerow([part, n, e - T + 1, e, e, day, p, left,
                                *[int(left >= purge_rows(h, "conservative")) for h in HS],
                                *[int(left >= purge_rows(h, "nominal")) for h in HS]])
    log("wrote window_table_proposed.csv.gz")


# =============================================================================== G normalisation
def normalisation(npy):
    log("== G. normalisation")
    import torch
    from minrnn.data import load_fi2010
    from minrnn.features import fit_norm
    trn, val, tst, info = load_fi2010(R.NPY_DIR, 10, T)
    tr = np.asarray(npy[R.FILES[0]])
    n_tr = int(tr.shape[1] * 0.8)
    Xa = tr[:40].T.astype(np.float64).reshape(-1, 10, 4).reshape(-1, 40).astype(np.float32)
    mu_tr, sd_tr = fit_norm(Xa[:n_tr])
    mu_all, sd_all = fit_norm(Xa)
    ck = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "**", "*.pt"), recursive=True)):
        try:
            c = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:     # noqa: BLE001
            ck.append({"checkpoint": os.path.relpath(p, ROOT), "error": str(e)[:200]})
            continue
        if not isinstance(c, dict) or "mu" not in c:
            ck.append({"checkpoint": os.path.relpath(p, ROOT), "note": "no mu/sd stored"})
            continue
        mu, sd = np.asarray(c["mu"]), np.asarray(c["sd"])
        ck.append({"checkpoint": os.path.relpath(p, ROOT),
                   "horizon": c.get("config", {}).get("horizon"),
                   "max_abs_diff_mu_vs_train80": float(np.abs(mu - mu_tr).max()),
                   "max_abs_diff_sd_vs_train80": float(np.abs(sd - sd_tr).max()),
                   "max_abs_diff_mu_vs_full_train_file": float(np.abs(mu - mu_all).max()),
                   "matches_train_only_stats": bool(np.allclose(mu, mu_tr, atol=1e-6) and np.allclose(sd, sd_tr, atol=1e-6))})
    n_match = sum(1 for c in ck if c.get("matches_train_only_stats"))
    chunks = {"n_chunks": 0, "volume_chunks_with_values_off_1e-4_grid": 0, "price_max": 0.0, "price_min": 9.0}
    for n in R.FILES:
        a = np.asarray(npy[n]).astype(np.float64)
        V = a[[4 * i + 1 for i in range(10)] + [4 * i + 3 for i in range(10)]]
        Pp = a[[4 * i for i in range(10)] + [4 * i + 2 for i in range(10)]]
        for s0 in range(0, a.shape[1], 2000):
            v = V[:, s0:s0 + 2000]
            chunks["n_chunks"] += 1
            chunks["volume_chunks_with_values_off_1e-4_grid"] += int(np.any(np.abs(v * 1e4 - np.round(v * 1e4)) > 1e-6))
        chunks["price_max"] = max(chunks["price_max"], float(Pp.max()))
        chunks["price_min"] = min(chunks["price_min"], float(Pp[Pp > 0].min()))
    obj = {
        "stage1_decimal_precision": {
            "observed": "all prices lie on a 1e-4 grid and all volumes on a 1e-5 grid in every file, i.e. "
                        "consistent with constant divisors (prices / 100, volumes / 100,000) shared by all "
                        "four files",
            "future_dependence": "the divisor 10^k is chosen from the magnitude of the data; if chosen over "
                                 "all 10 days it uses future information, but only to pick a power of ten that "
                                 "is identical across files. The downstream z-score (x - mu)/sd is invariant to "
                                 "a constant positive rescaling, so this cannot change model inputs beyond float "
                                 "rounding",
            "per_chunk_check_2000_rows": chunks,
            "per_chunk_interpretation": "every 2000-row chunk of every file has volumes off the 1e-4 grid, so no "
                                        "chunk used a 10x larger volume divisor; all prices lie in "
                                        "[0.12, 0.38] (EUR / 100), so no chunk used a different price divisor",
            "status": "PASS (immaterial); exact procedure for choosing k UNRESOLVED (paper does not say)"},
        "stage2_zscore": {
            "code": "minrnn/data.py: mu, sd = fit_norm(Xa) with Xa = Train_CF_7[:80%]; applied to Xa, Xv, Xte",
            "recomputed_train80_mu_first4": mu_tr[0, :4].tolist(),
            "loader_info_equals_recomputed": bool(np.array_equal(info["mu"], mu_tr) and np.array_equal(info["sd"], sd_tr)),
            "differs_from_full_train_file_stats_by": float(np.abs(mu_tr - mu_all).max()),
            "checkpoints": ck,
            "n_checkpoints_matching_train_only_stats": n_match,
            "n_checkpoints_with_stats": sum(1 for c in ck if "max_abs_diff_mu_vs_train80" in c),
            "synthetic_test": "tests/test_data_audit.py::SyntheticNormalisation (validation/test values "
                              "changed by x50/x1000; training mu/sd unchanged)"},
        "other_transforms": {
            "clipping": "only gradient-norm clipping (train.py, clip=1.0); no feature clipping for raw",
            "imputation": "none for feature_set='raw' (sanitize() is used only by 'rel')",
            "class_weights": "none: F.cross_entropy without weights in train.py (historical brief asked for "
                             "class weighting; not implemented)",
            "label_threshold": "fixed shipped labels; info['label_thr']=0.002 is nominal metadata only",
            "status": "PASS"},
    }
    log(f"  loader stats == recomputed train-80% stats: {obj['stage2_zscore']['loader_info_equals_recomputed']}; "
        f"checkpoints matching train-only stats: {n_match}/{obj['stage2_zscore']['n_checkpoints_with_stats']}")
    dump("normalisation_audit.json", obj)
    return obj


# =============================================================================== H training metrics
def training_metrics():
    log("== H. post-hoc metrics from stored confusion matrices")
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "**", "*.json"), recursive=True)):
        if "data_audit" in p:
            continue
        try:
            d = json.load(open(p))
        except Exception:      # noqa: BLE001
            continue
        if not isinstance(d, dict) or "test" not in d or "confusion" not in d.get("test", {}):
            continue
        m = L.metrics_from_confusion(d["test"]["confusion"])
        a = d.get("args", {})
        rows.append([os.path.relpath(p, ROOT), d.get("model"), d.get("horizon"), d.get("seed"),
                     a.get("no_conv"), a.get("no_mlp"), a.get("epochs"), a.get("patience"),
                     round(m["accuracy"], 4), round(m["macro_f1"], 4), round(m["mcc"], 4),
                     *[round(x, 4) for x in m["precision"]], *[round(x, 4) for x in m["recall"]],
                     *[round(x, 4) for x in m["f1"]], int(np.sum(d["test"]["confusion"]))])
    with open(os.path.join(OUT, "historical_test_metrics_posthoc.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["result_json", "model", "horizon", "seed", "no_conv", "no_mlp", "epochs", "patience",
                    "accuracy", "macro_f1", "mcc", "prec_up", "prec_stat", "prec_down", "rec_up", "rec_stat",
                    "rec_down", "f1_up", "f1_stat", "f1_down", "n_test"])
        w.writerows(rows)
    log(f"wrote historical_test_metrics_posthoc.csv ({len(rows)} runs)")
    best = {}
    for r in rows:
        if r[2] is not None and (r[2] not in best or r[9] > best[r[2]][0]):
            best[r[2]] = (r[9], r[0])
    log("  best historical test macro-F1 per horizon: " + ", ".join(f"h={h}: {v[0]} ({v[1]})" for h, v in sorted(best.items())))
    return rows, best
    return rows


# =============================================================================== main
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    txt = {n: np.asarray(R.load_txt(n)) for n in R.FILES}
    npy = {n: R.load_npy(n) for n in R.FILES}
    prov = provenance(txt)
    seg, seg_obj = segment_analysis(txt)
    lab = label_support(txt, seg)
    dup, _, _ = duplicates(npy, seg)
    dump("duplicate_analysis.json", dup)
    hist, prop, ctx = protocol_tables(npy, seg)
    seg_obj["historical_crossings"] = hist["boundary_crossings"]
    dump("boundary_analysis.json", seg_obj)
    hist["label_support_note"] = ("support rows per purge mode: empirical = 1 (audit), nominal = k = 1/2/3/5/10, "
                                  "conservative = 10k; see label_support_analysis.json")
    dump("historical_protocol.json", hist)
    dump("proposed_protocol.json", prop)
    window_tables(npy, ctx)
    normalisation(npy)
    _, best = training_metrics()
    sat = lab["saturation_probe"]
    cmp = {str(h): {"best_model_test_macro_f1": best[h][0], "best_model": best[h][1],
                    "in_window_probe_macro_f1": round(sat[str(h)]["0"]["test_macro_f1"], 4),
                    "probe_beats_best_model": sat[str(h)]["0"]["test_macro_f1"] > best[h][0]}
           for h in sorted(best)}
    log(f"  in-window probe vs best model: {cmp}")
    with open(os.path.join(OUT, "label_support_analysis.json")) as f:
        lj = json.load(f)
    lj["probe_vs_historical_models"] = cmp
    lj["probe_vs_historical_models_note"] = ("probe test set = Test_CF_7/8/9 rows with full lag context; "
                                             "models = 139,488 historical test windows; same days, not "
                                             "identical sample sets")
    dump("label_support_analysis.json", lj)
    log(f"done in {time.time() - t0:.0f}s")
    with open(os.path.join(OUT, "verification.log"), "w") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
