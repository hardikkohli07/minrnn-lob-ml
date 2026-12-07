"""
Recover exact stock x day segments of the four local FI-2010 files from the official Fairdata release.

    # the extracted folds were deleted on 2026-12-07 to save 4.6 GB; re-extract them from the official zip first:
    unzip -q data_official/fairdata/pkg/published/BenchmarkDatasets/BenchmarkDatasets.zip \
        "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/*" -d data_official/fairdata/extracted
    .venv/bin/python scripts/data_audit/recover_segments.py --official data_official/fairdata/extracted

Day files (NoAuction, DecPre):  day 1 = Train_CF_1,  day d = Test_CF_{d-1} (d = 2..10).
Every column (all 149 rows, float64 bytes) of a day file is located inside a larger stock-major file
(Train_CF_7 for days 1-7, Train_CF_9 for days 8-9).  Each day file maps onto a few contiguous runs; each run
is one stock's block for that day, so run boundaries are data-derived stock boundaries (no price heuristics).
Day 10 is contained in no larger file, so its stock boundaries can only be heuristic.

Writes data_official/day_segments.json (used by train.py --protocol days6_7_8-10) and
results/data_audit/segment_recovery.json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import fi2010_raw as R  # noqa: E402

PFX = "Dst_NoAuction_DecPre_CF_"


def find(official, kind, k):
    hits = [p for p in glob.glob(os.path.join(official, "**", f"{kind}_{PFX}{k}.txt"), recursive=True)
            if "NoAuction" in p and "DecPre" in p]
    if len(hits) != 1:
        raise FileNotFoundError(f"{kind}_{PFX}{k}.txt: {hits}")
    return hits[0]


def col_keys(a):
    a = np.ascontiguousarray(a.T)
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()


def locate(day, big, rows=slice(0, 40)):
    """Map every column of `day` to its position in `big` using the 40 LOB rows (the hand-crafted rows
    41-144 are not identical across folds); return contiguous runs [(day_start, day_end, big_start)],
    the number of ambiguous columns, and which row groups are identical within the runs."""
    full_day, full_big = day, big
    day, big = day[rows], big[rows]
    kb = col_keys(big)
    pos = {}
    for i, k in enumerate(kb.tolist()):
        pos.setdefault(k, []).append(i)
    kd = col_keys(day).tolist()
    mapped, ambiguous, prev = [], 0, None
    for k in kd:
        c = pos.get(k)
        if c is None:
            raise ValueError("column of day file not found in larger file")
        if len(c) > 1:
            ambiguous += 1
            j = prev + 1 if prev is not None and prev + 1 in c else c[0]
        else:
            j = c[0]
        mapped.append(j)
        prev = j
    mapped = np.array(mapped)
    cuts = [0] + (np.nonzero(np.diff(mapped) != 1)[0] + 1).tolist() + [len(mapped)]
    runs = [(int(a), int(b), int(mapped[a])) for a, b in zip(cuts[:-1], cuts[1:])]
    same = {"lob_rows_1_40": True, "features_41_144": True, "labels_145_149": True}
    for a, b, s in runs:                        # verify exact equality of each run
        if not np.array_equal(day[:, a:b], big[:, s:s + (b - a)]):
            raise ValueError("run mismatch")
        same["features_41_144"] &= bool(np.array_equal(full_day[40:144, a:b], full_big[40:144, s:s + (b - a)]))
        same["labels_145_149"] &= bool(np.array_equal(full_day[144:, a:b], full_big[144:, s:s + (b - a)]))
    return runs, ambiguous, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default=os.path.join(ROOT, "data_official", "fairdata", "extracted"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data_official", "day_segments.json"))
    a = ap.parse_args()

    log = {"official_dir": os.path.relpath(a.official, ROOT), "files": {}}
    off = {}
    for kind, k in [("Train", 1), ("Train", 7), ("Train", 9)] + [("Test", k) for k in range(1, 10)]:
        p = find(a.official, kind, k)
        off[(kind, k)] = R.parse_txt(p)
        log["files"][f"{kind}_CF_{k}"] = {"path": os.path.relpath(p, ROOT), "shape": list(off[(kind, k)].shape),
                                          "sha256": R.sha256(p)}
        print(kind, k, off[(kind, k)].shape, flush=True)

    # official files vs the local DeepLOB-mirror files
    local = {n: R.load_txt(n) for n in R.FILES}
    same = {}
    for n, (kind, k) in zip(R.FILES, [("Train", 7), ("Test", 7), ("Test", 8), ("Test", 9)]):
        same[n] = {"array_equal": bool(np.array_equal(np.asarray(local[n]), off[(kind, k)])),
                   "sha256_equal": R.sha256(os.path.join(R.TXT_DIR, n + ".txt")) == log["files"][f"{kind}_CF_{k}"]["sha256"]}
    log["local_vs_official"] = same
    print("local vs official:", same, flush=True)

    day_file = {1: off[("Train", 1)]}
    day_file.update({d: off[("Test", d - 1)] for d in range(2, 11)})
    tr7, tr9 = off[("Train", 7)], off[("Train", 9)]
    log["day_lengths"] = {d: int(x.shape[1]) for d, x in day_file.items()}
    log["days_1_7_total_equals_Train_CF_7"] = sum(day_file[d].shape[1] for d in range(1, 8)) == tr7.shape[1]

    segs, recovery = [], {}
    TRAIN = "Train_Dst_NoAuction_DecPre_CF_7.npy"
    for d in range(1, 8):
        runs, amb, same = locate(day_file[d], tr7)
        recovery[d] = {"container": "Train_CF_7", "runs": runs, "ambiguous_columns": amb, "identical_rows": same}
        for s, (ds, de, bs) in enumerate(runs):
            segs.append({"file": TRAIN, "start": bs, "end": bs + (de - ds), "day": d, "stock": s,
                         "exact_stock": True, "source": f"day {d} file cols {ds}:{de}"})
        print(f"day {d}: {len(runs)} runs in Train_CF_7, ambiguous cols {amb}, identical {same}", flush=True)
    test_npy = {8: "Test_Dst_NoAuction_DecPre_CF_7.npy", 9: "Test_Dst_NoAuction_DecPre_CF_8.npy",
                10: "Test_Dst_NoAuction_DecPre_CF_9.npy"}
    for d in (8, 9):
        runs, amb, same = locate(day_file[d], tr9)
        recovery[d] = {"container": "Train_CF_9", "runs": runs, "ambiguous_columns": amb, "identical_rows": same}
        for s, (ds, de, _bs) in enumerate(runs):
            segs.append({"file": test_npy[d], "start": ds, "end": de, "day": d, "stock": s,
                         "exact_stock": True, "source": "stock boundary from Train_CF_9 run"})
        print(f"day {d}: {len(runs)} runs in Train_CF_9, ambiguous cols {amb}, identical {same}", flush=True)
    # day 10: no larger file contains it -> heuristic boundaries (flagged)
    from minrnn.protocols import candidate_stock_breaks
    br = candidate_stock_breaks(day_file[10])
    cuts = [0] + br + [day_file[10].shape[1]]
    for s, (c0, c1) in enumerate(zip(cuts[:-1], cuts[1:])):
        segs.append({"file": test_npy[10], "start": c0, "end": c1, "day": 10, "stock": s,
                     "exact_stock": False, "source": "HEURISTIC price-level break (no containing fold)"})
    recovery[10] = {"container": None, "heuristic_breaks": br}

    # consistency: Train_CF_7 covered exactly once; stock-major order; run lengths per stock
    cov = np.zeros(tr7.shape[1], np.int32)
    for g in segs:
        if g["file"] == TRAIN:
            cov[g["start"]:g["end"]] += 1
    order = sorted((g for g in segs if g["file"] == TRAIN), key=lambda g: g["start"])
    stock_major = all(order[i]["stock"] <= order[i + 1]["stock"] for i in range(len(order) - 1))
    log["Train_CF_7_covered_exactly_once"] = bool(np.all(cov == 1))
    log["Train_CF_7_is_stock_major"] = bool(stock_major)
    log["order_in_Train_CF_7"] = [(g["stock"], g["day"], g["start"], g["end"]) for g in order]
    # how did the audit's heuristic stock breaks compare with the exact boundaries?
    exact_stock_starts = sorted({min(g["start"] for g in order if g["stock"] == s) for s in range(5)})[1:]
    log["exact_stock_boundaries_Train_CF_7"] = exact_stock_starts
    log["heuristic_breaks_Train_CF_7"] = candidate_stock_breaks(tr7)
    log["exact_day_boundaries_Train_CF_7"] = sorted(g["start"] for g in order)[1:]
    for d in (8, 9):
        log[f"day{d}_exact_vs_heuristic"] = {
            "exact": [r[0] for r in recovery[d]["runs"]][1:], "heuristic": candidate_stock_breaks(day_file[d])}
    log["recovery"] = recovery
    print("covered once:", log["Train_CF_7_covered_exactly_once"], "stock-major:", stock_major, flush=True)
    print("exact stock boundaries:", exact_stock_starts, "heuristic:", log["heuristic_breaks_Train_CF_7"], flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"note": "stock x day segments of the local FI-2010 files; stock = order index within a day "
                           "(not a ticker); day 10 stock boundaries are heuristic", "segments": segs}, f, indent=1)
    with open(os.path.join(ROOT, "results", "data_audit", "segment_recovery.json"), "w") as f:
        json.dump(log, f, indent=1, default=str)
    print("wrote", a.out, "and results/data_audit/segment_recovery.json")


if __name__ == "__main__":
    main()
