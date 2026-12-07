"""Exact (float64) loader for the original FI-2010 text files, used only by the audit.

The text files are 149 rows x N columns (one column per stored observation).  This module parses
them line by line at full float64 precision, optionally caching the parsed arrays as .npy so the
audit scripts do not have to re-parse ~940 MB of text on every run.  Nothing in data/ is modified.
"""
import hashlib
import os

import numpy as np

FILES = ["Train_Dst_NoAuction_DecPre_CF_7", "Test_Dst_NoAuction_DecPre_CF_7",
         "Test_Dst_NoAuction_DecPre_CF_8", "Test_Dst_NoAuction_DecPre_CF_9"]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TXT_DIR = os.path.join(ROOT, "data")
NPY_DIR = os.path.join(ROOT, "data", "fi2010")
CACHE = os.environ.get("FI2010_AUDIT_CACHE")      # optional; e.g. a scratch directory


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_txt(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(np.array(line.split(), dtype=np.float64))
    lens = {len(r) for r in rows}
    if len(lens) != 1:
        raise ValueError(f"{path}: ragged rows {sorted(lens)}")
    return np.stack(rows)                       # (149, N)


def load_txt(name):
    if CACHE:
        c = os.path.join(CACHE, name + ".f64.npy")
        if os.path.exists(c):
            return np.load(c, mmap_mode="r")
    a = parse_txt(os.path.join(TXT_DIR, name + ".txt"))
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
        np.save(os.path.join(CACHE, name + ".f64.npy"), a)
    return a


def load_npy(name):
    return np.load(os.path.join(NPY_DIR, name + ".npy"), mmap_mode="r")


if __name__ == "__main__":
    import time
    for n in FILES:
        t = time.time()
        a = load_txt(n)
        print(n, a.shape, f"{time.time() - t:.1f}s", flush=True)
