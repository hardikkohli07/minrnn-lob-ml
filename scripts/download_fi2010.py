"""
Download FI-2010 (NoAuction, DecPre; the version used by DeepLOB and most follow-up work)
and convert to compact float32 .npy (40 LOB feature rows + 5 label rows).

Source: the DeepLOB authors' GitHub mirror of the Fairdata release
(original dataset: Ntakaris et al., 2018, https://doi.org/10.23729/0ee3ad4e-6b1d-4f02-9ba6-eac8d2c1d1d0).
"""
import io
import os
import urllib.request
import zipfile

import numpy as np

URL = ("https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-"
       "for-Limit-Order-Books/master/data/data.zip")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "fi2010")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("downloading", URL)
    buf = io.BytesIO(urllib.request.urlopen(URL).read())
    with zipfile.ZipFile(buf) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            dst = os.path.join(OUT, os.path.basename(name).replace(".txt", ".npy"))
            if os.path.exists(dst):
                continue
            print("parsing", name)
            a = np.loadtxt(io.TextIOWrapper(z.open(name)), dtype=np.float32)  # (149, N)
            np.save(dst, np.concatenate([a[:40], a[-5:]], 0))
            print("  ->", dst, a.shape)
    print("done")


if __name__ == "__main__":
    main()
