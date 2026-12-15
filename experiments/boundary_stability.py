"""Bootstrap stability of the learned RefNet-A decision boundaries.

Each replicate fits on a bootstrap sample of patients and early-stops on the out-of-bag patients.
Output: results/revision/boundary_bootstrap_<dataset>.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)
from refnet.datasets import load  # noqa: E402
from refnet.model import RefNetClassifier  # noqa: E402


def main(name, B=100):
    ds = load(name)
    n = len(ds.y)
    bs = 64 if n < 1500 else 256
    rng = np.random.default_rng(11)
    male = np.where(ds.sex != "F")[0][0] if ds.sex is not None and (ds.sex != "F").any() else 0
    lows, highs = [], []
    for b in range(B):
        fit = rng.integers(0, n, n)
        val = np.setdiff1d(np.arange(n), fit)
        m = RefNetClassifier(seed=b, batch_size=bs, interaction=False).fit(ds.subset(fit), ds.subset(val))
        _, _, lo, hi = m.learned_ranges(ds)
        lows.append(lo[male])
        highs.append(hi[male])
        if (b + 1) % 10 == 0:
            L, H = np.array(lows), np.array(highs)
            plo, phi = ds.bounds()
            pd.DataFrame(dict(dataset=name, analyte=ds.lab_cols, replicates=b + 1, prior_low=plo[male],
                              prior_high=phi[male], low_median=np.median(L, 0), low_p025=np.percentile(L, 2.5, 0),
                              low_p975=np.percentile(L, 97.5, 0), high_median=np.median(H, 0),
                              high_p025=np.percentile(H, 2.5, 0), high_p975=np.percentile(H, 97.5, 0))
                         ).to_csv(os.path.join(ROOT, "results", "revision", f"boundary_bootstrap_{name}.csv"),
                                  index=False)
            print(name, b + 1, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
