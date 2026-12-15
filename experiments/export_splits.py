"""Write every train/validation/test assignment used in the study to results/splits.csv.gz.

``record`` is the 0-based row of the full cohort as returned by refnet.datasets.load, also for
the restricted variants that drop records. Variants that only drop columns reuse the "full" splits.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from refnet.datasets import load  # noqa: E402
from run_benchmark import splits  # noqa: E402


def main():
    out = []
    for name in ["ckd", "ilpd", "hcv", "pima", "thyroid"]:
        ds = load(name)
        keep = {"full": np.arange(len(ds.y))}
        complete = np.flatnonzero(~ds.X.isna().any(axis=1).values)
        if name == "hcv":
            keep["obsALP"] = np.flatnonzero(ds.X["ALP"].notna().values)
        if name == "ckd":
            keep["complete"] = complete      # also used by completeNoDefining
        if name == "thyroid":
            keep["completeNoContext"] = complete
        for variant, rows in keep.items():
            for r, k, fit, val, te in splits(ds.y[rows]):
                for part, idx in (("fit", fit), ("val", val), ("test", te)):
                    out.append(pd.DataFrame(dict(dataset=name, variant=variant, repeat=r, fold=k,
                                                 set=part, record=rows[idx])))
    pd.concat(out).to_csv(os.path.join(ROOT, "results", "splits.csv.gz"), index=False)


if __name__ == "__main__":
    main()
