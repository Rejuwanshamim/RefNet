"""Proxy / leakage sensitivity analyses.

Same protocol, splits and seeds as run_benchmark.py, applied to restricted versions of the cohorts.
Variants that only remove columns keep the original folds (paired with the full analysis); variants
that remove records are re-split on the retained records.

Usage: python experiments/run_sensitivity.py --dataset hcv --variant noALP
Output: results/sensitivity/<dataset>__<variant>__<method>.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
torch.set_num_threads(1)

from refnet.datasets import TabularDataset, load  # noqa: E402
from run_benchmark import run_method, splits  # noqa: E402

METHODS = ["LR", "XGBoost", "LightGBM", "CatBoost", "RF", "EBM", "RefNet-Additive", "RefNet", "FT-Transformer"]


def drop(ds, cols):
    return TabularDataset(ds.name, ds.disease, ds.X.drop(columns=cols), ds.y,
                          [c for c in ds.lab_cols if c not in cols],
                          [c for c in ds.other_cols if c not in cols], ds.sex)


def rows(ds, mask):
    return ds.subset(np.flatnonzero(mask))


def complete(ds):
    return rows(ds, ~ds.X.isna().any(axis=1).values)


def thyroid_context(ds):
    return [c for c in ds.X.columns if c.startswith("ref_")] + ["sick_flag"]


CKD_DEF = ["sc", "bu", "al", "sg"]  # kidney function / damage markers that define CKD

VARIANTS = {
    "hcv": {"noALP": lambda d: drop(d, ["ALP"]),
            "obsALP": lambda d: rows(d, d.X["ALP"].notna().values)},
    "pima": {"noGlucose": lambda d: drop(d, ["Glucose"]),
             "noOGTT": lambda d: drop(d, ["Glucose", "Insulin"])},
    "ckd": {"noDefining": lambda d: drop(d, CKD_DEF),
            "complete": complete,
            "completeNoDefining": lambda d: drop(complete(d), CKD_DEF)},
    "thyroid": {"noContext": lambda d: drop(d, thyroid_context(d)),
                "completeNoContext": lambda d: drop(complete(d), thyroid_context(d)),
                "noT3": lambda d: drop(d, ["T3_reading"])},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()
    ds = VARIANTS[a.dataset][a.variant](load(a.dataset))
    out = os.path.join(ROOT, "results", "sensitivity")
    os.makedirs(out, exist_ok=True)
    for method in a.methods:
        f = os.path.join(out, f"{a.dataset}__{a.variant}__{method}.npz")
        if os.path.exists(f):
            continue
        rec = {k: [] for k in ["repeat", "fold", "idx", "y", "p", "val_y", "val_p", "val_fold", "time"]}
        t0 = time.time()
        for r, k, fit, val, te in splits(ds.y):
            t = time.time()
            pv, pt, _ = run_method(ds, method, fit, val, te, seed=1000 * r + k)
            rec["repeat"] += [r] * len(te); rec["fold"] += [k] * len(te); rec["idx"] += list(te)
            rec["y"] += list(ds.y[te]); rec["p"] += list(pt)
            rec["val_y"] += list(ds.y[val]); rec["val_p"] += list(pv); rec["val_fold"] += [r * 5 + k] * len(val)
            rec["time"].append(time.time() - t)
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in rec.items()})
        print(f"{a.dataset} {a.variant} {method} {time.time() - t0:.0f}s n={len(ds.y)} pos={ds.y.sum()}", flush=True)


if __name__ == "__main__":
    main()
