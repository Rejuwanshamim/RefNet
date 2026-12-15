"""Repeated stratified cross-validation benchmark.

Protocol (identical for every method):
  outer: 5-fold stratified CV x 3 repeats (15 test folds per dataset)
  inner: outer-training part split 80/20 (stratified) into fit / validation;
         validation is used for early stopping (neural models) and for the
         Youden decision threshold (all models); sklearn models tune their
         hyper-parameters by 3-fold CV on the fit part.

Usage: python experiments/run_benchmark.py --dataset hcv --methods RefNet LR XGBoost
Saves out-of-fold predictions to results/preds/<dataset>__<method>.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)

from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from refnet.baselines import SKLEARN_BASELINES, TabNetWrapper, make_baseline  # noqa: E402
from refnet.datasets import load  # noqa: E402
from refnet.model import RefNetClassifier  # noqa: E402

N_REPEATS, N_FOLDS = 3, 5

NEURAL = {
    "RefNet": dict(),
    "FT-Transformer": dict(encoding="raw", additive=False),
    "RefNet-Additive": dict(interaction=False),
    "Abl-FixedBounds": dict(learn_bounds=False),
    "Abl-NoAnchor": dict(anchor=0.0),
    "Abl-RawEncoding": dict(encoding="raw"),
    "Abl-NoAdditive": dict(additive=False),
    "Abl-NoAttention": dict(attention=False),
    "Abl-DataRanges": dict(),  # bounds from training-control quantiles, set per fold
}


def splits(y, seed_base=2024, n_repeats=N_REPEATS):
    for r in range(n_repeats):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed_base + r)
        for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            fit, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed_base + 100 * r + k)
            yield r, k, fit, val, te


def control_quantile_bounds(ds_fit):
    xl = ds_fit.X[ds_fit.lab_cols].values.astype(float)
    ctrl = xl[ds_fit.y == 0]
    lo, hi = np.nanpercentile(ctrl, 2.5, 0), np.nanpercentile(ctrl, 97.5, 0)
    hi = np.maximum(hi, lo + 1e-3)
    return lo.astype(np.float32), hi.astype(np.float32)


def run_method(ds, method, fit, val, te, seed):
    dfit, dval, dte = ds.subset(fit), ds.subset(val), ds.subset(te)
    bs = 64 if len(ds.y) < 1500 else 256
    if method in NEURAL:
        kw = dict(NEURAL[method])
        if method == "Abl-DataRanges":
            kw["bounds_override"] = control_quantile_bounds(dfit)
        m = RefNetClassifier(seed=seed, batch_size=bs, **kw).fit(dfit, dval)
        return m.predict_proba(dval)[:, 1], m.predict_proba(dte)[:, 1], m
    if method == "TabNet":
        m = TabNetWrapper(seed).fit(dfit.X.values, dfit.y, dval.X.values, dval.y)
        return m.predict_proba(dval.X.values)[:, 1], m.predict_proba(dte.X.values)[:, 1], m
    m = make_baseline(method, seed).fit(dfit.X, dfit.y)
    return m.predict_proba(dval.X)[:, 1], m.predict_proba(dte.X)[:, 1], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=N_REPEATS,
                    help="outer CV repeats (3 in the main benchmark; 1 for Thyroid ablations)")
    a = ap.parse_args()
    ds = load(a.dataset)
    out = os.path.join(ROOT, "results", "preds"); os.makedirs(out, exist_ok=True)
    for method in a.methods:
        f = os.path.join(out, f"{a.dataset}__{method}.npz")
        if os.path.exists(f):
            print("skip", f); continue
        rec = {k: [] for k in ["repeat", "fold", "idx", "y", "p", "val_y", "val_p", "val_fold", "time"]}
        t0 = time.time()
        for r, k, fit, val, te in splits(ds.y, n_repeats=a.repeats):
            t = time.time()
            pv, pt, _ = run_method(ds, method, fit, val, te, seed=1000 * r + k)
            rec["repeat"] += [r] * len(te); rec["fold"] += [k] * len(te); rec["idx"] += list(te)
            rec["y"] += list(ds.y[te]); rec["p"] += list(pt)
            rec["val_y"] += list(ds.y[val]); rec["val_p"] += list(pv); rec["val_fold"] += [r * N_FOLDS + k] * len(val)
            rec["time"].append(time.time() - t)
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in rec.items()})
        print(f"{a.dataset:8s} {method:16s} done in {time.time() - t0:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
