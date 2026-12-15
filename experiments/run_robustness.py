"""Two robustness studies on the five datasets.

--mode missing : models trained on complete-as-available data; at test time a fraction r of the
                 laboratory values is additionally masked completely at random (MCAR).
--mode lcurve  : data efficiency; models trained on a stratified fraction f of the training fold.

Protocol: 5-fold stratified CV (missing: 1 repeat; lcurve: 2 repeats), inner 80/20 split as in the
main benchmark. Output: results/<mode>_<dataset>.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)

from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from refnet.baselines import make_baseline  # noqa: E402
from refnet.datasets import load  # noqa: E402
from refnet.model import RefNetClassifier  # noqa: E402

NEURAL = {"RefNet": dict(), "RefNet-Additive": dict(interaction=False),
          "FT-Transformer": dict(encoding="raw", additive=False)}
TREE = ["XGBoost", "LightGBM", "RF", "LR"]


def fit_model(name, dfit, dval, seed, bs):
    if name in NEURAL:
        return RefNetClassifier(seed=seed, batch_size=bs, **NEURAL[name]).fit(dfit, dval)
    return make_baseline(name, seed).fit(dfit.X, dfit.y)


def predict(name, m, d):
    return m.predict_proba(d if name in NEURAL else d.X)[:, 1]


def mask(d, rate, rng):
    d = d.subset(np.arange(len(d.y)))
    X = d.X.copy()
    vals = X[d.lab_cols].values.astype(float)
    vals[rng.random(vals.shape) < rate] = np.nan
    X[d.lab_cols] = vals
    d.X = X
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mode", choices=["missing", "lcurve"], required=True)
    a = ap.parse_args()
    ds = load(a.dataset)
    bs = 64 if len(ds.y) < 1500 else 256
    rows = []
    reps = 1 if (a.mode == "missing" or a.dataset == "thyroid") else 2
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=7000 + r)
        for k, (tr, te) in enumerate(skf.split(np.zeros(len(ds.y)), ds.y)):
            seed = 100 * r + k
            if a.mode == "missing":
                fit, val = train_test_split(tr, test_size=0.2, stratify=ds.y[tr], random_state=seed)
                dfit, dval, dte = ds.subset(fit), ds.subset(val), ds.subset(te)
                for name in list(NEURAL) + TREE:
                    m = fit_model(name, dfit, dval, seed, bs)
                    for rate in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
                        rng = np.random.default_rng(seed * 31 + int(rate * 100))
                        d = mask(dte, rate, rng) if rate > 0 else dte
                        rows.append(dict(dataset=a.dataset, model=name, rate=rate, repeat=r, fold=k,
                                         AUROC=roc_auc_score(d.y, predict(name, m, d))))
            else:
                for frac in [0.1, 0.25, 0.5, 1.0]:
                    if frac < 1.0:
                        sub, _ = train_test_split(tr, train_size=frac, stratify=ds.y[tr], random_state=seed)
                    else:
                        sub = tr
                    if np.bincount(ds.y[sub]).min() < 6:
                        continue
                    fit, val = train_test_split(sub, test_size=0.2, stratify=ds.y[sub], random_state=seed)
                    dfit, dval, dte = ds.subset(fit), ds.subset(val), ds.subset(te)
                    for name in list(NEURAL) + TREE:
                        m = fit_model(name, dfit, dval, seed, bs)
                        rows.append(dict(dataset=a.dataset, model=name, frac=frac, n_train=len(sub), repeat=r,
                                         fold=k, AUROC=roc_auc_score(dte.y, predict(name, m, dte))))
            print(a.dataset, a.mode, r, k, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", f"{a.mode}_{a.dataset}.csv"), index=False)


if __name__ == "__main__":
    main()
