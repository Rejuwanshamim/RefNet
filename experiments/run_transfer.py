"""Cross-cohort transfer between two liver-disease cohorts recorded in different unit systems.

HCV (Germany, SI units)  <->  ILPD (India, conventional units).
Shared analytes: albumin, ALP, ALT, AST, total bilirubin, total protein (+ age, sex).

Train on one cohort, test on the other without any re-training. Settings compared:
  raw         : native units, source-fitted preprocessing (what happens if units are ignored)
  harmonised  : target converted to the source unit system by hand (g/dL->g/L, mg/dL->umol/L)
  rr-norm     : fixed reference-range normalisation z = (t(x)-c)/w with site-specific ranges
                (a preprocessing-only version of the RefNet idea)
  RefNet      : RefNet with site-specific clinical ranges (no unit conversion required)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)

from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from refnet.baselines import make_baseline  # noqa: E402
from refnet.datasets import TabularDataset, load_hcv, load_ilpd  # noqa: E402
from refnet.model import RefNetClassifier  # noqa: E402
from refnet.ranges import REFERENCE_RANGES  # noqa: E402

COMMON = ["ALB", "ALP", "ALT", "AST", "BIL", "PROT"]
MAP_ILPD = {"ALB": "ALB", "ALP": "ALK", "ALT": "SGPT", "AST": "SGOT", "BIL": "TB", "PROT": "TP"}
MAP_HCV = {c: c for c in COMMON}
# conversion of ILPD (conventional) into HCV (SI) units
TO_SI = {"ALB": 10.0, "PROT": 10.0, "BIL": 17.104, "ALP": 1.0, "ALT": 1.0, "AST": 1.0}


def build(name):
    ds = load_hcv() if name == "hcv" else load_ilpd()
    mp = MAP_HCV if name == "hcv" else MAP_ILPD
    age = "Age" if name == "hcv" else "AGE"
    X = pd.DataFrame({c: ds.X[mp[c]].values for c in COMMON})
    X["age"] = ds.X[age].values
    X["female"] = ds.X["female"].values
    rr = {c: REFERENCE_RANGES[name][mp[c]] for c in COMMON}
    REFERENCE_RANGES[f"{name}_common"] = rr
    return TabularDataset(f"{name}_common", ds.disease, X, ds.y, COMMON, ["age", "female"], ds.sex)


def rr_normalise(ds):
    lo, hi = ds.bounds()
    lf = ds.log_flags()
    x = ds.X[ds.lab_cols].values.astype(float)
    t = lambda v: np.where(lf, np.log(np.clip(v, 1e-3, None)), v)
    tx, tlo, thi = t(x), t(lo), t(hi)
    z = (tx - (tlo + thi) / 2) / (thi - tlo)
    X = ds.X.copy()
    X[ds.lab_cols] = z
    return X


def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            s.append(roc_auc_score(y[i], p[i]))
    return np.percentile(s, [2.5, 97.5])


def main():
    data = {"hcv": build("hcv"), "ilpd": build("ilpd")}
    rows = []
    for src, tgt in [("hcv", "ilpd"), ("ilpd", "hcv")]:
        S, T = data[src], data[tgt]
        # harmonised version of the target in source units
        Th = T.X.copy()
        if src == "hcv":            # ILPD -> SI
            for c in COMMON:
                Th[c] = Th[c] * TO_SI[c]
        else:                        # HCV -> conventional
            for c in COMMON:
                Th[c] = Th[c] / TO_SI[c]
        Srr, Trr = rr_normalise(S), rr_normalise(T)
        for seed in range(5):
            fit, val = train_test_split(np.arange(len(S.y)), test_size=0.2, stratify=S.y, random_state=seed)
            for model in ["LR", "RF", "XGBoost"]:
                for setting, Xs, Xt in [("raw", S.X, T.X), ("harmonised", S.X, Th), ("rr-norm", Srr, Trr)]:
                    m = make_baseline(model, seed).fit(Xs.iloc[fit], S.y[fit])
                    p = m.predict_proba(Xt)[:, 1]
                    rows.append(dict(source=src, target=tgt, model=model, setting=setting, seed=seed,
                                     AUROC=roc_auc_score(T.y, p)))
            for model, kw in [("FT-Transformer", dict(encoding="raw", additive=False))]:
                for setting, Tt in [("raw", T.X), ("harmonised", Th)]:
                    m = RefNetClassifier(seed=seed, **kw).fit(S.subset(fit), S.subset(val))
                    Tds = TabularDataset(T.name, T.disease, Tt, T.y, T.lab_cols, T.other_cols, T.sex)
                    p = m.predict_proba(Tds)[:, 1]
                    rows.append(dict(source=src, target=tgt, model=model, setting=setting, seed=seed,
                                     AUROC=roc_auc_score(T.y, p)))
            for model, kw in [("RefNet", dict()), ("RefNet-Additive", dict(interaction=False))]:
                m = RefNetClassifier(seed=seed, **kw).fit(S.subset(fit), S.subset(val))
                p = m.predict_proba(T)[:, 1]
                lo, hi = boot_ci(T.y, p, seed=seed)
                rows.append(dict(source=src, target=tgt, model=model, setting="site-specific ranges", seed=seed,
                                 AUROC=roc_auc_score(T.y, p), ci_lo=lo, ci_hi=hi))
            print(src, "->", tgt, "seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "transfer_raw.csv"), index=False)
    summ = df.groupby(["source", "target", "model", "setting"])["AUROC"].agg(["mean", "std"]).reset_index()
    summ.to_csv(os.path.join(ROOT, "results", "transfer_summary.csv"), index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
