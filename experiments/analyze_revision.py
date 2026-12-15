"""Revision analyses: dependence-aware aggregate comparison, proxy-exclusion sensitivity,
calibration uncertainty, operating characteristics and subgroups.

Everything is computed from saved out-of-fold predictions (results/preds, results/sensitivity).
Outputs: results/revision/*.csv and figures/fig_forest.{png,pdf}
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import analyze as A  # noqa: E402
from refnet.datasets import load  # noqa: E402
from refnet.metrics import ece, youden_threshold  # noqa: E402

OUT = os.path.join(ROOT, "results", "revision")
SENS = os.path.join(ROOT, "results", "sensitivity")
DS, DN = A.DATASETS, A.DNAME
BASE = ["LightGBM", "CatBoost", "XGBoost", "RF", "ET", "EBM", "LR", "SVM", "kNN", "MLP", "FT-Transformer", "TabNet"]
VARIANTS = {"hcv": ["noALP", "obsALP"], "pima": ["noGlucose", "noOGTT"],
            "ckd": ["noDefining", "complete", "completeNoDefining"],
            "thyroid": ["noContext", "completeNoContext", "noT3"]}
SMETHODS = ["RefNet-Auto", "RefNet", "RefNet-Additive", "FT-Transformer", "LR", "RF", "XGBoost", "LightGBM",
            "CatBoost", "EBM"]


def corrected_ci(x, rho=0.25):
    """Mean and 95% interval with the Nadeau-Bengio variance correction for repeated CV."""
    x = np.asarray(x, float)
    k = len(x)
    half = stats.t.ppf(0.975, k - 1) * np.sqrt((1 / k + rho) * x.var(ddof=1))
    return x.mean(), x.mean() - half, x.mean() + half


def load_sens(ds, v, m):
    if m == "RefNet-Auto":
        a, b = load_sens(ds, v, "RefNet"), load_sens(ds, v, "RefNet-Additive")
        if a is None or b is None:
            return None
        out = {k: x.copy() for k, x in a.items()}
        folds = a["repeat"] * 5 + a["fold"]
        for f in np.unique(folds):
            va = a["val_fold"] == f
            if A._ll(b["val_y"][va], b["val_p"][va]) < A._ll(a["val_y"][va], a["val_p"][va]):
                te = folds == f
                out["p"][te] = b["p"][te]
                out["val_p"][va] = b["val_p"][va]
        return out
    f = os.path.join(SENS, f"{ds}__{v}__{m}.npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def save(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    pf = {(d, m): A.fold_metrics(A.load_preds(d, m)) for d in DS
          for m in ["RefNet-Auto", "RefNet", "RefNet-Additive"] + BASE}

    # ---------------- paired differences per dataset and across the five datasets
    paired, across = [], []
    for m in BASE:
        deltas = []
        for d in DS:
            diff = pf[d, "RefNet-Auto"]["AUROC"].values - pf[d, m]["AUROC"].values
            mu, lo, hi = corrected_ci(diff)
            paired.append(dict(dataset=d, baseline=m, delta=mu, lo=lo, hi=hi))
            deltas.append(mu)
        deltas = np.array(deltas)
        half = stats.t.ppf(0.975, 4) * deltas.std(ddof=1) / np.sqrt(5)
        across.append(dict(baseline=m, mean_delta=deltas.mean(), lo=deltas.mean() - half, hi=deltas.mean() + half,
                           higher=int((deltas > 0).sum()), lower=int((deltas < 0).sum()),
                           wilcoxon_p=stats.wilcoxon(deltas).pvalue))
    save(paired, "paired_ci.csv")
    save(across, "across_datasets.csv")
    methods = ["RefNet-Auto", "RefNet", "RefNet-Additive"] + BASE
    M = np.array([[pf[d, m]["AUROC"].mean() for m in methods] for d in DS])
    fr = stats.friedmanchisquare(*M.T)
    ranks = np.mean([stats.rankdata(-r) for r in M], axis=0)
    k, N = len(methods), len(DS)
    cd = 3.391 * np.sqrt(k * (k + 1) / (6 * N))
    save([dict(method=A.D(m), mean_rank=r, friedman_chi2=fr.statistic, friedman_p=fr.pvalue, nemenyi_cd=cd)
          for m, r in zip(methods, ranks)], "dataset_level_ranks.csv")

    # ---------------- forest plot (replaces the pooled critical-difference diagram)
    show = ["LightGBM", "CatBoost", "XGBoost", "RF", "EBM", "LR", "FT-Transformer"]
    pdp = pd.DataFrame(paired)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True)
    axes = axes.ravel()
    axes[-1].axis('off')
    for ax, d in zip(axes, DS):
        s = pdp[pdp.dataset == d].set_index("baseline").loc[show]
        y = np.arange(len(show))[::-1]
        ax.errorbar(s.delta, y, xerr=[s.delta - s.lo, s.hi - s.delta], fmt="o", ms=4, color=A.BLUE, lw=1.2, capsize=2)
        ax.axvline(0, color="#52514e", lw=0.8, ls=":")
        ax.set_title(DN[d], fontsize=10)
        ax.set_yticks(y)
        ax.set_yticklabels(show, fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("ΔAUROC", fontsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"fig_forest.{ext}"))
    plt.close(fig)

    # ---------------- sensitivity analyses
    sens = []
    for d in DS:
        full = load(d)
        for v in ["full"] + VARIANTS.get(d, []):
            for m in SMETHODS:
                p = A.load_preds(d, m) if v == "full" else load_sens(d, v, m)
                if p is None:
                    continue
                fm = A.fold_metrics(p)
                mu, lo, hi = corrected_ci(fm["AUROC"])
                first = p["repeat"] == 0
                sens.append(dict(dataset=d, variant=v, method=A.D(m), n=int(first.sum()), pos=int(p["y"][first].sum()),
                                 n_features=full.X.shape[1], auroc=mu, sd=fm["AUROC"].std(ddof=1), lo=lo, hi=hi,
                                 auprc=fm["AUPRC"].mean(), brier=fm["Brier"].mean(), bal_acc=fm["BalAcc"].mean()))
    save(sens, "sensitivity.csv")

    # HCV: full-data models scored only on records with an observed ALP
    obs = load("hcv").X["ALP"].notna().values
    rows = []
    for m in SMETHODS:
        p = A.load_preds("hcv", m)
        folds = p["repeat"] * 5 + p["fold"]
        auc = []
        for f in np.unique(folds):
            s = (folds == f) & obs[p["idx"].astype(int)]
            auc.append(roc_auc_score(p["y"][s], p["p"][s]))
        mu, lo, hi = corrected_ci(auc)
        rows.append(dict(method=A.D(m), auroc=mu, sd=np.std(auc, ddof=1), lo=lo, hi=hi,
                         n=int(obs.sum()), pos=int(load("hcv").y[obs].sum())))
    save(rows, "hcv_observed_alp_eval.csv")

    # ---------------- CKD: how separable are controls by the reference intervals alone?
    d = load("ckd")
    lo, hi = d.bounds()
    x = d.X[d.lab_cols].values.astype(float)
    out = ((x < lo) | (x > hi)).sum(1)
    save([dict(controls_all_in_range=float((out[d.y == 0] == 0).mean()),
               cases_all_in_range=float((out[d.y == 1] == 0).mean()),
               auroc_count_out_of_range=float(roc_auc_score(d.y, out)),
               median_out_controls=float(np.median(out[d.y == 0])), median_out_cases=float(np.median(out[d.y == 1])))],
         "ckd_separability.csv")

    # ---------------- missingness by class
    rows = []
    for name in DS:
        d = load(name)
        for c in d.X.columns:
            miss = d.X[c].isna().values
            if miss.any():
                rows.append(dict(dataset=name, feature=c, missing_pos=miss[d.y == 1].mean(),
                                 missing_neg=miss[d.y == 0].mean()))
        rows.append(dict(dataset=name, feature="(AUROC of missing-value count)",
                         missing_pos=roc_auc_score(d.y, d.X.isna().sum(1)) if d.X.isna().any().any() else np.nan))
    save(rows, "missingness_by_class.csv")

    # ---------------- calibration with patient-level bootstrap intervals
    rng = np.random.default_rng(0)
    rows = []
    for name in DS:
        n = len(load(name).y)
        boot = rng.integers(0, n, (1000, n))
        for m in ["RefNet-Auto", "XGBoost", "LightGBM", "CatBoost", "EBM", "LR", "FT-Transformer"]:
            p = A.load_preds(name, m)
            P = np.empty((3, n))
            y = np.empty(n, int)
            for r in range(3):
                s = p["repeat"] == r
                P[r, p["idx"][s].astype(int)] = p["p"][s]
                y[p["idx"][s].astype(int)] = p["y"][s]
            for metric, fn in [("Brier", brier_score_loss), ("ECE", ece)]:
                est = np.mean([fn(y, P[r]) for r in range(3)])
                b = [np.mean([fn(y[i], P[r][i]) for r in range(3)]) for i in boot]
                bias = np.mean(b) - est  # ECE is biased upwards under resampling: shift the interval
                rows.append(dict(dataset=name, method=A.D(m), metric=metric, estimate=est,
                                 lo=max(np.percentile(b, 2.5) - bias, 0), hi=np.percentile(b, 97.5) - bias))
    save(rows, "calibration_ci.csv")

    # ---------------- operating characteristics at the inner-validation Youden threshold
    rows, sub = [], []
    for name in DS:
        p = A.load_preds(name, "RefNet-Auto")
        folds = p["repeat"] * 5 + p["fold"]
        res = {"Sensitivity": [], "Specificity": [], "PPV": [], "NPV": []}
        for f in np.unique(folds):
            te, va = folds == f, p["val_fold"] == f
            yh = p["p"][te] >= youden_threshold(p["val_y"][va], p["val_p"][va])
            y = p["y"][te] == 1
            res["Sensitivity"].append((yh & y).sum() / y.sum())
            res["Specificity"].append((~yh & ~y).sum() / (~y).sum())
            res["PPV"].append((yh & y).sum() / max(yh.sum(), 1))
            res["NPV"].append((~yh & ~y).sum() / max((~yh).sum(), 1))
        for k_, v in res.items():
            mu, lo, hi = corrected_ci(v)
            rows.append(dict(dataset=name, metric=k_, estimate=mu, lo=max(lo, 0), hi=min(hi, 1),
                             prevalence=load(name).y.mean()))
        d = load(name)
        age_col = next((c for c in ["age", "AGE", "Age", "patient_age"] if c in d.X), None)
        age = d.X[age_col].values.astype(float)
        if name == "thyroid":
            age = age * 100 if np.nanmax(age) <= 5 else age
        med = np.nanmedian(age)
        groups = {f"age < {med:g}": age < med, f"age >= {med:g}": age >= med}
        if d.sex is not None and name != "pima":
            fem = d.sex == "F"
            groups.update({"female": fem, "male": ~fem})
        for g, mask in groups.items():
            auc = []
            for r in range(3):
                s = (p["repeat"] == r) & mask[p["idx"].astype(int)]
                auc.append(roc_auc_score(p["y"][s], p["p"][s]))
            sub.append(dict(dataset=name, group=g, n=int(mask.sum()), pos=int(d.y[mask].sum()), auroc=np.mean(auc)))
    save(rows, "operating_characteristics.csv")
    save(sub, "subgroups.csv")


if __name__ == "__main__":
    main()
