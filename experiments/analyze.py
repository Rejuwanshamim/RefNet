"""Aggregate out-of-fold predictions into tables, statistical tests and figures.

Outputs (results/ and figures/):
  main_metrics.csv / main_auroc_table.tex   mean +- sd per dataset x method x metric
  ablation.csv                              ablation AUROC table
  stats_corrected_ttest.csv                 RefNet vs each baseline (Nadeau-Bengio, Holm)
  friedman.txt + fig_cd_diagram.pdf         Friedman test & critical-difference diagram
  fig_auroc_bars.pdf, fig_roc.pdf, fig_calibration.pdf
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from refnet.metrics import all_metrics, youden_threshold  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
DATASETS = ["ckd", "ilpd", "hcv", "pima", "thyroid"]
DNAME = {"ckd": "CKD", "ilpd": "ILPD", "hcv": "HCV", "pima": "Pima", "thyroid": "Thyroid"}
MAIN = ["RefNet-Auto", "RefNet", "RefNet-Additive", "FT-Transformer", "TabNet", "MLP", "LR", "SVM", "kNN", "RF", "ET",
        "XGBoost", "LightGBM", "CatBoost", "EBM"]
ABL = ["RefNet", "Abl-FixedBounds", "Abl-NoAnchor", "Abl-DataRanges", "Abl-RawEncoding", "Abl-NoAdditive",
       "Abl-NoAttention", "RefNet-Additive"]
ABL_NAME = {"RefNet": "RefNet (full)", "Abl-FixedBounds": "w/o learnable boundaries",
            "Abl-NoAnchor": "w/o prior anchoring (lambda=0)", "Abl-DataRanges": "data-derived ranges (no clinical prior)",
            "Abl-RawEncoding": "w/o range encoding (raw values)", "Abl-NoAdditive": "w/o additive state head",
            "Abl-NoAttention": "MLP instead of attention", "RefNet-Additive": "w/o interaction branch"}
PRIMARY = "RefNet-Auto"
# display names used in the paper: RefNet = validation-selected variant, RefNet-I = with interaction
# branch, RefNet-A = fully additive
DISP = {"RefNet-Auto": "RefNet", "RefNet": "RefNet-I", "RefNet-Additive": "RefNet-A"}
D = lambda m: DISP.get(m, m)
METRICS = ["AUROC", "AUPRC", "BalAcc", "F1", "MCC", "Sens", "Spec", "Brier", "ECE"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "savefig.dpi": 300})
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a3a29c"


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def load_preds(ds, m):
    if m == "RefNet-Auto":
        return refnet_auto(ds)
    f = os.path.join(RES, "preds", f"{ds}__{m}.npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def refnet_auto(ds):
    """Per fold, keep RefNet or RefNet-Additive, whichever has the lower inner-validation log-loss.
    Uses validation data only, so the test folds stay untouched."""
    a, b = load_preds(ds, "RefNet"), load_preds(ds, "RefNet-Additive")
    if a is None or b is None:
        return None
    out = {k: v.copy() for k, v in a.items()}
    folds = a["repeat"] * 5 + a["fold"]
    for f in np.unique(folds):
        va = a["val_fold"] == f
        if _ll(b["val_y"][va], b["val_p"][va]) < _ll(a["val_y"][va], a["val_p"][va]):
            te = folds == f
            assert np.array_equal(a["idx"][te], b["idx"][te])
            out["p"][te] = b["p"][te]; out["val_p"][va] = b["val_p"][va]
    return out


def fold_metrics(d):
    out = []
    folds = d["repeat"] * 5 + d["fold"]
    for f in np.unique(folds):
        te = folds == f
        va = d["val_fold"] == f
        thr = youden_threshold(d["val_y"][va], d["val_p"][va])
        r = all_metrics(d["y"][te], d["p"][te], thr)
        r["fold"] = int(f)
        out.append(r)
    return pd.DataFrame(out)


def corrected_ttest(a, b, n_train_frac=0.8):
    """Nadeau & Bengio corrected resampled t-test on paired per-fold scores."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    rho = (1 - n_train_frac) / n_train_frac          # n_test / n_train for 5-fold CV = 0.25
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + rho) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj


def main():
    per_fold = {}
    rows = []
    for ds in DATASETS:
        for m in sorted(set(MAIN + ABL)):
            d = load_preds(ds, m)
            if d is None:
                continue
            fm = fold_metrics(d)
            per_fold[(ds, m)] = fm
            r = {"dataset": ds, "method": m, "time_per_fold_s": float(np.mean(d["time"])) if "time" in d else np.nan}
            for k in METRICS:
                r[k + "_mean"] = fm[k].mean(); r[k + "_sd"] = fm[k].std(ddof=1)
            rows.append(r)
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(RES, "main_metrics.csv"), index=False)

    # ----------------------------------------------------------- main AUROC table
    avail = [m for m in MAIN if all((ds, m) in per_fold for ds in DATASETS)]
    tab = pd.DataFrame(index=avail, columns=[DNAME[d] for d in DATASETS] + ["Mean rank"])
    ranks = []
    for ds in DATASETS:
        s = pd.Series({m: per_fold[(ds, m)]["AUROC"].mean() for m in avail})
        ranks.append(s.rank(ascending=False))
        for m in avail:
            fm = per_fold[(ds, m)]["AUROC"]
            tab.loc[m, DNAME[ds]] = f"{fm.mean():.3f} ± {fm.std(ddof=1):.3f}"
    mr = pd.concat(ranks, axis=1).mean(axis=1)
    tab["Mean rank"] = mr.round(2)
    tab = tab.loc[mr.sort_values().index]
    tab.index = [D(m) for m in tab.index]
    tab.to_csv(os.path.join(RES, "table_auroc.csv"))
    for metric in ["AUPRC", "BalAcc", "MCC", "Brier", "ECE"]:
        t2 = pd.DataFrame(index=avail, columns=[DNAME[d] for d in DATASETS])
        for ds in DATASETS:
            for m in avail:
                fm = per_fold[(ds, m)][metric]
                t2.loc[m, DNAME[ds]] = f"{fm.mean():.3f} ± {fm.std(ddof=1):.3f}"
        t2.index = [D(m) for m in t2.index]
        t2.loc[tab.index].to_csv(os.path.join(RES, f"table_{metric}.csv"))

    # ----------------------------------------------------------- statistics
    lines = []
    blocks = np.array([[per_fold[(ds, m)]["AUROC"].values for m in avail] for ds in DATASETS])  # D x M x F
    X = blocks.transpose(0, 2, 1).reshape(-1, len(avail))       # (D*F) x M
    fr = stats.friedmanchisquare(*[X[:, j] for j in range(X.shape[1])])
    R = np.mean([stats.rankdata(-x) for x in X], axis=0)
    lines.append(f"Friedman over {X.shape[0]} dataset-fold blocks, {len(avail)} methods: chi2={fr.statistic:.2f}, p={fr.pvalue:.3g}")
    k, N = len(avail), X.shape[0]
    q = {15: 3.391, 14: 3.354, 13: 3.313, 12: 3.268, 11: 3.219, 10: 3.164}[k] if k in (10, 11, 12, 13, 14, 15) else 3.3
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    lines.append(f"Nemenyi CD (alpha=0.05) = {cd:.3f}")
    for m, r in sorted(zip(avail, R), key=lambda t: t[1]):
        lines.append(f"  {D(m):16s} mean rank {r:.2f}")
    open(os.path.join(RES, "friedman.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))
    cd_diagram([D(m) for m in avail], R, cd)

    st = []
    for ds in DATASETS:
        ps, recs = [], []
        for m in avail:
            if m == PRIMARY:
                continue
            a, b = per_fold[(ds, PRIMARY)]["AUROC"].values, per_fold[(ds, m)]["AUROC"].values
            t, p = corrected_ttest(a, b)
            w = stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
            recs.append(dict(dataset=ds, baseline=D(m), delta_auroc=(a - b).mean(), t=t, p_corrected_t=p, p_wilcoxon=w))
            ps.append(p)
        adj = holm(ps)
        for r, pa in zip(recs, adj):
            r["p_holm"] = pa
        st += recs
    pd.DataFrame(st).to_csv(os.path.join(RES, "stats_corrected_ttest.csv"), index=False)

    # ----------------------------------------------------------- ablation
    ab = pd.DataFrame(index=[ABL_NAME[a] for a in ABL], columns=[DNAME[d] for d in DATASETS] + ["Mean ΔAUROC"])
    abl_rows = []
    for a in ABL:
        deltas = []
        for ds in DATASETS:
            if (ds, a) not in per_fold:
                continue
            fa = per_fold[(ds, a)]
            v = fa["AUROC"]
            ab.loc[ABL_NAME[a], DNAME[ds]] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
            ref = per_fold[(ds, "RefNet")]
            ref = ref[ref["fold"].isin(fa["fold"])]           # compare on identical folds
            deltas.append(v.mean() - ref["AUROC"].mean())
            abl_rows.append(dict(dataset=ds, variant=a, n_folds=len(fa), auroc=v.mean(),
                                 refnet_same_folds=ref["AUROC"].mean(), delta=v.mean() - ref["AUROC"].mean()))
        ab.loc[ABL_NAME[a], "Mean ΔAUROC"] = f"{np.mean(deltas):+.4f}" if deltas else ""
    ab.to_csv(os.path.join(RES, "table_ablation.csv"))
    pd.DataFrame(abl_rows).to_csv(os.path.join(RES, "ablation_deltas.csv"), index=False)
    print(ab.to_string())

    # ----------------------------------------------------------- figures
    fig_bars(per_fold, avail)
    fig_roc_cal()


def cd_diagram(names, ranks, cd):
    order = np.argsort(ranks)
    names = [names[i] for i in order]; ranks = np.asarray(ranks)[order]
    k = len(names)
    half_ = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * half_ + 1.3))
    lo, hi = 1, int(np.ceil(ranks.max()))
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(-(half_ - 1) * 0.55 - 0.6, 1.7)
    ax.hlines(1, lo, hi, color="#52514e", lw=1)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.9, 1.1, color="#52514e", lw=1); ax.text(t, 1.25, str(t), ha="center", fontsize=8)
    half = (k + 1) // 2
    for i, (n, r) in enumerate(zip(names, ranks)):
        left = i < half
        y = -(i if left else k - 1 - i) * 0.55 - 0.3
        xt = lo - 0.25 if left else hi + 0.25
        col = BLUE if n.startswith("RefNet") else "#0b0b0b"
        ax.plot([r, r, xt], [1, y, y], color=col, lw=1.2 if n.startswith("RefNet") else 0.8)
        ax.text(xt + (-0.05 if left else 0.05), y, f"{n} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=8, color=col, fontweight="bold" if n == "RefNet" else "normal")
    # cliques: groups whose rank range < cd
    cl = []
    for i in range(k):
        j = max([j for j in range(i, k) if ranks[j] - ranks[i] < cd])
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n_, (i, j) in enumerate(cl):
        y = 0.65 - 0.12 * n_
        ax.hlines(y, ranks[i] - 0.03, ranks[j] + 0.03, color="#52514e", lw=3)
    ax.hlines(1.45, lo, lo + cd, color=ORANGE, lw=2); ax.text(lo + cd / 2, 1.52, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.axis("off"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cd_diagram.pdf")); fig.savefig(os.path.join(FIG, "fig_cd_diagram.png"))
    plt.close(fig)


def fig_bars(per_fold, avail):
    show = [m for m in ["RefNet-Auto", "RefNet", "RefNet-Additive", "FT-Transformer", "TabNet", "LR", "RF", "XGBoost", "LightGBM",
                        "CatBoost", "EBM"] if m in avail]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(11, 3.2), sharey=False)
    for ax, ds in zip(axes, DATASETS):
        mu = [per_fold[(ds, m)]["AUROC"].mean() for m in show]
        sd = [per_fold[(ds, m)]["AUROC"].std(ddof=1) for m in show]
        cols = [BLUE if m == "RefNet-Auto" else ("#8fb8ea" if m.startswith("RefNet") else GRAY) for m in show]
        y = np.arange(len(show))[::-1]
        ax.barh(y, mu, xerr=sd, color=cols, height=0.7, error_kw=dict(lw=0.8, ecolor="#52514e"))
        lo = max(0.5, min(mu) - 0.06)
        ax.set_xlim(lo, min(1.0, max(np.array(mu) + np.array(sd)) + 0.01))
        ax.set_title(DNAME[ds], fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels([D(m) for m in show] if ds == DATASETS[0] else [], fontsize=8)
        ax.set_xlabel("AUROC"); ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_auroc_bars.pdf")); fig.savefig(os.path.join(FIG, "fig_auroc_bars.png"))
    plt.close(fig)


def fig_roc_cal():
    comp = [("RefNet-Auto", BLUE), ("XGBoost", ORANGE), ("FT-Transformer", AQUA), ("LR", YELLOW)]
    for kind in ["roc", "cal"]:
        fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 2.9))
        for ax, ds in zip(axes, DATASETS):
            for m, c in comp:
                d = load_preds(ds, m)
                if d is None:
                    continue
                sel = d["repeat"] == 0
                y, p = d["y"][sel], d["p"][sel]
                if kind == "roc":
                    f, t, _ = roc_curve(y, p); ax.plot(f, t, color=c, lw=2 if m == "RefNet-Auto" else 1.2, label=D(m))
                else:
                    pt, pp = calibration_curve(y, p, n_bins=8, strategy="quantile")
                    ax.plot(pp, pt, marker="o", ms=3, color=c, lw=2 if m == "RefNet-Auto" else 1.2, label=D(m))
            ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.8)
            ax.set_title(DNAME[ds], fontsize=10)
            ax.set_xlabel("False-positive rate" if kind == "roc" else "Mean predicted probability")
            if ds == DATASETS[0]:
                ax.set_ylabel("True-positive rate" if kind == "roc" else "Observed frequency")
        axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        name = "fig_roc" if kind == "roc" else "fig_calibration"
        fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"))
        plt.close(fig)


if __name__ == "__main__":
    main()
