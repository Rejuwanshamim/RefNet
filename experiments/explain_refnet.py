"""Interpretability analysis of RefNet.

For each dataset RefNet is trained 5 times (different 80/20 fit/validation splits) on the full data:
  * learned vs. clinical reference boundaries           -> results/learned_ranges.csv
  * global importance (mean |additive contribution|) and its rank agreement with TreeSHAP of
    XGBoost trained on the same splits                   -> results/importance.csv, importance_agreement.csv
  * share of logit variance carried by the additive (per-analyte) part
  * analyte response curves with prior/learned intervals -> figures/fig_shape_<ds>.pdf
  * a single-patient explanation (HCV)                   -> figures/fig_case_hcv.pdf
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from refnet.datasets import load  # noqa: E402
from refnet.model import RefNetClassifier  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
DATASETS = ["ckd", "ilpd", "hcv", "pima", "thyroid"]
INTERACTION = "--full" in sys.argv   # default: analyse the fully additive RefNet-Additive
TAG = "_full" if INTERACTION else ""
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def main():
    import shap
    from xgboost import XGBClassifier
    rr, imp_rows, agree, var_rows = [], [], [], []
    models = {}
    for ds_name in DATASETS:
        ds = load(ds_name)
        bs = 64 if len(ds.y) < 1500 else 256
        feats = ds.lab_cols + ds.other_cols
        ims, shs, lrs = [], [], []
        for seed in range(5):
            fit, val = train_test_split(np.arange(len(ds.y)), test_size=0.2, stratify=ds.y, random_state=seed)
            m = RefNetClassifier(seed=seed, batch_size=bs, interaction=INTERACTION).fit(ds.subset(fit), ds.subset(val))
            models.setdefault(ds_name, m)
            contrib, inter, _ = m.explain(ds)
            ims.append(np.abs(contrib).mean(0))
            add = contrib.sum(1)
            var_rows.append(dict(dataset=ds_name, seed=seed,
                                 additive_share=np.var(add) / (np.var(add) + np.var(inter) + 1e-12),
                                 corr_additive_total=np.corrcoef(add, add + inter)[0, 1]))
            lo, hi, llo, lhi = m.learned_ranges(ds)
            lrs.append(np.stack([llo, lhi], 0))
            x = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, verbosity=0, n_jobs=1,
                              random_state=seed).fit(ds.X.iloc[fit], ds.y[fit])
            sv = shap.TreeExplainer(x).shap_values(ds.X)
            shs.append(np.abs(sv).mean(0))
        im, sh = np.mean(ims, 0), np.mean(shs, 0)
        rho = spearmanr(im, sh).statistic
        agree.append(dict(dataset=ds_name, spearman_refnet_vs_treeshap=rho,
                          top3_overlap=len(set(np.argsort(-im)[:3]) & set(np.argsort(-sh)[:3]))))
        for f, a, b in zip(feats, im, sh):
            imp_rows.append(dict(dataset=ds_name, feature=f, refnet_importance=a, xgb_treeshap=b))
        lr = np.mean(lrs, 0)                                    # 2 x n x J
        lo, hi = ds.bounds()
        male = (ds.sex != "F") if ds.sex is not None else np.ones(len(ds.y), bool)
        idx = np.where(male)[0][0] if male.any() else 0
        for j, c in enumerate(ds.lab_cols):
            rr.append(dict(dataset=ds_name, analyte=c, unit=ds.ranges[c]["unit"], prior_low=lo[idx, j],
                           prior_high=hi[idx, j], learned_low=lr[0, idx, j], learned_high=lr[1, idx, j],
                           sd_low=np.std([l[0, idx, j] for l in lrs]), sd_high=np.std([l[1, idx, j] for l in lrs])))
        shape_fig(ds, models[ds_name], im)
        print(ds_name, "rho", round(rho, 3), flush=True)
    pd.DataFrame(rr).to_csv(os.path.join(RES, f"learned_ranges{TAG}.csv"), index=False)
    pd.DataFrame(imp_rows).to_csv(os.path.join(RES, f"importance{TAG}.csv"), index=False)
    pd.DataFrame(agree).to_csv(os.path.join(RES, f"importance_agreement{TAG}.csv"), index=False)
    pd.DataFrame(var_rows).groupby("dataset").mean().to_csv(os.path.join(RES, f"additive_share{TAG}.csv"))
    case_fig(load("hcv"), models["hcv"])


def shape_fig(ds, m, im):
    J = len(ds.lab_cols)
    top = np.argsort(-im[:J])[:4]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    lo, hi, llo, lhi = m.learned_ranges(ds)
    male = np.where(ds.sex != "F")[0][0] if ds.sex is not None and (ds.sex != "F").any() else 0
    for ax, j in zip(axes, top):
        c = ds.lab_cols[j]
        v = ds.X[c].dropna().values
        grid = np.linspace(np.percentile(v, 1), np.percentile(v, 99), 200)
        x = torch.tensor(np.repeat(ds.X[ds.lab_cols].median().values[None], len(grid), 0), dtype=torch.float32)
        x[:, j] = torch.tensor(grid, dtype=torch.float32)
        L = torch.tensor(np.repeat(lo[male][None], len(grid), 0)); H = torch.tensor(np.repeat(hi[male][None], len(grid), 0))
        with torch.no_grad():
            phi, _ = m.net_.state(x, L, H)
            f = (phi[:, j] * m.net_.A_lab[j]).sum(-1).numpy()
        ax.axvspan(lo[male, j], hi[male, j], color=GRAY, alpha=0.25, lw=0, label="clinical interval")
        ax.axvline(llo[male, j], color=ORANGE, ls="--", lw=1.2, label="learned boundary")
        ax.axvline(lhi[male, j], color=ORANGE, ls="--", lw=1.2)
        ax.plot(grid, f, color=BLUE, lw=2, label="contribution")
        ax.plot(v, np.full(len(v), f.min() - 0.08 * (np.ptp(f) + 1e-6)), "|", color="#52514e", ms=4, alpha=0.3)
        if ds.ranges[c]["log"]:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(grid[0], grid[-1])
        ax.set_title(f"{c} ({ds.ranges[c]['unit']})", fontsize=8)
        ax.set_xlabel("value"); ax.axhline(0, color="#e6e5e0", lw=0.6)
    axes[0].set_ylabel("logit contribution")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig_shape_{ds.name}.pdf")); fig.savefig(os.path.join(FIG, f"fig_shape_{ds.name}.png"))
    plt.close(fig)


def case_fig(ds, m):
    p = m.predict_proba(ds)[:, 1]
    i = int(np.where((ds.y == 1) & (p > 0.5) & (p < 0.95))[0][0]) if ((ds.y == 1) & (p > 0.5) & (p < 0.95)).any() else int(np.argmax(p))
    contrib, inter, bias = m.explain(ds.subset([i]))
    feats = ds.lab_cols + ds.other_cols
    c = contrib[0]
    order = np.argsort(-np.abs(c))[:8]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(order))[::-1]
    ax.barh(y, c[order], color=[ORANGE if v > 0 else BLUE for v in c[order]], height=0.6)
    labels = []
    lo, hi = ds.bounds(np.array([i]))
    for k in order:
        f = feats[k]; val = ds.X.iloc[i][f]
        if k < len(ds.lab_cols):
            st = "missing" if np.isnan(val) else ("HIGH" if val > hi[0, k] else ("LOW" if val < lo[0, k] else "normal"))
            labels.append(f"{f} = {val:g} [{lo[0, k]:g}-{hi[0, k]:g}] {st}")
        else:
            labels.append(f"{f} = {val:g}")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("logit contribution")
    ax.set_title(f"HCV case #{i}: p(disease)={p[i]:.2f}; interaction term {inter[0]:+.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_case_hcv.pdf")); fig.savefig(os.path.join(FIG, "fig_case_hcv.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
