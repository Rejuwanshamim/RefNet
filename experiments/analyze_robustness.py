"""Figures and tables for the transfer, missing-value and data-efficiency experiments."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
DNAME = {"ckd": "CKD", "ilpd": "ILPD", "hcv": "HCV", "pima": "Pima", "thyroid": "Thyroid"}
ORDER = ["ckd", "ilpd", "hcv", "pima", "thyroid"]
COL = {"RefNet": "#2a78d6", "RefNet-Additive": "#6250d6", "XGBoost": "#eb6834", "LightGBM": "#eda100",
       "RF": "#1baf7a", "LR": "#e87ba4", "FT-Transformer": "#a3a29c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def curves(mode, xcol, xlabel, fname):
    dfs = [pd.read_csv(f) for f in glob.glob(os.path.join(RES, f"{mode}_*.csv"))]
    df = pd.concat(dfs)
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
    tab = []
    for ax, ds in zip(axes, ORDER):
        d = df[df.dataset == ds]
        g = d.groupby(["model", xcol]).AUROC.agg(["mean", "std"]).reset_index()
        for m, c in COL.items():
            s = g[g.model == m]
            ax.plot(s[xcol], s["mean"], marker="o", ms=3.5, color=c, lw=2.2 if m.startswith("RefNet") else 1.2,
                    label={"RefNet": "RefNet-I", "RefNet-Additive": "RefNet-A"}.get(m, m), zorder=3 if m.startswith("RefNet") else 2)
            for _, r in s.iterrows():
                tab.append(dict(dataset=ds, model=m, x=r[xcol], AUROC_mean=r["mean"], AUROC_sd=r["std"]))
        ax.set_title(DNAME[ds], fontsize=10); ax.set_xlabel(xlabel)
        if mode == "lcurve":
            ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1.0]); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
        else:
            ax.set_xticks([0, .1, .2, .3, .4, .5]); ax.set_xticklabels(["0", "10", "20", "30", "40", "50"])
        ax.grid(color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=len(l))
    fig.tight_layout(rect=[0, 0.08, 1, 1]); fig.savefig(os.path.join(FIG, fname + ".pdf")); fig.savefig(os.path.join(FIG, fname + ".png"))
    plt.close(fig)
    t = pd.DataFrame(tab)
    t.to_csv(os.path.join(RES, f"table_{mode}.csv"), index=False)
    piv = t.pivot_table(index=["dataset", "model"], columns="x", values="AUROC_mean").round(3)
    print(piv.to_string())
    return t


def transfer():
    s = pd.read_csv(os.path.join(RES, "transfer_raw.csv"))
    g = s.groupby(["source", "target", "model", "setting"]).AUROC.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (src, tgt) in zip(axes, [("hcv", "ilpd"), ("ilpd", "hcv")]):
        d = g[(g.source == src) & (g.target == tgt)].copy()
        d["label"] = d.model.replace({"RefNet": "RefNet-I", "RefNet-Additive": "RefNet-A"}) + " (" + d.setting + ")"
        d = d.sort_values("mean")
        cols = ["#2a78d6" if m.startswith("RefNet") else "#a3a29c" for m in d.model]
        ax.barh(d.label, d["mean"], xerr=d["std"], color=cols, height=0.65, error_kw=dict(lw=0.8, ecolor="#52514e"))
        ax.set_xlim(0.45, 0.85); ax.axvline(0.5, color="#52514e", lw=0.6, ls=":")
        ax.set_title(f"Train {DNAME[src]} → test {DNAME[tgt]}", fontsize=10); ax.set_xlabel("AUROC on target cohort")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_transfer.pdf")); fig.savefig(os.path.join(FIG, "fig_transfer.png"))
    plt.close(fig)
    g.to_csv(os.path.join(RES, "table_transfer.csv"), index=False)
    print(g.round(3).to_string())


if __name__ == "__main__":
    transfer()
    curves("missing", "rate", "Additional test-time missing (%)", "fig_missing")
    curves("lcurve", "frac", "Fraction of training data", "fig_lcurve")
