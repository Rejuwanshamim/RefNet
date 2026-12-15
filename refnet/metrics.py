import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)


def youden_threshold(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 1e-6, 1 - 1e-6))


def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def all_metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    tp = ((yh == 1) & (y == 1)).sum(); tn = ((yh == 0) & (y == 0)).sum()
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "BalAcc": balanced_accuracy_score(y, yh),
        "F1": f1_score(y, yh, zero_division=0),
        "MCC": matthews_corrcoef(y, yh),
        "Sens": tp / max((y == 1).sum(), 1),
        "Spec": tn / max((y == 0).sum(), 1),
        "Brier": brier_score_loss(y, p),
        "ECE": ece(y, p),
    }
