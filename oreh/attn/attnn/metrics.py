"""Detection metrics. One-class inputs give NaN instead of raising."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _clean(y, s):
    y, s = np.asarray(y).astype(bool), np.asarray(s, np.float64)
    ok = np.isfinite(s)
    return y[ok], s[ok]


def auroc(y, s) -> float:
    y, s = _clean(y, s)
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, s))


def threshold_at_fpr(neg, fpr: float) -> float:
    """Smallest sample threshold with at most `fpr` of `neg` strictly above it (flag = s > thr)."""
    neg = np.asarray(neg, np.float64)
    neg = neg[np.isfinite(neg)]
    if not len(neg):
        return float("nan")
    return float(np.quantile(neg, 1.0 - fpr, method="higher"))


def tpr_at_fpr(y, s, fpr: float) -> float:
    y, s = _clean(y, s)
    if y.all() or not y.any():
        return float("nan")
    return float(np.mean(s[y] > threshold_at_fpr(s[~y], fpr)))


def ece(y, p, bins: int = 15):
    """(expected calibration error, reliability table)."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    b = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rows, e = [], 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            conf, acc = p[m].mean(), y[m].mean()
            e += m.mean() * abs(conf - acc)
            rows.append(dict(bin=i, lo=i / bins, hi=(i + 1) / bins, count=int(m.sum()), conf=conf, acc=acc))
    return float(e), pd.DataFrame(rows)


def confusion(true, pred, n_classes: int) -> np.ndarray:
    true, pred = np.asarray(true, np.int64), np.asarray(pred, np.int64)
    return np.bincount(true * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)
