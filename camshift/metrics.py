import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred):
    """Macro-F1 over the classes present in y_true (same convention as the
    WILDS iWildCam evaluation)."""
    y_true = np.asarray(y_true)
    return float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0))


def per_class(y_true, y_pred, names):
    rows = []
    for c in sorted(set(np.unique(y_true)) | set(np.unique(y_pred))):
        t, p = y_true == c, y_pred == c
        tp = int((t & p).sum())
        prec = tp / p.sum() if p.sum() else 0.0
        rec = tp / t.sum() if t.sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"label": int(c), "name": names[c], "support": int(t.sum()),
                     "predicted": int(p.sum()), "precision": prec, "recall": rec, "f1": f1})
    return pd.DataFrame(rows)


def camera_bootstrap(df, stat, n_boot=1000, seed=0, alpha=0.05):
    """Percentile interval from resampling whole cameras with replacement.

    df needs a 'camera' column; stat(df) -> float (may return nan)."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in df.groupby("camera")}
    cams = np.array(list(groups))
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(cams, size=len(cams), replace=True)
        v = stat(pd.concat([groups[c] for c in pick], ignore_index=True))
        if v is not None and not np.isnan(v):
            vals.append(v)
    vals = np.array(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"estimate": stat(df), "lo": float(lo), "hi": float(hi), "n_boot_used": int(len(vals)),
            "n_cameras": int(len(cams))}
