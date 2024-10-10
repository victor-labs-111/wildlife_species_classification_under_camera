import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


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
