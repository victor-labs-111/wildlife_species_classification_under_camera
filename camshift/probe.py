"""Linear probe on frozen features."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_subset
from .features import load_features


def fit_probe(X, y, c, class_weight=None):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight=class_weight, max_iter=3000),
    )
    return clf.fit(X, y)


def predict(clf, X):
    proba = clf.predict_proba(X)
    pred = clf.classes_[proba.argmax(1)]
    return pred, proba.max(1)


def load_split(backbone, split, role="species", subset=None):
    """Features plus the subset rows in the same order."""
    sub = load_subset() if subset is None else subset
    ids, X = load_features(backbone, split, role)
    rows = sub.set_index("image_id").loc[ids].reset_index()
    assert (rows.split == split).all() and (rows.role == role).all()
    return rows, X


def majority_class(y):
    vals, counts = np.unique(y, return_counts=True)
    return vals[counts.argmax()]
