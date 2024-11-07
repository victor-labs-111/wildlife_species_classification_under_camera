"""Does the probe lean on the background?  (run after evaluate.py)

    python background_checks.py

1. camera id from features: how much of the camera can be read off the
   frozen features at all
2. camera-prior baseline: "predict the most common training species of this
   camera" on familiar cameras, without looking at the animal
3. errors on familiar cameras: how often a wrong prediction is the camera's
   most common training species, vs. a shuffled-camera null
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from camshift import config as C
from camshift.data import load_subset
from camshift.metrics import macro_f1
from camshift.probe import fit_probe, load_split, predict

N_PERM = 2000


def perm_null(rng, values, match_fn, n=N_PERM):
    """Share of matches when `values` are shuffled."""
    return np.array([match_fn(rng.permutation(values)).mean() for _ in range(n)])


def main():
    rng = np.random.default_rng(C.SEED)
    frozen = json.load(open(C.RESULTS / "frozen.json"))
    sub = load_subset()
    bb = frozen["backbone"]
    cw = None if frozen["class_weight"] == "none" else frozen["class_weight"]
    tr, Xtr = load_split(bb, "train", subset=sub)
    clf = fit_probe(Xtr, tr.label.values, frozen["C"], cw)
    res = {"backbone": bb}

    # 1. camera id from frozen features (cameras with >= 30 training images,
    #    folds grouped by burst sequence so near-duplicates don't leak)
    counts = tr.camera.value_counts()
    keep = tr.camera.isin(counts[counts >= 30].index).values
    cam_clf = make_pipeline(StandardScaler(), LogisticRegression(C=frozen["C"], max_iter=3000))
    cam_pred = cross_val_predict(cam_clf, Xtr[keep], tr.camera.values[keep],
                                 groups=tr.seq_id.values[keep], cv=GroupKFold(5))
    res["camera_id_probe"] = {
        "cameras": int(counts[counts >= 30].size), "images": int(keep.sum()),
        "accuracy": float((cam_pred == tr.camera.values[keep]).mean()),
        "majority_camera_share": float(tr.camera[keep].value_counts(normalize=True).iloc[0]),
    }

    # camera -> most common training species
    cam_major = tr.groupby("camera").label.agg(lambda s: s.value_counts().idxmax())

    # 2 + 3. familiar cameras
    it, Xit = load_split(bb, "id_test", subset=sub)
    pred, conf = predict(clf, Xit)
    it = it.assign(pred=pred, conf=conf, prior=it.camera.map(cam_major))
    it = it[it.prior.notna()].astype({"prior": int})
    res["camera_prior_baseline_id_test"] = {
        "images": len(it), "accuracy": float((it.prior == it.label).mean()),
        "macro_f1": macro_f1(it.label, it.prior),
        "probe_accuracy_same_images": float((it.pred == it.label).mean()),
        "probe_agrees_with_prior": float((it.pred == it.prior).mean()),
    }
    wrong = it[it.pred != it.label]
    obs = float((wrong.pred == wrong.prior).mean())
    null = perm_null(rng, wrong.prior.values, lambda p: wrong.pred.values == p)
    res["id_test_errors"] = {
        "errors": len(wrong), "share_pred_is_camera_major": obs,
        "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
        "p_value": float((null >= obs).mean()),
    }

    with open(C.RESULTS / "background.json", "w") as f:
        json.dump(res, f, indent=2, default=int)
    print(json.dumps(res, indent=2, default=int))


if __name__ == "__main__":
    main()
