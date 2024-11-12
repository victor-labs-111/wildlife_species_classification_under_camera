"""Does the probe lean on the background?  (run after evaluate.py)

    python background_checks.py

1. camera id from features: how much of the camera can be read off the
   frozen features at all
2. camera-prior baseline: "predict the most common training species of this
   camera" on familiar cameras, without looking at the animal
3. errors on familiar cameras: how often a wrong prediction is the camera's
   most common training species, vs. a shuffled-camera null
4. empty frames (no animal): what the species probe says about pure
   background, and whether the review threshold lets those through
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from camshift import config as C
from camshift.data import load_subset
from camshift.metrics import macro_f1
from camshift.probe import fit_probe, load_split, predict
from camshift.selective import accept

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
    t = frozen["threshold"]
    res = {"backbone": bb, "threshold": t}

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

    # 4. empty frames
    sp_conf = {}
    for s in ("id_test", "test"):
        d, X = load_split(bb, s, subset=sub)
        sp_conf[s] = predict(clf, X)[1]
    probes = {}
    for side, splits in (("familiar", ("id_val", "id_test")), ("unseen", ("test",))):
        parts = []
        for s in splits:
            d, X = load_split(bb, s, role="empty_probe", subset=sub)
            p, c = predict(clf, X)
            parts.append(d.assign(pred=p, conf=c))
        e = pd.concat(parts, ignore_index=True)
        e["accepted"] = accept(e.conf, t)
        ref_conf = sp_conf["id_test" if side == "familiar" else "test"]
        info = {
            "images": len(e), "cameras": int(e.camera.nunique()),
            "median_conf_empty": float(e.conf.median()), "median_conf_animals": float(np.median(ref_conf)),
            "accepted_at_threshold": float(e.accepted.mean()),
            "top_predictions": e.pred.value_counts().head(5).to_dict(),
        }
        if side == "familiar":
            e["prior"] = e.camera.map(cam_major).astype(int)
            obs = float((e.pred == e.prior).mean())
            null = perm_null(rng, e.prior.values, lambda p: e.pred.values == p)
            info.update({"share_pred_is_camera_major": obs, "null_mean": float(null.mean()),
                         "null_95": float(np.quantile(null, 0.95)), "p_value": float((null >= obs).mean())})
        else:
            # unseen cameras have no training prior; compare with the class the
            # probe predicts most often for real animals at that camera
            te = pd.read_csv(C.RESULTS / "test_predictions.csv")
            te = te[te.split == "test"]
            cam_top = te.groupby("camera").pred.agg(lambda s: s.value_counts().idxmax())
            cam_true = te.groupby("camera").label.agg(lambda s: s.value_counts().idxmax())
            e = e[e.camera.isin(cam_top.index)].copy()
            e["cam_top_pred"] = e.camera.map(cam_top).astype(int)
            e["cam_top_true"] = e.camera.map(cam_true).astype(int)
            obs = float((e.pred == e.cam_top_pred).mean())
            null = perm_null(rng, e.cam_top_pred.values, lambda p: e.pred.values == p)
            info.update({"share_pred_is_cameras_top_prediction": obs,
                         "share_pred_is_cameras_top_true_species": float((e.pred == e.cam_top_true).mean()),
                         "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
                         "p_value": float((null >= obs).mean())})
        probes[side] = info
        e.to_csv(C.RESULTS / f"empty_probe_predictions_{side}.csv", index=False, float_format="%.5f")
    res["empty_frames"] = probes

    with open(C.RESULTS / "background.json", "w") as f:
        json.dump(res, f, indent=2, default=int)
    print(json.dumps(res, indent=2, default=int))


if __name__ == "__main__":
    main()
