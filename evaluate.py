"""Score the frozen model on the test splits (run once, after select_on_val.py).

    python evaluate.py

id_test = familiar cameras (seen in training, different dates)
test    = unseen cameras (OOD)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from camshift import config as C
from camshift.data import load_subset
from camshift.metrics import camera_bootstrap, macro_f1, per_class
from camshift.probe import fit_probe, load_split, predict
from camshift.selective import accept, aurc, coverage_risk, risk_coverage_curve, threshold_for_coverage

SPLITS = {"id_test": "familiar cameras (ID)", "test": "unseen cameras (OOD)"}


def _risk(df):
    a = df[df.accepted]
    return float((~a.correct).mean()) if len(a) else np.nan


def main():
    frozen = json.load(open(C.RESULTS / "frozen.json"))
    sub = load_subset()
    names = pd.read_csv(C.SUBSET_CSV.parent / "species.csv").set_index("label")["name"].to_dict()
    bb = frozen["backbone"]
    cw = None if frozen["class_weight"] == "none" else frozen["class_weight"]
    tr, Xtr = load_split(bb, "train", subset=sub)
    clf = fit_probe(Xtr, tr.label.values, frozen["C"], cw)
    t = frozen["threshold"]

    out, preds, curves, classes = {}, [], {}, []
    for s, desc in SPLITS.items():
        d, X = load_split(bb, s, subset=sub)
        pred, conf = predict(clf, X)
        d = d.assign(pred=pred, conf=conf, correct=pred == d.label.values, accepted=accept(conf, t))
        preds.append(d)
        maj = np.full(len(d), frozen["majority_label"])
        r = {
            "description": desc,
            "images": len(d), "cameras": int(d.camera.nunique()), "classes": int(d.label.nunique()),
            "macro_f1": macro_f1(d.label, d.pred),
            "accuracy": float(d.correct.mean()),
            "majority_baseline_macro_f1": macro_f1(d.label, maj),
            "majority_baseline_accuracy": float((d.label == frozen["majority_label"]).mean()),
            "review_at_frozen_threshold": coverage_risk(d.correct, d.accepted),
            "review_at_threshold_from_id_val": coverage_risk(d.correct, accept(conf, frozen["threshold_from_id_val"])),
            # alternative that keeps the budget exact: rank this batch by
            # confidence and send the bottom 20% to review (no labels used)
            "review_at_batch_quantile": coverage_risk(
                d.correct, accept(conf, threshold_for_coverage(conf, frozen["target_coverage"]))),
            "aurc": aurc(d.conf, d.correct),
            "camera_ci": {
                "macro_f1": camera_bootstrap(d, lambda g: macro_f1(g.label, g.pred)),
                "accuracy": camera_bootstrap(d, lambda g: float(g.correct.mean())),
                "coverage": camera_bootstrap(d, lambda g: float(g.accepted.mean())),
                "selective_risk": camera_bootstrap(d, _risk),
            },
        }
        # same number of reviews but picked at random: accepted items then have
        # the overall error rate, so expected residual = coverage * error
        r["random_review_residual_error"] = float(d.accepted.mean() * (1 - d.correct.mean()))
        out[s] = r
        curves[s] = risk_coverage_curve(d.conf, d.correct)
        pc = per_class(d.label.values, d.pred.values, names).assign(split=s)
        classes.append(pc)

    preds = pd.concat(preds)
    preds[["image_id", "split", "camera", "label", "pred", "conf", "correct", "accepted"]].to_csv(
        C.RESULTS / "test_predictions.csv", index=False, float_format="%.5f")
    pd.concat(classes).to_csv(C.RESULTS / "per_class.csv", index=False, float_format="%.4f")
    cams = preds.groupby(["split", "camera"]).agg(
        images=("label", "size"), classes=("label", "nunique"), accuracy=("correct", "mean"),
        coverage=("accepted", "mean"),
        wrong_accepted=("correct", lambda c: int((~c & preds.loc[c.index, "accepted"]).sum())),
        accepted=("accepted", "sum")).reset_index()
    cams["selective_risk"] = np.where(cams.accepted > 0, cams.wrong_accepted / cams.accepted.clip(lower=1), np.nan)
    cams.to_csv(C.RESULTS / "per_camera.csv", index=False, float_format="%.4f")

    with open(C.RESULTS / "test_scores.json", "w") as f:
        json.dump({"frozen": frozen, "splits": out}, f, indent=2)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s, (cov, risk) in curves.items():
        ax.plot(cov, risk, label=SPLITS[s])
        rv = out[s]["review_at_frozen_threshold"]
        ax.plot(rv["coverage"], rv["selective_risk"], "o", color=ax.lines[-1].get_color())
    ax.axvline(frozen["target_coverage"], color="grey", lw=0.8, ls="--")
    ax.set_xlabel("coverage (fraction accepted)")
    ax.set_ylabel("selective risk (error among accepted)")
    ax.set_title(f"{bb} linear probe, dots = threshold frozen on val")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.RESULTS / "risk_coverage.png", dpi=130)

    for s, r in out.items():
        rv = r["review_at_frozen_threshold"]
        print(f"{s:8s} n={r['images']} cams={r['cameras']} macroF1={r['macro_f1']:.3f} "
              f"acc={r['accuracy']:.3f} cov={rv['coverage']:.3f} risk={rv['selective_risk']}")


if __name__ == "__main__":
    main()
