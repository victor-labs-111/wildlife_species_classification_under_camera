"""Choose backbone + probe settings and freeze the review threshold, using
validation data only.

    python select_on_val.py

Selection uses the OOD val split (cameras not in train), as recommended for
WILDS. id_val numbers are printed for reference but not used to choose.
Writes results/val_selection.csv and results/frozen.json.
"""
import json
import time

import numpy as np
import pandas as pd

from camshift import config as C
from camshift.data import load_subset
from camshift.metrics import macro_f1
from camshift.probe import fit_probe, load_split, majority_class, predict
from camshift.selective import accept, coverage_risk, threshold_for_coverage


def main():
    sub = load_subset()
    rows = []
    best = None
    for bb in C.BACKBONES:
        tr, Xtr = load_split(bb, "train", subset=sub)
        va, Xva = load_split(bb, "val", subset=sub)
        iv, Xiv = load_split(bb, "id_val", subset=sub)
        for cw in C.CLASS_WEIGHT:
            for c in C.C_GRID:
                t0 = time.time()
                clf = fit_probe(Xtr, tr.label.values, c, cw)
                pv, _ = predict(clf, Xva)
                pi, _ = predict(clf, Xiv)
                r = {"backbone": bb, "C": c, "class_weight": cw or "none",
                     "val_macro_f1": macro_f1(va.label, pv), "val_acc": float((pv == va.label).mean()),
                     "id_val_macro_f1": macro_f1(iv.label, pi), "id_val_acc": float((pi == iv.label).mean()),
                     "fit_seconds": round(time.time() - t0, 1)}
                rows.append(r)
                print(r)
                if best is None or r["val_macro_f1"] > best["val_macro_f1"]:
                    best = r

    table = pd.DataFrame(rows)
    C.RESULTS.mkdir(exist_ok=True)
    table.to_csv(C.RESULTS / "val_selection.csv", index=False, float_format="%.4f")

    # majority baseline, for scale
    tr = sub[(sub.split == "train") & (sub.role == "species")]
    maj = majority_class(tr.label.values)
    base = {}
    for s in ("val", "id_val"):
        d = sub[(sub.split == s) & (sub.role == "species")]
        base[s] = {"macro_f1": macro_f1(d.label, np.full(len(d), maj)), "acc": float((d.label == maj).mean())}

    # refit the chosen probe and freeze the threshold on OOD val
    bb, c = best["backbone"], best["C"]
    cw = None if best["class_weight"] == "none" else best["class_weight"]
    tr, Xtr = load_split(bb, "train", subset=sub)
    clf = fit_probe(Xtr, tr.label.values, c, cw)
    target = 1 - C.REVIEW_BUDGET
    frozen = {"backbone": bb, "C": c, "class_weight": best["class_weight"],
              "review_budget": C.REVIEW_BUDGET, "target_coverage": target,
              "majority_label": int(maj), "majority_baseline": base, "selected_row": best}
    for s, key in (("val", "threshold"), ("id_val", "threshold_from_id_val")):
        d, X = load_split(bb, s, subset=sub)
        pred, conf = predict(clf, X)
        t = threshold_for_coverage(conf, target)
        frozen[key] = t
        frozen[f"{s}_at_own_threshold"] = coverage_risk(pred == d.label.values, accept(conf, t))
    with open(C.RESULTS / "frozen.json", "w") as f:
        json.dump(frozen, f, indent=2)
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
