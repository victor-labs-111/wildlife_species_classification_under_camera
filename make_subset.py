"""Freeze the image subset used everywhere else.

    python make_subset.py

Writes data/subset.csv, data/species.csv and results/subset_summary.json.
Only labels and camera ids are used here, no model outputs.
"""
import json

from camshift import config as C
from camshift.data import EVAL_SPLITS, build_subset, load_metadata


def camera_audit(sub, meta):
    """Camera overlap of each split with the full official train split and
    with the train images we actually use."""
    full_train = set(meta[meta.split == "train"].camera)
    our_train = set(sub[sub.split == "train"].camera)
    audit = {}
    for (s, role), d in sub[sub.split != "train"].groupby(["split", "role"]):
        cams = set(d.camera)
        audit[f"{s}/{role}"] = {"cameras": len(cams),
                                "in_official_train": len(cams & full_train),
                                "in_our_train": len(cams & our_train)}
    sp = sub[sub.role == "species"]
    audit["val_test_shared"] = len(set(sp[sp.split == "val"].camera) & set(sp[sp.split == "test"].camera))
    return audit


def main():
    meta = load_metadata()
    sub, species = build_subset(meta)

    audit = camera_audit(sub, meta)
    # OOD splits must not contain any training camera
    for k, v in audit.items():
        if k.startswith(("val/", "test/")):
            assert v["in_official_train"] == 0, k
    assert audit["val_test_shared"] == 0

    C.SUBSET_CSV.parent.mkdir(exist_ok=True)
    sub.to_csv(C.SUBSET_CSV, index=False)
    species.to_csv(C.SUBSET_CSV.parent / "species.csv", index=False)

    sp = sub[sub.role == "species"]
    counts = sp.groupby("split").agg(images=("image_id", "size"), sequences=("seq_id", "nunique"),
                                     classes=("label", "nunique"), cameras=("camera", "nunique"))
    pr = sub[sub.role == "empty_probe"].groupby("split").agg(images=("image_id", "size"),
                                                             cameras=("camera", "nunique"))
    print(f"{len(species)} species")
    print(counts.to_string())
    print("empty probes:\n" + pr.to_string())
    print("camera audit:")
    for k, v in audit.items():
        print(f"  {k}: {v}")

    C.RESULTS.mkdir(exist_ok=True)
    summary = {
        "n_species": len(species),
        "species_counts": counts.reset_index().to_dict(orient="records"),
        "empty_probes": pr.reset_index().to_dict(orient="records"),
        "camera_audit": audit,
        "rules": {k: getattr(C, k) for k in ["MIN_TRAIN_IMAGES", "MIN_TRAIN_CAMERAS", "NON_SPECIES",
                                             "TRAIN_CAP_PER_CLASS", "TRAIN_PER_SEQUENCE",
                                             "EVAL_PER_SEQUENCE", "EMPTY_PROBES_PER_SIDE",
                                             "PROBES_PER_SEQUENCE", "SEED"]},
    }
    with open(C.RESULTS / "subset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
