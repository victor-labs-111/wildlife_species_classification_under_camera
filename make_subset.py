"""make the subset we use for everything

python make_subset.py  -> data/subset.csv, data/species.csv, results/subset_summary.json

only uses labels + camera ids (no models)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/iwildcam_v2.0")
SEED = 0

MIN_TRAIN_IMAGES = 1000
MIN_TRAIN_CAMERAS = 5
NON_SPECIES = ("empty", "motorcycle")
TRAIN_CAP_PER_CLASS = 450
TRAIN_PER_SEQUENCE = 2
EVAL_PER_SEQUENCE = 3
EMPTY_PROBES_PER_SIDE = 600  # empty frames from familiar / unseen cameras
PROBES_PER_SEQUENCE = 2

EVAL_SPLITS = ("val", "test", "id_val", "id_test")


def load_metadata():
    meta = pd.read_csv(DATA_DIR / "metadata.csv", index_col=0)
    cats = pd.read_csv(DATA_DIR / "categories.csv")
    # y is 99999 for some categories in categories.csv, use category_id
    meta["name"] = meta.category_id.map(dict(zip(cats.category_id, cats.name)))
    meta = meta.rename(columns={"location_remapped": "camera"})
    check_against_wilds(meta)
    return meta


def check_against_wilds(meta):
    # official splits come from the wilds package, make sure the csv agrees
    from wilds import get_dataset

    ds = get_dataset("iwildcam", root_dir=str(DATA_DIR.parent), download=False)
    assert ds.version == "2.0", ds.version
    inv = {v: k for k, v in ds.split_dict.items()}
    split = np.array([inv[s] for s in ds.split_array])
    loc = ds.metadata_array[:, ds.metadata_fields.index("location")].numpy()
    assert (split == meta.split.values).all()
    assert (ds.y_array.numpy() == meta.y.values).all()
    assert (loc == meta.camera.values).all()


def pick_species(meta):
    tr = meta[(meta.split == "train") & ~meta.name.isin(NON_SPECIES)]
    g = tr.groupby(["y", "category_id", "name"]).agg(
        train_images=("image_id", "size"), train_cameras=("camera", "nunique")
    ).reset_index()
    keep = g[(g.train_images >= MIN_TRAIN_IMAGES) & (g.train_cameras >= MIN_TRAIN_CAMERAS)]
    keep = keep.sort_values("train_images", ascending=False).reset_index(drop=True)
    keep.insert(0, "label", np.arange(len(keep)))
    return keep


def per_sequence(df, k, rng):
    df = df.iloc[rng.permutation(len(df))]
    return df[df.groupby("seq_id").cumcount() < k]


def spread_over_cameras(df, cap, rng):
    # round robin over cameras so one busy camera doesnt fill the whole quota
    if len(df) <= cap:
        return df
    df = df.iloc[rng.permutation(len(df))].copy()
    df["_r"] = df.groupby("camera").cumcount()
    df = df.sort_values(["_r", "camera"], kind="stable").head(cap)
    return df.drop(columns="_r")


def build_subset(meta, seed=SEED):
    rng = np.random.default_rng(seed)
    species = pick_species(meta)
    to_label = dict(zip(species.y, species.label))
    sp = meta[meta.y.isin(to_label)]

    parts = []
    tr = per_sequence(sp[sp.split == "train"], TRAIN_PER_SEQUENCE, rng)
    for y in species.y:
        parts.append(spread_over_cameras(tr[tr.y == y], TRAIN_CAP_PER_CLASS, rng))
    for s in EVAL_SPLITS:
        parts.append(per_sequence(sp[sp.split == s], EVAL_PER_SEQUENCE, rng))
    out = pd.concat(parts)
    out["role"] = "species"
    out["label"] = out.y.map(to_label)

    # empty frames, kept separately: background only, no animal.
    # familiar = id_val/id_test frames from cameras that are in OUR training
    # subset (not just the official train split), unseen = test frames from
    # the cameras in the species test subset. id splits have few empties at
    # our cameras -> pool both and take 2 per burst
    probes = []
    for splits, ref in ((("id_val", "id_test"), "train"), (("test",), "test")):
        cams = set(out[out.split == ref].camera)
        e = meta[meta.split.isin(splits) & (meta.name == "empty") & meta.camera.isin(cams)]
        e = per_sequence(e, PROBES_PER_SEQUENCE, rng)
        probes.append(e.head(EMPTY_PROBES_PER_SIDE))
    probes = pd.concat(probes)
    probes["role"] = "empty_probe"
    probes["label"] = -1

    out = pd.concat([out, probes])
    cols = ["image_id", "filename", "split", "role", "camera", "seq_id", "datetime",
            "y", "category_id", "name", "label"]
    out = out[cols].sort_values(["role", "split", "label", "image_id"]).reset_index(drop=True)
    return out, species


def camera_audit(sub, meta):
    # overlap with the full official train split AND with the train images we use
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
    # print(sub.groupby(['split', 'role']).size())

    audit = camera_audit(sub, meta)
    # OOD splits must not have any training camera
    for k, v in audit.items():
        if k.startswith(("val/", "test/")):
            assert v["in_official_train"] == 0, k
    assert audit["val_test_shared"] == 0

    Path("data").mkdir(exist_ok=True)
    sub.to_csv("data/subset.csv", index=False)
    species.to_csv("data/species.csv", index=False)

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

    Path("results").mkdir(exist_ok=True)
    summary = {
        "n_species": len(species),
        "species_counts": counts.reset_index().to_dict(orient="records"),
        "empty_probes": pr.reset_index().to_dict(orient="records"),
        "camera_audit": audit,
        "rules": dict(MIN_TRAIN_IMAGES=MIN_TRAIN_IMAGES, MIN_TRAIN_CAMERAS=MIN_TRAIN_CAMERAS,
                      NON_SPECIES=NON_SPECIES, TRAIN_CAP_PER_CLASS=TRAIN_CAP_PER_CLASS,
                      TRAIN_PER_SEQUENCE=TRAIN_PER_SEQUENCE, EVAL_PER_SEQUENCE=EVAL_PER_SEQUENCE,
                      EMPTY_PROBES_PER_SIDE=EMPTY_PROBES_PER_SIDE,
                      PROBES_PER_SEQUENCE=PROBES_PER_SEQUENCE, SEED=SEED),
    }
    with open("results/subset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
