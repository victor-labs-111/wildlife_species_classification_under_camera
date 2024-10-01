"""Loading the WILDS iWildCam metadata and building the frozen subset."""
import numpy as np
import pandas as pd

from . import config as C

EVAL_SPLITS = ("val", "test", "id_val", "id_test")


def load_metadata(data_dir=C.DATA_DIR, check_with_wilds=True):
    meta = pd.read_csv(data_dir / "metadata.csv", index_col=0)
    cats = pd.read_csv(data_dir / "categories.csv")
    # categories.csv has y=99999 for categories that are not in the wilds
    # label space, so map names through category_id instead of y
    meta["name"] = meta.category_id.map(dict(zip(cats.category_id, cats.name)))
    meta = meta.rename(columns={"location_remapped": "camera"})
    if check_with_wilds:
        _check_against_wilds(meta, data_dir)
    return meta


def _check_against_wilds(meta, data_dir):
    """The official splits come from the wilds package; make sure the csv we
    read agrees with it row for row."""
    from wilds import get_dataset

    ds = get_dataset("iwildcam", root_dir=str(data_dir.parent), download=False)
    assert ds.version == "2.0", ds.version
    inv = {v: k for k, v in ds.split_dict.items()}
    split = np.array([inv[s] for s in ds.split_array])
    loc = ds.metadata_array[:, ds.metadata_fields.index("location")].numpy()
    assert (split == meta.split.values).all()
    assert (ds.y_array.numpy() == meta.y.values).all()
    assert (loc == meta.camera.values).all()


def pick_species(meta):
    tr = meta[(meta.split == "train") & ~meta.name.isin(C.NON_SPECIES)]
    g = tr.groupby(["y", "category_id", "name"]).agg(
        train_images=("image_id", "size"), train_cameras=("camera", "nunique")
    ).reset_index()
    keep = g[(g.train_images >= C.MIN_TRAIN_IMAGES) & (g.train_cameras >= C.MIN_TRAIN_CAMERAS)]
    keep = keep.sort_values("train_images", ascending=False).reset_index(drop=True)
    keep.insert(0, "label", np.arange(len(keep)))
    return keep


def _per_sequence(df, k, rng):
    df = df.iloc[rng.permutation(len(df))]
    return df[df.groupby("seq_id").cumcount() < k]


def _spread_over_cameras(df, cap, rng):
    """Take up to `cap` rows, cycling through cameras so one busy camera
    can't fill the quota."""
    if len(df) <= cap:
        return df
    df = df.iloc[rng.permutation(len(df))].copy()
    df["_r"] = df.groupby("camera").cumcount()
    df = df.sort_values(["_r", "camera"], kind="stable").head(cap)
    return df.drop(columns="_r")


def build_subset(meta, seed=C.SEED):
    rng = np.random.default_rng(seed)
    species = pick_species(meta)
    to_label = dict(zip(species.y, species.label))
    sp = meta[meta.y.isin(to_label)]

    parts = []
    tr = _per_sequence(sp[sp.split == "train"], C.TRAIN_PER_SEQUENCE, rng)
    for y in species.y:
        parts.append(_spread_over_cameras(tr[tr.y == y], C.TRAIN_CAP_PER_CLASS, rng))
    for s in EVAL_SPLITS:
        parts.append(_per_sequence(sp[sp.split == s], C.EVAL_PER_SEQUENCE, rng))
    out = pd.concat(parts)
    out["role"] = "species"
    out["label"] = out.y.map(to_label)

    # empty frames. familiar = id_val/id_test frames from cameras that are in
    # our training subset, unseen = test frames from the cameras in the
    # species test subset. (id splits have few empties at our cameras, so both
    # id splits are pooled)
    probes = []
    for splits, ref in ((("id_val", "id_test"), "train"), (("test",), "test")):
        cams = set(out[out.split == ref].camera)
        e = meta[meta.split.isin(splits) & (meta.name == "empty") & meta.camera.isin(cams)]
        e = _per_sequence(e, C.PROBES_PER_SEQUENCE, rng)
        probes.append(e.head(C.EMPTY_PROBES_PER_SIDE))
    probes = pd.concat(probes)
    probes["role"] = "empty_probe"
    probes["label"] = -1

    out = pd.concat([out, probes])
    # keep the manifest small: names live in species.csv, files are <image_id>.jpg
    cols = ["image_id", "split", "role", "camera", "seq_id", "label"]
    out = out[cols].sort_values(["role", "split", "label", "image_id"]).reset_index(drop=True)
    return out, species


def load_subset(path=C.SUBSET_CSV):
    return pd.read_csv(path)


def image_path(image_id, data_dir=C.DATA_DIR):
    return data_dir / "train" / f"{image_id}.jpg"
