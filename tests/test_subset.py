"""Checks on the frozen subset manifest (data/subset.csv is in the repo, so
these run without the images)."""
import pandas as pd
import pytest

from camshift import config as C

sub = pd.read_csv(C.SUBSET_CSV)
species = pd.read_csv(C.SUBSET_CSV.parent / "species.csv")
sp = sub[sub.role == "species"]
train_cams = set(sp[sp.split == "train"].camera)


def test_no_duplicate_images():
    assert sub.image_id.is_unique


@pytest.mark.parametrize("split", ["val", "test"])
def test_ood_cameras_not_in_train(split):
    assert not set(sub[sub.split == split].camera) & train_cams


def test_val_and_test_cameras_disjoint():
    assert not set(sp[sp.split == "val"].camera) & set(sp[sp.split == "test"].camera)


def test_id_cameras_are_familiar():
    for s in ("id_val", "id_test"):
        cams = set(sp[sp.split == s].camera)
        assert len(cams & train_cams) / len(cams) > 0.95


def test_familiar_empty_probes_come_from_training_cameras():
    e = sub[(sub.role == "empty_probe") & sub.split.isin(["id_val", "id_test"])]
    assert len(e) > 0 and e.camera.isin(train_cams).all()


def test_labels_match_species_table():
    assert set(sp.label) == set(species.label)
    assert (sub[sub.role == "empty_probe"].label == -1).all()
    assert not species.name.isin(C.NON_SPECIES).any()


def test_species_rule():
    assert (species.train_images >= C.MIN_TRAIN_IMAGES).all()
    assert (species.train_cameras >= C.MIN_TRAIN_CAMERAS).all()


def test_caps():
    assert sp[sp.split == "train"].label.value_counts().max() <= C.TRAIN_CAP_PER_CLASS
    assert sp[sp.split == "train"].seq_id.value_counts().max() <= C.TRAIN_PER_SEQUENCE
    assert sp[sp.split != "train"].seq_id.value_counts().max() <= C.EVAL_PER_SEQUENCE
    assert sub[sub.role == "empty_probe"].seq_id.value_counts().max() <= C.PROBES_PER_SEQUENCE
