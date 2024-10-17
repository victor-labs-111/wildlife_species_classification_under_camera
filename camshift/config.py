"""Settings shared by the scripts. Everything here was fixed before any test
split was scored (see notes/log.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# wilds expects <root_dir>/iwildcam_v2.0/
WILDS_ROOT = Path(os.environ.get("WILDS_ROOT", ROOT / "data"))
DATA_DIR = WILDS_ROOT / "iwildcam_v2.0"
SUBSET_CSV = ROOT / "data" / "subset.csv"
FEAT_DIR = ROOT / "features"
RESULTS = ROOT / "results"

SEED = 0

# subset definition (decided from train labels only)
MIN_TRAIN_IMAGES = 1000
MIN_TRAIN_CAMERAS = 5
NON_SPECIES = ("empty", "motorcycle")
TRAIN_CAP_PER_CLASS = 450
TRAIN_PER_SEQUENCE = 2
EVAL_PER_SEQUENCE = 3
EMPTY_PROBES_PER_SIDE = 600  # empty frames from familiar / unseen cameras
PROBES_PER_SEQUENCE = 2

# backbones (timm ports on the HF hub, revisions pinned)
BACKBONES = {
    "resnet50": {
        "timm_name": "resnet50.tv2_in1k",
        "revision": "f2a8587ea6b4a3a1d84450bcc2561b07952daae2",
        "kwargs": {},
    },
    "dinov2_vits14": {
        "timm_name": "vit_small_patch14_dinov2.lvd142m",
        "revision": "4476dc0c66daca2ef4a40d2625b4a7063f02b685",
        "kwargs": {"img_size": 224},
    },
}
IMG_SIZE = 224

# linear probe grid (picked on OOD val)
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
CLASS_WEIGHT = (None, "balanced")

# review policy: people can look at 20% of images, so accept the
# 80% the model is most sure about. threshold is frozen on OOD val.
REVIEW_BUDGET = 0.20
