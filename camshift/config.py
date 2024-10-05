"""Settings shared by the scripts. Everything here was fixed before any test
split was scored (see notes/log.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# wilds expects <root_dir>/iwildcam_v2.0/
WILDS_ROOT = Path(os.environ.get("WILDS_ROOT", ROOT / "data"))
DATA_DIR = WILDS_ROOT / "iwildcam_v2.0"
SUBSET_CSV = ROOT / "data" / "subset.csv"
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

FEAT_DIR = ROOT / "features"
IMG_SIZE = 224

# backbones (timm ports on the HF hub, revision pinned)
BACKBONES = {
    "resnet50": {
        "timm_name": "resnet50.tv2_in1k",
        "revision": "f2a8587ea6b4a3a1d84450bcc2561b07952daae2",
        "kwargs": {},
    },
}
