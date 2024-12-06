# Data

**iWildCam2020-WILDS, v2.0** (Koh et al., *WILDS: A Benchmark of in-the-Wild Distribution Shifts*, ICML 2021; Beery et al., *The iWildCam 2021 Competition Dataset*).

| | |
| --- | --- |
| archive | `iwildcam_v2.0.tar.gz`, 11,957,415,473 bytes |
| sha256 | `05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2` |
| official source | WILDS CodaLab bundle `0x6313da2b204647e79a14b468131fcd64` (bundle created 2021-03-07) |
| licence | Community Data License Agreement – Permissive 1.0 (as declared in `wilds/datasets/iwildcam_dataset.py`) |
| release notes | `RELEASE_v2.0.txt` inside the archive (v2.0 dated Feb 26, 2021) |

The images are not in this repo. Put (or symlink) the extracted folder at `data/iwildcam_v2.0/`, so that `data/iwildcam_v2.0/metadata.csv` exists, or set `WILDS_ROOT` to the folder that contains `iwildcam_v2.0/`. `wilds.get_dataset("iwildcam", root_dir=..., download=False)` has to load it: `make_subset.py` checks the csv against the package row by row.

Expected sha256 of the files the code reads:

```
1886a57eddee108aeaabc9d4b79562374baee1b79d37dd782aa1a26a6d4706b6  metadata.csv
dac9b0a52eb57a0ec6a4bcba9abaf0d662d7e28cf6404c6e40106ef8085fcfa5  categories.csv
635c4d65c925d01df4dd28910649d739ea645883c08fa53b544b7e92ea3c8dce  RELEASE_v2.0.txt
```

## What is used

* `subset.csv` - the frozen subset (27,415 images), one row per image: `image_id, split, role, camera, seq_id, label`. Image file = `train/<image_id>.jpg` (WILDS keeps every split in `train/`). `role` is `species` or `empty_probe`; `label` is -1 for empty probes.
* `species.csv` - the 22 species and their labels.

Rules (all in `camshift/config.py`, decided from training labels only):

* species with >= 1000 training images from >= 5 training cameras; `empty` and `motorcycle` are not species and are left out
* train: at most 2 images per burst sequence, at most 450 images per species, spread across cameras
* val / test / id_val / id_test: every image of those species, at most 3 per burst sequence
* empty probes: up to 2 frames per sequence; "familiar" from id_val + id_test at cameras that are in our training subset, "unseen" from test at the cameras of the species test subset
