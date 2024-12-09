# Camera-trap species under camera shift (iWildCam-WILDS)

Species classification on camera-trap images, tested on **cameras seen in training** (ID) and **cameras never seen** (OOD), plus two follow-up questions:

1. does the model lean on the background (i.e. recognise the camera rather than the animal)?
2. if people can review a fixed 20% of images, does sending them the least confident predictions cut the error?

CPU only: frozen pretrained backbone + logistic-regression probe on a fixed subset of iWildCam v2.0.

## Results

Frozen on OOD val before test was touched (`results/frozen.json`): **DINOv2 ViT-S/14** features, logistic regression C=0.001 with balanced class weights, review threshold **0.193** (accepts 80% of val).

| | familiar cameras (`id_test`) | unseen cameras (`test`) |
| --- | --- | --- |
| images / cameras / species | 1,943 / 68 / 22 | 9,789 / 32 / 22 |
| macro-F1 (all images) | **0.655** [0.586, 0.685] | **0.621** [0.573, 0.677] |
| accuracy | 0.744 [0.691, 0.795] | 0.728 [0.647, 0.800] |
| majority-class macro-F1 | 0.009 | 0.013 |
| coverage at frozen threshold | 0.915 [0.883, 0.943] | 0.937 [0.891, 0.972] |
| selective risk at frozen threshold | 0.203 [0.161, 0.250] | 0.238 [0.182, 0.302] |
| error left after review (reviewers assumed right) | 0.185 | 0.223 |
| same number of reviews picked at random | 0.234 | 0.255 |
| *budget kept exact: bottom 20% of this batch reviewed* | *cov 0.800, risk 0.120* | *cov 0.800, risk 0.147* |

95% intervals in brackets resample **cameras** (1000 draws), not images: test has only 32 cameras and one of them (288) has 27% of the images. Macro-F1 averages over the species present in the evaluated set, as in WILDS. Per class: `results/per_class.csv`, per camera: `results/per_camera.csv`, curves: `results/risk_coverage.png`.

**Familiar vs unseen.** The OOD drop on this subset is small (macro-F1 0.655 -> 0.621, intervals overlap), much smaller than the val split suggested (OOD val macro-F1 0.575, id_val 0.664). The OOD splits differ a lot from each other; per-camera accuracy on test ranges from 0 to 1 (median 0.83).

**Review policy.** Ranking by confidence works: at every coverage up to 99.9%, accepted predictions are more accurate than average (risk-coverage curves), and confidence-based review leaves less error than random review of the same size. But the *threshold* frozen on val did not hold the *budget*: it accepted 91-94% of test images instead of 80%, because val was harder than test and confidences shifted. So only 6-9% of images went to people, and the accepted error was 20-24%. Ranking each batch and reviewing exactly its bottom 20% (no labels needed) would have given 12-15% risk. A threshold chosen on other cameras is not a budget. One global threshold also does not protect single cameras: at camera 101 more than half of the accepted predictions are wrong.

**Background.** Several signs that the model uses where the picture was taken (`results/background.json`):

* the frozen features identify the camera: 61% accuracy over 77 training cameras (largest camera 4%), with folds grouped by burst
* "the most common training species at this camera", without looking at the image, gets 36% accuracy / 0.25 macro-F1 on familiar cameras
* 22% of errors on familiar cameras predict that camera's most common training species, vs 6% when cameras are shuffled
* empty frames (no animal): 85% (familiar) and 87% (unseen) pass the review threshold as some species. On unseen cameras the species named for an empty frame is the class most often predicted for animals at that camera 58% of the time (shuffled: 21%)

The most *confident* mistakes are a different story (`notes/error_review.md`): mostly two species in one frame with one label, a frame without the labelled animal, tiny animals at night, or ocelot vs jaguar.

## Data and subset

iWildCam2020-WILDS v2.0, see `data/README.md` (hash, licence, rules). The subset (`data/subset.csv`) was fixed from training labels only, before anything was scored:

| split | images | bursts | species | cameras |
| --- | --- | --- | --- | --- |
| train | 9,429 | 5,910 | 22 | 121 |
| val (OOD) | 3,889 | 1,311 | 21 | 19 |
| id_val | 1,490 | 508 | 22 | 74 |
| id_test | 1,943 | 659 | 22 | 68 |
| test (OOD) | 9,789 | 3,341 | 22 | 32 |

plus 875 empty frames as background probes (320 at training cameras from id_val/id_test, 555 at test cameras). `make_subset.py` asserts that val and test share no camera with the official train split or with each other.

## Method

* features: `timm` ports on the Hugging Face hub, revisions pinned in `camshift/config.py` - `resnet50.tv2_in1k` (torchvision's ImageNet V2 weights) and `vit_small_patch14_dinov2.lvd142m`. Whole frame resized to 224x224 (no crop: animals are often at the edge).
* probe: standardise + multinomial logistic regression. Grid: backbone x C in 1e-4..1 x class weight, picked by OOD val macro-F1 (`results/val_selection.csv`). Selection by id_val would have picked a weaker regularisation (C=0.03).
* review: confidence = max softmax probability. coverage = accepted / all; selective risk = wrong among accepted / accepted, undefined (None) when nothing is accepted.
* test features were extracted only for the chosen backbone, after `frozen.json` was written.

## Running

```
python -m venv .venv && . .venv/bin/activate      # python 3.11.9
pip install -r requirements.txt
# data/iwildcam_v2.0/ must hold the extracted archive (see data/README.md)
python make_subset.py
python extract_features.py --backbone resnet50 --splits train val id_val
python extract_features.py --backbone dinov2_vits14 --splits train val id_val
python select_on_val.py
python extract_features.py --backbone dinov2_vits14 --splits id_test test
python evaluate.py
python background_checks.py
python error_sheet.py
pytest
```

Feature extraction runs at ~13-16 images/s on 2 CPU cores, about 35 minutes per backbone for all splits. `OUTDATED_IGNORE=1` silences the version check that `wilds` tries on import.

## Limitations

* a subset (22 species, <=3 frames per burst), not the full WILDS benchmark, so the numbers are not comparable to the leaderboard
* frozen features + linear probe only, no fine-tuning (CPU)
* 224px input: small or distant animals get very small
* one confidence score (max softmax), no calibration step
* camera-level intervals with 32 test cameras are wide, and one camera dominates
* labels are per image but some frames show two species or none of the labelled one
