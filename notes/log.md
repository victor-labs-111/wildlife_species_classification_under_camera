# working log

**2024-09-11** iWildCam v2.0 from the WILDS CodaLab bundle, sha256 written down. wilds 2.0.0 loads it with download=False. val/test cameras are disjoint from train; id_val/id_test reuse train cameras on other dates.

**2024-09-14** 181 non-empty classes in train, very long tail. 23 have >=1000 training images, all of those from >=5 cameras. one of them is `motorcycle` -> drop with `empty`. 22 species.

**2024-09-17** subset rules (from train labels only, nothing on test):
- species >= 1000 train images and >= 5 cameras
- train: <=2 frames per burst, <=450 per species, round robin over cameras
- eval: every image of those species, <=3 frames per burst (bursts are near duplicates)
- empty frames kept separately as background-only probes

**2024-09-24** the first probe set used id_test empties from any camera; only ~13% came from cameras that are actually in our training subset, so they don't test "familiar background". now: id_val+id_test empties at our training cameras (2/burst), test empties at the test cameras.

**2024-10-03** features: CPU only, so frozen backbone + linear probe. resnet50 (torchvision v2 weights, timm port) and dinov2 vit-s/14, both pinned to hub revisions from before this term. 224px, whole frame squashed (no centre crop).

**2024-10-15** selection on OOD val only (WILDS recommendation), id_val only reported. first grid C in 0.01..1: best was C=0.01, the edge of the grid.

**2024-10-17** grid down to 1e-4: optimum C=0.001, class_weight balanced, dinov2. val macro-F1 0.575 (resnet50 best 0.544). stronger regularisation helps OOD val and hurts id_val, which is interesting by itself.
review budget: 20% of images -> accept the 80% most confident. threshold frozen on val: 0.1934.
**frozen** (results/frozen.json). test features extracted only after this, only for dinov2.

**2024-10-24** test once. macro-F1 0.655 ID / 0.621 OOD. surprise: the val threshold accepts 91% / 94% on test instead of 80%. val is a much harder split (acc 0.61) than test (0.73), so confidences are higher on test and the budget isn't used. a threshold is not a budget once the cameras change.

**2024-10-29** CIs by resampling cameras (camera 288 is 27% of test). per camera selective risk goes up to 0.55 (cam 101).

**2024-11-07** background: camera id can be read off the frozen features (61% over 77 cameras, majority 4%). "most common species at this camera" alone gets 36% on familiar cameras. 22% of id_test errors are the camera's usual species vs 6% under shuffled cameras.

**2024-11-12** empty frames: 85-87% pass the threshold. unseen cameras: empty-frame prediction = camera's top predicted class 58% vs 21% null.

**2024-11-19** error review -> notes/error_review.md. confident mistakes are mostly label issues (two species in frame) and tiny / similar animals.
