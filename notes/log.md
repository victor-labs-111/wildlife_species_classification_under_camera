# working log

**2024-09-11** iWildCam v2.0 from the WILDS CodaLab bundle, sha256 written down. wilds 2.0.0 loads it with download=False. val/test cameras are disjoint from train; id_val/id_test reuse train cameras on other dates.

**2024-09-14** 181 non-empty classes in train, very long tail. 23 have >=1000 training images, all of those from >=5 cameras. one of them is `motorcycle` -> drop with `empty`. 22 species.
