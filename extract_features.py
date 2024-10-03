"""Extract frozen features for the subset.

    python extract_features.py --backbone resnet50 --splits train val id_val

Output: features/<backbone>/<split>_<role>.npz  (image_id, X)
"""
import argparse
import time

import numpy as np
import torch

from camshift import config as C
from camshift.data import image_path, load_subset
from camshift.features import extract, load_backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(C.BACKBONES))
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model, tf, _ = load_backbone(args.backbone)
    out_dir = C.FEAT_DIR / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = load_subset()
    for split in args.splits:
        for role, d in sub[sub.split == split].groupby("role"):
            print(f"{args.backbone} {split} {role}: {len(d)} images")
            files = [str(image_path(i)) for i in d.image_id]  # wilds keeps all splits in train/
            t0 = time.time()
            X = extract(model, tf, files)
            np.savez(out_dir / f"{split}_{role}.npz", image_id=d.image_id.values.astype(str), X=X.astype(np.float32))
            print(f"  done in {time.time() - t0:.0f}s, shape {X.shape}")


if __name__ == "__main__":
    main()
