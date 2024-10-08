"""Extract frozen features for the subset.

    python extract_features.py --backbone resnet50 --splits train val id_val

Output: features/<backbone>/<split>_<role>.npz  (image_id, X)
"""
import argparse
import json
import shutil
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
    torch.manual_seed(C.SEED)
    model, tf, wpath = load_backbone(args.backbone)
    out_dir = C.FEAT_DIR / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = load_subset()
    for split in args.splits:
        for role, d in sub[sub.split == split].groupby("role"):
            target = out_dir / f"{split}_{role}.npz"
            if target.exists():
                print("have", target)
                continue
            print(f"{args.backbone} {split} {role}: {len(d)} images")
            files = [str(image_path(i)) for i in d.image_id]  # wilds keeps all splits in train/
            tmp = out_dir / f"_tmp_{split}_{role}"
            tmp.mkdir(exist_ok=True)
            t0 = time.time()
            X = extract(model, tf, files, chunk_dir=tmp)
            np.savez(target, image_id=d.image_id.values.astype(str), X=X.astype(np.float32))
            shutil.rmtree(tmp)
            print(f"  done in {time.time() - t0:.0f}s, shape {X.shape}")

    info = {"backbone": args.backbone, **C.BACKBONES[args.backbone],
            "weights_file": wpath.split("/")[-1], "img_size": C.IMG_SIZE,
            "torch": torch.__version__}
    with open(out_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
