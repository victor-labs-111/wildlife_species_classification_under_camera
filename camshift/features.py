"""Frozen-backbone feature extraction (CPU)."""
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as T
from huggingface_hub import hf_hub_download
from PIL import Image

from . import config as C


def load_backbone(name):
    spec = C.BACKBONES[name]
    # pin the exact checkpoint file instead of letting timm pick "latest"
    path = hf_hub_download("timm/" + spec["timm_name"], "model.safetensors", revision=spec["revision"])
    model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0,
                              pretrained_cfg_overlay={"file": path}, **spec["kwargs"])
    model.eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    # whole frame squashed to a square: animals are often near the edges,
    # a centre crop would cut them off
    tf = T.Compose([
        T.Resize((C.IMG_SIZE, C.IMG_SIZE), antialias=True),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])
    return model, tf, path


def load_image(path):
    im = Image.open(path)
    # images are stored at height 448; decode at half size, we only need 224
    im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))
    return im.convert("RGB")


@torch.inference_mode()
def extract(model, tf, files, batch_size=32, chunk_dir=None, chunk_size=1024, log=print):
    """Returns an (n, d) float32 array. If chunk_dir is given, finished chunks
    are saved there and skipped on a rerun."""
    chunks = []
    for start in range(0, len(files), chunk_size):
        cpath = Path(chunk_dir) / f"chunk_{start:06d}.npy" if chunk_dir else None
        if cpath is not None and cpath.exists():
            chunks.append(np.load(cpath))
            continue
        part = files[start:start + chunk_size]
        out = []
        for i in range(0, len(part), batch_size):
            x = torch.stack([tf(load_image(f)) for f in part[i:i + batch_size]])
            out.append(model(x).float().numpy())
        arr = np.concatenate(out)
        if cpath is not None:
            np.save(cpath, arr)
        chunks.append(arr)
        log(f"  {min(start + chunk_size, len(files))}/{len(files)}")
    return np.concatenate(chunks)


def load_features(backbone, split, role="species"):
    d = np.load(C.FEAT_DIR / backbone / f"{split}_{role}.npz", allow_pickle=False)
    return d["image_id"], d["X"]
