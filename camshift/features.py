"""Frozen-backbone feature extraction (CPU)."""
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
    # timm's eval transform centre-crops, which cuts off animals near the
    # edge of the frame. squash the whole frame to a square instead
    # tf = timm.data.create_transform(**cfg)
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
def extract(model, tf, files, batch_size=32, log=print):
    out = []
    for i in range(0, len(files), batch_size):
        x = torch.stack([tf(load_image(f)) for f in files[i:i + batch_size]])
        out.append(model(x).float().numpy())
        if i % 1024 == 0:
            log(f"  {i}/{len(files)}")
    return np.concatenate(out)
