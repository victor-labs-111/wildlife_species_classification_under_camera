"""Frozen-backbone feature extraction (CPU)."""
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from . import config as C


def load_backbone(name):
    spec = C.BACKBONES[name]
    # model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0)
    # ^ downloads whatever is latest on the hub, pin the file instead
    path = hf_hub_download("timm/" + spec["timm_name"], "model.safetensors", revision=spec["revision"])
    model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0,
                              pretrained_cfg_overlay={"file": path}, **spec["kwargs"])
    model.eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    return model, tf, path


@torch.inference_mode()
def extract(model, tf, files, batch_size=32, log=print):
    out = []
    for i in range(0, len(files), batch_size):
        x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + batch_size]])
        out.append(model(x).float().numpy())
        if i % 1024 == 0:
            log(f"  {i}/{len(files)}")
    return np.concatenate(out)
