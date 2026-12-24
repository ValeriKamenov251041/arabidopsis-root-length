"""The segmentation model: a U-Net with a pretrained ResNet encoder, one grey channel in, four masks out.

Output channels:
- root: every root, main and lateral;
- main_root: the primary root only, which the tracing follows, so a long lateral root is not taken for it;
- shoot: seed, hypocotyl, leaves and petioles;
- start: a small disc where each primary root begins. It is separate for every seedling even when the leaves
  of neighbours touch, so it tells the tracing where each seedling is.
"""

from pathlib import Path

import torch
from torch import nn

CLASSES = ("root", "main_root", "shoot", "start")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "root_shoot_unet.pt"


class RootShootUNet(nn.Module):
    """U-Net from segmentation_models_pytorch on grey images in [0, 1]; height and width divisible by 32.

    The grey input is normalised with the ImageNet mean and standard deviation (averaged over the colour
    channels). With in_channels=1 the library sums the encoder's first-layer RGB weights.
    """

    MEAN, STD = 0.449, 0.226

    def __init__(self, encoder="resnet18", encoder_weights=None):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.net = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=1,
                            classes=len(CLASSES))

    def forward(self, x):
        return self.net((x - self.MEAN) / self.STD)


def save_model(model, path, config, **info):
    """Save the weights as float16 (half the file size; inference runs in float32 again) with the config."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": config, "classes": CLASSES, **info}, path)


def load_model(path=DEFAULT_MODEL, device="cpu"):
    """The model and the checkpoint's other entries (config, training info)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RootShootUNet(**checkpoint["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["state_dict"].items()})
    info = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    return model.to(device).eval(), info
