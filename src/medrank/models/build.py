"""The three candidate models.

resnet18_scratch  ResNet-18, random init, 1 input channel, 1 output logit.
resnet50_ft       ResNet-50 from ImageNet (IMAGENET1K_V2), all layers trained.
resnet50_frozen   ResNet-50 from ImageNet, no head: the feature extractor of
                  the linear probe (the probe itself is sklearn, linear_probe.py).

Every model takes (B, 1, H, W) in [0, 1]; the wrapper repeats channels and
normalises, so the dataset is shared."""

import torch
from torch import nn
from torchvision import models as tvm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NAMES = ("linear_probe", "resnet18_scratch", "resnet50_ft")


class Wrapped(nn.Module):
    def __init__(self, net, channels, mean, std):
        super().__init__()
        self.net, self.channels = net, channels
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def prep(self, x):
        if self.channels == 3:
            x = x.expand(-1, 3, -1, -1)
        return (x - self.mean) / self.std

    def features(self, x):
        """Penultimate layer (after global average pooling)."""
        n = self.net
        x = self.prep(x)
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return torch.flatten(n.avgpool(x), 1)

    def forward(self, x):
        return self.net.fc(self.features(x)).squeeze(1)


def build(name):
    if name == "resnet18_scratch":
        net = tvm.resnet18(weights=None, num_classes=1)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return Wrapped(net, 1, (0.5,), (0.25,))
    if name in ("resnet50_ft", "resnet50_frozen"):
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        if name == "resnet50_ft":
            net.fc = nn.Linear(net.fc.in_features, 1)
        else:
            net.fc = nn.Identity()
            for p in net.parameters():
                p.requires_grad_(False)
        return Wrapped(net, 3, IMAGENET_MEAN, IMAGENET_STD)
    raise ValueError(f"unknown model {name!r}")


def param_groups(model, name, lr, head_lr_mult=1.0):
    """Fine-tuned ResNet-50: the new head learns `head_lr_mult` times faster."""
    if name == "resnet50_ft" and head_lr_mult != 1.0:
        head = list(model.net.fc.parameters())
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        return [{"params": body, "lr": lr}, {"params": head, "lr": lr * head_lr_mult}]
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
