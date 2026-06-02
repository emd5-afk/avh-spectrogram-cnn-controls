from __future__ import annotations


def build_resnet18_spectrogram(n_classes: int = 2, pretrained: bool = True):
    try:
        import torch.nn as nn
        import torchvision.models as models
    except Exception as exc:  # pragma: no cover
        raise ImportError("torch and torchvision are required for ResNet18 model") from exc

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        1,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model
