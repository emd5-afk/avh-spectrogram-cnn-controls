from __future__ import annotations


def build_resnet18_spectrogram(
    n_classes: int = 2,
    pretrained: bool = True,
    task: str = "classification",
):
    """Build a ResNet-18 adapted for single-channel mel-spectrograms.

    Parameters
    ----------
    n_classes:
        Number of output classes for classification tasks.
        Ignored when *task* is ``"regression"`` (output is always a single scalar).
    pretrained:
        When ``True``, initialise weights from ImageNet (via torchvision).
    task:
        ``"classification"`` (default) returns logits of shape ``(batch, n_classes)``.
        ``"regression"`` returns a single unbounded scalar of shape ``(batch, 1)``
        suitable for MSE / Huber loss against a continuous target (e.g. HPSVQ score).
    """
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
        padding=3,
        bias=False,
    )

    # Keep residual block convolutions at the standard ResNet setting.
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block in layer:
            block.conv1.padding = (1, 1)
            block.conv2.padding = (1, 1)

    out_features = 1 if task == "regression" else int(n_classes)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return model
