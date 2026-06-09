from __future__ import annotations


def build_small_mel_cnn(n_classes: int = 2, task: str = "classification"):
    """Build a lightweight mel-spectrogram CNN.

    Parameters
    ----------
    n_classes:
        Number of output classes for classification tasks.
        Ignored when *task* is ``"regression"`` (output is always a single scalar).
    task:
        ``"classification"`` (default) returns logits of shape ``(batch, n_classes)``.
        ``"regression"`` returns a single unbounded scalar of shape ``(batch, 1)``
        suitable for MSE / Huber loss against a continuous target (e.g. HPSVQ score).
    """
    try:
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover
        raise ImportError("torch is required for build_small_mel_cnn") from exc

    out_features = 1 if task == "regression" else n_classes

    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(64, out_features),
    )
