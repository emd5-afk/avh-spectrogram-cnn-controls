from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    auc,
)
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.datasets.manifest_dataset import AudioSegmentDataset
from avh_spectro.models.resnet_spectrogram import build_resnet18_spectrogram
from avh_spectro.models.small_cnn import build_small_mel_cnn

SUPPORTED_TASKS = [
    "avh_vs_control",
    "dataset_source",
    "hpsvq_binary",
    "hpsvq_3class",
    "hpsvq_regression",
]

TASK_DEFAULT_LABEL_COL = {
    "avh_vs_control": "label",
    "dataset_source": "dataset_source_label",
    "hpsvq_binary": "hpsvq_binary_label",
    "hpsvq_3class": "hpsvq_3class_label",
    "hpsvq_regression": "hpsvq_score",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a spectrogram CNN for AVH classification or HPSVQ severity scoring."
    )
    parser.add_argument("--config", required=True, help="Path to a training config YAML.")
    parser.add_argument(
        "--task",
        default="avh_vs_control",
        choices=SUPPORTED_TASKS,
        help=(
            "Training task. "
            "'avh_vs_control': binary AVH vs. control. "
            "'hpsvq_binary': Severe (>=26) vs. Non-Severe (<26). "
            "'hpsvq_3class': Mild / Moderate / Severe ordinal. "
            "'hpsvq_regression': predict continuous HPSVQ score. "
            "'dataset_source': dataset provenance classifier."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device string, e.g. cuda, cuda:0, cpu",
    )
    return parser.parse_args()


def _read_config(config_path: str) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_model(model_cfg: dict, task_name: str):
    name = model_cfg.get("name", "small_mel_cnn")
    task_mode = model_cfg.get("task", "classification")
    n_classes = int(model_cfg.get("n_classes", 2))
    if task_name == "hpsvq_binary" and task_mode == "classification":
        n_classes = 2

    if name == "small_mel_cnn":
        return build_small_mel_cnn(
            n_classes=n_classes,
            task=task_mode,
        )
    if name == "resnet18_spectrogram":
        return build_resnet18_spectrogram(
            n_classes=n_classes,
            pretrained=bool(model_cfg.get("pretrained", True)),
            task=task_mode,
        )
    raise ValueError(f"Unsupported model name: {name}")


def _pick_split_column(df) -> str:
    for col in ("split_name", "split"):
        if col in df.columns:
            return col
    raise ValueError("Manifest requires a split column named 'split_name' or 'split'")


def _subset_for_split(dataset: AudioSegmentDataset, split_col: str, split_name: str) -> Subset:
    idx = dataset.df.index[dataset.df[split_col] == split_name].tolist()
    return Subset(dataset, idx)


def _compute_classification_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    n_classes = logits.shape[1]
    y_pred = logits.argmax(axis=1)
    out = {
        "f1": float(f1_score(y_true, y_pred, average="binary" if n_classes == 2 else "macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }

    if n_classes == 2:
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, 1]
        out["sensitivity"] = float(((y_pred == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum()))
        out["specificity"] = float(((y_pred == 0) & (y_true == 0)).sum() / max(1, (y_true == 0).sum()))
        try:
            out["auroc"] = float(roc_auc_score(y_true, probs))
        except ValueError:
            out["auroc"] = math.nan
        precision, recall, _ = precision_recall_curve(y_true, probs)
        out["auprc"] = float(auc(recall, precision))
    return out


def _run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    ys = []
    preds = []

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(x)
            if logits.ndim == 1:
                logits = logits.unsqueeze(1)

            loss = criterion(logits, y)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            ys.append(y.detach().cpu())
            preds.append(logits.detach().cpu())

    y_true = torch.cat(ys).numpy()
    logits = torch.cat(preds).numpy()
    metrics = _compute_classification_metrics(y_true, logits)
    metrics["loss"] = running_loss / max(1, len(loader.dataset))
    return metrics


def _get_class_weights(dataset: Subset, n_classes: int, label_col: str) -> torch.Tensor:
    labels = dataset.dataset.df.iloc[dataset.indices][label_col].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=n_classes)
    inv = np.array([0.0 if c == 0 else 1.0 / c for c in counts], dtype=np.float32)
    if inv.sum() == 0:
        return torch.ones(n_classes, dtype=torch.float32)
    weights = inv / inv.sum() * n_classes
    return torch.from_numpy(weights)


def _collate_pad_batch(batch):
    xs, ys = zip(*batch)
    xs = [x.contiguous().clone() for x in xs]
    max_h = max(x.shape[-2] for x in xs)
    max_w = max(x.shape[-1] for x in xs)
    padded = []
    for x in xs:
        dh = max_h - x.shape[-2]
        dw = max_w - x.shape[-1]
        if dh > 0 or dw > 0:
            x = torch.nn.functional.pad(x, (0, dw, 0, dh))
        padded.append(x)
    x_out = torch.stack(padded, dim=0)
    y_out = torch.stack([y.contiguous().clone() for y in ys], dim=0)
    return x_out, y_out


def main() -> None:
    args = parse_args()
    cfg = _read_config(args.config)
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})

    manifest_csv = data_cfg.get("manifest_csv")
    if not manifest_csv:
        raise SystemExit("config missing data.manifest_csv")

    ds = AudioSegmentDataset(manifest_csv=manifest_csv, task=args.task)
    split_col = _pick_split_column(ds.df)

    train_ds = _subset_for_split(ds, split_col, "train")
    val_ds = _subset_for_split(ds, split_col, "val")
    test_ds = _subset_for_split(ds, split_col, "test")

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("manifest must include non-empty train and val splits")

    batch_size = int(train_cfg.get("batch_size", 32))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=_collate_pad_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=_collate_pad_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=_collate_pad_batch,
    )

    device = torch.device(args.device)
    model = _build_model(model_cfg, args.task).to(device)

    task_mode = model_cfg.get("task", "classification")
    if task_mode == "regression":
        raise SystemExit(
            "Regression training is not implemented in scripts/train_cnn.py yet. "
            "Use classification tasks such as hpsvq_binary for now."
        )

    label_col = data_cfg.get("label_col", TASK_DEFAULT_LABEL_COL.get(args.task, "hpsvq_binary_label"))
    use_class_weights = bool(train_cfg.get("use_class_weights", False))
    if use_class_weights and model_cfg.get("task", "classification") == "classification":
        n_classes = int(model_cfg.get("n_classes", 2))
        class_weights = _get_class_weights(train_ds, n_classes, label_col=label_col).to(device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    lr = float(train_cfg.get("learning_rate", 1e-4))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    max_epochs = int(train_cfg.get("max_epochs", 30))
    patience = int(train_cfg.get("early_stopping_patience", 8))

    exp_name = cfg.get("experiment_name", f"{args.task}_run")
    out_dir = Path("outputs") / "models" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"

    best_val = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        train_metrics = _run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_metrics = _run_epoch(model, val_loader, criterion, optimizer, device, is_train=False)

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_f1={val_metrics.get('f1', math.nan):.4f} "
            f"val_bal_acc={val_metrics.get('balanced_accuracy', math.nan):.4f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))

    test_metrics = (
        _run_epoch(model, test_loader, criterion, optimizer=None, device=device, is_train=False)
        if len(test_ds) > 0
        else {}
    )

    metrics_out = {
        "config": args.config,
        "task": args.task,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "history": history,
        "test": test_metrics,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_out, handle, indent=2)

    print(f"Saved best model to: {best_path}")
    print(f"Saved metrics to: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
