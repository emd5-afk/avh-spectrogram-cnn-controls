"""
Summarize binary classification runs across seeds/experiments.

Prints a table with split counts, best-epoch val performance, and test
performance for each registered model.  Add new entries to BINARY_MODELS
as additional runs are completed.

Usage
-----
    python scripts/summarize_binary_runs.py
    python scripts/summarize_binary_runs.py --csv outputs/analysis/binary_run_summary.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Registry — add new binary model runs here
# ---------------------------------------------------------------------------
#   key        : short display label
#   model_dir  : path to the model directory (contains metrics.json)
#   manifest   : path to the manifest CSV (contains split_name column)
#                set to None if the manifest is unavailable
# All paths are relative to the repo root.

BINARY_MODELS: list[dict] = [
    {
        "label": "v1 (seed=42)",
        "model_dir": "outputs/models/hpsvq_binary_resnet18_v1",
        "manifest": "data/interim/manifests/hpsvq_manifest.csv",
    },
    {
        "label": "repeat seed=101",
        "model_dir": "outputs/models/hpsvq_binary_resnet18_repeat_seed101",
        "manifest": "outputs/analysis/hpsvq_binary_repeats/manifests/hpsvq_manifest_seed101.csv",
    },
    {
        "label": "repeat seed=102",
        "model_dir": "outputs/models/hpsvq_binary_resnet18_repeat_seed102",
        "manifest": "outputs/analysis/hpsvq_binary_repeats/manifests/hpsvq_manifest_seed102.csv",
    },
    {
        "label": "repeat seed=103",
        "model_dir": "outputs/models/hpsvq_binary_resnet18_repeat_seed103",
        "manifest": "outputs/analysis/hpsvq_binary_repeats/manifests/hpsvq_manifest_seed103.csv",
    },
    # -----------------------------------------------------------------------
    # Add future runs below, e.g.:
    # {
    #     "label": "repeat seed=104",
    #     "model_dir": "outputs/models/hpsvq_binary_resnet18_repeat_seed104",
    #     "manifest": "outputs/analysis/hpsvq_binary_repeats/manifests/hpsvq_manifest_seed104.csv",
    # },
    # -----------------------------------------------------------------------
]

METRICS = ["f1", "balanced_accuracy", "sensitivity", "specificity", "auroc", "auprc", "loss"]
METRIC_LABELS = {
    "f1": "F1",
    "balanced_accuracy": "Bal. Acc",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "loss": "Loss",
}


def load_metrics(model_dir: Path) -> dict | None:
    path = model_dir / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_split_counts(manifest_path: Path | None, repo_root: Path) -> dict:
    if manifest_path is None:
        return {"train": "—", "val": "—", "test": "—", "total": "—"}
    full = repo_root / manifest_path if not manifest_path.is_absolute() else manifest_path
    if not full.exists():
        return {"train": "—", "val": "—", "test": "—", "total": "—"}
    df = pd.read_csv(full)
    col = "split_name" if "split_name" in df.columns else "split"
    counts = df[col].value_counts().to_dict()
    return {
        "train": counts.get("train", 0),
        "val": counts.get("val", 0),
        "test": counts.get("test", 0),
        "total": len(df),
    }


def get_best_train_epoch(history: list[dict], best_epoch: int) -> dict:
    for entry in history:
        if entry["epoch"] == best_epoch:
            return entry["train"]
    # fallback: last epoch
    return history[-1]["train"]


def build_row(entry: dict, repo_root: Path) -> dict:
    label = entry["label"]
    model_dir = repo_root / entry["model_dir"]
    manifest = Path(entry["manifest"]) if entry.get("manifest") else None

    splits = load_split_counts(manifest, repo_root)
    data = load_metrics(model_dir)

    row: dict = {"Model": label}
    row["Train N"] = splits["train"]
    row["Val N"] = splits["val"]
    row["Test N"] = splits["test"]

    if data is None:
        row["Status"] = "no metrics.json"
        for pfx in ("Train@best", "Val@best", "Test"):
            for m in METRICS:
                row[f"{pfx} {METRIC_LABELS[m]}"] = "—"
        return row

    row["Status"] = "complete"
    row["Best Epoch"] = data.get("best_epoch", "—")

    best_epoch = data.get("best_epoch")
    history = data.get("history", [])

    # Best-epoch train metrics
    if best_epoch and history:
        train_at_best = get_best_train_epoch(history, best_epoch)
        for m in METRICS:
            row[f"Train@best {METRIC_LABELS[m]}"] = round(train_at_best.get(m, float("nan")), 4)
    else:
        for m in METRICS:
            row[f"Train@best {METRIC_LABELS[m]}"] = "—"

    # Best-epoch val metrics (from best_val_loss entry in history)
    val_at_best: dict = {}
    if best_epoch and history:
        for entry_h in history:
            if entry_h["epoch"] == best_epoch:
                val_at_best = entry_h["val"]
                break
    for m in METRICS:
        row[f"Val@best {METRIC_LABELS[m]}"] = round(val_at_best.get(m, float("nan")), 4) if val_at_best else "—"

    # Test metrics
    test = data.get("test", {})
    for m in METRICS:
        row[f"Test {METRIC_LABELS[m]}"] = round(test.get(m, float("nan")), 4) if test else "—"

    return row


def print_section(df: pd.DataFrame, columns: list[str], title: str) -> None:
    subset = df[["Model", "Status", "Best Epoch"] + [c for c in columns if c in df.columns]]
    print(f"\n{'='*80}")
    print(f"  {title}")
    print('='*80)
    print(subset.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize binary CNN runs.")
    parser.add_argument("--csv", default=None, help="Optional path to write full summary CSV.")
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repo root directory. Defaults to the parent of this script's directory.",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parents[1]

    rows = []
    for entry in BINARY_MODELS:
        rows.append(build_row(entry, repo_root))

    df = pd.DataFrame(rows)

    # ---- Split summary ----
    split_cols = ["Train N", "Val N", "Test N"]
    print(f"\n{'='*80}")
    print("  SPLIT SUMMARY")
    print('='*80)
    print(df[["Model", "Status"] + split_cols].to_string(index=False))

    # ---- Val performance at best epoch ----
    val_cols = [f"Val@best {METRIC_LABELS[m]}" for m in METRICS]
    print_section(df, val_cols, "VALIDATION PERFORMANCE (at best epoch)")

    # ---- Test performance ----
    test_cols = [f"Test {METRIC_LABELS[m]}" for m in METRICS]
    print_section(df, test_cols, "TEST PERFORMANCE")

    # ---- Train performance at best epoch ----
    train_cols = [f"Train@best {METRIC_LABELS[m]}" for m in METRICS]
    print_section(df, train_cols, "TRAINING PERFORMANCE (at best epoch, for reference)")

    # ---- Optional CSV export ----
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nFull summary written to: {out}")


if __name__ == "__main__":
    main()
