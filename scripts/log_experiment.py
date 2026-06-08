"""CLI for interacting with the AVH spectrogram CNN lab notebook.

Sub-commands
------------
start       Start a new experiment and print its experiment_id.
finish      Mark an experiment as completed or failed.
results     Record metric results for an experiment.
note        Add a free-text notebook entry (observation, failure, etc.).
summary     Print a human-readable summary of all experiments.

Examples
--------
::

    # Start a new experiment
    python scripts/log_experiment.py start \\
        --name baseline_cnn_v1 \\
        --model small_mel_cnn \\
        --task avh_vs_control \\
        --config configs/train_baseline_cnn.yaml \\
        --lr 0.0003 --batch-size 32 --epochs 50

    # Record validation metrics after epoch 12
    python scripts/log_experiment.py results <experiment_id> \\
        --split val --epoch 12 --auroc 0.82 --f1 0.74

    # Add a failure note
    python scripts/log_experiment.py note \\
        --experiment-id <experiment_id> \\
        --type failure \\
        "Loss diverged when lr=0.001 without warmup."

    # Mark the run as done
    python scripts/log_experiment.py finish <experiment_id>

    # Print summary
    python scripts/log_experiment.py summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from avh_spectro.lab_notebook import LabNotebook

_DEFAULT_DB = "outputs/lab_notebook.db"


def _get_nb(args: argparse.Namespace) -> LabNotebook:
    return LabNotebook(args.db)


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_start(args: argparse.Namespace) -> None:
    nb = _get_nb(args)
    exp_id = nb.start_experiment(
        experiment_name=args.name,
        model_name=args.model,
        task_name=args.task or "",
        config_path=args.config,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        notes=args.notes,
    )
    print(exp_id)


def cmd_finish(args: argparse.Namespace) -> None:
    nb = _get_nb(args)
    nb.finish_experiment(args.experiment_id, status=args.status, notes=args.notes)
    print(f"Experiment {args.experiment_id} marked as {args.status}.")


def cmd_results(args: argparse.Namespace) -> None:
    nb = _get_nb(args)
    result_id = nb.record_results(
        experiment_id=args.experiment_id,
        split_name=args.split,
        epoch=args.epoch,
        auroc=args.auroc,
        auprc=args.auprc,
        f1=args.f1,
        balanced_accuracy=args.balanced_accuracy,
        sensitivity=args.sensitivity,
        specificity=args.specificity,
        loss=args.loss,
    )
    print(f"Result recorded: {result_id}")


def cmd_note(args: argparse.Namespace) -> None:
    nb = _get_nb(args)
    entry_id = nb.add_entry(
        summary=args.summary,
        entry_type=args.type,
        experiment_id=args.experiment_id,
        details=args.details,
    )
    print(f"Entry recorded: {entry_id}")


def cmd_summary(args: argparse.Namespace) -> None:
    nb = _get_nb(args)
    print(nb.summary())


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interact with the AVH spectrogram CNN lab notebook."
    )
    parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help=f"Path to the SQLite notebook database (default: {_DEFAULT_DB}).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- start ---
    p_start = sub.add_parser("start", help="Start a new experiment.")
    p_start.add_argument("--name", required=True, help="Experiment name.")
    p_start.add_argument("--model", required=True, help="Model name (e.g. small_mel_cnn).")
    p_start.add_argument("--task", default="", help="Task name (e.g. avh_vs_control).")
    p_start.add_argument("--config", default=None, help="Path to training config YAML.")
    p_start.add_argument("--lr", type=float, default=None, help="Learning rate.")
    p_start.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    p_start.add_argument("--epochs", type=int, default=None, help="Max epochs.")
    p_start.add_argument("--weight-decay", type=float, default=None, help="Weight decay.")
    p_start.add_argument("--dropout", type=float, default=None, help="Dropout rate.")
    p_start.add_argument("--notes", default=None, help="Initial notes for this run.")
    p_start.set_defaults(func=cmd_start)

    # --- finish ---
    p_finish = sub.add_parser("finish", help="Mark an experiment as complete or failed.")
    p_finish.add_argument("experiment_id", help="Experiment ID returned by 'start'.")
    p_finish.add_argument(
        "--status",
        default="completed",
        choices=["completed", "failed"],
        help="Final status (default: completed).",
    )
    p_finish.add_argument("--notes", default=None, help="Closing notes.")
    p_finish.set_defaults(func=cmd_finish)

    # --- results ---
    p_res = sub.add_parser("results", help="Record metric results for an experiment.")
    p_res.add_argument("experiment_id", help="Experiment ID.")
    p_res.add_argument("--split", default="test", help="Data split (default: test).")
    p_res.add_argument("--epoch", type=int, default=None, help="Epoch number.")
    p_res.add_argument("--auroc", type=float, default=None)
    p_res.add_argument("--auprc", type=float, default=None)
    p_res.add_argument("--f1", type=float, default=None)
    p_res.add_argument("--balanced-accuracy", type=float, default=None)
    p_res.add_argument("--sensitivity", type=float, default=None)
    p_res.add_argument("--specificity", type=float, default=None)
    p_res.add_argument("--loss", type=float, default=None)
    p_res.set_defaults(func=cmd_results)

    # --- note ---
    p_note = sub.add_parser("note", help="Add a free-text notebook entry.")
    p_note.add_argument("summary", help="Short summary of the observation.")
    p_note.add_argument(
        "--type",
        default="observation",
        choices=["observation", "failure", "success", "model_change", "todo"],
        help="Entry type (default: observation).",
    )
    p_note.add_argument(
        "--experiment-id", default=None, help="Associate entry with an experiment."
    )
    p_note.add_argument("--details", default=None, help="Extended details.")
    p_note.set_defaults(func=cmd_note)

    # --- summary ---
    p_sum = sub.add_parser("summary", help="Print a summary of all experiments.")
    p_sum.set_defaults(func=cmd_summary)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
