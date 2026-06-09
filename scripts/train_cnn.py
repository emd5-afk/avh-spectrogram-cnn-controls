from __future__ import annotations

import argparse

SUPPORTED_TASKS = [
    "avh_vs_control",
    "dataset_source",
    "hpsvq_binary",
    "hpsvq_3class",
    "hpsvq_regression",
]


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Training scaffold: config={args.config}, task={args.task}")


if __name__ == "__main__":
    main()
