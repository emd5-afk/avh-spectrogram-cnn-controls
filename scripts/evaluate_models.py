from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Evaluation scaffold: model_dir={args.model_dir}")


if __name__ == "__main__":
    main()
