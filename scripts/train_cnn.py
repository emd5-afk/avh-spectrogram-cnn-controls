from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", default="avh_vs_control")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Training scaffold: config={args.config}, task={args.task}")


if __name__ == "__main__":
    main()
