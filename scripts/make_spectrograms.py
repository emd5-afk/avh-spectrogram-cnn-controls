from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-type", default="logmel")
    parser.add_argument("--n-mels", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Spectrogram scaffold: spec_type={args.spec_type}, n_mels={args.n_mels}")


if __name__ == "__main__":
    main()
