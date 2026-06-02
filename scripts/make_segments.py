from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segment-seconds", type=int, default=10)
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"Segment generation scaffold: segment_seconds={args.segment_seconds}, sample_rate={args.sample_rate}"
    )


if __name__ == "__main__":
    main()
