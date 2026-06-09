from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.ingest.ingest_avh import build_avh_diaries_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data_sources.yaml")
    parser.add_argument("--root", default=None, help="Override AVHDiaries root path.")
    parser.add_argument("--glob", default=None, help="Override AVHDiaries glob pattern.")
    parser.add_argument(
        "--output-csv",
        default="data/interim/avh_diaries_manifest.csv",
        help="Path to write AVHDiaries manifest CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        build_avh_diaries_manifest(
            config=args.config,
            root=args.root,
            pattern=args.glob,
            output_csv=args.output_csv,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()