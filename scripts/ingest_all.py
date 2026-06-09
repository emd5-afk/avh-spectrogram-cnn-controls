from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.db import init_db
from avh_spectro.ingest.ingest_avh import build_avh_diaries_manifest
from avh_spectro.ingest.ingest_buckeye import download_buckeye_mirror
from avh_spectro.paths import DB_PATH, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-db", action="store_true")
    parser.add_argument("--avh-root", default="data/raw/avh")
    parser.add_argument("--avh-diaries-root", default="/edata/avh_data/changye")
    parser.add_argument("--avh-diaries-glob", default="*.wav")
    parser.add_argument(
        "--avh-diaries-manifest",
        default="data/interim/avh_diaries_manifest.csv",
    )
    parser.add_argument("--index-avh-diaries", action="store_true")
    parser.add_argument("--casper-root", default="data/raw/casper")
    parser.add_argument("--buckeye-root", default="data/raw/buckeye")
    parser.add_argument("--download-buckeye", action="store_true")
    parser.add_argument("--buckeye-license-ok", action="store_true")
    parser.add_argument("--buckeye-dry-run", action="store_true")
    parser.add_argument("--skip-buckeye-credential-check", action="store_true")
    parser.add_argument(
        "--buckeye-allow-pattern",
        action="append",
        default=None,
    )
    parser.add_argument("--buckeye-max-audio-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.init_db:
        schema_path = PROJECT_ROOT / "sql" / "001_create_tables.sql"
        init_db(Path(DB_PATH), schema_path)
        print(f"Initialized database: {DB_PATH}")

    if args.download_buckeye:
        download_buckeye_mirror(
            root=args.buckeye_root,
            allow_patterns=args.buckeye_allow_pattern,
            max_audio_files=args.buckeye_max_audio_files,
            acknowledge_license=args.buckeye_license_ok,
            skip_credential_check=args.skip_buckeye_credential_check,
            dry_run=args.buckeye_dry_run,
        )

    if args.index_avh_diaries:
        build_avh_diaries_manifest(
            root=args.avh_diaries_root,
            pattern=args.avh_diaries_glob,
            output_csv=args.avh_diaries_manifest,
        )

    print("Ingestion scaffold ready.")
    print(f"AVH root: {args.avh_root}")
    print(f"AVHDiaries root: {args.avh_diaries_root}")
    print(f"CASPER root: {args.casper_root}")
    print(f"Buckeye root: {args.buckeye_root}")


if __name__ == "__main__":
    main()
