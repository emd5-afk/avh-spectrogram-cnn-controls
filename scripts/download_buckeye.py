from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.ingest.ingest_buckeye import download_buckeye_mirror

DEFAULT_MAX_AUDIO_FILES = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/data_sources.yaml",
        help="Path to the data source config.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Override the configured Hugging Face mirror repo id.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Override the configured local Buckeye root.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face revision to download.",
    )
    parser.add_argument(
        "--allow-pattern",
        action="append",
        default=None,
        help="Optional glob pattern to limit downloaded files. Repeatable.",
    )
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument(
        "--max-audio-files",
        type=int,
        default=DEFAULT_MAX_AUDIO_FILES,
        help="Download only the first N Buckeye audio files after applying any allow-pattern filters (defaults to 2 for an initial smoke test).",
    )
    limit_group.add_argument(
        "--all-audio-files",
        action="store_true",
        help="Download all matching Buckeye audio files instead of the default 2-file smoke test.",
    )
    parser.add_argument(
        "--acknowledge-license",
        action="store_true",
        help="Confirm that you have reviewed Buckeye licensing and are allowed to use the mirror.",
    )
    parser.add_argument(
        "--skip-credential-check",
        action="store_true",
        help="Skip checking for locally stored Buckeye credentials.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved download plan without fetching files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        download_buckeye_mirror(
            config=args.config,
            repo_id=args.repo_id,
            root=args.root,
            revision=args.revision,
            allow_patterns=args.allow_pattern,
            max_audio_files=None if args.all_audio_files else args.max_audio_files,
            acknowledge_license=args.acknowledge_license,
            skip_credential_check=args.skip_credential_check,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()