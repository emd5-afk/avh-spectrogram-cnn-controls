from __future__ import annotations

import argparse
from pathlib import Path

from avh_spectro.db import init_db
from avh_spectro.paths import DB_PATH, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-db", action="store_true")
    parser.add_argument("--avh-root", default="data/raw/avh")
    parser.add_argument("--casper-root", default="data/raw/casper")
    parser.add_argument("--buckeye-root", default="data/raw/buckeye")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.init_db:
        schema_path = PROJECT_ROOT / "sql" / "001_create_tables.sql"
        init_db(Path(DB_PATH), schema_path)
        print(f"Initialized database: {DB_PATH}")

    print("Ingestion scaffold ready.")
    print(f"AVH root: {args.avh_root}")
    print(f"CASPER root: {args.casper_root}")
    print(f"Buckeye root: {args.buckeye_root}")


if __name__ == "__main__":
    main()
