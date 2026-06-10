from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.training.splits import grouped_train_val_test_split


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Build HPSVQ training manifest from labeled segments and assign grouped splits."
        )
    )
    parser.add_argument(
        "--db",
        default=str(repo_root / "data" / "db" / "avh_audio.db"),
        help="Path to AVH SQLite database.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(repo_root / "data" / "interim" / "manifests" / "hpsvq_manifest.csv"),
        help="Output path for manifest CSV.",
    )
    parser.add_argument(
        "--group-col",
        default="participant_id",
        help="Grouping column used for disjoint train/val/test split.",
    )
    parser.add_argument(
        "--split-version",
        default="hpsvq_grouped_speaker_split_v1",
        help="Split version string persisted to DB and written to manifest.",
    )
    parser.add_argument("--test-size", type=float, default=0.10)
    parser.add_argument("--val-size", type=float, default=0.111)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_segment_rows(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            segment_id,
            recording_id,
            dataset,
            speaker_id,
            participant_id,
            label,
            segment_path,
            hpsvq_score,
            hpsvq_binary_label,
            hpsvq_3class_label,
            hpsvq_source
        FROM segments
        WHERE hpsvq_score IS NOT NULL
    """
    return pd.read_sql_query(query, conn)


def assign_splits(
    df: pd.DataFrame,
    group_col: str,
    test_size: float,
    val_size: float,
    random_state: int,
) -> pd.DataFrame:
    if group_col not in df.columns:
        raise ValueError(f"group_col '{group_col}' not found in manifest columns")

    working = df.copy()
    if working[group_col].isna().any() or (working[group_col].astype(str).str.strip() == "").any():
        raise ValueError(
            f"Column '{group_col}' contains missing/empty values. "
            "Please backfill this column before split generation."
        )

    with_split = grouped_train_val_test_split(
        working,
        group_col=group_col,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    with_split = with_split.rename(columns={"split": "split_name"})
    return with_split


def persist_splits(conn: sqlite3.Connection, df: pd.DataFrame, split_version: str, group_col: str) -> int:
    rows = [
        (
            str(row.segment_id),
            str(row.split_name),
            split_version,
            str(getattr(row, group_col)),
        )
        for row in df.itertuples(index=False)
    ]

    conn.executemany(
        """
        INSERT INTO splits (segment_id, split_name, split_version, group_id)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(segment_id) DO UPDATE SET
            split_name = excluded.split_name,
            split_version = excluded.split_version,
            group_id = excluded.group_id
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def main() -> None:
    args = parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        df = load_segment_rows(conn)
        if df.empty:
            raise SystemExit(
                "No labeled HPSVQ rows found in segments table. "
                "Run attach_hpsvq_scores.py first."
            )

        df = assign_splits(
            df,
            group_col=args.group_col,
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=args.random_state,
        )
        df["split_version"] = args.split_version
        df["group_id"] = df[args.group_col]

        n_persisted = persist_splits(
            conn,
            df,
            split_version=args.split_version,
            group_col=args.group_col,
        )

        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

        split_counts = df["split_name"].value_counts().to_dict()
        print(f"Loaded labeled segments: {len(df)}")
        print(f"Persisted split rows: {n_persisted}")
        print(f"Manifest written: {out_path}")
        print(f"Split counts: {split_counts}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()