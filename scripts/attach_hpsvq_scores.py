"""attach_hpsvq_scores.py

Read a participant-level HPSVQ score CSV and propagate scores + derived labels
to every matching recording and segment in the AVH audio database.

Expected CSV format (at minimum):
    participant_id,hpsvq_score
    P001,8
    P002,31
    ...

Optionally a ``hpsvq_source`` column may be included; it is written to the DB
as provenance information.

Usage
-----
    python scripts/attach_hpsvq_scores.py \\
        --scores-csv data/raw/hpsvq_scores.csv \\
        --db data/db/avh_audio.db \\
        [--participant-col participant_id] \\
        [--score-col hpsvq_score] \\
        [--source-col hpsvq_source] \\
        [--apply-migration] \\
        [--export-manifest data/interim/manifests/hpsvq_manifest.csv]

Label derivation
----------------
    hpsvq_binary_label:  0 = Non-Severe (<26)  |  1 = Severe (>=26)
    hpsvq_3class_label:  0 = Minimal/Mild (0-13)
                         1 = Moderate (14-25)
                         2 = Severe (>=26)
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Clinical thresholds (HPSVQ)
# ---------------------------------------------------------------------------
SEVERE_THRESHOLD = 26  # >= SEVERE_THRESHOLD → Severe
MILD_UPPER = 13        # 0–13 → Minimal/Mild
MODERATE_UPPER = 25    # 14–25 → Moderate


def derive_binary_label(score: float) -> int:
    """Return 1 (Severe) if score >= 26, else 0 (Non-Severe)."""
    return 1 if score >= SEVERE_THRESHOLD else 0


def derive_3class_label(score: float) -> int:
    """Return 0/1/2 for Minimal-Mild / Moderate / Severe respectively."""
    if score <= MILD_UPPER:
        return 0
    if score <= MODERATE_UPPER:
        return 1
    return 2


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_scores(
    csv_path: str,
    participant_col: str,
    score_col: str,
    source_col: str | None,
) -> dict[str, dict]:
    """Return mapping {participant_id: {hpsvq_score, hpsvq_binary_label, hpsvq_3class_label, hpsvq_source}}."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Scores CSV not found: {path.resolve()}")

    scores: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty or header-less CSV: {csv_path}")
        missing = {participant_col, score_col} - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {missing}. "
                f"Found columns: {reader.fieldnames}"
            )
        for row_num, row in enumerate(reader, start=2):
            pid = row[participant_col].strip()
            if not pid:
                continue
            raw_score = row[score_col].strip()
            if not raw_score:
                print(f"  Warning: row {row_num} – empty score for participant '{pid}', skipping.")
                continue
            try:
                score = float(raw_score)
            except ValueError:
                print(
                    f"  Warning: row {row_num} – non-numeric score '{raw_score}' for "
                    f"participant '{pid}', skipping."
                )
                continue

            source = row.get(source_col, "").strip() if source_col else None

            scores[pid] = {
                "hpsvq_score": score,
                "hpsvq_binary_label": derive_binary_label(score),
                "hpsvq_3class_label": derive_3class_label(score),
                "hpsvq_source": source,
            }

    return scores


# ---------------------------------------------------------------------------
# DB update
# ---------------------------------------------------------------------------

def apply_migration(conn: sqlite3.Connection, migration_sql: Path) -> None:
    """Run sql/006_hpsvq_scores.sql to add columns (idempotent within SQLite 3.37+)."""
    script = migration_sql.read_text(encoding="utf-8")
    # SQLite does not support IF NOT EXISTS on ALTER TABLE; run each statement
    # individually and ignore "duplicate column" errors.
    for stmt in script.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith("--"):
            continue
        try:
            conn.execute(stmt)
        except sqlite3.OperationalError as exc:
            if "duplicate column name" in str(exc).lower():
                pass  # column already exists — idempotent
            else:
                raise
    conn.commit()


def update_recordings(conn: sqlite3.Connection, scores: dict[str, dict]) -> int:
    updated = 0
    for pid, vals in scores.items():
        cur = conn.execute(
            """
            UPDATE recordings
               SET hpsvq_score        = ?,
                   hpsvq_binary_label = ?,
                   hpsvq_3class_label = ?,
                   hpsvq_source       = ?
             WHERE participant_id = ?
            """,
            (
                vals["hpsvq_score"],
                vals["hpsvq_binary_label"],
                vals["hpsvq_3class_label"],
                vals["hpsvq_source"],
                pid,
            ),
        )
        updated += cur.rowcount
    conn.commit()
    return updated


def update_segments(conn: sqlite3.Connection, scores: dict[str, dict]) -> int:
    updated = 0
    for pid, vals in scores.items():
        cur = conn.execute(
            """
            UPDATE segments
               SET hpsvq_score        = ?,
                   hpsvq_binary_label = ?,
                   hpsvq_3class_label = ?,
                   hpsvq_source       = ?
             WHERE participant_id = ?
            """,
            (
                vals["hpsvq_score"],
                vals["hpsvq_binary_label"],
                vals["hpsvq_3class_label"],
                vals["hpsvq_source"],
                pid,
            ),
        )
        updated += cur.rowcount
    conn.commit()
    return updated


# ---------------------------------------------------------------------------
# Manifest export
# ---------------------------------------------------------------------------

def export_manifest(conn: sqlite3.Connection, export_csv: str, query_sql: Path) -> int:
    """Execute the HPSVQ export query and write results to a CSV file."""
    query = query_sql.read_text(encoding="utf-8")
    rows = conn.execute(query).fetchall()
    if not rows:
        print("  No rows returned by export query — manifest not written.")
        return 0

    out_path = Path(export_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Derive column names from cursor description
    cursor = conn.execute(query)
    col_names = [description[0] for description in cursor.description]
    rows = cursor.fetchall()

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(col_names)
        writer.writerows(rows)

    print(f"  Manifest exported: {out_path} ({len(rows)} rows)")
    return len(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Attach HPSVQ scores to AVH audio DB and derive binary/3-class labels."
    )
    parser.add_argument(
        "--scores-csv",
        default="data/raw/hpsvq_scores.csv",
        help="Path to participant-level HPSVQ scores CSV.",
    )
    parser.add_argument(
        "--db",
        default=str(repo_root / "data" / "db" / "avh_audio.db"),
        help="Path to the AVH audio SQLite database.",
    )
    parser.add_argument(
        "--participant-col",
        default="participant_id",
        help="Column name in scores CSV containing the participant identifier.",
    )
    parser.add_argument(
        "--score-col",
        default="hpsvq_score",
        help="Column name in scores CSV containing the HPSVQ total score.",
    )
    parser.add_argument(
        "--source-col",
        default=None,
        help="Optional column name in scores CSV containing the score provenance.",
    )
    parser.add_argument(
        "--apply-migration",
        action="store_true",
        help="Run sql/006_hpsvq_scores.sql to add columns before updating (safe to re-run).",
    )
    parser.add_argument(
        "--export-manifest",
        default=None,
        metavar="CSV_PATH",
        help="If provided, export the HPSVQ training manifest to this CSV after updating.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    # --- load scores ---
    print(f"Loading HPSVQ scores from: {args.scores_csv}")
    try:
        scores = load_scores(
            args.scores_csv,
            participant_col=args.participant_col,
            score_col=args.score_col,
            source_col=args.source_col,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"  Loaded scores for {len(scores)} participant(s).")
    if not scores:
        raise SystemExit("No valid scores found in CSV – nothing to do.")

    # --- distribution summary ---
    binary_counts = {0: 0, 1: 0}
    class3_counts = {0: 0, 1: 0, 2: 0}
    for v in scores.values():
        binary_counts[v["hpsvq_binary_label"]] += 1
        class3_counts[v["hpsvq_3class_label"]] += 1
    print(
        f"  Binary label distribution  – Non-Severe: {binary_counts[0]}, Severe: {binary_counts[1]}"
    )
    print(
        f"  3-class label distribution – Mild: {class3_counts[0]}, "
        f"Moderate: {class3_counts[1]}, Severe: {class3_counts[2]}"
    )

    # --- connect to DB ---
    db_path = Path(args.db)
    if not db_path.exists():
        raise SystemExit(
            f"Database not found: {db_path.resolve()}\n"
            "Run: python scripts/ingest_all.py --init-db"
        )
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # --- optionally apply migration ---
    if args.apply_migration:
        migration = repo_root / "sql" / "006_hpsvq_scores.sql"
        print(f"Applying DB migration: {migration}")
        apply_migration(conn, migration)
        print("  Migration applied.")

    # --- update ---
    print("Updating recordings …")
    n_rec = update_recordings(conn, scores)
    print(f"  {n_rec} recording row(s) updated.")

    print("Updating segments …")
    n_seg = update_segments(conn, scores)
    print(f"  {n_seg} segment row(s) updated.")

    # warn if any participants in CSV were not found in the DB
    unmatched = []
    for pid in scores:
        row = conn.execute(
            "SELECT COUNT(*) FROM recordings WHERE participant_id = ?", (pid,)
        ).fetchone()
        if row[0] == 0:
            unmatched.append(pid)
    if unmatched:
        print(
            f"  Warning: {len(unmatched)} participant(s) in scores CSV not found "
            f"in recordings table: {unmatched[:10]}{'...' if len(unmatched) > 10 else ''}"
        )

    # --- optional manifest export ---
    if args.export_manifest:
        query_sql = repo_root / "sql" / "007_export_hpsvq_manifest.sql"
        if not query_sql.exists():
            print(f"  Warning: export query not found at {query_sql} – skipping manifest export.")
        else:
            print(f"Exporting HPSVQ manifest to: {args.export_manifest}")
            export_manifest(conn, args.export_manifest, query_sql)

    conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
