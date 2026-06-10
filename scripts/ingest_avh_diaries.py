from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.ingest.ingest_avh import build_avh_diaries_manifest


def infer_participant_id(recording_id: str) -> str | None:
    if "@" in recording_id:
        candidate = recording_id.split("@", 1)[0].strip()
        return candidate or None
    return None


def load_recordings_from_manifest(db_path: Path, manifest_csv: Path) -> int:
    inserted = 0
    with sqlite3.connect(db_path) as conn:
        with manifest_csv.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                recording_id = (row.get("recording_id") or "").strip()
                if not recording_id:
                    continue
                dataset = (row.get("dataset") or "AVHDiaries").strip() or "AVHDiaries"
                source_path = (row.get("source_path") or "").strip()
                duration = float((row.get("duration_seconds") or "0").strip() or 0.0)
                sample_rate = int((row.get("sample_rate_hz") or "0").strip() or 0)
                n_channels = int((row.get("num_channels") or "0").strip() or 0)
                participant_id = infer_participant_id(recording_id)

                conn.execute(
                    """
                    INSERT INTO recordings (
                        recording_id, dataset, source_path, speaker_id, participant_id,
                        duration_sec, sample_rate, n_channels
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(recording_id) DO UPDATE SET
                        dataset=excluded.dataset,
                        source_path=excluded.source_path,
                        speaker_id=excluded.speaker_id,
                        participant_id=excluded.participant_id,
                        duration_sec=excluded.duration_sec,
                        sample_rate=excluded.sample_rate,
                        n_channels=excluded.n_channels
                    """,
                    (
                        recording_id,
                        dataset,
                        source_path,
                        participant_id,
                        participant_id,
                        duration,
                        sample_rate,
                        n_channels,
                    ),
                )
                inserted += 1
        conn.commit()
    return inserted


def parse_segment_filename(segment_path: Path) -> tuple[str, int] | None:
    stem = segment_path.stem
    marker = "_seg"
    if marker not in stem:
        return None
    recording_id, seg_part = stem.rsplit(marker, 1)
    if not recording_id or not seg_part.isdigit():
        return None
    return recording_id, int(seg_part)


def segment_duration_seconds(segment_path: Path) -> float:
    with wave.open(str(segment_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        if sr <= 0:
            return 0.0
        return n_frames / float(sr)


def load_segments_from_directory(
    db_path: Path,
    segments_root: Path,
    segment_seconds: float,
) -> int:
    inserted = 0
    segment_paths = sorted(segments_root.rglob("*.wav"))

    with sqlite3.connect(db_path) as conn:
        known_recordings = {
            row[0]
            for row in conn.execute("SELECT recording_id FROM recordings").fetchall()
        }

        for segment_path in segment_paths:
            parsed = parse_segment_filename(segment_path)
            if parsed is None:
                continue
            recording_id, seg_idx = parsed
            if recording_id not in known_recordings:
                continue

            row = conn.execute(
                "SELECT dataset, speaker_id, participant_id, label FROM recordings WHERE recording_id = ?",
                (recording_id,),
            ).fetchone()
            if row is None:
                continue

            dataset, speaker_id, participant_id, label = row
            start_sec = seg_idx * segment_seconds
            duration_sec = segment_duration_seconds(segment_path)
            end_sec = start_sec + duration_sec

            conn.execute(
                """
                INSERT INTO segments (
                    segment_id, recording_id, dataset, speaker_id, participant_id,
                    label, start_sec, end_sec, duration_sec, segment_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(segment_id) DO UPDATE SET
                    recording_id=excluded.recording_id,
                    dataset=excluded.dataset,
                    speaker_id=excluded.speaker_id,
                    participant_id=excluded.participant_id,
                    label=excluded.label,
                    start_sec=excluded.start_sec,
                    end_sec=excluded.end_sec,
                    duration_sec=excluded.duration_sec,
                    segment_path=excluded.segment_path
                """,
                (
                    segment_path.stem,
                    recording_id,
                    dataset,
                    speaker_id,
                    participant_id,
                    label,
                    start_sec,
                    end_sec,
                    duration_sec,
                    str(segment_path),
                ),
            )
            inserted += 1

        conn.commit()

    return inserted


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
    parser.add_argument(
        "--populate-db",
        action="store_true",
        help="Insert/update recordings and segments in the AVH SQLite DB.",
    )
    parser.add_argument(
        "--db",
        default="data/db/avh_audio.db",
        help="Path to AVH SQLite DB when --populate-db is used.",
    )
    parser.add_argument(
        "--segments-root",
        default="data/interim/avhdiaries_segments_10s",
        help="Root directory containing AVH segment WAV files.",
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=10.0,
        help="Nominal segment length (seconds) used to compute start_sec.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        manifest_path = build_avh_diaries_manifest(
            config=args.config,
            root=args.root,
            pattern=args.glob,
            output_csv=args.output_csv,
        )

        if args.populate_db:
            db_path = Path(args.db)
            if not db_path.is_absolute():
                db_path = Path(__file__).resolve().parents[1] / db_path
            segments_root = Path(args.segments_root)
            if not segments_root.is_absolute():
                segments_root = Path(__file__).resolve().parents[1] / segments_root

            if not db_path.exists():
                raise RuntimeError(
                    f"Database not found at {db_path}. Run: python scripts/ingest_all.py --init-db"
                )
            if not segments_root.exists():
                raise RuntimeError(f"Segments root does not exist: {segments_root}")

            print(f"Populating DB from manifest: {manifest_path}")
            n_recordings = load_recordings_from_manifest(db_path, manifest_path)
            print(f"  Upserted {n_recordings} recording row(s).")

            print(f"Populating segments from: {segments_root}")
            n_segments = load_segments_from_directory(
                db_path=db_path,
                segments_root=segments_root,
                segment_seconds=args.segment_seconds,
            )
            print(f"  Upserted {n_segments} segment row(s).")
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()