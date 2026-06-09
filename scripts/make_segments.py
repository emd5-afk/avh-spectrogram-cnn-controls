from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.preprocessing.audio_io import load_mono_resampled
from avh_spectro.preprocessing.segment import fixed_window_segments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", default="data/raw/buckeye")
    parser.add_argument("--glob", default="**/*.wav")
    parser.add_argument("--output-dir", default="data/interim/segments")
    parser.add_argument("--segment-seconds", type=int, default=10)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    if not input_root.exists():
        raise SystemExit(f"Input root does not exist: {input_root.resolve()}")

    wav_paths = sorted(input_root.glob(args.glob))
    if args.max_files is not None:
        wav_paths = wav_paths[: args.max_files]

    if not wav_paths:
        raise SystemExit(f"No wav files found under {input_root} with glob '{args.glob}'")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exported_files = 0
    for file_idx, wav_path in enumerate(wav_paths, start=1):
        samples, _ = load_mono_resampled(str(wav_path), target_sr=args.sample_rate)
        segments = fixed_window_segments(
            total_samples=len(samples),
            sample_rate=args.sample_rate,
            segment_seconds=args.segment_seconds,
        )

        relative = wav_path.relative_to(input_root)
        segment_dir = output_dir / relative.parent
        segment_dir.mkdir(parents=True, exist_ok=True)

        for idx, (start, end) in enumerate(segments):
            segment_path = segment_dir / f"{wav_path.stem}_seg{idx:04d}.wav"
            sf.write(segment_path, samples[start:end], args.sample_rate)
            exported_files += 1

        if file_idx % 100 == 0:
            print(
                f"Processed {file_idx}/{len(wav_paths)} source files; "
                f"segments written so far: {exported_files}"
            )

    print(
        "Done. Segmented "
        f"{len(wav_paths)} source file(s) into {exported_files} chunk(s) "
        f"at {args.segment_seconds}s each (sample_rate={args.sample_rate})."
    )
    print(f"Segments written under: {output_dir}")


if __name__ == "__main__":
    main()
