from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.preprocessing.audio_io import load_mono_resampled
from avh_spectro.preprocessing.spectrograms import LogMelSpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-type", default="logmel")
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--input-root", default="data/raw/buckeye")
    parser.add_argument("--glob", default="**/*.wav")
    parser.add_argument("--output-dir", default="outputs/spectrograms")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose output PNG already exists.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing remaining files when one file fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.spec_type != "logmel":
        raise SystemExit(f"Unsupported spec type: {args.spec_type}. Only 'logmel' is implemented.")

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch is required to export spectrograms") from exc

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

    transformer = LogMelSpec(sample_rate=args.sample_rate, n_mels=args.n_mels)
    exported = 0
    skipped = 0
    failed = 0
    for wav_path in wav_paths:
        relative = wav_path.relative_to(input_root)
        out_path = output_dir / relative.with_suffix(".png")

        if args.skip_existing and out_path.exists():
            skipped += 1
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            samples, _ = load_mono_resampled(str(wav_path), target_sr=args.sample_rate)
            waveform = torch.tensor(samples, dtype=torch.float32).unsqueeze(0)
            spec_db = transformer(waveform).squeeze(0).detach().cpu().numpy()

            plt.figure(figsize=(8, 3), dpi=150)
            plt.imshow(spec_db, aspect="auto", origin="lower", cmap="magma")
            plt.colorbar(label="dB")
            plt.title(wav_path.name)
            plt.tight_layout()
            plt.savefig(out_path)
            plt.close()

            exported += 1
            print(f"Exported: {out_path}")
        except Exception as exc:
            failed += 1
            print(f"Failed: {wav_path} ({exc})")
            if not args.continue_on_error:
                raise

    print(
        "Done. "
        f"Exported {exported} spectrogram(s), skipped {skipped}, failed {failed} "
        f"to {output_dir}"
    )


if __name__ == "__main__":
    main()
