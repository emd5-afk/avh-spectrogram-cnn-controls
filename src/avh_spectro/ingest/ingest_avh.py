from __future__ import annotations

import csv
import wave
from pathlib import Path

import yaml

from avh_spectro.paths import PROJECT_ROOT


def load_avh_diaries_config(config_path: Path) -> dict:
	with config_path.open("r", encoding="utf-8") as handle:
		config = yaml.safe_load(handle)

	sources = config.get("data_sources", {})
	if "AVHDiaries" not in sources:
		raise RuntimeError("AVHDiaries source is missing from config data_sources.")
	return sources["AVHDiaries"]


def _resolve_root(root: str | None, config_root: str) -> Path:
	selected_root = Path(root or config_root)
	if selected_root.is_absolute():
		return selected_root
	return PROJECT_ROOT / selected_root


def build_avh_diaries_manifest(
	*,
	config: str = "configs/data_sources.yaml",
	root: str | None = None,
	pattern: str | None = None,
	output_csv: str = "data/interim/avh_diaries_manifest.csv",
) -> Path:
	config_path = PROJECT_ROOT / config
	avh_diaries_config = load_avh_diaries_config(config_path)

	resolved_root = _resolve_root(root, avh_diaries_config["root"])
	if not resolved_root.exists():
		raise RuntimeError(f"AVHDiaries root does not exist: {resolved_root}")

	resolved_pattern = pattern or avh_diaries_config.get("glob", "*.wav")
	wav_paths = sorted(resolved_root.glob(resolved_pattern))
	if not wav_paths:
		raise RuntimeError(
			f"No AVHDiaries wav files found under {resolved_root} with pattern '{resolved_pattern}'."
		)

	output_path = Path(output_csv)
	if not output_path.is_absolute():
		output_path = PROJECT_ROOT / output_path
	output_path.parent.mkdir(parents=True, exist_ok=True)

	with output_path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(
			handle,
			fieldnames=[
				"dataset",
				"recording_id",
				"file_name",
				"source_path",
				"duration_seconds",
				"sample_rate_hz",
				"num_channels",
				"num_frames",
			],
		)
		writer.writeheader()

		for wav_path in wav_paths:
			with wave.open(str(wav_path), "rb") as wf:
				num_frames = wf.getnframes()
				sample_rate = wf.getframerate()
				num_channels = wf.getnchannels()

			duration_seconds = num_frames / float(sample_rate) if sample_rate else 0.0
			writer.writerow(
				{
					"dataset": "AVHDiaries",
					"recording_id": wav_path.stem,
					"file_name": wav_path.name,
					"source_path": str(wav_path),
					"duration_seconds": f"{duration_seconds:.6f}",
					"sample_rate_hz": sample_rate,
					"num_channels": num_channels,
					"num_frames": num_frames,
				}
			)

	print(f"AVHDiaries manifest written: {output_path}")
	print(f"AVHDiaries files indexed: {len(wav_paths)}")
	print(f"Pattern: {resolved_pattern}")
	print(f"Root: {resolved_root}")
	return output_path
