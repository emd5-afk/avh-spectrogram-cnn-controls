#!/usr/bin/env bash
set -euo pipefail

python scripts/ingest_all.py --init-db
python scripts/download_casper.py
python scripts/download_buckeye.py --acknowledge-license
python scripts/make_segments.py --segment-seconds 10 --sample-rate 16000
python scripts/make_spectrograms.py --spec-type logmel --n-mels 128 --input-root data/raw/buckeye --glob "**/*.wav" --output-dir outputs/spectrograms --sample-rate 16000
python scripts/train_cnn.py --config configs/train_baseline_cnn.yaml --task avh_vs_control
python scripts/train_cnn.py --config configs/train_hpsvq_binary.yaml --task hpsvq_binary
python scripts/train_cnn.py --config configs/train_hpsvq_3class.yaml --task hpsvq_3class
python scripts/evaluate_models.py --model-dir outputs/models/baseline_cnn
