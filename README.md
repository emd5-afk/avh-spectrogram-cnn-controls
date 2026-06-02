# avh-spectrogram-cnn-controls

Exploratory repo for AVH audio diaries vs external spontaneous/conversational controls (CASPER, Buckeye) with spectrogram-based CNN baselines.

## Methodological guardrails

1. Split by speaker/participant, never by segment alone.
2. Balance AVH and controls by segment count and (when possible) speaker count.
3. Report segment-level and speaker-level performance.
4. Train a dataset-source classifier as a confounding check.
5. Compare CASPER-only, Buckeye-only, and CASPER+Buckeye controls.
6. Report audio-quality differences between datasets.
7. Avoid diagnostic language unless externally validated on true controls.

## Quickstart

```bash
python scripts/ingest_all.py --init-db
python scripts/download_casper.py
python scripts/make_segments.py --segment-seconds 10 --sample-rate 16000
python scripts/make_spectrograms.py --spec-type logmel --n-mels 128
python scripts/train_cnn.py --config configs/train_baseline_cnn.yaml --task avh_vs_control
python scripts/train_source_classifier.py --config configs/train_dataset_source_classifier.yaml
python scripts/evaluate_models.py --model-dir outputs/models/baseline_cnn
```

## Notes

- `data/raw/avh` is private local data and must not be committed.
- CASPER access requires Hugging Face approval.
- Buckeye usage requires registration/license review.
