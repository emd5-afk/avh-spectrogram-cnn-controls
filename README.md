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
cp .env.example .env
# edit .env locally before any credentialed downloads
python scripts/download_buckeye.py --acknowledge-license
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
- Copy `.env.example` to `.env`, then fill in local secrets such as `BUCKEYE_USERNAME`, `BUCKEYE_PASSWORD`, and `HF_TOKEN`; do not commit `.env`.
- `python scripts/download_buckeye.py --acknowledge-license --allow-pattern "**/*.wav"` downloads from the configured Hugging Face mirror into `data/raw/buckeye`.
- `python scripts/download_buckeye.py --acknowledge-license --dry-run` prints the resolved Buckeye download plan without fetching files.
- `python scripts/ingest_all.py --download-buckeye --buckeye-license-ok --buckeye-dry-run` runs the same Buckeye setup path through the main ingestion entrypoint.
- If you need to continue GitHub Copilot work later, start a new agent session from this repository/branch and point it at the same issue or PR; prior interactive sessions are not reopened in place.

## Run on BRAGI (SSH)

### Prerequisites

- You must be able to SSH into BRAGI.
- Keep BRAGI credentials and tokens on the server side (for example in `.env` on BRAGI), not in Git.

### Workspace layout (recommended)

- Use a shared parent directory on BRAGI, not a shared repo folder:
  - `/bragi/workspaces/emd5-afk/avh-spectrogram-cnn-controls`
  - `/bragi/workspaces/emd5-afk/BIME_U01`
- If both repos need shared assets, use a separate shared path such as `/bragi/shared/emd5-afk`.

### First-time setup

```bash
cp scripts/bragi/bragi.env.example scripts/bragi/bragi.env
# edit scripts/bragi/bragi.env with BRAGI SSH host/user/path values

scripts/bragi/sync_to_bragi.sh
scripts/bragi/setup_bragi_env.sh
```

### Sync/update workflow

```bash
scripts/bragi/sync_to_bragi.sh
scripts/bragi/setup_bragi_env.sh
```

- `scripts/bragi/sync_to_bragi.sh` is non-destructive by default.
- Set `BRAGI_RSYNC_DELETE=1` in `scripts/bragi/bragi.env` if you explicitly want rsync deletions on BRAGI.

### Run commands on BRAGI

- Run the default end-to-end pipeline:

```bash
scripts/bragi/run_on_bragi.sh
```

This executes `scripts/bragi/default_pipeline.sh` on BRAGI.

- Or run a specific command remotely:

```bash
scripts/bragi/run_on_bragi.sh train
```

Supported modes: `default`, `ingest`, `train`, `source_classifier`, `evaluate`.
