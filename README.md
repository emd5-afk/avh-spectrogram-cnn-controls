# avh-spectrogram-cnn-controls

Exploratory repo for AVH audio diaries vs external spontaneous/conversational controls (CASPER, Buckeye) with spectrogram-based CNN baselines.

## Methodological guardrails

1. Split by speaker/participant, never by segment alone.
2. Balance AVH segments by HPSVQ severity class when possible.
3. Report segment-level and speaker-level performance.
4. Report audio-quality differences between datasets.
5. Avoid diagnostic language unless externally validated on true controls.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

- Fill in `.env` before using Buckeye or private Hugging Face resources.
- The tests expect the package on `PYTHONPATH`, so run them with `PYTHONPATH=src`.

## Quickstart

```bash
source .venv/bin/activate
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/ingest_all.py --init-db
# python scripts/download_casper.py  # enable once CASPER access is approved
cp .env.example .env
# edit .env locally before any credentialed downloads
python scripts/download_buckeye.py --acknowledge-license
python scripts/ingest_avh_diaries.py
python scripts/make_segments.py --segment-seconds 10 --sample-rate 16000
python scripts/make_spectrograms.py --spec-type logmel --n-mels 128
python scripts/train_cnn.py --config configs/train_baseline_cnn.yaml --task avh_vs_control
python scripts/train_cnn.py --config configs/train_hpsvq_binary.yaml --task hpsvq_binary  # requires hpsvq_binary_label in segments_manifest.csv
python scripts/train_cnn.py --config configs/train_hpsvq_3class.yaml --task hpsvq_3class  # requires hpsvq_3class_label in segments_manifest.csv
python scripts/evaluate_models.py --model-dir outputs/models/baseline_cnn
```

## HPSVQ Severity Classification

Train a model to predict AVH severity from spectrograms using HPSVQ (Hamilton Program for Schizophrenia – Voice Quality) scores assigned per participant.

### Label scheme

| hpsvq_3class_label | Interpretation | HPSVQ Total |
|---|---|---|
| 0 | Minimal / Mild AVH | 0–13 |
| 1 | Moderate AVH | 14–25 |
| 2 | Severe AVH | ≥ 26 |

Binary label: `hpsvq_binary_label` = 1 (Severe, ≥ 26) or 0 (Non-Severe, < 26).

### Privacy

Do not commit personal health information or participant-linked data, including
raw scores, derived severity labels, participant identifiers, audio or transcript
paths, or copies embedded in comments, notebooks, logs, tests, and documentation.
Use synthetic data in examples and tests. Keep real data only in approved,
access-controlled storage; `.gitignore` is a safeguard against accidental adds,
not a privacy or access-control boundary.

If sensitive data is committed, notify the repository maintainer promptly.
Deleting a file in a later commit does not remove it from Git history; coordinate
history cleanup and any required incident response.

### Setup

1. Create `data/raw/hpsvq_scores.csv` locally (not committed; rows below are synthetic examples):
   ```
   participant_id,hpsvq_score
   SYNTHETIC_001,8
   SYNTHETIC_002,31
   ...
   ```

2. Apply the DB migration and attach scores (safe to re-run):
   ```bash
   python scripts/attach_hpsvq_scores.py \
       --scores-csv data/raw/hpsvq_scores.csv \
       --apply-migration \
       --export-manifest data/interim/manifests/hpsvq_manifest.csv
   ```

3. Train with participant-disjointed 80/10/10 split:
   ```bash
   # Binary: Severe vs. Non-Severe (recommended starting point)
   python scripts/train_cnn.py --config configs/train_hpsvq_binary.yaml --task hpsvq_binary

   # 3-class: Mild / Moderate / Severe
   python scripts/train_cnn.py --config configs/train_hpsvq_3class.yaml --task hpsvq_3class

   # Scalar regression (ablation)
   python scripts/train_cnn.py --config configs/train_hpsvq_regression.yaml --task hpsvq_regression
   ```

## Lab Notebook

A lightweight SQLite-backed lab notebook (`outputs/lab_notebook.db`) tracks every experiment,
its hyperparameters, metric results, and free-text observations for the final write-up.

### CLI usage

```bash
# Start a new experiment run (prints the experiment_id)
python scripts/log_experiment.py start \
    --name baseline_cnn_v1 \
    --model small_mel_cnn \
    --task avh_vs_control \
    --config configs/train_baseline_cnn.yaml \
    --lr 0.0003 --batch-size 32 --epochs 50

# Record per-epoch or final metrics
python scripts/log_experiment.py results <experiment_id> \
    --split val --epoch 12 --auroc 0.82 --f1 0.74

# Log an observation, failure, or model change
python scripts/log_experiment.py note "Loss diverged when lr=0.001 without warmup." \
    --type failure --experiment-id <experiment_id>

python scripts/log_experiment.py note "Added BatchNorm after each conv block." \
    --type model_change

# Mark the run complete (or failed)
python scripts/log_experiment.py finish <experiment_id>
python scripts/log_experiment.py finish <experiment_id> --status failed \
    --notes "OOM on GPU with batch=128"

# Print a human-readable summary of all experiments
python scripts/log_experiment.py summary
```

### Python API

```python
from avh_spectro.lab_notebook import LabNotebook

nb = LabNotebook("outputs/lab_notebook.db")
exp_id = nb.start_experiment(
    experiment_name="baseline_cnn_v1",
    model_name="small_mel_cnn",
    task_name="avh_vs_control",
    config_path="configs/train_baseline_cnn.yaml",
    learning_rate=0.0003,
    batch_size=32,
    max_epochs=50,
)
nb.add_entry("Validation loss plateaued after epoch 12.", experiment_id=exp_id)
nb.record_results(exp_id, split_name="val", epoch=12, auroc=0.82, f1=0.74)
nb.finish_experiment(exp_id, status="completed")
print(nb.summary())
```

The notebook supports the following **entry types** for free-text notes:
`observation`, `failure`, `success`, `model_change`, `todo`.

## Notes

- `data/raw/avh` is private local data and must not be committed.
- `AVHDiaries` source points to BRAGI audio files in a local data directory such as `data/raw/avh_diaries/`.
- CASPER access requires Hugging Face approval.
- Buckeye usage requires registration/license review.
- Copy `.env.example` to `.env`, then fill in local secrets such as `BUCKEYE_USERNAME`, `BUCKEYE_PASSWORD`, and optional `HF_TOKEN`; do not commit `.env`.
- `python scripts/download_buckeye.py --acknowledge-license` downloads just 2 Buckeye audio files by default as a small smoke-test run.
- `python scripts/download_buckeye.py --acknowledge-license --all-audio-files --allow-pattern "**/*.wav"` downloads the matching `.wav` files from the configured Hugging Face mirror into `data/raw/buckeye`.
- `python scripts/download_buckeye.py --acknowledge-license --all-audio-files` downloads all Buckeye audio files from the configured mirror.
- `python scripts/download_buckeye.py --acknowledge-license --dry-run` prints the resolved download plan without fetching files.
- `python scripts/ingest_avh_diaries.py` scans `AVHDiaries` `.wav` files and writes `data/interim/avh_diaries_manifest.csv`.
- `python scripts/ingest_all.py --download-buckeye --buckeye-license-ok --buckeye-max-audio-files 2 --buckeye-dry-run` runs the same limited Buckeye setup path through the main ingestion entrypoint by explicitly setting the 2-file limit there.
- `python scripts/ingest_all.py --index-avh-diaries` runs AVHDiaries manifest indexing through the main ingestion entrypoint.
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

Supported modes: `default`, `ingest`, `train`, `hpsvq_binary`, `hpsvq_3class`, `evaluate`.
