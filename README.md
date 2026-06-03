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
- CASPER access requires Hugging Face approval.
- Buckeye usage requires registration/license review.
- Copy `.env.example` to `.env`, then fill in local secrets such as `BUCKEYE_USERNAME`, `BUCKEYE_PASSWORD`, and `HF_TOKEN`; do not commit `.env`.
- `python scripts/download_buckeye.py --acknowledge-license --allow-pattern "**/*.wav"` downloads from the configured Hugging Face mirror into `data/raw/buckeye`.
- `python scripts/download_buckeye.py --acknowledge-license --dry-run` prints the resolved Buckeye download plan without fetching files.
- `python scripts/ingest_all.py --download-buckeye --buckeye-license-ok --buckeye-dry-run` runs the same Buckeye setup path through the main ingestion entrypoint.
- If you need to continue GitHub Copilot work later, start a new agent session from this repository/branch and point it at the same issue or PR; prior interactive sessions are not reopened in place.
