-- Lab notebook: experiments, per-run metrics, and free-text observations.

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id   TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    task_name       TEXT NOT NULL DEFAULT '',
    config_path     TEXT,
    learning_rate   REAL,
    batch_size      INTEGER,
    max_epochs      INTEGER,
    weight_decay    REAL,
    dropout         REAL,
    extra_hparams   TEXT,          -- JSON blob for any additional hyperparameters
    status          TEXT NOT NULL DEFAULT 'planned',  -- planned | running | completed | failed
    started_at      TEXT,
    completed_at    TEXT,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS experiment_results (
    result_id      TEXT PRIMARY KEY,
    experiment_id  TEXT NOT NULL,
    split_name     TEXT NOT NULL DEFAULT 'test',
    epoch          INTEGER,
    auroc          REAL,
    auprc          REAL,
    f1             REAL,
    balanced_accuracy REAL,
    sensitivity    REAL,
    specificity    REAL,
    loss           REAL,
    extra_metrics  TEXT,          -- JSON blob for additional metrics
    recorded_at    TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS notebook_entries (
    entry_id      TEXT PRIMARY KEY,
    experiment_id TEXT,           -- NULL = general observation not tied to a run
    entry_type    TEXT NOT NULL DEFAULT 'observation',  -- observation | failure | success | model_change | todo
    summary       TEXT NOT NULL,
    details       TEXT,
    created_at    TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
