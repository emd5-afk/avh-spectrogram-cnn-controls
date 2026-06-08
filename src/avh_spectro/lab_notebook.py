"""Lab notebook: log experiments, hyperparameters, results, and observations.

Intended usage during training exploration::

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
        weight_decay=0.0001,
        dropout=0.3,
    )
    nb.add_entry("Validation loss plateaued after epoch 12.", experiment_id=exp_id)
    nb.record_results(exp_id, split_name="val", epoch=12, auroc=0.82, f1=0.74)
    nb.finish_experiment(exp_id, status="completed")
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SCHEMA = """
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
    extra_hparams   TEXT,
    status          TEXT NOT NULL DEFAULT 'planned',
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
    extra_metrics  TEXT,
    recorded_at    TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS notebook_entries (
    entry_id      TEXT PRIMARY KEY,
    experiment_id TEXT,
    entry_type    TEXT NOT NULL DEFAULT 'observation',
    summary       TEXT NOT NULL,
    details       TEXT,
    created_at    TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
"""

_VALID_STATUSES = {"planned", "running", "completed", "failed"}
_VALID_ENTRY_TYPES = {"observation", "failure", "success", "model_change", "todo"}


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class LabNotebook:
    """Lightweight SQLite-backed lab notebook for CNN experiment tracking."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # ------------------------------------------------------------------
    # Experiment lifecycle
    # ------------------------------------------------------------------

    def start_experiment(
        self,
        experiment_name: str,
        model_name: str,
        task_name: str = "",
        config_path: str | None = None,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        weight_decay: float | None = None,
        dropout: float | None = None,
        extra_hparams: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> str:
        """Create a new experiment record and return its ``experiment_id``."""
        experiment_id = str(uuid.uuid4())
        extra_json = json.dumps(extra_hparams) if extra_hparams else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, experiment_name, model_name, task_name,
                    config_path, learning_rate, batch_size, max_epochs,
                    weight_decay, dropout, extra_hparams, status,
                    started_at, notes
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    experiment_id, experiment_name, model_name, task_name,
                    config_path, learning_rate, batch_size, max_epochs,
                    weight_decay, dropout, extra_json, "running",
                    _now_iso(), notes,
                ),
            )
        return experiment_id

    def finish_experiment(
        self,
        experiment_id: str,
        status: str = "completed",
        notes: str | None = None,
    ) -> None:
        """Mark an experiment as completed or failed."""
        if status not in _VALID_STATUSES:
            raise ValueError(f"status must be one of {_VALID_STATUSES}, got {status!r}")
        with self._connect() as conn:
            if notes is not None:
                conn.execute(
                    "UPDATE experiments SET status=?, completed_at=?, notes=? WHERE experiment_id=?",
                    (status, _now_iso(), notes, experiment_id),
                )
            else:
                conn.execute(
                    "UPDATE experiments SET status=?, completed_at=? WHERE experiment_id=?",
                    (status, _now_iso(), experiment_id),
                )

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def record_results(
        self,
        experiment_id: str,
        split_name: str = "test",
        epoch: int | None = None,
        auroc: float | None = None,
        auprc: float | None = None,
        f1: float | None = None,
        balanced_accuracy: float | None = None,
        sensitivity: float | None = None,
        specificity: float | None = None,
        loss: float | None = None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> str:
        """Save metric results for an experiment run and return the ``result_id``."""
        result_id = str(uuid.uuid4())
        extra_json = json.dumps(extra_metrics) if extra_metrics else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiment_results (
                    result_id, experiment_id, split_name, epoch,
                    auroc, auprc, f1, balanced_accuracy,
                    sensitivity, specificity, loss, extra_metrics, recorded_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    result_id, experiment_id, split_name, epoch,
                    auroc, auprc, f1, balanced_accuracy,
                    sensitivity, specificity, loss, extra_json, _now_iso(),
                ),
            )
        return result_id

    # ------------------------------------------------------------------
    # Notebook entries (observations, failures, model changes, etc.)
    # ------------------------------------------------------------------

    def add_entry(
        self,
        summary: str,
        entry_type: str = "observation",
        experiment_id: str | None = None,
        details: str | None = None,
    ) -> str:
        """Add a free-text notebook entry and return its ``entry_id``.

        ``entry_type`` should be one of: ``observation``, ``failure``,
        ``success``, ``model_change``, ``todo``.
        """
        if entry_type not in _VALID_ENTRY_TYPES:
            raise ValueError(f"entry_type must be one of {_VALID_ENTRY_TYPES}, got {entry_type!r}")
        entry_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO notebook_entries (entry_id, experiment_id, entry_type, summary, details, created_at)
                VALUES (?,?,?,?,?,?)
                """,
                (entry_id, experiment_id, entry_type, summary, details, _now_iso()),
            )
        return entry_id

    # ------------------------------------------------------------------
    # Queries / summary helpers
    # ------------------------------------------------------------------

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return all experiments ordered by start time (newest first)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY started_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_results(self, experiment_id: str) -> list[dict[str, Any]]:
        """Return all result rows for a given experiment."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_results WHERE experiment_id=? ORDER BY recorded_at",
                (experiment_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_entries(
        self,
        experiment_id: str | None = None,
        entry_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return notebook entries, optionally filtered by experiment or type."""
        query = "SELECT * FROM notebook_entries WHERE 1=1"
        params: list[Any] = []
        if experiment_id is not None:
            query += " AND experiment_id=?"
            params.append(experiment_id)
        if entry_type is not None:
            query += " AND entry_type=?"
            params.append(entry_type)
        query += " ORDER BY created_at"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> str:
        """Return a human-readable plain-text summary of all experiments."""
        experiments = self.list_experiments()
        if not experiments:
            return "No experiments recorded yet.\n"

        lines: list[str] = ["=== Lab Notebook Summary ===\n"]
        for exp in experiments:
            lines.append(
                f"[{exp['status'].upper()}] {exp['experiment_name']} "
                f"(id: {exp['experiment_id'][:8]}…)"
            )
            lines.append(
                f"  model={exp['model_name']}  task={exp['task_name']}  "
                f"lr={exp['learning_rate']}  batch={exp['batch_size']}  "
                f"epochs={exp['max_epochs']}"
            )
            if exp.get("config_path"):
                lines.append(f"  config: {exp['config_path']}")
            if exp.get("notes"):
                lines.append(f"  notes: {exp['notes']}")

            results = self.get_results(exp["experiment_id"])
            if results:
                lines.append("  Results:")
                for r in results:
                    parts = [f"    split={r['split_name']}"]
                    if r.get("epoch") is not None:
                        parts.append(f"epoch={r['epoch']}")
                    for metric in ("auroc", "auprc", "f1", "balanced_accuracy"):
                        if r.get(metric) is not None:
                            parts.append(f"{metric}={r[metric]:.4f}")
                    lines.append("  " + "  ".join(parts))

            entries = self.get_entries(experiment_id=exp["experiment_id"])
            if entries:
                lines.append("  Entries:")
                for e in entries:
                    lines.append(f"    [{e['entry_type']}] {e['summary']}")

            lines.append("")
        return "\n".join(lines)
