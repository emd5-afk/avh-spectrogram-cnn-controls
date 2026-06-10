from __future__ import annotations

# Supported tasks and the manifest column they consume.
#
#   avh_vs_control   – binary AVH vs. control  (column: label, int)
#   dataset_source   – dataset provenance       (column: dataset_source_label, int)
#   hpsvq_binary     – Severe (>=26) vs. Non-Severe (<26)   (column: hpsvq_binary_label, int)
#   hpsvq_3class     – Mild/Moderate/Severe ordinal         (column: hpsvq_3class_label, int)
#   hpsvq_regression – continuous HPSVQ total score         (column: hpsvq_score, float)
#
_TASK_COLUMN = {
    "avh_vs_control": "label",
    "dataset_source": "dataset_source_label",
    "hpsvq_binary": "hpsvq_binary_label",
    "hpsvq_3class": "hpsvq_3class_label",
    "hpsvq_regression": "hpsvq_score",
}

# Tasks whose target is a floating-point scalar rather than a class index.
_REGRESSION_TASKS = {"hpsvq_regression"}


class AudioSegmentDataset:
    def __init__(self, manifest_csv: str, task: str = "avh_vs_control"):
        if task not in _TASK_COLUMN:
            raise ValueError(
                f"Unknown task: '{task}'. "
                f"Supported tasks: {sorted(_TASK_COLUMN.keys())}"
            )

        try:
            import pandas as pd
        except Exception as exc:  # pragma: no cover
            raise ImportError("pandas is required for AudioSegmentDataset") from exc

        self.pd = pd
        self.df = pd.read_csv(manifest_csv)
        self.task = task

        target_col = _TASK_COLUMN[task]
        if target_col not in self.df.columns:
            raise ValueError(
                f"Task '{task}' requires column '{target_col}' in manifest CSV, "
                f"but it was not found. Available columns: {list(self.df.columns)}"
            )

        from avh_spectro.preprocessing.spectrograms import LogMelSpec

        self.spec = LogMelSpec()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            import torch
        except Exception as exc:  # pragma: no cover
            raise ImportError("torch is required for AudioSegmentDataset") from exc

        row = self.df.iloc[idx]
        try:
            import torchaudio

            waveform, _ = torchaudio.load(row["segment_path"])
        except Exception:
            try:
                import soundfile as sf
            except Exception as exc:  # pragma: no cover
                raise ImportError(
                    "Either torchaudio or soundfile is required for AudioSegmentDataset"
                ) from exc

            samples, _ = sf.read(row["segment_path"], always_2d=True)
            samples = samples.mean(axis=1)
            waveform = torch.from_numpy(samples).float().unsqueeze(0)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        x = self.spec(waveform)
        x = self._standardize(x)

        target_col = _TASK_COLUMN[self.task]
        raw_target = row[target_col]

        if self.task in _REGRESSION_TASKS:
            y = torch.tensor(float(raw_target), dtype=torch.float32)
        else:
            y = torch.tensor(int(raw_target), dtype=torch.long)

        return x.float(), y

    @classmethod
    def _standardize(cls, x):
        mean = x.mean()
        std = x.std()
        epsilon = 1e-6
        return (x - mean) / (std + epsilon)
