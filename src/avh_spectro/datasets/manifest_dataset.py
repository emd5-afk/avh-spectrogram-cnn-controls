from __future__ import annotations

_VALID_TASKS = {"avh_vs_control", "hpsvq_binary", "hpsvq_3class"}


class AudioSegmentDataset:
    def __init__(self, manifest_csv: str, task: str = "avh_vs_control"):
        if task not in _VALID_TASKS:
            raise ValueError(f"Unknown task: {task!r}. Must be one of: {sorted(_VALID_TASKS)}")

        try:
            import pandas as pd
        except Exception as exc:  # pragma: no cover
            raise ImportError("pandas is required for AudioSegmentDataset") from exc

        self.pd = pd
        self.df = pd.read_csv(manifest_csv)
        self.task = task

        from avh_spectro.preprocessing.spectrograms import LogMelSpec

        self.spec = LogMelSpec()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            import torch
            import torchaudio
        except Exception as exc:  # pragma: no cover
            raise ImportError("torch and torchaudio are required for AudioSegmentDataset") from exc

        row = self.df.iloc[idx]
        waveform, _ = torchaudio.load(row["segment_path"])
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        x = self.spec(waveform)
        x = self._standardize(x)

        if self.task == "avh_vs_control":
            y = int(row["label"])
        elif self.task == "hpsvq_binary":
            y = int(row["hpsvq_binary_label"])
        elif self.task == "hpsvq_3class":
            y = int(row["hpsvq_3class_label"])
        else:
            raise ValueError(f"Unknown task: {self.task}")

        return x.float(), torch.tensor(y).long()

    @classmethod
    def _standardize(cls, x):
        mean = x.mean()
        std = x.std()
        epsilon = 1e-6
        return (x - mean) / (std + epsilon)
