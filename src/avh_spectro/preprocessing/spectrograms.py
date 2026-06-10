from __future__ import annotations

import numpy as np


class LogMelSpec:
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 160,
        n_mels: int = 128,
        f_min: float = 50.0,
        f_max: float = 8000.0,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max

        self._backend = "torchaudio"
        try:
            import torchaudio
        except Exception:
            self._backend = "librosa"
            self.mel = None
            self.to_db = None
        else:
            self.mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                f_min=f_min,
                f_max=f_max,
                power=2.0,
            )
            self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def __call__(self, waveform):
        if self._backend == "torchaudio":
            # Guard against short clips where reflect padding in STFT would fail.
            if waveform.shape[-1] < self.n_fft:
                try:
                    import torch.nn.functional as F
                except Exception as exc:  # pragma: no cover
                    raise ImportError("torch is required for torchaudio backend") from exc
                pad_right = self.n_fft - waveform.shape[-1]
                waveform = F.pad(waveform, (0, pad_right), mode="constant", value=0.0)

            spec = self.mel(waveform)
            spec_db = self.to_db(spec)
            return spec_db

        try:
            import librosa
            import torch
        except Exception as exc:  # pragma: no cover
            raise ImportError("librosa and torch are required when torchaudio is unavailable") from exc

        wav = waveform.squeeze(0).detach().cpu().numpy().astype(np.float32)
        mel = librosa.feature.melspectrogram(
            y=wav,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.f_min,
            fmax=self.f_max,
            power=2.0,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return torch.from_numpy(mel_db).unsqueeze(0)
