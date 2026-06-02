from __future__ import annotations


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
        try:
            import torchaudio
        except Exception as exc:  # pragma: no cover
            raise ImportError("torchaudio is required for LogMelSpec") from exc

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
        spec = self.mel(waveform)
        spec_db = self.to_db(spec)
        return spec_db
