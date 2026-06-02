from __future__ import annotations

import math
import wave
from array import array
from pathlib import Path

TARGET_SR = 16_000


def _downmix(samples: list[int], n_channels: int) -> list[float]:
    if n_channels == 1:
        return [float(x) for x in samples]
    mono = []
    for i in range(0, len(samples), n_channels):
        frame = samples[i : i + n_channels]
        mono.append(sum(frame) / len(frame))
    return mono


def _linear_resample(signal: list[float], orig_sr: int, target_sr: int) -> list[float]:
    if not signal or orig_sr == target_sr:
        return signal
    ratio = target_sr / float(orig_sr)
    out_len = max(1, int(round(len(signal) * ratio)))
    out = []
    for i in range(out_len):
        pos = i / ratio
        left = int(math.floor(pos))
        right = min(left + 1, len(signal) - 1)
        alpha = pos - left
        out.append((1 - alpha) * signal[left] + alpha * signal[right])
    return out


def load_mono_resampled(path: str, target_sr: int = TARGET_SR) -> tuple[list[float], int]:
    """Load a WAV file, convert to mono, resample, and peak-normalize.

    Uses Python stdlib only so tests can run without external audio libraries.
    """
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wav:
        n_channels = wav.getnchannels()
        sr = wav.getframerate()
        sampwidth = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is currently supported, got {sampwidth * 8}-bit")

    samples = array("h")
    samples.frombytes(frames)
    mono = _downmix(list(samples), n_channels)
    mono = _linear_resample(mono, sr, target_sr)

    peak = max((abs(x) for x in mono), default=0.0)
    if peak > 0:
        mono = [x / peak for x in mono]

    return mono, target_sr
