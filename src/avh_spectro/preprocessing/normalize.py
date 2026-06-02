from __future__ import annotations


def peak_normalize(samples: list[float]) -> list[float]:
    peak = max((abs(x) for x in samples), default=0.0)
    if peak == 0:
        return samples
    return [x / peak for x in samples]
