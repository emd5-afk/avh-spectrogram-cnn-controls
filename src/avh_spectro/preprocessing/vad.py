from __future__ import annotations


def simple_energy_vad(samples: list[float], threshold: float = 0.02) -> list[bool]:
    return [abs(x) >= threshold for x in samples]
