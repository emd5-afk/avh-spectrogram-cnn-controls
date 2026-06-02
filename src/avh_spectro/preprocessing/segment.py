from __future__ import annotations


def fixed_window_segments(total_samples: int, sample_rate: int, segment_seconds: int) -> list[tuple[int, int]]:
    window = segment_seconds * sample_rate
    if window <= 0:
        raise ValueError("segment_seconds must be > 0")
    segments = []
    for start in range(0, total_samples, window):
        end = min(total_samples, start + window)
        if end > start:
            segments.append((start, end))
    return segments
