"""Image scores for focus and correction climbs, from the pixels of one image.

Moved from asyncroscopy/agent_workflows/climb.py (notebooks 12 and 14) without
changing what they compute, so the ANALYSIS device can score a data key over MCP.

On the polycrystalline gold twin (2026-11-28 sweep, C1 from 0 to 100 nm),
edge_sharpness fell at every step. contrast rose again past 50 nm, and the FFT
resolution stopped changing past 5 nm: it reports the finest spot above the
noise, and a defocused probe still passes faint lattice spots.
"""

from __future__ import annotations

import numpy as np


def contrast(image) -> float:
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, [1, 99])
    clipped = np.clip(image, low, high)
    return float(np.std(clipped) / (abs(np.mean(clipped)) + 1e-12))


def edge_sharpness(image) -> float:
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, [1, 99])
    clipped = np.clip(image, low, high)
    normalized = clipped / (abs(np.mean(clipped)) + 1e-12)
    gradient_y, gradient_x = np.gradient(normalized)
    return float(np.sqrt(np.mean(gradient_x * gradient_x + gradient_y * gradient_y)))


def entropy(image, bins: int = 256) -> float:
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        return 0.0
    histogram, _ = np.histogram(np.clip(image, low, high), bins=bins, range=(low, high))
    probabilities = histogram[histogram > 0] / histogram.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)) / np.log2(bins))


SCORES = {"contrast": contrast, "edge_sharpness": edge_sharpness, "entropy": entropy}


def image_scores(image) -> dict[str, float]:
    """Every pixel score for one image."""
    return {name: score(image) for name, score in SCORES.items()}
