"""Small statistics helpers."""

from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Rate and Wilson 95% confidence interval for a proportion.

    Wilson is preferred over the simple "p ± 1.96·sqrt(p(1-p)/n)" interval because it
    stays inside [0, 1] and behaves well for small n and rates near 0% or 100%.
    """
    if n == 0:
        return 0.0, 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)
