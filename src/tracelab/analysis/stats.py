"""Small statistics helpers."""

from __future__ import annotations

import math
import random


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


def paired_comparison(
    a: dict[str, list[float]], b: dict[str, list[float]], n: int = 10_000, seed: int = 0
) -> dict:
    """Compare two setups that ran the same tasks. Inputs: task id -> one value per episode.

    The task is the unit, not the episode, because repeats of one task are not independent.
    - 95% CI: bootstrap. Draw tasks at random with replacement, again and again, and look at how
      much the average difference moves.
    - p-value: sign-flip test. If the setups were equal, each task's difference could just as well
      have the other sign. How often does flipping signs at random give a gap this large?
      With one episode per task this asks the same question as McNemar's test.
    """
    tasks = sorted(a.keys() & b.keys())
    if not tasks:
        raise ValueError("The two setups have no task in common.")
    diffs = [sum(b[t]) / len(b[t]) - sum(a[t]) / len(a[t]) for t in tasks]
    k = len(diffs)
    rng = random.Random(seed)
    boot = sorted(sum(rng.choices(diffs, k=k)) / k for _ in range(n))
    observed = abs(sum(diffs))
    moved = [d for d in diffs if d]  # zeros never change the sum
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in moved)) >= observed - 1e-12
        for _ in range(n)
    )
    return {
        "n_tasks": k,
        "difference": sum(diffs) / k,
        "ci95": [boot[int(0.025 * n)], boot[int(0.975 * n) - 1]],
        "p_value": (extreme + 1) / (n + 1),
    }
