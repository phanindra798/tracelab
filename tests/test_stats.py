import pytest

from tracelab.analysis.stats import wilson_interval


def test_wilson_known_values():
    p, lo, hi = wilson_interval(5, 10)
    assert p == 0.5
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)


def test_wilson_edges_stay_in_range():
    assert wilson_interval(0, 0) == (0.0, 0.0, 1.0)
    p, lo, hi = wilson_interval(10, 10)
    assert p == 1.0 and hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-3)
    p, lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
