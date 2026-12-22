import pytest

from tracelab.analysis.stats import paired_comparison, wilson_interval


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


def test_paired_comparison_finds_a_clear_difference():
    a = {f"t{i}": [0.0, 0.0] for i in range(30)}
    b = {f"t{i}": [1.0, 1.0] if i < 15 else [0.0, 0.0] for i in range(30)}
    r = paired_comparison(a, b, n=2000)
    assert r["difference"] == 0.5 and r["ci95"][0] > 0.25 and r["p_value"] < 0.01


def test_paired_comparison_of_equal_setups():
    a = {f"t{i}": [float(i % 2)] for i in range(30)}
    r = paired_comparison(a, a, n=500)
    assert r["difference"] == 0 and r["p_value"] == 1.0


def test_paired_comparison_matches_mcnemar_exact_test():
    # 10 tasks only B solves, 2 tasks only A solves: exact two-sided p = 0.0386.
    a = {f"t{i}": [1.0 if i in (10, 11) else 0.0] for i in range(40)}
    b = {f"t{i}": [1.0 if i < 10 else 0.0] for i in range(40)}
    assert abs(paired_comparison(a, b, n=20_000)["p_value"] - 0.0386) < 0.006


def test_repeats_do_not_count_as_more_tasks():
    one = paired_comparison({"a": [0.0], "b": [1.0]}, {"a": [1.0], "b": [1.0]}, n=500)
    many = paired_comparison(
        {"a": [0.0] * 50, "b": [1.0] * 50}, {"a": [1.0] * 50, "b": [1.0] * 50}, n=500
    )
    assert one == many
