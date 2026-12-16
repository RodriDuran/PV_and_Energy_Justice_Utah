"""Tests of the recognition dimension (structural position of the households)."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import justice_recognition as jr


def _tables():
    est = pd.DataFrame(
        {"a": [20.0, 50.0, 0.0], "b": [100.0, 100.0, 0.0], "c": [10.0, 5.0, 0.0]},
        index=["x", "y", "z"],
    )
    moe = pd.DataFrame(
        {"a": [10.0, 12.0, 5.0], "b": [20.0, 20.0, 5.0], "c": [5.0, 5.0, 5.0]},
        index=["x", "y", "z"],
    )
    return est, moe


def test_proportion_is_over_the_universe_and_nan_without_universe():
    est, moe = _tables()
    out = jr.proportion_with_moe(est, moe, ["a"], ["b"])
    assert out["share"].tolist()[:2] == [0.2, 0.5]
    assert np.isnan(out["share"].iloc[2])
    assert out["universe"].tolist() == [100.0, 100.0, 0.0]
    assert (out["moe"].iloc[:2] > 0).all()


def test_proportion_adds_the_cells_of_the_group():
    est, moe = _tables()
    out = jr.proportion_with_moe(est, moe, ["a", "c"], ["b"])
    assert out["share"].iloc[0] == pytest.approx(0.3)
    expected_moe = np.sqrt(10.0**2 + 5.0**2) / 100.0
    assert out["moe"].iloc[0] <= expected_moe + 1e-9


def test_component_is_the_mean_of_percentile_ranks():
    s = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    assert jr.component_score(s).tolist() == pytest.approx([2 / 3] * 3)


def test_draws_have_no_spread_without_margin_and_are_reproducible():
    shares = pd.DataFrame({"a": [0.1, 0.5, 0.3]}, index=["x", "y", "z"])
    none = pd.DataFrame({"a": [0.0, 0.0, 0.0]}, index=shares.index)
    out = jr.draw_scores(shares, none, draws=5, seed=1)
    assert (out.nunique() == 1).all()
    wide = pd.DataFrame({"a": [0.2, 0.2, 0.2]}, index=shares.index)
    first = jr.draw_scores(shares, wide, draws=20, seed=3)
    assert first.equals(jr.draw_scores(shares, wide, draws=20, seed=3))
    assert first.nunique().max() > 1


def test_alpha_is_high_for_the_same_ranking_and_low_for_opposite_ones():
    up = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)})
    down = pd.DataFrame({"a": np.arange(10.0), "b": -np.arange(10.0)})
    assert jr.cronbach_alpha(up) == pytest.approx(1.0)
    assert jr.cronbach_alpha(down) < 0.1


def test_stability_is_one_for_identical_draws_and_lower_with_noise():
    central = pd.Series(np.arange(50.0), index=[f"t{i}" for i in range(50)])
    same = pd.DataFrame([np.arange(50.0)] * 4)
    assert jr.stability(central, same)["same_quintile"] == 1.0
    rng = np.random.default_rng(0)
    noisy = pd.DataFrame([np.arange(50.0) + rng.normal(0, 15, 50) for _ in range(4)])
    out = jr.stability(central, noisy)
    assert out["rank_correlation"] < 1.0
    assert out["same_quintile"] < 1.0
