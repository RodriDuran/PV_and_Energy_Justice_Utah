"""Tests of the benefit, neutral or cost label by tract."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.tract_label import tract_label


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "GEOID": ["a"] * 30 + ["b"] * 30 + ["c"] * 30,
            "value": np.concatenate(
                [rng.normal(50, 5, 30), rng.normal(-50, 5, 30), rng.normal(0, 50, 30)]
            ),
            "weight": 1.0,
        }
    )


def test_labels_follow_the_sign_and_the_spread():
    out = tract_label(_table(), draws=200).set_index("GEOID")
    assert out.loc["a", "label"] == "benefit"
    assert out.loc["b", "label"] == "cost"
    assert out.loc["c", "label"] == "neutral"
    assert out.loc["a", "probability_benefit"] == 1.0
    assert out.loc["b", "probability_cost"] == 1.0


def test_result_is_reproducible_with_the_seed():
    first = tract_label(_table(), draws=50, seed=3)
    second = tract_label(_table(), draws=50, seed=3)
    pd.testing.assert_frame_equal(first, second)


def test_weights_enter_the_mean_and_zero_weights_leave():
    t = pd.DataFrame(
        {"GEOID": ["a", "a", "a"], "value": [10.0, -10.0, 99.0], "weight": [3, 1, 0]}
    )
    out = tract_label(t, draws=20)
    assert out.loc[0, "mean"] == pytest.approx(5.0)
    assert out.loc[0, "dwellings"] == 2


def test_bad_arguments():
    with pytest.raises(ValueError):
        tract_label(_table(), draws=0)
    with pytest.raises(ValueError):
        tract_label(_table(), threshold=0.4)


def test_scenarios_that_disagree_give_neutral():
    from utah_ejpi.tract_label import combine_scenario_labels

    good = pd.DataFrame(
        {
            "GEOID": ["x", "y"],
            "mean": [5.0, 5.0],
            "probability_benefit": [1.0, 1.0],
            "probability_cost": [0.0, 0.0],
        }
    )
    bad = good.assign(mean=[-3.0, 4.0], probability_benefit=[0.0, 1.0])
    bad["probability_cost"] = [1.0, 0.0]
    out = combine_scenario_labels([good, bad]).set_index("GEOID")
    assert out.loc["x", "label"] == "neutral"
    assert out.loc["y", "label"] == "benefit"
    assert out.loc["x", "min_mean"] == -3.0
    with pytest.raises(ValueError):
        combine_scenario_labels([])


def test_combine_keeps_share_positive():
    from utah_ejpi.tract_label import combine_scenario_labels

    a = pd.DataFrame(
        {
            "GEOID": ["x"],
            "mean": [5.0],
            "probability_benefit": [1.0],
            "probability_cost": [0.0],
            "share_positive": [0.8],
        }
    )
    b = a.assign(share_positive=0.6)
    out = combine_scenario_labels([a, b])
    assert out["share_positive"].iloc[0] == pytest.approx(0.7)
