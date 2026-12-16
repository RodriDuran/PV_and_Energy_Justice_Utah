"""Tests of the smoothing of the tracts toward an anchor (Fay and Herriot)."""

import numpy as np
import pytest

from utah_ejpi import smoothing as sm


def test_sampling_variance_is_the_squared_standard_error_of_the_interval():
    v = sm.sampling_variance(np.array([1.0, 0.0]), np.array([3.0, 0.0]))
    assert v[0] == pytest.approx((2.0 / (2 * 1.959964)) ** 2)
    assert v[1] == 0.0


def test_between_variance_is_moments_estimate_and_never_negative():
    y = np.array([1.0, -1.0, 3.0, -3.0])
    a = np.zeros(4)
    assert sm.between_variance(y, a, np.full(4, 1.0)) == pytest.approx(4.0)
    assert sm.between_variance(y, a, np.full(4, 100.0)) == 0.0


def test_between_variance_ignores_missing_values():
    y = np.array([1.0, np.nan, -1.0])
    assert sm.between_variance(y, np.zeros(3), np.array([0.0, 1.0, 0.0])) == 1.0
    assert np.isnan(sm.between_variance(np.array([np.nan]), np.zeros(1), np.zeros(1)))


def test_weights_are_between_zero_and_one_and_noisier_tracts_move_more():
    rng = np.random.default_rng(0)
    anchor = np.zeros(4000)
    truth = rng.normal(0.0, 1.0, 4000)
    sd = np.where(np.arange(4000) < 2000, 0.2, 2.0)
    y = truth + rng.normal(0.0, sd)
    out, s2 = sm.shrink_to_anchor(y, y - 1.96 * sd, y + 1.96 * sd, anchor)
    assert s2 == pytest.approx(1.0, abs=0.2)
    assert ((out["weight"] >= 0) & (out["weight"] <= 1)).all()
    assert out["weight"][:2000].mean() > out["weight"][2000:].mean()
    err_own = np.mean((y - truth) ** 2)
    err_mix = np.mean((out["center"].to_numpy() - truth) ** 2)
    assert err_mix < err_own


def test_interval_keeps_its_width_and_moves_with_the_center():
    y = np.array([0.0, 4.0, 2.0, 6.0])
    lo, hi = y - 1.0, y + 1.0
    out, _ = sm.shrink_to_anchor(y, lo, hi, np.full(4, 3.0))
    assert (out["high"] - out["low"]).round(9).tolist() == [2.0] * 4
    assert (out["center"] - out["low"]).round(9).tolist() == [1.0] * 4


def test_no_sampling_variance_keeps_the_estimate_and_no_signal_gives_the_anchor():
    y = np.array([0.0, 4.0])
    out, s2 = sm.shrink_to_anchor(y, y, y, np.full(2, 2.0))
    assert out["weight"].tolist() == [1.0, 1.0]
    assert out["center"].tolist() == [0.0, 4.0]
    noisy, s2 = sm.shrink_to_anchor(y, y - 10.0, y + 10.0, np.full(2, 2.0))
    assert s2 == 0.0
    assert noisy["weight"].tolist() == [0.0, 0.0]
    assert noisy["center"].tolist() == [2.0, 2.0]


def test_missing_estimates_stay_missing_and_fit_mask_limits_the_variance():
    y = np.array([1.0, np.nan, -1.0, 50.0])
    out, s2 = sm.shrink_to_anchor(
        y,
        y - 0.1,
        y + 0.1,
        np.zeros(4),
        fit=np.array([True, True, True, False]),
    )
    assert np.isnan(out.loc[1, "center"])
    assert s2 == pytest.approx(1.0, abs=0.01)
    assert out.loc[3, "weight"] == pytest.approx(1.0, abs=0.01)


def test_logit_transform_keeps_values_inside_zero_one_and_the_interval_ordered():
    y = np.array([0.02, 0.5, 0.97, 0.0])
    lo, hi = np.clip(y - 0.05, 0, 1), np.clip(y + 0.05, 0, 1)
    out, s2 = sm.shrink_to_anchor(y, lo, hi, np.full(4, 0.3), transform="logit")
    assert ((out["center"] > 0) & (out["center"] < 1)).all()
    assert (out["low"] <= out["center"]).all() and (out["center"] <= out["high"]).all()
    assert s2 >= 0.0


def test_log_transform_keeps_positive_values():
    y = np.array([0.2, 1.0, 5.0])
    out, _ = sm.shrink_to_anchor(y, y * 0.8, y * 1.2, np.full(3, 1.0), transform="log")
    assert (out["center"] > 0).all()


def test_unknown_transform_is_rejected():
    y = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="unknown transform"):
        sm.shrink_to_anchor(y, y, y, y, transform="sqrt")


def test_benchmark_restores_the_weighted_total_and_scales_the_others():
    c = np.array([1.0, 2.0, np.nan])
    w = np.array([1.0, 3.0, 5.0])
    scaled, low = sm.benchmark_to_total(c, w, 14.0, (np.array([0.5, 1.0, 9.0]),))
    assert np.nansum(scaled * w) == pytest.approx(14.0)
    assert low[1] == pytest.approx(1.0 * 14.0 / 7.0)
