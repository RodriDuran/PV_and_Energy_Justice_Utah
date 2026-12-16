"""Tests of the fit of the amplitude of the climate correction (no Internet)."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.climate_response import (
    apply_exponent,
    fit_exponent,
    leave_group_out_error,
    weighted_total_error,
)


def test_apply_exponent_clips_negative_factors():
    assert apply_exponent([-0.5, 0.0, 2.0], 2.0).tolist() == [0.0, 0.0, 4.0]


def test_fit_exponent_recovers_a_known_exponent():
    base = np.array([100.0, 300.0, 50.0, 80.0])
    factor = np.array([0.6, 1.4, 0.8, 1.2])
    a = fit_exponent(base, base * factor**1.7, factor, np.ones(4))
    assert a == pytest.approx(1.7, abs=0.01)


def test_fit_exponent_ignores_zero_weight_and_zero_base():
    base = np.array([100.0, 0.0, 100.0])
    factor = np.array([0.5, 0.5, 0.5])
    sim = np.array([25.0, 99.0, 99.0])
    a = fit_exponent(base, sim, factor, np.array([1.0, 1.0, 0.0]))
    assert a == pytest.approx(2.0, abs=0.01)


def test_fit_exponent_rejects_unequal_lengths_and_empty():
    with pytest.raises(ValueError, match="same length"):
        fit_exponent([1.0], [1.0, 2.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="no row"):
        fit_exponent([0.0], [1.0], [1.0], [1.0])


def _table():
    rows = []
    for building, county in enumerate(["a", "a", "b", "b", "c", "c"]):
        for shift, factor in ((-2.0, 0.8), (2.0, 1.2)):
            rows.append(
                {
                    "base": 100.0 + building,
                    "simulated": (100.0 + building) * factor**2,
                    "predicted_factor": factor,
                    "weight": 1.0,
                    "shift": shift,
                    "county": county,
                }
            )
    return pd.DataFrame(rows)


def test_leave_group_out_error_improves_when_the_amplitude_is_wrong():
    t = _table()
    out = leave_group_out_error(t, t["county"], two_exponents=False)
    assert out["error_fitted"].mean() < out["error_current"].mean() / 10
    two = leave_group_out_error(t, t["county"], two_exponents=True)
    assert two["error_fitted"].mean() < two["error_current"].mean() / 10


def test_weighted_total_error_is_the_error_of_the_weighted_total_change():
    table = pd.DataFrame(
        {
            "base": [10.0, 10.0, 10.0],
            "simulated": [5.0, 7.0, 0.0],
            "predicted_factor": [0.8, 0.8, 0.8],
            "weight": [1.0, 1.0, 0.0],
        }
    )
    assert weighted_total_error(table, "predicted_factor") == pytest.approx(0.2)


def test_weighted_total_error_skips_rows_without_base_or_factor():
    table = pd.DataFrame(
        {
            "base": [10.0, 0.0, 10.0],
            "simulated": [8.0, 3.0, 9.0],
            "predicted_factor": [0.8, 1.0, np.nan],
            "weight": [1.0, 1.0, 1.0],
        }
    )
    assert weighted_total_error(table, "predicted_factor") == 0.0
