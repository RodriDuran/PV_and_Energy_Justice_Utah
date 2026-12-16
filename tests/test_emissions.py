"""Tests of the emission factors."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import emissions as em


def _table():
    rows = [
        {
            "scenario": "S",
            "t": t,
            "month": m,
            "hour": h,
            "lrmer_co2e": v,
            "lrmer_co2e_c": v / 2,
        }
        for t, v in ((2025, 200.0), (2030, 100.0))
        for m in range(1, 13)
        for h in range(24)
    ]
    return pd.DataFrame(rows)


def test_calendar_has_8760_hours():
    month, hour = em.hour_calendar()
    assert len(month) == 8760 and hour.max() == 23 and month.max() == 12


def test_fuel_factor_adds_precombustion():
    assert em.fuel_factor("natural_gas", True) > em.fuel_factor("natural_gas")
    with pytest.raises(KeyError):
        em.fuel_factor("coal")


def test_grid_factor_interpolates_and_converts_units():
    factor = em.grid_factor(_table(), "S", 2027.5)
    assert factor.shape == (8760,)
    assert np.allclose(factor, 0.15)
    assert np.allclose(em.grid_factor(_table(), "S", 2025, precombustion=False), 0.1)


def test_grid_factor_rejects_bad_requests():
    with pytest.raises(ValueError):
        em.grid_factor(_table(), "S", 2040)
    with pytest.raises(ValueError):
        em.grid_factor(_table(), "other", 2026)
    with pytest.raises(KeyError):
        em.grid_factor(_table(), "S", 2026, metric="x")


def test_profile_factor_weights_by_energy():
    assert em.profile_factor(
        np.array([1.0, 3.0]), np.array([0.2, 0.4])
    ) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        em.profile_factor(np.zeros(2), np.ones(2))


def test_gea_of_state(tmp_path):
    path = tmp_path / "map.csv"
    pd.DataFrame(
        {"State Abbr": ["UT", "UT", "ID", "ID"], "Cambium GEA": ["A", "A", "A", "B"]}
    ).to_csv(path, index=False)
    assert em.gea_of_state(path, "UT") == "A"
    with pytest.raises(ValueError):
        em.gea_of_state(path, "ID")


def test_ac_electricity_is_cooling_over_seer():
    from utah_ejpi import cooling_access as ca

    assert ca.ac_electricity_kwh([13.0, 26.0], 13.0).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        ca.ac_electricity_kwh([1.0], 0.0)
