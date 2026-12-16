"""Tests of the expected-year functions on small tables (no Internet)."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.energy_requirement import DegreeDaySensitivity
from utah_ejpi.expected_year import (
    climate_multipliers,
    company_level_summary,
    damped_multiplier,
    electricity_climate_ratio,
    gas_level_factor,
    level_factors,
    project_monthly,
    sales_per_customer,
    summarize_levels,
    window_mean,
)


def _line() -> DegreeDaySensitivity:
    return DegreeDaySensitivity("heating", 0.0, 1.0, np.eye(2), 10, 3, 1.0, 3.0)


def test_window_mean_averages_years():
    t = pd.DataFrame(
        {"id": list("aabb"), "year": [1, 2, 1, 2], "hdd": [10.0, 20.0, 30.0, 50.0]}
    )
    out = window_mean(t, [1, 2], ["hdd"])
    assert out["hdd"].tolist() == [15.0, 40.0]


def test_window_mean_missing_year_fails():
    t = pd.DataFrame({"id": ["a", "a", "b"], "year": [1, 2, 1], "hdd": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="every year"):
        window_mean(t, [1, 2], ["hdd"])


def test_damped_multiplier_keeps_one_and_scales():
    assert damped_multiplier([1.0], 0.3).tolist() == [1.0]
    assert damped_multiplier([1.5, 0.5], 0.0).tolist() == [1.0, 1.0]
    assert damped_multiplier([1.5], 1.0).tolist() == [1.5]


def test_climate_multipliers_same_climate_is_one():
    m, out = climate_multipliers(_line(), [1500.0, 2500.0], [1500.0, 2500.0], 0.8)
    assert np.allclose(m, 1.0)
    assert not out.any()


def test_climate_multipliers_flags_outside_range():
    _, out = climate_multipliers(_line(), [6000.0], [2000.0])
    assert out.tolist() == [True]


def test_electricity_ratio_only_heating_and_cooling_move():
    r = electricity_climate_ratio([100.0], [30.0], [10.0], [1.1], [0.8])
    assert r == pytest.approx((100 + 3 - 2) / 100)


def test_electricity_ratio_weights_and_groups():
    r = electricity_climate_ratio(
        [100.0, 100.0, 100.0],
        [40.0, 40.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.5, 1.5, 1.0],
        [1.0, 1.0, 1.0],
        weight=[1.0, 3.0, 5.0],
        groups=["a", "a", "b"],
    )
    assert r["a"] == pytest.approx(1.2)
    assert r["b"] == pytest.approx(1.0)


def test_sales_per_customer_handles_zero_customers():
    out = sales_per_customer([9000.0, 5.0], [1000.0, 0.0])
    assert out[0] == 9000.0
    assert np.isnan(out[1])


def test_level_factors_removes_the_climate():
    f = level_factors([8000.0, 8000.0], [8800.0, 8000.0], [1.1, 1.0])
    assert f.tolist() == pytest.approx([1.0, 1.0])
    g = level_factors([8000.0], [8800.0], [1.05], 1.0)
    assert g[0] == pytest.approx(1.1 / 1.05)


def test_level_factors_rejects_nonpositive():
    with pytest.raises(ValueError):
        level_factors([0.0], [1.0], [1.0])


def test_gas_level_factor_is_one_when_climate_explains_everything():
    f = gas_level_factor(20000.0, 19500.0, 3000.0, 2900.0, 5000.0)
    assert f == pytest.approx(1.0)


def test_gas_level_factor_rejects_impossible_climate():
    with pytest.raises(ValueError):
        gas_level_factor(100.0, 50.0, 3000.0, 0.0, 1.0e6)


def _monthly():
    return pd.DataFrame(
        {
            "electricity_heating_kwh": [10.0, 10.0],
            "electricity_cooling_kwh": [10.0, 10.0],
            "electricity_plug_loads_kwh": [10.0, 10.0],
            "electricity_pv_kwh": [5.0, 5.0],
            "natural_gas_heating_kwh": [100.0, 100.0],
            "natural_gas_hot_water_kwh": [50.0, 50.0],
            "propane_heating_kwh": [20.0, 20.0],
        }
    )


def test_project_monthly_applies_climate_then_level():
    out = project_monthly(_monthly(), [2.0, 1.0], [0.5, 1.0], [1.1, 1.0], 0.9)
    assert out.loc[0, "electricity_heating_kwh"] == pytest.approx(22.0)
    assert out.loc[0, "electricity_cooling_kwh"] == pytest.approx(5.5)
    assert out.loc[0, "electricity_plug_loads_kwh"] == pytest.approx(11.0)
    assert out.loc[0, "natural_gas_heating_kwh"] == pytest.approx(180.0)
    assert out.loc[0, "natural_gas_hot_water_kwh"] == pytest.approx(45.0)
    assert out.loc[0, "propane_heating_kwh"] == pytest.approx(40.0)


def test_project_monthly_keeps_panels_and_input():
    original = _monthly()
    out = project_monthly(original, [2.0, 2.0], [2.0, 2.0], [2.0, 2.0], 2.0)
    assert (out["electricity_pv_kwh"] == 5.0).all()
    assert (original["natural_gas_heating_kwh"] == 100.0).all()


def test_summarize_levels_mean_spread_and_error():
    out = summarize_levels([0.98, 1.02, 1.00, 1.00])
    assert out["mean"] == pytest.approx(1.0)
    assert out["sd"] == pytest.approx(0.0163299, abs=1e-6)
    assert out["se"] == pytest.approx(out["sd"] / 2.0)
    assert (out["min"], out["max"], out["n"]) == (0.98, 1.02, 4.0)


def test_summarize_levels_needs_two_years():
    with pytest.raises(ValueError):
        summarize_levels([1.0])


def _levels():
    return pd.DataFrame(
        {
            2019: [1.0, 0.9, 1.1, np.nan],
            2020: [1.1, 1.0, np.nan, np.nan],
            2021: [1.1, 1.0, np.nan, np.nan],
        },
        index=["a", "b", "c", "d"],
    )


def test_company_level_summary_uses_recent_mean_and_relative_deviation():
    out = company_level_summary(_levels(), [100.0] * 4, [2020, 2021], [2019], 2)
    assert out["source"].tolist() == ["company", "company", "relative", "state"]
    assert out.loc["a", "level_factor"] == pytest.approx(1.1)
    state = out.attrs["state_level"]
    assert state == pytest.approx(1.05)
    # state of the earlier years over the companies with recent data: 0.95
    assert out.loc["c", "level_factor"] == pytest.approx(state * 1.1 / 0.95)
    assert out.loc["d", "level_factor"] == pytest.approx(state)
    assert out.loc["a", "recent_years"] == 2


def test_company_level_summary_needs_one_company_with_recent_years():
    with pytest.raises(ValueError):
        company_level_summary(_levels(), [1.0] * 4, [2020, 2021], [2019], 3)
