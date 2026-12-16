"""Tests of the rooftop photovoltaic potential of the modeled dwellings."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import rooftop_pv as pv


def _draw(n=20000, roof=100.0, size="small", flat=False, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    return pv.usable_module_area(
        np.full(n, roof), np.full(n, size), np.full(n, flat), rng, **kwargs
    )


def test_suitable_share_and_mean_area_follow_the_national_statistics():
    out = _draw()
    assert out["suitable"].mean() == pytest.approx(0.82, abs=0.01)
    assert out["module_area_m2"].mean() == pytest.approx(100 * 0.26 * 0.98, rel=0.02)


def test_each_class_uses_its_own_probability_and_area_share():
    medium = _draw(size="medium", roof=200.0)
    assert medium["suitable"].mean() == pytest.approx(0.99, abs=0.005)
    assert medium["module_area_m2"].mean() == pytest.approx(200 * 0.49 * 0.98, rel=0.02)
    large = _draw(size="large", roof=1000.0)
    assert large["module_area_m2"].mean() == pytest.approx(1000 * 0.66 * 0.98, rel=0.02)


def test_flat_roofs_use_the_flat_module_to_roof_ratio():
    out = _draw(flat=True)
    assert out["module_area_m2"].mean() == pytest.approx(100 * 0.26 * 0.70, rel=0.02)


def test_roofs_below_the_minimum_area_and_dwellings_without_roof_are_not_suitable():
    small = _draw(roof=20.0)
    assert (small["module_area_m2"] == 0.0).all()
    assert (small["suitable"] == 0.0).all()
    rng = np.random.default_rng(0)
    none = pv.usable_module_area(
        np.array([np.nan, 0.0]), np.array(["small", "small"]), np.zeros(2, bool), rng
    )
    assert none["module_area_m2"].tolist() == [0.0, 0.0]


def test_unknown_size_class_is_rejected_and_the_draw_is_reproducible():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="unknown size class"):
        pv.usable_module_area(
            np.array([100.0]), np.array(["huge"]), np.zeros(1, bool), rng
        )
    assert _draw(n=50, seed=3).equals(_draw(n=50, seed=3))


def test_custom_parameters_replace_the_defaults():
    out = _draw(
        probability={"small": 1.0},
        area_share={"small": 0.5},
        ratio={"pitched": 1.0, "flat": 1.0},
    )
    assert out["module_area_m2"].tolist() == pytest.approx([50.0] * len(out))
    assert (out["suitable"] == 1.0).all()


def test_effective_yield_weights_orientations_and_flat_roofs_use_south():
    y = pd.DataFrame({"south": [1.0, 2.0], "east": [0.5, 1.0], "west": [0.5, 1.0]})
    pitched, flat = pv.effective_hourly_yield(y)
    assert pitched.tolist() == pytest.approx([0.49 + 0.13 + 0.125, 0.98 + 0.26 + 0.25])
    assert flat.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="add up to 1"):
        pv.effective_hourly_yield(y, {"south": 0.5, "east": 0.2, "west": 0.2})


def test_size_system_takes_the_smaller_of_roof_and_consumption():
    out = pv.size_system(
        np.array([40.0, 40.0, 40.0]),
        np.array([2000.0, 20000.0, 0.0]),
        np.array([250.0, 250.0, 250.0]),
    )
    assert out["area_m2"].tolist() == [8.0, 40.0, 0.0]
    assert out["capacity_kw"].tolist() == pytest.approx([1.6, 8.0, 0.0])
    assert out["annual_kwh"].tolist() == [2000.0, 10000.0, 0.0]


def test_size_system_without_yield_gives_no_system():
    out = pv.size_system(np.array([40.0]), np.array([2000.0]), np.array([0.0]))
    assert out["area_m2"].tolist() == [0.0]


def test_pv_generation_adds_up_to_area_times_annual_yield():
    pitched = np.array([0.5, 1.0, 0.25])
    flat_yield = np.array([1.0, 2.0, 0.5])
    g = pv.pv_generation(
        np.array([10.0, 4.0]), np.array([False, True]), pitched, flat_yield
    )
    assert g.shape == (2, 3)
    assert g.sum(axis=1).tolist() == pytest.approx([10 * 1.75, 4 * 3.5])


def test_tract_summary_shares_coverage_and_flags():
    t = pd.DataFrame(
        {
            "GEOID": "a",
            "building_id": [1, 2, 3, 4],
            "weight": [1.0, 1.0, 1.0, 1.0],
            "suitable": [1.0, 1.0, 0.0, 0.0],
            "capacity_kw": [4.0, 2.0, 0.0, 0.0],
            "annual_kwh": [6000.0, 3000.0, 0.0, 0.0],
            "consumption_kwh": [6000.0, 6000.0, 6000.0, 6000.0],
        }
    )
    out = pv.tract_pv_summary(t, draws=50, min_buildings=2).iloc[0]
    assert out["no_roof_share"] == pytest.approx(0.5)
    assert out["mean_capacity_kw"] == pytest.approx(1.5)
    assert out["mean_annual_kwh"] == pytest.approx(2250.0)
    assert out["coverage"] == pytest.approx(9000.0 / 24000.0)
    assert out["no_roof_share_low"] <= out["no_roof_share"] <= out["no_roof_share_high"]
    assert bool(out["few_buildings"]) is False


def _seasonal(scale_jja=1.0):
    cols = ["kwh_m2_DJF", "kwh_m2_MAM", "kwh_m2_JJA", "kwh_m2_SON"]
    rows = []
    for site in ("a", "b"):
        for plane, k in (("roof_south", 1.0), ("roof_east", 0.8), ("roof_west", 0.8)):
            rows.append((site, plane, 10 * k, 20 * k, 30 * k * scale_jja, 40 * k))
    return pd.DataFrame(rows, columns=["site_id", "plane", *cols])


def test_season_scale_of_equal_periods_is_one():
    out = pv.season_scale(_seasonal(), _seasonal())
    assert np.allclose(out.to_numpy(), 1.0)


def test_season_scale_changes_only_the_season_that_changed():
    out = pv.season_scale(_seasonal(), _seasonal(1.2))
    assert np.allclose(out["pitched_JJA"], 1.2)
    assert np.allclose(out["flat_JJA"], 1.2)
    assert np.allclose(out[["pitched_DJF", "flat_SON"]].to_numpy(), 1.0)


def test_season_scale_rejects_missing_sites():
    with pytest.raises(ValueError):
        pv.season_scale(_seasonal(), _seasonal().query("site_id == 'a'"))


def test_scale_by_season_maps_months_to_seasons():
    months = np.arange(1, 13)
    out = pv.scale_by_season(
        np.ones((2, 12)), months, np.array([[1, 2, 3, 4], [2, 2, 2, 2]], dtype=float)
    )
    assert out[0].tolist() == [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1]
    assert (out[1] == 2).all()


def test_combine_seasonal_summaries_weights_by_years():
    a = pd.DataFrame(
        {"site_id": ["s", "t"], "plane": ["roof_south"] * 2, "kwh_m2": [10.0, 20.0]}
    )
    b = a.assign(kwh_m2=[40.0, 60.0])
    out = pv.combine_seasonal_summaries([a, b], [1, 3])
    assert out["kwh_m2"].tolist() == [32.5, 50.0]


def test_combine_seasonal_summaries_rejects_different_sites():
    a = pd.DataFrame({"site_id": ["s"], "plane": ["roof_south"], "kwh_m2": [1.0]})
    b = a.assign(site_id="t")
    with pytest.raises(ValueError, match="same sites"):
        pv.combine_seasonal_summaries([a, b], [1, 1])
    with pytest.raises(ValueError, match="one number"):
        pv.combine_seasonal_summaries([a], [1, 1])


def test_installed_price_summary_ignores_missing_prices_and_sizes():
    table = pd.DataFrame(
        {
            "state": ["UT", "UT", "UT", "UT", "CO"],
            "year": [2025] * 5,
            "total_installed_price": [30000.0, 24000.0, -1.0, 9000.0, 20000.0],
            "PV_system_size_DC": [10.0, 8.0, 5.0, -1.0, 5.0],
        }
    )
    out = pv.installed_price_summary(table, ["state", "year"])
    ut = out[out["state"] == "UT"].iloc[0]
    assert ut["systems"] == 2
    assert ut["p50"] == pytest.approx(3.0)
    assert ut["median_kw"] == pytest.approx(9.0)
    assert out[out["state"] == "CO"].iloc[0]["p50"] == pytest.approx(4.0)


def test_module_band_by_year_uses_the_band_around_the_median():
    table = pd.DataFrame(
        {
            "year": [2020] * 5 + [2021] * 3,
            "nameplate_capacity_module_1": [300.0, 320, 330, 340, 500, 400, 405, -1],
            "efficiency_module_1": [0.18, 0.19, 0.2, 0.2, 0.22, 0.21, 0.21, 0.2],
        }
    )
    out = pv.module_band_by_year(table).set_index("year")
    assert out.loc[2020, "band_systems"] == 3
    assert out.loc[2020, "module_power_w"] == 330.0
    assert out.loc[2020, "module_area_m2"] == pytest.approx(1.65)
    assert out.loc[2021, "systems"] == 2


def test_module_band_by_year_rejects_a_bad_width():
    with pytest.raises(ValueError):
        pv.module_band_by_year(pd.DataFrame(), half_width=1.5)
