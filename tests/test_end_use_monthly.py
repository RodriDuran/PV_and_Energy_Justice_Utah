"""Tests of the monthly energy by end use of each modeled dwelling."""

import doctest

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import end_use_monthly as em
from utah_ejpi import hourly as hr
from utah_ejpi.resstock import FUEL_COLUMNS

STEPS = 35040
SHIFT = 2
HEAT_KWH = "out.electricity.heating.energy_consumption..kwh"
COOL_KWH = "out.electricity.cooling.energy_consumption..kwh"
LIGHT_KWH = "out.electricity.lighting_interior.energy_consumption..kwh"
GAS_HOT_WATER = "out.natural_gas.hot_water.energy_consumption..kwh"
PV_KWH = "out.electricity.pv.energy_consumption..kwh"
HEAT_LOAD = "out.load.heating.energy_delivered..kbtu"
INDOOR = "out.indoor_temperature.conditioned_space..c"
OUTDOOR = "out.outdoor_air_drybulb_temp..c"
OCCUPANTS = "out.schedules.occupants"
GEOID = "49001000100"


def _write_series(path, heat=1.0, cool=0.5, light=0.25, hot_water=2.0, pv=-0.1):
    """One year of 15 minutes with constant hourly values (per hour)."""
    stamps = pd.date_range("2018-01-01 00:15", periods=STEPS, freq="15min")
    columns = {"timestamp": stamps}
    for names in FUEL_COLUMNS.values():
        for name in names:
            lacking = "hp_bkup" in name and ("propane" in name or "fuel_oil" in name)
            if not lacking:
                columns[name] = np.zeros(STEPS)
    columns[HEAT_KWH] = np.full(STEPS, heat / 4)
    columns[COOL_KWH] = np.full(STEPS, cool / 4)
    columns[LIGHT_KWH] = np.full(STEPS, light / 4)
    columns[GAS_HOT_WATER] = np.full(STEPS, hot_water / 4)
    columns[PV_KWH] = np.full(STEPS, pv / 4)
    columns[HEAT_LOAD] = np.full(STEPS, heat * 3.0 / 4)
    columns[INDOOR] = np.full(STEPS, 20.0)
    columns[OUTDOOR] = np.full(STEPS, 5.0)
    columns[OCCUPANTS] = np.ones(STEPS)
    pd.DataFrame(columns).to_parquet(path, index=False)


def _coefficients():
    return pd.DataFrame(
        {
            "GEOID": [GEOID, GEOID],
            "building_id": [1, 2],
            "coef": [0.25, 0.75],
            "coef_heating": [0.5, 0.75],
            "coef_cooling": [0.25, 0.375],
        }
    )


@pytest.fixture()
def series(tmp_path):
    folder = tmp_path / "series"
    folder.mkdir()
    _write_series(folder / "1-0.parquet")
    _write_series(folder / "2-0.parquet", heat=2.0, cool=0.0, hot_water=1.0)
    return folder


def test_docstring_examples_run():
    assert doctest.testmod(em).failed == 0


def test_every_end_use_has_one_group():
    groups = em.read_end_use_groups()
    assert groups["column"].is_unique
    assert (
        groups["group"]
        .isin(
            [
                "heating",
                "cooling",
                "hot_water",
                "cooking",
                "laundry",
                "dishwashing",
                "food_storage",
                "lighting",
                "ict",
                "other_appliances",
                "home_operation",
                "non_essential",
                "electric_vehicle",
                em.SOLAR_GROUP,
            ]
        )
        .all()
    )


def test_the_table_of_groups_covers_the_energy_columns_of_the_series(tmp_path):
    path = tmp_path / "one.parquet"
    _write_series(path)
    import pyarrow.parquet as pq

    energy = [
        hr.short_name(c)
        for c in hr.hourly_components(pq.read_schema(path).names)
        if c.endswith("..kwh")
    ]
    assert set(energy) <= set(em.read_end_use_groups()["column"])


def test_groups_table_rejects_repeated_end_uses_and_missing_columns(tmp_path):
    repeated = tmp_path / "repeated.csv"
    pd.DataFrame(
        {"fuel": ["electricity"] * 2, "end_use": ["heating"] * 2, "group": ["a", "b"]}
    ).to_csv(repeated, index=False)
    with pytest.raises(ValueError, match="more than one group"):
        em.read_end_use_groups(repeated)
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"fuel": ["electricity"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="lacks the columns"):
        em.read_end_use_groups(bad)


def test_months_add_the_hours_and_only_heating_and_cooling_get_the_factor(series):
    out = em.build_dwelling_monthly(_coefficients(), series, SHIFT)
    assert len(out) == 2 * 12
    one = out[out["building_id"] == 1].set_index("month")
    hours = pd.Series(
        [744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744],
        index=range(1, 13),
        dtype=float,
    )
    # factor of heating of dwelling 1: 0.5 / 0.25 = 2; cooling 0.25 / 0.25 = 1
    assert one["electricity_heating_kwh"].to_numpy() == pytest.approx(
        (hours * 1.0 * 2.0).to_numpy()
    )
    assert one["electricity_cooling_kwh"].to_numpy() == pytest.approx(
        (hours * 0.5).to_numpy()
    )
    assert one["electricity_lighting_interior_kwh"].to_numpy() == pytest.approx(
        (hours * 0.25).to_numpy()
    )
    assert one["natural_gas_hot_water_kwh"].sum() == pytest.approx(8760 * 2.0)
    assert one["electricity_pv_kwh"].sum() == pytest.approx(-8760 * 0.1)
    two = out[out["building_id"] == 2]
    assert two["electricity_heating_kwh"].sum() == pytest.approx(8760 * 2.0)


def test_the_weighted_mean_of_the_tract_is_the_annual_energy_of_its_profile(
    series, tmp_path
):
    coefficients = _coefficients()
    monthly = em.build_dwelling_monthly(coefficients, series, SHIFT)
    means = em.tract_monthly_means(monthly)
    assert len(means) == 12
    index = hr.build_tract_profiles(coefficients, series, tmp_path / "profiles", SHIFT)
    profile = hr.read_tract_profile(tmp_path / "profiles", index["GEOID"].iloc[0])
    by_month = hr.monthly_sums(
        profile, ["electricity_heating_kwh", "natural_gas_hot_water_kwh"]
    )
    assert means["electricity_heating_kwh"].to_numpy() == pytest.approx(
        by_month["electricity_heating_kwh"].to_numpy(), rel=1e-5
    )
    assert means["natural_gas_hot_water_kwh"].to_numpy() == pytest.approx(
        by_month["natural_gas_hot_water_kwh"].to_numpy(), rel=1e-5
    )


def test_groups_add_by_fuel_and_leave_the_solar_generation_out_by_default(series):
    monthly = em.build_dwelling_monthly(_coefficients(), series, SHIFT)
    grouped = em.group_monthly(monthly)
    assert "solar_generation_electricity_kwh" not in grouped
    assert grouped["heating_electricity_kwh"].equals(
        monthly["electricity_heating_kwh"]
    ) or np.allclose(
        grouped["heating_electricity_kwh"], monthly["electricity_heating_kwh"]
    )
    assert np.allclose(
        grouped["lighting_electricity_kwh"],
        monthly["electricity_lighting_interior_kwh"],
    )
    with_solar = em.group_monthly(monthly, include_solar=True)
    assert with_solar["solar_generation_electricity_kwh"].sum() < 0
    assert list(grouped.columns[:4]) == list(em.ID_COLUMNS)


def test_an_end_use_without_group_fails(series):
    groups = em.read_end_use_groups()
    groups = groups[groups["column"] != "electricity_lighting_interior_kwh"]
    with pytest.raises(ValueError, match="belong to no group"):
        em.build_dwelling_monthly(_coefficients(), series, SHIFT, groups=groups)
    monthly = em.build_dwelling_monthly(_coefficients(), series, SHIFT)
    with pytest.raises(ValueError, match="belong to no group"):
        em.group_monthly(monthly, groups)


def test_missing_series_and_incomplete_shape_fail(series, tmp_path):
    with pytest.raises(FileNotFoundError):
        em.build_dwelling_monthly(_coefficients(), tmp_path / "none", SHIFT)
    with pytest.raises(ValueError, match="shape needs"):
        em.build_dwelling_monthly(
            _coefficients(),
            series,
            SHIFT,
            tract_daily_temperature=pd.DataFrame(),
        )


def test_clock_shift_can_be_given_by_dwelling(series):
    out = em.build_dwelling_monthly(_coefficients(), series, {1: 2, 2: 0})
    assert len(out) == 24
    with pytest.raises(ValueError, match="No clock shift"):
        em.build_dwelling_monthly(_coefficients(), series, {1: 2})


def _seasonal_temperature():
    hours = np.arange(8760)
    day, hod = hours // 24, hours % 24
    return (
        8
        + 12 * np.sin(2 * np.pi * (day - 110) / 365)
        + 5 * np.sin(2 * np.pi * (hod - 9) / 24)
    )


def _write_seasonal_series(path, temperature):
    load = 2.0 * np.maximum(15.0 - temperature, 0)

    def quarter(hourly, divide=True):
        return np.repeat(np.roll(hourly, SHIFT), 4) / (4 if divide else 1)

    stamps = pd.date_range("2018-01-01 00:15", periods=STEPS, freq="15min")
    columns = {"timestamp": stamps}
    for names in FUEL_COLUMNS.values():
        for name in names:
            lacking = "hp_bkup" in name and ("propane" in name or "fuel_oil" in name)
            if not lacking:
                columns[name] = np.zeros(STEPS)
    columns[HEAT_KWH] = quarter(load / 3.0)
    columns[HEAT_LOAD] = quarter(load)
    columns[INDOOR] = quarter(np.full(8760, 20.0), divide=False)
    columns[OUTDOOR] = quarter(temperature, divide=False)
    columns[OCCUPANTS] = np.ones(STEPS)
    pd.DataFrame(columns).to_parquet(path, index=False)


def test_shape_by_temperature_moves_energy_between_months_and_keeps_the_year(tmp_path):
    folder = tmp_path / "series"
    folder.mkdir()
    temperature = _seasonal_temperature()
    _write_seasonal_series(folder / "1-0.parquet", temperature)
    daily = temperature.reshape(365, 24).mean(axis=1)
    tracts = pd.DataFrame([daily, daily - 8.0], index=["49001000100", "49001000200"])
    stations = pd.DataFrame([daily], index=["G4900010"])
    coefficients = pd.DataFrame(
        {
            "GEOID": ["49001000100", "49001000200"],
            "building_id": [1, 1],
            "coef": 1.0,
            "coef_heating": 1.0,
            "coef_cooling": 1.0,
        }
    )
    plain = em.build_dwelling_monthly(coefficients, folder, SHIFT)
    shaped = em.build_dwelling_monthly(
        coefficients,
        folder,
        SHIFT,
        tract_daily_temperature=tracts,
        station_daily_temperature=stations,
        dwelling_station={1: "G4900010"},
    )
    name = "electricity_heating_kwh"
    same = shaped[shaped["GEOID"] == "49001000100"][name].to_numpy()
    colder = shaped[shaped["GEOID"] == "49001000200"][name].to_numpy()
    original = plain[plain["GEOID"] == "49001000100"][name].to_numpy()
    assert same == pytest.approx(original, rel=1e-4, abs=1e-3)
    assert colder.sum() == pytest.approx(original.sum(), rel=1e-4)
    # a colder tract heats more in the shoulder months (October and April)
    assert colder[[3, 9]].sum() > original[[3, 9]].sum()


def test_wood_heating_is_the_heating_load_over_the_efficiency(series):
    out = em.build_dwelling_monthly(
        _coefficients(), series, SHIFT, wood_dwellings={1}, wood_efficiency=0.5
    )
    january = out[out["month"] == 1].set_index("building_id")
    expected = 744 * 3.0 * em.KWH_PER_KBTU / 0.5 * 2.0
    assert january.loc[1, "wood_heating_kwh"] == pytest.approx(expected, rel=1e-4)
    assert january.loc[2, "wood_heating_kwh"] == 0.0
    plain = em.build_dwelling_monthly(_coefficients(), series, SHIFT)
    assert "wood_heating_kwh" not in plain.columns


def test_wood_efficiency_must_be_positive(series):
    with pytest.raises(ValueError, match="efficiency"):
        em.build_dwelling_monthly(
            _coefficients(), series, SHIFT, wood_dwellings={1}, wood_efficiency=0.0
        )
