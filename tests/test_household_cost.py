"""Tests of the monthly bill of each modeled dwelling and its split by end use."""

import doctest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import household_cost as hc
from utah_ejpi.energy_cost import (
    monthly_bill,
    read_assignment_table,
    read_tariff_table,
    read_tax_table,
)

DATA = Path(__file__).parent / "data"
DATE = "2026-11-18"


@pytest.fixture(scope="module")
def tariff():
    return read_tariff_table(DATA / "sample_tariff_components.csv")


@pytest.fixture(scope="module")
def taxes():
    return read_tax_table(DATA / "sample_tax_components.csv")


@pytest.fixture(scope="module")
def assignment():
    return read_assignment_table(DATA / "sample_assignment.csv")


def _monthly(geoid, building_id, heating, lighting, gas_heating=0.0, hot_water=0.0):
    months = np.arange(1, 13)
    return pd.DataFrame(
        {
            "GEOID": geoid,
            "building_id": building_id,
            "month": months,
            "coef": 1.0,
            "heating_electricity_kwh": heating,
            "lighting_electricity_kwh": lighting,
            "heating_natural_gas_kwh": gas_heating,
            "hot_water_natural_gas_kwh": hot_water,
        }
    )


def _run(monthly, assignment, tariff, taxes, classes=None, households=None, **kw):
    classes = classes or {1: "single_family", 2: "multi_family"}
    households = households or {"49001000100": 10.0, "49001000200": 20.0}
    return hc.household_bills(
        monthly,
        assignment,
        tariff,
        taxes,
        pd.Series(households),
        pd.Series(classes),
        tariff_date=DATE,
        **kw,
    )


def test_docstring_examples_run():
    assert doctest.testmod(hc).failed == 0


def test_the_bill_of_a_dwelling_is_the_bill_of_its_tariff(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=300.0, lighting=200.0)
    bills = _run(monthly, assignment, tariff, taxes)
    electricity = bills[bills["energy_type"] == "electricity"].set_index("month")
    for month in (1, 7):
        expected = monthly_bill(
            500.0,
            month,
            DATE,
            tariff,
            "rmp_sch1_2025",
            "electricity",
            taxes,
            "city_a",
            "single_family",
        )["total"].item()
        assert electricity.loc[month, "total"] == pytest.approx(expected)


def test_the_tiers_make_the_bill_of_the_mean_different_from_the_mean_bill(
    tariff, taxes, assignment
):
    low = _monthly("49001000100", 1, heating=0.0, lighting=100.0)
    high = _monthly("49001000100", 2, heating=0.0, lighting=900.0)
    both = pd.concat([low, high], ignore_index=True)
    both["coef"] = 0.5
    mean_of_bills = (
        _run(both, assignment, tariff, taxes)
        .query("energy_type == 'electricity' and month == 1")["total"]
        .mean()
    )
    mean_use = _monthly("49001000100", 1, heating=0.0, lighting=500.0)
    bill_of_mean = (
        _run(mean_use, assignment, tariff, taxes)
        .query("energy_type == 'electricity' and month == 1")["total"]
        .item()
    )
    assert mean_of_bills != pytest.approx(bill_of_mean, rel=1e-3)


def test_fixed_part_and_end_uses_add_up_to_the_bill(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=300.0, lighting=100.0)
    bills = _run(monthly, assignment, tariff, taxes)
    use_columns = [c for c in bills.columns if c.startswith("cost_")]
    assert bills["fixed"].add(bills["variable"]).to_numpy() == pytest.approx(
        bills["total"].to_numpy()
    )
    assert bills[use_columns].sum(axis=1).to_numpy() == pytest.approx(
        bills["variable"].to_numpy()
    )
    electricity = bills[bills["energy_type"] == "electricity"]
    # shares of the variable part follow the energy of each use: 300 and 100 kWh
    ratio = electricity["cost_heating"] / electricity["cost_lighting"]
    assert ratio.to_numpy() == pytest.approx(3.0)
    # the fixed part is the bill with no consumption: charge plus lifeline plus taxes
    assert (electricity["fixed"] > 0).all()


def test_a_dwelling_with_no_gas_pays_no_gas_fixed_charge(tariff, taxes, assignment):
    no_gas = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    with_gas = _monthly(
        "49001000100", 2, heating=100.0, lighting=100.0, gas_heating=500.0
    )
    both = pd.concat([no_gas, with_gas], ignore_index=True)
    bills = _run(both, assignment, tariff, taxes)
    gas = bills[bills["energy_type"] == "natural_gas"]
    assert gas[gas["building_id"] == 1]["total"].sum() == 0.0
    assert gas[gas["building_id"] == 2]["fixed"].gt(0).all()


def test_gas_is_billed_in_dekatherms(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, 0.0, 100.0, gas_heating=2930.7107)
    bills = _run(monthly, assignment, tariff, taxes)
    gas = bills[(bills["energy_type"] == "natural_gas") & (bills["month"] == 1)]
    expected = monthly_bill(
        10.0, 1, DATE, tariff, "dominion_gs_2018_10", "natural_gas", taxes, "city_a"
    )["total"].item()
    assert gas["total"].item() == pytest.approx(expected, rel=1e-6)


def test_a_tract_with_two_tariffs_splits_the_households(tariff, taxes, assignment):
    monthly = _monthly("49001000200", 1, heating=100.0, lighting=100.0).drop(
        columns=["heating_natural_gas_kwh", "hot_water_natural_gas_kwh"]
    )
    bills = _run(monthly, assignment, tariff, taxes)
    electricity = bills[(bills["energy_type"] == "electricity") & (bills["month"] == 1)]
    weights = electricity.set_index("tariff_id")["weight"]
    assert weights["rmp_sch1_2025"] == pytest.approx(20.0 * 0.6)
    assert weights["provo_sch1_2026"] == pytest.approx(20.0 * 0.4)


def test_solar_generation_is_netted_with_a_floor_in_the_electricity_billed(
    tariff, taxes, assignment
):
    monthly = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    monthly["solar_generation_electricity_kwh"] = -150.0
    net = _run(monthly, assignment, tariff, taxes)
    gross = _run(
        monthly.drop(columns="solar_generation_electricity_kwh"),
        assignment,
        tariff,
        taxes,
    )
    n = net[(net["energy_type"] == "electricity") & (net["month"] == 1)]
    g = gross[(gross["energy_type"] == "electricity") & (gross["month"] == 1)]
    assert n["kwh"].item() == pytest.approx(50.0)
    assert g["kwh"].item() == pytest.approx(200.0)
    assert n["total"].item() < g["total"].item()
    monthly["solar_generation_electricity_kwh"] = -1000.0
    floor = _run(monthly, assignment, tariff, taxes)
    assert floor[floor["energy_type"] == "electricity"]["kwh"].eq(0.0).all()


def test_annual_costs_are_the_household_weighted_mean_of_the_dwellings(
    tariff, taxes, assignment
):
    one = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    two = _monthly("49001000100", 2, heating=400.0, lighting=100.0)
    both = pd.concat([one, two], ignore_index=True)
    both["coef"] = np.where(both["building_id"] == 1, 0.75, 0.25)
    bills = _run(both, assignment, tariff, taxes)
    costs = hc.annual_tract_costs(bills)
    row = costs[costs["energy_type"] == "electricity"].iloc[0]
    yearly = (
        bills[bills["energy_type"] == "electricity"]
        .groupby("building_id")["total"]
        .sum()
    )
    assert row["total"] == pytest.approx(0.75 * yearly[1] + 0.25 * yearly[2])
    assert row["households"] == pytest.approx(10.0)
    assert row["share_real_tariff"] == pytest.approx(1.0)


def test_errors(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, 100.0, 100.0)
    classes = pd.Series({1: "single_family"})
    households = pd.Series({"49001000100": 10.0})
    with pytest.raises(ValueError, match="exactly one"):
        hc.household_bills(monthly, assignment, tariff, taxes, households, classes)
    with pytest.raises(ValueError, match="exactly one"):
        hc.household_bills(
            monthly,
            assignment,
            tariff,
            taxes,
            households,
            classes,
            year=2026,
            tariff_date=DATE,
        )
    stranger = _monthly("49999999999", 1, 100.0, 100.0)
    with pytest.raises(ValueError, match="without assignment"):
        hc.household_bills(
            stranger, assignment, tariff, taxes, households, classes, tariff_date=DATE
        )
    unknown = _monthly("49001000100", 9, 100.0, 100.0)
    with pytest.raises(ValueError, match="customer class"):
        hc.household_bills(
            unknown, assignment, tariff, taxes, households, classes, tariff_date=DATE
        )


def test_customer_class_follows_the_type_of_building():
    types = pd.Series(
        ["Single-Family Detached", "Single-Family Attached", "Mobile Home", "2 Unit"]
    )
    assert hc.customer_class_of(types).tolist() == [
        "single_family",
        "single_family",
        "single_family",
        "multi_family",
    ]


def _prices():
    return pd.DataFrame(
        {
            "energy_type": ["propane", "propane", "fuel_oil"],
            "year": [2018, 2024, 2018],
            "price_usd_per_mmbtu": [25.0, 30.0, 20.0],
        }
    )


def test_propane_and_fuel_oil_are_priced_by_the_energy_of_the_year(
    tariff, taxes, assignment
):
    monthly = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    monthly["heating_propane_kwh"] = 293.0710701
    monthly["hot_water_fuel_oil_kwh"] = 146.53553505
    bills = _run(monthly, assignment, tariff, taxes, fuel_prices=_prices())
    propane = bills[bills["energy_type"] == "propane"]
    fuel_oil = bills[bills["energy_type"] == "fuel_oil"]
    # 293.07 kWh is one million Btu: 2026 uses the last year of the table (2024)
    assert propane["total"].to_numpy() == pytest.approx(30.0)
    assert fuel_oil["total"].to_numpy() == pytest.approx(10.0)
    assert propane["fixed"].eq(0.0).all()
    assert propane["tax"].eq(0.0).all()
    assert propane["cost_heating"].to_numpy() == pytest.approx(30.0)
    assert propane["tier"].eq("state_average").all()
    only = monthly[["GEOID", "building_id", "month", "coef", "heating_propane_kwh"]]
    by_year = hc.household_bills(
        only,
        assignment,
        tariff,
        taxes,
        pd.Series({"49001000100": 10.0}),
        pd.Series({1: "single_family"}),
        year=2018,
        fuel_prices=_prices(),
    )
    assert by_year["total"].iloc[0] == pytest.approx(25.0)


def test_without_a_table_of_prices_those_fuels_are_left_out(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    monthly["heating_propane_kwh"] = 100.0
    bills = _run(monthly, assignment, tariff, taxes)
    assert "propane" not in set(bills["energy_type"])
    with pytest.raises(ValueError, match="lacks the columns"):
        _run(monthly, assignment, tariff, taxes, fuel_prices=pd.DataFrame())


def test_totals_by_tariff_are_the_sum_over_the_households(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=100.0, lighting=100.0)
    bills = _run(monthly, assignment, tariff, taxes)
    totals = hc.annual_totals_by_tariff(bills)
    row = totals[totals["energy_type"] == "electricity"].iloc[0]
    yearly = bills[bills["energy_type"] == "electricity"]["total"].sum()
    assert row["total"] == pytest.approx(yearly * 10.0)
    assert row["households"] == pytest.approx(10.0)
    assert row["revenue"] == pytest.approx(row["total"] - row["tax"])


def _arguments(tariff, taxes, assignment):
    return {
        "assignment": assignment,
        "tariff": tariff,
        "taxes": taxes,
        "tract_households": pd.Series({"49001000100": 10.0}),
        "customer_class": pd.Series({1: "single_family"}),
        "tariff_date": DATE,
    }


def test_bill_response_matches_a_direct_computation(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=300.0, lighting=200.0)
    arguments = _arguments(tariff, taxes, assignment)
    response = hc.bill_response(
        monthly,
        {"heating": ["heating_electricity_kwh"]},
        grid=(0.0, 1.0, 2.0),
        **arguments,
    )
    double = monthly.assign(heating_electricity_kwh=600.0)
    expected = hc.annual_tract_costs(hc.household_bills(double, **arguments))
    got = response[
        (response["scale"] == 2.0) & (response["energy_type"] == "electricity")
    ]["total"].item()
    assert got == pytest.approx(
        expected[expected["energy_type"] == "electricity"]["total"].item()
    )
    with pytest.raises(ValueError, match="contain 1.0"):
        hc.bill_response(
            monthly, {"heating": ["heating_electricity_kwh"]}, grid=(0, 2), **arguments
        )
    with pytest.raises(ValueError, match="not in the monthly"):
        hc.bill_response(monthly, {"x": ["nothing_kwh"]}, **arguments)


def test_interpolation_follows_the_curve_and_extends_its_last_segment():
    response = pd.DataFrame(
        {
            "scenario": "heating",
            "energy_type": "natural_gas",
            "GEOID": ["a", "a", "a", "b"],
            "scale": [0.0, 1.0, 2.0, 1.0],
            "total": [0.0, 500.0, 900.0, 80.0],
        }
    )
    ratios = pd.DataFrame(
        {"GEOID": ["a", "a", "c"], "draw": [0, 1, 0], "ratio": [1.5, 3.0, 1.0]}
    )
    out = hc.interpolate_bill_response(response, "heating", "natural_gas", ratios)
    assert out["total"].tolist() == pytest.approx([700.0, 1300.0, 0.0])


def test_dwelling_costs_average_the_tariff_splits_of_a_tract(tariff, taxes, assignment):
    monthly = _monthly("49001000200", 1, heating=100.0, lighting=100.0).drop(
        columns=["heating_natural_gas_kwh", "hot_water_natural_gas_kwh"]
    )
    bills = _run(monthly, assignment, tariff, taxes)
    out = hc.annual_dwelling_costs(bills)
    electricity = out[out["energy_type"] == "electricity"]
    assert len(electricity) == 1
    parts = bills[bills["energy_type"] == "electricity"]
    yearly = parts.groupby(["tariff_id", "weight"])["total"].sum().reset_index()
    expected = (yearly["total"] * yearly["weight"]).sum() / yearly["weight"].sum()
    assert electricity["total"].item() == pytest.approx(expected)
    assert electricity["weight"].item() == pytest.approx(yearly["weight"].sum())


def _monthly_for_gap():
    return pd.DataFrame(
        {
            "GEOID": ["a"] * 4 + ["b"] * 2,
            "building_id": [1, 1, 2, 2, 3, 3],
            "month": [1, 2, 1, 2, 1, 2],
            "coef": 0.5,
            "heating_natural_gas_kwh": [30.0, 10.0, 0.0, 0.0, 0.0, 0.0],
            "heating_electricity_kwh": [0.0, 0.0, 6.0, 2.0, 0.0, 0.0],
            "cooling_electricity_kwh": [0.0, 0.0, 4.0, 4.0, 0.0, 0.0],
        }
    )


def test_gap_energy_follows_the_shape_of_the_dwelling_and_its_fuel():
    gap = pd.DataFrame(
        {
            "heating_fuel_kwh": [40.0, 0.0, 0.0],
            "heating_electricity_kwh": [0.0, 16.0, 0.0],
            "cooling_electricity_kwh": [0.0, 8.0, 12.0],
        },
        index=[1, 2, 3],
    )
    out = hc.add_gap_energy(_monthly_for_gap(), gap)
    assert out["heating_natural_gas_kwh"].tolist()[:2] == [60.0, 20.0]
    assert out["heating_electricity_kwh"].tolist()[2:4] == [18.0, 6.0]
    assert out["cooling_electricity_kwh"].tolist()[2:4] == [8.0, 8.0]
    assert out["cooling_electricity_kwh"].tolist()[4:] == [6.0, 6.0]


def test_gap_energy_positive_only_leaves_the_energy_used_above_the_standard():
    gap = pd.DataFrame(
        {
            "heating_fuel_kwh": [-10.0],
            "heating_electricity_kwh": [0.0],
            "cooling_electricity_kwh": [0.0],
        },
        index=[1],
    )
    both = hc.add_gap_energy(_monthly_for_gap(), gap)
    positive = hc.add_gap_energy(_monthly_for_gap(), gap, positive_only=True)
    assert both["heating_natural_gas_kwh"].tolist()[:2] == [22.5, 7.5]
    assert positive["heating_natural_gas_kwh"].tolist()[:2] == [30.0, 10.0]


def test_largest_increase_finds_the_window_with_the_biggest_rise():
    prices = pd.Series(
        [10.0, 12.0, 11.0, 11.0, 16.5], index=[2000, 2001, 2002, 2003, 2004]
    )
    one, year_one = hc.largest_increase(prices)
    three, year_three = hc.largest_increase(prices, years=3)
    assert (round(one, 3), year_one) == (0.5, 2004)
    assert (round(three, 3), year_three) == (0.375, 2004)
    with pytest.raises(ValueError):
        hc.largest_increase(prices, years=5)


def test_end_use_costs_shares_the_variable_price_by_fuel():
    annual = pd.DataFrame(
        {
            "heating_natural_gas_kwh": [100.0, 0.0],
            "hot_water_natural_gas_kwh": [50.0, 10.0],
            "cooling_electricity_kwh": [10.0, 20.0],
            "heating_electricity_kwh": [0.0, 5.0],
        }
    )
    price = pd.DataFrame(
        {"price_natural_gas": [0.04, 0.05], "price_electricity": [0.1, 0.2]}
    )
    out = hc.end_use_costs(annual, price)
    assert out["cost_heating"].round(3).tolist() == [4.0, 1.0]
    assert out["cost_hot_water"].round(3).tolist() == [2.0, 0.5]
    assert out["cost_cooling"].round(3).tolist() == [1.0, 4.0]
    with pytest.raises(ValueError):
        hc.end_use_costs(annual.rename(columns={"cooling_electricity_kwh": "x"}), price)
    with pytest.raises(ValueError):
        hc.end_use_costs(annual, price[["price_natural_gas"]])


def test_scaling_a_fuel_price_scales_the_bill_of_its_users(tariff, taxes, assignment):
    monthly = _monthly("49001000100", 1, heating=0.0, lighting=100.0)
    monthly["heating_propane_kwh"] = 500.0
    base = _run(monthly, assignment, tariff, taxes, fuel_prices=_prices())
    scaled_prices = hc.scale_fuel_prices(_prices(), "propane", 0.6)
    scaled = _run(monthly, assignment, tariff, taxes, fuel_prices=scaled_prices)
    users = pd.MultiIndex.from_tuples([("49001000100", 1)])
    before = hc.mean_cost_of_users(base, "propane", users)
    after = hc.mean_cost_of_users(scaled, "propane", users)
    assert after == pytest.approx(0.6 * before)
    other = lambda b: b[b["energy_type"] == "electricity"]["total"].sum()  # noqa: E731
    assert other(scaled) == pytest.approx(other(base))


def test_mean_cost_of_users_counts_only_the_listed_dwellings(tariff, taxes, assignment):
    monthly = pd.concat(
        [
            _monthly("49001000100", 1, heating=0.0, lighting=100.0),
            _monthly("49001000100", 2, heating=0.0, lighting=100.0),
        ],
        ignore_index=True,
    )
    monthly["heating_propane_kwh"] = [500.0] * 12 + [1000.0] * 12
    monthly["coef"] = 0.5
    bills = _run(
        monthly,
        assignment,
        tariff,
        taxes,
        classes={1: "single_family", 2: "single_family"},
        fuel_prices=_prices(),
    )
    both = hc.mean_cost_of_users(bills, "propane")
    only_first = hc.mean_cost_of_users(
        bills, "propane", pd.MultiIndex.from_tuples([("49001000100", 1)])
    )
    assert only_first == pytest.approx(both * 2 / 3)


def test_price_scaling_rejects_bad_arguments():
    with pytest.raises(ValueError):
        hc.scale_fuel_prices(_prices(), "electricity", 0.5)
    with pytest.raises(ValueError):
        hc.scale_fuel_prices(_prices(), "propane", 0.0)
    with pytest.raises(ValueError):
        hc.scale_fuel_prices(_prices(), "wood", 0.5)
    with pytest.raises(ValueError):
        hc.mean_cost_of_users(
            pd.DataFrame(
                {
                    "GEOID": ["a"],
                    "building_id": [1],
                    "month": [1],
                    "energy_type": ["propane"],
                    "tariff_id": ["p"],
                    "tier": ["state_average"],
                    "weight": [1.0],
                    "kwh": [0.0],
                    "variable": [0.0],
                    "total": [0.0],
                }
            ),
            "propane",
        )


def test_blocks_of_tracts_give_the_same_annual_results(tariff, taxes, assignment):
    monthly = pd.concat(
        [
            _monthly("49001000100", 1, heating=300.0, lighting=200.0),
            _monthly("49001000200", 2, heating=100.0, lighting=400.0),
        ],
        ignore_index=True,
    ).drop(columns=["heating_natural_gas_kwh", "hot_water_natural_gas_kwh"])
    arguments = dict(
        assignment=assignment,
        tariff=tariff,
        taxes=taxes,
        tract_households=pd.Series({"49001000100": 10.0, "49001000200": 20.0}),
        customer_class=pd.Series({1: "single_family", 2: "multi_family"}),
        tariff_date=DATE,
    )
    whole = hc.annual_tract_costs(hc.household_bills(monthly, **arguments))
    for size, workers in ((1, 1), (5, 1), (1, 2)):
        blocks = hc.reduce_bills(
            monthly, {"costs": hc.annual_tract_costs}, size, workers, **arguments
        )["costs"]
        pd.testing.assert_frame_equal(
            blocks.sort_values(["GEOID", "energy_type"]).reset_index(drop=True),
            whole.sort_values(["GEOID", "energy_type"]).reset_index(drop=True),
        )
    with pytest.raises(ValueError):
        hc.reduce_bills(monthly, {}, 0, **arguments)


def test_monthly_change_is_limited_to_the_energy_used_and_keeps_other_dwellings():
    grouped = pd.DataFrame(
        {
            "GEOID": ["a", "a", "a", "a"],
            "building_id": [1, 1, 2, 2],
            "month": [1, 2, 1, 2],
            "coef": 1.0,
            "heating_natural_gas_kwh": [30.0, 10.0, 5.0, 5.0],
            "cooling_electricity_kwh": [0.0, 4.0, 0.0, 4.0],
            "lighting_electricity_kwh": [2.0, 2.0, 2.0, 2.0],
        }
    )
    change = pd.DataFrame(
        {
            "building_id": [1, 1],
            "month": [1, 2],
            "natural_gas": [-20.0, -40.0],
            "electricity": [3.0, -50.0],
        }
    )
    out = hc.add_monthly_change(grouped, change)
    assert out["scenario_natural_gas_kwh"].tolist() == [-20.0, -10.0, 0.0, 0.0]
    assert out["scenario_electricity_kwh"].tolist() == [3.0, -6.0, 0.0, 0.0]
    total_gas = out["heating_natural_gas_kwh"] + out["scenario_natural_gas_kwh"]
    assert (total_gas >= 0).all()
    assert "scenario_electricity_kwh" not in grouped.columns


def test_monthly_change_can_depend_on_the_tract():
    grouped = pd.DataFrame(
        {
            "GEOID": ["a", "b"],
            "building_id": [1, 1],
            "month": [1, 1],
            "coef": 1.0,
            "heating_natural_gas_kwh": [30.0, 30.0],
        }
    )
    change = pd.DataFrame(
        {
            "GEOID": ["a", "b"],
            "building_id": [1, 1],
            "month": [1, 1],
            "natural_gas": [-10.0, -20.0],
        }
    )
    out = hc.add_monthly_change(grouped, change)
    assert out["scenario_natural_gas_kwh"].tolist() == [-10.0, -20.0]
