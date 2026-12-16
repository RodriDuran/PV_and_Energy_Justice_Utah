"""Tests of the entry cost of panels, heat pumps and envelope measures."""

import doctest

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import investment_cost as ic


@pytest.fixture(scope="module")
def costs():
    return ic.read_package_table("investment_costs")


@pytest.fixture(scope="module")
def indices():
    return ic.read_package_table("price_indices")


@pytest.fixture(scope="module")
def rules():
    return ic.read_package_table("policy_rules")


@pytest.fixture(scope="module")
def cases():
    return ic.read_package_table("financing_cases")


def test_doctests():
    results = doctest.testmod(ic, optionflags=doctest.ELLIPSIS)
    assert results.failed == 0


def test_package_tables_carry_source_and_link(costs, indices, rules, cases):
    for table in (costs, indices, rules, cases, ic.read_package_table("pv_prices")):
        assert table["source"].notna().all()
        assert table["evidence_url"].str.startswith("http").all()


def test_unknown_table_raises():
    with pytest.raises(ValueError):
        ic.read_package_table("nothing")


def test_cost_value_duplicate_or_missing(costs):
    with pytest.raises(KeyError):
        ic.cost_value(costs, "missing")
    with pytest.raises(KeyError):
        ic.cost_value(pd.concat([costs, costs]), "pv_life_years")


def test_annuity_matches_closed_form_and_zero_rate():
    assert ic.annuity_factor(0.05, 10) == pytest.approx(0.1295045)
    assert ic.annuity_factor(0.0, 25) == pytest.approx(0.04)
    arr = ic.annuity_factor(np.array([0.0, 0.05]), np.array([10.0, 10.0]))
    assert arr[0] == pytest.approx(0.1) and arr[1] == pytest.approx(0.1295045)


def test_payment_pays_back_the_principal():
    pay = float(ic.annual_payment(10000.0, 0.07, 8, markup=0.3))
    balance = 13000.0
    for _ in range(8):
        balance = balance * 1.07 - pay
    assert balance == pytest.approx(0.0, abs=1e-6)


def test_index_ratio_unknown_year(indices):
    with pytest.raises(KeyError):
        ic.index_ratio(indices, "cpi_u", 1990, 2023)
    assert ic.index_ratio(indices, "cpi_u", 2018, 2018) == 1.0


def test_system_sized_in_whole_modules_by_roof_and_consumption():
    out = ic.size_system_by_modules(
        np.array([21.0, 21.0, 0.0, np.nan]),
        np.array([1e6, 3000.0, 1e6, 1e6]),
        np.array([250.0, 250.0, 250.0, 250.0]),
        2.0,
        400.0,
    )
    assert out["modules"].tolist() == [10.0, 6.0, 0.0, 0.0]
    assert out["capacity_kw"].tolist() == pytest.approx([4.0, 2.4, 0.0, 0.0])
    assert out["area_m2"].tolist() == [20.0, 12.0, 0.0, 0.0]


def test_system_rejects_non_positive_module():
    with pytest.raises(ValueError):
        ic.size_system_by_modules(np.ones(1), np.ones(1), np.ones(1), 0.0, 400.0)


def test_heat_pump_central_cost_is_the_median_of_sources_in_prices_of_the_year(
    costs, indices
):
    tons = np.array([2.0, 3.0, 4.0])
    c2018 = ic.heat_pump_gross_cost(tons, 2018, costs, indices)
    c2023 = ic.heat_pump_gross_cost(tons, 2023, costs, indices)
    c2026 = ic.heat_pump_gross_cost(tons, 2026, costs, indices)
    assert c2023[1] == pytest.approx(12200.0)
    assert np.all(np.diff(c2023) > 0.0) and np.all(c2026 > c2023)
    assert c2018[1] == pytest.approx(
        12200.0 * ic.index_ratio(indices, "cpi_u", 2023, 2018)
    )


def test_heat_pump_levels_are_ordered_and_origin_matters(costs, indices):
    tons = np.array([3.0])
    low = ic.heat_pump_gross_cost(tons, 2023, costs, indices, level="low")
    mid = ic.heat_pump_gross_cost(tons, 2023, costs, indices)
    high = ic.heat_pump_gross_cost(tons, 2023, costs, indices, level="high")
    assert low[0] == pytest.approx(6600.0) and high[0] == pytest.approx(20000.0)
    assert low[0] < mid[0] < high[0]
    propane = ic.heat_pump_gross_cost(
        tons, 2023, costs, indices, origin="propane_furnace"
    )
    assert propane[0] > mid[0]


def test_heat_pump_unknown_origin_or_level(costs, indices):
    with pytest.raises(ValueError):
        ic.heat_pump_gross_cost(np.ones(1), 2023, costs, indices, origin="x")
    with pytest.raises(ValueError):
        ic.heat_pump_gross_cost(np.ones(1), 2023, costs, indices, level="x")


def test_envelope_cost_by_measure(costs, indices):
    areas = {"attic": np.array([1000.0]), "air": np.array([2000.0])}
    out = ic.envelope_gross_cost(areas, 2023, costs, indices)
    assert list(out.columns) == ["attic", "air", "total"]
    assert out["attic"].iloc[0] == pytest.approx(
        1000.0 * (0.017857 * 49 + 0.136) * 1.8060413354531
    )
    assert out["air"].iloc[0] == pytest.approx(2000.0 * (0.867979 * 0.5 + 0.298))
    assert out["total"].iloc[0] == pytest.approx(
        out["attic"].iloc[0] + out["air"].iloc[0]
    )
    high = ic.envelope_gross_cost(areas, 2023, costs, indices, level="high")
    low = ic.envelope_gross_cost(areas, 2023, costs, indices, level="low")
    assert low["total"].iloc[0] < out["total"].iloc[0] < high["total"].iloc[0]


def test_envelope_cost_follows_prices_of_the_year(costs, indices):
    areas = {"attic": np.array([1000.0])}
    a = ic.envelope_gross_cost(areas, 2018, costs, indices)["total"].iloc[0]
    b = ic.envelope_gross_cost(areas, 2026, costs, indices)["total"].iloc[0]
    assert b / a == pytest.approx(ic.index_ratio(indices, "cpi_u", 2018, 2026))


def test_envelope_unknown_level(costs, indices):
    with pytest.raises(ValueError):
        ic.envelope_gross_cost({}, 2023, costs, indices, level="x")


def test_credits_follow_the_rules_of_the_year(rules):
    gross = np.array([39146.0])
    y2018 = ic.credit_amounts(gross, 2018, "pv", rules)
    y2023 = ic.credit_amounts(gross, 2023, "pv", rules)
    y2026 = ic.credit_amounts(gross, 2026, "pv", rules)
    assert y2018["federal_credit"].iloc[0] == pytest.approx(11743.8)
    assert y2018["state_credit"].iloc[0] == 1600.0
    assert y2023["state_credit"].iloc[0] == 400.0
    assert (
        y2026["federal_credit"].iloc[0] == 0.0 and y2026["state_credit"].iloc[0] == 0.0
    )
    net = ic.net_entry_cost(gross, y2023)
    assert net[0] == pytest.approx(27002.2, abs=0.1)


def test_credit_caps_of_heat_pump_and_missing_rule(rules):
    out = ic.credit_amounts(np.array([6880.0, 1000.0]), 2023, "heat_pump", rules)
    assert out["federal_credit"].tolist() == [2000.0, 300.0]
    none = ic.credit_amounts(np.array([6880.0]), 2026, "heat_pump", rules)
    assert none["federal_credit"].iloc[0] == 0.0
    assert ic.credit_amounts(np.array([6880.0]), 2018, "heat_pump", rules)[
        "federal_credit"
    ].tolist() == [300.0]


def test_envelope_credit_of_2018_pays_on_the_eligible_cost_up_to_the_cap(rules):
    gross = np.array([3000.0, 9000.0])
    whole = ic.credit_amounts(gross, 2018, "envelope", rules)["federal_credit"]
    assert whole.tolist() == [300.0, 500.0]
    half = ic.credit_amounts(gross, 2018, "envelope", rules, gross * 0.5)
    assert half["federal_credit"].tolist() == [150.0, 450.0]
    assert ic.credit_amounts(gross, 2023, "envelope", rules)["federal_credit"].iloc[
        0
    ] == pytest.approx(900.0)


def test_joint_credit_cap_scales_both_credits(rules):
    a, b = ic.joint_credit_cap(
        np.array([500.0, 100.0]),
        np.array([300.0, 100.0]),
        2018,
        "envelope_heat_pump",
        rules,
    )
    assert (a + b).tolist() == pytest.approx([500.0, 200.0])
    assert a[0] == pytest.approx(500.0 * 500.0 / 800.0)
    c, d = ic.joint_credit_cap(
        np.array([500.0]), np.array([300.0]), 2023, "envelope_heat_pump", rules
    )
    assert c[0] + d[0] == 800.0


def test_net_cost_never_negative():
    assert ic.net_entry_cost(
        np.array([100.0]), [np.array([80.0]), np.array([50.0])]
    ).tolist() == [0.0]


def test_financing_cases(cases):
    mort = ic.financing_payment(
        np.array([10000.0]), 2026, "mortgage", "envelope", cases
    )
    assert mort["term_years"].iloc[0] == 30.0 and mort["rate"].iloc[0] == pytest.approx(
        0.06587
    )
    cash = ic.financing_payment(
        np.array([10000.0]), 2026, "cash", "pv", cases, life_years=30.0
    )
    assert cash["payment"].iloc[0] == pytest.approx(
        10000.0 * ic.annuity_factor(0.02, 30.0)
    )
    high = ic.financing_payment(
        np.array([10000.0]), 2023, "solar_loan_high", "pv", cases
    )
    assert high["markup"].iloc[0] == 0.3 and high["term_years"].iloc[0] == 8.0


def test_financing_errors(cases):
    with pytest.raises(ValueError):
        ic.financing_payment(np.ones(1), 2026, "mortgage", "pv", cases)
    with pytest.raises(ValueError):
        ic.financing_payment(np.ones(1), 2026, "cash", "pv", cases)


def test_balance_can_be_negative():
    assert ic.net_annual_balance(np.array([-10.0]), np.array([5.0]))[0] == -15.0


def test_burden_by_decile_orders_by_income_and_thresholds():
    income = np.arange(1, 101, dtype=float) * 1000.0
    cost = np.full(100, 5000.0)
    out = ic.entry_burden_by_decile(cost, income)
    assert out["decile"].tolist() == list(range(1, 11))
    assert out["median_share"].is_monotonic_decreasing
    assert out["share_above_0.25"].iloc[0] == 1.0
    assert out["share_above_0.1"].iloc[-1] == 0.0
    weighted = ic.entry_burden_by_decile(cost, income, weights=np.ones(100) * 3.0)
    assert weighted["median_share"].tolist() == out["median_share"].tolist()
    skipped = ic.entry_burden_by_decile(np.array([1.0, 1.0]), np.array([0.0, np.nan]))
    assert skipped.empty


def test_heat_pump_origin_maps_resstock_systems():
    systems = pd.Series(
        [
            "Natural Gas Fuel Furnace",
            "Natural Gas Shared Heating",
            "Natural Gas Fuel Wall/Floor Furnace",
            "Electricity Electric Furnace",
            "Electricity Baseboard",
            "Electricity ASHP",
            "Propane Fuel Boiler",
            "Other Fuel Fuel Boiler",
            "None",
        ]
    )
    out = ic.heat_pump_origin(systems)
    assert out.iloc[:8].tolist() == [
        "natural_gas_furnace",
        "natural_gas_boiler",
        "natural_gas_furnace",
        "electric_furnace",
        "electric_unit_heater",
        "heat_pump",
        "propane_furnace",
        "wood_stove",
    ]
    assert pd.isna(out.iloc[8])
    assert set(out.dropna()) <= set(ic.HEAT_PUMP_ORIGINS)


def test_dwelling_with_a_heat_pump_has_no_switching_cost(costs, indices):
    tons = np.array([3.0])
    own = ic.heat_pump_gross_cost(tons, 2023, costs, indices, origin="heat_pump")
    gas = ic.heat_pump_gross_cost(tons, 2023, costs, indices)
    switching = ic.cost_value(costs, "switching_natural_gas_furnace_to_ashp_mountain")
    assert gas[0] - own[0] == pytest.approx(
        switching * ic.index_ratio(indices, "cpi_u", 2022, 2023)
    )


def test_envelope_drivers_can_vary_by_dwelling_and_air_sealing_has_two_classes(
    costs, indices
):
    areas = {"air": np.array([1000.0, 1000.0]), "attic": np.array([500.0, 500.0])}
    out = ic.envelope_gross_cost(
        areas,
        2023,
        costs,
        indices,
        attic_r=np.array([19.0, 38.0]),
        air_reduction=np.array([0.3, 0.6]),
    )
    assert out["attic"].iloc[1] > out["attic"].iloc[0]
    assert out["air"].iloc[0] == pytest.approx(1000.0 * (0.894236 * 0.3 + 0.227))
    assert out["air"].iloc[1] == pytest.approx(1000.0 * (0.867979 * 0.6 + 0.298))


def test_heat_pump_size_is_limited_to_the_range_of_the_database(costs, indices):
    sizes = np.array([0.5, 1.5, 5.0, 10.0])
    out = ic.heat_pump_gross_cost(sizes, 2023, costs, indices)
    assert out[0] == out[1] and out[2] == out[3] and out[2] > out[1]


def test_rebates_pay_by_heating_and_never_exceed_cost():
    rebates = ic.read_package_table("utility_rebates")
    heating = np.array(["electric", "gas", "other", "gas"])
    cooling = np.array(["none", "electric", "electric", "none"])
    qty = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    cost = np.array([2000.0, 2000.0, 2000.0, 100.0])
    out = ic.utility_rebate_amounts(rebates, 2018, "attic", qty, heating, cooling, cost)
    assert out[0] == pytest.approx(650.0)
    assert out[1] == pytest.approx(350.0)
    assert out[2] == pytest.approx(100.0)
    assert out[3] == pytest.approx(100.0)


def test_rebates_cap_and_flat_parts_and_missing_rows():
    rebates = ic.read_package_table("utility_rebates")
    air = ic.utility_rebate_amounts(
        rebates,
        2018,
        "air_sealing",
        np.array([10000.0]),
        np.array(["gas"]),
        np.array(["none"]),
        np.array([5000.0]),
    )
    assert air[0] == pytest.approx(850.0)
    none = ic.utility_rebate_amounts(
        rebates,
        2018,
        "heat_pump_conversion_other",
        np.array([1.0]),
        np.array(["gas"]),
        np.array(["none"]),
        np.array([9000.0]),
        providers=("rocky_mountain_power", "gas_company"),
    )
    assert none[0] == 0.0
    municipal = ic.utility_rebate_amounts(
        rebates,
        2018,
        "heat_pump_conversion_other",
        np.array([1.0]),
        np.array(["gas"]),
        np.array(["none"]),
        np.array([9000.0]),
        providers=("uamps",),
    )
    assert municipal[0] == 400.0
    flat = ic.utility_rebate_amounts(
        rebates,
        2018,
        "heat_pump_conversion_ducted",
        np.array([1.0]),
        np.array(["electric"]),
        np.array(["none"]),
        np.array([9000.0]),
        providers=("rocky_mountain_power",),
    )
    assert flat[0] == 750.0


def test_all_rebate_rows_have_sources():
    rebates = ic.read_package_table("utility_rebates")
    assert rebates["source"].notna().all()
    assert rebates["evidence_url"].str.startswith("http").all()


def test_pv_price_table_has_three_levels_per_year_in_order():
    prices = ic.read_package_table("pv_prices")
    for year, group in prices.groupby("year"):
        by_level = group.set_index("level")["usd_per_watt"]
        assert by_level["low"] < by_level["central"] < by_level["high"], year
    assert set(prices["year"]) == {2018, 2023, 2026}


def test_module_of_year_reads_the_package_table():
    module = ic.module_of_year(2023)
    assert module["power_w"] == 400.0
    assert module["area_m2"] == pytest.approx(
        module["power_w"] / 1000 / 0.208, rel=0.01
    )


def test_module_of_year_rejects_a_year_without_module():
    with pytest.raises(ValueError):
        ic.module_of_year(2020)


def test_module_table_rises_with_the_year_and_has_sources():
    table = ic.read_package_table("pv_modules")
    assert table["module_power_w"].is_monotonic_increasing
    assert table["evidence_url"].str.startswith("https://").all()
    assert (table["data_year"] <= table["year"]).all()


def test_duct_insulation_costs_the_database_price_of_the_installed_r_value(
    costs, indices
):
    out = ic.envelope_gross_cost(
        {"duct_insulation": np.array([600.0, 0.0])},
        2023,
        costs,
        indices,
        duct_insulation_r=np.array([8.0, 8.0]),
    )
    assert out["duct_insulation"].iloc[0] == pytest.approx(
        600.0 * (0.163885 * 8 + 1.169445) * 3.58
    )
    assert out["duct_insulation"].iloc[1] == 0.0
    high = ic.envelope_gross_cost(
        {"duct_insulation": np.array([600.0])},
        2023,
        costs,
        indices,
        level="high",
    )
    assert high["duct_insulation"].iloc[0] > out["duct_insulation"].iloc[0]


def test_central_ac_cost_matches_the_database_regression(costs, indices):
    cost = ic.central_ac_gross_cost(np.array([3.0]), 13.0, 2023, costs, indices)
    assert cost[0] == pytest.approx(4241.0, abs=1.0)
    low = ic.central_ac_gross_cost(np.array([3.0]), 13.0, 2023, costs, indices, "low")
    high = ic.central_ac_gross_cost(np.array([3.0]), 13.0, 2023, costs, indices, "high")
    assert low[0] == pytest.approx(2544.0, abs=1.0)
    assert high[0] == pytest.approx(5937.0, abs=1.0)


def test_central_ac_cost_grows_with_size_and_efficiency(costs, indices):
    sizes = ic.central_ac_gross_cost(np.array([2.0, 3.0]), 13.0, 2023, costs, indices)
    assert sizes[1] - sizes[0] == pytest.approx(328.276825 * 1.5, rel=1e-6)
    better = ic.central_ac_gross_cost(np.array([2.0]), 14.0, 2023, costs, indices)
    assert better[0] - sizes[0] == pytest.approx(594.74 * 1.5, rel=1e-6)


def test_central_ac_cost_brings_sizes_and_checks_the_range(costs, indices):
    small, edge = ic.central_ac_gross_cost(
        np.array([0.5, 1.5]), 13.0, 2023, costs, indices
    )
    assert small == edge
    with pytest.raises(ValueError):
        ic.central_ac_gross_cost(np.array([2.0]), 10.0, 2023, costs, indices)
    with pytest.raises(ValueError):
        ic.central_ac_gross_cost(np.array([2.0]), 13.0, 2023, costs, indices, "x")


def test_central_ac_size_follows_the_area_and_the_range(costs):
    tons = ic.central_ac_tons(np.array([500.0, 2000.0, 20000.0]), costs)
    assert tons[0] == 1.5
    assert tons[1] == pytest.approx(1.074 + 0.5442 * 2.0)
    assert tons[2] == 5.0
    raw = ic.central_ac_tons(np.array([500.0]), costs, clip=False)
    assert raw[0] < 1.5


def test_utility_rebates_filter_by_provider():
    table = pd.DataFrame(
        {
            "year": [2018, 2018],
            "measure": ["wall", "wall"],
            "heating": ["electric", "gas"],
            "cooling": ["any", "any"],
            "provider": ["rocky_mountain_power", "gas_company"],
            "flat_usd": [0.0, 0.0],
            "per_sqft_usd": [0.65, 0.30],
            "cap_usd": [np.nan, np.nan],
        }
    )
    heat = np.array(["electric", "gas"])
    cool = np.array(["none", "none"])
    qty = np.array([100.0, 100.0])
    cost = np.array([1000.0, 1000.0])
    both = ic.utility_rebate_amounts(table, 2018, "wall", qty, heat, cool, cost)
    electric = ic.utility_rebate_amounts(
        table, 2018, "wall", qty, heat, cool, cost, providers=("rocky_mountain_power",)
    )
    gas = ic.utility_rebate_amounts(
        table, 2018, "wall", qty, heat, cool, cost, providers=("gas_company",)
    )
    assert both.tolist() == [65.0, 30.0]
    assert electric.tolist() == [65.0, 0.0]
    assert gas.tolist() == [0.0, 30.0]


def test_duct_insulation_addition_rows_of_2018_complete_the_manual_amounts():
    rebates = ic.read_package_table("utility_rebates")
    one = np.ones(2)
    heat = np.array(["electric", "gas"])
    cool = np.array(["electric", "electric"])
    cost = np.full(2, 5000.0)
    sealing = ic.utility_rebate_amounts(
        rebates, 2018, "duct_sealing", one, heat, cool, cost, ("rocky_mountain_power",)
    )
    addition = ic.utility_rebate_amounts(
        rebates,
        2018,
        "duct_insulation_addition",
        one,
        heat,
        cool,
        cost,
        ("rocky_mountain_power",),
    )
    assert (sealing + addition).tolist() == [600.0, 100.0]


def test_mix_by_group_uses_the_shares_of_the_tract_and_the_base_when_unknown():
    table = pd.DataFrame(
        {
            "GEOID": ["a", "b", "z"],
            "rebates": [100.0, 100.0, 100.0],
            "rebates_uamps": [40.0, 40.0, 40.0],
            "rebates_other": [0.0, 0.0, 0.0],
        }
    )
    shares = pd.DataFrame(
        {"rmp": [0.0, 0.5], "uamps": [0.5, 0.3], "other": [0.5, 0.2]},
        index=pd.Index(["a", "b"], name="GEOID"),
    )
    out = ic.mix_by_group(table, shares, ["rebates"])
    assert out["rebates"].tolist() == pytest.approx([20.0, 62.0, 100.0])
    assert table["rebates"].tolist() == [100.0, 100.0, 100.0]


def test_rebate_rows_by_ton_use_the_size_and_need_it():
    table = pd.DataFrame(
        {
            "year": [2023],
            "measure": ["heat_pump_upgrade"],
            "heating": ["any"],
            "cooling": ["any"],
            "flat_usd": [0.0],
            "per_sqft_usd": [0.0],
            "per_ton_usd": [100.0],
            "cap_usd": [np.nan],
        }
    )
    args = (
        table,
        2023,
        "heat_pump_upgrade",
        np.ones(2),
        np.array(["gas", "electric"]),
        np.array(["none", "none"]),
        np.array([9000.0, 9000.0]),
    )
    assert ic.utility_rebate_amounts(*args, tons=np.array([2.5, 4.0])).tolist() == [
        250.0,
        400.0,
    ]
    with pytest.raises(ValueError, match="per ton"):
        ic.utility_rebate_amounts(*args)


def test_gas_or_propane_condition_excludes_electric_and_oil():
    table = pd.DataFrame(
        {
            "year": [2026],
            "measure": ["heat_pump_dual_fuel"],
            "heating": ["gas_or_propane"],
            "cooling": ["any"],
            "flat_usd": [1000.0],
            "per_sqft_usd": [0.0],
            "per_ton_usd": [0.0],
            "cap_usd": [np.nan],
        }
    )
    out = ic.utility_rebate_amounts(
        table,
        2026,
        "heat_pump_dual_fuel",
        np.ones(4),
        np.array(["gas", "propane", "electric", "other"]),
        np.array(["none"] * 4),
        np.full(4, 9000.0),
    )
    assert out.tolist() == [1000.0, 1000.0, 0.0, 0.0]


def test_mix_by_group_takes_every_group_of_the_shares_by_default():
    table = pd.DataFrame(
        {
            "GEOID": ["a"],
            "rebates": [100.0],
            "rebates_provo": [10.0],
            "rebates_logan": [30.0],
        }
    )
    shares = pd.DataFrame(
        {"rmp": [0.5], "provo": [0.25], "logan": [0.25]},
        index=pd.Index(["a"], name="GEOID"),
    )
    assert ic.mix_by_group(table, shares, ["rebates"])["rebates"].tolist() == [60.0]


def test_policy_registry_is_complete_and_filters_by_state():
    table = ic.read_policy_registry()
    assert table["policy_id"].is_unique
    for column in ("name", "level", "state", "instrument", "rule", "source", "modeled"):
        assert table[column].notna().all(), column
    assert set(table["modeled"]) <= {"yes", "no"}
    assert (table.loc[table["level"] == "federal", "state"] == "US").all()
    utah = ic.read_policy_registry("ut")
    assert set(utah["state"]) <= {"US", "UT"}
    assert len(utah) < len(table)
    assert "co_heat_pump_credit" not in set(utah["policy_id"])
    assert "us_wap" in set(utah["policy_id"])
