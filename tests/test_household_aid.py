"""Tests of the aid module on small tables (no Internet)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import household_aid as ha
from utah_ejpi.household_aid import (
    AGE_BLOCK_STARTS,
    AID_COLUMNS,
    calibration_factor,
    combine_group_probabilities,
    draw_by_shares,
    draw_group,
    draw_recipients,
    eligible_by_income,
    federal_rebate,
    group_person_shares,
    heat_benefit,
    household_aid,
    household_group_probability,
    percent_of_poverty,
    read_aid_table,
)

REFERENCE = Path(__file__).parents[1] / "data" / "reference" / "ut" / "aid_programs.csv"
FORMULA = pd.Series(
    {
        "base_usd": 300.0,
        "poverty_usd_per_point": 1.0,
        "burden_usd_per_point": 10.0,
        "burden_cap_points": 25.0,
        "target_group_usd": 150.0,
        "propane_oil_usd": 150.0,
    }
)


def _aid(participation: float = 1.0, mean: float = 400.0) -> pd.DataFrame:
    base = dict.fromkeys(AID_COLUMNS, np.nan)
    base.update(valid_from="2018-01-01", valid_to="2018-12-31", requires="")
    heat = {
        **base,
        "program_id": "heat",
        "kind": "heat_formula",
        "applies_to": "all",
        "fuel": "any",
        "role": "central",
        "income_limit_poverty": 1.5,
        "base_usd": 300.0,
        "poverty_usd_per_point": 1.0,
        "burden_usd_per_point": 10.0,
        "burden_cap_points": 25.0,
        "target_group_usd": 150.0,
        "propane_oil_usd": 150.0,
        "calibration_mean_usd": mean,
        "participation": participation,
    }
    electric = {
        **base,
        "program_id": "elec",
        "kind": "fixed_monthly",
        "applies_to": "rmp",
        "fuel": "electricity",
        "role": "central",
        "requires": "heat",
        "income_limit_poverty": 1.5,
        "amount_usd": 12.0,
    }
    gas = {
        **base,
        "program_id": "gas",
        "kind": "fixed_annual",
        "applies_to": "dom",
        "fuel": "natural_gas",
        "role": "central",
        "requires": "heat",
        "income_limit_poverty": 1.5,
        "amount_usd": 70.0,
    }
    sensitivity = {**electric, "program_id": "elec_low", "role": "sensitivity"}
    sensitivity["amount_usd"] = 10.0
    return pd.DataFrame([heat, electric, gas, sensitivity])


def _households(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "income": [6392.0, 12784.0, 19176.0, 60000.0][:n],
            "poverty_line": [12784.0] * n,
            "bill": [1000.0] * n,
            "weight": [1.0] * n,
            "target_group": [False] * n,
            "propane_oil": [False] * n,
            "electric_tariff": ["rmp"] * n,
            "gas_tariff": ["dom", "", "dom", "dom"][:n],
        }
    )


def test_reference_table_reads_and_has_the_programs_of_2018():
    table = read_aid_table(REFERENCE)
    assert {"heat_2018", "rmp_help_2018", "dominion_eap_2018"} <= set(
        table["program_id"]
    )
    assert table.loc[table["program_id"] == "rmp_help_2018", "amount_usd"].iloc[0] > 0


def test_read_rejects_unknown_kind_and_missing_constants(tmp_path):
    table = _aid()
    table.loc[0, "kind"] = "mystery"
    table.to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError, match="unknown kind"):
        read_aid_table(tmp_path / "a.csv")
    table = _aid()
    table.loc[0, "base_usd"] = np.nan
    table.to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="lacks base_usd"):
        read_aid_table(tmp_path / "b.csv")
    table = _aid().drop(columns=["evidence_url"])
    table.to_csv(tmp_path / "c.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_aid_table(tmp_path / "c.csv")


def test_eligibility_includes_the_limit_and_zero_income():
    ok = eligible_by_income([0.0, 19176.0, 19177.0], [12784.0] * 3, 1.5)
    assert ok.tolist() == [True, True, False]


def test_percent_of_poverty_rounds_up():
    pct = percent_of_poverty([6393.0, 12784.0, -5.0], [12784.0] * 3)
    assert pct.tolist() == [51.0, 100.0, 0.0]


def test_heat_benefit_by_hand_and_the_cap_on_the_burden():
    # 300 - 60 + 10 * 10 + 150 (target) = 490; with propane 640
    got = heat_benefit(
        np.array([60.0, 60.0]),
        np.array([10.0, 40.0]),
        np.array([True, False]),
        np.array([False, False]),
        FORMULA,
    )
    assert got.tolist() == [490.0, 240.0 + 250.0]
    oil = heat_benefit(
        np.array([60.0]), np.array([10.0]), np.array([True]), np.array([True]), FORMULA
    )
    assert oil.tolist() == [640.0]


def test_income_part_is_never_negative():
    got = heat_benefit(
        np.array([400.0]),
        np.array([0.0]),
        np.array([False]),
        np.array([False]),
        FORMULA,
    )
    assert got.tolist() == [0.0]


def test_calibration_hits_the_target_mean_among_the_eligible():
    raw = np.array([100.0, 300.0, 5000.0])
    weight = np.array([1.0, 3.0, 10.0])
    eligible = np.array([True, True, False])
    factor = calibration_factor(raw, weight, eligible, 250.0)
    mean = np.average(raw[:2] * factor, weights=weight[:2])
    assert mean == pytest.approx(250.0)
    assert calibration_factor(raw, weight, np.zeros(3, bool), 250.0) == 1.0


def test_draw_none_all_and_observed_share():
    eligible = np.ones(20000, dtype=bool)
    assert not draw_recipients(eligible, 0.3, "none").any()
    assert draw_recipients(eligible, 0.3, "all").all()
    share = draw_recipients(eligible, 0.3, "observed", seed=7).mean()
    assert share == pytest.approx(0.3, abs=0.01)
    again = draw_recipients(eligible, 0.3, "observed", seed=7)
    assert (again == draw_recipients(eligible, 0.3, "observed", seed=7)).all()


def test_draw_never_gives_aid_to_the_not_eligible():
    eligible = np.array([True, False] * 5000)
    got = draw_recipients(eligible, 1.0, "observed", seed=1)
    assert not got[~eligible].any()


def test_draw_validates_its_arguments():
    with pytest.raises(ValueError, match="unknown scenario"):
        draw_recipients(np.array([True]), 0.5, "some")
    with pytest.raises(ValueError, match="participation"):
        draw_recipients(np.array([True]), 1.5, "observed")


def test_household_aid_all_scenario_by_hand():
    out = household_aid(_households(), _aid(mean=400.0), "2018-06-01", "all")
    assert out["eligible"].tolist() == [True, True, True, False]
    assert out["recipient"].tolist() == [True, True, True, False]
    # calibration: the mean payment of the eligible households is 400
    weights = np.ones(3)
    assert np.average(out["heat"].to_numpy()[:3], weights=weights) == pytest.approx(
        400.0
    )
    # electric credit of 12 per month to the recipients of tariff rmp (all of them)
    assert out["electric_credit"].tolist() == [144.0, 144.0, 144.0, 0.0]
    # gas credit of 70 only to recipients with tariff dom: households 0 and 2
    assert out["gas_credit"].tolist() == [70.0, 0.0, 70.0, 0.0]
    assert out["total"].iloc[0] == pytest.approx(out["heat"].iloc[0] + 144.0 + 70.0)


def test_household_aid_none_gives_zero_and_observed_is_between():
    none = household_aid(_households(), _aid(0.5), "2018-06-01", "none")
    assert (none["total"] == 0.0).all()
    n = 6000
    big = pd.concat([_households(3)] * (n // 3), ignore_index=True)
    big["weight"] = 1.0
    observed = household_aid(big, _aid(0.4), "2018-06-01", "observed", seed=3)
    share = observed["recipient"].sum() / observed["eligible"].sum()
    assert share == pytest.approx(0.4, abs=0.03)
    everyone = household_aid(big, _aid(0.4), "2018-06-01", "all")
    assert observed["total"].sum() < everyone["total"].sum()


def test_credits_are_not_paid_to_a_different_company():
    hh = _households()
    hh["electric_tariff"] = "other"
    out = household_aid(hh, _aid(), "2018-06-01", "all")
    assert (out["electric_credit"] == 0.0).all()


def test_sensitivity_program_replaces_the_central_one():
    out = household_aid(
        _households(), _aid(), "2018-06-01", "all", programs=["heat", "elec_low", "gas"]
    )
    assert out["electric_credit"].iloc[0] == 120.0


def test_household_aid_validates_scenario_and_date():
    with pytest.raises(ValueError, match="unknown scenario"):
        household_aid(_households(), _aid(), "2018-06-01", "some")
    with pytest.raises(ValueError, match="no heat_formula"):
        household_aid(_households(), _aid(), "2030-01-01", "all")


def test_aid_does_not_change_the_input():
    hh = _households()
    before = hh.copy()
    household_aid(hh, _aid(), "2018-06-01", "all")
    pd.testing.assert_frame_equal(hh, before)


def _age_table(geoid: str, per_band: dict[int, float]) -> pd.DataFrame:
    rows = []
    for start in AGE_BLOCK_STARTS:
        for i in range(1, 6):
            rows.append((geoid, f"B17024_{start + i:03d}", per_band.get(start, 0.0)))
    return pd.DataFrame(rows, columns=["GEOID", "variable", "estimate"])


def test_group_shares_by_hand():
    # tract with 10 children under 6 (2 per band), 20 aged 65-74, 20 aged 55-64
    # and 50 aged 25-34 below 1.5 times the poverty line: 100 persons
    age = _age_table("t", {2: 2.0, 106: 4.0, 93: 4.0, 54: 10.0})
    dis = pd.DataFrame(
        {
            "GEOID": ["t"] * 6,
            "variable": [f"C18131_{i:03d}" for i in (2, 3, 5, 6, 8, 9)],
            "estimate": [40.0, 4.0, 30.0, 6.0, 30.0, 10.0],
        }
    )
    out = group_person_shares(age, dis).iloc[0]
    assert out["low_income_persons"] == 100.0
    assert out["child_share"] == pytest.approx(0.10)
    # 20 aged 65-74 plus half of the 20 aged 55-64
    assert out["elderly_share"] == pytest.approx(0.30)
    assert out["disabled_share"] == pytest.approx(20.0 / 100.0)


def test_group_shares_with_no_low_income_persons_are_missing():
    age = _age_table("t", {})
    dis = pd.DataFrame({"GEOID": ["t"], "variable": ["C18131_002"], "estimate": [0.0]})
    out = group_person_shares(age, dis).iloc[0]
    assert np.isnan(out["child_share"]) and np.isnan(out["disabled_share"])


def test_household_probability_grows_with_the_size_and_is_bounded():
    one = household_group_probability([0.2], 1.0)[0]
    four = household_group_probability([0.2], 4.0)[0]
    assert one == pytest.approx(0.2)
    assert four == pytest.approx(1 - 0.8**4)
    assert household_group_probability([0.0, 1.0], 3.0).tolist() == [0.0, 1.0]


def test_combined_probability_and_missing_values():
    got = combine_group_probabilities(np.array([0.5, np.nan]), np.array([0.5, 0.2]))
    assert got.tolist() == pytest.approx([0.75, 0.2])


def test_draw_group_extremes_and_share():
    assert draw_group(np.array([0.0, 1.0, np.nan])).tolist() == [False, True, False]
    big = draw_group(np.full(20000, 0.3), seed=4)
    assert big.mean() == pytest.approx(0.3, abs=0.01)
    assert (big == draw_group(np.full(20000, 0.3), seed=4)).all()


def test_draw_by_shares_follows_the_shares_and_the_seed():
    table = pd.DataFrame(
        {
            "GEOID": ["a", "a", "b"],
            "tariff_id": ["x", "y", "z"],
            "share": [0.7, 0.3, 1.0],
        }
    )
    geoid = pd.Series(["a"] * 20000 + ["b", "c"])
    got = draw_by_shares(geoid, table, seed=5)
    assert (got.iloc[:20000] == "x").mean() == pytest.approx(0.7, abs=0.01)
    assert got.iloc[-2:].tolist() == ["z", ""]
    assert (got == draw_by_shares(geoid, table, seed=5)).all()


def test_draw_by_shares_normalizes_the_shares():
    table = pd.DataFrame(
        {"GEOID": ["a", "a"], "tariff_id": ["x", "y"], "share": [0.2, 0.2]}
    )
    got = draw_by_shares(pd.Series(["a"] * 10000), table, seed=1)
    assert (got == "x").mean() == pytest.approx(0.5, abs=0.02)


def test_heat_formula_without_calibration_mean_is_not_scaled():
    households = _households()
    scaled = household_aid(households, _aid(mean=400.0), "2018-06-01", "all")
    plain = household_aid(households, _aid(mean=np.nan), "2018-06-01", "all")
    eligible = plain["eligible"].to_numpy()
    factor = calibration_factor(
        plain["heat"].to_numpy(), households["weight"].to_numpy(), eligible, 400.0
    )
    assert factor != pytest.approx(1.0)
    assert scaled["heat"].to_numpy() == pytest.approx(factor * plain["heat"].to_numpy())


def test_rural_loan_probability_needs_owner_not_mobile_and_low_income():
    from utah_ejpi.household_aid import rural_loan_probability

    income = np.array([20.0, 20.0, 20.0, 90.0, 20.0, 100.0])
    out = rural_loan_probability(
        income,
        np.ones(6),
        np.array(["a"] * 6),
        np.array([1.0, 1.0, 1.0, 1.0, 0.3, 1.0]),
        np.array([True, False, True, True, True, True]),
        np.array([False, False, True, False, False, False]),
        income_share=1.0,
    )
    # the median is 20 and the limit is the median: only the incomes of 20 are under it
    assert out.tolist() == [1.0, 0.0, 0.0, 0.0, 0.3, 0.0]


def _federal_call(income, gross, technology="heat_pump", saving=None, net=None):
    from utah_ejpi import investment_cost as ic

    n = len(income)
    return federal_rebate(
        np.array(income, float),
        np.ones(n),
        np.array(["a"] * n),
        np.array(gross, float),
        np.array(gross if net is None else net, float),
        technology,
        ic.read_package_table("policy_rules"),
        saving,
    )


def test_federal_rebate_tiers_of_the_heat_pump():
    # the median of the area is 50: under 40 low income, 40 to 75 moderate, above none
    out = _federal_call([10, 30, 50, 60, 100], [12000.0] * 5)
    assert out.tolist() == [8000.0, 8000.0, 6000.0, 6000.0, 0.0]


def test_federal_rebate_never_exceeds_the_cost_still_to_pay():
    out = _federal_call([10, 100], [12000.0] * 2, net=[3000.0, 3000.0])
    assert out.tolist() == [3000.0, 0.0]


def test_federal_rebate_missing_income_gets_nothing():
    out = _federal_call([10, np.nan, 100], [12000.0] * 3)
    assert out[1] == 0.0


def test_federal_rebate_whole_home_takes_the_larger_one_and_all_incomes():
    # envelope: the cap of the electric rebate is 1600; the whole-home rebate is larger
    gross = [10000.0] * 3
    out = _federal_call([10, 50, 100], gross, "envelope", np.array([0.4, 0.25, 0.4]))
    assert out.tolist() == [8000.0, 2000.0, 4000.0]
    low = _federal_call([10, 50, 100], gross, "envelope", np.array([0.1] * 3))
    assert low.tolist() == [1600.0, 1600.0, 0.0]


def test_federal_rebate_unknown_technology_raises():
    with pytest.raises(ValueError):
        _federal_call([10, 20], [1000.0] * 2, "solar")


REAL_STANDARDS = Path(__file__).parents[1] / "data" / "reference" / "ut"


def _pair_formula():
    return pd.DataFrame(
        [
            {
                "program_id": "h",
                "kind": "heat_formula",
                "valid_from": "2018-01-01",
                "valid_to": "2018-12-31",
                "applies_to": "all",
                "fuel": "any",
                "role": "central",
                "requires": "",
                "income_limit_poverty": 1.5,
                "amount_usd": np.nan,
                "base_usd": 300.0,
                "poverty_usd_per_point": 1.0,
                "burden_usd_per_point": 10.0,
                "burden_cap_points": 25.0,
                "target_group_usd": 150.0,
                "propane_oil_usd": 150.0,
                "calibration_mean_usd": 400.0,
                "participation": 1.0,
            }
        ]
    )


def _pair_households():
    return pd.DataFrame(
        {
            "income": [10000.0, 14000.0],
            "poverty_line": [12784.0] * 2,
            "bill": [1000.0, 1500.0],
            "weight": [1.0, 1.0],
            "target_group": [False, True],
            "propane_oil": [False, False],
            "electric_tariff": ["x", "x"],
            "gas_tariff": ["", ""],
        }
    )


def test_burden_cost_equal_to_the_bill_reproduces_the_aid():
    hh = _pair_households()
    base = ha.household_aid(hh, _pair_formula(), "2018-06-01", "all")
    same = ha.household_aid(
        hh, _pair_formula(), "2018-06-01", "all", burden_cost=hh["bill"].to_numpy()
    )
    pd.testing.assert_frame_equal(base, same)


def test_fixed_factor_keeps_the_scale_when_the_burden_falls():
    hh = _pair_households()
    first = ha.household_aid(hh, _pair_formula(), "2018-06-01", "all")
    factor = first.attrs["calibration_factor"]
    after = ha.household_aid(
        hh,
        _pair_formula(),
        "2018-06-01",
        "all",
        burden_cost=hh["bill"].to_numpy() - 500.0,
        factor=factor,
    )
    assert after.attrs["calibration_factor"] == factor
    assert (after["heat"] < first["heat"]).all()


def test_cost_standard_table_of_the_manual_is_read_and_checked():
    table = ha.read_cost_standards(REAL_STANDARDS / "heat_cost_standards.csv")
    assert table["evidence_url"].str.startswith("https://").all()
    assert not table.duplicated(["valid_from", "fuel"]).any()
    cost = ha.energy_cost_standard(
        ["natural_gas", "propane_kerosene", "electricity"],
        [False, True, False],
        table,
        "2026-06-01",
    )
    assert cost.tolist() == [12 * 211.0, 12 * 408.0, 12 * 287.0]
    older = ha.energy_cost_standard(["wood"], [True], table, "2019-12-01")
    assert older.tolist() == [12 * 260.0]


def test_cost_standard_raises_without_a_row_in_force():
    table = ha.read_cost_standards(REAL_STANDARDS / "heat_cost_standards.csv")
    with pytest.raises(ValueError, match="no cost standard"):
        ha.energy_cost_standard(["wood"], [False], table, "2018-06-01")


def test_standard_fuel_and_apartment_mapping():
    assert ha.standard_fuel(["Wood", "Other Fuel"]).tolist() == [
        "wood",
        "coal_other_steam",
    ]
    assert ha.is_apartment(["Mobile Home", "50 or more Unit"]).tolist() == [False, True]
    with pytest.raises(ValueError, match="unknown heating fuel"):
        ha.standard_fuel(["Coal"])


def _pums_rows():
    return pd.DataFrame(
        {
            "WGTP": [10.0, 30.0, 10.0, 10.0],
            "TYPE": [1, 1, 1, 1],
            "TEN": [3, 3, 3, 1],
            "BLD": [5, 5, 5, 4],
            "HFL": [1, 1, 1, 1],
            "ELEFP": [4, 1, 4, 4],
            "GASFP": [4, 4, 1, 4],
            "FULFP": [2, 2, 2, 2],
        }
    )


def test_rent_included_shares_broad_counts_heating_or_electricity():
    shares = ha.rent_included_shares(_pums_rows(), "broad").set_index(
        ["tenure", "building"]
    )
    renter = shares.loc[("Renter", "3 or 4 Unit")]
    assert renter["share"] == pytest.approx(40.0 / 50.0)
    assert renter["households"] == 3
    assert shares.loc[("Owner", "2 Unit"), "share"] == 0.0


def test_rent_included_shares_strict_counts_only_the_heating_fuel():
    shares = ha.rent_included_shares(_pums_rows(), "strict").set_index(
        ["tenure", "building"]
    )
    assert shares.loc[("Renter", "3 or 4 Unit"), "share"] == pytest.approx(10.0 / 50.0)


def test_rent_included_unknown_definition_raises():
    with pytest.raises(ValueError, match="unknown definition"):
        ha.rent_included_shares(_pums_rows(), "loose")


def test_draw_rent_included_follows_the_shares_and_the_seed():
    shares = ha.rent_included_shares(_pums_rows(), "broad")
    n = 4000
    flag = ha.draw_rent_included(["Renter"] * n, ["3 or 4 Unit"] * n, shares, seed=1)
    assert flag.mean() == pytest.approx(0.8, abs=0.03)
    again = ha.draw_rent_included(["Renter"] * n, ["3 or 4 Unit"] * n, shares, seed=1)
    assert (flag == again).all()
    none = ha.draw_rent_included(["Owner"] * 5, ["2 Unit"] * 5, shares)
    assert not none.any()


def test_rent_shares_read_the_heating_fuel_stored_as_decimals():
    hh = pd.DataFrame(
        {
            "WGTP": [10.0, 10.0, 10.0, 10.0],
            "TYPE": [1.0] * 4,
            "TEN": [3.0, 3.0, 1.0, 1.0],
            "BLD": [5.0, 5.0, 2.0, 2.0],
            "HFL": [3.0, 1.0, 1.0, 1.0],
            "ELEFP": [1.0, 4.0, 4.0, 4.0],
            "GASFP": [3.0, 1.0, 4.0, 4.0],
            "FULFP": [2.0, 2.0, 2.0, 2.0],
        }
    )
    strict = ha.rent_included_shares(hh, "strict")
    broad = ha.rent_included_shares(hh, "broad")
    assert strict.set_index("tenure")["share"]["Renter"] == 1.0
    assert broad.set_index("tenure")["share"]["Renter"] == 1.0
    assert strict.set_index("tenure")["share"]["Owner"] == 0.0
