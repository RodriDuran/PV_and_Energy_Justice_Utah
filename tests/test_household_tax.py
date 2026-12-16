"""Tests of the income tax that limits the credits for the equipment."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import household_tax as ht

PARAMS = ht.read_tax_table("tax_parameters")
BRACKETS = ht.read_tax_table("tax_brackets")


def _people(rows, relation="RELP"):
    base = {"SEMP": 0.0, "INTP": 0.0, "RETP": 0.0, "SSP": 0.0, "ADJINC": 1000000}
    return pd.DataFrame([{**base, **row} for row in rows]).rename(
        columns={"REL": relation}
    )


def test_tables_have_source_and_link_for_every_row():
    for table in (PARAMS, BRACKETS):
        assert table["source"].notna().all()
        assert table["evidence_url"].str.startswith("https://").all()


def test_every_year_has_three_statuses_with_seven_brackets():
    counts = BRACKETS.groupby(["year", "status"]).size()
    assert (counts == 7).all()
    assert set(BRACKETS["year"]) == {2018, 2023, 2026}


def test_brackets_start_at_zero_and_rise():
    for _, group in BRACKETS.groupby(["year", "status"]):
        lower = group["lower_bound_usd"].to_numpy()
        assert lower[0] == 0
        assert (np.diff(lower) > 0).all()
        assert (np.diff(group["rate"].to_numpy()) > 0).all()


@pytest.mark.parametrize(
    ("year", "status", "income", "expected"),
    [
        (2018, "single", 9525.0, 952.5),
        (2018, "single", 38700.0, 4453.5),
        (2018, "joint", 77400.0, 8907.0),
        (2018, "hoh", 51800.0, 5944.0),
        (2023, "single", 44725.0, 5147.0),
        (2023, "joint", 89450.0, 10294.0),
        (2026, "single", 50400.0, 5800.0),
        (2026, "joint", 100800.0, 11600.0),
    ],
)
def test_income_tax_matches_the_published_base_amounts(year, status, income, expected):
    out = ht.income_tax(np.array([income]), np.array([status]), year, BRACKETS)
    assert out[0] == pytest.approx(expected)


def test_income_tax_is_zero_for_negative_income_and_rejects_a_missing_year():
    assert ht.income_tax(np.array([-5.0]), np.array(["single"]), 2018, BRACKETS)[0] == 0
    with pytest.raises(ValueError):
        ht.income_tax(np.array([1.0]), np.array(["single"]), 2020, BRACKETS)


def test_social_security_is_not_taxable_below_the_base_amount():
    out = ht.social_security_taxable(
        np.array([20000.0]), np.array([10000.0]), np.array([False]), 2018, PARAMS
    )
    assert out[0] == 0.0


def test_social_security_middle_band_is_half_of_the_excess():
    out = ht.social_security_taxable(
        np.array([20000.0]), np.array([20000.0]), np.array([False]), 2018, PARAMS
    )
    # provisional 30000, base 25000: half of 5000
    assert out[0] == pytest.approx(2500.0)


def test_social_security_never_exceeds_85_percent():
    out = ht.social_security_taxable(
        np.array([20000.0]), np.array([500000.0]), np.array([True]), 2018, PARAMS
    )
    assert out[0] == pytest.approx(17000.0)


def test_tax_unit_of_a_couple_with_a_child():
    people = _people(
        [
            {"SERIALNO": "1", "RELP": 0, "AGEP": 40, "SCH": 1, "WAGP": 60000.0},
            {"SERIALNO": "1", "RELP": 1, "AGEP": 38, "SCH": 1, "WAGP": 20000.0},
            {"SERIALNO": "1", "RELP": 2, "AGEP": 5, "SCH": 2, "WAGP": 0.0},
        ]
    )
    out = ht.tax_units(people, 2018, PARAMS, BRACKETS).iloc[0]
    assert out["status"] == "joint"
    assert out["dependents"] == 1
    assert out["agi"] == 80000.0
    assert out["federal_tax"] == pytest.approx(6339.0)
    assert out["child_credits"] == pytest.approx(2000.0)
    assert out["federal_free"] == pytest.approx(4339.0)
    # 4.95 % of 80000 less the taxpayer credit
    assert out["utah_tax"] == pytest.approx(3155.4, abs=0.1)


def test_child_credit_cannot_exceed_the_tax():
    people = _people(
        [
            {"SERIALNO": "1", "RELP": 0, "AGEP": 30, "SCH": 1, "WAGP": 20000.0},
            {"SERIALNO": "1", "RELP": 2, "AGEP": 3, "SCH": 1, "WAGP": 0.0},
            {"SERIALNO": "1", "RELP": 2, "AGEP": 6, "SCH": 2, "WAGP": 0.0},
        ]
    )
    out = ht.tax_units(people, 2018, PARAMS, BRACKETS).iloc[0]
    assert out["status"] == "hoh"
    # taxable 20000 - 18000 = 2000, tax 200: the credits (4000) take all of it
    assert out["federal_tax"] == pytest.approx(200.0)
    assert out["child_credits"] == pytest.approx(200.0)
    assert out["federal_free"] == 0.0


def test_other_adults_and_partners_are_not_part_of_the_unit():
    people = _people(
        [
            {"SERIALNO": "1", "RELP": 0, "AGEP": 30, "SCH": 1, "WAGP": 30000.0},
            {"SERIALNO": "1", "RELP": 13, "AGEP": 30, "SCH": 1, "WAGP": 90000.0},
            {"SERIALNO": "1", "RELP": 12, "AGEP": 25, "SCH": 1, "WAGP": 50000.0},
        ]
    )
    out = ht.tax_units(people, 2018, PARAMS, BRACKETS).iloc[0]
    assert out["status"] == "single"
    assert out["agi"] == 30000.0


def test_a_student_of_twenty_is_a_dependent_for_the_other_dependent_credit():
    people = _people(
        [
            {"SERIALNO": "1", "RELP": 0, "AGEP": 50, "SCH": 1, "WAGP": 80000.0},
            {"SERIALNO": "1", "RELP": 2, "AGEP": 20, "SCH": 3, "WAGP": 0.0},
        ]
    )
    out = ht.tax_units(people, 2018, PARAMS, BRACKETS).iloc[0]
    assert out["dependents"] == 1
    assert out["child_credits"] == pytest.approx(500.0)


def test_the_aged_deduction_lowers_the_tax():
    young = _people(
        [{"SERIALNO": "1", "RELP": 0, "AGEP": 40, "SCH": 1, "WAGP": 40000.0}]
    )
    old = young.assign(AGEP=70)
    tax_young = ht.tax_units(young, 2018, PARAMS, BRACKETS)["federal_tax"].iloc[0]
    tax_old = ht.tax_units(old, 2018, PARAMS, BRACKETS)["federal_tax"].iloc[0]
    assert tax_young - tax_old == pytest.approx(0.12 * 1600)


def test_the_files_after_2018_name_the_relationship_relshipp():
    people = _people(
        [
            {"SERIALNO": "1", "REL": 20, "AGEP": 40, "SCH": 1, "WAGP": 60000.0},
            {"SERIALNO": "1", "REL": 21, "AGEP": 38, "SCH": 1, "WAGP": 20000.0},
        ],
        relation="RELSHIPP",
    )
    out = ht.tax_units(people, 2023, PARAMS, BRACKETS).iloc[0]
    assert out["status"] == "joint"
    assert out["agi"] == 80000.0


def test_the_tax_of_utah_is_missing_for_a_year_without_rules():
    people = _people(
        [{"SERIALNO": "1", "RELP": 0, "AGEP": 40, "SCH": 1, "WAGP": 60000.0}]
    )
    with pytest.raises(ValueError):
        ht.tax_units(people, 2026, PARAMS, BRACKETS)


def test_read_tax_table_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        ht.read_tax_table("other")


def test_household_tax_pool_reads_the_two_files(tmp_path):
    persons = pd.DataFrame(
        {
            "SERIALNO": ["1", "1", "2"],
            "RELP": [0, 1, 0],
            "AGEP": [40, 38, 70],
            "SCH": [1, 1, 1],
            "ADJINC": [1000000] * 3,
            "WAGP": [60000.0, 20000.0, 0.0],
            "SEMP": [0.0] * 3,
            "INTP": [0.0] * 3,
            "RETP": [0.0, 0.0, 30000.0],
            "SSP": [0.0, 0.0, 12000.0],
        }
    )
    housing = pd.DataFrame(
        {
            "SERIALNO": ["1", "2", "3"],
            "WGTP": [10, 20, 30],
            "NP": [2, 1, 1],
            "HINCP": [80000, 42000, np.nan],
            "ADJINC": [1000000] * 3,
            "TYPE": [1, 1, 1],
        }
    )
    persons.to_csv(tmp_path / "p.csv", index=False)
    housing.to_csv(tmp_path / "h.csv", index=False)
    pool = ht.household_tax_pool(tmp_path / "p.csv", tmp_path / "h.csv", 2018)
    assert pool["SERIALNO"].tolist() == ["1", "2"]
    assert pool["weight"].tolist() == [10, 20]
    scaled = ht.household_tax_pool(
        tmp_path / "p.csv", tmp_path / "h.csv", 2018, income_factor=2.0
    )
    assert scaled["income"].tolist() == [160000.0, 84000.0]


def test_household_tax_pool_reports_missing_columns(tmp_path):
    pd.DataFrame({"SERIALNO": ["1"], "RELP": [0]}).to_csv(tmp_path / "p.csv")
    pd.DataFrame(
        {
            "SERIALNO": ["1"],
            "WGTP": [1],
            "NP": [1],
            "HINCP": [1],
            "ADJINC": [1],
            "TYPE": [1],
        }
    ).to_csv(tmp_path / "h.csv", index=False)
    with pytest.raises(ValueError):
        ht.household_tax_pool(tmp_path / "p.csv", tmp_path / "h.csv", 2018)


def _pool(n=10, persons=1):
    return pd.DataFrame(
        {"persons": [persons] * n, "income": np.arange(1.0, n + 1) * 1000}
    )


def test_match_households_stays_inside_the_pool_at_the_extremes():
    pool = _pool()
    out = ht.match_households(
        np.array([-5.0, 1e9, np.nan]), np.array([1, 1, 1]), pool, 4
    )
    assert out[0].tolist() == [0, 1, 2, 3]
    assert out[1].tolist() == [6, 7, 8, 9]
    assert out[2].tolist() == [0, 1, 2, 3]


def test_match_households_keeps_the_size_class():
    pool = pd.concat([_pool(6, 1), _pool(6, 3)], ignore_index=True)
    out = ht.match_households(np.array([3000.0]), np.array([3]), pool, 3)
    assert (out >= 6).all()
    big = ht.match_households(np.array([3000.0]), np.array([9]), _pool(6, 5), 3)
    assert big.shape == (1, 3)


def test_match_households_needs_enough_households():
    with pytest.raises(ValueError):
        ht.match_households(np.array([1.0]), np.array([2]), _pool(3, 1), 4)


def test_usable_credit_is_the_smaller_of_credit_and_tax():
    matches = np.array([[0, 1]])
    weights = np.array([1.0, 1.0])
    free = np.array([0.0, 3000.0])
    out = ht.usable_credit(np.array([2000.0]), free, weights, matches)
    assert out[0] == pytest.approx(1000.0)
    assert ht.usable_credit(np.array([0.0]), free, weights, matches)[0] == 0.0


def test_carry_forward_recovers_the_whole_credit_with_enough_years():
    matches = np.array([[0]])
    args = (np.array([1000.0]), np.array([100.0]), np.array([1.0]), matches)
    assert ht.carry_forward_value(*args, 10, 0.0)[0] == pytest.approx(1000.0)
    assert ht.carry_forward_value(*args, 5, 0.0)[0] == pytest.approx(500.0)
    discounted = ht.carry_forward_value(*args, 10, 0.05)[0]
    assert 500.0 < discounted < 1000.0


def test_carry_forward_is_zero_without_tax():
    out = ht.carry_forward_value(
        np.array([1000.0]), np.array([0.0]), np.array([1.0]), np.array([[0]]), 30, 0.02
    )
    assert out[0] == 0.0
