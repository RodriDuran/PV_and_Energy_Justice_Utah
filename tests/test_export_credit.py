"""Tests of the export credit module on small tables (no Internet)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.export_credit import (
    EXPORT_COLUMNS,
    active_rule,
    annual_bill_with_generation,
    annual_bills_with_generation,
    hourly_balance,
    monthly_balance,
    net_monthly_payments,
    read_export_rules,
)

REFERENCE = Path(__file__).parents[1] / "data" / "reference" / "ut" / "export_rules.csv"
MONTHS = np.arange(1, 13)


def _tariff(fixed: float = 5.0, price: float = 0.1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tariff_id": ["a"] * 2,
            "energy_type": ["electricity"] * 2,
            "component_id": ["customer_charge", "energy"],
            "kind": ["fixed", "energy_tier"],
            "valid_from": ["2018-01-01"] * 2,
            "valid_to": ["", ""],
            "customer_class": ["all"] * 2,
            "months": ["all"] * 2,
            "tier_from": [0.0, 0.0],
            "tier_to": [np.nan, np.nan],
            "value": [fixed, price],
            "unit": ["usd_per_month", "usd_per_kwh"],
            "base": ["", ""],
            "order": [1, 2],
            "source": ["", ""],
            "evidence_url": ["", ""],
        }
    )


def _rules(kind: str = "usd_per_kwh", value: float = 0.05) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rule_id": ["r"],
            "territory": ["a"],
            "valid_from": ["2018-01-01"],
            "valid_to": [""],
            "months": ["all"],
            "credit_kind": [kind],
            "value": [value],
            "expiry_month": [3],
        }
    )


def test_reference_table_reads():
    rules = read_export_rules(REFERENCE)
    assert {
        "rmp_schedule_136",
        "rmp_schedule_137_2026",
        "logan_net_metering_2018",
    } <= set(rules["rule_id"])
    summer = rules[
        (rules["rule_id"] == "rmp_schedule_137_2026") & (rules["months"] == "6-9")
    ]
    assert summer["value"].iloc[0] == pytest.approx(0.04855)


def test_read_rejects_overlapping_months_and_unknown_kind(tmp_path):
    rules = pd.concat([_rules(), _rules()], ignore_index=True)
    for col in EXPORT_COLUMNS:
        if col not in rules.columns:
            rules[col] = ""
    rules.to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError, match="months overlap"):
        read_export_rules(tmp_path / "a.csv")
    rules = _rules(kind="mystery")
    for col in EXPORT_COLUMNS:
        if col not in rules.columns:
            rules[col] = ""
    rules.to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="unknown credit_kind"):
        read_export_rules(tmp_path / "b.csv")


def test_active_rule_by_date_and_default_territory():
    rules = _rules()
    rules.loc[0, "valid_to"] = "2018-12-31"
    assert len(active_rule(rules, "a", "2018-06-01")) == 1
    assert active_rule(rules, "a", "2019-06-01").empty
    assert active_rule(rules, "z", "2018-06-01").empty
    assert len(active_rule(rules, "z", "2018-06-01", default_territory="a")) == 1


def test_hourly_balance_conserves_energy():
    load = np.array([2.0, 1.0, 0.0, 4.0])
    gen = np.array([1.0, 3.0, 0.0, 4.0])
    bought, exported = hourly_balance(load, gen)
    assert (bought - exported).tolist() == (load - gen).tolist()
    assert (bought * exported == 0).all()


def test_hourly_balance_validates_input():
    with pytest.raises(ValueError, match="same length"):
        hourly_balance(np.ones(2), np.ones(3))
    with pytest.raises(ValueError, match="negative"):
        hourly_balance(np.array([-1.0]), np.array([1.0]))


def test_monthly_balance_groups_by_month():
    month = np.array([1, 1, 2])
    out = monthly_balance(np.array([2.0, 1.0, 5.0]), np.array([1.0, 3.0, 0.0]), month)
    assert out.loc[1, "purchased"] == 1.0
    assert out.loc[1, "exported"] == 2.0
    assert out.loc[2, "purchased"] == 5.0
    assert out.loc[12, "purchased"] == 0.0


def test_net_payments_carry_and_lose_the_credit():
    fixed, variable, tax = np.full(12, 10.0), np.full(12, 5.0), np.zeros(12)
    credit = np.zeros(12)
    credit[0] = 12.0
    pay, lost = net_monthly_payments(fixed, variable, tax, credit)
    # 12 dollars of credit cover months 1 and 2 (5 + 5) and 2 of month 3
    assert pay[:4].tolist() == [10.0, 10.0, 13.0, 15.0]
    assert lost == 0.0
    credit[0] = 100.0
    _, lost = net_monthly_payments(fixed, variable, tax, credit)
    assert lost == pytest.approx(100.0 - 12 * 5.0)


def test_the_credit_never_lowers_the_fixed_charge():
    pay, _ = net_monthly_payments(
        np.full(12, 10.0), np.full(12, 5.0), np.zeros(12), np.full(12, 1000.0)
    )
    assert (pay == 10.0).all()


def test_taxes_apply_to_the_net_subtotal():
    pay, _ = net_monthly_payments(
        np.full(12, 10.0), np.full(12, 10.0), np.full(12, 0.1), np.zeros(12)
    )
    assert pay[0] == pytest.approx(22.0)


def test_household_without_panels_pays_the_plain_bill():
    load = np.full(12, 100.0)
    out = annual_bill_with_generation(
        load, np.zeros(12), MONTHS, _tariff(), "a", _rules(), 2018
    )
    assert out["payment"].tolist() == pytest.approx([15.0] * 12)
    assert (out["payment"] == out["bill_without_panels"]).all()
    assert (out["credit"] == 0.0).all()


def test_exporter_by_hand_with_carry():
    load = np.full(12, 100.0)
    generation = np.array([300.0] + [0.0] * 11)
    out = annual_bill_with_generation(
        load, generation, MONTHS, _tariff(), "a", _rules(value=0.05), 2018
    )
    # month 1 exports 200 kWh: credit 10 dollars, pays the fixed 5
    assert out["credit"].iloc[0] == pytest.approx(10.0)
    # month 2 buys 100 kWh (10 dollars), the carried credit of 10 covers it
    assert out["payment"].iloc[:3].tolist() == pytest.approx([5.0, 5.0, 15.0])
    assert out["lost_credit"].iloc[-1] == 0.0


def test_credit_lost_at_the_end_of_the_year():
    load = np.zeros(12)
    generation = np.zeros(12)
    load[:] = 10.0
    generation[-1] = 1000.0
    out = annual_bill_with_generation(
        load, generation, MONTHS, _tariff(), "a", _rules(value=0.05), 2018
    )
    assert out["lost_credit"].iloc[-1] == pytest.approx(0.05 * (1000.0 - 10.0))
    assert out["payment"].iloc[-1] == pytest.approx(5.0)


def test_kwh_for_kwh_rule_offsets_the_purchases():
    load = np.full(12, 100.0)
    generation = np.array([300.0] + [0.0] * 11)
    out = annual_bill_with_generation(
        load, generation, MONTHS, _tariff(), "a", _rules("kwh_for_kwh", 1.0), 2018
    )
    # 200 kWh exported in month 1 cover the 100 kWh bought in months 2 and 3
    assert out["payment"].iloc[:4].tolist() == pytest.approx([5.0, 5.0, 5.0, 15.0])


def test_exporting_without_a_rule_is_an_error_unless_a_default_exists():
    load = np.full(12, 100.0)
    generation = np.full(12, 300.0)
    rules = _rules()
    rules.loc[0, "territory"] = "other"
    with pytest.raises(ValueError, match="no export rule"):
        annual_bill_with_generation(
            load, generation, MONTHS, _tariff(), "a", rules, 2018
        )
    out = annual_bill_with_generation(
        load, generation, MONTHS, _tariff(), "a", rules, 2018, default_territory="other"
    )
    assert out["credit"].sum() > 0.0


def test_seasonal_price_uses_the_rule_of_the_month():
    rules = pd.concat([_rules(), _rules()], ignore_index=True)
    rules.loc[0, ["months", "value"]] = ["6-9", 0.1]
    rules.loc[1, ["months", "value"]] = ["10-5", 0.02]
    load = np.zeros(12)
    generation = np.full(12, 100.0)
    out = annual_bill_with_generation(
        load, generation, MONTHS, _tariff(), "a", rules, 2018
    )
    assert out["credit"].iloc[6] == pytest.approx(10.0)
    assert out["credit"].iloc[0] == pytest.approx(2.0)


def test_many_households_equal_one_by_one():
    rng = np.random.default_rng(3)
    hours = np.repeat(np.arange(1, 13), 730)
    load = rng.uniform(0.0, 2.0, (6, hours.size))
    generation = rng.uniform(0.0, 3.0, (6, hours.size)) * (rng.random((6, 1)) > 0.3)
    many = annual_bills_with_generation(
        load, generation, hours, _tariff(), "a", _rules(), 2018
    )
    for i in range(6):
        one = annual_bill_with_generation(
            load[i], generation[i], hours, _tariff(), "a", _rules(), 2018
        )
        assert many["payment"][i] == pytest.approx(one["payment"].to_numpy())
        assert many["credit"][i] == pytest.approx(one["credit"].to_numpy())
        assert many["lost_credit"][i] == pytest.approx(one["lost_credit"].iloc[-1])


def test_energy_balance_of_many_households():
    hours = np.repeat(np.arange(1, 13), 730)
    rng = np.random.default_rng(4)
    load = rng.uniform(0.0, 2.0, (3, hours.size))
    generation = rng.uniform(0.0, 3.0, (3, hours.size))
    out = annual_bills_with_generation(
        load, generation, hours, _tariff(), "a", _rules(), 2018
    )
    gap = out["purchased"].sum(axis=1) - out["exported"].sum(axis=1)
    assert gap == pytest.approx(load.sum(axis=1) - generation.sum(axis=1))
    assert (out["payment"] >= 5.0 - 1e-9).all()


def test_many_households_validate_shape_and_sign():
    hours = np.repeat(np.arange(1, 13), 2)
    with pytest.raises(ValueError, match="same shape"):
        annual_bills_with_generation(
            np.ones((2, 24)), np.ones((3, 24)), hours, _tariff(), "a", _rules(), 2018
        )
    with pytest.raises(ValueError, match="negative"):
        annual_bills_with_generation(
            -np.ones((2, 24)), np.ones((2, 24)), hours, _tariff(), "a", _rules(), 2018
        )


def test_net_payments_vectorized_matches_the_loop_by_row():
    rng = np.random.default_rng(5)
    fixed = rng.uniform(5, 10, (4, 12))
    variable = rng.uniform(0, 30, (4, 12))
    tax = rng.uniform(0, 0.1, (4, 12))
    credit = rng.uniform(0, 40, (4, 12))
    pay, lost = net_monthly_payments(fixed, variable, tax, credit)
    for i in range(4):
        p1, l1 = net_monthly_payments(fixed[i], variable[i], tax[i], credit[i])
        assert pay[i] == pytest.approx(p1)
        assert lost[i] == pytest.approx(l1)


def test_annual_bills_with_tariff_date_uses_rows_of_that_date():
    tariff = _tariff()
    later = tariff.assign(valid_from="2026-01-01", value=tariff["value"] * 2)
    both = pd.concat([tariff.assign(valid_to="2025-12-31"), later], ignore_index=True)
    rules = _rules()
    load = np.full((1, 8760), 0.1)
    generation = np.zeros((1, 8760))
    months = pd.date_range("2018-01-01", periods=8760, freq="h").month.to_numpy()
    old = annual_bills_with_generation(load, generation, months, both, "a", rules, 2018)
    new = annual_bills_with_generation(
        load, generation, months, both, "a", rules, 2018, tariff_date="2026-06-01"
    )
    assert new["bill_without_panels"].sum() == pytest.approx(
        2 * old["bill_without_panels"].sum()
    )
