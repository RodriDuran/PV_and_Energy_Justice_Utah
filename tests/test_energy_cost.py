"""Tests of the energy cost module on small sample tables (no Internet)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.energy_cost import (
    aggregate_tract_cost,
    assignment_in_force,
    compute_dwelling_bills,
    eia_average_tariffs,
    monthly_bill,
    parse_months,
    read_assignment_table,
    read_tariff_table,
    read_tax_table,
    urdb_record_to_tariff,
    validate_tariff_table,
)

DATA = Path(__file__).parent / "data"
RMP = "rmp_sch1_2025"
MUNI = "provo_sch1_2026"
GAS = "dominion_gs_2018_10"


@pytest.fixture(scope="module")
def tariff() -> pd.DataFrame:
    return read_tariff_table(DATA / "sample_tariff_components.csv")


@pytest.fixture(scope="module")
def taxes() -> pd.DataFrame:
    return read_tax_table(DATA / "sample_tax_components.csv")


def _rmp_by_hand(kwh: float, summer: bool, fixed: float = 12.0) -> float:
    """Independent calculation of the bill written out from the tariff sheets."""
    t1, t2 = (0.092814, 0.119745) if summer else (0.082136, 0.105968)
    energy = min(kwh, 400) * t1 + max(kwh - 400, 0) * t2
    eba, rec = 0.1988 * energy, -0.0018 * energy
    dsm = 0.0384 * (energy + eba + rec)
    evip = 0.0030 * (energy + eba + rec)
    wildfire = 0.0033 * (fixed + energy)
    return fixed + 0.16 + energy + eba + rec + dsm + evip + wildfire


def test_parse_months_ranges_and_wrap():
    assert parse_months("all") == list(range(1, 13))
    assert parse_months("10-5") == [1, 2, 3, 4, 5, 10, 11, 12]
    assert parse_months("6;8") == [6, 8]
    with pytest.raises(ValueError):
        parse_months("13")
    with pytest.raises(ValueError):
        parse_months("june")


def test_summer_and_winter_bill_match_hand_calculation(tariff):
    for month, summer in ((7, True), (1, False)):
        out = monthly_bill(
            [250.0, 500.0, 1200.0],
            month,
            "2025-06-01",
            tariff,
            RMP,
            "electricity",
            customer_class="single_family",
        )
        expected = [_rmp_by_hand(k, summer) for k in (250.0, 500.0, 1200.0)]
        np.testing.assert_allclose(out["total"], expected, rtol=1e-12)
        assert (out["tax"] == 0).all()


def test_multi_family_has_lower_fixed_charge(tariff):
    sf = monthly_bill(
        300.0, 1, "2025-06-01", tariff, RMP, "electricity", None, None, "single_family"
    )
    mf = monthly_bill(
        300.0, 1, "2025-06-01", tariff, RMP, "electricity", None, None, "multi_family"
    )
    assert sf["customer_charge"][0] == 12.0 and mf["customer_charge"][0] == 7.0
    assert sf["total"][0] > mf["total"][0]


def test_taxes_are_charged_on_the_pretax_subtotal(tariff, taxes):
    out = monthly_bill(
        500.0,
        7,
        "2025-06-01",
        tariff,
        RMP,
        "electricity",
        taxes,
        "city_a",
        "single_family",
    )
    sub = _rmp_by_hand(500.0, True)
    assert out["subtotal"][0] == pytest.approx(sub)
    assert out["tax"][0] == pytest.approx(0.08 * sub)
    assert out["total"][0] == pytest.approx(1.08 * sub)


def test_gas_tiers_by_season(tariff):
    winter = monthly_bill(60.0, 1, "2019-01-01", tariff, GAS, "natural_gas")
    assert winter["total"][0] == pytest.approx(6.75 + 45 * 7.35517 + 15 * 6.23712)
    summer = monthly_bill(10.0, 7, "2019-07-01", tariff, GAS, "natural_gas")
    assert summer["total"][0] == pytest.approx(6.75 + 10 * 6.03680)


def test_date_before_validity_fails(tariff):
    with pytest.raises(ValueError, match="no row of tariff"):
        monthly_bill(100.0, 1, "2024-01-01", tariff, RMP, "electricity")


def test_taxes_require_a_jurisdiction(tariff, taxes):
    with pytest.raises(ValueError, match="jurisdiction_id"):
        monthly_bill(100.0, 1, "2025-06-01", tariff, RMP, "electricity", taxes)


def test_minimum_bill_tops_up_low_consumption(tariff):
    extra = tariff[(tariff["tariff_id"] == RMP) & (tariff["component_id"] == "energy")]
    base = tariff[
        (tariff["tariff_id"] == RMP)
        & tariff["component_id"].isin(["customer_charge", "energy"])
    ]
    minimum = base.iloc[[0]].copy()
    minimum[["component_id", "kind", "value", "order", "customer_class"]] = [
        "minimum",
        "minimum",
        30.0,
        9,
        "all",
    ]
    t = pd.concat([base, minimum], ignore_index=True)
    assert not extra.empty
    low = monthly_bill(
        10.0, 1, "2025-06-01", t, RMP, "electricity", None, None, "single_family"
    )
    high = monthly_bill(
        900.0, 1, "2025-06-01", t, RMP, "electricity", None, None, "single_family"
    )
    assert low["total"][0] == pytest.approx(30.0)
    assert high["minimum"][0] == 0.0


def test_validation_reports_every_problem(tariff):
    bad = tariff.copy()
    mask = (bad["tariff_id"] == MUNI) & (bad["tier_from"] == 500)
    bad.loc[mask, "tier_from"] = 600.0
    bad.loc[bad["component_id"] == "dsm", "order"] = 3
    with pytest.raises(ValueError) as err:
        validate_tariff_table(bad)
    message = str(err.value)
    assert "not contiguous" in message
    assert "must come after its base" in message


def test_assignment_shares_must_add_to_one(tmp_path):
    df = pd.read_csv(DATA / "sample_assignment.csv", dtype=str)
    df["share"] = df["share"].astype(float)
    df.loc[1, "share"] = 0.5
    path = tmp_path / "assignment.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="share does not add to 1"):
        read_assignment_table(path)


def test_tract_with_two_utilities_is_split_by_share(tariff, taxes):
    assignment = read_assignment_table(DATA / "sample_assignment.csv")
    usage = pd.DataFrame(
        {
            "GEOID": "49001000200",
            "dwelling_id": "d1",
            "energy_type": "electricity",
            "month": range(1, 13),
            "quantity": 600.0,
            "customer_class": "single_family",
            "weight": 10.0,
        }
    )
    bills = compute_dwelling_bills(usage, assignment, tariff, taxes, 2027)
    assert sorted(bills["tariff_id"]) == [MUNI, RMP]
    assert bills["weight"].sum() == pytest.approx(10.0)
    rmp_year = sum(_rmp_by_hand(600.0, 6 <= m <= 9) for m in range(1, 13)) * 1.08
    muni_year = (18.0 + 500 * 0.07 + 100 * 0.11) * 12 * 1.08
    cost = aggregate_tract_cost(bills)
    assert cost["mean_annual_bill"][0] == pytest.approx(
        0.6 * rmp_year + 0.4 * muni_year
    )
    assert cost["share_real_tariff"][0] == pytest.approx(1.0)


def test_tract_without_assignment_fails(tariff):
    assignment = read_assignment_table(DATA / "sample_assignment.csv")
    usage = pd.DataFrame(
        {
            "GEOID": ["49999999999"],
            "dwelling_id": ["d"],
            "energy_type": ["electricity"],
            "month": [1],
            "quantity": [100.0],
            "customer_class": ["all"],
            "weight": [1.0],
        }
    )
    with pytest.raises(ValueError, match="without assignment"):
        compute_dwelling_bills(usage, assignment, tariff, None, 2027)


def test_urdb_record_reproduces_the_official_sheet():
    record = json.loads((DATA / "urdb_pacificorp_utah_2018_sample.json").read_text())
    t = urdb_record_to_tariff(record, "urdb_rmp_2018")
    assert "verification" not in t.columns
    assert t.loc[t["component_id"] == "fixed", "value"].iloc[0] == pytest.approx(6.16)
    summer = monthly_bill(500.0, 6, "2018-06-01", t, "urdb_rmp_2018", "electricity")
    base = 400 * 0.088498 + 100 * 0.115429
    adj = 400 * 0.0039647 + 100 * 0.0051712
    assert summer["energy"][0] == pytest.approx(base)
    assert summer["total"][0] == pytest.approx(6.16 + base + adj)
    winter = monthly_bill(500.0, 1, "2018-01-01", t, "urdb_rmp_2018", "electricity")
    assert winter["energy"][0] == pytest.approx(400 * 0.088498 + 100 * 0.107072)
    with pytest.raises(ValueError):
        monthly_bill(500.0, 1, "2019-06-01", t, "urdb_rmp_2018", "electricity")


def test_urdb_time_of_use_is_rejected():
    record = json.loads((DATA / "urdb_pacificorp_utah_2018_sample.json").read_text())
    record["energyWeekdaySched"][0][5] = 0
    with pytest.raises(NotImplementedError, match="time-of-use"):
        urdb_record_to_tariff(record)


def test_reference_date_bills_all_months_with_one_tariff(tariff):
    assignment = read_assignment_table(DATA / "sample_assignment.csv")
    usage = pd.DataFrame(
        {
            "GEOID": "49001000100",
            "dwelling_id": "d1",
            "energy_type": "electricity",
            "month": range(1, 13),
            "quantity": 300.0,
            "customer_class": "single_family",
            "weight": 1.0,
        }
    )
    by_date = compute_dwelling_bills(
        usage, assignment, tariff, None, tariff_date="2025-06-01"
    )
    assert by_date["annual_bill"][0] == pytest.approx(
        sum(_rmp_by_hand(300.0, 6 <= m <= 9) for m in range(1, 13))
    )
    with pytest.raises(ValueError, match="no row of tariff"):
        compute_dwelling_bills(usage, assignment, tariff, None, year=2025)
    with pytest.raises(ValueError, match="exactly one"):
        compute_dwelling_bills(usage, assignment, tariff, None)


def test_eia_average_tariffs_charge_revenue_over_sales():
    sales = pd.DataFrame(
        {
            "utility_id": [1, 2, 3],
            "name": ["A", "B", "C"],
            "part": ["A"] * 3,
            "service_type": ["Bundled", "Bundled", "Delivery"],
            "revenue_thousand_usd": [120.0, 300.0, 50.0],
            "sales_mwh": [1000.0, 2000.0, 400.0],
            "customers": [10.0, 20.0, 5.0],
        }
    )
    t = eia_average_tariffs(sales, 2025, "https://example.org/f", "eia2025_state_XX")
    assert sorted(t["tariff_id"]) == ["eia2025_1", "eia2025_2", "eia2025_state_XX"]
    by_id = t.set_index("tariff_id")["value"]
    assert by_id["eia2025_1"] == pytest.approx(0.12)
    assert by_id["eia2025_state_XX"] == pytest.approx(420.0 / 3000.0)
    out = monthly_bill(500.0, 3, "2025-06-01", t, "eia2025_2", "electricity")
    assert out["total"][0] == pytest.approx(500 * 0.15)
    with pytest.raises(ValueError, match="no utility"):
        eia_average_tariffs(sales.iloc[[2]], 2025)


def _in_force_tables():
    tariff = pd.DataFrame(
        {
            "tariff_id": ["old", "keep", "new", "mix"],
            "valid_from": ["2018-01-01"] * 4,
            "valid_to": ["2018-12-31", "", "", ""],
        }
    )
    assignment = pd.DataFrame(
        {
            "GEOID": ["1", "2", "3", "3"],
            "energy_type": ["electricity"] * 4,
            "tariff_id": ["old", "keep", "mix", "old"],
            "share": [1.0, 1.0, 0.5, 0.5],
        }
    )
    fallback = pd.DataFrame(
        {
            "GEOID": ["1", "3"],
            "energy_type": ["electricity"] * 2,
            "tariff_id": ["new", "new"],
            "share": [1.0, 1.0],
        }
    )
    return assignment, fallback, tariff


def test_assignment_in_force_replaces_whole_tract():
    assignment, fallback, tariff = _in_force_tables()
    out = assignment_in_force(assignment, fallback, tariff, "2026-11-18")
    assert out.attrs["replaced"] == 2
    assert out["tariff_id"].tolist() == ["new", "keep", "new"]
    assert out.groupby("GEOID")["share"].sum().tolist() == [1.0, 1.0, 1.0]


def test_assignment_in_force_keeps_everything_in_its_own_year():
    assignment, fallback, tariff = _in_force_tables()
    out = assignment_in_force(assignment, fallback, tariff, "2018-06-01")
    assert out.attrs["replaced"] == 0
    assert len(out) == len(assignment)


def test_assignment_in_force_needs_the_fallback_tract():
    assignment, fallback, tariff = _in_force_tables()
    with pytest.raises(ValueError, match="missing from the fallback"):
        assignment_in_force(assignment, fallback.iloc[[0]], tariff, "2026-11-18")
