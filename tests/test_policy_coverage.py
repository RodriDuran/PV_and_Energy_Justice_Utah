"""Every credit that the study loads is in the rule table, with its source."""

import csv
from pathlib import Path

import pandas as pd
import pytest

from utah_ejpi import investment_cost as ic

LOADED = {
    (2018, "federal_credit", "pv"),
    (2018, "federal_credit", "envelope"),
    (2018, "federal_credit", "heat_pump"),
    (2018, "federal_credit_joint_cap", "envelope_heat_pump"),
    (2018, "state_credit", "pv"),
    (2023, "federal_credit", "pv"),
    (2023, "federal_credit", "envelope"),
    (2023, "federal_credit", "heat_pump"),
    (2023, "state_credit", "pv"),
    (2026, "federal_credit", "pv"),
    (2026, "federal_credit", "envelope"),
    (2026, "federal_credit", "heat_pump"),
    (2026, "state_credit", "pv"),
}


@pytest.fixture(scope="module")
def rules() -> pd.DataFrame:
    return ic.read_package_table("policy_rules")


def test_every_loaded_credit_has_a_row(rules):
    columns = [rules["year"], rules["instrument"], rules["technology"]]
    found = set(zip(*columns, strict=True))
    assert LOADED <= found


def test_every_row_has_source_and_evidence(rules):
    assert rules["source"].notna().all() and rules["evidence_url"].notna().all()
    assert rules["evidence_url"].str.startswith("https://").all()


def test_no_duplicate_rule(rules):
    assert not rules.duplicated(["year", "instrument", "technology"]).any()


@pytest.fixture(scope="module")
def rebates() -> pd.DataFrame:
    return ic.read_package_table("utility_rebates")


def test_every_rebate_row_has_provider_source_and_evidence(rebates):
    providers = [
        "rocky_mountain_power",
        "gas_company",
        "uamps",
        "provo_city_power",
        "logan_city_light_power",
        "garkane_energy",
        "st_george_energy_services",
    ]
    assert rebates["provider"].isin(providers).all()
    assert rebates["source"].notna().all() and rebates["evidence_url"].notna().all()
    assert rebates["evidence_url"].str.startswith("https://").all()


def test_no_duplicate_rebate_row(rebates):
    keys = ["year", "measure", "heating", "cooling", "provider"]
    assert not rebates.duplicated(keys).any()


def test_heat_pump_rebates_reach_only_dwellings_with_electric_heat(rebates):
    """The electric company pays the heat pump only over an electric heating system.

    Its program pages exclude the conversion from gas, oil, wood or propane in every
    year; a row without that condition would pay the dwellings that do not qualify.
    """
    heat_pump = rebates[
        rebates["measure"].str.startswith("heat_pump")
        & (rebates["measure"] != "heat_pump_dual_fuel")
        & (rebates["provider"] == "rocky_mountain_power")
    ]
    assert not heat_pump.empty
    assert (heat_pump["heating"] == "electric").all()


def test_dual_fuel_rows_of_the_electric_company_need_a_gas_or_propane_system(rebates):
    """The dual fuel rebates of the electric companies need a gas or propane system."""
    rows = rebates[
        (rebates["measure"] == "heat_pump_dual_fuel")
        & (rebates["provider"].isin(["rocky_mountain_power", "provo_city_power"]))
    ]
    assert set(rows["year"]) == {2023, 2026}
    assert (rows["heating"] == "gas_or_propane").all()


def test_gas_company_rows_condition_on_gas_heat(rebates):
    gas = rebates[rebates["provider"] == "gas_company"]
    assert (gas["heating"] == "gas").all()


def test_every_policy_read_in_2026_has_its_rows(rebates):
    """The programs read on 2026-12-13 are loaded for the years of their documents."""
    need = {
        ("gas_company", "heat_pump_dual_fuel", 2026),
        ("rocky_mountain_power", "heat_pump_dual_fuel", 2026),
        ("provo_city_power", "heat_pump_dual_fuel", 2026),
        ("logan_city_light_power", "heat_pump_dual_fuel", 2026),
        ("garkane_energy", "heat_pump_conversion_other", 2026),
        ("rocky_mountain_power", "central_ac", 2026),
        ("uamps", "central_ac", 2026),
        ("st_george_energy_services", "central_ac", 2026),
    }
    have = set(
        zip(rebates["provider"], rebates["measure"], rebates["year"], strict=True)
    )
    assert need <= have


def test_per_ton_rows_are_the_ones_of_garkane(rebates):
    paid = rebates[rebates["per_ton_usd"] > 0]
    assert set(paid["provider"]) == {"garkane_energy"}
    assert (paid["flat_usd"] == 0).all()


def test_dual_fuel_amounts_use_the_lowest_published_value(rebates):
    """With an uncertain amount the lowest one is used (decision of 2026-12-13)."""
    rmp = rebates[
        (rebates["provider"] == "rocky_mountain_power")
        & (rebates["measure"] == "heat_pump_dual_fuel")
    ]
    gas = rebates[
        (rebates["provider"] == "gas_company")
        & (rebates["measure"] == "heat_pump_dual_fuel")
    ]
    assert (rmp["flat_usd"] == 1400.0).all()
    assert (gas["flat_usd"] == 850.0).all()


def test_each_year_has_the_rows_of_every_measure_of_the_envelope(rebates):
    needed = {"attic", "wall", "air_sealing", "duct_sealing"}
    for year in (2018, 2023, 2026):
        found = set(rebates[rebates["year"] == year]["measure"])
        assert needed <= found
        assert {"heat_pump_conversion_ducted", "heat_pump_upgrade"} <= found or (
            year == 2018
        )


REFERENCE_TABLES = Path(__file__).parents[1] / "data" / "reference" / "ut"


@pytest.mark.parametrize(
    "name", ["tariff_components.csv", "tax_components.csv", "aid_programs.csv"]
)
def test_reference_tables_have_the_same_number_of_fields_in_every_row(name):
    """A field with a comma must be quoted, or the table cannot be read."""
    path = REFERENCE_TABLES / name
    if not path.exists():
        pytest.skip("reference table not in this checkout")
    with path.open(encoding="utf-8", newline="") as handle:
        sizes = {len(row) for row in csv.reader(handle)}
    assert len(sizes) == 1
