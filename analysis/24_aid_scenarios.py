"""Aid to low-income households under three scenarios, by dwelling.

Run from the project root: ``python analysis/24_aid_scenarios.py``. It needs the
outputs of ``16_scenarios.py`` (bills and incomes by dwelling),
``11_tariff_assignment.py`` (companies of each tract), ``15_comfort_indicators.py``
(occupants) and the tables
``B17024`` and ``C18131`` of the baseline survey moved to the 2020 tracts
(``02_housing_stock.py``, section D).

Section A. Probability that a household of each tract has a person of the target
groups of the HEAT program (children under 6, persons of 60 or more, persons with a
disability), from the person shares of the survey tables and the mean size of the
low-income households. The probability of the first two groups is scaled by one factor
so that the state share matches the one of the microdata of the survey of 2018.

Section B. Aid of every dwelling under the scenarios ``none``, ``observed`` and
``all`` (and the observed scenario with the other two values of the electric credit):
eligibility by income, payment of HEAT, credit of the electric company and credit of
the gas company. Writes ``data/interim/aid_dwellings_<state>.parquet``.

Section C. Checks against independent figures: eligible households, mean payment,
participation, receivers of the electric credit and share of the target groups.
Writes
``data/results/tables/aid_validation_<state>.csv``.

The rules are in ``data/reference/<state>/aid_programs.csv``. Valid for Utah with the
state as argument of the paths; the groups and the survey tables are national.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_aid as ha
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
REFERENCE = config.ROOT / "data" / "reference" / STATE
ACS = config.INTERIM / f"acs5_{config.ACS_BASELINE_YEAR}_tracts2020"
TABLES = config.ROOT / "data" / "results" / "tables"
BASE = "+0|none"
DATE = f"{config.ACS_BASELINE_YEAR}-06-01"
SCENARIOS = ha.AID_SCENARIOS
VARIANTS = {
    "plan": ["heat_2018", "rmp_help_2018_plan", "dominion_eap_2018"],
    "leaflet": ["heat_2018", "rmp_help_2018_leaflet", "dominion_eap_2018"],
}
RESSTOCK = (
    config.RAW
    / "resstock"
    / "2025_amy2018_release_1"
    / f"metadata_annual_{STATE}"
    / f"{config.STATE}_upgrade0.parquet"
)
PUMS = config.RAW / "pums_2018" / "1-Year" / f"psam_h{config.STATE_FIPS}.csv"


def _pums_households(expected: bool = False) -> pd.DataFrame:
    """Households of the microdata with low income and groups (2018 or the last year).

    With ``expected`` the five-year microdata ending in ``config.INCOME_TABLE_YEAR``
    (incomes in dollars of that year, so the poverty line of 2018 is moved with the
    consumer price index).
    """
    if expected:
        path = (
            config.RAW
            / f"pums_{config.INCOME_TABLE_YEAR}"
            / "5-Year"
            / f"psam_h{config.STATE_FIPS}.csv"
        )
    else:
        path = PUMS
    columns = ["WGTP", "NP", "HINCP", "ADJINC", "R60", "HUPAC"]
    h = pd.read_csv(
        path,
        usecols=[*columns, "TYPEHUGQ" if expected else "TYPE"],
        low_memory=False,
    ).rename(columns={"TYPEHUGQ": "TYPE"})
    h = h[(h["TYPE"] == 1) & (h["NP"] > 0) & h["HINCP"].notna() & (h["WGTP"] > 0)]
    h = h.assign(income=h["HINCP"] * h["ADJINC"] / 1e6)
    line = jd.poverty_line(h["NP"].to_numpy())
    if expected:
        index = pd.read_csv(config.ROOT / "data" / "reference" / "cpi_u_annual.csv")
        line = line * jd.price_factor(
            index, config.ACS_BASELINE_YEAR, config.INCOME_TABLE_YEAR
        )
    h = h.assign(eligible=ha.eligible_by_income(h["income"], line))
    h["target"] = (h["R60"] > 0) | h["HUPAC"].isin([1, 3])
    return h[h["eligible"]]


def section_a_group_probability(expected: bool = False) -> pd.DataFrame:
    """Probability of a target group by tract, scaled to the state share of the year.

    The tables of the 2014-2018 survey and the microdata of 2018 for the baseline
    year; with ``expected`` the tables and microdata of
    ``config.INCOME_TABLE_YEAR``.
    """
    folder = (
        config.RAW / "acs" / f"acs5_{config.INCOME_TABLE_YEAR}" if expected else ACS
    )
    age = pd.read_csv(folder / f"B17024_tract_{STATE}.csv", dtype={"GEOID": str})
    dis = pd.read_csv(folder / f"C18131_tract_{STATE}.csv", dtype={"GEOID": str})
    shares = ha.group_person_shares(age, dis)
    pums = _pums_households(expected)
    size = float(np.average(pums["NP"], weights=pums["WGTP"]))
    target = float(np.average(pums["target"], weights=pums["WGTP"]))
    for name in ("child_share", "elderly_share", "disabled_share"):
        shares[name] = shares[name].fillna(shares[name].mean())
    child = ha.household_group_probability(shares["child_share"], size)
    elderly = ha.household_group_probability(shares["elderly_share"], size)
    weight = (shares["low_income_persons"] / size).to_numpy()
    model = float(
        np.average(ha.combine_group_probabilities(child, elderly), weights=weight)
    )
    factor = target / model
    shares["p_child"] = np.clip(child * factor, 0.0, 1.0)
    shares["p_elderly"] = np.clip(elderly * factor, 0.0, 1.0)
    shares["p_disabled"] = ha.household_group_probability(
        shares["disabled_share"], size
    )
    shares["p_any"] = ha.combine_group_probabilities(
        shares["p_child"], shares["p_elderly"], shares["p_disabled"]
    )
    logging.info(
        "target groups: mean size of low-income households %.2f, share of children or "
        "60+ in the microdata %.3f, in the tracts before scaling %.3f (factor %.3f)",
        size,
        target,
        model,
        factor,
    )
    shares.attrs.update(size=size, target=target, model=model, factor=factor)
    return shares


def _expected_rows() -> pd.DataFrame:
    """Income of the expected year, weight and annual bill of the expected year."""
    bills = pd.read_parquet(config.INTERIM / f"dwelling_cost_expected_{STATE}.parquet")
    per_dwelling = (
        bills.groupby(KEYS)
        .agg(bill=("total", "sum"), weight=("weight", "max"))
        .reset_index()
    )
    calibrated = pd.read_parquet(
        config.INTERIM / f"calibrated_incomes_expected_{STATE}.parquet"
    )
    rows = calibrated.merge(per_dwelling, on=KEYS, how="inner")
    rows["weight"] = rows["weight"] * rows["fraction"]
    return rows[[*KEYS, "income", "weight", "bill"]].rename(columns={"bill": BASE})


def _dwellings(expected: bool = False) -> pd.DataFrame:
    """Income, weight, occupants, bill, fuels and tariffs of every dwelling."""
    scenarios = importlib.import_module("16_scenarios")
    comfort = importlib.import_module("15_comfort_indicators")
    if expected:
        rows = _expected_rows()
    else:
        rows = scenarios._scenario_rows()[[*KEYS, "income", "weight", BASE]]
    occupants = comfort._dwellings()[[*KEYS, "occupants"]]
    rows = rows.merge(occupants, on=KEYS, how="inner")
    fuels = pd.read_parquet(
        RESSTOCK,
        columns=[
            "bldg_id",
            "in.heating_fuel",
            "in.water_heater_fuel",
            "in.tenure",
            "in.geometry_building_type_acs",
        ],
    ).rename(columns={"bldg_id": "building_id"})
    rows = rows.merge(fuels, on="building_id", how="left")
    rows["propane_oil"] = rows["in.heating_fuel"].isin(["Propane", "Fuel Oil"])
    rows["uses_gas"] = (rows["in.heating_fuel"] == "Natural Gas") | (
        rows["in.water_heater_fuel"] == "Natural Gas"
    )
    return rows.rename(columns={BASE: "bill"})


def heat_burden_cost(
    d: pd.DataFrame,
    expected: bool,
    fuel: np.ndarray | None = None,
    bill: np.ndarray | None = None,
) -> np.ndarray:
    """Annual energy cost that measures the burden in the HEAT payment of each dwelling.

    ``config.HEAT_BURDEN_READING`` chooses how the program measures the burden: with
    ``"bill"`` it is the modeled bill of the household; with ``"policy"`` it is the
    cost standard of the table for the heating fuel and the type of dwelling, and in
    the baseline year, when the household that pays all its energy directly could use
    its bill instead, the larger of the two (the one that gives the larger payment);
    the households with the energy included in the rent (``rent_included``) use the
    table.

    Parameters
    ----------
    d : pandas.DataFrame
        Dwellings with ``bill``, ``in.heating_fuel``, ``in.geometry_building_type_acs``
        and, for the baseline year, ``rent_included``.
    expected : bool
        True for the expected year, where the table applies to every household.
    fuel : numpy.ndarray of str, optional
        Heating fuel after a measure (keys of the cost table); by default the fuel of
        the dwelling.
    bill : numpy.ndarray, optional
        Bill of the household after a measure; by default its ``bill``.
    """
    own = d["bill"].to_numpy(float) if bill is None else np.asarray(bill, float)
    if config.HEAT_BURDEN_READING == "bill":
        return own
    standards = ha.read_cost_standards(REFERENCE / "heat_cost_standards.csv")
    key = ha.standard_fuel(d["in.heating_fuel"]) if fuel is None else fuel
    table = ha.energy_cost_standard(
        key,
        ha.is_apartment(d["in.geometry_building_type_acs"]),
        standards,
        config.HEAT_STANDARDS_DATE["expected" if expected else "baseline"],
    )
    if expected:
        return table
    return np.where(d["rent_included"].to_numpy(bool), table, np.maximum(own, table))


def _rent_included(d: pd.DataFrame, seed: int) -> np.ndarray:
    """Dwellings drawn with their energy included in the rent (baseline year)."""
    columns = ["TYPE", "WGTP", "TEN", "BLD", "HFL", "ELEFP", "GASFP", "FULFP"]
    pums = pd.read_csv(PUMS, usecols=columns, low_memory=False)
    shares = ha.rent_included_shares(pums, config.HEAT_RENT_DEFINITION)
    return ha.draw_rent_included(
        d["in.tenure"], d["in.geometry_building_type_acs"], shares, seed
    )


def section_b_aid(shares: pd.DataFrame, expected: bool = False) -> pd.DataFrame:
    """Aid of every dwelling under the scenarios; writes the table.

    With ``expected`` the incomes, bills and poverty lines are those of
    ``config.EXPECTED_YEAR`` (``14_energy_burden.py``, section B), the programs in
    force on the date of that year are applied and the table is written with the
    suffix ``_expected``; the variants of the plan and the leaflet are only of 2018.
    """
    aid = ha.read_aid_table(REFERENCE / "aid_programs.csv")
    d = _dwellings(expected).reset_index(drop=True)
    date = f"{config.EXPECTED_YEAR}-06-01" if expected else DATE
    seed = config.INDICATOR_SEED
    p_any = d["GEOID"].map(shares.set_index("GEOID")["p_any"])
    d["target_group"] = ha.draw_group(p_any.to_numpy(), seed)
    mode = "current" if expected else "validation"
    electric = pd.read_csv(
        config.INTERIM / f"tract_assignment_electricity_{mode}_{STATE}.csv",
        dtype={"GEOID": str},
    )
    gas = pd.read_csv(
        config.INTERIM / f"tract_assignment_gas_{STATE}.csv", dtype={"GEOID": str}
    )
    electric = electric.assign(
        key=electric["tariff_id"] + "|" + electric["jurisdiction_id"].fillna("")
    )
    drawn_key = ha.draw_by_shares(d["GEOID"], electric, column="key", seed=seed + 1)
    d["electric_tariff"] = drawn_key.str.split("|").str[0]
    d["electric_jurisdiction"] = drawn_key.str.split("|").str[1]
    drawn = ha.draw_by_shares(d["GEOID"], gas, seed=seed + 2)
    d["gas_tariff"] = drawn.where(d["uses_gas"], "")
    d["poverty_line"] = jd.poverty_line(d["occupants"].to_numpy())
    if expected:
        index = pd.read_csv(config.ROOT / "data" / "reference" / "cpi_u_annual.csv")
        d["poverty_line"] = d["poverty_line"] * jd.price_factor(
            index, config.ACS_BASELINE_YEAR, config.EXPECTED_YEAR
        )
    out = d[[*KEYS, "weight", "income", "bill", "target_group", "propane_oil"]].copy()
    out["electric_tariff"] = d["electric_tariff"]
    out["electric_jurisdiction"] = d["electric_jurisdiction"]
    out["gas_tariff"] = d["gas_tariff"]
    out["poverty_line"] = d["poverty_line"]
    out["in.heating_fuel"] = d["in.heating_fuel"]
    out["in.geometry_building_type_acs"] = d["in.geometry_building_type_acs"]
    if not expected:
        d["rent_included"] = _rent_included(d, seed + 4)
        out["rent_included"] = d["rent_included"]
    cost = heat_burden_cost(d, expected)
    for scenario in SCENARIOS:
        part = ha.household_aid(d, aid, date, scenario, seed=seed + 3, burden_cost=cost)
        if scenario == "none":
            out["eligible"] = part["eligible"]
        for column in ("recipient", "heat", "electric_credit", "gas_credit", "total"):
            out[f"{column}_{scenario}"] = part[column]
        out.attrs[f"factor_{scenario}"] = part.attrs["calibration_factor"]
        own = ha.household_aid(
            d, aid, date, scenario, seed=seed + 3, burden_cost=d["bill"].to_numpy()
        )
        out[f"total_{scenario}_bill"] = own["total"]
    for label, programs in () if expected else VARIANTS.items():
        part = ha.household_aid(
            d,
            aid,
            date,
            "observed",
            seed=seed + 3,
            programs=programs,
            burden_cost=cost,
        )
        out[f"total_observed_{label}"] = part["total"]
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    suffix = "_expected" if expected else ""
    out.to_parquet(
        config.INTERIM / f"aid_dwellings{suffix}_{STATE}.parquet", index=False
    )
    return out


def section_c_validation(table: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Compare the aid with independent figures and write the table."""
    w = table["weight"].to_numpy()
    eligible = table["eligible"].to_numpy()
    aid = ha.read_aid_table(REFERENCE / "aid_programs.csv")
    heat = aid[aid["program_id"] == "heat_2018"].iloc[0]
    rows = [
        (
            "households with income up to 1.5 times the poverty line, model",
            float(np.sum(w * eligible)),
        ),
        ("same, LIHEAP report of fiscal year 2018 (ACS 2013-2017)", 161789.0),
        (
            "same, microdata of the survey of 2018 (one year)",
            float(_pums_households()["WGTP"].sum()),
        ),
        (
            "mean HEAT payment of the eligible households, scenario all",
            float(np.average(table["heat_all"][eligible], weights=w[eligible])),
        ),
        ("mean HEAT benefit of Utah in fiscal year 2018 (LIHEAP report)", 374.0),
        (
            "recipients over eligible households, scenario observed",
            float(np.sum(w * table["recipient_observed"]) / np.sum(w * eligible)),
        ),
        ("participation of the table", float(heat["participation"])),
        (
            "households that receive the electric credit, scenario observed",
            float(np.sum(w * (table["electric_credit_observed"] > 0))),
        ),
        ("recipients of the credit in 2018, mean of the monthly report", 23344.0),
        (
            "share of eligible households in a target group, model",
            float(np.average(table["target_group"][eligible], weights=w[eligible])),
        ),
        (
            "share with children under 6 or 60+, microdata (no disability)",
            shares.attrs["target"],
        ),
        ("scale factor of the groups", shares.attrs["factor"]),
        (
            "aid of the observed scenario over the bills of the eligible, percent",
            float(
                100.0
                * np.sum(w * table["total_observed"] * eligible)
                / np.sum(w * table["bill"] * eligible)
            ),
        ),
    ]
    result = pd.DataFrame(rows, columns=["measure", "value"])
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / f"aid_validation_{STATE}.csv", index=False)
    logging.info("validation of the aid:\n%s", result.round(3).to_string())
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    probability = section_a_group_probability()
    dwellings = section_b_aid(probability)
    section_c_validation(dwellings, probability)
    if config.RUN_EXPECTED_COST:
        section_b_aid(section_a_group_probability(expected=True), expected=True)
