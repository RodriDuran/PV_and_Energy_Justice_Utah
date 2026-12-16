"""Cost of the energy by end use, by household composition and income.

Run from the project root: ``python analysis/18_end_use_description.py``. It needs the
monthly energy of every dwelling (``end_use_monthly``), the annual bills of
``12_energy_cost.py``, the incomes calibrated to the Census table
(``14_energy_burden.py``) and the 2018 tract tables of the American Community Survey
in 2020 geography (``data/interim/acs5_2018_tracts2020``).

This is a description, not an indicator. The part of the bill that depends on the
energy is shared among the end uses of each fuel in proportion to their kWh
(``household_cost.end_use_costs``); the fixed charge is shown as one more item.

Section A. By household (ResStock dwellings with the income calibrated to the Census
table): dollars per year, share of the bill and share of the income of each group of
end uses, by number of persons, tenure, type of building, main heating fuel, income
class (income over the poverty line of the household size) and persons by income
class. Each row reports the number of buildings behind it. Writes
``end_use_cost_by_household_<state>.csv`` in ``data/results/tables``.

Section B. By tract: dollars per year and share of the bill of each group of end uses,
with an interval from resampling the dwellings, and the composition of the tract
from the Census (households of one person, of six or more, renters, persons under 18,
persons of 65 or more, households with income under 25,000 dollars). The tracts are
compared in fifths of each characteristic and with the rank correlation. Writes
``data/processed/tract_end_use_cost_<state>.csv`` and
``end_use_cost_vs_composition_<state>.csv``. Part of these relations is built into the
data (the mix of tenure and building type and the income come from the Census table):
they describe, they do not test. The comparison is between tracts, not between
households.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import end_use_monthly as eum
from utah_ejpi import energy_insecurity as ei
from utah_ejpi import household_cost as hc
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
PROCESSED = config.ROOT / "data" / "processed"
ACS = config.INTERIM / "acs5_2018_tracts2020"
KEYS = ["GEOID", "building_id"]
FUELS = ("electricity", "natural_gas", "propane", "fuel_oil", "wood")
GROUPS = [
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
]
CLASS_LIMITS = [1.0, 2.0, 4.0]
CLASS_LABELS = ["under_1", "1_to_2", "2_to_4", "4_or_more"]


def _annual_group_energy() -> pd.DataFrame:
    monthly = pd.read_parquet(PROCESSED / f"end_use_monthly_{STATE}.parquet")
    grouped = eum.group_monthly(monthly, include_solar=False)
    columns = [c for c in grouped.columns if c.endswith("_kwh") and c not in KEYS]
    annual = grouped.groupby(KEYS)[columns].sum().fillna(0.0)
    return annual.drop(
        columns=[c for c in annual.columns if c.startswith("electric_vehicle")],
        errors="ignore",
    )


def _prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = config.INTERIM / f"dwelling_cost_validation_{STATE}.parquet"
    bills = pd.read_parquet(path)
    per = (
        bills.groupby([*KEYS, "energy_type"])
        .agg(variable=("variable", "sum"), kwh=("kwh", "sum"))
        .reset_index()
    )
    per["price"] = per["variable"] / per["kwh"].where(per["kwh"] > 1.0)
    table = per.pivot_table(index=KEYS, columns="energy_type", values="price")
    table.columns = [f"price_{c}" for c in table.columns]
    for fuel in FUELS:
        column = f"price_{fuel}"
        if column not in table.columns:
            table[column] = np.nan
        tract_mean = table.groupby("GEOID")[column].transform("mean")
        filled = table[column].fillna(tract_mean).fillna(table[column].mean())
        table[column] = filled.fillna(0.0)
    totals = per.groupby(KEYS).agg(variable=("variable", "sum"), kwh=("kwh", "sum"))
    return table, totals


def _households() -> pd.DataFrame:
    comfort = importlib.import_module("15_comfort_indicators")
    annual = _annual_group_energy()
    prices, totals = _prices()
    index = annual.index
    cost = hc.end_use_costs(annual, prices.reindex(index))
    for group in GROUPS:
        if f"cost_{group}" not in cost.columns:
            cost[f"cost_{group}"] = 0.0
    dwellings = comfort._dwellings()
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    dwellings = dwellings.merge(ei.resstock_predictors(path), on="building_id")
    calibrated = pd.read_parquet(config.INTERIM / f"calibrated_incomes_{STATE}.parquet")
    rows = (
        calibrated.merge(dwellings, on=KEYS, how="inner")
        .merge(cost.reset_index(), on=KEYS, how="left")
        .merge(totals["variable"].reset_index(), on=KEYS, how="left")
    )
    rows["weight"] = rows["weight"] * rows["fraction"]
    rows["fixed"] = (rows["bill"] - rows["variable"]).clip(lower=0.0)
    allocated = rows[[f"cost_{g}" for g in GROUPS]].sum(axis=1)
    logging.info(
        "variable bill allocated to the groups: %.3f of the total (electric vehicle "
        "and unassigned left out)",
        np.average(allocated, weights=rows["weight"])
        / np.average(rows["variable"], weights=rows["weight"]),
    )
    rows["persons_class"] = rows["occupants"].clip(upper=6).astype(int).astype(str)
    rows.loc[rows["occupants"] >= 6, "persons_class"] = "6_or_more"
    ratio = rows["income"] / jd.poverty_line(rows["occupants"])
    rows["income_class"] = pd.cut(
        ratio, [-np.inf, *CLASS_LIMITS, np.inf], labels=CLASS_LABELS, right=False
    ).astype(str)
    rows["tenure"] = np.where(rows["renter"] > 0, "renter", "owner")
    return rows


def _summary(rows: pd.DataFrame, by: list[str], label: str) -> pd.DataFrame:
    parts = []
    value_columns = [f"cost_{g}" for g in GROUPS] + ["fixed", "bill", "income"]
    for key, g in rows.groupby(by):
        w = g["weight"].to_numpy()
        means = {c: np.average(g[c], weights=w) for c in value_columns}
        row = {
            "view": label,
            "class": "|".join(map(str, key if isinstance(key, tuple) else (key,))),
            "buildings": int(g["building_id"].nunique()),
            "households": float(w.sum()),
        }
        for c in value_columns:
            row[f"mean_{c}"] = means[c]
        for c in [f"cost_{g_}" for g_ in GROUPS] + ["fixed"]:
            row[f"share_bill_{c}"] = means[c] / means["bill"]
            row[f"share_income_{c}"] = means[c] / means["income"]
        row["share_income_bill"] = means["bill"] / means["income"]
        parts.append(row)
    return pd.DataFrame(parts)


def section_a_households() -> pd.DataFrame:
    """Cost by end use by household characteristic and income class."""
    rows = _households()
    views = {
        "persons": ["persons_class"],
        "tenure": ["tenure"],
        "building": ["building"],
        "heating_fuel": ["heat_fuel"],
        "income_class": ["income_class"],
        "persons_by_income": ["persons_class", "income_class"],
        "all": [],
    }
    tables = []
    for label, by in views.items():
        if not by:
            rows["_all"] = "all"
            tables.append(_summary(rows, ["_all"], label))
        else:
            tables.append(_summary(rows, by, label))
    out = pd.concat(tables, ignore_index=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES / f"end_use_cost_by_household_{STATE}.csv", index=False)
    show = out[out["view"].isin(["all", "persons", "income_class"])]
    for _, r in show.iterrows():
        logging.info(
            "%s %s: %d buildings, bill %.0f, heating %.0f, cooling %.0f, "
            "hot water %.0f, fixed %.0f, bill over income %.3f",
            r["view"],
            r["class"],
            r["buildings"],
            r["mean_bill"],
            r["mean_cost_heating"],
            r["mean_cost_cooling"],
            r["mean_cost_hot_water"],
            r["mean_fixed"],
            r["share_income_bill"],
        )
    return rows


def _census_composition() -> pd.DataFrame:
    def read(table: str) -> pd.DataFrame:
        return pd.read_csv(ACS / f"{table}_tract_{STATE}.csv", dtype={"GEOID": str})

    def total(frame: pd.DataFrame, codes: list[str]) -> pd.Series:
        keep = frame[frame["variable"].isin(codes)]
        return keep.groupby("GEOID")["estimate"].sum()

    size = read("B25009")
    hh = total(size, ["B25009_001"])
    one = total(size, ["B25009_003", "B25009_011"])
    six = total(size, ["B25009_008", "B25009_009", "B25009_016", "B25009_017"])
    renter = total(size, ["B25009_010"])
    age = read("B01001")
    pop = total(age, ["B01001_001"])
    under18 = total(
        age,
        [f"B01001_{i:03d}" for i in (3, 4, 5, 6)]
        + [f"B01001_{i:03d}" for i in (27, 28, 29, 30)],
    )
    over65 = total(
        age,
        [f"B01001_{i:03d}" for i in range(20, 26)]
        + [f"B01001_{i:03d}" for i in range(44, 50)],
    )
    income = read("B19001")
    income_hh = total(income, ["B19001_001"])
    low = total(income, [f"B19001_{i:03d}" for i in (2, 3, 4, 5)])
    return pd.DataFrame(
        {
            "share_one_person": one / hh,
            "share_six_or_more": six / hh,
            "share_renters": renter / hh,
            "share_under_18": under18 / pop,
            "share_65_or_more": over65 / pop,
            "share_income_under_25k": low / income_hh,
        }
    ).reset_index()


def section_b_tracts(rows: pd.DataFrame) -> None:
    """Cost by end use by tract and comparison with the composition of the tract."""
    specs = {}
    for group in [*GROUPS, "fixed"]:
        column = f"cost_{group}" if group != "fixed" else "fixed"
        rows[f"share_{group}"] = rows[column]
        specs[f"cost_{group}"] = (column, None)
        specs[f"share_bill_{group}"] = (column, "bill")
    out = jd.resampled_ratios(
        rows, specs, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
    )
    burden = pd.read_csv(PROCESSED / f"tract_burden_{STATE}.csv", dtype={"GEOID": str})
    out = out.merge(burden[["GEOID", "buildings", "few_buildings"]], on="GEOID")
    census = _census_composition()
    out = out.merge(census, on="GEOID", how="left")
    out.to_csv(PROCESSED / f"tract_end_use_cost_{STATE}.csv", index=False)

    table = out[~out["few_buildings"].astype(bool)]
    composition = [c for c in census.columns if c != "GEOID"]
    outcomes = [f"share_bill_{g}" for g in [*GROUPS, "fixed"]] + [
        f"cost_{g}" for g in ["heating", "cooling", "hot_water", "fixed"]
    ]
    result = []
    for variable in composition:
        valid = table.dropna(subset=[variable])
        fifth = pd.qcut(valid[variable], 5, labels=False, duplicates="drop")
        for q, g in valid.groupby(fifth):
            row = {
                "characteristic": variable,
                "fifth": int(q) + 1,
                "tracts": len(g),
                "mean_characteristic": g[variable].mean(),
            }
            for c in outcomes:
                row[c] = g[c].mean()
            result.append(row)
        for c in outcomes:
            result.append(
                {
                    "characteristic": variable,
                    "fifth": 0,
                    "tracts": len(valid),
                    "outcome": c,
                    "spearman": valid[variable].corr(valid[c], method="spearman"),
                }
            )
    pd.DataFrame(result).to_csv(
        TABLES / f"end_use_cost_vs_composition_{STATE}.csv", index=False
    )
    for c in ["share_bill_heating", "share_bill_cooling", "share_bill_fixed"]:
        for variable in composition:
            logging.info(
                "%s vs %s: rho %.2f",
                c,
                variable,
                table[variable].corr(table[c], method="spearman"),
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_b_tracts(section_a_households())
