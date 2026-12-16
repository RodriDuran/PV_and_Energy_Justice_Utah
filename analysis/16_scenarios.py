"""Scenarios of climate and prices for the energy burden, by tract.

Run from the project root: ``python analysis/16_scenarios.py``. It needs the hourly
temperature of every dwelling (``06_resimulation.py``), the climate lines of
``03_energy_requirement.py``, the annual bills of ``12_energy_cost.py`` (including
section F, ``config.RUN_SCENARIO_BILLS``), the incomes calibrated to the Census table
(``14_energy_burden.py``) and the residential prices of
``data/reference/<state>/residential_prices_seds.csv``.

Section A. Climate factor of every dwelling for a year colder or warmer than the
baseline, by ``config.CLIMATE_SCENARIO_SHIFTS`` degrees Celsius: the heating and the
cooling energy that it uses are multiplied by the ratio of the climate line
(degree-day sensitivity of ``energy_requirement.py``) at the shifted temperature of
its own weather file to the line at the baseline. The factor was compared with
EnergyPlus simulations of one dwelling in twelve (``10_climate_shift.py``): the
simulated change in the heating energy is predicted within 3 percent for shifts of -4
to +4 degrees, and in the cooling energy within 7 percent except at -4 degrees (18
percent). Writes ``data/interim/climate_factors_<state>.csv``.

Section B. Burden under every combination of the climate shifts and of two price
increases observed in Utah between 2010 and 2024: the largest rise in one year and
in three years of the residential price of each fuel
(``household_cost.largest_increase``). The increase is applied to the part of the
bill that depends on the energy (with its taxes), not to the fixed charge. For each
household and threshold of ``config.BURDEN_THRESHOLDS``: over the threshold today;
"at the limit" (not over today, over in at least one scenario); and "safe" (over in
none). By tract, with an interval from resampling the dwellings of the tract, and
the share over in the coldest, the warmest and the highest-price scenarios. Writes
``data/processed/tract_scenarios_<state>.csv``. Valid for Utah, with the state as
argument of the paths and files.
"""

import logging

import numpy as np
import pandas as pd

import climate_fit
import config
from utah_ejpi import climate
from utah_ejpi import energy_requirement as er
from utah_ejpi import household_cost as hc
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
RUNS = config.INTERIM / f"comfort_gap_resim_{STATE}" / "main"
FUEL_SERIES = {
    "electricity": "electricity_usd_per_mmbtu",
    "natural_gas": "natural_gas_usd_per_mmbtu",
    "propane": "propane_usd_per_mmbtu",
    "fuel_oil": "propane_usd_per_mmbtu",
}


def section_a_climate_factors() -> None:
    """Climate factor of the heating and cooling energy of every dwelling."""
    dwellings = climate_fit.read_dwellings(config.STATE)
    degree_days = pd.read_csv(
        config.INTERIM / f"climate_degree_days_{config.STATE}.csv", dtype={"id": str}
    )
    lines = {
        use: climate_fit.fit_sensitivity(use, dwellings, degree_days)
        for use in ("heating", "cooling")
    }
    buildings = sorted(int(p.stem) for p in RUNS.glob("*.parquet"))
    daily = np.empty((len(buildings), 365))
    for i, building in enumerate(buildings):
        series = pd.read_parquet(RUNS / f"{building}.parquet", columns=["t_out"])
        daily[i] = series["t_out"].to_numpy().reshape(365, 24).mean(axis=1)
    out = pd.DataFrame({"building_id": buildings})
    base_h, base_c = climate.degree_days(
        daily.T, config.HEATING_BASE_C, config.COOLING_BASE_C
    )
    for shift in config.CLIMATE_SCENARIO_SHIFTS:
        hdd, cdd = climate.degree_days(
            (daily + shift).T, config.HEATING_BASE_C, config.COOLING_BASE_C
        )
        out[f"heating_{shift:+g}"], _ = er.climate_factor(lines["heating"], hdd, base_h)
        out[f"cooling_{shift:+g}"], _ = er.climate_factor(lines["cooling"], cdd, base_c)
    out.to_csv(config.INTERIM / f"climate_factors_{STATE}.csv", index=False)
    for shift in config.CLIMATE_SCENARIO_SHIFTS:
        logging.info(
            "shift %+g: mean factor heating %.3f, cooling %.3f",
            shift,
            out[f"heating_{shift:+g}"].mean(),
            out[f"cooling_{shift:+g}"].mean(),
        )


def _annual_by_fuel(label: str) -> pd.DataFrame:
    """Read the fixed and variable annual bill by dwelling and fuel."""
    path = config.INTERIM / f"dwelling_cost_{label}_{STATE}.parquet"
    if not path.exists():
        raise SystemExit(
            f"{path.name} not found: set RUN_SCENARIO_BILLS = True in config.py and "
            "run 12_energy_cost.py first"
        )
    bills = pd.read_parquet(path)
    bills["fixed"] = bills["total"] - bills["variable"]
    return bills[["GEOID", "building_id", "energy_type", "fixed", "variable"]]


def _price_levels() -> dict[str, dict[str, float]]:
    """Largest observed rise of the price of each fuel in one and in three years."""
    prices = pd.read_csv(
        config.TARIFF_REFERENCE / "residential_prices_seds.csv"
    ).set_index("year")
    levels = {"none": {fuel: 0.0 for fuel in FUEL_SERIES}}
    for years in config.PRICE_SCENARIO_YEARS:
        levels[f"price_{years}y"] = {}
        for fuel, column in FUEL_SERIES.items():
            rise, year = hc.largest_increase(prices[column], years)
            levels[f"price_{years}y"][fuel] = rise
            logging.info(
                "%s, %d years: +%.1f %% (to %d)", fuel, years, 100 * rise, year
            )
    return levels


def _scenario_rows(expected: bool = False) -> pd.DataFrame:
    """Annual bill of every dwelling under each scenario, with income and weight.

    With ``expected`` the incomes are those of the expected year
    (``14_energy_burden.py``, section B) and the bills of the shifts of climate are
    the ones computed with the monthly energy and the tariffs of the expected year
    (``12_energy_cost.py``, section F).

    One column per combination of climate shift and price rise, named
    ``<shift>|<price level>`` (``+0|none`` is today), next to the calibrated income
    and the weight in households of each dwelling of each tract.
    """
    levels = _price_levels()
    shifts = [0.0, *config.CLIMATE_SCENARIO_SHIFTS]
    parts = {}
    year = "expected" if expected else "validation"
    for shift in shifts:
        label = year if shift == 0 else f"{year}_shift_{shift:+g}"
        parts[shift] = _annual_by_fuel(label)
    keys = ["GEOID", "building_id"]
    dwellings = (
        parts[0.0].groupby(keys, as_index=False)[["fixed", "variable"]].sum()[keys]
    )
    scenarios = {}
    for shift, table in parts.items():
        for name, rise in levels.items():
            factor = table["energy_type"].map(rise).fillna(0.0)
            bill = table["fixed"] + table["variable"] * (1.0 + factor)
            total = bill.groupby([table["GEOID"], table["building_id"]]).sum()
            scenarios[(shift, name)] = total
    matrix = pd.DataFrame(scenarios).reindex(pd.MultiIndex.from_frame(dwellings))
    matrix.columns = [f"{shift:+g}|{name}" for shift, name in matrix.columns]
    matrix = matrix.reset_index()

    label = "expected" if expected else "validation"
    suffix = "_expected" if expected else ""
    calibrated = pd.read_parquet(
        config.INTERIM / f"calibrated_incomes{suffix}_{STATE}.parquet"
    )
    weights = pd.read_parquet(config.INTERIM / f"dwelling_cost_{label}_{STATE}.parquet")
    weights = weights.groupby(keys)["weight"].max().reset_index()
    rows = calibrated.merge(matrix, on=keys, how="inner").merge(
        weights, on=keys, how="left"
    )
    rows["weight"] = rows["weight"] * rows["fraction"]
    return rows


def section_b_scenarios() -> None:
    """Burden under the climate and price scenarios and the households at the limit."""
    rows = _scenario_rows()
    income = rows["income"].to_numpy()
    columns = [c for c in rows.columns if "|" in c]
    base = "+0|none"
    specs = {}
    for limit in config.BURDEN_THRESHOLDS:
        tag = f"over_{round(100 * limit)}"
        over = {
            c: jd.burden_probability(rows[c].to_numpy(), income, limit) for c in columns
        }
        ever = np.max([over[c] for c in columns if c != base], axis=0)
        ever = np.maximum(ever, over[base])
        rows[f"{tag}_today"] = over[base]
        rows[f"{tag}_at_limit"] = np.clip(ever - over[base], 0.0, None)
        rows[f"{tag}_safe"] = 1.0 - ever
        rows[f"{tag}_any_scenario"] = ever
        coldest = f"{min(config.CLIMATE_SCENARIO_SHIFTS):+g}|none"
        warmest = f"{max(config.CLIMATE_SCENARIO_SHIFTS):+g}|none"
        dearest = f"+0|price_{max(config.PRICE_SCENARIO_YEARS)}y"
        rows[f"{tag}_coldest"] = over[coldest]
        rows[f"{tag}_warmest"] = over[warmest]
        rows[f"{tag}_highest_price"] = over[dearest]
        for suffix in (
            "today",
            "at_limit",
            "safe",
            "any_scenario",
            "coldest",
            "warmest",
            "highest_price",
        ):
            specs[f"{tag}_{suffix}"] = (f"{tag}_{suffix}", None)
    out = jd.resampled_ratios(
        rows, specs, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
    )
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    )[["GEOID", "buildings", "few_buildings"]]
    out = out.merge(burden, on="GEOID", how="left")
    out.to_csv(
        config.ROOT / "data" / "processed" / f"tract_scenarios_{STATE}.csv",
        index=False,
    )
    weight = rows.groupby("GEOID")["weight"].sum().reindex(out["GEOID"]).to_numpy()
    for name in specs:
        logging.info(
            "%s: households of the tracts %.3f, tracts median %.3f",
            name,
            np.average(out[name].fillna(0), weights=weight),
            out[name].median(),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_climate_factors()
    section_b_scenarios()
