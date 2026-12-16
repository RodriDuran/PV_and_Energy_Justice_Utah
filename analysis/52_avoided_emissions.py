"""Greenhouse gas emissions avoided by each scenario, by tract.

Run from the project root: ``python analysis/52_avoided_emissions.py`` with
``config.RUN_AVOIDED_EMISSIONS = True``. It needs the series of
``43_scenario_runs.py``, the savings of ``44_scenario_savings.py``, the panels of
``45_scenario_pv.py``, the hourly yield of the sites of ``25_pv_bills.py`` and the
Cambium 2023 files (``data/raw/emissions/cambium2023``, from the Zenodo record
14907943). It takes about ten minutes.

Section A. For the seven scenarios, both energy versions and both years, the emissions
of each dwelling before and after the scenario are compared (kg of CO2e per year):

* Electricity. The change of the electricity of the measure (``scenario_savings``) is
  multiplied by an effective factor: the hourly change of the simulated electricity of
  the dwelling with the measure (``45_scenario_pv.hourly_change``) weighted with the
  hourly factor of the grid, kept between the lowest and the highest hourly factor
  (and the mean factor when the simulated annual change is under 50 kWh). Expected
  year: long-run marginal emission rate of the generation area of the state, month-hour
  averages of the Cambium scenario, interpolated linearly between the solve years.
  Baseline year: Cambium has no data before 2025, so the combustion intensity of the
  area in that year (eGRID, in-region generation) is used as a constant factor.
* Gas, propane and fuel oil. The change of the energy of each fuel is multiplied by the
  factor of the Department of Energy for fuels burned on site.
* Panels. The generation of the dwelling is weighted with the hourly factor and the
  hourly yield of its site (flat or pitched roof). The energy that the dwelling does
  not consume is exported and displaces grid generation at the same hourly factor.

The savings of the measures are multiplied by ``config.LABEL_REALIZATION`` (the
realization rate of the labels); the energy that closes the comfort gap with the own
equipment and the panels are not. Both the modeled and the realized figures are
written. ``kg_combustion`` counts the direct emissions; ``kg_total`` adds the emissions
of extraction, processing and transport (not available for the baseline year).

Writes ``avoided_emissions_<state>.csv`` in ``data/results/tables``: per tract,
scenario, version and year, the mean avoided emissions per household where the
scenario applies, the households where it applies and the total avoided tonnes.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import emissions as em

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
BASELINE_YEAR = 2018
MODELS = config.INTERIM / f"scenario_models_{STATE}"
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
CAMBIUM = config.RAW / "emissions" / "cambium2023"
MIN_CHANGE_KWH = 50.0
KINDS = ("combustion", "total")
FUEL_COLUMNS = {
    "d_natural_gas_kwh": "natural_gas",
    "d_propane_kwh": "propane",
    "d_fuel_oil_kwh": "fuel_oil",
}
MEASURE_NAMES = {
    "envelope": "envelope",
    "heat_pump": "heat_pump",
    "dual_fuel": "dual_fuel",
    "combined": "combined",
}


def _mod(name: str):
    return importlib.import_module(name)


def _grid_factors(year: int) -> dict[str, np.ndarray | None]:
    """Hourly factor of the grid in kg CO2e per kWh, by kind of count."""
    if year == BASELINE_YEAR:
        value = em.read_historical_intensity(
            CAMBIUM / "GEA_historical_emissions_intensities 2-13-24.csv",
            _area(),
            year,
            config.GWP_CH4,
            config.GWP_N2O,
        )
        return {"combustion": np.full(em.HOURS, value), "total": None}
    table = em.read_cambium_month_hour(
        CAMBIUM / "Cambium23_allScenarios_month-hour_gea.csv", _area()
    )
    return {
        kind: em.grid_factor(
            table,
            config.EMISSIONS_SCENARIO,
            year,
            config.EMISSIONS_METRIC,
            precombustion=kind == "total",
        )
        for kind in KINDS
    }


def _area() -> str:
    return em.gea_of_state(
        CAMBIUM / "gea_mappings_and_shapefiles" / "county_to_gea_mapping_cambium23.csv",
        config.STATE,
    )


def _effective(change: np.ndarray, factor: np.ndarray) -> float:
    """Factor of an hourly change of electricity, kept inside the hourly range."""
    total = change.sum()
    if abs(total) < MIN_CHANGE_KWH:
        return float(factor.mean())
    return float(np.clip((change * factor).sum() / total, factor.min(), factor.max()))


def _electricity_factors(buildings, factors_by_year) -> dict[int, pd.DataFrame]:
    """Effective factor of the electricity change by year, dwelling and measure."""
    pv = _mod("45_scenario_pv")
    cases = [
        ("envelope", "envelope", "current"),
        ("envelope", "envelope", "normative"),
        ("heat_pump", "heat_pump", "current"),
        ("heat_pump", "heat_pump", "normative"),
        ("dual_fuel", "dual_fuel", "current"),
        ("dual_fuel", "dual_fuel", "normative"),
        ("combined", "combined", "current"),
        ("combined", "combined", "normative"),
        ("own_equipment", None, "normative"),
    ]
    rows = {year: [] for year in factors_by_year}
    for b in buildings:
        for measure, version, variant in cases:
            change = pv.hourly_change(int(b), version, variant)
            if change is None:
                continue
            for year, factors in factors_by_year.items():
                row = {"building_id": int(b), "measure": measure, "variant": variant}
                for kind, factor in factors.items():
                    if factor is not None:
                        row[kind] = _effective(change, factor)
                rows[year].append(row)
    return {year: pd.DataFrame(found) for year, found in rows.items()}


def _panel_factors(year: int, factors) -> pd.DataFrame:
    """Factor of the generation of every dwelling with panels, by kind."""
    base = pd.read_parquet(config.INTERIM / f"pv_dwelling_inputs_{STATE}.parquet")[
        [*KEYS, "site_id", "flat"]
    ]
    if base.drop_duplicates().duplicated(KEYS).any():
        raise ValueError("a dwelling has two different sites or roof types.")
    base = base.drop_duplicates()
    path = (
        config.INTERIM / f"pv_site_hourly_yield_{STATE}.npz"
        if year == BASELINE_YEAR
        else config.INTERIM / f"pv_site_hourly_yield_expected_{STATE}.npz"
    )
    yields = np.load(path, allow_pickle=True)
    sites = list(yields["sites"])
    out = []
    for flat, key in ((True, "flat"), (False, "pitched")):
        profile = yields[key]
        row = {"site_id": sites, "flat": flat}
        for kind, factor in factors.items():
            if factor is None:
                continue
            row[f"pv_{kind}"] = [
                em.profile_factor(p, factor) if p.sum() > 0 else float(factor.mean())
                for p in profile
            ]
        out.append(pd.DataFrame(row))
    table = pd.concat(out, ignore_index=True)
    base = base.assign(flat=base["flat"].astype(bool))
    merged = base.merge(table, on=["site_id", "flat"], how="left")
    if merged[[c for c in merged if c.startswith("pv_")]].isna().any().any():
        raise ValueError("some dwellings have no yield profile.")
    return merged.drop(columns=["site_id", "flat"])


def _scenario_rows(scenario, variant, year, groups, relief, measures, panels):
    """Rows (dwelling, measure change, panels) that a scenario leaves, one year."""
    names = relief._names(scenario, groups).rename("version")
    names = names[names != "none"].rename_axis("building_id").reset_index()
    wanted = names["version"].where(names["version"] != "base", "own_equipment")
    names = names.assign(measure=wanted)
    sel = measures[(measures["variant"] == variant) & (measures["year"] == year)]
    if scenario in relief.PV_SCENARIOS:
        pv = panels[
            (panels["scenario"] == scenario)
            & (panels["variant"] == variant)
            & (panels["year"] == year)
        ][[*KEYS, "weight", "generation_kwh"]]
        rows = pv.merge(names, on="building_id", how="inner")
        rows = rows.merge(
            sel.drop(columns=["weight", "bill_today", "bill_after", "saving"]),
            on=[*KEYS, "measure"],
            how="left",
        )
    else:
        rows = sel.merge(names.drop(columns="measure"), on="building_id")
        rows = rows[rows["measure"] == rows["version"]].copy()
        rows["generation_kwh"] = 0.0
    return rows


def section_a_emissions(years=(BASELINE_YEAR, config.EXPECTED_YEAR)) -> None:
    """Compute the avoided emissions of every scenario, version and year."""
    relief = _mod("46_scenario_relief")
    groups = pd.read_csv(MODELS / "dwellings.csv").set_index("bldg_id")["group"]
    measures = pd.read_parquet(PROCESSED / f"scenario_savings_{STATE}.parquet")
    panels = pd.read_parquet(PROCESSED / f"scenario_pv_{STATE}.parquet")
    results = []
    all_factors = {year: _grid_factors(year) for year in years}
    all_electricity = _electricity_factors(groups.index, all_factors)
    for year in years:
        factors = all_factors[year]
        electricity = all_electricity[year]
        panel_factor = _panel_factors(year, factors)
        logging.info("%d factors ready", year)
        for variant in ("current", "normative"):
            for scenario in (*relief.MEASURE_SCENARIOS, *relief.PV_SCENARIOS):
                rows = _scenario_rows(
                    scenario, variant, year, groups, relief, measures, panels
                )
                rows = rows.merge(
                    electricity[electricity["variant"] == variant]
                    .drop(columns="variant")
                    .rename(columns={k: f"e_{k}" for k in KINDS}),
                    on=["building_id", "measure"],
                    how="left",
                ).merge(panel_factor, on=KEYS, how="left")
                for column in ("d_electricity_kwh", *FUEL_COLUMNS):
                    rows[column] = rows[column].fillna(0.0)
                realization = np.where(
                    rows["measure"] == "own_equipment", 1.0, config.LABEL_REALIZATION
                )
                frame = rows[[*KEYS, "weight"]].copy()
                for kind in KINDS:
                    if factors[kind] is None:
                        continue
                    efactor = rows[f"e_{kind}"].fillna(float(factors[kind].mean()))
                    change = rows["d_electricity_kwh"] * efactor
                    for column, fuel in FUEL_COLUMNS.items():
                        change = change + rows[column] * em.fuel_factor(
                            fuel, kind == "total"
                        )
                    panel = rows["generation_kwh"] * rows[f"pv_{kind}"].fillna(0.0)
                    frame[f"{kind}_modeled"] = panel - change
                    frame[f"{kind}_realized"] = panel - change * realization
                results.append(
                    _by_tract(frame).assign(
                        scenario=scenario, variant=variant, year=year
                    )
                )
                logging.info("%d %s %s done", year, scenario, variant)
    pd.concat(results, ignore_index=True).to_csv(
        TABLES / f"avoided_emissions_{STATE}.csv", index=False
    )


def _by_tract(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean per household, households and total tonnes by tract."""
    values = [c for c in frame if c.endswith(("_modeled", "_realized"))]
    weight = frame["weight"]
    grouped = frame[values].mul(weight, axis=0).groupby(frame["GEOID"]).sum()
    households = weight.groupby(frame["GEOID"]).sum().rename("households_applicable")
    per_household = grouped.div(households, axis=0).add_prefix("kg_per_household_")
    tonnes = (grouped / 1000.0).add_prefix("tonnes_")
    return pd.concat([households, per_household, tonnes], axis=1).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not config.RUN_AVOIDED_EMISSIONS:
        raise SystemExit(
            "set RUN_AVOIDED_EMISSIONS = True in config.py to compute the emissions"
        )
    section_a_emissions()
