"""Rooftop panels that feed a dwelling with other measures, at two thermostats.

Run from the project root: ``python analysis/45_scenario_pv.py``. It needs the series of
``43_scenario_runs.py``, the outputs of ``25_pv_bills.py`` (hourly electricity of the
dwellings, the yield of the sites, the dwellings with their roofs and tariffs) and
``44_scenario_savings.py`` for the ratio of the expected year. It takes about 10 to 25
minutes per scenario, variant and year (``config.RUN_SCENARIO_PV``).

The four scenarios of the main text that have panels:

``pv``
    Panels on the dwelling as it is (variant ``current``) or on the dwelling that
    closes its comfort gap with its own equipment (variant ``normative``).
``pv_envelope``
    Panels and the envelope package.
``pv_heat_pump``
    Panels and the heat pump.
``pv_envelope_heat_pump``
    Panels with the envelope and the heat pump together: the dwellings where only one
    package applies take that package.

The electricity that the panels meet is the hourly electricity of the dwelling
(ResStock, without its panels) plus the simulated change of the whole-home electricity
with the measure (``43_scenario_runs.py``): at the current thermostat the energy with
the measure minus the energy without it, at the normative thermostat the energy with
the measure at the normative thermostat minus today's energy. The monthly electricity
that the bill uses and the annual consumption that sizes the system follow the same
change; the panels are sized with the rule of ``25_pv_bills.py`` (the smaller of the
useful roof and the annual consumption), so a dwelling that electrifies its heating
gets a larger system where the roof allows. In the expected year the change is
multiplied by the ratio of the heating energy of 2026 over 2018 of each dwelling (the
approximation of ``44_scenario_savings.py``). Writes
``data/processed/scenario_pv_<state>.parquet``: per dwelling, scenario, variant and
year, the saving of the bill that the panels add to the bill of the dwelling with the
measure, the capacity, generation, export and load.
"""

import importlib
import logging
import shutil

import numpy as np
import pandas as pd

import config
from utah_ejpi import cooling_access as ca
from utah_ejpi import heat_pump as hp

STATE = config.STATE.lower()
MODELS = config.INTERIM / f"scenario_models_{STATE}"
PROCESSED = config.ROOT / "data" / "processed"
WORK = config.INTERIM / f"scenario_pv_{STATE}"
BASELINE_YEAR = 2018
SCENARIOS = {
    "pv": {"both": None, "envelope_only": None, "heat_pump_only": None},
    "pv_envelope": {"both": "envelope", "envelope_only": "envelope"},
    "pv_heat_pump": {"both": "heat_pump", "heat_pump_only": "heat_pump"},
    "pv_envelope_heat_pump": {
        "both": "combined",
        "envelope_only": "envelope",
        "heat_pump_only": "heat_pump",
    },
}
VARIANTS = ("current", "normative")
HOURS = 8760
MONTH_OF_HOUR = pd.date_range("2018-01-01", periods=HOURS, freq="h").month.to_numpy()


def _bills():
    return importlib.import_module("25_pv_bills")


def _savings():
    return importlib.import_module("44_scenario_savings")


def _hourly_electricity(building: int, version: str, mode: str) -> np.ndarray | None:
    folder = MODELS / f"bldg{building:07d}"
    column = f"fac_electricity_{mode}"
    if version == "dual_fuel":
        base, pump = folder / "series_base.parquet", folder / "series_heat_pump.parquet"
        if not base.exists() or not pump.exists():
            return None
        series = hp.dual_fuel_series(
            pd.read_parquet(base, columns=[column, "t_out"]),
            pd.read_parquet(pump, columns=[column]).assign(t_out=0.0),
            (config.DUAL_FUEL_SWITCHOVER_F - 32.0) / 1.8,
        )
        return series[column].to_numpy(float)
    path = folder / f"series_{version}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path, columns=[column])[column].to_numpy(float)


def _hourly_air_conditioner(building: int, version: str, seer: float) -> np.ndarray:
    """Hourly electricity (kWh) of an air conditioner for the normative cooling."""
    path = MODELS / f"bldg{building:07d}" / f"series_{version}.parquet"
    useful = pd.read_parquet(path, columns=["cool_norm"])["cool_norm"].to_numpy(float)
    return ca.ac_electricity_kwh(useful, seer)


def hourly_change(
    building: int,
    version: str | None,
    variant: str,
    ac_seer: float | None = None,
    no_cooling: bool = False,
) -> np.ndarray | None:
    """Hourly change of the electricity of a dwelling with a measure (kWh).

    In the normative variant a dwelling without cooling system gets, where the version
    has no cooling equipment (the base and the envelope), the electricity of an air
    conditioner of efficiency ``ac_seer`` for the cooling that the ideal system of the
    simulation delivers.
    """
    base_now = _hourly_electricity(building, "base", "cur")
    if base_now is None:
        return None
    if version is None and variant == "current":
        return np.zeros(HOURS)
    if version is None:  # own equipment at the normative thermostat
        other = _hourly_electricity(building, "base", "norm")
    else:
        other = _hourly_electricity(
            building, version, "cur" if variant == "current" else "norm"
        )
    if other is None:
        return None
    if (
        no_cooling
        and ac_seer is not None
        and variant == "normative"
        and version in (None, "envelope")
    ):
        other = other + _hourly_air_conditioner(building, version or "base", ac_seer)
    return other - base_now


def _measure_name(version: str | None, variant: str) -> str | None:
    """Measure of ``44_scenario_savings.py`` that a scenario installs in a dwelling."""
    if version is None:
        return "own_equipment" if variant == "normative" else None
    return version


def build_demand(scenario: str, variant: str, year: int, dwellings: pd.DataFrame):
    """Hourly series, ids and monthly targets of the demand of one scenario."""
    from utah_ejpi import end_use_monthly as eum

    bills = _bills()
    sav = _savings()
    series, ids = bills.section_a_series()
    position = {int(b): i for i, b in enumerate(ids)}
    base_targets = bills._monthly_targets(
        bills.MONTHLY if year == BASELINE_YEAR else bills.MONTHLY_EXPECTED
    )
    keep = set(dwellings["bldg_id"])
    monthly = pd.read_parquet(bills.MONTHLY)
    grouped_base = eum.group_monthly(
        monthly[monthly["building_id"].isin(keep)], include_solar=False
    )
    ratios = sav.climate_ratios(grouped_base)
    year_ratio = None
    if year != BASELINE_YEAR:
        expected = pd.read_parquet(bills.MONTHLY_EXPECTED)
        year_ratio = sav._expected_ratio(
            eum.group_monthly(
                expected[expected["building_id"].isin(keep)], include_solar=False
            ),
            grouped_base,
        )
    scheme = SCENARIOS[scenario]
    no_cooling = set(dwellings.loc[dwellings["no_cooling"], "bldg_id"])
    hourly = np.array(series, dtype=np.float32)
    used, monthly_changes = [], []
    by_measure: dict[str, list[int]] = {}
    for row in dwellings.itertuples(index=False):
        if row.group not in scheme:
            continue
        version = scheme[row.group]
        change = hourly_change(
            int(row.bldg_id),
            version,
            variant,
            config.AC_SEER[year],
            bool(row.no_cooling),
        )
        if change is None or int(row.bldg_id) not in position:
            continue
        if year_ratio is not None:
            change = change * float(year_ratio.get(int(row.bldg_id), 1.0))
        i = position[int(row.bldg_id)]
        hourly[i] = np.maximum(hourly[i].astype(float) + change, 0.0)
        used.append(int(row.bldg_id))
        name = _measure_name(version, variant)
        if name is not None:
            by_measure.setdefault(name, []).append(int(row.bldg_id))
    for name, buildings in by_measure.items():
        table = sav.change_table(
            buildings,
            name,
            variant,
            ratios,
            year_ratio,
            config.AC_SEER[year],
            no_cooling,
        )
        if not table.empty:
            monthly_changes.append(
                table[["GEOID", "building_id", "month", "electricity"]]
            )
    targets = base_targets.copy()
    if monthly_changes:
        change = pd.concat(monthly_changes, ignore_index=True)
        wide = change.pivot_table(
            index=["GEOID", "building_id"],
            columns="month",
            values="electricity",
            aggfunc="sum",
        ).reindex(columns=range(1, 13))
        aligned = wide.reindex(targets.index).fillna(0.0).to_numpy()
        targets = pd.DataFrame(
            np.maximum(targets.to_numpy() + aligned, 0.0),
            index=targets.index,
            columns=targets.columns,
        )
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"series_{scenario}_{variant}_{year}.npy"
    np.save(path, hourly)
    return {"series_file": path, "ids": ids, "targets": targets, "buildings": used}


def section_a_pv(
    buildings=None, years=(BASELINE_YEAR, config.EXPECTED_YEAR), output=None
):
    """Panels in every scenario, variant and year."""
    bills = _bills()
    dwellings = pd.read_csv(MODELS / "dwellings.csv")
    if buildings is not None:
        dwellings = dwellings[dwellings["bldg_id"].isin(buildings)]
    parts = []
    for year in years:
        scenario_key = "baseline" if year == BASELINE_YEAR else "expected"
        for scenario in SCENARIOS:
            for variant in VARIANTS:
                demand = build_demand(scenario, variant, year, dwellings)
                if not demand["buildings"]:
                    continue
                table = bills.section_b_bills(
                    scenario=scenario_key, demand=demand, write=False
                )
                table["scenario"], table["variant"], table["year"] = (
                    scenario,
                    variant,
                    year,
                )
                parts.append(table)
                logging.info(
                    "%d %s %s: %d dwellings, mean saving of the panels %.0f",
                    year,
                    scenario,
                    variant,
                    len(table),
                    np.average(table["saving"], weights=table["weight"]),
                )
                demand["series_file"].unlink(missing_ok=True)
    out = pd.concat(parts, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output or PROCESSED / f"scenario_pv_{STATE}.parquet", index=False)
    shutil.rmtree(WORK, ignore_errors=True)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.RUN_SCENARIO_PV:
        section_a_pv(config.SCENARIO_PV_BUILDINGS)
