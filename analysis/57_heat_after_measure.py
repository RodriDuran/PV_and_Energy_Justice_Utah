"""HEAT aid after each measure: relief of the load with the aid recomputed.

Run from the project root with ``config.RUN_HEAT_AFTER_MEASURE = True``: ``python
analysis/57_heat_after_measure.py``. It needs the aid of ``24_aid_scenarios.py``, the
savings of ``44_scenario_savings.py``, the panels of ``45_scenario_pv.py`` and the
models of ``43_scenario_runs.py``. It takes about an hour.

The relief of ``46_scenario_relief.py`` subtracts from the bill that the measure leaves
the same aid that the household had before the measure. The HEAT payment depends on
the energy burden, so a measure that lowers the bill, or that changes the heating
fuel, can change it. For every scenario, variant and year the aid is computed again
with the burden of the household after the measure and the relief is repeated.

Two readings of the burden, both with the recipients drawn, the calibration factor and
the fixed credits of the aid before the measure:

``policy``
    The program measures the burden with the table of monthly energy cost standards
    for the heating fuel and the type of dwelling (in the baseline year, when the
    household pays all its energy directly, the larger of the table and its bill; the
    households with the energy included in the rent use the table). The bill that a
    measure saves does not change the payment; a heat pump that replaces a gas, propane
    or oil furnace changes the fuel of the table to electricity. The dual fuel keeps
    its fuel.
``bill``
    The burden is the bill of the household over its income, so the payment falls by
    the factor times 10 dollars for each point of burden that the saving removes (the
    reading of the study before 2026-12-14, the contrast between the policy and the
    household).

Writes ``heat_after_measure_<state>.csv`` (relief of each tract with the aid before
and after the measure) and ``heat_after_measure_state_<state>.csv`` (state value
before and after, and the mean change of the aid of the recipients that receive the
measure) in ``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_aid as ha

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
REFERENCE = config.ROOT / "data" / "reference" / STATE
TABLES = config.ROOT / "data" / "results" / "tables"
BASELINE_YEAR = config.ACS_BASELINE_YEAR
ELECTRIC_AFTER = ("heat_pump", "combined")


def _mod(name: str):
    return importlib.import_module(name)


def _rows(year: int) -> pd.DataFrame:
    """Dwellings with the aid inputs of the year (``24_aid_scenarios.py``)."""
    suffix = "" if year == BASELINE_YEAR else "_expected"
    return pd.read_parquet(config.INTERIM / f"aid_dwellings{suffix}_{STATE}.parquet")


def _date(year: int) -> str:
    return f"{year}-06-01"


def _central(rows: pd.DataFrame, year: int, reading: str) -> tuple[float, np.ndarray]:
    """Calibration factor and aid of the households before any measure.

    The aid computed here must equal the column of the aid table of the same reading.
    """
    aid_module = _mod("24_aid_scenarios")
    scenario = config.LOAD_AID_SCENARIO
    aid = ha.read_aid_table(REFERENCE / "aid_programs.csv")
    cost = aid_module.heat_burden_cost(rows, year != BASELINE_YEAR)
    out = ha.household_aid(
        rows,
        aid,
        _date(year),
        scenario,
        seed=config.INDICATOR_SEED + 3,
        burden_cost=cost,
    )
    column = f"total_{scenario}" if reading == "policy" else f"total_{scenario}_bill"
    gap = float(np.abs(out["total"].to_numpy() - rows[column].to_numpy()).max())
    if gap > 1e-6:
        raise ValueError(f"the aid does not reproduce the aid table ({gap:.6f})")
    return out.attrs["calibration_factor"], out["total"].to_numpy()


def _aid_function(rows: pd.DataFrame, year: int, factor: float, aid_before, record):
    """Return the function that gives the aid of each household after a measure."""
    aid_module = _mod("24_aid_scenarios")
    aid = ha.read_aid_table(REFERENCE / "aid_programs.csv")
    expected = year != BASELINE_YEAR
    keys = [*KEYS, "income"]
    standard = ha.standard_fuel(rows["in.heating_fuel"])
    recipient = rows[f"recipient_{config.LOAD_AID_SCENARIO}"].to_numpy(bool)
    weight = rows["weight"].to_numpy(float)

    def after_aid(after: pd.DataFrame, applies: np.ndarray) -> np.ndarray:
        saving = after.loc[applies, [*keys, "saving", "version"]]
        merged = rows[keys].merge(saving, on=keys, how="left")
        if len(merged) != len(rows):
            raise ValueError("the saving table repeats households of the aid table.")
        hit = merged["saving"].notna().to_numpy()
        cut = merged["saving"].fillna(0.0).to_numpy(float)
        bill = np.maximum(rows["bill"].to_numpy(float) - cut, 0.0)
        electric = hit & merged["version"].isin(ELECTRIC_AFTER).to_numpy()
        fuel = np.where(electric, "electricity", standard)
        cost = aid_module.heat_burden_cost(rows, expected, fuel=fuel, bill=bill)
        out = ha.household_aid(
            rows,
            aid,
            _date(year),
            config.LOAD_AID_SCENARIO,
            seed=config.INDICATOR_SEED + 3,
            burden_cost=cost,
            factor=factor,
        )
        total = out["total"].to_numpy(float)
        mask = hit & recipient
        record["mean_change"] = (
            float(np.average((total - aid_before)[mask], weights=weight[mask]))
            if mask.any()
            else 0.0
        )
        frame = rows[keys].assign(aid_new=total)
        joined = after[keys].merge(frame, on=keys, how="left")
        return joined["aid_new"].fillna(0.0).to_numpy(float)

    return after_aid


def section_a_heat_after_measure(
    years: tuple[int, ...] = (BASELINE_YEAR, config.EXPECTED_YEAR),
    readings: tuple[str, ...] = ("policy", "bill"),
) -> None:
    """Relief with the aid before and after each measure, by reading and year."""
    relief = _mod("46_scenario_relief")
    load = _mod("19_energy_load")
    groups = pd.read_csv(relief.MODELS / "dwellings.csv").set_index("bldg_id")["group"]
    tracts, states = [], []
    saved = config.HEAT_BURDEN_READING
    try:
        for reading in readings:
            config.HEAT_BURDEN_READING = reading
            for year in years:
                rows = _rows(year)
                factor, aid_before = _central(rows, year, reading)
                scenario_aid = config.LOAD_AID_SCENARIO
                name = scenario_aid if reading == "policy" else f"{scenario_aid}_bill"
                before_all = relief._before(year, aid=name)
                raw = load._base_households(aid="none", expected=year != BASELINE_YEAR)
                for scenario in (*relief.MEASURE_SCENARIOS, *relief.PV_SCENARIOS):
                    for variant in ("current", "normative"):
                        fixed, state_fixed = relief.relief_of(
                            scenario, variant, year, groups, before_all
                        )
                        record: dict = {}
                        function = _aid_function(rows, year, factor, aid_before, record)
                        moved, state_moved = relief.relief_of(
                            scenario,
                            variant,
                            year,
                            groups,
                            before_all,
                            raw=raw,
                            aid_fn=function,
                        )
                        merged = fixed[["GEOID", "relief"]].merge(
                            moved[["GEOID", "relief"]],
                            on="GEOID",
                            suffixes=("_fixed_aid", "_updated_aid"),
                        )
                        tracts.append(
                            merged.assign(
                                reading=reading,
                                year=year,
                                scenario=scenario,
                                variant=variant,
                            )
                        )
                        states.append(
                            {
                                "reading": reading,
                                "year": year,
                                "scenario": scenario,
                                "variant": variant,
                                "value_before": state_fixed["value_before"],
                                "value_after_fixed_aid": state_fixed["value_after"],
                                "value_after_updated_aid": state_moved["value_after"],
                                "mean_aid_change_recipients": record.get(
                                    "mean_change", 0.0
                                ),
                            }
                        )
                        logging.info(
                            "%s %d %s %s: after %.4f (fixed aid) %.4f (updated aid)",
                            reading,
                            year,
                            scenario,
                            variant,
                            state_fixed["value_after"],
                            state_moved["value_after"],
                        )
    finally:
        config.HEAT_BURDEN_READING = saved
    pd.concat(tracts, ignore_index=True).to_csv(
        TABLES / f"heat_after_measure_{STATE}.csv", index=False
    )
    pd.DataFrame(states).to_csv(
        TABLES / f"heat_after_measure_state_{STATE}.csv", index=False
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.RUN_HEAT_AFTER_MEASURE:
        section_a_heat_after_measure()
