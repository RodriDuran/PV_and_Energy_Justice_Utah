"""Energy load of the tracts after each scenario and relief of the load.

Run from the project root: ``python analysis/46_scenario_relief.py``. It needs the
series of ``43_scenario_runs.py``, the savings of ``44_scenario_savings.py`` and the
panels of ``45_scenario_pv.py`` (``config.RUN_SCENARIO_RELIEF``).

For every scenario, variant and year the households are scored again with the bill and
the thermal comfort that the scenario leaves them (the scoring rule of
``19_energy_load.py``: cost against 6 percent of the income and thermal comfort, with
the same thresholds) and the value of the tract is computed with the same rule. The
relief of a tract is the value before minus the value after (decision of the author of
2026-12-03); it is not normalized here: the common scale of all the scenarios is chosen
with the results at hand.

Scenarios: ``envelope``, ``heat_pump``, ``dual_fuel`` (a heat pump added to the gas or
propane furnace, which stays as the backup of the cold hours; only the dwellings with
such a furnace), ``combined`` (heat pump with the envelope), and
with panels ``pv``, ``pv_envelope``, ``pv_heat_pump``, ``pv_envelope_heat_pump``. The
dwellings where the measure does not apply keep their bill and comfort and are
counted as not applicable (``applicable_share`` of the tract).

Variants. ``normative``: the home is kept inside the comfort band (18 to 26 degrees
Celsius when someone is at home and awake), so its comfort score is zero (a potential,
by construction of the normative thermostat) and the bill is that of the energy of the
normative run; the saving is the one of ``44_scenario_savings.py`` (and, with panels, of
``45_scenario_pv.py``). ``current``: the household keeps its behavior; the bill is that
of the current run and the comfort is that of the indoor temperature simulated with the
measure at the current thermostat (share of the hours that someone must be at home
outside 17.8 to 26.2 degrees Celsius, and the ratio of the useful heating at the current
and at the normative thermostat of the home with the measure).

Writes ``scenario_relief_<state>.csv`` (by tract) and
``scenario_relief_state_<state>.csv`` in ``data/results/tables``.
"""

import functools
import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import heat_pump as hp
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
MODELS = config.INTERIM / f"scenario_models_{STATE}"
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
BASELINE_YEAR = 2018
LOW_C, HIGH_C = 17.8, 26.2
MEASURE_SCENARIOS = ("envelope", "heat_pump", "dual_fuel", "combined")
PV_SCENARIOS = ("pv", "pv_envelope", "pv_heat_pump", "pv_envelope_heat_pump")


def _load():
    return importlib.import_module("19_energy_load")


def _pv():
    return importlib.import_module("45_scenario_pv")


MEASURE_SCHEMES = {
    "envelope": {"both": "envelope", "envelope_only": "envelope"},
    "heat_pump": {"both": "heat_pump", "heat_pump_only": "heat_pump"},
    "dual_fuel": {"both": "dual_fuel", "heat_pump_only": "dual_fuel"},
    "combined": {
        "both": "combined",
        "envelope_only": "envelope",
        "heat_pump_only": "heat_pump",
    },
}


@functools.cache
def _dual_fuel_ids() -> frozenset:
    """Return the dwellings with a ducted gas or propane furnace."""
    cost = importlib.import_module("28_entry_cost")
    origin = cost._quantities()["origin"]
    return frozenset(origin.index[origin.isin(cost.DUAL_FUEL_ORIGINS)])


def _names(scenario: str, groups: pd.Series) -> pd.Series:
    """Return the version that a scenario installs in each dwelling.

    A version, ``"base"`` (only the panels) or ``"none"`` (the scenario does not apply
    to the dwelling).
    """
    if scenario in MEASURE_SCHEMES:
        scheme = MEASURE_SCHEMES[scenario]
    else:
        scheme = {k: v or "base" for k, v in _pv().SCENARIOS[scenario].items()}
    names = groups.map(lambda g: scheme.get(g, "none"))
    if scenario == "dual_fuel":
        names = names.where(names.index.isin(_dual_fuel_ids()), "none")
    return names


def comfort_after(building: int, version: str) -> dict[str, float] | None:
    """Comfort of a dwelling with a version of it at the current thermostat."""
    folder = MODELS / f"bldg{building:07d}"
    path = folder / f"series_{version}.parquet"
    base = folder / "series_base.parquet"
    columns = ["t_cur", "heat_cur", "heat_norm"]
    if version == "dual_fuel":
        path = folder / "series_heat_pump.parquet"
    if not path.exists() or not base.exists():
        return None
    series = pd.read_parquet(path, columns=columns)
    if version == "dual_fuel":
        series = hp.dual_fuel_series(
            pd.read_parquet(base, columns=[*columns, "t_out"]),
            series.assign(t_out=0.0),
            (config.DUAL_FUEL_SWITCHOVER_F - 32.0) / 1.8,
        )[columns]
    required = pd.read_parquet(base, columns=["required_std"])[
        "required_std"
    ].to_numpy()
    t = series["t_cur"].to_numpy(float)
    hours = float(required.sum())
    out = float((required * ((t < LOW_C) | (t > HIGH_C))).sum() / hours) if hours else 0
    return {
        "out_share": out,
        "cur_heating": float(series["heat_cur"].sum()),
        "norm_heating": float(series["heat_norm"].sum()),
    }


def _savings_by_dwelling(
    scenario: str, variant: str, year: int, groups: pd.Series
) -> pd.DataFrame:
    """Return the saving of the bill (measure and panels) of a scenario by dwelling."""
    names = _names(scenario, groups).rename("version")
    names = names[names != "none"].rename_axis("building_id").reset_index()
    measures = pd.read_parquet(PROCESSED / f"scenario_savings_{STATE}.parquet")
    measures = measures[(measures["variant"] == variant) & (measures["year"] == year)]
    if scenario in PV_SCENARIOS:
        panels = pd.read_parquet(PROCESSED / f"scenario_pv_{STATE}.parquet")
        panels = panels[
            (panels["scenario"] == scenario)
            & (panels["variant"] == variant)
            & (panels["year"] == year)
        ][[*KEYS, "income", "saving"]].rename(columns={"saving": "saving_pv"})
        out = panels.merge(names, on="building_id", how="inner")
    else:
        out = measures[measures["measure"].isin(MEASURE_SCHEMES)][
            [*KEYS, "measure"]
        ].drop_duplicates()
        out = out.merge(names, on="building_id")
        out = out[out["measure"] == out["version"]].drop(columns="measure")
        out["saving_pv"] = 0.0
    # saving of the installed measure; the panels alone at the normative thermostat
    # close the gap with the equipment that the dwelling has
    wanted = out["version"].where(out["version"] != "base", "own_equipment")
    lookup = measures[[*KEYS, "measure", "saving"]].rename(
        columns={"saving": "saving_measure"}
    )
    out = out.assign(measure=wanted).merge(lookup, on=[*KEYS, "measure"], how="left")
    if variant == "current":
        out.loc[out["version"] == "base", "saving_measure"] = 0.0
    out["saving"] = out["saving_measure"].fillna(0.0) + out["saving_pv"]
    extra = ["income"] if "income" in out else []
    return out[[*KEYS, *extra, "saving", "version"]]


def _before(year: int, aid: str | None = None):
    """Households of a year, scored, and the value of every tract (computed once).

    ``aid`` is the aid scenario subtracted from the bills (``None`` for the one of
    ``config.LOAD_AID_SCENARIO``).
    """
    ld = _load()
    table = ld._base_households(aid=aid, expected=year != BASELINE_YEAR)
    scored = ld._scored(table)
    value = jd.tract_load(
        scored,
        severe_score=config.LOAD_SEVERE_SCORE,
        min_buildings=config.MIN_BURDEN_BUILDINGS,
        draws=config.INDICATOR_DRAWS,
        seed=config.INDICATOR_SEED,
    )
    return table, scored, value


def after_table(
    scenario: str,
    variant: str,
    year: int,
    groups: pd.Series,
    before,
    raw=None,
    aid_fn=None,
):
    """Households after one scenario: bills minus the saving, and comfort, by dwelling.

    With ``raw`` (the table of bills without aid, in the row order of ``before``) and
    ``aid_fn`` (a function of the table with the saving that returns the aid of each
    row after the measure) the bills are the raw ones minus the saving and the new aid,
    not the bills of ``before`` (which already have the aid of before the measure)
    minus the saving.

    Returns the table and the mask of the dwellings where the measure applies.
    """
    saving = _savings_by_dwelling(scenario, variant, year, groups)
    keys = [*KEYS, "income"] if "income" in saving else KEYS
    after = before.merge(saving, on=keys, how="left")
    if len(after) != len(before):
        raise ValueError("the saving table repeats households of the base table.")
    applies = after["saving"].notna().to_numpy()
    after["saving"] = after["saving"].fillna(0.0)
    if aid_fn is None:
        for column in [c for c in after.columns if "|" in c]:
            after[column] = (after[column] - after["saving"]).clip(lower=0.0)
    else:
        aid_new = np.asarray(aid_fn(after, applies), dtype=float)
        for column in [c for c in after.columns if "|" in c]:
            after[column] = (
                raw[column].to_numpy(float) - after["saving"].to_numpy(float) - aid_new
            ).clip(min=0.0)
    if variant == "normative":
        after.loc[applies, "out_share"] = 0.0
        after.loc[applies, "cur_heating"] = after.loc[applies, "norm_heating"]
    else:
        pairs = after.loc[applies, ["building_id", "version"]].drop_duplicates()
        found = []
        for building, version in pairs.itertuples(index=False):
            values = comfort_after(int(building), version)
            if values is not None:
                found.append({"building_id": building, "version": version, **values})
        if found:
            table = pd.DataFrame(found).set_index(["building_id", "version"])
            index = pd.MultiIndex.from_frame(after[["building_id", "version"]])
            for column in table.columns:
                values = table[column].reindex(index).to_numpy()
                keep = ~np.isnan(values)
                after.loc[keep, column] = values[keep]
    return after, applies


def relief_of(
    scenario: str,
    variant: str,
    year: int,
    groups: pd.Series,
    before_all,
    raw=None,
    aid_fn=None,
):
    """Value of every tract before and after one scenario (see :func:`after_table`)."""
    ld = _load()
    before, before_scored, before_value = before_all
    after, applies = after_table(
        scenario, variant, year, groups, before, raw=raw, aid_fn=aid_fn
    )
    scored = ld._scored(after)
    results = {
        "before": before_value,
        "before_households": before_scored,
        "after": jd.tract_load(
            scored,
            severe_score=config.LOAD_SEVERE_SCORE,
            min_buildings=config.MIN_BURDEN_BUILDINGS,
            draws=config.INDICATOR_DRAWS,
            seed=config.INDICATOR_SEED,
        ),
        "after_households": scored,
    }
    value = results["before"].set_index("GEOID")["load_value"]
    tract = (value - results["after"].set_index("GEOID")["load_value"]).rename("relief")
    tract = tract.reset_index().merge(
        results["before"][["GEOID", "load_value"]].rename(
            columns={"load_value": "value_before"}
        ),
        on="GEOID",
    )
    tract["value_after"] = tract["value_before"] - tract["relief"]
    share = (
        after.assign(applies=applies.astype(float))
        .groupby("GEOID")
        .apply(
            lambda g: np.average(g["applies"], weights=g["weight"]),
            include_groups=False,
        )
    )
    tract["applicable_share"] = tract["GEOID"].map(share)
    b, a = results["before_households"], results["after_households"]
    w = b["weight"].to_numpy()
    state = {
        "value_before": float(np.average(b["score"] * (b["counted"] > 0), weights=w)),
        "value_after": float(
            np.average(a["score"] * (a["counted"] > 0), weights=a["weight"].to_numpy())
        ),
        "counted_before": float(np.average(b["counted"] > 0, weights=w)),
        "counted_after": float(
            np.average(a["counted"] > 0, weights=a["weight"].to_numpy())
        ),
        "applicable_share": float(np.average(applies, weights=after["weight"])),
    }
    return tract, state


def section_a_relief(years=(BASELINE_YEAR, config.EXPECTED_YEAR)):
    """Relief of every tract in every scenario, variant and year."""
    groups = pd.read_csv(MODELS / "dwellings.csv").set_index("bldg_id")["group"]
    tracts, states = [], []
    for year in years:
        before_all = _before(year)
        for scenario in (*MEASURE_SCENARIOS, *PV_SCENARIOS):
            for variant in ("current", "normative"):
                tract, state = relief_of(scenario, variant, year, groups, before_all)
                tracts.append(
                    tract.assign(scenario=scenario, variant=variant, year=year)
                )
                states.append(
                    {"scenario": scenario, "variant": variant, "year": year, **state}
                )
                logging.info(
                    "%d %s %s: state value %.4f -> %.4f",
                    year,
                    scenario,
                    variant,
                    state["value_before"],
                    state["value_after"],
                )
    pd.concat(tracts, ignore_index=True).to_csv(
        TABLES / f"scenario_relief_{STATE}.csv", index=False
    )
    pd.DataFrame(states).to_csv(
        TABLES / f"scenario_relief_state_{STATE}.csv", index=False
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.RUN_SCENARIO_RELIEF:
        section_a_relief()
