"""Income-based indicators of the households after each scenario.

Run from the project root: ``python analysis/50_scenario_income_indicators.py`` with
``config.RUN_SCENARIO_INCOME_INDICATORS = True``. It needs what
``46_scenario_relief.py`` needs (the series of ``43_scenario_runs.py`` and the savings
of ``44_scenario_savings.py`` and ``45_scenario_pv.py``) and takes about as long as
that script (several minutes per scenario).

Section A. For the seven scenarios, both energy versions and both years, the households
are taken as they are left by the scenario (the bill of the current run minus the
saving, with the same table of ``46_scenario_relief.py``) and the indicators that
describe the baseline situation (``14_energy_burden.py``, ``15_comfort_indicators.py``)
are computed again with the calibrated income and the bill net of the observed aid (the
household table of the energy load, so the baseline differs slightly from the burden of
``14_energy_burden.py``, which has no aid): share of households with a bill over 6 and
over 10 percent of the income; poor after paying the energy (income minus bill below
the poverty line of their size) and, among them, with a bill above the median of the
baseline; low bill (under half) and high bill (over twice) the median declared cost of
the households of their size; thermal comfort deficit (more than 3 percent of the
occupied hours out of range) and heating under-demand (heating energy below half of
the normative one), which only have meaning at the current thermostat (they are zero
by construction in the normative version and are left empty); and the share of the
counted households (energy load) with a low income. The baseline row (no measure)
is written with the same rule. Writes in ``data/results/tables``:

* ``scenario_income_state_<state>.csv``: indicators of the state by scenario, version
  and year, with the baseline.
* ``scenario_income_tract_<state>.csv``: share over 6 percent, share poor after
  energy and comfort deficit by tract, with the change against the baseline.
* ``scenario_income_class_<state>.csv``: share over 6 percent and share counted by
  class of income (multiples of the poverty line), before and after.

Section B (``config.RUN_SCENARIO_GAP_COST``). Cost of the comfort gap that each scenario
leaves (underspending): the bill of the home with the measure at the normative
thermostat minus the bill with the measure at the current one, net of the panels of each
version, by scenario and year, with the baseline gap cost (own equipment). Writes
``scenario_gap_cost_state_<state>.csv`` and ``scenario_gap_cost_tract_<state>.csv``
(mean net gap, mean positive part and share of households with a gap).

In the normative version the bill after the scenario includes the energy that closes
the comfort gap, so the burden can rise while the comfort improves. There is no
independent data to check the indicators after a measure; the baseline level is
compared with the Census microdata in ``13_validation.py``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import justice_distributive as jd

indicators = importlib.import_module("15_comfort_indicators")

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
LIMITS = (0.06, 0.10)
CLASS_EDGES = (0.0, 1.0, 1.5, 2.0, np.inf)
CLASS_NAMES = ("below 1.0", "1.0 to 1.5", "1.5 to 2.0", "2.0 and above")
SHARES = (
    "over_6",
    "over_10",
    "poor_after_energy",
    "poor_high_cost",
    "low_bill",
    "high_bill",
    "comfort_deficit",
    "underdemand_heating",
)
TRACT_SHARES = ("over_6", "poor_after_energy", "comfort_deficit")


def _mod(name: str):
    return importlib.import_module(name)


def _line_factor(year: int) -> float:
    """Return the factor that updates the poverty lines to the dollars of the year."""
    if year == 2018:
        return 1.0
    index = pd.read_csv(config.ROOT / "data" / "reference" / "cpi_u_annual.csv")
    return jd.price_factor(index, config.ACS_BASELINE_YEAR, config.INCOME_PRICE_YEAR)


def _indicators(
    table: pd.DataFrame,
    scored: pd.DataFrame,
    factor: float,
    median_cost: float,
    reference: pd.Series,
    with_comfort: bool,
) -> pd.DataFrame:
    """Return the indicators of every household row (the comfort ones only if asked)."""
    bill = table["bill"].to_numpy(float)
    income = table["income"].to_numpy(float)
    size = table["occupants"].to_numpy(float)
    line = jd.poverty_line(size) * factor
    cost_reference = (
        pd.Series(size).clip(1, indicators.SIZE_CAP).map(reference).to_numpy(float)
    )
    poor = (income - bill) < line
    out = {}
    for limit in LIMITS:
        out[f"over_{round(100 * limit)}"] = jd.burden_probability(bill, income, limit)
    out["poor_after_energy"] = poor * 1.0
    out["poor_high_cost"] = (poor & (bill > median_cost)) * 1.0
    out["low_bill"] = (bill < 0.5 * cost_reference) * 1.0
    out["high_bill"] = (bill > 2.0 * cost_reference) * 1.0
    if with_comfort:
        out["comfort_deficit"] = (
            table["out_share"].to_numpy(float) > indicators.TOLERANCE
        ) * 1.0
        flags = jd.thermal_underdemand(
            table["cur_heating"].reset_index(drop=True),
            table["norm_heating"].reset_index(drop=True),
        )
        out["underdemand_heating"] = flags["below_50"].to_numpy(float)
    else:
        out["comfort_deficit"] = np.nan
        out["underdemand_heating"] = np.nan
    out["counted"] = (scored["counted"].to_numpy() > 0) * 1.0
    out["counted_low_income"] = out["counted"] * scored["low_income"].to_numpy()
    out["income_over_line"] = income / line
    out["weight"] = table["weight"].to_numpy(float)
    return pd.DataFrame(out, index=table.index).assign(GEOID=table["GEOID"].to_numpy())


def _state(rows: pd.DataFrame) -> dict[str, float]:
    w = rows["weight"].to_numpy()
    counted = float(np.average(rows["counted"], weights=w))
    out = {name: float(np.average(rows[name], weights=w)) for name in SHARES}
    out["counted"] = counted
    out["low_income_of_counted"] = (
        float(np.average(rows["counted_low_income"], weights=w) / counted)
        if counted > 0
        else np.nan
    )
    return out


def _by_tract(rows: pd.DataFrame) -> pd.DataFrame:
    weight = rows["weight"]
    weighted = rows[list(TRACT_SHARES)].mul(weight, axis=0)
    weighted["w"] = weight
    g = weighted.groupby(rows["GEOID"])[[*TRACT_SHARES, "w"]].sum(min_count=1)
    out = g[list(TRACT_SHARES)].div(g["w"], axis=0)
    return out.reset_index()


def _by_class(rows: pd.DataFrame) -> pd.DataFrame:
    cls = pd.cut(
        rows["income_over_line"], CLASS_EDGES, labels=CLASS_NAMES, right=False
    ).astype(str)
    w = rows["weight"]
    g = pd.DataFrame(
        {
            "w": w,
            "o6": rows["over_6"] * w,
            "pe": rows["poor_after_energy"] * w,
            "c": rows["counted"] * w,
            "cls": cls,
        }
    ).groupby("cls")
    return pd.DataFrame(
        {
            "households": g["w"].sum(),
            "over_6": g["o6"].sum() / g["w"].sum(),
            "poor_after_energy": g["pe"].sum() / g["w"].sum(),
            "counted": g["c"].sum() / g["w"].sum(),
        }
    ).reset_index()


def section_a_indicators() -> None:
    """Compute the indicators of every scenario, version and year."""
    relief = _mod("46_scenario_relief")
    ld = _mod("19_energy_load")
    groups = pd.read_csv(relief.MODELS / "dwellings.csv").set_index("bldg_id")["group"]
    reference = indicators._reference_costs()
    states, tracts, classes = [], [], []
    for year in (relief.BASELINE_YEAR, config.EXPECTED_YEAR):
        before, before_scored, _ = relief._before(year)
        factor = _line_factor(year)
        base_table = before.assign(bill=before[ld.BASE])
        median_cost = jd.weighted_median(
            base_table["bill"].to_numpy(float), base_table["weight"].to_numpy(float)
        )
        base_rows = _indicators(
            base_table, before_scored, factor, median_cost, reference, True
        )
        base_tract = _by_tract(base_rows).set_index("GEOID")
        for variant in ("current", "normative"):
            states.append(
                {"scenario": "baseline", "variant": variant, "year": year}
                | _state(base_rows)
            )
            classes.append(
                _by_class(base_rows).assign(
                    scenario="baseline", variant=variant, year=year
                )
            )
        for scenario in (*relief.MEASURE_SCENARIOS, *relief.PV_SCENARIOS):
            for variant in ("current", "normative"):
                after, _ = relief.after_table(scenario, variant, year, groups, before)
                scored = ld._scored(after)
                rows = _indicators(
                    after.assign(bill=after[ld.BASE]),
                    scored,
                    factor,
                    median_cost,
                    reference,
                    variant == "current",
                )
                key = {"scenario": scenario, "variant": variant, "year": year}
                states.append(key | _state(rows))
                tract = _by_tract(rows)
                for column in TRACT_SHARES:
                    tract[f"{column}_change"] = tract[column] - tract["GEOID"].map(
                        base_tract[column]
                    )
                tracts.append(tract.assign(**key))
                classes.append(_by_class(rows).assign(**key))
                logging.info("%d %s %s done", year, scenario, variant)
    pd.DataFrame(states).to_csv(
        TABLES / f"scenario_income_state_{STATE}.csv", index=False
    )
    pd.concat(tracts, ignore_index=True).to_csv(
        TABLES / f"scenario_income_tract_{STATE}.csv", index=False
    )
    pd.concat(classes, ignore_index=True).to_csv(
        TABLES / f"scenario_income_class_{STATE}.csv", index=False
    )


def _gap_summary(gap: pd.Series, weight: pd.Series) -> dict:
    """State summary of the cost of the comfort gap of the households."""
    w = weight.to_numpy(float)
    positive = gap.clip(lower=0.0)
    return {
        "mean_net_gap": float(np.average(gap, weights=w)),
        "mean_positive_gap": float(np.average(positive, weights=w)),
        "share_with_gap": float(np.average(positive > 0, weights=w)),
    }


def section_b_gap_cost() -> None:
    """Cost of the comfort gap (underspending) that every scenario leaves.

    For each household the gap cost after a scenario is the bill of the home with the
    measure at the normative thermostat minus the bill with the measure at the current
    thermostat (net of the panels of each version); the households where the scenario
    does not apply keep the gap cost of the baseline, the bill of the home at the
    normative thermostat with its own equipment minus today's bill.
    """
    relief = _mod("46_scenario_relief")
    ld = _mod("19_energy_load")
    groups = pd.read_csv(relief.MODELS / "dwellings.csv").set_index("bldg_id")["group"]
    measures = pd.read_parquet(
        relief.PROCESSED / f"scenario_savings_{STATE}.parquet",
        columns=[*relief.KEYS, "measure", "variant", "year", "saving"],
    )
    states, tracts = [], []
    for year in (relief.BASELINE_YEAR, config.EXPECTED_YEAR):
        before, _, _ = relief._before(year)
        own = measures[
            (measures["measure"] == "own_equipment")
            & (measures["variant"] == "normative")
            & (measures["year"] == year)
        ][[*relief.KEYS, "saving"]]
        base = before.merge(own, on=relief.KEYS, how="left", validate="m:1")
        base_gap = (-base["saving"]).fillna(0.0)
        entry = {"scenario": "baseline", "variant": "normative", "year": year}
        states.append(entry | _gap_summary(base_gap, before["weight"]))
        tracts.append(
            _gap_by_tract(base_gap, before).assign(
                scenario="baseline", variant="normative", year=year
            )
        )
        for scenario in (*relief.MEASURE_SCENARIOS, *relief.PV_SCENARIOS):
            now, applies = relief.after_table(scenario, "current", year, groups, before)
            norm, applies_norm = relief.after_table(
                scenario, "normative", year, groups, before
            )
            if not (applies == applies_norm).all():
                raise ValueError("the scenario applies to different dwellings.")
            gap = (norm[ld.BASE] - now[ld.BASE]).where(applies, base_gap)
            key = {"scenario": scenario, "variant": "normative", "year": year}
            states.append(key | _gap_summary(gap, before["weight"]))
            tracts.append(_gap_by_tract(gap, before).assign(**key))
            logging.info("%d %s gap cost done", year, scenario)
    pd.DataFrame(states).to_csv(
        TABLES / f"scenario_gap_cost_state_{STATE}.csv", index=False
    )
    pd.concat(tracts, ignore_index=True).to_csv(
        TABLES / f"scenario_gap_cost_tract_{STATE}.csv", index=False
    )


def _gap_by_tract(gap: pd.Series, before: pd.DataFrame) -> pd.DataFrame:
    """Mean net gap cost, mean positive part and share with a gap, by tract."""
    w = before["weight"]
    frame = pd.DataFrame(
        {
            "w": w,
            "net": gap * w,
            "positive": gap.clip(lower=0.0) * w,
            "any": (gap > 0) * w,
            "GEOID": before["GEOID"],
        }
    )
    g = frame.groupby("GEOID").sum()
    return pd.DataFrame(
        {
            "mean_net_gap": g["net"] / g["w"],
            "mean_positive_gap": g["positive"] / g["w"],
            "share_with_gap": g["any"] / g["w"],
        }
    ).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not (config.RUN_SCENARIO_INCOME_INDICATORS or config.RUN_SCENARIO_GAP_COST):
        raise SystemExit(
            "set RUN_SCENARIO_INCOME_INDICATORS or RUN_SCENARIO_GAP_COST = True "
            "in config.py"
        )
    if config.RUN_SCENARIO_INCOME_INDICATORS:
        section_a_indicators()
    if config.RUN_SCENARIO_GAP_COST:
        section_b_gap_cost()
