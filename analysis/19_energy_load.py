"""Energy load of the households, by tract.

Run from the project root: ``python analysis/19_energy_load.py``. It needs the bills
under every scenario and the calibrated incomes of ``16_scenarios.py`` (and the files
that it reads), the occupants of ``15_comfort_indicators.py`` and the table of the
comfort gap by dwelling (``07_gap_by_tract.py``).

Section A. Load score of each household. The cost level is 2 when the bill is over
``config.LOAD_COST_LIMIT`` of the income today, 1 when it is not over today but is
over in at least one of the 15 scenarios of climate and prices, 0 otherwise. The
comfort level is 2 (severe) with more than ``config.LOAD_SEVERE_HOURS`` of the occupied
hours outside 18-26 degrees Celsius or heating energy below ``config.LOAD_UNDERDEMAND``
of the normative one, 1 (moderate) with more than ``config.LOAD_MODERATE_HOURS``.
The score adds the weighted points of the two components; a household is counted when
a level is 2. By tract: the value (sum of the scores of the counted households over all
the households), the share of counted households, their mean score and the measures
that go with them, each with a 95 percent interval from resampling the dwellings.
Writes ``data/processed/tract_load_<state>.csv`` and the household table
``data/interim/load_households_<state>.parquet``.

Section C. The same load under each aid scenario (``config.LOAD_AID_SCENARIO`` gives
the main files; the other two write ``tract_load_<scenario>_<state>.csv`` and
``load_households_<scenario>_<state>.parquet``). Writes
``data/results/tables/load_aid_scenarios_<state>.csv``.

Section B. Sensitivity of the load: for every variant of ``config.LOAD_SENSITIVITIES``
and for three alternative measures (mean score of all households, cut at a score above
0.2, squared score), the state values, the rank correlation of the tract values with the
main ones and the overlap of the fifth of the tracts with the highest value. Writes
``data/results/tables/load_sensitivity_<state>.csv``.

The comfort thresholds are conventions declared and not validated; the interval covers
the sampling of the modeled dwellings, not the error of the model or of the income
calibration. The poverty line is the one of the 48 contiguous states (valid for Utah,
to be replaced for Alaska and Hawaii).
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
TABLES = config.ROOT / "data" / "results" / "tables"
PROCESSED = config.ROOT / "data" / "processed"
BASE = "+0|none"


def _base_households(aid: str | None = None, expected: bool = False) -> pd.DataFrame:
    """Bills under every scenario, income, weight, occupants and comfort by dwelling.

    The aid of the scenario ``aid`` (``config.LOAD_AID_SCENARIO`` by default; see
    ``24_aid_scenarios.py``) is subtracted from every bill, which cannot go below zero.
    With ``expected`` the incomes, bills and aid are those of the expected year; the
    comfort of each dwelling is the one of the baseline year (a declared limit).
    """
    aid = config.LOAD_AID_SCENARIO if aid is None else aid
    scenarios = importlib.import_module("16_scenarios")
    comfort = importlib.import_module("15_comfort_indicators")
    rows = scenarios._scenario_rows(expected)
    occupants = comfort._dwellings()[[*KEYS, "occupants"]]
    gap = pd.read_csv(TABLES / f"comfort_gap_by_dwelling_{STATE}.csv")
    gap = gap[
        [
            "building_id",
            "cur_heating",
            "norm_heating",
            "low_share_current",
            "high_share_current",
        ]
    ]
    rows = rows.merge(occupants, on=KEYS, how="inner").merge(
        gap, on="building_id", how="inner"
    )
    rows["out_share"] = rows["low_share_current"] + rows["high_share_current"]
    if aid != "none":
        given = pd.read_parquet(
            config.INTERIM
            / f"aid_dwellings{'_expected' if expected else ''}_{STATE}.parquet",
            columns=[*KEYS, "income", f"total_{aid}"],
        ).rename(columns={f"total_{aid}": "aid_total"})
        rows = rows.merge(given, on=[*KEYS, "income"], how="left")
        rows["aid_total"] = rows["aid_total"].fillna(0.0)
        for column in [c for c in rows.columns if "|" in c]:
            rows[column] = (rows[column] - rows["aid_total"]).clip(lower=0.0)
    return rows


def _burden_flags(base: pd.DataFrame, bill_factor: float) -> tuple[np.ndarray, ...]:
    """Over the limit today and over it in at least one scenario."""
    income = base["income"].to_numpy()
    columns = [c for c in base.columns if "|" in c]
    over = {
        c: jd.burden_probability(
            bill_factor * base[c].to_numpy(), income, config.LOAD_COST_LIMIT
        )
        for c in columns
    }
    ever = np.maximum(np.max([over[c] for c in columns], axis=0), over[BASE])
    return over[BASE], ever


def _scored(
    base: pd.DataFrame,
    cost_weight: float = config.LOAD_COST_WEIGHT,
    at_limit_fraction: float = config.LOAD_AT_LIMIT_FRACTION,
    severe_hours: float = config.LOAD_SEVERE_HOURS,
    moderate_hours: float = config.LOAD_MODERATE_HOURS,
    low_income_line: float = config.LOAD_LOW_INCOME_LINE,
    bill_factor: float = 1.0,
) -> pd.DataFrame:
    """Score, counting and low-income flag of every household."""
    now, ever = _burden_flags(base, bill_factor)
    cost = jd.cost_level(now, ever)
    comfort = jd.comfort_level(
        base["out_share"].to_numpy(),
        base["cur_heating"].to_numpy(),
        base["norm_heating"].to_numpy(),
        severe_hours=severe_hours,
        moderate_hours=moderate_hours,
        underdemand=config.LOAD_UNDERDEMAND,
    )
    table = base[[*KEYS, "weight"]].copy()
    scored = jd.load_score(
        cost, comfort, cost_weight, 1.0 - cost_weight, at_limit_fraction
    )
    for name in scored.columns:
        table[name] = scored[name].to_numpy()
    table["cost"] = cost
    table["comfort"] = comfort
    line = jd.poverty_line(base["occupants"].to_numpy())
    table["low_income"] = (base["income"].to_numpy() < low_income_line * line) * 1.0
    return table


def section_a_load(
    aid: str | None = None, suffix: str = "", expected: bool = False
) -> pd.DataFrame:
    """Score the households and write the table by tract.

    ``aid`` is the aid scenario (``config.LOAD_AID_SCENARIO`` by default) and
    ``suffix`` is added to the names of the files (for example ``"_all"``), so a
    variant does not replace the files of the main scenario. With ``expected`` the
    households are those of the expected year and ``"_expected"`` goes in front of
    ``suffix``.
    """
    suffix = ("_expected" if expected else "") + suffix
    base = _base_households(aid, expected)
    table = _scored(base)
    table.to_parquet(
        config.INTERIM / f"load_households{suffix}_{STATE}.parquet", index=False
    )
    out = jd.tract_load(
        table,
        severe_score=config.LOAD_SEVERE_SCORE,
        min_buildings=config.MIN_BURDEN_BUILDINGS,
        draws=config.INDICATOR_DRAWS,
        seed=config.INDICATOR_SEED,
    )
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / f"tract_load{suffix}_{STATE}.csv", index=False)
    w = table["weight"].to_numpy()
    counted = table["counted"].to_numpy() > 0
    logging.info(
        "households %.0f (weighted), %d dwellings; counted %.1f %%, mean score of "
        "the counted %.3f, state value %.3f, mean of all %.3f",
        w.sum(),
        len(table),
        100 * np.average(counted, weights=w),
        np.average(table["score"][counted], weights=w[counted]),
        np.average(table["score"] * counted, weights=w),
        np.average(table["score"], weights=w),
    )
    logging.info("tracts %d, flagged %d", len(out), int(out["few_buildings"].sum()))
    return base


def _tract_values(table: pd.DataFrame, column: str) -> pd.Series:
    num = (table["weight"] * table[column]).groupby(table["GEOID"]).sum()
    return num / table["weight"].groupby(table["GEOID"]).sum()


def _measures(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Value of every tract under the main rule and the three alternative measures."""
    score = table["score"]
    counted = table["counted"] > 0
    table = table.assign(
        main=score * counted,
        mean_all=score,
        cut_above_02=score * (score > 0.2 + 1e-9),
        squared=score**2 * counted,
    )
    return {
        k: _tract_values(table, k)
        for k in ("main", "mean_all", "cut_above_02", "squared")
    }


def _summary(table: pd.DataFrame) -> dict[str, float]:
    w = table["weight"].to_numpy()
    counted = table["counted"].to_numpy() > 0
    low = table["low_income"].to_numpy()
    return {
        "share_counted": float(np.average(counted, weights=w)),
        "mean_score_counted": float(
            np.average(table["score"][counted], weights=w[counted])
        ),
        "load_value": float(np.average(table["score"] * counted, weights=w)),
        "low_income_counted": float(np.average(low[counted], weights=w[counted])),
    }


def _rank_agreement(
    main: pd.Series, other: pd.Series, keep: pd.Index
) -> tuple[float, float]:
    a, b = main.loc[keep], other.loc[keep]
    top_a = a >= a.quantile(0.8)
    top_b = b >= b.quantile(0.8)
    return float(a.corr(b, method="spearman")), float(
        (top_a & top_b).sum() / top_a.sum()
    )


def section_b_sensitivity(base: pd.DataFrame | None = None) -> None:
    """State values and agreement with the main tract values for each variant."""
    base = _base_households() if base is None else base
    main = _scored(base)
    buildings = main.groupby("GEOID")["building_id"].nunique()
    keep = buildings.index[buildings >= config.MIN_BURDEN_BUILDINGS]
    main_values = _measures(main)
    rows = [
        {
            "variant": "main",
            **_summary(main),
            "spearman_with_main": 1.0,
            "top_fifth_overlap": 1.0,
        }
    ]
    for name, key in (
        ("alt_mean_of_all_households", "mean_all"),
        ("alt_cut_above_0.2", "cut_above_02"),
        ("alt_squared_score", "squared"),
    ):
        w = main["weight"].to_numpy()
        counted = main["counted"].to_numpy() > 0
        score = main["score"].to_numpy()
        value = {
            "mean_all": np.average(score, weights=w),
            "cut_above_02": np.average(score * (score > 0.2 + 1e-9), weights=w),
            "squared": np.average(score**2 * counted, weights=w),
        }[key]
        rho, overlap = _rank_agreement(main_values["main"], main_values[key], keep)
        rows.append(
            {
                "variant": name,
                "load_value": float(value),
                "spearman_with_main": rho,
                "top_fifth_overlap": overlap,
            }
        )
    for name, args in config.LOAD_SENSITIVITIES.items():
        scored = _scored(base, **args)
        values = _measures(scored)["main"]
        rho, overlap = _rank_agreement(main_values["main"], values, keep)
        rows.append(
            {
                "variant": name,
                **_summary(scored),
                "spearman_with_main": rho,
                "top_fifth_overlap": overlap,
            }
        )
    result = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / f"load_sensitivity_{STATE}.csv", index=False)
    for _, r in result.iterrows():
        logging.info(
            "%-28s value %.3f  counted %s  rho %.2f  overlap %.2f",
            r["variant"],
            r["load_value"],
            f"{r['share_counted']:.3f}"
            if pd.notna(r.get("share_counted"))
            else "  -  ",
            r["spearman_with_main"],
            r["top_fifth_overlap"],
        )


def section_c_aid_scenarios() -> pd.DataFrame:
    """Load under each aid scenario; the main scenario keeps the main file names."""
    rows = []
    for scenario in ("none", "observed", "all"):
        main = scenario == config.LOAD_AID_SCENARIO
        base = _base_households(scenario)
        table = _scored(base)
        if not main:
            table.to_parquet(
                config.INTERIM / f"load_households_{scenario}_{STATE}.parquet",
                index=False,
            )
            tract = jd.tract_load(
                table,
                severe_score=config.LOAD_SEVERE_SCORE,
                min_buildings=config.MIN_BURDEN_BUILDINGS,
                draws=config.INDICATOR_DRAWS,
                seed=config.INDICATOR_SEED,
            )
            tract.to_csv(PROCESSED / f"tract_load_{scenario}_{STATE}.csv", index=False)
        rows.append({"aid_scenario": scenario, "main": main, **_summary(table)})
    result = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / f"load_aid_scenarios_{STATE}.csv", index=False)
    logging.info("load under each aid scenario: %s", result.round(4).to_string())
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    households = section_a_load()
    section_b_sensitivity(households)
    section_c_aid_scenarios()
