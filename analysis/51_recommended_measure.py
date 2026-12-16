"""Recommended measure by tract: the scenario with most relief among those that pay.

Run from the project root: ``python analysis/51_recommended_measure.py``. It needs
``scenario_relief_<state>.csv`` (``46_scenario_relief.py``),
``tract_labels_<state>_<variant>.csv`` (``32_tract_labels.py``,
``36_combined_balance.py``) and
``scenario_pv_labels_<state>_<variant>.csv`` (``47_scenario_pv_balance.py``). It takes
seconds.

Section A. For every tract, year, energy version, financing case and cost level, among
the eight scenarios whose mean annual balance of the household (saving of the bill minus
the annual payment, at the realization rate ``config.LABEL_REALIZATION``) is not
negative, the one with the largest relief of the distributive value is recommended; if
none pays for itself, the tract is marked ``none_pays`` and the scenario with the best
(least negative) balance is reported. It is a separate result, not a term of the index.
Writes ``recommended_measure_<state>.csv`` (one row per tract, year, version, case and
cost level) and ``recommended_measure_summary_<state>.csv`` (number of tracts by
recommended scenario) in ``data/results/tables``.
"""

import logging

import pandas as pd

import config

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
CASES = {"cash": ("cash", "cash"), "financed": ("mortgage", "loan")}
KEYS = ["GEOID", "year", "variant", "case", "cost_level"]


def _balances(variant: str) -> pd.DataFrame:
    """Return the mean balance by tract, scenario, year, case and cost level."""
    tech = pd.read_csv(
        TABLES / f"tract_labels_{STATE}_{variant}.csv", dtype={"GEOID": str}
    )
    pv = pd.read_csv(
        TABLES / f"scenario_pv_labels_{STATE}_{variant}.csv", dtype={"GEOID": str}
    )
    parts = []
    for name, (tech_case, pv_case) in CASES.items():
        for table, source in ((tech, tech_case), (pv, pv_case)):
            sub = table[(table["measure"] == "balance") & (table["case"] == source)]
            parts.append(sub.assign(case=name))
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"technology": "scenario", "mean": "balance"})
    return out.assign(variant=variant)[[*KEYS, "scenario", "balance", "label"]]


def _recommend(table: pd.DataFrame) -> pd.DataFrame:
    """Pick the paying scenario with most relief in each group (or the best balance)."""
    paying = table[table["balance"] >= 0]
    best_relief = (
        paying.sort_values([*KEYS, "relief"])
        .groupby(KEYS)
        .tail(1)
        .set_index(KEYS)[["scenario", "relief", "balance"]]
    )
    best_balance = (
        table.sort_values([*KEYS, "balance"])
        .groupby(KEYS)
        .tail(1)
        .set_index(KEYS)[["scenario", "balance"]]
        .add_prefix("best_balance_")
    )
    count = paying.groupby(KEYS).size().rename("n_paying")
    out = best_balance.join(best_relief, how="left").join(count, how="left")
    out["n_paying"] = out["n_paying"].fillna(0).astype(int)
    out["recommended"] = out["scenario"].fillna("none_pays")
    return out.drop(columns="scenario").reset_index()


def section_a_recommended() -> None:
    """Build the recommended measure of every tract and its summary."""
    relief = pd.read_csv(TABLES / f"scenario_relief_{STATE}.csv", dtype={"GEOID": str})[
        ["GEOID", "year", "variant", "scenario", "relief"]
    ]
    relief["relief"] = relief["relief"].clip(lower=0)
    balances = pd.concat(
        [_balances(v) for v in ("current", "normative")], ignore_index=True
    )
    merged = balances.merge(
        relief, on=["GEOID", "year", "variant", "scenario"], how="left", validate="m:1"
    )
    if merged["relief"].isna().any():
        raise ValueError("some scenarios of the labels have no relief.")
    result = _recommend(merged)
    result.to_csv(TABLES / f"recommended_measure_{STATE}.csv", index=False)
    summary = (
        result.groupby(["year", "variant", "case", "cost_level", "recommended"])
        .size()
        .rename("tracts")
        .reset_index()
    )
    summary.to_csv(TABLES / f"recommended_measure_summary_{STATE}.csv", index=False)
    logging.info("%d rows", len(result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_recommended()
