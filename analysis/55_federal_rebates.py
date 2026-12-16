"""Federal home energy rebates applied as if they were in force in 2026.

Run from the project root: ``python analysis/55_federal_rebates.py``. It needs the
outputs of ``28_entry_cost.py`` and ``29_entry_balance.py`` and takes about 20 minutes
per variant of the saving. It runs only with ``config.RUN_FEDERAL_REBATES = True``.

The rebates of the Inflation Reduction Act for high-efficiency electric homes and for
whole-home upgrades were not in force in Utah (its application of December 2024 is on
hold), so this is a scenario apart that reports what they would change; it does not
enter the labels, the index or the results of the study. The rules are the ones of the
statute (``policy_rules``: 42 U.S.C. 18795 and 18795a). For the heat pump and the dual
fuel heat pump only the rebate for electric homes applies. For the envelope two readings
bound the result: only that rebate (a cap of 1,600 dollars), and that rebate or the
whole-home one, whichever is larger for the household, with the saving of the whole home
taken from the energy of the dwelling before and after the envelope package of the
simulation. The tract labels use the same price levels and realization rate as
``32_tract_labels.py``, so the label without rebates reproduces the central label of
that script.

Writes ``federal_rebates_<state>_<variant>.csv`` (by technology, reading and financing:
share of households that get a rebate, mean rebate, median cost of entry, share with a
positive balance, without and with the rebates) and
``federal_rebates_tracts_<state>_<variant>.csv`` (tracts by label without and with the
rebates) in ``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_aid as ha
from utah_ejpi import investment_cost as ic
from utah_ejpi.tract_label import combine_scenario_labels

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
YEAR, EXPECTED = 2026, True
TECHNOLOGIES = ("heat_pump", "dual_fuel", "envelope")
CASES = ("cash", "mortgage")
READINGS = ("electric_rebate", "electric_or_whole_home")


def _mod(name: str):
    return importlib.import_module(name)


def whole_home_saving() -> pd.Series:
    """Share of the energy of the whole home that the envelope package saves.

    Site energy of all fuels of the simulation before and after the package of the
    envelope, by dwelling; ``NaN`` where the package does not apply.
    """
    entry = _mod("29_entry_balance")
    columns = ["bldg_id", "applicability", *entry.FUELS.values()]
    base = pd.read_parquet(
        entry.RESSTOCK / f"{config.STATE}_upgrade0.parquet",
        columns=columns[:1] + columns[2:],
    ).set_index("bldg_id")
    package = pd.read_parquet(
        entry.RESSTOCK / f"{config.STATE}_upgrade16.parquet", columns=columns
    ).set_index("bldg_id")
    before = base[list(entry.FUELS.values())].sum(axis=1)
    after = package[list(entry.FUELS.values())].sum(axis=1)
    share = (before - after) / before.where(before > 0)
    return share.where(package["applicability"].astype(bool))


def _label_table(
    d: pd.DataFrame, net: np.ndarray, technology: str, case: str, loan: dict
) -> pd.DataFrame:
    """Label by tract of the balance, over the price levels of ``32_tract_labels``."""
    entry, labels = _mod("29_entry_balance"), _mod("32_tract_labels")
    kind = "heat_pump" if technology == "dual_fuel" else technology
    pay = ic.financing_payment(net, YEAR, case, kind, loan["financing"], loan["life"])[
        "payment"
    ].to_numpy() + entry.ac_payment(d, YEAR, case)
    tables = []
    for rise in loan["levels"].values():
        saving = labels._saving_under_prices(technology, d, rise)
        saving = saving * config.LABEL_REALIZATION
        tables.append(labels._tract_table(d, ic.net_annual_balance(saving, pay)))
    return combine_scenario_labels(tables, threshold=config.LABEL_THRESHOLD)


def section_a_federal() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the scenario for every technology, reading and financing."""
    if not config.RUN_FEDERAL_REBATES:
        raise RuntimeError("set config.RUN_FEDERAL_REBATES = True to run this scenario")
    entry, labels = _mod("29_entry_balance"), _mod("32_tract_labels")
    rules = ic.read_package_table("policy_rules")
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    levels = labels._price_levels()
    whole = whole_home_saving()
    summary, tracts = [], []
    for technology in TECHNOLOGIES:
        life = ic.cost_value(
            costs,
            "envelope_life_years" if technology == "envelope" else "ashp_life_years",
        )
        loan = {"financing": financing, "life": life, "levels": levels}
        kind = "envelope" if technology == "envelope" else "heat_pump"
        d = entry._rows(technology, YEAR, EXPECTED, "central")
        gross = d["gross"].to_numpy(float)
        net0 = d["net_all"].to_numpy(float)
        weight = d["weight"].to_numpy(float)
        county = d["GEOID"].str[:5].to_numpy()
        for reading in READINGS:
            if technology != "envelope" and reading != READINGS[0]:
                continue
            saving = (
                d["building_id"].map(whole).to_numpy(float)
                if reading == READINGS[1]
                else None
            )
            rebate = ha.federal_rebate(
                d["income"].to_numpy(float),
                weight,
                county,
                gross,
                net0,
                kind,
                rules,
                saving,
            )
            net1 = net0 - rebate
            received = rebate > 0.0
            base_saving = labels._saving_under_prices(technology, d, levels["none"])
            base_saving = base_saving * config.LABEL_REALIZATION
            for case in CASES:
                balance = {}
                for name, net in (("without", net0), ("with", net1)):
                    pay = ic.financing_payment(net, YEAR, case, kind, financing, life)[
                        "payment"
                    ].to_numpy() + entry.ac_payment(d, YEAR, case)
                    balance[name] = ic.net_annual_balance(base_saving, pay)
                summary.append(
                    {
                        "technology": technology,
                        "reading": reading,
                        "financing": case,
                        "share_with_rebate": float(
                            weight[received].sum() / weight.sum()
                        ),
                        "mean_rebate_of_receivers": float(
                            np.average(rebate[received], weights=weight[received])
                        )
                        if received.any()
                        else 0.0,
                        "median_entry_cost_without": entry._weighted_median(
                            net0, weight
                        ),
                        "median_entry_cost_with": entry._weighted_median(net1, weight),
                        "share_positive_balance_without": float(
                            weight[balance["without"] > 0].sum() / weight.sum()
                        ),
                        "share_positive_balance_with": float(
                            weight[balance["with"] > 0].sum() / weight.sum()
                        ),
                    }
                )
                before = _label_table(d, net0, technology, case, loan)
                after = _label_table(d, net1, technology, case, loan)
                joined = before[["GEOID", "label"]].merge(
                    after[["GEOID", "label"]],
                    on="GEOID",
                    suffixes=("_without", "_with"),
                )
                count = (
                    joined.groupby(["label_without", "label_with"])
                    .size()
                    .rename("tracts")
                    .reset_index()
                )
                tracts.append(
                    count.assign(technology=technology, reading=reading, financing=case)
                )
                logging.info("federal rebates %s %s %s", technology, reading, case)
    summary = pd.DataFrame(summary)
    tracts = pd.concat(tracts, ignore_index=True)
    summary.to_csv(TABLES / config.tagged("federal_rebates"), index=False)
    tracts.to_csv(TABLES / config.tagged("federal_rebates_tracts"), index=False)
    logging.info("federal rebates:\n%s", summary.round(3).to_string(index=False))
    return summary, tracts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.seterr(all="ignore")
    TABLES.mkdir(parents=True, exist_ok=True)
    section_a_federal()
