"""Sensitivity of the benefit, neutral or cost label of the tracts.

Run from the project root: ``python analysis/33_label_sensitivity.py``. It needs the
outputs of ``32_tract_labels.py`` and of the scripts that one reads. It takes about
twenty minutes.

Section A. Each variant of one assumption at a time is labelled on its own (resamples of
the dwellings of the tract, ``config.LABEL_DRAWS`` and the same threshold) and compared
with the label of the main table (``tract_labels_<state>.csv``, cash case, balance of
the year): the cost level (low, central, high), the fuel prices (today and the rises of
``32_tract_labels.py``), the realization rate of the saving (100, 51 and 38 percent) for
the heat pump and the envelope, and for the panels the aid (none, credits, credits
limited by the tax of the household, credits carried over) and the rule for the energy
exported to the grid (table, no credit, retail price). Writes
``label_sensitivity_<state>.csv`` in ``data/results/tables``: tracts by label and tracts
whose label differs from the main one.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
LEVELS = ("low", "central", "high")
REALIZATION = (1.0, 0.51, 0.38)
EXPORT_TAGS = {"table": "", "no_credit": "_noexport", "retail": "_retail"}
AIDS = ("no_aid", "credits", "credits_tax_limited", "credits_carried")


def _labels():
    return importlib.import_module("32_tract_labels")


def _reference() -> pd.DataFrame:
    table = pd.read_csv(TABLES / config.tagged("tract_labels"))
    return table[
        (table["case"] == "cash")
        & (table["measure"] == "balance")
        & (table["cost_level"] == "central")
    ]


def _row(reference, technology, year, variant, labelled) -> dict:
    ref = reference[
        (reference["technology"] == technology) & (reference["year"] == year)
    ].set_index("GEOID")["label"]
    ref.index = ref.index.astype(str)
    new = labelled.set_index("GEOID")["label"]
    new.index = new.index.astype(str)
    both = ref.index.intersection(new.index)
    counts = new.value_counts()
    return {
        "technology": technology,
        "year": year,
        "variant": variant,
        "benefit": int(counts.get("benefit", 0)),
        "neutral": int(counts.get("neutral", 0)),
        "cost": int(counts.get("cost", 0)),
        "differs_from_main": int((ref.loc[both] != new.loc[both]).sum()),
        "tracts": len(both),
    }


def section_a_sensitivity() -> pd.DataFrame:
    """Label every variant and count the tracts that change."""
    lab = _labels()
    entry, pv = lab._entry(), lab._pv()
    reference = _reference()
    prices_rise = lab._price_levels()
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    rows = []
    for technology in ("heat_pump", "dual_fuel", "envelope"):
        life = ic.cost_value(
            costs,
            "envelope_life_years" if technology == "envelope" else "ashp_life_years",
        )
        for year, expected in lab.HP_YEARS:
            for level in LEVELS:
                d = entry._rows(technology, year, expected, level)
                pay = ic.financing_payment(
                    d["net_all"].to_numpy(),
                    year,
                    "cash",
                    "heat_pump" if technology == "dual_fuel" else technology,
                    financing,
                    life,
                )["payment"].to_numpy() + entry.ac_payment(d, year, "cash")
                for price_name, rise in prices_rise.items():
                    base = lab._saving_under_prices(technology, d, rise)
                    for factor in REALIZATION:
                        saving = base * factor
                        labelled = lab._tract_table(
                            d, ic.net_annual_balance(saving, pay)
                        )
                        variant = (
                            f"cost {level}, realization {factor:.2f}, "
                            f"prices {price_name}"
                        )
                        rows.append(
                            _row(reference, technology, year, variant, labelled)
                        )
            logging.info("sensitivity %s %s", technology, year)
    prices = ic.read_package_table("pv_prices")
    life = ic.cost_value(costs, "pv_life_years")
    for year, tag in lab.PV_YEARS:
        for export, export_tag in EXPORT_TAGS.items():
            d = pv._dwellings(year, tag + export_tag)
            saving = d["saving"].to_numpy(float)
            for level in LEVELS:
                price = float(
                    prices[(prices["year"] == year) & (prices["level"] == level)][
                        "usd_per_watt"
                    ].iloc[0]
                )
                gross = ic.pv_gross_cost(d["capacity_kw"].to_numpy(), price)
                aids = pv._aid_scenarios(d, year, gross)
                for aid in AIDS:
                    net = np.maximum(aids[aid], 0.0)
                    pay = ic.financing_payment(
                        net, year, "cash", "pv", financing, life, pv.CASH_RATE
                    )["payment"].to_numpy()
                    for price_name, rise in prices_rise.items():
                        shifted = saving * (1.0 + rise["electricity"])
                        labelled = lab._tract_table(
                            d, ic.net_annual_balance(shifted, pay)
                        )
                        variant = (
                            f"cost {level}, aid {aid}, export {export}, "
                            f"prices {price_name}"
                        )
                        rows.append(_row(reference, "pv", year, variant, labelled))
            logging.info("sensitivity pv %s %s", year, export)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / config.tagged("label_sensitivity"), index=False)
    summary = table.groupby(["technology", "year"])["differs_from_main"].describe()
    logging.info("tracts that change label (by variant):\n%s", summary.to_string())
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_sensitivity()
