"""Benefit, neutral or cost label of every tract for each technology and year.

Run from the project root: ``python analysis/32_tract_labels.py``. It needs the outputs
of ``28_entry_cost.py``, ``29_entry_balance.py`` (heat pump and envelope, dwelling
savings and costs), ``30_household_tax.py`` and ``31_pv_balance.py`` (panels). It takes
a few minutes.

Section A. For the heat pump, the envelope package and the rooftop panels, in 2018 and
2026, two measures by tract: the saving of the bill, and the balance of the year (the
saving minus the payment of the net entry cost, with the central cost level, the aid
that applies to the technology and the cash and the loan cases). The label is
"benefit" or "cost" when at least ``config.LABEL_THRESHOLD`` of the scenarios (each
with ``config.LABEL_DRAWS`` resamples of the dwellings of the tract) gives a positive
or a negative mean, and "neutral" otherwise (``utah_ejpi.tract_label``). Each cost
level (low, central, high) gets its own label (column ``cost_level``) over the fuel
prices (today, and the largest rise observed in Utah in one and in three years,
``16_scenarios.py``), with the same weight each. For the heat pump and the envelope
the saving is multiplied by one realization rate, ``config.LABEL_REALIZATION``
(51 percent, Illinois). For the panels the electricity rise
is applied to the whole saving (an approximation: the credit for the energy exported
follows the rule of each year). Writes
``tract_labels_<state>.csv`` (one row per tract, technology, year, case and measure)
and ``tract_label_summary_<state>.csv`` (tracts and households by label) in
``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic
from utah_ejpi.tract_label import combine_scenario_labels, tract_label

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
CASES = {
    "heat_pump": ("cash", "mortgage"),
    "dual_fuel": ("cash", "mortgage"),
    "envelope": ("cash", "mortgage"),
    "pv": ("cash", "solar_loan_low"),
}
PV_YEARS = ((2018, ""), (2026, "_expected"))
HP_YEARS = ((2018, False), (2026, True))
LEVELS = ("low", "central", "high")


def _price_levels() -> dict[str, dict[str, float]]:
    """Largest observed rise of each fuel price in one and three years (``16_``)."""
    return importlib.import_module("16_scenarios")._price_levels()


def _saving_under_prices(technology: str, d: pd.DataFrame, rise: dict) -> np.ndarray:
    """Yearly saving of the bill when the fuel prices rise by ``rise`` (by fuel).

    Heat pump: the cost of the fuel it replaces rises with the price of that fuel, and
    the electricity of the heat pump and of the cooling with the price of electricity.
    Envelope: the saving of each fuel rises with the price of that fuel.
    """
    electric = 1.0 + rise["electricity"]
    if technology == "heat_pump" and "saving_electricity" not in d:
        fuel = 1.0 + d["main_heating_fuel"].map(rise).fillna(0.0).to_numpy(float)
        return (
            d["current_heating_cost"].to_numpy(float) * fuel
            + (d["current_cooling_cost"] - d["heat_pump_cost"]).to_numpy(float)
            * electric
        )
    return sum(
        d[f"saving_{f}"].fillna(0.0).to_numpy(float) * (1.0 + rise[f])
        for f in ("natural_gas", "propane", "fuel_oil", "electricity")
    )


def _entry():
    return importlib.import_module("29_entry_balance")


def _pv():
    return importlib.import_module("31_pv_balance")


def _tract_table(d: pd.DataFrame, value: np.ndarray) -> pd.DataFrame:
    """Mean, probability and label by tract of one scenario (resampled dwellings)."""
    t = pd.DataFrame(
        {"GEOID": d["GEOID"].to_numpy(), "value": value, "weight": d["weight"]}
    )
    return tract_label(
        t,
        draws=config.LABEL_DRAWS,
        seed=config.LABEL_SEED,
        threshold=config.LABEL_THRESHOLD,
    )


def _combine(scenarios: dict, **keys) -> list[pd.DataFrame]:
    """Combine the scenarios of each measure and cost level into tables by tract.

    ``scenarios`` maps a measure to a mapping from a cost level to the tables of the
    price scenarios of that level; each level gives its own label.
    """
    out = []
    for measure, by_level in scenarios.items():
        for level, tables in by_level.items():
            combined = combine_scenario_labels(tables, threshold=config.LABEL_THRESHOLD)
            combined["scenarios"] = len(tables)
            for key, item in keys.items():
                combined[key] = item
            combined["measure"] = measure
            combined["cost_level"] = level
            out.append(combined)
    return out


def section_a_labels() -> pd.DataFrame:
    """Label every tract at each cost level, with one realization rate.

    Heat pump and envelope: the saving is multiplied by ``config.LABEL_REALIZATION``;
    each cost level (low, central, high) gives its own label over the three price
    levels, and the bill saving is labelled at the central cost. Panels: the same
    without the realization rate, which does not apply to them.
    """
    entry, pv = _entry(), _pv()
    levels = _price_levels()
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    tables = []
    for technology in ("heat_pump", "dual_fuel", "envelope"):
        life = ic.cost_value(
            costs,
            "envelope_life_years" if technology == "envelope" else "ashp_life_years",
        )
        for year, expected in HP_YEARS:
            rows = {
                level: entry._rows(technology, year, expected, level)
                for level in LEVELS
            }
            for case in CASES[technology]:
                scenarios = {
                    "bill_saving": {"central": []},
                    "balance": {level: [] for level in LEVELS},
                }
                for level, d in rows.items():
                    pay = ic.financing_payment(
                        d["net_all"].to_numpy(),
                        year,
                        case,
                        "heat_pump" if technology == "dual_fuel" else technology,
                        financing,
                        life,
                    )["payment"].to_numpy() + entry.ac_payment(d, year, case)
                    for rise in levels.values():
                        base = _saving_under_prices(technology, d, rise)
                        saving = base * config.LABEL_REALIZATION
                        scenarios["balance"][level].append(
                            _tract_table(d, ic.net_annual_balance(saving, pay))
                        )
                        if level == "central":
                            scenarios["bill_saving"]["central"].append(
                                _tract_table(d, saving)
                            )
                tables += _combine(
                    scenarios, technology=technology, year=year, case=case
                )
                logging.info("labelled %s %s %s", technology, year, case)
    prices = ic.read_package_table("pv_prices")
    life = ic.cost_value(costs, "pv_life_years")
    for year, tag in PV_YEARS:
        d = pv._dwellings(year, tag)
        saving = d["saving"].to_numpy(float)
        for case in CASES["pv"]:
            scenarios = {
                "bill_saving": {"central": []},
                "balance": {level: [] for level in LEVELS},
            }
            for rise in levels.values():
                scenarios["bill_saving"]["central"].append(
                    _tract_table(d, saving * (1.0 + rise["electricity"]))
                )
            for level in LEVELS:
                price = float(
                    prices[(prices["year"] == year) & (prices["level"] == level)][
                        "usd_per_watt"
                    ].iloc[0]
                )
                gross = ic.pv_gross_cost(d["capacity_kw"].to_numpy(), price)
                net = np.maximum(
                    pv._aid_scenarios(d, year, gross)["credits_tax_limited"], 0.0
                )
                pay = ic.financing_payment(
                    net, year, case, "pv", financing, life, pv.CASH_RATE
                )["payment"].to_numpy()
                for rise in levels.values():
                    scenarios["balance"][level].append(
                        _tract_table(
                            d,
                            ic.net_annual_balance(
                                saving * (1.0 + rise["electricity"]), pay
                            ),
                        )
                    )
            tables += _combine(scenarios, technology="pv", year=year, case=case)
            logging.info("labelled pv %s %s", year, case)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(TABLES / config.tagged("tract_labels"), index=False)
    summary = (
        table.groupby(["technology", "year", "case", "measure", "label"])
        .agg(tracts=("GEOID", "size"))
        .reset_index()
    )
    summary.to_csv(TABLES / config.tagged("tract_label_summary"), index=False)
    logging.info("tracts by label:\n%s", summary.to_string(index=False))
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_labels()
