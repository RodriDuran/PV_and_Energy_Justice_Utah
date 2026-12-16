"""Repair loan of the rural housing program: payment and balance of who can take it.

Run from the project root: ``python analysis/54_rural_loan.py``. It needs the outputs
of ``28_entry_cost.py`` and ``29_entry_balance.py``, the share of the households of
each tract in an eligible area (section E of ``11_tariff_assignment.py``) and the tenure
of ``38_tenure_report.py``. It takes about two minutes.

The section 504 repair loan of the Department of Agriculture lends up to 40,000 dollars
at 1 percent over 20 years to owners who live in their home, with an income under the
very low income limit of the county, in an eligible rural area (7 CFR 3550.103; a
manufactured home gets loans only to remove hazards, 3550.102). Its grant is only for
health and safety hazards and is not used here.

For the heat pump, the dual fuel heat pump and the envelope, in 2018 and 2026, with the
central cost and the central reading of the study (``29_entry_balance._rows``), each
household has a probability of being able to take the loan
(``utah_ejpi.household_aid.rural_loan_probability``): the share of the households of
its tract in an eligible area, if it is an owner of a home that is not manufactured
with an income under half of the median of its county. For those households the balance
(saving minus the yearly payment of the net entry cost) is computed with the loan of the
program, with the market mortgage and in cash, and the share with a positive balance.
Credit history, assets and the capacity to repay are not modeled, and the map of
eligible areas is the one of 2024. The loan does not enter the labels of the tracts: it
is a financing option for the households that qualify, reported apart.

Writes ``rural_loan_<state>_<variant>.csv`` (state, by technology, year and financing)
and ``rural_loan_by_tract_<state>_<variant>.csv`` in ``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_aid as ha
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
INTERIM = config.INTERIM
YEARS = ((2018, False), (2026, True))
TECHNOLOGIES = ("heat_pump", "dual_fuel", "envelope")
CASES = ("usda_504", "mortgage", "cash")
INCOME_SHARE = 0.5


def _mod(name: str):
    return importlib.import_module(name)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    return _mod("29_entry_balance")._weighted_median(values, weights)


def eligible_share_by_tract() -> pd.Series:
    """Share of the households of each tract in an area eligible for the loan."""
    path = INTERIM / f"tract_usda_eligible_{STATE}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found: run section E of 11_tariff_assignment.py"
        )
    table = pd.read_csv(path, dtype={"GEOID": str})
    return table.set_index("GEOID")["usda_eligible_share"]


def section_a_rural_loan() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the balance with the rural loan, the mortgage and cash by technology."""
    entry = _mod("29_entry_balance")
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    owner = _mod("38_tenure_report").tenure_of_dwellings().eq("owner")
    mobile = _mod("28_entry_cost")._quantities()["mobile"]
    share = eligible_share_by_tract()
    state, tracts = [], []
    for technology in TECHNOLOGIES:
        life = ic.cost_value(
            costs,
            "envelope_life_years" if technology == "envelope" else "ashp_life_years",
        )
        kind = "heat_pump" if technology == "dual_fuel" else technology
        for year, expected in YEARS:
            d = entry._rows(technology, year, expected, "central", reading=True)
            probability = ha.rural_loan_probability(
                d["income"].fillna(np.inf).to_numpy(float),
                d["weight"].to_numpy(float),
                d["GEOID"].str[:5].to_numpy(),
                d["GEOID"].map(share).fillna(0.0).to_numpy(float),
                d["building_id"].map(owner).fillna(False).to_numpy(bool),
                d["building_id"].map(mobile).fillna(False).to_numpy(bool),
                INCOME_SHARE,
            )
            weight = d["weight"].to_numpy(float) * probability
            net = d["net_all"].to_numpy(float)
            saving = d["saving"].to_numpy(float)
            for case in CASES:
                payment = ic.financing_payment(net, year, case, kind, financing, life)[
                    "payment"
                ].to_numpy() + entry.ac_payment(d, year, case)
                balance = ic.net_annual_balance(saving, payment)
                positive = balance > 0.0
                state.append(
                    {
                        "technology": technology,
                        "year": year,
                        "financing": case,
                        "households_that_qualify": float(weight.sum()),
                        "share_of_households": float(weight.sum() / d["weight"].sum()),
                        "median_payment": _weighted_median(payment, weight),
                        "median_balance": _weighted_median(balance, weight),
                        "share_positive_balance": float(
                            weight[positive].sum() / weight.sum()
                        ),
                    }
                )
                frame = pd.DataFrame(
                    {
                        "GEOID": d["GEOID"].to_numpy(),
                        "weight": weight,
                        "all_weight": d["weight"].to_numpy(float),
                        "positive": weight * positive,
                    }
                )
                by_tract = frame.groupby("GEOID").sum()
                by_tract = by_tract[by_tract["weight"] > 0.0]
                tracts.append(
                    pd.DataFrame(
                        {
                            "GEOID": by_tract.index,
                            "technology": technology,
                            "year": year,
                            "financing": case,
                            "share_of_households": (
                                by_tract["weight"] / by_tract["all_weight"]
                            ).to_numpy(),
                            "share_positive_balance": (
                                by_tract["positive"] / by_tract["weight"]
                            ).to_numpy(),
                        }
                    )
                )
            logging.info("rural loan %s %s", technology, year)
    state = pd.DataFrame(state)
    tracts = pd.concat(tracts, ignore_index=True)
    state.to_csv(TABLES / config.tagged("rural_loan"), index=False)
    tracts.to_csv(TABLES / config.tagged("rural_loan_by_tract"), index=False)
    logging.info(
        "households that qualify and share with a positive balance:\n%s",
        state.pivot_table(
            index=["technology", "year"],
            columns="financing",
            values="share_positive_balance",
        )
        .round(3)
        .to_string(),
    )
    return state, tracts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.seterr(all="ignore")
    TABLES.mkdir(parents=True, exist_ok=True)
    section_a_rural_loan()
