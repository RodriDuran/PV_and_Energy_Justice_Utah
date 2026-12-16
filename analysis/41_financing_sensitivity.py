"""Sensitivity of the share of households with a positive balance to the loan terms.

Run from the project root: ``python analysis/41_financing_sensitivity.py``. It needs the
outputs of ``28_entry_cost.py`` and ``29_entry_balance.py``. It takes about two
minutes.

For the heat pump, the dual fuel heat pump and the envelope, in 2018 and 2026, with the
central cost, the share of households whose yearly saving is larger than the yearly
payment of the net entry cost under different financing: cash (the cost spread over the
life of the equipment at the social rate of discount), the mortgage of 30 years at the
rate of ``financing_cases``, the same rate at 20 and 15 years, a loan of 15 years at 8
percent (the usual range of the home equity loans is 6 to 10 percent, a range from
lender pages, not an official series), a loan of 5 years at 10 percent, and the personal
loan of 2 years of ``financing_cases``. Writes
``financing_term_sensitivity_<state>.csv`` in ``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
CASES = (
    ("cash_2_percent_equipment_life", None, None),
    ("mortgage_30_years", "mortgage", 30.0),
    ("mortgage_rate_20_years", "mortgage", 20.0),
    ("mortgage_rate_15_years", "mortgage", 15.0),
    ("loan_15_years_8_percent", 0.08, 15.0),
    ("loan_5_years_10_percent", 0.10, 5.0),
    ("personal_loan_2_years", "personal_loan", 2.0),
)


def _rate(table: pd.DataFrame, case: str, year: int) -> float:
    row = table[(table["case"] == case) & (table["year"] == year)].iloc[0]
    return float(row["rate"])


def section_a_sensitivity() -> pd.DataFrame:
    """Share with a positive balance for each financing, technology and year."""
    entry = importlib.import_module("29_entry_balance")
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    rows = []
    for year, expected in ((2018, False), (2026, True)):
        for tech in ("heat_pump", "dual_fuel", "envelope"):
            d = entry._rows(tech, year, expected, "central")
            weight = d["weight"].to_numpy(float)
            net = d["net_all"].to_numpy(float)
            saving = d["saving"].to_numpy(float)
            life = ic.cost_value(
                costs,
                "envelope_life_years" if tech == "envelope" else "ashp_life_years",
            )
            for name, rate, term in CASES:
                if rate is None:
                    r, t = 0.02, life
                elif isinstance(rate, str):
                    r, t = _rate(financing, rate, year), term
                else:
                    r, t = rate, term
                payment = ic.annual_payment(net, r, t, 0.0)
                if d["net_ac"].any():
                    life_ac = ic.cost_value(costs, "central_ac_life_years")
                    t_ac = life_ac if rate is None else t
                    payment = payment + ic.annual_payment(
                        d["net_ac"].to_numpy(float), r, t_ac, 0.0
                    )
                share = float(weight[(saving - payment) > 0].sum() / weight.sum())
                rows.append(
                    {
                        "technology": tech,
                        "year": year,
                        "financing": name,
                        "rate": r,
                        "term_years": t,
                        "share_positive_balance": share,
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / config.tagged("financing_term_sensitivity"), index=False)
    logging.info(
        "share with a positive balance:\n%s",
        table.pivot_table(
            index="financing",
            columns=["technology", "year"],
            values="share_positive_balance",
            sort=False,
        )
        .round(3)
        .to_string(),
    )
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.seterr(all="ignore")
    section_a_sensitivity()
