"""Entry cost and yearly balance of rooftop panels of every modeled dwelling.

Run from the project root: ``python analysis/31_pv_balance.py``. It needs the bills
with panels of ``25_pv_bills.py`` (``pv_bills_dwellings_<state>.parquet`` for 2018 and
``pv_bills_dwellings_expected_<state>.parquet`` for 2026), the occupants of
``28_entry_cost.py`` and the tax of the households of ``30_household_tax.py``. It takes
a few seconds.

The system of each dwelling is sized in whole modules of the representative module of
the year (``25_pv_bills.py``); its cost is the power times the installed price per watt
of the year at the low, central and high levels (table ``pv_prices``, cash equivalent);
the credits are those of the year (federal and Utah, table ``policy_rules``).

Four aid scenarios: ``no_aid``; ``credits`` (every household uses the whole credit);
``credits_tax_limited`` (the credit is the smaller of the credit and the tax of the
household in the year, what is left is lost: central scenario of the limit); and
``credits_carried`` (the credit that the tax cannot absorb is carried to the next
years, at most the life of the system for the federal credit and four years for the
Utah credit, and counted at its present value at the real rate of the cash case).

Financing cases: cash, and the solar loans of the Consumer Financial Protection Bureau
at the low and high ends. The balance of the year is the saving of the bill minus the
payment, by decile of income. Writes ``pv_balance_<state>.csv`` in
``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_tax as ht
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
INTERIM = config.INTERIM
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
KEYS = ["GEOID", "building_id"]
# Year of the rules and prices, and suffix of the file of the bills.
YEARS = ((2018, ""), (2026, "_expected"))
CASES = ("cash", "solar_loan_low", "solar_loan_high")
UTAH_CARRY_YEARS = 4
CASH_RATE = 0.02


def _balance():
    return importlib.import_module("29_entry_balance")


def _dwellings(year: int, tag: str) -> pd.DataFrame:
    path = INTERIM / f"pv_bills_dwellings{tag}_{STATE}.parquet"
    d = pd.read_parquet(path)
    d = d[d["capacity_kw"] > 0].copy()
    cost = pd.read_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
    occupants = cost.drop_duplicates("bldg_id").set_index("bldg_id")["occupants"]
    d["occupants"] = d["building_id"].map(occupants)
    d["income"] = d["income"].where(d["income"] > 1.0)
    return d


def _aid_scenarios(d: pd.DataFrame, year: int, gross: np.ndarray) -> dict:
    rules = ic.read_package_table("policy_rules")
    credit = ic.credit_amounts(gross, year, "pv", rules)
    federal = credit["federal_credit"].to_numpy()
    state = credit["state_credit"].to_numpy()
    scenarios = {"no_aid": gross, "credits": gross - federal - state}
    if year not in config.TAX_YEARS:
        scenarios["credits_tax_limited"] = scenarios["credits"]
        scenarios["credits_carried"] = scenarios["credits"]
        return scenarios
    pool = pd.read_parquet(INTERIM / f"household_tax_{year}_{STATE}.parquet")
    matches = ht.match_households(
        d["income"].to_numpy(),
        d["occupants"].to_numpy(),
        pool,
        config.TAX_MATCH_NEIGHBORS,
    )
    weights = pool["weight"].to_numpy()
    fed_free = pool["federal_free"].to_numpy()
    utah_tax = pool["utah_tax"].to_numpy()
    used = ht.usable_credit(federal, fed_free, weights, matches) + ht.usable_credit(
        state, utah_tax, weights, matches
    )
    life = int(
        ic.cost_value(ic.read_package_table("investment_costs"), "pv_life_years")
    )
    carried = ht.carry_forward_value(
        federal, fed_free, weights, matches, life, CASH_RATE
    ) + ht.carry_forward_value(
        state, utah_tax, weights, matches, UTAH_CARRY_YEARS, CASH_RATE
    )
    scenarios["credits_tax_limited"] = gross - used
    scenarios["credits_carried"] = gross - carried
    return scenarios


def section_a_balance() -> pd.DataFrame:
    """Compute the balance of the panels by decile of income, year and case."""
    balance = _balance()
    prices = ic.read_package_table("pv_prices")
    cases = ic.read_package_table("financing_cases")
    life = ic.cost_value(ic.read_package_table("investment_costs"), "pv_life_years")
    out = []
    for year, tag in YEARS:
        d = _dwellings(year, tag)
        d["saving"] = d["saving"].astype(float)
        for level in ("low", "central", "high"):
            price = float(
                prices[(prices["year"] == year) & (prices["level"] == level)][
                    "usd_per_watt"
                ].iloc[0]
            )
            gross = ic.pv_gross_cost(d["capacity_kw"].to_numpy(), price)
            for aid, net in _aid_scenarios(d, year, gross).items():
                if level != "central" and aid not in ("credits", "credits_tax_limited"):
                    continue
                net = np.maximum(net, 0.0)
                for case in CASES:
                    pay = ic.financing_payment(
                        net, year, case, "pv", cases, life, CASH_RATE
                    )["payment"].to_numpy()
                    for row in balance._summaries(d, pay, 1.0):
                        out.append(
                            {
                                "year": year,
                                "level": level,
                                "aid": aid,
                                "case": case,
                                "median_net_cost": float(np.median(net)),
                                **row,
                            }
                        )
    table = pd.DataFrame(out)
    table.to_csv(TABLES / f"pv_balance_{STATE}.csv", index=False)
    pick = table[(table["decile"] == 0) & (table["level"] == "central")]
    logging.info(
        "all households, median per year:\n%s",
        pick[
            [
                "year",
                "aid",
                "case",
                "median_net_cost",
                "median_saving",
                "median_payment",
                "median_balance",
                "share_positive",
            ]
        ]
        .round(2)
        .to_string(index=False),
    )
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    TABLES.mkdir(parents=True, exist_ok=True)
    section_a_balance()
