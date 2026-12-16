"""Access to credit by tract: who can finance the improvement with a loan.

Run from the project root: ``python analysis/37_credit_access.py``. It needs the public
records of home improvement applications of Utah (HMDA) of 2018 and 2024 in
``data/raw/hmda_ut``, the crosswalk of tracts of 2010 and 2020
(``01_download_data.py``) and the outputs of ``28_entry_cost.py``,
``29_entry_balance.py``, ``31_pv_balance.py`` and ``36_combined_balance.py``. It takes
about ten minutes.

Section A. Denial rate by class of income of the applicant (the same for the state)
and effect of each tract, from the applications with a decision
(``utah_ejpi.credit_access``). The effect of a tract is the difference from the rate
of its incomes, pulled toward zero when it has few applications; the one of 2018 is
moved from the 2010 tracts to the 2020 tracts. Writes
``credit_denial_by_income_<state>.csv`` and ``credit_tract_effect_<state>.csv`` in
``data/results/tables``.

Section B. For the heat pump, the dual fuel heat pump, the envelope, the rooftop panels
and the heat pump with the envelope together, in 2018 (applications of 2018) and 2026
(applications of 2024, with the incomes of 2026 brought to dollars of 2024): the central
balance of each dwelling in the loan case, the probability that its loan is denied
(class of income plus effect of the tract) and, in each of ``config.CREDIT_DRAWS``
draws, whether it is approved. By tract, the share of households that get the loan, the
share that saves on the bill, the share with a positive balance in the loan case and in
cash, and the share that has both (positive balance and loan). Writes
``credit_access_by_tract_<state>.csv``. The loan is judged with the income of the
household; HMDA records the income of the applicants, which can include the
co-applicant.

Section C. The same shares for the state and by class of income, in
``credit_access_summary_<state>.csv``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import credit_access as ca
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
HMDA_DIR = config.RAW / "hmda_ut"
# scenario year, expected year flag, year of the applications, tag of the panel files
SCENARIOS = ((2018, False, 2018, ""), (2026, True, 2024, "_expected"))
LOAN_CASE = {
    "heat_pump": "mortgage",
    "dual_fuel": "mortgage",
    "envelope": "mortgage",
    "combined": "mortgage",
}
USECOLS = ["action_taken", "income", "census_tract"]
_BREAKS = ca.INCOME_BREAKS


def _mod(name: str):
    return importlib.import_module(name)


def section_a_denial() -> dict[int, tuple[pd.DataFrame, pd.DataFrame]]:
    """Denial rate by class of income and effect of each (2020) tract."""
    cross = pd.read_csv(
        config.INTERIM / f"tract_crosswalk_2010_2020_{STATE}.csv",
        dtype={"GEOID_TRACT_10": str, "GEOID_TRACT_20": str},
    )
    models, rates_out, effect_out = {}, [], []
    for year in sorted({s[2] for s in SCENARIOS}):
        file = HMDA_DIR / f"hmda_{config.STATE}_{year}_home_improvement.csv"
        apps = ca.decided_applications(pd.read_csv(file, usecols=USECOLS))
        rates = ca.denial_by_income_class(apps)
        raw = ca.tract_denial_effect(apps, rates)
        effect = (
            ca.move_effect_to_2020_tracts(raw, cross)
            if year < 2022
            else raw[["tract", "effect"]]
        )
        logging.info(
            "applications %d: %d decided, denial %.3f, tau %.3f, tracts %d",
            year,
            len(apps),
            apps["denied"].mean(),
            np.sqrt(raw.attrs["tau2"]),
            len(effect),
        )
        models[year] = (rates, effect)
        rates_out.append(rates.assign(hmda_year=year))
        effect_out.append(effect.assign(hmda_year=year))
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.concat(rates_out).to_csv(
        TABLES / f"credit_denial_by_income_{STATE}.csv", index=False
    )
    pd.concat(effect_out).to_csv(
        TABLES / f"credit_tract_effect_{STATE}.csv", index=False
    )
    return models


def _technologies(year: int, expected: bool, tag: str) -> dict[str, pd.DataFrame]:
    """Dwellings of each technology with income, saving, loan and cash payment."""
    entry, pv, combined = (
        _mod("29_entry_balance"),
        _mod("31_pv_balance"),
        _mod("36_combined_balance"),
    )
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    out = {}
    for tech in ("heat_pump", "dual_fuel", "envelope"):
        d = entry._rows(tech, year, expected, "central", reading=True)
        life = ic.cost_value(
            costs, "envelope_life_years" if tech == "envelope" else "ashp_life_years"
        )
        net = d["net_all"].to_numpy()
        kind = "heat_pump" if tech == "dual_fuel" else tech
        pay = {
            case: ic.financing_payment(net, year, case, kind, financing, life)[
                "payment"
            ]
            + entry.ac_payment(d, year, case)
            for case in (LOAN_CASE[tech], "cash")
        }
        out[tech] = pd.DataFrame(
            {
                "GEOID": d["GEOID"].to_numpy(),
                "building_id": d["building_id"].to_numpy(),
                "weight": d["weight"].to_numpy(),
                "income": d["income"].to_numpy(),
                "saving": d["saving"].to_numpy(),
                "loan": pay[LOAN_CASE[tech]].to_numpy(),
                "cash": pay["cash"].to_numpy(),
            }
        )
    d = pv._dwellings(year, tag)
    prices = ic.read_package_table("pv_prices")
    price = float(
        prices[(prices["year"] == year) & (prices["level"] == "central")][
            "usd_per_watt"
        ].iloc[0]
    )
    gross = ic.pv_gross_cost(d["capacity_kw"].to_numpy(), price)
    net = np.maximum(pv._aid_scenarios(d, year, gross)["credits_tax_limited"], 0.0)
    life = ic.cost_value(costs, "pv_life_years")
    pay = {
        case: ic.financing_payment(
            net, year, case, "pv", financing, life, pv.CASH_RATE
        )["payment"]
        for case in ("solar_loan_low", "cash")
    }
    out["pv"] = pd.DataFrame(
        {
            "GEOID": d["GEOID"].to_numpy(),
            "building_id": d["building_id"].to_numpy(),
            "weight": d["weight"].to_numpy(),
            "income": d["income"].to_numpy(),
            "saving": d["saving"].to_numpy(float),
            "loan": pay["solar_loan_low"].to_numpy(),
            "cash": pay["cash"].to_numpy(),
        }
    )
    c = combined.combined_dwellings(year, expected, "central")
    out["combined"] = pd.DataFrame(
        {
            "GEOID": c["GEOID"].to_numpy(),
            "building_id": c["building_id"].to_numpy(),
            "weight": c["weight"].to_numpy(),
            "income": c["income"].to_numpy(),
            "saving": c["saving"].to_numpy(),
            "loan": combined._payment(c, year, "mortgage"),
            "cash": combined._payment(c, year, "cash"),
        }
    )
    return out


def _tract_shares(
    d: pd.DataFrame, p_denied: np.ndarray, draws: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shares by tract and by class of income, averaged over the draws of the loan."""
    w = d["weight"].to_numpy(float)
    known = np.isfinite(p_denied)
    codes, tracts = pd.factorize(d["GEOID"].astype(str))
    n_tracts = len(tracts)
    gain_bill = d["saving"].to_numpy(float) > 0
    gain_loan = d["saving"].to_numpy(float) - d["loan"].to_numpy(float) > 0
    gain_cash = d["saving"].to_numpy(float) - d["cash"].to_numpy(float) > 0
    klass = ca.income_class(d["income"].to_numpy(float), tuple(_BREAKS))
    total = np.bincount(codes, weights=w * known, minlength=n_tracts)
    acc = np.zeros(n_tracts)
    both = np.zeros(n_tracts)
    by_class = np.zeros(len(_BREAKS) + 1)
    class_total = np.zeros(len(_BREAKS) + 1)
    for k in range(len(_BREAKS) + 1):
        class_total[k] = w[known & (klass == k)].sum()
    for i in range(draws):
        ok = ca.draw_approval(p_denied, seed + i)
        acc += np.bincount(codes, weights=w * ok, minlength=n_tracts)
        both += np.bincount(codes, weights=w * (ok & gain_loan), minlength=n_tracts)
        for k in range(len(_BREAKS) + 1):
            by_class[k] += w[ok & (klass == k)].sum()
    acc, both, by_class = acc / draws, both / draws, by_class / draws
    safe = np.where(total > 0, total, np.nan)
    tract = pd.DataFrame(
        {
            "GEOID": tracts,
            "households": np.bincount(codes, weights=w, minlength=n_tracts),
            "with_income": total,
            "access_share": acc / safe,
            "saving_positive_share": np.bincount(
                codes, weights=w * known * gain_bill, minlength=n_tracts
            )
            / safe,
            "loan_positive_share": np.bincount(
                codes, weights=w * known * gain_loan, minlength=n_tracts
            )
            / safe,
            "cash_positive_share": np.bincount(
                codes, weights=w * known * gain_cash, minlength=n_tracts
            )
            / safe,
            "loan_positive_with_access_share": both / safe,
        }
    )
    classes = pd.DataFrame(
        {
            "income_class": np.arange(len(_BREAKS) + 1),
            "households": class_total,
            "access_share": by_class / np.where(class_total > 0, class_total, np.nan),
        }
    )
    return tract, classes


def section_b_access(models: dict) -> tuple[pd.DataFrame, list]:
    """Access, balance and both by tract for every technology and scenario year."""
    indices = ic.read_package_table("price_indices")
    tracts, summaries = [], []
    for year, expected, hmda_year, tag in SCENARIOS:
        rates, effect = models[hmda_year]
        to_hmda_dollars = (
            ic.index_ratio(indices, "cpi_u", year, hmda_year) if expected else 1.0
        )
        for tech, d in _technologies(year, expected, tag).items():
            income = d["income"].to_numpy(float) * to_hmda_dollars
            p = ca.denial_probability(income, d["GEOID"].astype(str), rates, effect)
            by_tract, by_class = _tract_shares(
                d.assign(income=income), p, config.CREDIT_DRAWS, config.CREDIT_SEED
            )
            tracts.append(by_tract.assign(technology=tech, year=year))
            summaries.append((tech, year, d, p, by_class))
            logging.info("access %s %s: %d tracts", tech, year, len(by_tract))
    table = pd.concat(tracts, ignore_index=True)
    table.to_csv(TABLES / config.tagged("credit_access_by_tract"), index=False)
    return table, summaries


def section_c_summary(table: pd.DataFrame, summaries: list) -> pd.DataFrame:
    """State shares and shares by class of income."""
    rows = []
    for tech, year, _d, _p, by_class in summaries:
        part = table[(table["technology"] == tech) & (table["year"] == year)]
        w = part["with_income"].to_numpy()
        for column in (
            "access_share",
            "saving_positive_share",
            "loan_positive_share",
            "cash_positive_share",
            "loan_positive_with_access_share",
        ):
            rows.append(
                {
                    "technology": tech,
                    "year": year,
                    "measure": column,
                    "income_class": "all",
                    "value": float(np.nansum(part[column].to_numpy() * w) / w.sum()),
                }
            )
        for r in by_class.itertuples():
            rows.append(
                {
                    "technology": tech,
                    "year": year,
                    "measure": "access_share",
                    "income_class": int(r.income_class),
                    "value": float(r.access_share),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / config.tagged("credit_access_summary"), index=False)
    logging.info(
        "state shares:\n%s",
        out[out["income_class"] == "all"]
        .pivot_table(index=["technology", "year"], columns="measure", values="value")
        .round(3)
        .to_string(),
    )
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fitted = section_a_denial()
    tracts, kept = section_b_access(fitted)
    section_c_summary(tracts, kept)
