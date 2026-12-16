"""Results of the improvements by tenure of the household (owner or renter).

Run from the project root: ``python analysis/38_tenure_report.py``. It needs the
outputs of ``37_credit_access.py`` (the denial rates of the loans) and of the scripts
that one reads. It takes about ten minutes.

Decision of the author (2026-12-06): the renters are not discounted in the results of
each improvement, they are reported apart, because the instruments of the transition
are designed for owners. For the heat pump, the envelope, the rooftop panels and the
heat pump with the envelope together, in 2018 and 2026, the same measures as in
``37_credit_access.py`` (share that gets the loan, share that saves on the bill, share
with a positive balance in the loan case and in cash, share that has both) are computed
for the owners and for the renters of ResStock (``in.tenure``), by tract and for the
state, and the mean saving and payment of each group. Writes
``tenure_report_by_tract_<state>.csv`` and ``tenure_report_state_<state>.csv`` in
``data/results/tables``.

The cost and the saving of a renter are those of the dwelling, as if the household paid
the improvement: who pays it when the dwelling is rented (the owner, the household) is
not modeled, and a renter cannot use the credits for owners (not limited here). It is a
description by group, not a different scenario for renters.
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
RESSTOCK = (
    config.RAW
    / "resstock"
    / "2025_amy2018_release_1"
    / f"metadata_annual_{STATE}"
    / f"{config.STATE}_upgrade0.parquet"
)
GROUPS = {"Owner": "owner", "Renter": "renter"}


def _credit():
    return importlib.import_module("37_credit_access")


def tenure_of_dwellings() -> pd.Series:
    """Tenure of each modeled dwelling of ResStock (owner, renter or unknown)."""
    meta = pd.read_parquet(RESSTOCK, columns=["bldg_id", "in.tenure"])
    return meta.set_index("bldg_id")["in.tenure"].map(GROUPS).fillna("unknown")


def section_a_report(
    years: tuple[int, ...] | None = None, technologies: tuple[str, ...] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shares and means by tenure, by tract and for the state."""
    credit = _credit()
    models = credit.section_a_denial()
    indices = ic.read_package_table("price_indices")
    tenure = tenure_of_dwellings()
    tracts, states = [], []
    for year, expected, hmda_year, tag in credit.SCENARIOS:
        if years is not None and year not in years:
            continue
        rates, effect = models[hmda_year]
        factor = ic.index_ratio(indices, "cpi_u", year, hmda_year) if expected else 1.0
        for tech, d in credit._technologies(year, expected, tag).items():
            if technologies is not None and tech not in technologies:
                continue
            d = d.assign(
                tenure=d["building_id"].map(tenure).fillna("unknown"),
                income=d["income"].to_numpy(float) * factor,
            )
            p = ca.denial_probability(
                d["income"], d["GEOID"].astype(str), rates, effect
            )
            for group in (*GROUPS.values(), "unknown"):
                mask = (d["tenure"] == group).to_numpy()
                if not mask.any():
                    continue
                part = d[mask]
                by_tract, _ = credit._tract_shares(
                    part, p[mask], config.CREDIT_DRAWS, config.CREDIT_SEED
                )
                tracts.append(by_tract.assign(technology=tech, year=year, tenure=group))
                w = part["weight"].to_numpy(float)
                states.append(
                    {
                        "technology": tech,
                        "year": year,
                        "tenure": group,
                        "households": float(w.sum()),
                        "mean_saving": float(np.average(part["saving"], weights=w)),
                        "mean_loan_payment": float(np.average(part["loan"], weights=w)),
                        "mean_cash_payment": float(np.average(part["cash"], weights=w)),
                        **{
                            c: float(
                                np.nansum(
                                    by_tract[c].to_numpy() * by_tract["with_income"]
                                )
                                / by_tract["with_income"].sum()
                            )
                            for c in (
                                "access_share",
                                "saving_positive_share",
                                "loan_positive_share",
                                "cash_positive_share",
                                "loan_positive_with_access_share",
                            )
                        },
                    }
                )
            logging.info("tenure %s %s", tech, year)
    by_tract = pd.concat(tracts, ignore_index=True)
    state = pd.DataFrame(states)
    by_tract.to_csv(TABLES / config.tagged("tenure_report_by_tract"), index=False)
    state.to_csv(TABLES / config.tagged("tenure_report_state"), index=False)
    logging.info("state by tenure:\n%s", state.round(3).to_string(index=False))
    return by_tract, state


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_report()
