"""Tax of the households that limits the credits for the equipment.

Run from the project root: ``python analysis/30_household_tax.py``. It needs the
person and housing microdata of the survey (``config.DOWNLOAD_PUMS`` and
``config.DOWNLOAD_PUMS_PERSONS`` in ``01_download_data.py``) and the table of the
returns of the tax authority by county (``data/raw/irs_soi/18incyallagi.csv``, from
https://www.irs.gov/pub/irs-soi/18incyallagi.csv). It takes a few seconds.

Section A. Federal and state tax of every household of the microdata for each year
of ``config.TAX_YEARS`` (income of the survey moved to the dollars of the year with
the consumer price index), saved in
``data/interim/household_tax_<year>_<state>.parquet``.

Section B. Check against the returns of the tax authority for 2018: number of
returns, adjusted gross income and tax before credits by band of income. The
microdata give one unit per household (the reference person and the spouse), so
they cover the returns of other adults of the household only partly; the check
reports the share that the units cover, and the tax per unit by band.
Writes ``data/results/tables/household_tax_vs_returns_<state>.csv``.
"""

import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_tax as ht
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
INTERIM = config.INTERIM
TABLES = config.ROOT / "data" / "results" / "tables"
SOI = config.RAW / "irs_soi" / "18incyallagi.csv"
# Upper limit of each band of adjusted gross income of the returns file (dollars).
SOI_BANDS = {
    1: (-np.inf, 1),
    2: (1, 10000),
    3: (10000, 25000),
    4: (25000, 50000),
    5: (50000, 75000),
    6: (75000, 100000),
    7: (100000, 200000),
    8: (200000, np.inf),
}


def section_a_pools() -> dict[int, pd.DataFrame]:
    """Compute and save the tax of each household of the microdata, by year."""
    indices = ic.read_package_table("price_indices")
    pools = {}
    for year, folder in config.TAX_YEARS.items():
        file_year = config.PUMS_YEAR if year == 2018 else config.INCOME_TABLE_YEAR
        base = config.RAW / folder / "5-Year"
        pool = ht.household_tax_pool(
            base / f"psam_p{config.STATE_FIPS}.csv",
            base / f"psam_h{config.STATE_FIPS}.csv",
            year,
            income_factor=ic.index_ratio(indices, "cpi_u", file_year, year),
        )
        pool.to_parquet(INTERIM / f"household_tax_{year}_{STATE}.parquet")
        w = pool["weight"]
        logging.info(
            "%s: %d households; mean federal tax %.0f, free after child credits "
            "%.0f, Utah tax %.0f; share without free federal tax %.3f",
            year,
            len(pool),
            np.average(pool["federal_tax"], weights=w),
            np.average(pool["federal_free"], weights=w),
            np.average(pool["utah_tax"], weights=w),
            np.average(pool["federal_free"] <= 0, weights=w),
        )
        pools[year] = pool
    return pools


def section_b_returns(pool: pd.DataFrame) -> None:
    """Compare the units of the microdata with the returns of 2018 by income band."""
    returns = pd.read_csv(
        SOI,
        usecols=["STATEFIPS", "COUNTYFIPS", "agi_stub", "N1", "A00100", "A05800"],
    )
    returns = returns[
        (returns["STATEFIPS"] == int(config.STATE_FIPS)) & (returns["COUNTYFIPS"] == 0)
    ].set_index("agi_stub")
    rows = []
    for band, (low, high) in SOI_BANDS.items():
        pick = pool[(pool["agi"] >= low) & (pool["agi"] < high)]
        w = pick["weight"]
        rows.append(
            {
                "band": band,
                "returns": returns.loc[band, "N1"],
                "units": w.sum(),
                "agi_returns_usd": returns.loc[band, "A00100"] * 1000,
                "agi_units_usd": float((pick["agi"] * w).sum()),
                "tax_returns_usd": returns.loc[band, "A05800"] * 1000,
                "tax_units_usd": float((pick["federal_tax"] * w).sum()),
            }
        )
    table = pd.DataFrame(rows)
    total = table.drop(columns="band").sum()
    table["units_over_returns"] = table["units"] / table["returns"]
    table["tax_per_return_usd"] = table["tax_returns_usd"] / table["returns"]
    table["tax_per_unit_usd"] = table["tax_units_usd"] / table["units"]
    table.to_csv(TABLES / f"household_tax_vs_returns_{STATE}.csv", index=False)
    logging.info(
        "units over returns %.3f, agi %.3f, tax %.3f\n%s",
        total["units"] / total["returns"],
        total["agi_units_usd"] / total["agi_returns_usd"],
        total["tax_units_usd"] / total["tax_returns_usd"],
        table[["band", "units_over_returns", "tax_per_return_usd", "tax_per_unit_usd"]]
        .round(3)
        .to_string(index=False),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    TABLES.mkdir(parents=True, exist_ok=True)
    pools = section_a_pools()
    section_b_returns(pools[2018])
