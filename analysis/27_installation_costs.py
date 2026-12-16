"""Installation cost of rooftop panels, heat pumps and envelope measures.

Run from the project root: ``python analysis/27_installation_costs.py``. It needs the
public project-level data of distributed solar of Berkeley Lab
(``config.DOWNLOAD_TRACKING_THE_SUN``) extracted with a program that reads the
compression of the zip (the file uses Deflate64, which the Python ``zipfile`` module
does not read; for example ``7z x``) into ``data/raw/tracking_the_sun/extracted``.

Section B. Representative module of each year: the median power of the modules of the
national residential systems with the module identified, the band of plus or minus
7 percent around it, and the power, efficiency and area of the module of that band
(``rooftop_pv.module_band_by_year``). Writes ``pv_module_band_by_year.csv``.

Section A. Installed price of residential rooftop panels (single-family, host-owned,
stand-alone, roof-mounted, not an expansion of an existing system) by state and year of
installation, in dollars paid by the owner before incentives, nominal. The Utah
table has the percentiles of the price per watt and the median size; the table of all
states is the national reference. Writes ``pv_installed_price_by_state_year.csv``
and ``pv_installed_price_<state>_by_year.csv`` in ``data/results/tables``.
"""

import logging

import pandas as pd

import config
from utah_ejpi import rooftop_pv as pv

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
FIRST_YEAR = 2019
MODULE_FIRST_YEAR = 2016
# Residential segments of the public data: the single-family one of the newer
# classification and the one of the older records (multifamily is left out).
RESIDENTIAL_SEGMENTS = ["RES", "RES_SF"]
COLUMNS = [
    "installation_date",
    "PV_system_size_DC",
    "total_installed_price",
    "customer_segment",
    "expansion_system",
    "ground_mounted",
    "third_party_owned",
    "third_party_owned_inferred",
    "loan_inferred",
    "battery_rated_capacity_kWh",
    "state",
]


def _records(first_year: int, columns: list[str]) -> pd.DataFrame:
    """Residential host-owned roof systems installed from ``first_year`` on."""
    folder = config.RAW / "tracking_the_sun" / "extracted"
    path = next(folder.glob("TTS_LBNL_public_file*.csv"))
    pieces = []
    for chunk in pd.read_csv(
        path, usecols=columns, chunksize=500_000, low_memory=False, encoding="latin-1"
    ):
        chunk = chunk[chunk["customer_segment"].isin(RESIDENTIAL_SEGMENTS)]
        # Host-owned: the record says so, or does not say and the inference of
        # Berkeley Lab says so (the Utah records carry only the inference).
        owned = (chunk["third_party_owned"] == 0) | (
            (chunk["third_party_owned"] == -1)
            & (chunk["third_party_owned_inferred"] == 0)
        )
        expansion = chunk["expansion_system"].astype(str).str.lower()
        chunk = chunk[
            owned
            & ~expansion.isin(["true", "1", "1.0"])
            & (chunk["ground_mounted"] != 1)
            & (chunk["battery_rated_capacity_kWh"] <= 0)
        ].copy()
        chunk["year"] = pd.to_datetime(
            chunk["installation_date"], errors="coerce"
        ).dt.year
        pieces.append(chunk[chunk["year"] >= first_year])
    return pd.concat(pieces, ignore_index=True)


def section_a_panel_prices() -> None:
    """Percentiles of the installed price per watt by state and year."""
    table = _records(FIRST_YEAR, COLUMNS)
    summary = pv.installed_price_summary(table, ["state", "year"])
    summary.to_csv(TABLES / "pv_installed_price_by_state_year.csv", index=False)
    summary[summary["state"] == config.STATE].to_csv(
        TABLES / f"pv_installed_price_{STATE}_by_year.csv", index=False
    )
    national = pv.installed_price_summary(table, "year")
    national.to_csv(TABLES / "pv_installed_price_national_by_year.csv", index=False)
    by_loan = pv.installed_price_summary(table, ["state", "year", "loan_inferred"])
    by_loan.to_csv(TABLES / "pv_installed_price_by_state_year_loan.csv", index=False)
    pv.installed_price_summary(table, ["year", "loan_inferred"]).to_csv(
        TABLES / "pv_installed_price_national_by_year_loan.csv", index=False
    )
    logging.info(
        "state of %s:\n%s",
        config.STATE,
        summary[summary["state"] == config.STATE].round(2).to_string(),
    )


def section_b_module_band() -> None:
    """Power, efficiency and area of the representative module of each year."""
    table = _records(
        MODULE_FIRST_YEAR,
        [*COLUMNS, "nameplate_capacity_module_1", "efficiency_module_1"],
    )
    out = pv.module_band_by_year(table)
    out.to_csv(TABLES / "pv_module_band_by_year.csv", index=False)
    logging.info("module of each year:\n%s", out.round(3).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_panel_prices()
    section_b_module_band()
