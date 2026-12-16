"""Maps of the balance, the share of households that gain and the bill saving by tract.

Run from the project root: ``python analysis/48_label_maps.py`` with
``config.RUN_LABEL_MAPS = True``. It needs ``tract_labels_<state>_<variant>.csv``
(``32_tract_labels.py`` and ``36_combined_balance.py``) and
``scenario_pv_labels_<state>_<variant>.csv`` (``47_scenario_pv_balance.py``), written
after the label of one realization rate by cost level, and the tract boundaries of the
Census Bureau. It takes about a minute.

Section A. For each technology (or scenario with panels), year and financing case, one
figure with three maps of the 710 tracts: the mean annual balance of the household
(saving of the bill minus the annual payment, in USD, at the central cost level and the
realization rate ``config.LABEL_REALIZATION``), the share of households with a positive
balance, and the saving of the bill. Writes ``label_map_<technology>_<year>_<case>.png``
in ``data/results/figures``.
"""

import logging

import geopandas
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
FIGURES = config.ROOT / "data" / "results" / "figures"
TECHNOLOGIES = {
    "heat_pump": "Heat pump",
    "envelope": "Envelope retrofit",
    "combined": "Heat pump and envelope",
    "dual_fuel": "Dual fuel",
    "pv": "Rooftop panels",
    "pv_envelope": "Panels and envelope",
    "pv_heat_pump": "Panels and heat pump",
    "pv_envelope_heat_pump": "Panels, envelope and heat pump",
}
CASES = {
    "cash": "paid in cash",
    "mortgage": "financed with a mortgage",
    "loan": "financed with a loan",
    "solar_loan_low": "financed with the solar loan (low case)",
}
PANELS = (
    ("balance", "mean", "Mean annual balance (USD per household)", "RdBu"),
    (
        "balance",
        "share_positive",
        "Share of households with a positive balance",
        "RdBu",
    ),
    (
        "bill_saving",
        "mean",
        "Saving of the bill (USD per household per year)",
        "viridis",
    ),
)


def _tracts() -> geopandas.GeoDataFrame:
    """Read the cartographic boundary of the tracts of the state."""
    path = (
        config.RAW
        / "geography"
        / f"cartographic_2020_tract_{STATE}"
        / f"cb_2020_{config.STATE_FIPS}_tract_500k.shp"
    )
    return geopandas.read_file(path).to_crs(config.MAP_CRS)


def _labels() -> pd.DataFrame:
    """Stack the label tables of the technologies and of the panel scenarios."""
    parts = [pd.read_csv(TABLES / config.tagged("tract_labels"), dtype={"GEOID": str})]
    path = TABLES / config.tagged("scenario_pv_labels")
    if path.exists():
        parts.append(pd.read_csv(path, dtype={"GEOID": str}))
    table = pd.concat(parts, ignore_index=True)
    if "cost_level" not in table or "share_positive" not in table:
        raise SystemExit(
            "the label tables lack cost_level or share_positive: run "
            "32_tract_labels.py, 36_combined_balance.py and "
            "47_scenario_pv_balance.py again"
        )
    return table[table["cost_level"] == "central"]


def _draw(ax, tracts, values: pd.Series, title: str, cmap: str, centered: bool):
    """Draw one map; a diverging scale is centered on zero (or on one half)."""
    data = tracts.merge(
        values.rename("v"), left_on="GEOID", right_index=True, how="left"
    )
    v = data["v"].to_numpy(float)
    finite = v[np.isfinite(v)]
    if centered and len(finite):
        half = 0.5 if finite.max() <= 1.0 and finite.min() >= 0.0 else None
        span = 0.5 if half else float(np.nanpercentile(np.abs(finite), 98)) or 1.0
        centre = 0.5 if half else 0.0
        vmin, vmax = centre - span, centre + span
    else:
        vmin, vmax = (
            (float(finite.min()), float(finite.max())) if len(finite) else (0, 1)
        )
    data.plot(
        column="v",
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidth=0,
        legend=True,
        legend_kwds={"shrink": 0.6},
        missing_kwds={"color": "lightgrey"},
    )
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def section_a_maps() -> None:
    """Draw the three maps of every technology, year and financing case."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    tracts = _tracts()
    table = _labels()
    for (technology, year, case), group in table.groupby(
        ["technology", "year", "case"]
    ):
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        for ax, (measure, column, title, cmap) in zip(axes, PANELS, strict=True):
            sub = group[group["measure"] == measure].set_index("GEOID")[column]
            _draw(ax, tracts, sub, title, cmap, centered=measure == "balance")
        fig.suptitle(
            f"{TECHNOLOGIES.get(technology, technology)}, {year}, "
            f"{CASES.get(case, case)}",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(FIGURES / f"label_map_{technology}_{year}_{case}.png", dpi=150)
        plt.close(fig)
        logging.info("map %s %s %s", technology, year, case)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not config.RUN_LABEL_MAPS:
        raise SystemExit("set RUN_LABEL_MAPS = True in config.py to draw the maps")
    section_a_maps()
