"""Common scale from 0 to 1 of the relief of the load of the tracts.

Run from the project root: ``python analysis/49_relief_scale.py``. It needs
``scenario_relief_<state>.csv`` of ``46_scenario_relief.py`` and takes a few seconds.

Section A. Each relief (value of the tract before minus value after a scenario) is
brought to a scale from 0 to 1 by its rank among all the reliefs of the tracts, the
seven scenarios and both years of the same energy version
(``utah_ejpi.justice_distributive.scale_relief``); a negative relief is set to zero and
flagged. Writes in ``data/results/tables``: ``relief_scaled_<state>.csv`` (every row
with its scale and the control, the relief over the 99th percentile),
``relief_scale_agreement_<state>.csv`` (by scenario, year and version: rank correlation
of the product with the recognition rank under the two scales, and tracts shared by the
fifth of tracts with the highest product) and
``relief_worsened_<state>.csv`` (tracts that get worse or keep their load).
"""

import logging

import pandas as pd

import config
from utah_ejpi.justice_distributive import scale_relief

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
LOAD = config.ROOT / "data" / "processed" / f"tract_load_{STATE}.csv"
RECOGNITION = TABLES / f"recognition_score_{STATE}.csv"
RECOGNITION_VARIANT = "six_variables"


def _few_buildings() -> set[str]:
    """Tracts with too few modeled dwellings, left out of the pool."""
    load = pd.read_csv(LOAD, dtype={"GEOID": str})
    return set(load.loc[load["few_buildings"], "GEOID"])


def _recognition() -> pd.Series:
    """Rank from 0 to 1 of the recognition score of the tracts (six variables)."""
    score = pd.read_csv(RECOGNITION, dtype={"GEOID": str})
    score = score[score["variant"] == RECOGNITION_VARIANT].set_index("GEOID")["score"]
    return score.rank(pct=True)


def _agreement(table: pd.DataFrame) -> pd.DataFrame:
    """Compare the two scales inside the product with the recognition rank.

    Inside one scenario the rank scale and the control keep the order of the relief,
    so they only differ once the dimension is multiplied with another one. The
    comparison uses the rank of the recognition score as a stand-in for the other
    dimensions (illustration until the index is built).
    """
    recognition = _recognition()
    rows = []
    for keys, g in table.dropna(subset=["scale_rank"]).groupby(
        ["scenario", "year", "variant"]
    ):
        r = g["GEOID"].map(recognition)
        by_rank = g["scale_rank"] * r
        by_p99 = g["scale_p99"] * r
        k = max(len(g) // 5, 1)
        top_rank = set(g.loc[by_rank.nlargest(k).index, "GEOID"])
        top_p99 = set(g.loc[by_p99.nlargest(k).index, "GEOID"])
        rows.append(
            {
                "scenario": keys[0],
                "year": keys[1],
                "variant": keys[2],
                "spearman": by_rank.corr(by_p99, method="spearman"),
                "top_fifth_shared": len(top_rank & top_p99),
                "top_fifth": k,
            }
        )
    return pd.DataFrame(rows)


def section_a_scale() -> pd.DataFrame:
    """Scale the relief and write the three tables."""
    table = pd.read_csv(TABLES / f"scenario_relief_{STATE}.csv", dtype={"GEOID": str})
    out = scale_relief(table, exclude=_few_buildings())
    out.to_csv(TABLES / f"relief_scaled_{STATE}.csv", index=False)
    _agreement(out).to_csv(TABLES / f"relief_scale_agreement_{STATE}.csv", index=False)
    worsened = (
        out.groupby(["scenario", "year", "variant"])
        .agg(worsened=("worsened", "sum"), no_relief=("no_relief", "sum"))
        .reset_index()
    )
    worsened.to_csv(TABLES / f"relief_worsened_{STATE}.csv", index=False)
    logging.info("tracts that worsen or keep their load:\n%s", worsened.to_string())
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_scale()
