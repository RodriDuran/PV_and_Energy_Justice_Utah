"""Recognition dimension: non-energy deprivation of the households of each tract.

Run from the project root: ``python analysis/39_recognition.py``. It needs the tables of
the American Community Survey 2020-2024 by tract (``config.DOWNLOAD_ACS``) and the load
of the tracts (``19_energy_load.py``, for the list of tracts). It takes a minute.

Section A. The six variables of the component of non-energy deprivation (plan of
2026-12-08, component 1), each one a proportion over the universe of its own table
with its margin of error (cells checked against the labels of the Census interface on
2026-12-08): unemployment (unemployed over civilian labor force, B23025), no high school
(population of 25 or more without a diploma, B15003), disability (B18101), older
householders living alone over the nonfamily households (B11010), single mothers with
children under 18 over the families (B11003) and crowding (more than one person per
room, B25014). Writes ``recognition_variables_<state>.csv`` (one row per tract and
variable).

Section B. The score of each tract, mean of the percentile ranks of its variables, in
two variants that are still to be decided by the author: with the six variables, and
without the older persons living alone, which correlates with the others in the opposite
direction in Utah. Each score is repeated ``config.RECOGNITION_DRAWS`` times with the
proportions redrawn within their margins of error. Writes
``recognition_score_<state>.csv`` (score, 5th and 95th percentile of the repetitions,
by variant) and ``recognition_quality_<state>.csv`` (stability of the score and
internal consistency).
"""

import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import justice_recognition as jr

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
ACS = config.RAW / "acs" / "acs5_2024"
VARIABLES = {
    "unemployment": ("B23025", [5], [3]),
    "no_high_school": ("B15003", list(range(2, 17)), [1]),
    "disability": ("B18101", [4, 7, 10, 13, 16, 19, 23, 26, 29, 32, 35, 38], [1]),
    "elderly_alone": ("B11010", [5, 12], [1]),
    "single_mother": ("B11003", [16], [1]),
    "crowding": ("B25014", [5, 6, 7, 11, 12, 13], [1]),
}
VARIANTS = {
    "six_variables": list(VARIABLES),
    "five_without_elderly_alone": [v for v in VARIABLES if v != "elderly_alone"],
}


def _tracts() -> pd.Index:
    load = pd.read_csv(config.ROOT / "data" / "processed" / f"tract_load_{STATE}.csv")
    return pd.Index(load["GEOID"].astype(str), name="GEOID")


def _cells(table: str, numbers: list[int]) -> list[str]:
    """Names of the variables of a table from the numbers of its cells."""
    return [f"{table}_{c:03d}" for c in numbers]


def section_a_variables(tracts: pd.Index) -> dict[str, pd.DataFrame]:
    """Share, margin of error and quality of each variable in every tract."""
    out = {}
    for name, (table, numerator, denominator) in VARIABLES.items():
        long = pd.read_csv(ACS / f"{table}_tract_us.csv", dtype={"GEOID": str})
        long = long[long["GEOID"].isin(tracts)]
        est = long.pivot(index="GEOID", columns="variable", values="estimate")
        moe = long.pivot(index="GEOID", columns="variable", values="moe")
        out[name] = jr.proportion_with_moe(
            est.reindex(tracts),
            moe.reindex(tracts),
            _cells(table, numerator),
            _cells(table, denominator),
        )
        logging.info(
            "%s: mean share %.3f, median CV %.1f %%",
            name,
            out[name]["share"].mean(),
            np.nanmedian(out[name]["cv"]),
        )
    long = pd.concat(
        [v.assign(variable=k).reset_index() for k, v in out.items()], ignore_index=True
    )
    long.to_csv(TABLES / f"recognition_variables_{STATE}.csv", index=False)
    return out


def section_b_score(variables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Score by tract and variant, with the repetitions within the margins of error."""
    shares = pd.DataFrame({k: v["share"] for k, v in variables.items()})
    moes = pd.DataFrame({k: v["moe"] for k, v in variables.items()})
    rows, quality = [], []
    for name, columns in VARIANTS.items():
        central = jr.component_score(shares[columns])
        draws = jr.draw_scores(
            shares[columns],
            moes[columns],
            config.RECOGNITION_DRAWS,
            config.RECOGNITION_SEED,
        )
        rows.append(
            pd.DataFrame(
                {
                    "GEOID": shares.index,
                    "variant": name,
                    "score": central.to_numpy(),
                    "p05": draws.quantile(0.05).to_numpy(),
                    "p95": draws.quantile(0.95).to_numpy(),
                }
            )
        )
        measures = jr.stability(central, draws)
        quality.append(
            {
                "variant": name,
                "variables": len(columns),
                "cronbach_alpha": jr.cronbach_alpha(shares[columns]),
                **measures,
            }
        )
    score = pd.concat(rows, ignore_index=True)
    score.to_csv(TABLES / f"recognition_score_{STATE}.csv", index=False)
    table = pd.DataFrame(quality)
    table.to_csv(TABLES / f"recognition_quality_{STATE}.csv", index=False)
    logging.info("quality of the score:\n%s", table.round(3).to_string(index=False))
    return score


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tracts = _tracts()
    section_b_score(section_a_variables(tracts))
