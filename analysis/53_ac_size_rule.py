"""Size of the central air conditioner as a function of the floor area.

Run from the project root: ``python analysis/53_ac_size_rule.py``. It needs the
models of the scenarios (``scenario_models_<state>/bldg*/base.xml``, from
``43_scenario_runs.py``) and ``entry_cost_dwelling_<state>.parquet``
(``28_entry_cost.py``). It takes a few seconds.

Section A. The cooling capacity of the central air conditioners that the modeled
dwellings already have (sized by ResStock with the load calculation of the industry)
is fitted with a straight line of the floor area. The fit is checked with a five-fold
cross validation, by area bin, and the dwellings without cooling are compared with the
ones that have it. The intercept and the slope are the items
``central_ac_size_intercept_tons`` and ``central_ac_size_per_1000sqft_tons`` of the
table of costs of the package. Writes ``ac_size_rule_<state>.csv`` and
``ac_size_rule_bins_<state>.csv`` in ``data/results/tables``.
"""

import logging
import re

import numpy as np
import pandas as pd

import config

STATE = config.STATE.lower()
MODELS = config.INTERIM / f"scenario_models_{STATE}"
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
BTU_PER_TON = 12000.0
FOLDS = 5
SEED = 1


def central_capacities(buildings) -> pd.Series:
    """Cooling capacity in tons of the central air conditioner of each dwelling."""
    found = {}
    for b in buildings:
        text = (MODELS / f"bldg{int(b):07d}" / "base.xml").read_text(encoding="utf8")
        system = re.search(r"<CoolingSystem>.*?</CoolingSystem>", text, re.S)
        if not system or "central air conditioner" not in system.group(0):
            continue
        capacity = re.search(r"<CoolingCapacity>([\d.]+)<", system.group(0))
        if capacity:
            found[int(b)] = float(capacity.group(1)) / BTU_PER_TON
    return pd.Series(found, name="tons")


def section_a_size_rule() -> pd.DataFrame:
    """Fit and validate the size rule."""
    dwellings = pd.read_csv(MODELS / "dwellings.csv")
    area = (
        pd.read_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
        .drop_duplicates("bldg_id")
        .set_index("bldg_id")["floor_sqft"]
    )
    tons = central_capacities(dwellings.loc[~dwellings["no_cooling"], "bldg_id"])
    data = pd.concat([tons, area.rename("sqft")], axis=1, join="inner")
    x = data["sqft"].to_numpy() / 1000.0
    y = data["tons"].to_numpy()
    design = np.c_[np.ones(len(x)), x]
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ coef
    r2 = 1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(x)), FOLDS)
    cv = []
    for i, test in enumerate(folds):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        c = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        cv.append(float(np.sqrt(((y[test] - design[test] @ c) ** 2).mean())))
    bins = pd.cut(data["sqft"] / 1000.0, [0, 1, 1.5, 2, 2.5, 3, 10])
    by_bin = data.groupby(bins, observed=True)["tons"].describe(
        percentiles=[0.1, 0.5, 0.9]
    )
    by_bin.to_csv(TABLES / f"ac_size_rule_bins_{STATE}.csv")
    no_ac = area.loc[dwellings.loc[dwellings["no_cooling"], "bldg_id"]]
    out = pd.DataFrame(
        {
            "intercept_tons": [coef[0]],
            "slope_tons_per_1000sqft": [coef[1]],
            "dwellings": [len(data)],
            "r_squared": [r2],
            "rmse_tons": [float(np.sqrt((resid**2).mean()))],
            "cv_rmse_tons": [float(np.mean(cv))],
            "share_below_1_5_tons": [float((y < 1.5).mean())],
            "median_sqft_with_central_ac": [float(data["sqft"].median())],
            "median_sqft_without_cooling": [float(no_ac.median())],
            "dwellings_without_cooling": [len(no_ac)],
        }
    )
    out.to_csv(TABLES / f"ac_size_rule_{STATE}.csv", index=False)
    logging.info("size rule:\n%s", out.T.to_string())
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_size_rule()
