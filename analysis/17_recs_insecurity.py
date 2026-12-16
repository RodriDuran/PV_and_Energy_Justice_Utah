"""Reported energy insecurity predicted from the RECS, by tract.

Run from the project root: ``python analysis/17_recs_insecurity.py``. It needs the
2020 RECS file (``config.RECS_FILE``), the incomes calibrated to the Census table
(``14_energy_burden.py``), the annual bills (``12_energy_cost.py``) and the tables
of indicators of ``15_comfort_indicators.py``.

Section A. Logistic models of three reported outcomes (reducing or forgoing basic
necessities because of the energy bill, at any frequency and at least in some months;
keeping the home at an unhealthy temperature) on characteristics that the modeled
dwellings also have, with and without income. Quality: area under the curve of
predictions made for households that the model did not see (5 folds), with an interval
from resampling households, and the observed against the predicted share for the
households of the state. Writes ``recs_insecurity_models_<state>.csv`` and
``recs_insecurity_coefficients_<state>.csv`` in ``data/results/tables``.

Section B. The models fitted with every household of the country are applied to the
modeled dwellings (income calibrated to the Census table, modeled annual bill). By
tract: the mean probability, with an interval from resampling the dwellings. Writes
``data/processed/tract_insecurity_<state>.csv``.

Section C. Comparison across tracts of the probability with the other indicators
(rank correlation, overlap of the fifth of the tracts with the highest value) and
with the characteristics of the tracts. Writes
``recs_insecurity_comparison_<state>.csv``.

The probability is a statistical prediction from a national survey of 2020 applied to
the dwellings of 2018; it is not a measurement in the state.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import energy_insecurity as ei
from utah_ejpi import justice_distributive as jd

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
PROCESSED = config.ROOT / "data" / "processed"
MODELS = [(False, "noincome"), (True, "income")]
MAIN = ("basic_any", "basic_frequent", "unhealthy_any")


def _fit_all() -> tuple[pd.DataFrame, dict]:
    recs = ei.read_recs_insecurity(config.RECS_FILE)
    models = {}
    rows, coefficients = [], []
    for with_income, tag in MODELS:
        x = ei.design_matrix(recs, with_income)
        for outcome in MAIN:
            y = recs[outcome].to_numpy()
            w = recs["weight"].to_numpy()
            model = ei.fit_logistic(x, y, w)
            models[(outcome, tag)] = (with_income, model)
            scores = ei.cross_validated_scores(x, y, w, seed=config.INDICATOR_SEED)
            auc, low, high = ei.auc_interval(
                y, scores, w, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
            )
            utah = (recs["state"] == config.STATE).to_numpy()
            rows.append(
                {
                    "outcome": outcome,
                    "model": tag,
                    "households": len(recs),
                    "share_observed": np.average(y, weights=w),
                    "share_predicted": np.average(scores, weights=w),
                    "auc": auc,
                    "auc_low": low,
                    "auc_high": high,
                    "state_households": int(utah.sum()),
                    "state_share_observed": np.average(y[utah], weights=w[utah]),
                    "state_share_predicted": np.average(scores[utah], weights=w[utah]),
                }
            )
            for column, beta in zip(model["columns"], model["beta"], strict=True):
                coefficients.append(
                    {
                        "outcome": outcome,
                        "model": tag,
                        "term": column,
                        "coefficient_standardized": beta,
                    }
                )
            logging.info(
                "%s %s: AUC %.3f (%.3f-%.3f), share observed %.3f predicted %.3f, "
                "state %.3f vs %.3f",
                outcome,
                tag,
                auc,
                low,
                high,
                rows[-1]["share_observed"],
                rows[-1]["share_predicted"],
                rows[-1]["state_share_observed"],
                rows[-1]["state_share_predicted"],
            )
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        TABLES / f"recs_insecurity_models_{STATE}.csv", index=False
    )
    pd.DataFrame(coefficients).to_csv(
        TABLES / f"recs_insecurity_coefficients_{STATE}.csv", index=False
    )
    return pd.DataFrame(rows), models


def _modeled_households() -> pd.DataFrame:
    comfort = importlib.import_module("15_comfort_indicators")
    dwellings = comfort._dwellings()
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    dwellings = dwellings.merge(ei.resstock_predictors(path), on="building_id")
    calibrated = pd.read_parquet(config.INTERIM / f"calibrated_incomes_{STATE}.parquet")
    rows = calibrated.merge(dwellings, on=["GEOID", "building_id"], how="inner")
    rows["weight"] = rows["weight"] * rows["fraction"]
    rows["persons"] = rows["occupants"].clip(upper=6).astype(float)
    return rows


def section_a_and_b() -> pd.DataFrame:
    """Fit the models, apply them to the modeled dwellings and write by tract."""
    summary, models = _fit_all()
    rows = _modeled_households()
    specs = {}
    for (outcome, tag), (with_income, model) in models.items():
        name = f"insecurity_{outcome}_{tag}"
        rows[name] = ei.predict_logistic(model, ei.design_matrix(rows, with_income))
        specs[name] = (name, None)
        logging.info(
            "%s: modeled households %.3f",
            name,
            np.average(rows[name], weights=rows["weight"]),
        )
    out = jd.resampled_ratios(
        rows, specs, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
    )
    burden = pd.read_csv(PROCESSED / f"tract_burden_{STATE}.csv", dtype={"GEOID": str})
    out = out.merge(burden[["GEOID", "buildings", "few_buildings"]], on="GEOID")
    out.to_csv(PROCESSED / f"tract_insecurity_{STATE}.csv", index=False)
    return out


def section_c_comparison(insecurity: pd.DataFrame) -> None:
    """Rank correlation and overlap of the top fifth with the other indicators."""
    burden, indicators, gap = (
        pd.read_csv(PROCESSED / f"tract_{name}_{STATE}.csv", dtype={"GEOID": str})
        for name in ("burden", "indicators", "gap_cost")
    )
    table = (
        insecurity[~insecurity["few_buildings"].astype(bool)]
        .merge(
            burden[
                [
                    "GEOID",
                    "over_6_modeled_calibrated",
                    "over_10_modeled_calibrated",
                    "poor_residual_modeled_calibrated",
                    "poor_highcost_modeled_calibrated",
                ]
            ],
            on="GEOID",
        )
        .merge(
            indicators[
                [
                    "GEOID",
                    "comfort_deficit",
                    "underdemand_thermal_50",
                    "inefficient_dwelling",
                ]
            ],
            on="GEOID",
        )
        .merge(gap[["GEOID", "subgasto_share_of_income"]], on="GEOID")
    )
    others = [
        "over_6_modeled_calibrated",
        "over_10_modeled_calibrated",
        "poor_residual_modeled_calibrated",
        "poor_highcost_modeled_calibrated",
        "comfort_deficit",
        "underdemand_thermal_50",
        "inefficient_dwelling",
        "subgasto_share_of_income",
    ]
    rows = []
    for name in [c for c in insecurity.columns if c.startswith("insecurity_")]:
        if name.endswith(("_low", "_high")):
            continue
        top = table[name] >= table[name].quantile(0.8)
        for other in others:
            top_other = table[other] >= table[other].quantile(0.8)
            rows.append(
                {
                    "insecurity": name,
                    "indicator": other,
                    "tracts": len(table),
                    "spearman": table[name].corr(table[other], method="spearman"),
                    "top_fifth_overlap": float((top & top_other).sum() / top.sum()),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / f"recs_insecurity_comparison_{STATE}.csv", index=False)
    main = result[result["insecurity"] == "insecurity_basic_any_noincome"]
    for _, r in main.iterrows():
        logging.info(
            "no income vs %s: rho %.2f, overlap %.2f",
            r["indicator"],
            r["spearman"],
            r["top_fifth_overlap"],
        )
    noinc = table["insecurity_basic_any_noincome"]
    inc = table["insecurity_basic_any_income"]
    logging.info("with income vs without: rho %.2f", noinc.corr(inc, method="spearman"))
    width = (
        table["insecurity_basic_any_noincome_high"]
        - table["insecurity_basic_any_noincome_low"]
    )
    logging.info(
        "interval width median %.3f, spread p10-p90 of tracts %.3f",
        width.median(),
        noinc.quantile(0.9) - noinc.quantile(0.1),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tracts = section_a_and_b()
    section_c_comparison(tracts)
