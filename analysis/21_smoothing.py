"""Smoothing of the load of the tracts toward an anchor (Fay and Herriot).

Run from the project root: ``python analysis/21_smoothing.py``. It needs
``19_energy_load.py`` (table by tract and household table), the Census counts of the
type of dwelling by tract (``02_housing_stock.py``) and what those scripts read.

Section A. Every measure of the load of ``tract_load_<state>.csv`` is moved toward an
anchor with the weight of each tract of :func:`utah_ejpi.smoothing.shrink_to_anchor`
(variance of sampling from the 95 percent interval of the tract; variance between tracts
by the method of moments over the tracts with ``config.MIN_BURDEN_BUILDINGS`` or more
modeled buildings). Three anchors: A, the state value of the measure; B, the value that
the tract would have if its dwellings were a sample of the state, with the income of the
tract assigned to the dwellings of the state at the same quantile of their own income
and the mean bill of each dwelling over the tracts where it appears; C, as B but with
the dwellings of the state weighted to the composition of the tract by type of dwelling
(tenure, year built and units in structure; counts of the Census). Shares are smoothed
on the logit scale and the mean score on the log scale. The value of the tract is
recomputed as the share of counted households times their mean score, and the smoothed
values are scaled so that they add up to the state total of the raw estimates. Writes
``data/processed/tract_load_smoothed_<state>.csv`` with the anchor and scale of
``config.SMOOTHING`` and ``data/results/tables/load_smoothing_<state>.csv``.

Section B. Validation by halves: the dwellings of each tract are split at random into
two halves; the estimate of one half, smoothed with each variant, is compared with the
raw estimate of the other half (an unbiased but noisy value of the same tract). The mean
squared difference ranks the variants (the noise of the second half is the same for all
of them); the share of tracts whose second half falls inside the 95 percent interval
of the first one should be near 0.83 when the intervals are well calibrated (two
estimates of the same noise). Writes
``data/results/tables/load_smoothing_validation_<state>.csv``.

Valid for Utah with the state as argument of the paths and files; the weights are
estimated with the tracts of Utah.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import housing_stock, resstock
from utah_ejpi import justice_distributive as jd
from utah_ejpi import smoothing as sm
from utah_ejpi import validation as val

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
MEASURES = {
    "share_counted": "logit",
    "mean_score_counted": "log",
    "severe_share": "logit",
    "only_cost": "logit",
    "only_comfort": "logit",
    "both": "logit",
    "at_limit_share": "logit",
    "moderate_share": "logit",
    "low_income_counted": "logit",
}
RESSTOCK = (
    config.RAW
    / "resstock"
    / "2025_amy2018_release_1"
    / f"metadata_annual_{STATE}"
    / f"{config.STATE}_upgrade0.parquet"
)


def _type_key(frame: pd.DataFrame) -> pd.Series:
    vintage = frame["vintage"].replace({"2020 or later": "2000 to 2019"})
    return frame["tenure"] + "|" + vintage + "|" + frame["building_type"].astype(str)


def _state_buildings(base: pd.DataFrame) -> pd.DataFrame:
    """One row per dwelling: mean bills over its tracts, native income, state weight."""
    scenarios = [c for c in base.columns if "|" in c]
    weight = base["weight"]
    by = base["building_id"]
    total = weight.groupby(by).sum()
    out = pd.DataFrame(
        {c: (base[c] * weight).groupby(by).sum() / total for c in scenarios}
    )
    for column in ("out_share", "cur_heating", "norm_heating", "occupants"):
        out[column] = base.groupby("building_id")[column].first()
    native = val.resstock_household_incomes(RESSTOCK)[
        ["building_id", "income", "weight"]
    ]
    native = native.rename(
        columns={"income": "income_native", "weight": "state_weight"}
    )
    out = out.reset_index().merge(native, on="building_id", how="inner")
    dwellings = resstock.build_resstock_dwellings(
        resstock.read_resstock_annual(RESSTOCK)
    )
    types = dwellings[["building_id", "tenure", "vintage", "building_type"]]
    out = out.merge(types, on="building_id", how="left")
    out["type"] = _type_key(out)
    out["GEOID"] = "state"
    return out


def _type_shares(types: pd.Series) -> pd.DataFrame:
    """Share of each type of dwelling in each tract (Census counts), by type present."""
    counts = housing_stock.acs_type_counts(
        housing_stock.read_acs_table(
            config.RAW / "acs" / "acs5_2024" / "B25127_tract_us.csv"
        ),
        config.STATE_FIPS,
    )
    counts["type"] = _type_key(counts)
    table = counts.pivot_table(
        index="GEOID", columns="type", values="estimate", aggfunc="sum", fill_value=0.0
    )
    table = table.reindex(columns=sorted(set(types)), fill_value=0.0)
    return table.div(table.sum(axis=1), axis=0)


def _anchors(base: pd.DataFrame, tract: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Measures of each tract under the three anchors, indexed by GEOID."""
    ld = importlib.import_module("19_energy_load")
    households = pd.read_parquet(config.INTERIM / f"load_households_{STATE}.parquet")
    state_value = jd.load_measures(households, severe_score=config.LOAD_SEVERE_SCORE)
    state = _state_buildings(base)
    shares = _type_shares(state["type"]).reindex(tract["GEOID"]).fillna(0.0)
    present = shares.columns.isin(set(state["type"]))
    shares = shares.loc[:, present]
    shares = shares.div(shares.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    type_code = pd.Categorical(state["type"], categories=list(shares.columns)).codes
    type_total = state.groupby("type")["state_weight"].transform("sum").to_numpy()
    within = state["state_weight"].to_numpy() / type_total
    incomes = {g: d for g, d in base[["GEOID", "income", "weight"]].groupby("GEOID")}
    rows_b, rows_c = [], []
    for geoid in tract["GEOID"]:
        d = incomes[geoid]
        s = state.copy()
        s["income"] = jd.map_income_by_quantile(
            s["income_native"].to_numpy(),
            s["state_weight"].to_numpy(),
            d["income"].to_numpy(),
            d["weight"].to_numpy(),
        )
        s["weight"] = s["state_weight"]
        table = ld._scored(s)
        severe = config.LOAD_SEVERE_SCORE
        rows_b.append({"GEOID": geoid, **jd.load_measures(table, severe).to_dict()})
        share = shares.loc[geoid].to_numpy()
        valid = type_code >= 0
        table = table.assign(weight=np.where(valid, share[type_code] * within, 0.0))
        rows_c.append({"GEOID": geoid, **jd.load_measures(table, severe).to_dict()})
    return {
        "A": pd.DataFrame(
            {"GEOID": tract["GEOID"], **{k: float(v) for k, v in state_value.items()}}
        ).set_index("GEOID"),
        "B": pd.DataFrame(rows_b).set_index("GEOID"),
        "C": pd.DataFrame(rows_c).set_index("GEOID"),
    }


def _smooth(
    tract: pd.DataFrame,
    anchors: dict[str, pd.DataFrame],
    anchor: str,
    scaled: bool,
    fit: np.ndarray,
) -> tuple[pd.DataFrame, list[dict]]:
    """Smoothed center, interval and weight of every measure with one anchor."""
    out = pd.DataFrame({"GEOID": tract["GEOID"].to_numpy()})
    summary = []
    for name, scale in MEASURES.items():
        y = tract[name].to_numpy(float)
        lo = tract[f"{name}_low"].to_numpy(float)
        hi = tract[f"{name}_high"].to_numpy(float)
        a = anchors[anchor][name].reindex(tract["GEOID"]).to_numpy(float)
        res, s2 = sm.shrink_to_anchor(
            y, lo, hi, a, fit=fit, transform=scale if scaled else "none"
        )
        for col in ("center", "low", "high", "weight"):
            out[f"{name}_{col}"] = res[col].to_numpy()
        ok = fit & np.isfinite(y) & np.isfinite(a)
        summary.append(
            {
                "measure": name,
                "anchor": anchor,
                "scaled": scaled,
                "between_variance": s2,
                "mean_squared_distance": float(np.mean((y[ok] - a[ok]) ** 2)),
                "mean_weight": float(res["weight"][fit].mean()),
                "tracts_weight_below_half": float((res["weight"][fit] < 0.5).mean()),
            }
        )
    value = out["share_counted_center"] * out["mean_score_counted_center"]
    shift = value - tract["load_value"].to_numpy(float)
    out["load_value_center"] = value
    out["load_value_low"] = tract["load_value_low"].to_numpy(float) + shift
    out["load_value_high"] = tract["load_value_high"].to_numpy(float) + shift
    return out, summary


def _benchmark(
    smoothed: pd.DataFrame, tract: pd.DataFrame, households: np.ndarray
) -> pd.DataFrame:
    """Scale each smoothed measure so that the state total is the one of the raw."""
    out = smoothed.copy()
    ok = ~tract["few_buildings"].to_numpy(bool)
    for name in [*MEASURES, "load_value"]:
        raw = tract[name].to_numpy(float)
        mask = ok & np.isfinite(raw)
        target = float(np.sum(raw[mask] * households[mask]))
        center = np.where(mask, out[f"{name}_center"].to_numpy(float), np.nan)
        scaled, low, high = sm.benchmark_to_total(
            center,
            households,
            target,
            (out[f"{name}_low"].to_numpy(float), out[f"{name}_high"].to_numpy(float)),
        )
        factor = np.nansum(scaled[mask]) / np.nansum(center[mask])
        out[f"{name}_center"] = out[f"{name}_center"].to_numpy(float) * factor
        out[f"{name}_low"] = low
        out[f"{name}_high"] = high
    return out


def section_a_smoothing() -> pd.DataFrame:
    """Smooth the measures with the three anchors and write the tables."""
    ld = importlib.import_module("19_energy_load")
    base = ld._base_households()
    tract = pd.read_csv(PROCESSED / f"tract_load_{STATE}.csv", dtype={"GEOID": str})
    households = (
        pd.read_parquet(config.INTERIM / f"load_households_{STATE}.parquet")
        .groupby("GEOID")["weight"]
        .sum()
        .reindex(tract["GEOID"])
        .to_numpy()
    )
    fit = ~tract["few_buildings"].to_numpy(bool)
    anchors = _anchors(base, tract)
    summary = []
    chosen = None
    for anchor in ("A", "B", "C"):
        for scaled in (False, True):
            result, rows = _smooth(tract, anchors, anchor, scaled, fit)
            summary += rows
            if (anchor, scaled) == (
                config.SMOOTHING["anchor"],
                config.SMOOTHING["scaled"],
            ):
                chosen = result
    table = pd.DataFrame(summary)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"load_smoothing_{STATE}.csv", index=False)
    logging.info("smoothing, anchors and scales:\n%s", table.round(4).to_string())
    smoothed = _benchmark(chosen, tract, households)
    out = tract.merge(smoothed, on="GEOID", suffixes=("", "_smooth"))
    out.to_csv(PROCESSED / f"tract_load_smoothed_{STATE}.csv", index=False)
    keep = (~out["few_buildings"].astype(bool)).to_numpy()
    raw = out.loc[keep, "load_value"]
    new = out.loc[keep, "load_value_center"]
    top_raw = raw >= raw.quantile(0.8)
    logging.info(
        "load value with %s: spearman with raw %.3f, top-fifth overlap %.3f, spread "
        "p10-p90 raw %.3f smoothed %.3f; state mean raw %.4f smoothed %.4f; "
        "largest change %.3f",
        config.SMOOTHING,
        raw.corr(new, method="spearman"),
        (top_raw & (new >= new.quantile(0.8))).sum() / top_raw.sum(),
        raw.quantile(0.9) - raw.quantile(0.1),
        new.quantile(0.9) - new.quantile(0.1),
        np.average(raw, weights=households[keep]),
        np.average(new, weights=households[keep]),
        float((new - raw).abs().max()),
    )
    return out


def section_b_validation(repetitions: int = 5, min_buildings: int = 60) -> None:
    """Compare the variants with the other half of each tract."""
    ld = importlib.import_module("19_energy_load")
    base = ld._base_households()
    tract = pd.read_csv(PROCESSED / f"tract_load_{STATE}.csv", dtype={"GEOID": str})
    households = pd.read_parquet(config.INTERIM / f"load_households_{STATE}.parquet")
    anchors = _anchors(base, tract)
    eligible = tract.loc[tract["buildings"] >= min_buildings, "GEOID"]
    names = [*MEASURES, "load_value"]
    rng = np.random.default_rng(config.INDICATOR_SEED)
    rows, coverage = [], []
    for repetition in range(repetitions):
        picked = households[households["GEOID"].isin(eligible)].copy()
        unit = picked[KEYS].drop_duplicates()
        unit["half"] = rng.integers(0, 2, len(unit))
        picked = picked.merge(unit, on=KEYS)
        halves = {
            h: jd.tract_load(
                picked[picked["half"] == h],
                severe_score=config.LOAD_SEVERE_SCORE,
                min_buildings=1,
                draws=100,
                seed=repetition,
            )
            .set_index("GEOID")
            .reindex(eligible)
            .reset_index()
            for h in (0, 1)
        }
        for first, second in ((0, 1), (1, 0)):
            est, other = halves[first], halves[second]
            fit = np.ones(len(est), bool)
            truth = {m: other[m].to_numpy(float) for m in names}
            variants = {"raw": est}
            for anchor in ("A", "B", "C"):
                for scaled in (False, True):
                    smoothed, _ = _smooth(est, anchors, anchor, scaled, fit)
                    variants[f"{anchor}{'_scaled' if scaled else ''}"] = smoothed
            for variant, frame in variants.items():
                for name in names:
                    column = name if variant == "raw" else f"{name}_center"
                    y = frame[column].to_numpy(float)
                    ok = np.isfinite(y) & np.isfinite(truth[name])
                    rows.append(
                        {
                            "repetition": repetition,
                            "variant": variant,
                            "measure": name,
                            "mse": float(np.mean((y[ok] - truth[name][ok]) ** 2)),
                        }
                    )
            lo = est["load_value_low"].to_numpy(float)
            hi = est["load_value_high"].to_numpy(float)
            t = truth["load_value"]
            ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(t)
            coverage.append(float(np.mean((t[ok] >= lo[ok]) & (t[ok] <= hi[ok]))))
    result = (
        pd.DataFrame(rows).groupby(["measure", "variant"], as_index=False)["mse"].mean()
    )
    raw = result[result["variant"] == "raw"].set_index("measure")["mse"]
    result["mse_relative_to_raw"] = result["mse"] / result["measure"].map(raw)
    result["coverage_of_other_half"] = float(np.mean(coverage))
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / f"load_smoothing_validation_{STATE}.csv", index=False)
    wide = result.pivot(
        index="measure", columns="variant", values="mse_relative_to_raw"
    )
    logging.info(
        "mean squared difference with the other half, relative to the raw estimate "
        "(%d tracts with %d or more buildings):\n%s\ncoverage of the other half by "
        "the 95 percent interval: %.3f (about 0.83 if calibrated)",
        len(eligible),
        min_buildings,
        wide.round(3).to_string(),
        float(np.mean(coverage)),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_b_validation()
    section_a_smoothing()
