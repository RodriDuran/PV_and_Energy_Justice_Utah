"""Smoothing of the rooftop potential of the tracts toward an anchor (Fay and Herriot).

Run from the project root: ``python analysis/22_smoothing_pv.py``. It needs the outputs
of ``20_rooftop_pv.py`` (table by tract, the dwellings of every repetition and the
inputs of every dwelling) and what that script reads.

Section A. The measures of ``tract_pv_<state>.csv`` (share of households without a
usable roof, mean capacity, mean annual generation and coverage of the consumption) are
moved toward an anchor with the weight of each tract of
:func:`utah_ejpi.smoothing.shrink_to_anchor`, as in ``21_smoothing.py``. Two anchors: A,
the state value of the measure; B, the value that the tract would have if its dwellings
were a sample of the state, with the hourly energy per square meter of module of its own
pixel (the energy that arrives at the tract is a known, real difference between tracts;
the roofs and consumption of the dwellings are not). The smoothed values are scaled so
that they add up to the state total of the raw estimates. Writes
``data/processed/tract_pv_smoothed_<state>.csv`` and
``data/results/tables/pv_smoothing_<state>.csv``.

Section B. Validation by halves, as in ``21_smoothing.py``: the dwellings of each tract
are split at random into two halves and the smoothed estimate of one is compared with
the raw estimate of the other. Writes
``data/results/tables/pv_smoothing_validation_<state>.csv``.

Valid for Utah with the state as argument of the paths and files.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import rooftop_pv as rpv
from utah_ejpi import smoothing as sm
from utah_ejpi import validation as val

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
MEASURES = ["no_roof_share", "mean_capacity_kw", "mean_annual_kwh", "coverage"]
RESSTOCK = (
    config.RAW
    / "resstock"
    / "2025_amy2018_release_1"
    / f"metadata_annual_{STATE}"
    / f"{config.STATE}_upgrade0.parquet"
)


def _anchors(tract: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Measures of each tract under the two anchors, indexed by GEOID."""
    pv = importlib.import_module("20_rooftop_pv")
    inputs = pd.read_parquet(config.INTERIM / f"pv_dwelling_inputs_{STATE}.parquet")
    state = (
        inputs.groupby("building_id")[
            ["roof_area_m2", "flat", "size_class", "consumption_kwh"]
        ]
        .first()
        .reset_index()
    )
    native = val.resstock_household_incomes(RESSTOCK)[["building_id", "weight"]]
    state = state.merge(native, on="building_id", how="inner")
    state["GEOID"] = "state"
    site = inputs.groupby("GEOID")["site_id"].first()
    yields = pv._site_yields(sorted(site.unique()), rpv.ORIENTATION_SHARES)
    repetitions = config.PV_REALIZATIONS
    rows_b = []
    for geoid in tract["GEOID"]:
        s = state.assign(site_id=site[geoid])
        parts = [pv._potential(s, yields, r) for r in range(repetitions)]
        rows_b.append(
            {
                "GEOID": geoid,
                **pd.DataFrame([pv._state(p) for p in parts]).mean().to_dict(),
            }
        )
    everyone = pd.read_parquet(config.INTERIM / f"pv_dwellings_{STATE}.parquet")
    state_value = pd.DataFrame(
        [pv._state(g) for _, g in everyone.groupby("repetition")]
    ).mean()
    return {
        "A": pd.DataFrame(
            {"GEOID": tract["GEOID"], **{k: float(v) for k, v in state_value.items()}}
        ).set_index("GEOID"),
        "B": pd.DataFrame(rows_b).set_index("GEOID"),
    }


def _smooth(
    tract: pd.DataFrame,
    anchors: dict[str, pd.DataFrame],
    anchor: str,
    fit: np.ndarray,
) -> tuple[pd.DataFrame, list[dict]]:
    out = pd.DataFrame({"GEOID": tract["GEOID"].to_numpy()})
    summary = []
    for name in MEASURES:
        y = tract[name].to_numpy(float)
        lo = tract[f"{name}_low"].to_numpy(float)
        hi = tract[f"{name}_high"].to_numpy(float)
        a = anchors[anchor][name].reindex(tract["GEOID"]).to_numpy(float)
        res, s2 = sm.shrink_to_anchor(y, lo, hi, a, fit=fit)
        for col in ("center", "low", "high", "weight"):
            out[f"{name}_{col}"] = res[col].to_numpy()
        ok = fit & np.isfinite(y) & np.isfinite(a)
        summary.append(
            {
                "measure": name,
                "anchor": anchor,
                "between_variance": s2,
                "mean_squared_distance": float(np.mean((y[ok] - a[ok]) ** 2)),
                "mean_weight": float(res["weight"][fit].mean()),
                "tracts_weight_below_half": float((res["weight"][fit] < 0.5).mean()),
            }
        )
    return out, summary


def section_a_smoothing() -> pd.DataFrame:
    """Smooth the measures with both anchors and write the tables."""
    tract = pd.read_csv(PROCESSED / f"tract_pv_{STATE}.csv", dtype={"GEOID": str})
    households = (
        pd.read_parquet(config.INTERIM / f"load_households_{STATE}.parquet")
        .groupby("GEOID")["weight"]
        .sum()
        .reindex(tract["GEOID"])
        .to_numpy()
    )
    fit = ~tract["few_buildings"].to_numpy(bool)
    anchors = _anchors(tract)
    summary = []
    chosen = None
    for anchor in ("A", "B"):
        result, rows = _smooth(tract, anchors, anchor, fit)
        summary += rows
        if anchor == "B":
            chosen = result
    table = pd.DataFrame(summary)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"pv_smoothing_{STATE}.csv", index=False)
    logging.info("smoothing of the potential:\n%s", table.round(4).to_string())
    ok = fit
    out = chosen.copy()
    for name in MEASURES:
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
        out[f"{name}_low"], out[f"{name}_high"] = low, high
    merged = tract.merge(out, on="GEOID", suffixes=("", "_smooth"))
    merged.to_csv(PROCESSED / f"tract_pv_smoothed_{STATE}.csv", index=False)
    for name in MEASURES:
        raw = merged.loc[ok, name]
        new = merged.loc[ok, f"{name}_center"]
        logging.info(
            "%s: spearman with raw %.3f, spread p10-p90 raw %.3f smoothed %.3f, "
            "state mean raw %.4f smoothed %.4f",
            name,
            raw.corr(new, method="spearman"),
            raw.quantile(0.9) - raw.quantile(0.1),
            new.quantile(0.9) - new.quantile(0.1),
            np.average(raw, weights=households[ok]),
            np.average(new, weights=households[ok]),
        )
    return merged


def section_b_validation(repetitions: int = 5, min_buildings: int = 60) -> None:
    """Compare the variants with the other half of each tract."""
    tract = pd.read_csv(PROCESSED / f"tract_pv_{STATE}.csv", dtype={"GEOID": str})
    dwellings = pd.read_parquet(config.INTERIM / f"pv_dwellings_{STATE}.parquet")
    anchors = _anchors(tract)
    eligible = tract.loc[tract["buildings"] >= min_buildings, "GEOID"]
    rng = np.random.default_rng(config.INDICATOR_SEED)
    rows, coverage = [], []
    for repetition in range(repetitions):
        picked = dwellings[
            (dwellings["repetition"] == repetition % config.PV_REALIZATIONS)
            & dwellings["GEOID"].isin(eligible)
        ].copy()
        unit = picked[KEYS].drop_duplicates()
        unit["half"] = rng.integers(0, 2, len(unit))
        picked = picked.merge(unit, on=KEYS)
        halves = {
            h: rpv.tract_pv_summary(
                picked[picked["half"] == h], min_buildings=1, draws=100, seed=repetition
            )
            .set_index("GEOID")
            .reindex(eligible)
            .reset_index()
            for h in (0, 1)
        }
        for first, second in ((0, 1), (1, 0)):
            est, other = halves[first], halves[second]
            fit = np.ones(len(est), bool)
            variants = {"raw": est}
            for anchor in ("A", "B"):
                variants[anchor], _ = _smooth(est, anchors, anchor, fit)
            for variant, frame in variants.items():
                for name in MEASURES:
                    column = name if variant == "raw" else f"{name}_center"
                    y = frame[column].to_numpy(float)
                    t = other[name].to_numpy(float)
                    ok = np.isfinite(y) & np.isfinite(t)
                    rows.append(
                        {
                            "variant": variant,
                            "measure": name,
                            "mse": float(np.mean((y[ok] - t[ok]) ** 2)),
                        }
                    )
            lo = est["mean_annual_kwh_low"].to_numpy(float)
            hi = est["mean_annual_kwh_high"].to_numpy(float)
            t = other["mean_annual_kwh"].to_numpy(float)
            ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(t)
            coverage.append(float(np.mean((t[ok] >= lo[ok]) & (t[ok] <= hi[ok]))))
    result = (
        pd.DataFrame(rows).groupby(["measure", "variant"], as_index=False)["mse"].mean()
    )
    raw = result[result["variant"] == "raw"].set_index("measure")["mse"]
    result["mse_relative_to_raw"] = result["mse"] / result["measure"].map(raw)
    result["coverage_of_other_half"] = float(np.mean(coverage))
    TABLES.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES / f"pv_smoothing_validation_{STATE}.csv", index=False)
    wide = result.pivot(
        index="measure", columns="variant", values="mse_relative_to_raw"
    )
    logging.info(
        "mean squared difference with the other half, relative to the raw estimate "
        "(%d tracts with %d or more buildings):\n%s\ncoverage of the other half by "
        "the 95 percent interval of the annual generation: %.3f (about 0.83 if "
        "calibrated)",
        len(eligible),
        min_buildings,
        wide.round(3).to_string(),
        float(np.mean(coverage)),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_b_validation()
    section_a_smoothing()
