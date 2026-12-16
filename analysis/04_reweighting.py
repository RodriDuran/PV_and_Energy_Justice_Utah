"""Reweight the modeled dwellings to several Census tables, tract by tract.

Run from the project root: ``python analysis/04_reweighting.py``. It needs the
results of ``02_housing_stock.py`` and the Census tables of ``01_download_data.py``.

Four nested variants are fitted: the types of dwelling alone, then adding the heating
fuel, the bedrooms and the household size. For each one the dwelling weights of every
tract and the diagnostics of the fitting are saved in ``data/interim/``, and the energy
per tract and the comparisons with the other sources in ``data/results/tables/``.

``adopt_weights`` writes the weights of the variant of ``config.STOCK_METHOD``
(``"type_fuel"``: the types and the heating fuel of the Census) as the types and
donors that the next scripts read (``tract_type_weights_<state>.csv`` and
``tract_type_donors_<state>.csv``); the ones of the base method are kept with the
suffix ``_base`` and the method in use is written in ``stock_method_<state>.txt``.
"""

import logging

import numpy as np
import pandas as pd

import climate_fit
import config
from utah_ejpi import energy_requirement as er
from utah_ejpi import housing_stock, resstock, validation
from utah_ejpi.utils import validate_table

STATE_FIPS = config.STATE_FIPS
STATE = config.STATE.lower()
VARIANTS = {
    "type": housing_stock.REWEIGHT_SETS[:1],
    "type_fuel": housing_stock.REWEIGHT_SETS[:2],
    "type_fuel_bedrooms": housing_stock.REWEIGHT_SETS[:3],
    "type_fuel_bedrooms_size": housing_stock.REWEIGHT_SETS,
}


def _composition_path(name: str, table: str, scope: str):
    """File of a Census table of composition.

    The heating fuel of the baseline year is the one of the 2014-2018 survey moved to
    the 2020 tracts (``config.ACS_BASELINE_YEAR``), because the fuel mix changed
    between the surveys (the share of gas fell and the one of electricity rose) and
    the energy of the baseline year is compared with the sales of 2018; the other
    tables are those of the survey ending in ``config.ACS_YEAR``.
    """
    if name == "heating_fuel":
        return (
            config.INTERIM
            / f"acs5_{config.ACS_BASELINE_YEAR}_tracts2020"
            / f"{table}_tract_{STATE}.csv"
        )
    return (
        config.RAW
        / "acs"
        / f"acs5_{config.ACS_YEAR}"
        / f"{table}_tract_{STATE if scope == 'state' else scope}.csv"
    )


def _read_inputs():
    raw, interim = config.RAW, config.INTERIM
    dwellings = resstock.build_resstock_dwellings(
        resstock.read_resstock_annual(
            raw
            / "resstock"
            / "2025_amy2018_release_1"
            / f"metadata_annual_{STATE}"
            / f"{config.STATE}_upgrade0.parquet"
        )
    )
    counts = housing_stock.acs_type_counts(
        housing_stock.read_acs_table(raw / "acs" / "acs5_2024" / "B25127_tract_us.csv"),
        STATE_FIPS,
    )
    composition = {
        name: validation.observed_composition(
            housing_stock.read_acs_table(_composition_path(name, table, scope)),
            name,
            STATE_FIPS,
        )
        for name, (table, scope) in config.COMPOSITION_TABLES.items()
    }
    shares = pd.read_csv(
        interim / f"tract_puma_share_{STATE}.csv", dtype={"GEOID": str}
    )
    master = pd.read_csv(interim / f"tract_master_{STATE}.csv", dtype=str)
    rank = pd.read_csv(
        interim / f"puma_climate_rank_{STATE}.csv",
        dtype={"GEOID": str, "resstock_puma": str},
    )
    degree_days = pd.read_csv(
        interim / f"climate_degree_days_{STATE}.csv", dtype={"id": str}
    )
    return dwellings, counts, composition, shares, master, rank, degree_days


def run() -> None:
    """Fit the four variants and compare them with the base method and the others."""
    dwellings, counts, composition, shares, master, rank, degree_days = _read_inputs()
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    heating = climate_fit.fit_sensitivity("heating", dwellings, degree_days)
    cooling = climate_fit.fit_sensitivity("cooling", dwellings, degree_days)
    recs = validation.read_recs(
        config.RAW / "recs_2020" / "recs2020_public_v7.csv", config.STATE
    )
    lead = validation.read_lead_tract_means(
        config.RAW / "lead_2022" / f"{config.STATE}-2022-LEAD-data.zip",
        f"{config.STATE} AMI Census Tracts 2022.csv",
    )
    lace = pd.read_csv(
        config.RAW / "ac_prevalence" / "lace_2023" / "LACE_23_Tract.csv",
        dtype={"STATE": str, "COUNTY": str, "TRACT": str},
    )
    base = pd.read_csv(
        config.INTERIM / f"tract_energy_summary_linear_{STATE}.csv",
        dtype={"GEOID": str},
    )

    summary_rows, recs_rows, lead_rows = [], [], []
    for name, sets in VARIANTS.items():
        weights, diagnostics = housing_stock.reweight_tracts(
            counts,
            composition,
            dwellings,
            shares,
            master,
            rank,
            sets=sets,
            min_weight_share=config.REWEIGHT_MIN_WEIGHT_SHARE,
        )
        validate_table(weights, "tract_dwelling_weights")
        validate_table(diagnostics, "reweighting_diagnostics")
        weights.to_csv(
            config.INTERIM / f"tract_dwelling_weights_{name}_{STATE}.csv", index=False
        )
        diagnostics.to_csv(
            config.INTERIM / f"reweighting_diagnostics_{name}_{STATE}.csv", index=False
        )
        frame = er.weighted_dwelling_energy(
            weights, dwellings, degree_days, degree_days, heating, cooling, "linear"
        )
        means = er.weighted_tract_means(frame)
        means.to_csv(
            config.INTERIM / f"tract_energy_summary_reweighted_{name}_{STATE}.csv",
            index=False,
        )

        total = means["dwellings"].sum()
        merged = means.merge(base, on="GEOID", suffixes=("", "_base"))
        summary_rows.append(
            {
                "variant": name,
                "tracts": len(diagnostics),
                "converged": int(diagnostics["converged"].sum()),
                "max_error_median": diagnostics["max_error"].median(),
                "max_error_p90": diagnostics["max_error"].quantile(0.9),
                "effective_n_median": diagnostics["effective_n"].median(),
                "effective_n_p10": diagnostics["effective_n"].quantile(0.1),
                "tier_1_share_median": diagnostics["tier_1_share"].median(),
                "infeasible_tracts": int(
                    (diagnostics["infeasible_categories"] > 0).sum()
                ),
                "pruned_share_max": diagnostics["pruned_share"].max(),
                "heating_kbtu_mean": (means["heating_kbtu"] * means["dwellings"]).sum()
                / total,
                "cooling_kbtu_mean": (means["cooling_kbtu"] * means["dwellings"]).sum()
                / total,
                "heating_rank_corr_with_base": merged["heating_kbtu"].corr(
                    merged["heating_kbtu_base"], method="spearman"
                ),
                "cooling_rank_corr_with_base": merged["cooling_kbtu"].corr(
                    merged["cooling_kbtu_base"], method="spearman"
                ),
                "heating_median_abs_change": (
                    (merged["heating_kbtu"] - merged["heating_kbtu_base"]).abs()
                    / merged["heating_kbtu_base"]
                ).median(),
            }
        )

        # Reference comparisons use the weighted dwellings as if they were donors.
        for variable in ("heating_kwh", "cooling_kwh"):
            table = validation.compare_with_recs(recs, dwellings, frame, variable)
            table.insert(0, "variant", name)
            recs_rows.append(table)

        tract_fuel = pd.DataFrame(
            {"GEOID": means["GEOID"], "dwellings": means["dwellings"]}
        )
        for col in (
            "heating_kwh_natural_gas",
            "heating_kwh_electricity",
            "heating_kwh_propane",
            "heating_kwh_fuel_oil",
            "cooling_kwh_electricity",
        ):
            tract_fuel[col] = means[col]
        conv = validation.lead_convergence(tract_fuel, lead)
        conv.insert(0, "variant", name)
        lead_rows.append(conv)

        ac = _air_conditioning(frame, lace)
        summary_rows[-1]["ac_mean_difference"] = ac["difference"].mean()
        summary_rows[-1]["ac_median_abs_difference"] = ac["difference"].abs().median()

    pd.DataFrame(summary_rows).to_csv(
        results / f"reweighting_summary_{STATE}.csv", index=False
    )
    pd.concat(recs_rows).to_csv(
        results / f"reweighting_recs_comparison_{STATE}.csv", index=False
    )
    pd.concat(lead_rows).to_csv(
        results / f"reweighting_lead_convergence_{STATE}.csv", index=False
    )
    logging.info("\n%s", pd.DataFrame(summary_rows).round(3).T.to_string())


def _air_conditioning(frame: pd.DataFrame, lace: pd.DataFrame) -> pd.DataFrame:
    """Compare the share of reweighted dwellings with cooling with LACE."""
    cooled = (
        (frame["cooling_type"] != "None") * frame["weight"]
        if "cooling_type" in frame
        else None
    )
    if cooled is None:
        raise KeyError("The weighted dwellings need the cooling type.")
    by_tract = (
        pd.DataFrame({"GEOID": frame["GEOID"], "cooled": cooled, "w": frame["weight"]})
        .groupby("GEOID")
        .sum()
    )
    geoid = (
        lace["STATE"].astype(str).str.zfill(2)
        + lace["COUNTY"].astype(str).str.zfill(3)
        + lace["TRACT"].astype(str).str.zfill(6)
    )
    observed = pd.DataFrame(
        {
            "GEOID": geoid,
            "observed": lace["AC_E"] / lace["HSE_OCC_E"].where(lace["HSE_OCC_E"] > 0),
        }
    )
    out = observed.merge(
        (by_tract["cooled"] / by_tract["w"]).rename("implied").reset_index()
    )
    out["difference"] = out["implied"] - out["observed"]
    return out


def check_weight_threshold() -> None:
    """Compare the energy of the tracts with the first and the current weight threshold.

    The method of ``config.STOCK_METHOD`` is fitted twice, with ``min_weight_share``
    equal to ``config.REWEIGHT_MIN_WEIGHT_SHARE_FIRST`` and to
    ``config.REWEIGHT_MIN_WEIGHT_SHARE``, and the energy per tract of the two fits is
    compared. Writes ``reweighting_threshold_check_<state>.csv`` in
    ``data/results/tables``: the dwellings kept, the largest share of the weight
    dropped and, for heating and cooling, the household-weighted mean of each fit, the
    largest relative difference of a tract and the rank correlation.
    """
    variant = config.STOCK_METHOD
    if variant == "base":
        return
    dwellings, counts, composition, shares, master, rank, degree_days = _read_inputs()
    heating = climate_fit.fit_sensitivity("heating", dwellings, degree_days)
    cooling = climate_fit.fit_sensitivity("cooling", dwellings, degree_days)
    fits = {}
    for label, threshold in (
        ("first", config.REWEIGHT_MIN_WEIGHT_SHARE_FIRST),
        ("current", config.REWEIGHT_MIN_WEIGHT_SHARE),
    ):
        weights, diagnostics = housing_stock.reweight_tracts(
            counts,
            composition,
            dwellings,
            shares,
            master,
            rank,
            sets=VARIANTS[variant],
            min_weight_share=threshold,
        )
        frame = er.weighted_dwelling_energy(
            weights, dwellings, degree_days, degree_days, heating, cooling, "linear"
        )
        fits[label] = (threshold, weights, diagnostics, er.weighted_tract_means(frame))
    first, current = fits["first"], fits["current"]
    merged = first[3].merge(current[3], on="GEOID", suffixes=("_first", "_current"))
    row = {
        "first_threshold": first[0],
        "current_threshold": current[0],
        "rows_first": len(first[1]),
        "rows_current": len(current[1]),
        "pruned_share_max_first": first[2]["pruned_share"].max(),
        "pruned_share_max_current": current[2]["pruned_share"].max(),
    }
    for name in ("heating_kbtu", "cooling_kbtu"):
        a, b = merged[name + "_first"], merged[name + "_current"]
        for label, values in (("first", a), ("current", b)):
            households = merged["dwellings_" + label]
            row[f"{name}_mean_{label}"] = (values * households).sum() / households.sum()
        row[name + "_max_relative_difference"] = float(
            ((a - b).abs() / b.where(b != 0)).max()
        )
        row[name + "_rank_corr"] = a.corr(b, method="spearman")
    out = config.ROOT / "data" / "results" / "tables"
    pd.DataFrame([row]).to_csv(
        out / f"reweighting_threshold_check_{STATE}.csv", index=False
    )
    logging.info("weight threshold check: %s", row)


def adopt_weights() -> None:
    """Write the types and donors of the method of ``config.STOCK_METHOD``."""
    interim = config.INTERIM
    marker = interim / f"stock_method_{STATE}.txt"
    current = marker.read_text(encoding="utf-8").strip() if marker.exists() else "base"
    if config.STOCK_METHOD == "base":
        if current != "base":
            for kind in ("weights", "donors"):
                (interim / f"tract_type_{kind}_base_{STATE}.csv").replace(
                    interim / f"tract_type_{kind}_{STATE}.csv"
                )
            marker.write_text("base\n", encoding="utf-8")
        return
    variant = config.STOCK_METHOD
    if variant not in VARIANTS:
        raise ValueError(f"STOCK_METHOD must be 'base' or one of {list(VARIANTS)}.")
    dwellings, counts, *_ = _read_inputs()
    fitted = pd.read_csv(
        interim / f"tract_dwelling_weights_{variant}_{STATE}.csv",
        dtype={"GEOID": str},
    )
    weights, donors = housing_stock.type_weights_from_dwelling_weights(
        fitted, dwellings, counts
    )
    validate_table(weights, "tract_type_weights")
    validate_table(donors, "tract_type_donors")
    if current == "base":
        for kind in ("weights", "donors"):
            (interim / f"tract_type_{kind}_{STATE}.csv").replace(
                interim / f"tract_type_{kind}_base_{STATE}.csv"
            )
    weights.to_csv(interim / f"tract_type_weights_{STATE}.csv", index=False)
    donors.to_csv(interim / f"tract_type_donors_{STATE}.csv", index=False)
    housing_stock.fallback_shares(weights).to_csv(
        interim / f"fallback_shares_{STATE}.csv", index=False
    )
    marker.write_text(f"{variant}\n", encoding="utf-8")
    logging.info(
        "types and donors of the method %s: %d tracts, %d households",
        variant,
        weights["GEOID"].nunique(),
        round(weights["weight"].sum()),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.seterr(all="ignore")
    run()
    adopt_weights()
    if config.RUN_WEIGHT_THRESHOLD_CHECK:
        check_weight_threshold()
