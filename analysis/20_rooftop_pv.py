"""Rooftop photovoltaic potential of the modeled dwellings, by tract.

Run from the project root: ``python analysis/20_rooftop_pv.py``. It needs the household
table of ``19_energy_load.py``, the ResStock annual table of the state, the tract master
table of ``01_geography.py`` and the cartographic boundaries of the tracts.

Section A. Inputs of each dwelling: area of its roof (ResStock, own unit), flat roof
where the attic type is None, size class of the building by its estimated footprint
(units times the area of the unit over the number of stories, against the classes of
Gagnon and others: below 5,000, 5,000 to 25,000 and above 25,000 square feet),
annual electricity consumption of the baseline and the satellite pixel of its tract
(the nearest pixel with dwellings to the centroid of the tract). Writes
``data/interim/pv_dwelling_inputs_<state>.parquet``.

Section B. Potential of each dwelling and tract. For each of ``config.PV_REALIZATIONS``
repetitions of the suitability draw: usable module area, system sized in whole modules
of the representative module of the year (``pv_modules`` table: power band around the
median of the installed systems) by the smaller of the number that fits in that area
and the number that generates the annual electricity consumption of the baseline,
annual generation
with the hourly energy per square meter of module of the pixel (the output of the
repository of Miguel Condori in ``config.PV_HOURLY``; pitched roofs average the south,
east and west planes with the shares of ``rooftop_pv``, flat roofs use the south plane).
By tract: the mean over the repetitions of each measure with the sampling interval of
the dwellings and the spread between repetitions. Variants of
``config.PV_SENSITIVITIES``. Writes
``data/processed/tract_pv_<state>.csv``,
``data/results/tables/pv_sensitivity_<state>.csv`` and
``data/interim/pv_dwellings_<state>.parquet`` (all repetitions, long format).

The footprint of a building is an estimate, and the tract is represented by the pixel
nearest to its centroid (a tract that spans several pixels takes one); both are limits
declared in the method report. Valid for Utah with the state as argument of the paths
and files.
"""

import logging

import geopandas
import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic
from utah_ejpi import rooftop_pv as rpv

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
FT2_TO_M2 = 0.09290304
SMALL_FT2, LARGE_FT2 = 5000.0, 25000.0


def _resstock() -> pd.DataFrame:
    """Roof, type, size and electricity of every ResStock dwelling of the state."""
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    columns = [
        "bldg_id",
        "out.params.roof_area..ft2",
        "in.geometry_attic_type",
        "in.geometry_building_number_units_mf",
        "in.geometry_building_number_units_sfa",
        "in.geometry_stories",
        "in.sqft..ft2",
        "out.electricity.total.energy_consumption..kwh",
    ]
    d = pd.read_parquet(path, columns=columns).rename(
        columns={"bldg_id": "building_id"}
    )
    units = (
        pd.to_numeric(d["in.geometry_building_number_units_mf"], errors="coerce")
        .fillna(
            pd.to_numeric(d["in.geometry_building_number_units_sfa"], errors="coerce")
        )
        .fillna(1.0)
    )
    stories = pd.to_numeric(d["in.geometry_stories"], errors="coerce").fillna(1.0)
    footprint = units * d["in.sqft..ft2"] / stories.clip(lower=1.0)
    size = np.where(
        footprint < SMALL_FT2,
        "small",
        np.where(footprint < LARGE_FT2, "medium", "large"),
    )
    return pd.DataFrame(
        {
            "building_id": d["building_id"],
            "roof_area_m2": d["out.params.roof_area..ft2"] * FT2_TO_M2,
            "flat": d["in.geometry_attic_type"].astype(str).eq("None"),
            "footprint_ft2": footprint,
            "size_class": size,
            "consumption_kwh": d["out.electricity.total.energy_consumption..kwh"],
        }
    )


def _tract_pixels() -> pd.Series:
    """Nearest pixel with dwellings to the centroid of each tract (meters)."""
    boundary = geopandas.read_file(
        config.RAW
        / "geography"
        / f"cartographic_2020_tract_{STATE}"
        / f"cb_2020_{config.STATE_FIPS}_tract_500k.shp"
    ).to_crs(5070)
    centroid = boundary.geometry.centroid
    sites = pd.read_csv(config.PV_SITES)
    points = geopandas.GeoSeries(
        geopandas.points_from_xy(sites["lon"], sites["lat"]), crs=4326
    ).to_crs(5070)
    sx, sy = points.x.to_numpy(), points.y.to_numpy()
    cx, cy = centroid.x.to_numpy(), centroid.y.to_numpy()
    nearest = np.argmin(
        (cx[:, None] - sx[None, :]) ** 2 + (cy[:, None] - sy[None, :]) ** 2, axis=1
    )
    return pd.Series(
        sites["site_id"].to_numpy()[nearest], index=boundary["GEOID"].to_numpy()
    )


def section_a_inputs() -> pd.DataFrame:
    """Build the inputs of every dwelling of every tract and write the table."""
    households = pd.read_parquet(
        config.INTERIM / f"load_households_{STATE}.parquet", columns=[*KEYS, "weight"]
    )
    table = households.merge(_resstock(), on="building_id", how="left")
    table["site_id"] = table["GEOID"].map(_tract_pixels())
    out = config.INTERIM / f"pv_dwelling_inputs_{STATE}.parquet"
    table.to_parquet(out, index=False)
    w = table["weight"].to_numpy()
    logging.info(
        "dwellings %d, households %.0f; with a roof %.1f %%; flat %.1f %%; "
        "classes small %.1f %%, medium %.1f %%, large %.1f %%; pixels used %d; "
        "tracts without pixel %d",
        len(table),
        w.sum(),
        100 * np.average(table["roof_area_m2"] > 0, weights=w),
        100 * np.average(table["flat"], weights=w),
        *[
            100 * np.average(table["size_class"] == c, weights=w)
            for c in ("small", "medium", "large")
        ],
        table["site_id"].nunique(),
        int(table["site_id"].isna().sum()),
    )
    return table


def _site_yields(
    sites: list[str], shares: dict[str, float], hourly_dir=None
) -> pd.DataFrame:
    """Annual energy per square meter of module of a pitched and of a flat roof."""
    rows = []
    for site in sites:
        hourly = pd.read_csv(
            (hourly_dir or config.PV_HOURLY)
            / "sites"
            / site
            / f"hourly_{config.PV_YEAR}.csv"
        ).rename(
            columns={"roof_south": "south", "roof_east": "east", "roof_west": "west"}
        )
        pitched, flat = rpv.effective_hourly_yield(hourly, shares)
        rows.append((site, pitched.sum(), flat.sum()))
    return pd.DataFrame(rows, columns=["site_id", "yield_pitched", "yield_flat"])


def _potential(
    inputs: pd.DataFrame,
    yields: pd.DataFrame,
    repetition: int,
    flat_as_pitched: bool = False,
) -> pd.DataFrame:
    """Usable area, system and annual generation of every dwelling, one repetition."""
    t = inputs.merge(yields, on="site_id", how="left")
    flat = np.zeros(len(t), bool) if flat_as_pitched else t["flat"].to_numpy(bool)
    rng = np.random.default_rng(config.PV_SEED + repetition)
    usable = rpv.usable_module_area(
        t["roof_area_m2"].to_numpy(), t["size_class"].to_numpy(), flat, rng
    )
    annual_yield = np.where(flat, t["yield_flat"], t["yield_pitched"])
    module = ic.module_of_year(config.PV_YEAR)
    system = ic.size_system_by_modules(
        usable["module_area_m2"].to_numpy(),
        t["consumption_kwh"].to_numpy(),
        annual_yield,
        module["area_m2"],
        module["power_w"],
    )
    out = t[[*KEYS, "weight", "consumption_kwh"]].copy()
    out["suitable"] = usable["suitable"].to_numpy()
    out["usable_area_m2"] = usable["module_area_m2"].to_numpy()
    out["capacity_kw"] = system["capacity_kw"].to_numpy()
    out["annual_kwh"] = system["annual_kwh"].to_numpy()
    out["unconstrained_kwh"] = usable["module_area_m2"].to_numpy() * annual_yield
    out["repetition"] = repetition
    return out


def _state(table: pd.DataFrame) -> dict[str, float]:
    w = table["weight"].to_numpy()
    return {
        "no_roof_share": float(np.average(1 - table["suitable"], weights=w)),
        "mean_capacity_kw": float(np.average(table["capacity_kw"], weights=w)),
        "mean_annual_kwh": float(np.average(table["annual_kwh"], weights=w)),
        "mean_unconstrained_kwh": float(
            np.average(table["unconstrained_kwh"], weights=w)
        ),
        "coverage": float(table["annual_kwh"] @ w / (table["consumption_kwh"] @ w)),
    }


def section_b_potential(tag: str = "", hourly_dir=None) -> None:
    """Potential of every dwelling and tract, repetitions and variants.

    ``tag`` is added to the names of the files and ``hourly_dir`` replaces
    ``config.PV_HOURLY`` (for the run with snow losses).
    """
    inputs = pd.read_parquet(config.INTERIM / f"pv_dwelling_inputs_{STATE}.parquet")
    sites = sorted(inputs["site_id"].unique())
    yields = _site_yields(sites, rpv.ORIENTATION_SHARES, hourly_dir)
    parts = [_potential(inputs, yields, r) for r in range(config.PV_REALIZATIONS)]
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(config.INTERIM / f"pv_dwellings{tag}_{STATE}.parquet", index=False)
    summaries = [
        rpv.tract_pv_summary(
            part,
            min_buildings=config.MIN_BURDEN_BUILDINGS,
            draws=config.INDICATOR_DRAWS,
            seed=config.INDICATOR_SEED + r,
        )
        for r, part in enumerate(parts)
    ]
    stack = pd.concat(summaries, keys=range(len(summaries)))
    names = ["no_roof_share", "mean_capacity_kw", "mean_annual_kwh", "coverage"]
    by = stack.groupby("GEOID")
    out = by[["buildings"]].first()
    out["few_buildings"] = by["few_buildings"].first()
    for name in names:
        out[name] = by[name].mean()
        out[f"{name}_low"] = by[f"{name}_low"].mean()
        out[f"{name}_high"] = by[f"{name}_high"].mean()
        out[f"{name}_between_repetitions"] = by[name].std()
    processed = config.ROOT / "data" / "processed"
    out.reset_index().to_csv(processed / f"tract_pv{tag}_{STATE}.csv", index=False)
    state_by_rep = pd.DataFrame([_state(part) for part in parts])
    logging.info(
        "state, mean of %d repetitions (sd between repetitions):\n%s",
        len(parts),
        pd.DataFrame({"mean": state_by_rep.mean(), "sd": state_by_rep.std()})
        .round(4)
        .to_string(),
    )
    keep = out.index[~out["few_buildings"].astype(bool)]
    main = out.loc[keep, "mean_annual_kwh"]
    rows = [
        {"variant": "main", **state_by_rep.mean().to_dict(), "spearman_with_main": 1.0}
    ]
    for name, args in config.PV_SENSITIVITIES.items():
        y = (
            _site_yields(sites, args["shares"], hourly_dir)
            if "shares" in args
            else yields
        )
        flat_as_pitched = args.get("flat_as_pitched", False)
        v = [
            _potential(inputs, y, r, flat_as_pitched)
            for r in range(config.PV_REALIZATIONS)
        ]
        tract = pd.concat(
            [
                (p["weight"] * p["annual_kwh"]).groupby(p["GEOID"]).sum()
                / p["weight"].groupby(p["GEOID"]).sum()
                for p in v
            ],
            axis=1,
        ).mean(axis=1)
        rows.append(
            {
                "variant": name,
                **pd.DataFrame([_state(p) for p in v]).mean().to_dict(),
                "spearman_with_main": float(
                    main.corr(tract.loc[keep], method="spearman")
                ),
            }
        )
    result = pd.DataFrame(rows)
    tables = config.ROOT / "data" / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    result.to_csv(tables / f"pv_sensitivity{tag}_{STATE}.csv", index=False)
    logging.info("variants:\n%s", result.round(3).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_inputs()
    section_b_potential()
