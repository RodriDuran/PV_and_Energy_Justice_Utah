"""Electricity bills of the dwellings with rooftop panels, hour by hour, and the load.

Run from the project root: ``python analysis/25_pv_bills.py`` with
``config.RUN_PV_BILLS = True`` (about 10 to 25 minutes). It needs the outputs of
``20_rooftop_pv.py`` (inputs of the dwellings), ``24_aid_scenarios.py`` (dwellings with
their company, income and aid), the hourly series of ResStock, the monthly energy by
dwelling (``end_use_monthly``) and the hourly output of the photovoltaic chain
(``config.PV_BILL_HOURLY``).

Section A. Hourly electricity of every modeled dwelling of ResStock (kWh, local standard
time, without the energy of the panels that some of them already have), kept in
``data/interim/building_hourly_electricity_<state>.npy`` with the months of each
series.

Section B. For every dwelling and every repetition of the draw of the roof (``config.
PV_BILL_REPETITIONS``): usable area, system and hourly generation as in
``20_rooftop_pv.py`` (with the weather year of the chain); hourly consumption of the
building scaled so that each month adds up to the monthly electricity of the dwelling
that the cost uses; bill of the electricity with panels under the export rule of the
company of the dwelling (``utah_ejpi.export_credit``). The saving is the bill without
panels minus the bill with panels; the bill of the dwelling after the panels is its bill
of today minus the saving. The tracts are run in parallel. Writes
``data/interim/pv_bills_dwellings_<state>.parquet`` (mean over the repetitions).

Section C. Load of the tracts with the panels (same rule, same aid scenario as
``config.LOAD_AID_SCENARIO``) and relief of every tract, the load value before minus
after. Writes ``data/processed/tract_load_pv_<state>.csv`` and
``data/results/tables/pv_relief_<state>.csv``. The whole calculation is repeated with
two limit rules for the exported energy (nothing, suffix ``_noexport``; a kWh for a
kWh at the price of the tariff, suffix ``_retail``) to separate what the relief owes to
the self-consumption and to the export credit.

The panels do not change gas, propane or fuel oil. The saving of 2018 is taken as the
same in every scenario of climate and prices (a declared limit). There is no storage.
Valid for Utah with the state as argument of the paths.
"""

import importlib
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config
from utah_ejpi import energy_cost as ec
from utah_ejpi import export_credit as xc
from utah_ejpi import hourly
from utah_ejpi import household_cost as hc
from utah_ejpi import investment_cost as ic
from utah_ejpi import rooftop_pv as rpv

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
REF = config.ROOT / "data" / "reference" / STATE
RELEASE = config.RAW / "resstock" / "2025_amy2018_release_1"
SERIES = RELEASE / f"timeseries_{STATE}_upgrade0"
METADATA = RELEASE / f"metadata_annual_{STATE}" / f"{config.STATE}_upgrade0.parquet"
MONTHLY = config.ROOT / "data" / "processed" / f"end_use_monthly_{STATE}.parquet"
MONTHLY_EXPECTED = (
    config.ROOT / "data" / "processed" / f"end_use_monthly_expected_{STATE}.parquet"
)
SCENARIOS = {"baseline": "", "expected": "_expected"}
TOTAL = "out.electricity.total.energy_consumption..kwh"
SOLAR = "out.electricity.pv.energy_consumption..kwh"
HOURS = 8760
MONTH_OF_HOUR = pd.date_range("2018-01-01", periods=HOURS, freq="h").month.to_numpy()
SERIES_FILE = config.INTERIM / f"building_hourly_electricity_{STATE}.npy"
IDS_FILE = config.INTERIM / f"building_hourly_electricity_ids_{STATE}.csv"
YIELD_FILE = config.INTERIM / f"pv_site_hourly_yield_{STATE}.npz"
YIELD_FILE_EXPECTED = config.INTERIM / f"pv_site_hourly_yield_expected_{STATE}.npz"
DEFAULT_TERRITORY = "rmp_sch1"

_STATE: dict = {}


def section_a_series() -> tuple[np.ndarray, pd.Index]:
    """Hourly electricity of every modeled dwelling; build the file if it is missing."""
    if SERIES_FILE.exists() and IDS_FILE.exists():
        ids = pd.read_csv(IDS_FILE)["building_id"]
        return np.load(SERIES_FILE, mmap_mode="r"), pd.Index(ids)
    meta = pd.read_parquet(METADATA, columns=["bldg_id", "in.county"])
    ids = sorted(int(p.name.split("-")[0]) for p in SERIES.glob("*-0.parquet"))
    county = meta.set_index("bldg_id")["in.county"].reindex(ids)
    shifts = hourly.county_clock_shifts(county, SERIES, RELEASE / f"weather_{STATE}")
    logging.info("clock shifts by county: %s", shifts)
    out = np.zeros((len(ids), HOURS), dtype=np.float32)
    for i, building in enumerate(ids):
        table = pq.read_table(
            SERIES / f"{building}-0.parquet", columns=[TOTAL, SOLAR]
        ).to_pandas()
        demand = (table[TOTAL] - table[SOLAR].fillna(0.0)).to_numpy(dtype=float)
        hours = demand.reshape(HOURS, 4).sum(axis=1)
        out[i] = np.roll(hours, -shifts[county.iloc[i]])
    np.save(SERIES_FILE, out)
    pd.DataFrame({"building_id": ids}).to_csv(IDS_FILE, index=False)
    return np.load(SERIES_FILE, mmap_mode="r"), pd.Index(ids)


def _site_yields(sites: list[str]) -> dict[str, np.ndarray]:
    """Hourly energy per square meter of module of a pitched and of a flat roof."""
    pitched, flat = [], []
    for site in sites:
        hourly_yield = pd.read_csv(
            config.PV_BILL_HOURLY / "sites" / site / f"hourly_{config.PV_YEAR}.csv"
        ).rename(
            columns={"roof_south": "south", "roof_east": "east", "roof_west": "west"}
        )
        p, f = rpv.effective_hourly_yield(hourly_yield)
        pitched.append(p.astype(np.float32))
        flat.append(f.astype(np.float32))
    return {
        "sites": np.array(sites),
        "pitched": np.vstack(pitched),
        "flat": np.vstack(flat),
    }


def _expected_yields(sites: list[str]) -> dict[str, np.ndarray]:
    """Hourly yield of the expected year.

    The shape is the one of the baseline year; the level of each season is the mean of
    ``config.EXPECTED_WINDOW`` (same chain, same options).
    """
    data = _site_yields(sites)
    base = pd.read_csv(config.PV_BILL_HOURLY / "summary_all.csv")
    target = rpv.combine_seasonal_summaries(
        [
            pd.read_csv(path / "summary_all.csv")
            for path, _ in config.PV_EXPECTED_CHAINS
        ],
        [years for _, years in config.PV_EXPECTED_CHAINS],
    )
    scale = rpv.season_scale(base, target).reindex(data["sites"])
    if scale.isna().any().any():
        raise ValueError("Some site has no seasonal energy in the expected window.")
    for kind in ("pitched", "flat"):
        factors = scale[[f"{kind}_{s}" for s in ("DJF", "MAM", "JJA", "SON")]]
        data[kind] = rpv.scale_by_season(
            data[kind], MONTH_OF_HOUR, factors.to_numpy()
        ).astype(np.float32)
    return data


def _yields(sites: list[str], scenario: str = "baseline") -> dict[str, np.ndarray]:
    path = YIELD_FILE if scenario == "baseline" else YIELD_FILE_EXPECTED
    if path.exists():
        cached = np.load(path, allow_pickle=True)
        if set(sites) <= set(cached["sites"].tolist()):
            return {k: cached[k] for k in cached.files}
    data = _site_yields(sites) if scenario == "baseline" else _expected_yields(sites)
    np.savez(path, **data)
    return data


def _monthly_targets(path=MONTHLY) -> pd.DataFrame:
    """Electricity of every dwelling and month that the cost uses (kWh)."""
    columns = pq.ParquetFile(path).schema.names
    electric = [
        c
        for c in columns
        if c.startswith("electricity_")
        and c.endswith("_kwh")
        and c != "electricity_pv_kwh"
    ]
    table = pd.read_parquet(path, columns=[*KEYS, "month", *electric])
    table["target"] = table[electric].sum(axis=1)
    wide = table.pivot_table(index=KEYS, columns="month", values="target")
    return wide.reindex(columns=range(1, 13)).fillna(0.0)


def _rows(scenario: str = "baseline") -> pd.DataFrame:
    """Dwellings of the aid table with their roof inputs and electricity tariff."""
    suffix = "_expected" if scenario == "expected" else ""
    aid = pd.read_parquet(
        config.INTERIM / f"aid_dwellings{suffix}_{STATE}.parquet",
        columns=[
            *KEYS,
            "weight",
            "income",
            "bill",
            "electric_tariff",
            "electric_jurisdiction",
        ],
    )
    roofs = (
        pd.read_parquet(config.INTERIM / f"pv_dwelling_inputs_{STATE}.parquet")
        .drop_duplicates(KEYS)
        .drop(columns=["weight"])
    )
    rows = aid.merge(roofs, on=KEYS, how="inner").reset_index(drop=True)
    types = pd.read_parquet(
        METADATA, columns=["bldg_id", "in.geometry_building_type_acs"]
    )
    classes = hc.customer_class_of(
        types.set_index("bldg_id")["in.geometry_building_type_acs"]
    )
    rows["customer_class"] = rows["building_id"].map(classes)
    return rows


def _init(
    series_path,
    ids,
    yields,
    targets,
    tariff,
    taxes,
    rules,
    year,
    date=None,
    module_year=2018,
):
    _STATE.update(
        series=np.load(series_path, mmap_mode="r"),
        position={int(b): i for i, b in enumerate(ids)},
        yields=yields,
        targets=targets,
        tariff=tariff,
        taxes=taxes,
        rules=rules,
        year=year,
        date=date,
        module_year=module_year,
    )


def _profile_sums(weight: np.ndarray, load: np.ndarray, generation: np.ndarray):
    """Weighted sums by month and hour of the day of the energy flows of one tract.

    Returns an array of shape (2, 4, 288) (all households, households with a system;
    consumption, generation, purchased and exported energy; month by hour of the day)
    and the households of each group.
    """
    purchased = np.maximum(load - generation, 0.0)
    exported = np.maximum(generation - load, 0.0)
    has = generation.sum(axis=1) > 0.0
    index = (MONTH_OF_HOUR - 1) * 24 + np.arange(HOURS) % 24
    sums = np.zeros((2, 4, 288))
    for g, w in enumerate((weight, weight * has)):
        for k, flow in enumerate((load, generation, purchased, exported)):
            sums[g, k] = np.bincount(index, weights=w @ flow, minlength=288)
    return sums, np.array([weight.sum(), (weight * has).sum()])


def _tract(task: tuple) -> tuple[pd.DataFrame, tuple]:
    """Bills with panels of the dwellings of one tract in one repetition."""
    geoid, repetition, rows = task
    s = _STATE
    site = s["yields"]["sites"].tolist().index(rows["site_id"].iloc[0])
    pitched = s["yields"]["pitched"][site].astype(float)
    flat_yield = s["yields"]["flat"][site].astype(float)
    rng = np.random.default_rng([config.PV_SEED, repetition, int(geoid)])
    flat = rows["flat"].to_numpy(bool)
    usable = rpv.usable_module_area(
        rows["roof_area_m2"].to_numpy(), rows["size_class"].to_numpy(), flat, rng
    )
    annual = np.where(flat, flat_yield.sum(), pitched.sum())
    module = ic.module_of_year(s["module_year"])
    system = ic.size_system_by_modules(
        usable["module_area_m2"].to_numpy(),
        rows["consumption_kwh"].to_numpy(),
        annual,
        module["area_m2"],
        module["power_w"],
    )
    generation = rpv.pv_generation(
        system["area_m2"].to_numpy(), flat, pitched, flat_yield
    )
    series = np.vstack(
        [s["series"][s["position"][int(b)]] for b in rows["building_id"]]
    ).astype(float)
    target = s["targets"].reindex(pd.MultiIndex.from_frame(rows[KEYS])).to_numpy()
    sums = np.vstack(
        [series[:, MONTH_OF_HOUR == m].sum(axis=1) for m in range(1, 13)]
    ).T
    factor = np.divide(target, sums, out=np.zeros_like(target), where=sums > 0)
    load = series * factor[:, MONTH_OF_HOUR - 1]
    out = pd.DataFrame(
        {
            "saving": 0.0,
            "exported_kwh": 0.0,
            "purchased_kwh": 0.0,
            "credit": 0.0,
            "generation_kwh": generation.sum(axis=1),
            "capacity_kw": system["capacity_kw"].to_numpy(),
            "load_kwh": load.sum(axis=1),
        },
        index=rows.index,
    )
    key = (
        rows["electric_tariff"]
        + "|"
        + rows["electric_jurisdiction"]
        + "|"
        + rows["customer_class"]
    ).to_numpy()
    for name in np.unique(key):
        pos = np.flatnonzero(key == name)
        part = rows.iloc[pos]
        result = xc.annual_bills_with_generation(
            load[pos],
            generation[pos],
            MONTH_OF_HOUR,
            s["tariff"],
            part["electric_tariff"].iloc[0],
            s["rules"],
            s["year"],
            s["taxes"],
            part["electric_jurisdiction"].iloc[0],
            part["customer_class"].iloc[0],
            DEFAULT_TERRITORY,
            tariff_date=s["date"],
        )
        saving = result["bill_without_panels"].sum(axis=1) - result["payment"].sum(
            axis=1
        )
        out.iloc[pos, out.columns.get_loc("saving")] = saving
        out.iloc[pos, out.columns.get_loc("exported_kwh")] = result["exported"].sum(
            axis=1
        )
        out.iloc[pos, out.columns.get_loc("purchased_kwh")] = result["purchased"].sum(
            axis=1
        )
        out.iloc[pos, out.columns.get_loc("credit")] = result["credit"].sum(axis=1)
    return out.assign(repetition=repetition), _profile_sums(
        rows["weight"].to_numpy(), load, generation
    )


def _write_profile(sums: np.ndarray, households: np.ndarray, suffix: str = "") -> None:
    """Write the mean day of each month: consumption, generation and coverage."""
    days = pd.Series(MONTH_OF_HOUR).value_counts().sort_index().to_numpy() / 24.0
    rows = []
    for g, group in enumerate(("all_households", "households_with_system")):
        per_household = sums[g] / households[g]
        for month in range(12):
            for hour in range(24):
                k = month * 24 + hour
                values = per_household[:, k] / days[month]
                load, gen, bought, sold = values
                rows.append(
                    {
                        "group": group,
                        "month": month + 1,
                        "hour": hour,
                        "consumption_kwh": load,
                        "generation_kwh": gen,
                        "purchased_kwh": bought,
                        "exported_kwh": sold,
                        "generation_used_in_the_dwelling_kwh": gen - sold,
                    }
                )
    table = pd.DataFrame(rows)
    TABLES = config.ROOT / "data" / "results" / "tables"
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"pv_hourly_profile{suffix}_{STATE}.csv", index=False)
    month = table.groupby(["group", "month"], as_index=False)[
        [
            "consumption_kwh",
            "generation_kwh",
            "purchased_kwh",
            "exported_kwh",
            "generation_used_in_the_dwelling_kwh",
        ]
    ].sum()
    month["generation_over_consumption"] = (
        month["generation_kwh"] / month["consumption_kwh"]
    )
    month["generation_used_in_the_dwelling_share"] = (
        month["generation_used_in_the_dwelling_kwh"] / month["generation_kwh"]
    )
    month["consumption_covered_hour_by_hour"] = (
        month["generation_used_in_the_dwelling_kwh"] / month["consumption_kwh"]
    )
    month.to_csv(TABLES / f"pv_monthly_coverage{suffix}_{STATE}.csv", index=False)
    logging.info(
        "coverage by month (households with a system): %s",
        month[month["group"] == "households_with_system"][
            [
                "month",
                "generation_over_consumption",
                "generation_used_in_the_dwelling_share",
                "consumption_covered_hour_by_hour",
            ]
        ]
        .round(3)
        .to_string(index=False),
    )


EXPORT_MODES = {"table": "", "none": "_noexport", "retail": "_retail"}


def _rules_for(mode: str) -> pd.DataFrame:
    """Export rules of the table, or the two limits used as a sensitivity.

    ``"none"``: the exported energy earns nothing (only the self-consumption lowers
    the bill). ``"retail"``: every exported kWh cancels a purchased kWh at the price
    of the tariff (the most favorable rule).
    """
    rules = xc.read_export_rules(REF / "export_rules.csv")
    if mode == "none":
        rules["credit_kind"] = "usd_per_kwh"
        rules["value"] = 0.0
    elif mode == "retail":
        rules["credit_kind"] = "kwh_for_kwh"
        rules["value"] = 1.0
    elif mode != "table":
        raise ValueError(f"unknown export mode: {mode}")
    return rules


def section_b_bills(
    limit_tracts: int | None = None,
    export_mode: str = "table",
    scenario: str = "baseline",
    demand: dict | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Compute the saving of every dwelling with panels (mean of the repetitions).

    ``scenario="expected"`` uses the monthly energy of the expected year, the radiation
    level of ``config.EXPECTED_WINDOW`` and the tariffs and export rule in force on
    ``config.TARIFF_DATE``; the system is sized with the expected consumption.

    ``demand`` replaces the electricity that the panels meet by that of a dwelling
    with other measures (``45_scenario_pv.py``): a dict with ``series_file`` (hourly
    electricity, one row per dwelling of ``ids``), ``ids``, ``targets`` (monthly
    electricity of every dwelling) and optionally ``buildings`` (only those
    dwellings). The system is sized with the annual electricity of that demand. With
    ``write=False`` nothing is written to disk.
    """
    series, ids = section_a_series()
    series_file = SERIES_FILE
    if demand is not None:
        series_file, ids = demand["series_file"], demand["ids"]
    rows = _rows(scenario)
    if demand is not None and demand.get("buildings") is not None:
        rows = rows[rows["building_id"].isin(demand["buildings"])].reset_index(
            drop=True
        )
    sites = sorted(rows["site_id"].unique())
    yields = _yields(sites, scenario)
    expected = scenario == "expected"
    targets = _monthly_targets(MONTHLY_EXPECTED if expected else MONTHLY)
    if demand is not None:
        targets = demand["targets"]
    if expected or demand is not None:
        base_total = _monthly_targets().sum(axis=1)
        grow = (targets.sum(axis=1) / base_total).reindex(
            pd.MultiIndex.from_frame(rows[KEYS])
        )
        rows["consumption_kwh"] = rows["consumption_kwh"] * grow.to_numpy()
    tariff = importlib.import_module("12_energy_cost")._tariffs()
    taxes = ec.read_tax_table(REF / "tax_components.csv")
    rules = _rules_for(export_mode)
    tracts = sorted(rows["GEOID"].unique())[:limit_tracts]
    groups = {g: rows[rows["GEOID"] == g] for g in tracts}
    parts = []
    profile_sums = np.zeros((2, 4, 288))
    profile_weight = np.zeros(2)
    with ProcessPoolExecutor(
        max_workers=config.PV_BILL_WORKERS,
        initializer=_init,
        initargs=(
            series_file,
            ids,
            yields,
            targets,
            tariff,
            taxes,
            rules,
            2018,
            config.TARIFF_DATE if expected else None,
            config.EXPECTED_YEAR if expected else 2018,
        ),
    ) as pool:
        for repetition in range(config.PV_BILL_REPETITIONS):
            tasks = [(g, repetition, groups[g]) for g in tracts]
            for result, (sums, households) in pool.map(_tract, tasks, chunksize=8):
                parts.append(result)
                profile_sums = profile_sums + sums
                profile_weight = profile_weight + households
            logging.info("repetition %d done", repetition)
    stacked = pd.concat(parts)
    columns = [
        "saving",
        "exported_kwh",
        "purchased_kwh",
        "credit",
        "generation_kwh",
        "capacity_kw",
        "load_kwh",
    ]
    mean = stacked.groupby(level=0)[columns].mean()
    std = stacked.groupby(level=0)["saving"].std().rename("saving_sd")
    out = (
        rows[[*KEYS, "weight", "income"]].join(mean).join(std).dropna(subset=["saving"])
    )
    out["self_consumed_share"] = 1.0 - out["exported_kwh"] / out[
        "generation_kwh"
    ].where(out["generation_kwh"] > 0)
    tag = SCENARIOS[scenario]
    if write:
        if export_mode == "table":
            _write_profile(profile_sums, profile_weight, tag)
        config.INTERIM.mkdir(parents=True, exist_ok=True)
        out.to_parquet(
            config.INTERIM
            / f"pv_bills_dwellings{tag}{EXPORT_MODES[export_mode]}_{STATE}.parquet",
            index=False,
        )
    w = out["weight"].to_numpy()
    logging.info(
        "dwellings %d, households %.0f; mean saving %.0f dollars per year, capacity "
        "%.1f kW, self-consumed %.2f of the generation",
        len(out),
        w.sum(),
        np.average(out["saving"], weights=w),
        np.average(out["capacity_kw"], weights=w),
        np.nanmean(out["self_consumed_share"]),
    )
    return out


def section_c_relief(
    table: pd.DataFrame, export_mode: str = "table", scenario: str = "baseline"
) -> pd.DataFrame:
    """Load of the tracts after the panels and relief by tract.

    With ``scenario="expected"`` the households before the panels are those of the
    expected year (``19_energy_load.py``) and the files take the suffix
    ``_expected``.
    """
    ld = importlib.import_module("19_energy_load")
    jd = importlib.import_module("utah_ejpi.justice_distributive")
    before = ld._base_households(expected=scenario == "expected")
    after = before.merge(
        table[[*KEYS, "income", "saving"]], on=[*KEYS, "income"], how="left"
    )
    after["saving"] = after["saving"].fillna(0.0)
    for column in [c for c in after.columns if "|" in c]:
        after[column] = (after[column] - after["saving"]).clip(lower=0.0)
    results = {}
    for label, base in (("before", before), ("after", after)):
        scored = ld._scored(base)
        results[label] = jd.tract_load(
            scored,
            severe_score=config.LOAD_SEVERE_SCORE,
            min_buildings=config.MIN_BURDEN_BUILDINGS,
            draws=config.INDICATOR_DRAWS,
            seed=config.INDICATOR_SEED,
        )
        results[label + "_households"] = scored
    tract = results["after"].copy()
    suffix = SCENARIOS[scenario] + EXPORT_MODES[export_mode]
    tract.to_csv(ld.PROCESSED / f"tract_load_pv{suffix}_{STATE}.csv", index=False)
    value = results["before"].set_index("GEOID")["load_value"]
    relief = (value - results["after"].set_index("GEOID")["load_value"]).rename(
        "relief"
    )
    relief = relief.reset_index().merge(
        results["before"][["GEOID", "load_value"]].rename(
            columns={"load_value": "value_before"}
        ),
        on="GEOID",
    )
    ld.TABLES.mkdir(parents=True, exist_ok=True)
    relief.to_csv(ld.TABLES / f"pv_relief{suffix}_{STATE}.csv", index=False)
    b, a = results["before_households"], results["after_households"]
    w = b["weight"].to_numpy()
    logging.info(
        "state load value %.4f before and %.4f after the panels; counted households "
        "%.3f and %.3f",
        np.average(b["score"] * (b["counted"] > 0), weights=w),
        np.average(a["score"] * (a["counted"] > 0), weights=a["weight"].to_numpy()),
        np.average(b["counted"] > 0, weights=w),
        np.average(a["counted"] > 0, weights=a["weight"].to_numpy()),
    )
    return relief


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not config.RUN_PV_BILLS:
        raise SystemExit("Set RUN_PV_BILLS = True in analysis/config.py to run.")
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "8")
    bills = section_b_bills()
    section_c_relief(bills)
    for mode in ("none", "retail"):
        section_c_relief(section_b_bills(export_mode=mode), mode)
