"""Expected year: climate of each year and change of the level of use by company.

Run from the project root: ``python analysis/26_expected_year.py``. It needs the daily
temperature of PRISM of every year of ``config.CLIMATE_YEARS``
(``01_download_data.py``), the monthly energy of the dwellings
(``03_energy_requirement.py``), the tariff assignment (``11_tariff_assignment.py``)
and the sales of the Energy Information Administration (form 861) of the baseline and
of ``config.LEVEL_YEAR``.

Section A. Degree days of every tract in every year of ``config.CLIMATE_YEARS``
(``climate_years_<state>.csv`` in ``data/interim``). The expected climate is the mean
of ``config.EXPECTED_WINDOW``.

Section B. Climate multiplier of the heating and of the cooling of every tract for the
level year and for the expected year, with the line of the comparison between places
(the one of ``16_scenarios.py``) and the response scales of the configuration. From
them, the electricity that the climate of each year gives to each company over that of
the baseline year, and the level factor of each company: sales per customer of the
level year over those of the baseline year, divided by the climate. Writes
``company_level_factors_<state>.csv`` and ``tract_climate_multipliers_<state>.csv``
in ``data/interim``. A company that does not report sales in the level year (seven
small municipal companies in Utah) and the dwellings without a company take the
factor of the state: the mean of the companies weighted by their customers of the
baseline year. The natural gas has no sales by company; its level is the one of the
state (``docs/metodo.md``).

Section C. Monthly energy of every dwelling in the expected year: heating and cooling
with the climate multiplier of its tract (expected climate), then the electricity with
the level factor of its company and the natural gas with the level factor of the state
(``expected_year.project_monthly``). Writes ``end_use_monthly_expected_<state>.parquet``
in ``data/processed`` and the state totals of both years in
``expected_year_totals_<state>.csv`` in ``data/results/tables``.

Section D. Degree days of every tract by month for the baseline year, the window and
the year of the results (``climate_monthly_<state>.csv``), for the control with the
weather of that year.
"""

import logging

import numpy as np
import pandas as pd

import climate_fit
import config
from utah_ejpi import climate
from utah_ejpi import expected_year as ey

STATE = config.STATE.lower()
SALES_FILES = {
    2018: config.RAW / "eia861_2018" / "Sales_Ult_Cust_2018.xlsx",
    2024: config.RAW / "eia861_latest" / "f8612024" / "Sales_Ult_Cust_2024.xlsx",
    2025: config.RAW / "eia861_latest" / "f8612025" / "Sales_Ult_Cust_2025.xlsx",
}
MONTHLY = config.ROOT / "data" / "processed" / f"end_use_monthly_{STATE}.parquet"


def _prism_files(year: int) -> list:
    files = sorted(
        (config.RAW / "climate" / f"prism_4km_tmean_daily_{year}").glob("*.tif")
    )
    days = 366 if pd.Timestamp(year=year, month=12, day=31).dayofyear == 366 else 365
    if len(files) != days:
        raise FileNotFoundError(
            f"Expected {days} daily PRISM files for {year}, found {len(files)}."
        )
    return files


def section_a_climate() -> pd.DataFrame:
    """Degree days of the tracts for every year and the expected-year mean."""
    points = climate_fit.tract_household_points()
    frames = []
    for year in config.CLIMATE_YEARS:
        table = climate.build_household_degree_day_table(
            _prism_files(year),
            points,
            "tract",
            config.HEATING_BASE_C,
            config.COOLING_BASE_C,
        )
        frames.append(table.assign(year=year)[["id", "year", "hdd", "cdd"]])
        logging.info("climate %d: mean HDD %.0f", year, table["hdd"].mean())
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(config.INTERIM / f"climate_years_{STATE}.csv", index=False)
    return out


def _tract_electricity() -> pd.DataFrame:
    """Annual electricity per household of each tract: all uses, heating, cooling."""
    cols = pd.read_parquet(MONTHLY).columns
    use = [
        c for c in cols if c.startswith("electricity_") and c != "electricity_pv_kwh"
    ]
    heat = [c for c in use if c.startswith("electricity_heating")]
    cool = [c for c in use if c.startswith("electricity_cooling")]
    d = pd.read_parquet(MONTHLY, columns=["GEOID", "building_id", "coef", *use])
    d["total"] = d[use].sum(axis=1)
    d["heating"] = d[heat].sum(axis=1)
    d["cooling"] = d[cool].sum(axis=1)
    per_building = d.groupby(["GEOID", "building_id"]).agg(
        coef=("coef", "first"),
        total=("total", "sum"),
        heating=("heating", "sum"),
        cooling=("cooling", "sum"),
    )
    for c in ("total", "heating", "cooling"):
        per_building[c] = per_building[c] * per_building["coef"]
    sums = per_building.groupby("GEOID")[["coef", "total", "heating", "cooling"]].sum()
    for c in ("total", "heating", "cooling"):
        sums[c] = sums[c] / sums["coef"]
    return sums.drop(columns="coef").reset_index()


def _tariff_company() -> dict:
    """Company (Energy Information Administration number) of every tariff."""
    territories = pd.read_csv(config.TARIFF_REFERENCE / "electric_territories.csv")
    mapped = territories.dropna(subset=["tariff_2018", "eia_id"])
    return {r.tariff_2018: int(r.eia_id) for r in mapped.itertuples()}


def _company_of(assign: pd.DataFrame) -> pd.Series:
    mapping = _tariff_company()
    ids = assign["tariff_id"].map(mapping)
    parsed = pd.to_numeric(
        assign["tariff_id"].str.extract(r"^eia\d{4}_(\d+)$")[0], errors="coerce"
    )
    return ids.fillna(parsed)


def _sales_path(year: int):
    if year in SALES_FILES:
        return SALES_FILES[year]
    folder = config.RAW / "eia861_multi" / f"f861{year}"
    found = sorted(folder.glob("Sales_Ult_Cust_*.xlsx"))
    if not found:
        raise FileNotFoundError(
            f"No sales file of {year} in {folder}: set DOWNLOAD_EIA861_YEARS = True "
            "in config.py and run 01_download_data.py."
        )
    return found[0]


def _sales(year: int) -> pd.DataFrame:
    """Residential sales and customers of every utility of the state in one year."""
    path = _sales_path(year)
    labels = [str(x) for x in pd.read_excel(path, header=None, nrows=3).iloc[2]]
    raw = pd.read_excel(path, header=None, skiprows=3)
    raw = raw[(raw[6] == config.STATE) & (raw[4] == "Bundled")]
    d = raw[[1, 2, labels.index("Megawatthours"), labels.index("Count")]].copy()
    d.columns = ["eia_id", "name", "mwh", "customers"]
    for c in ("eia_id", "mwh", "customers"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["customers"] > 0]
    d = d.groupby("eia_id").agg(
        name=("name", "first"), mwh=("mwh", "sum"), customers=("customers", "sum")
    )
    d["kwh_per_customer"] = ey.sales_per_customer(d["mwh"], d["customers"])
    return d


def section_b_level(
    years: pd.DataFrame, scales: dict | None = None, write: bool = True
) -> pd.DataFrame:
    """Climate multipliers and level factor of every company.

    The level factor of each company and year of ``config.LEVEL_RECENT_YEARS`` and
    ``config.LEVEL_EARLIER_YEARS`` is the change of its sales per customer since the
    baseline year over what the climate of that year gives
    (``expected_year.level_factors``). The level of a company is the mean of its
    recent years (``expected_year.company_level_summary``); a company without enough
    recent years takes the level of the state times its own deviation in the earlier
    years. Writes ``company_level_factors_<state>.csv`` and
    ``tract_climate_multipliers_<state>.csv`` in ``data/interim`` and the table of
    every year, ``electricity_level_by_company_year_<state>.csv``, in
    ``data/results/tables``. ``scales`` replaces the response scales of the
    configuration (keys ``heating`` and ``cooling``) and with ``write=False`` nothing
    is written (sensitivity of section E).
    """
    dwellings = climate_fit.read_dwellings(config.STATE)
    dd_base = pd.read_csv(
        config.INTERIM / f"climate_degree_days_{STATE}.csv", dtype={"id": str}
    )
    lines = {
        use: climate_fit.fit_sensitivity(use, dwellings, dd_base)
        for use in ("heating", "cooling")
    }
    base = years[years["year"] == config.PV_YEAR].set_index("id")
    scale = scales or {
        "heating": config.EXPECTED_HEATING_RESPONSE_SCALE,
        "cooling": config.EXPECTED_COOLING_RESPONSE_SCALE,
    }

    def multipliers(target: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=base.index)
        for use, col in (("heating", "hdd"), ("cooling", "cdd")):
            out[use], outside = ey.climate_multipliers(
                lines[use], target.loc[base.index, col], base[col], scale[use]
            )
            logging.info(
                "%s: mean multiplier %.3f, %d tracts outside the fit range",
                use,
                out[use].mean(),
                int(outside.sum()),
            )
        return out

    level_year = years[years["year"] == config.LEVEL_YEAR].set_index("id")
    expected = ey.window_mean(years, config.EXPECTED_WINDOW, ["hdd", "cdd"]).set_index(
        "id"
    )
    tract = pd.DataFrame(index=base.index)
    for name, target in (("level", level_year), ("expected", expected)):
        m = multipliers(target)
        tract[f"heating_{name}"] = m["heating"]
        tract[f"cooling_{name}"] = m["cooling"]
    if write:
        tract.reset_index().rename(columns={"index": "GEOID", "id": "GEOID"}).to_csv(
            config.INTERIM / f"tract_climate_multipliers_{STATE}.csv", index=False
        )

    elec = _tract_electricity()
    assign = pd.read_csv(
        config.INTERIM / f"tract_assignment_electricity_validation_{STATE}.csv",
        dtype={"GEOID": str},
    )
    assign["eia_id"] = _company_of(assign)
    state_level = assign["eia_id"].isna()

    def company_ratio(multiplier: pd.DataFrame) -> pd.Series:
        joined = elec.assign(GEOID=elec["GEOID"].astype(str)).merge(
            multiplier.rename(columns={"heating": "m_h", "cooling": "m_c"})
            .rename_axis("GEOID")
            .reset_index(),
            on="GEOID",
        )
        pairs = assign.merge(joined, on="GEOID")
        return ey.electricity_climate_ratio(
            pairs["total"],
            pairs["heating"],
            pairs["cooling"],
            pairs["m_h"],
            pairs["m_c"],
            weight=pairs["share"],
            groups=pairs["eia_id"].fillna(-1).astype(int),
        )

    sales_base = _sales(config.PV_YEAR)
    yearly = {}
    for year in [*config.LEVEL_EARLIER_YEARS, *config.LEVEL_RECENT_YEARS]:
        target = years[years["year"] == year].set_index("id")
        ratio = company_ratio(multipliers(target))
        sales = _sales(year)
        both = (
            pd.DataFrame({"ratio": ratio})
            .join(sales_base["kwh_per_customer"].rename("base"))
            .join(sales["kwh_per_customer"].rename("year"))
        )
        both = both[(both.index > 0) & both["base"].notna() & both["year"].notna()]
        yearly[year] = pd.Series(
            ey.level_factors(both["base"], both["year"], both["ratio"]),
            index=both.index,
        )
    by_year = pd.DataFrame(yearly).reindex(sales_base.index)
    summary = ey.company_level_summary(
        by_year,
        sales_base["customers"],
        config.LEVEL_RECENT_YEARS,
        config.LEVEL_EARLIER_YEARS,
        config.LEVEL_MIN_RECENT_YEARS,
    )
    state_value = summary.attrs["state_level"]
    expected_ratio = company_ratio(multipliers(expected)).rename(
        "climate_ratio_expected"
    )
    table = (
        summary.join(
            sales_base[["name", "customers", "kwh_per_customer"]].add_suffix("_2018")
        )
        .join(expected_ratio)
        .rename(columns={"source": "level_source"})
    )
    table.index.name = "eia_id"
    table.loc[-1] = {
        "level_factor": state_value,
        "level_source": "state",
        "climate_ratio_expected": expected_ratio.get(-1, np.nan),
    }
    logging.info(
        "level of the state %.3f; %d companies with their own level, %d relative to "
        "the state, %d with the level of the state; %.1f%% of the assigned shares "
        "have no company",
        state_value,
        int((summary["source"] == "company").sum()),
        int((summary["source"] == "relative").sum()),
        int((summary["source"] == "state").sum()),
        100 * assign.loc[state_level, "share"].sum() / assign["share"].sum(),
    )
    table.attrs["multipliers"] = tract
    if not write:
        return table
    table.reset_index().to_csv(
        config.INTERIM / f"company_level_factors_{STATE}.csv", index=False
    )
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    by_year.join(sales_base["name"]).join(
        sales_base["customers"].rename("customers_2018")
    ).to_csv(results / f"electricity_level_by_company_year_{STATE}.csv")
    return table


def _eia_annual(path) -> pd.Series:
    """Annual series of an Energy Information Administration table by decade."""
    table = next(t for t in pd.read_html(path) if "Decade" in t.columns)
    out = {}
    for row in table.itertuples(index=False):
        decade = int(str(row[0])[:4])
        for k, value in enumerate(row[1:]):
            if pd.notna(value):
                out[decade + k] = float(value)
    return pd.Series(out)


def _gas_level(households: pd.Series, years: pd.DataFrame) -> float:
    """Level factor of the natural gas of the state: mean of the years of the config.

    The factor of each year of ``config.GAS_LEVEL_YEARS`` is the gas sold per
    residential customer over what the climate alone gives from the baseline year
    (``expected_year.gas_level_factor``). The values of every year, their spread and
    the mean with the slope of the climate moved by its uncertainty are written in
    ``gas_level_by_year_<state>.csv`` and ``gas_level_summary_<state>.csv``
    (``data/results/tables``).
    """
    folder = config.RAW / "eia_state_totals_ut"
    use = _eia_annual(folder / "n3010ut2A.htm")
    customers = _eia_annual(folder / "na1501_sut_8a.htm")
    kwh = config.GAS_BTU_PER_CUBIC_FOOT * 1.0e6 / 3412.14
    all_years = [config.PV_YEAR, *config.GAS_LEVEL_YEARS]
    per = {y: use[y] * kwh / customers[y] for y in all_years}
    hdd = {
        y: np.average(
            years[years["year"] == y].set_index("id")["hdd"].loc[households.index],
            weights=households,
        )
        for y in all_years
    }
    base = config.PV_YEAR
    slope = config.GAS_SLOPE_KWH_PER_1000_HDD
    rows = []
    for y in config.GAS_LEVEL_YEARS:
        climate_only = per[base] + slope * (hdd[y] - hdd[base]) / 1000
        rows.append(
            {
                "year": y,
                "gas_per_customer_kwh": per[y],
                "heating_degree_days": hdd[y],
                "climate_only_kwh": climate_only,
                "level_factor": ey.gas_level_factor(
                    per[base], per[y], hdd[base], hdd[y], slope
                ),
            }
        )
    table = pd.DataFrame(rows)
    stats = ey.summarize_levels(table["level_factor"])
    summary = [{"statistic": k, "value": v} for k, v in stats.items()]
    for scale in (0.65, 1.35):
        moved = [
            ey.gas_level_factor(per[base], per[y], hdd[base], hdd[y], slope * scale)
            for y in config.GAS_LEVEL_YEARS
        ]
        summary.append(
            {"statistic": f"mean_slope_x{scale}", "value": float(np.mean(moved))}
        )
    after = table[table["year"] >= 2022]["level_factor"]
    summary.append(
        {"statistic": "mean_without_2020_2021", "value": float(after.mean())}
    )
    summary.append({"statistic": "baseline_gas_per_customer_kwh", "value": per[base]})
    summary.append({"statistic": "baseline_heating_degree_days", "value": hdd[base]})
    out = config.ROOT / "data" / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"gas_level_by_year_{STATE}.csv", index=False)
    pd.DataFrame(summary).to_csv(out / f"gas_level_summary_{STATE}.csv", index=False)
    logging.info(
        "gas level by year:\n%s\nmean %.4f, sd %.4f, standard error %.4f",
        table.round(3),
        stats["mean"],
        stats["sd"],
        stats["se"],
    )
    return stats["mean"]


def section_c_monthly(years: pd.DataFrame, companies: pd.DataFrame) -> None:
    """Monthly energy of the dwellings in the expected year."""
    monthly = pd.read_parquet(MONTHLY)
    mult = pd.read_csv(
        config.INTERIM / f"tract_climate_multipliers_{STATE}.csv", dtype={"GEOID": str}
    ).set_index("GEOID")
    keys = monthly[["GEOID", "building_id"]]
    aid = pd.read_parquet(
        config.INTERIM / f"aid_dwellings_{STATE}.parquet",
        columns=["GEOID", "building_id", "electric_tariff"],
    ).drop_duplicates(["GEOID", "building_id"])
    aid["eia_id"] = _company_of(aid.rename(columns={"electric_tariff": "tariff_id"}))
    level = companies.set_index("eia_id")["level_factor"]
    state_factor = level.loc[-1]
    aid["level"] = aid["eia_id"].map(level).fillna(state_factor)
    row_level = keys.merge(aid[["GEOID", "building_id", "level"]], how="left")
    row_level = row_level["level"].fillna(state_factor).to_numpy()
    heating = mult.loc[monthly["GEOID"], "heating_expected"].to_numpy()
    cooling = mult.loc[monthly["GEOID"], "cooling_expected"].to_numpy()
    households = (
        monthly[monthly["month"] == 1].groupby("GEOID")["coef"].sum().sort_index()
    )
    gas = _gas_level(households, years)
    projected = ey.project_monthly(monthly, heating, cooling, row_level, gas)
    projected.to_parquet(
        config.ROOT / "data" / "processed" / f"end_use_monthly_expected_{STATE}.parquet"
    )
    rows = []
    for name, table in (("baseline", monthly), ("expected", projected)):
        for fuel in ("electricity", "natural_gas", "propane", "fuel_oil", "wood"):
            cols = [
                c
                for c in table.columns
                if c.startswith(fuel + "_")
                and c.endswith("_kwh")
                and c != "electricity_pv_kwh"
            ]
            total = float((table[cols].sum(axis=1) * table["coef"]).sum())
            rows.append((name, fuel, total / table["coef"].sum() * 12))
    totals = pd.DataFrame(rows, columns=["scenario", "fuel", "kwh_per_household_year"])
    tables = config.ROOT / "data" / "results" / "tables"
    totals.to_csv(tables / f"expected_year_totals_{STATE}.csv", index=False)
    logging.info("totals per household and year (kWh):\n%s", totals.round(0))


def section_d_monthly_climate() -> pd.DataFrame:
    """Degree days of every tract by month for the baseline, window and result years.

    Only the months with every day downloaded are kept.

    Writes ``climate_monthly_<state>.csv`` (``id``, ``year``, ``month``, ``hdd``,
    ``cdd``) in ``data/interim``; it is the input of the control of the expected year
    with the weather of the year of the results (``13_validation.py``).
    """
    points = climate_fit.tract_household_points()
    frames = []
    years = sorted({config.PV_YEAR, *config.EXPECTED_WINDOW, config.EXPECTED_YEAR})
    for year in years:
        files = sorted(
            (config.RAW / "climate" / f"prism_4km_tmean_daily_{year}").glob("*.tif")
        )
        dates = pd.to_datetime([f.stem[-8:] for f in files], format="%Y%m%d")
        daily = climate.prism_daily_at_points(files, points["lon"], points["lat"])
        hdd, cdd = climate.monthly_degree_days(
            daily, dates.month, config.HEATING_BASE_C, config.COOLING_BASE_C
        )
        labels, mean_hdd = climate.weighted_group_mean(
            hdd.T, points["id"].astype(str), points["weight"]
        )
        _, mean_cdd = climate.weighted_group_mean(
            cdd.T, points["id"].astype(str), points["weight"]
        )
        days = pd.Series(dates.month).value_counts()
        for m in range(1, 13):
            full = pd.Timestamp(year=year, month=m, day=1).days_in_month
            if days.get(m, 0) != full:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "id": labels,
                        "year": year,
                        "month": m,
                        "hdd": mean_hdd[:, m - 1],
                        "cdd": mean_cdd[:, m - 1],
                    }
                )
            )
        logging.info("monthly climate %d done", year)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(config.INTERIM / f"climate_monthly_{STATE}.csv", index=False)
    return out


def section_e_response_sensitivity(years: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity of the level of the electricity and of the climate to the scales.

    Repeats section B with other response scales of the heating and of the cooling
    (``config.RESPONSE_SENSITIVITY``) and writes, for each pair, the level of the state
    and of the main company and the mean climate multipliers of the expected year, in
    ``response_scale_sensitivity_<state>.csv`` (``data/results/tables``).
    """
    rows = []
    for heating, cooling in config.RESPONSE_SENSITIVITY:
        table = section_b_level(
            years, scales={"heating": heating, "cooling": cooling}, write=False
        )
        m = table.attrs["multipliers"]
        rows.append(
            {
                "heating_scale": heating,
                "cooling_scale": cooling,
                "state_level": table.loc[-1, "level_factor"],
                "main_company_level": table.loc[14354, "level_factor"],
                "level_min": table["level_factor"].min(),
                "level_max": table["level_factor"].max(),
                "heating_multiplier_expected": m["heating_expected"].mean(),
                "cooling_multiplier_expected": m["cooling_expected"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    path = config.ROOT / "data" / "results" / "tables"
    out.to_csv(path / f"response_scale_sensitivity_{STATE}.csv", index=False)
    logging.info("response scales:" + chr(10) + "%s", out.round(3).to_string())
    return out


def main() -> None:
    """Run the sections."""
    logging.basicConfig(level=logging.INFO)
    years = section_a_climate()
    companies = section_b_level(years).reset_index()
    section_c_monthly(years, companies)
    section_d_monthly_climate()
    section_e_response_sensitivity(years)


if __name__ == "__main__":
    main()
