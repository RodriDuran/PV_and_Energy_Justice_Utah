"""Energy burden of the households of each tract, with the income calibrated.

Run from the project root: ``python analysis/14_energy_burden.py``. It needs the
annual bill of every dwelling (``12_energy_cost.py``, mode by year), the ResStock
annual results, the 2014-2018 Census table of household income by tract moved to the
2020 tracts (``02_housing_stock.py``) and the five-year microdata
(``config.DOWNLOAD_PUMS``).

Section A. Calibration of the income. The dwellings of each tract keep their ResStock
order of income and take the distribution of the Census table of household income of
the tract (16 bins, 2018 dollars); the income of a row is the median of its bin in the
five-year microdata of the state, and a share of the first bin (the one of the zone of
microdata, or of the state when the zone has fewer than 20 records in that bin) has no
positive income. The bill of each dwelling is not changed. The table is a survey
estimate, so the calibration is repeated ``config.BURDEN_DRAWS`` times with the bin
counts drawn within their margins of error. For each tract: the share of households
over each threshold of ``config.BURDEN_THRESHOLDS`` with the income of ResStock, with
the calibrated income (central value and the 2.5 and 97.5 percentiles of the draws),
and for the two levels of the bill (the modeled one and the one multiplied by
``config.BILL_DECLARED_FACTOR``). Sensitivity (``_spread`` columns): the bill of
each dwelling is also multiplied by an independent lognormal factor of mean 1 whose
coefficient of variation brings the spread of the modeled bills of the detached
owner-occupied dwellings to the one of the same homes in the Residential Energy
Consumption Survey of 2020 (``config.RECS_SPREAD_STATES``); the modeled bills are
less spread than the surveyed ones, which understates the tail of the burden. It
is a sensitivity, not the main result. Poverty after energy: for each tract, the
share of households whose income minus the annual bill is below the official poverty
line of 2018 of their size (Census Bureau, weighted average by size; the size is the
one of the ResStock dwelling), alone and with a bill above the median of the state,
and the mean shortfall of those households as a fraction of the line, with the two
levels of the bill, ResStock and calibrated incomes, and the interval of the draws.
Writes ``data/processed/tract_burden_<state>.csv`` and, for the comparison with
the microdata (``13_validation.py``, section Q), the calibrated rows
``data/interim/calibrated_incomes_<state>.parquet``. The calibration is a
calibration, not a validation: the table and the microdata come from the same
survey. Valid for Utah, with the state as argument of the paths and files.

Section B. The same for the expected year (``config.RUN_EXPECTED_COST``): the bills
are those of the expected year (``12_energy_cost.py``, section G), the table of
income and the medians of the bins are those of ``config.INCOME_TABLE_YEAR`` (the
last year available; five-year microdata with ``config.DOWNLOAD_PUMS_INCOME`` and
zones of the 2020 geography), and the calibrated incomes, the ResStock incomes and
the poverty lines are moved to the dollars of ``config.INCOME_PRICE_YEAR`` with the
consumer price index (``data/reference/cpi_u_annual.csv``). The real growth of the
income after the year of the table is not included. Writes
``tract_burden_expected_<state>.csv`` and
``calibrated_incomes_expected_<state>.parquet``. Both sections also save the draws
of the modeled level (``burden_draws[_expected]_<state>.parquet``) to measure how much
of the order of the tracts is sampling error of the tables of income.

Section C. Sensitivity to the cost of wood and propane (flag RUN_FUEL_SENSITIVITY).
The central estimate of sections A and B is computed again, without simulations of the
table, with the cost of the fuel multiplied by a scale: wood with a stove efficiency
of ``config.WOOD_EFFICIENCY_RANGE`` (the cost is inversely proportional to it), wood
at the market price of ``config.WOOD_MARKET_PRICE`` dollars per million Btu (the
declared cash cost leaves out the wood that the household cuts itself), and propane
at the lowest and the highest annual price of the table of fuel prices.
Writes ``tract_burden[_expected]_<case>_<state>.csv`` and the summary
``data/results/tables/fuel_sensitivity_<mode>_<state>.csv`` (share of households over
6 % and 10 % and in poverty after the energy, weighted by households, and rank
correlation of the tracts with the central estimate).

Section D. Confidence of the result of each tract (``config.CONFIDENCE_LOW`` and
``config.CONFIDENCE_MEDIUM``). Combines the width of the interval of the share over
6 % (section A), the coefficient of variation of the annual bill (12_energy_cost.py,
section B), the share of households with propane or wood, the share of rural
population (2020 Census, urban and rural population of the tract), the effective
number of dwellings of the reweighting and the share of the area of the tract in
tribal land (2020 relationship file of tribal areas and tracts, a column to report,
not part of the class). Writes ``data/processed/tract_confidence_<state>.csv``.

Section E. Robustness of the priority class of each tract. With the draws of section A
and B, the probability that each tract is in the ``config.PRIORITY_SHARE`` of tracts
with the highest share over 6 % and with the highest share of poverty after the energy
(rank within each draw), and the 5 and 95 percentiles of its rank. Writes
``data/processed/tract_priority_probability[_expected]_<state>.csv``.
"""

import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import justice_distributive as jd
from utah_ejpi import utils, validation

STATE = config.STATE.lower()
MIN_ZONE_RECORDS = 20
LEVELS = {"modeled": 1.0, "declared": config.BILL_DECLARED_FACTOR}
# Heating fuel of ResStock and of the microdata of the survey (code HFL) in the classes
# of the ordering of the incomes.
FUEL_CLASS = {"Natural Gas": "natural_gas", "Propane": "propane", "Wood": "wood"}
SURVEY_FUEL = {1: "natural_gas", 2: "propane", 6: "wood"}


def _dwellings(bills_file: str, fuel_scales: dict | None = None) -> pd.DataFrame:
    """Annual bill, weight and ResStock income of every dwelling of every tract.

    ``fuel_scales`` multiplies the cost of the named fuels (sensitivity of the price
    or of the efficiency of a fuel).
    """
    bills = pd.read_parquet(config.INTERIM / bills_file)
    if fuel_scales:
        bills = bills.assign(
            total=bills["total"] * bills["energy_type"].map(fuel_scales).fillna(1.0)
        )
    per_dwelling = (
        bills.groupby(["GEOID", "building_id"])
        .agg(bill=("total", "sum"), weight=("weight", "max"))
        .reset_index()
    )
    attributes = validation.resstock_household_incomes(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )[["building_id", "income", "occupants", "tenure_group", "building_group"]]
    fuel = pd.read_parquet(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet",
        columns=["bldg_id", "in.heating_fuel"],
    ).rename(columns={"bldg_id": "building_id", "in.heating_fuel": "fuel"})
    fuel["fuel"] = fuel["fuel"].map(FUEL_CLASS).fillna("other")
    attributes = attributes.merge(fuel, on="building_id", how="left")
    return per_dwelling.merge(attributes, on="building_id", how="inner")


def _bill_spread(dwellings: pd.DataFrame, write: bool = True) -> float:
    """Extra coefficient of variation of the bill, from the Energy Consumption Survey.

    The reference is the coefficient of variation of the total annual cost
    (``TOTALDOL``) of the detached owner-occupied homes (``TYPEHUQ`` 2,
    ``KOWNRENT`` 1) of ``config.RECS_SPREAD_STATES``; the modeled one is the one of
    the bills of the detached owner-occupied dwellings of the state. Writes
    ``data/interim/bill_spread_<state>.csv`` for the comparison with the microdata
    (only with ``write``).
    """
    recs = pd.read_csv(
        config.RECS_FILE,
        usecols=["state_postal", "TYPEHUQ", "KOWNRENT", "NWEIGHT", "TOTALDOL"],
    )
    group = recs[
        recs["state_postal"].isin(config.RECS_SPREAD_STATES)
        & (recs["TYPEHUQ"] == 2)
        & (recs["KOWNRENT"] == 1)
    ]
    reference = jd.coefficient_of_variation(group["TOTALDOL"], group["NWEIGHT"])
    own = dwellings[
        (dwellings["tenure_group"] == "owner")
        & (dwellings["building_group"] == "detached")
    ]
    modeled = jd.coefficient_of_variation(own["bill"], own["weight"])
    extra = jd.extra_spread_cv(reference, modeled)
    if write:
        pd.DataFrame(
            [
                {
                    "reference_cv": reference,
                    "reference_households": len(group),
                    "modeled_cv": modeled,
                    "extra_cv": extra,
                }
            ]
        ).to_csv(config.INTERIM / f"bill_spread_{STATE}.csv", index=False)
    logging.info(
        "spread of the bill: reference %.3f (%d households), modeled %.3f, extra %.3f",
        reference,
        len(group),
        modeled,
        extra,
    )
    return extra


def _table(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the counts and margins of error of the 16 bins by tract."""
    if year == config.ACS_BASELINE_YEAR:
        table = pd.read_csv(
            config.INTERIM / f"acs5_{year}_tracts2020" / f"B19001_tract_{STATE}.csv",
            dtype={"GEOID": str},
        )
    else:
        table = pd.read_csv(
            config.RAW / "acs" / f"acs5_{year}" / "B19001_tract_us.csv",
            dtype={"GEOID": str},
        )
        table = table[table["GEOID"].str.startswith(config.STATE_FIPS)]
    names = [f"B19001_{i:03d}" for i in range(2, 18)]
    estimate = table.pivot(index="GEOID", columns="variable", values="estimate")
    moe = table.pivot(index="GEOID", columns="variable", values="moe")
    return estimate[names], moe[names]


def _nonpositive_share(pums: pd.DataFrame, zone_of_tract: pd.Series) -> pd.Series:
    """Share of the first bin without positive income, by tract (zone or state)."""
    low = pums[pums["income"] < jd.INCOME_BIN_LIMITS[1]].copy()
    low["none"] = (low["income"] <= 0.0).astype(float)
    state = float((low["weight"] * low["none"]).sum() / low["weight"].sum())
    by_zone = low.groupby("puma").apply(
        lambda g: pd.Series(
            {
                "records": len(g),
                "share": (g["weight"] * g["none"]).sum() / g["weight"].sum(),
            }
        ),
        include_groups=False,
    )
    share = by_zone["share"].where(by_zone["records"] >= MIN_ZONE_RECORDS, state)
    return zone_of_tract.map(share).fillna(state)


def _rows(dwellings: pd.DataFrame, calibrated: pd.DataFrame) -> pd.DataFrame:
    """Rows with the bill, the income of the row and its weight in households."""
    out = calibrated.merge(
        dwellings[["GEOID", "building_id", "bill", "weight", "occupants"]],
        on=["GEOID", "building_id"],
        how="left",
    ).rename(columns={"occupants": "size"})
    out["weight"] = out["weight"] * out["fraction"]
    return out


def _zones_2020() -> pd.Series:
    """Public use microdata zone (2020 geography) of each tract of the state."""
    relation = pd.read_csv(
        config.RAW
        / "geography"
        / "relationship_tract_puma_2020"
        / "2020_Census_Tract_to_2020_PUMA.txt",
        dtype=str,
        encoding="utf-8-sig",
    )
    relation = relation[relation["STATEFP"] == config.STATE_FIPS]
    relation["GEOID"] = relation["STATEFP"] + relation["COUNTYFP"] + relation["TRACTCE"]
    return relation.set_index("GEOID")["PUMA5CE"]


def section_a_calibrated_burden() -> None:
    """Calibrate the incomes of 2018 to the Census table and compute the burden."""
    _calibrated_burden(expected=False)


def section_b_expected_burden() -> None:
    """Compute the burden of the expected year with the table of the last year."""
    _calibrated_burden(expected=True)


def _calibrated_burden(
    expected: bool, fuel_scales: dict | None = None, tag: str = ""
) -> None:
    """Calibrate the incomes to the Census table and compute the burden by tract.

    With ``expected`` the bills are those of the expected year, the table and the
    bin medians those of ``config.INCOME_TABLE_YEAR`` (zones of the 2020 geography),
    and the incomes and the poverty lines are moved to the dollars of
    ``config.INCOME_PRICE_YEAR`` with the consumer price index. With ``tag`` (a
    sensitivity of the cost of a fuel, see ``fuel_scales``) only the central estimate
    is computed, without simulations of the table, and the file name carries the tag.
    """
    suffix = ("_expected" if expected else "") + (f"_{tag}" if tag else "")
    if expected:
        bills_file = f"dwelling_cost_expected_{STATE}.parquet"
        table_year = config.INCOME_TABLE_YEAR
        index = pd.read_csv(config.ROOT / "data" / "reference" / "cpi_u_annual.csv")
        income_factor = jd.price_factor(
            index, config.INCOME_TABLE_YEAR, config.INCOME_PRICE_YEAR
        )
        line_factor = jd.price_factor(
            index, config.ACS_BASELINE_YEAR, config.INCOME_PRICE_YEAR
        )
        pums_path = (
            config.RAW
            / f"pums_{config.INCOME_TABLE_YEAR}"
            / "5-Year"
            / f"psam_h{config.STATE_FIPS}.csv"
        )
        main_zone = _zones_2020()
        logging.info(
            "income of %d moved to %d dollars: factor %.4f; poverty lines of %d: %.4f",
            config.INCOME_TABLE_YEAR,
            config.INCOME_PRICE_YEAR,
            income_factor,
            config.ACS_BASELINE_YEAR,
            line_factor,
        )
    else:
        bills_file = f"dwelling_cost_validation_{STATE}.parquet"
        table_year = config.ACS_BASELINE_YEAR
        income_factor = 1.0
        line_factor = 1.0
        pums_path = (
            config.RAW / "pums_2018" / "5-Year" / f"psam_h{config.STATE_FIPS}.csv"
        )
        share = pd.read_csv(
            config.INTERIM / f"tract_puma_share_{STATE}.csv", dtype={"GEOID": str}
        )
        main_zone = (
            share.sort_values("share", ascending=False)
            .drop_duplicates("GEOID")
            .set_index("GEOID")["resstock_puma"]
            .str[-5:]
        )
    dwellings = _dwellings(bills_file, fuel_scales)
    spread = _bill_spread(dwellings, write=not tag)
    estimate, moe = _table(table_year)
    pums = validation.read_pums_households(pums_path)
    medians, _ = jd.bin_medians(pums["income"], pums["weight"])
    medians = medians * income_factor
    # The households with propane or wood are poorer in the survey than the dwellings of
    # ResStock with those fuels; the factor only changes the order in which the incomes
    # of the table are given to the dwellings of a tract.
    pums_fuel = pums["heating_fuel"].map(SURVEY_FUEL).fillna("other")
    order = jd.fuel_income_factors(
        dwellings["income"],
        dwellings["fuel"],
        dwellings["weight"],
        pums["income"],
        pums_fuel,
        pums["weight"],
    )
    ordered = dwellings.assign(income=dwellings["income"] * order)
    logging.info(
        "factor of the order of the income: propane %.3f, wood %.3f",
        order[dwellings["fuel"] == "propane"].iloc[0],
        order[dwellings["fuel"] == "wood"].iloc[0],
    )
    nonpositive = _nonpositive_share(pums, main_zone)
    logging.info(
        "medians of the bins: %s; share without income, state of zones: %.3f to %.3f",
        np.round(medians).astype(int).tolist(),
        nonpositive.min(),
        nonpositive.max(),
    )

    thresholds = config.BURDEN_THRESHOLDS
    names = [f"over_{round(100 * t)}" for t in thresholds]
    tracts = (
        dwellings.groupby("GEOID")
        .agg(buildings=("building_id", "nunique"), households_modeled=("weight", "sum"))
        .reset_index()
    )
    tracts["few_buildings"] = tracts["buildings"] < config.MIN_BURDEN_BUILDINGS

    plain = dwellings.assign(fraction=1.0, income=dwellings["income"] * line_factor)[
        ["GEOID", "building_id", "fraction", "income"]
    ]
    central = jd.calibrate_incomes(ordered, estimate, medians, nonpositive)
    central.to_parquet(config.INTERIM / f"calibrated_incomes{suffix}_{STATE}.parquet")

    median_cost = {
        level: jd.weighted_median(
            (dwellings["bill"] * factor).to_numpy(), dwellings["weight"].to_numpy()
        )
        for level, factor in LEVELS.items()
    }
    logging.info("median annual bill of the state by level: %s", median_cost)
    pieces = {
        "resstock": _rows(dwellings, plain),
        "calibrated": _rows(dwellings, central),
    }
    for level, factor in LEVELS.items():
        for label, source in pieces.items():
            pov = jd.residual_poverty(source, median_cost[level], factor, line_factor)
            keep = [
                "poor_residual",
                "poor_highcost",
                "depth_residual",
                "depth_highcost",
            ]
            if level == "modeled":
                keep += ["poor_before_energy", "poor_before_energy_persons"]
            names_out = {
                c: (c if c.startswith("poor_before") else f"{c}_{level}") + f"_{label}"
                for c in keep
            }
            tracts = tracts.merge(
                pov[["GEOID", *keep]].rename(columns=names_out), on="GEOID", how="left"
            )
    for level, factor in LEVELS.items():
        base = jd.energy_burden(_rows(dwellings, plain), thresholds, factor)
        cal = jd.energy_burden(_rows(dwellings, central), thresholds, factor)
        wide = jd.energy_burden(_rows(dwellings, central), thresholds, factor, spread)
        for name in names:
            tracts = tracts.merge(
                wide[["GEOID", name]].rename(columns={name: f"{name}_{level}_spread"}),
                on="GEOID",
                how="left",
            )
            for label, source in (("resstock", base), ("calibrated", cal)):
                tracts = tracts.merge(
                    source[["GEOID", name]].rename(
                        columns={name: f"{name}_{level}_{label}"}
                    ),
                    on="GEOID",
                    how="left",
                )

    rng = np.random.default_rng(0)
    cols = list(estimate.columns)
    poverty_names = ["poor_residual", "poor_highcost"]
    draws = {(level, name): [] for level in LEVELS for name in names + poverty_names}
    for _ in range(0 if tag else config.BURDEN_DRAWS):
        counts = pd.DataFrame(
            jd.sample_bin_counts(estimate.to_numpy(), moe.to_numpy(), rng),
            index=estimate.index,
            columns=cols,
        )
        rows = _rows(
            dwellings, jd.calibrate_incomes(ordered, counts, medians, nonpositive)
        )
        for level, factor in LEVELS.items():
            out = jd.energy_burden(rows, thresholds, factor).set_index("GEOID")
            for name in names:
                draws[(level, name)].append(out[name])
            pov = jd.residual_poverty(
                rows, median_cost[level], factor, line_factor
            ).set_index("GEOID")
            for name in poverty_names:
                draws[(level, name)].append(pov[name])
    if not tag:
        pieces = []
        for (level, name), series in draws.items():
            if level == "modeled":
                wide = pd.concat(series, axis=1)
                wide.columns = range(len(series))
                pieces.append(wide.stack().rename(name))
        table = pd.concat(pieces, axis=1).rename_axis(["GEOID", "draw"]).reset_index()
        table.to_parquet(
            config.INTERIM / f"burden_draws{suffix}_{STATE}.parquet", index=False
        )
    for (level, name), series in draws.items():
        if not series:
            continue
        table = pd.concat(series, axis=1)
        tracts = tracts.merge(
            pd.DataFrame(
                {
                    f"{name}_{level}_low": table.quantile(0.025, axis=1),
                    f"{name}_{level}_high": table.quantile(0.975, axis=1),
                }
            ).reset_index(),
            on="GEOID",
            how="left",
        )
    tracts.to_csv(
        config.ROOT / "data" / "processed" / f"tract_burden{suffix}_{STATE}.csv",
        index=False,
    )
    weight = tracts["households_modeled"]
    for level in LEVELS:
        for name in names:
            logging.info(
                "%s %s, households of the tracts: resstock %.3f, calibrated %.3f",
                level,
                name,
                np.average(
                    tracts[f"{name}_{level}_resstock"].fillna(0), weights=weight
                ),
                np.average(
                    tracts[f"{name}_{level}_calibrated"].fillna(0), weights=weight
                ),
            )
    for level in LEVELS:
        for name in poverty_names:
            logging.info(
                "%s %s, households of the tracts: resstock %.3f, calibrated %.3f",
                level,
                name,
                np.average(
                    tracts[f"{name}_{level}_resstock"].fillna(0), weights=weight
                ),
                np.average(
                    tracts[f"{name}_{level}_calibrated"].fillna(0), weights=weight
                ),
            )
    logging.info(
        "tracts flagged with fewer than %d buildings: %d; tracts without a table: %d",
        config.MIN_BURDEN_BUILDINGS,
        int(tracts["few_buildings"].sum()),
        int(tracts[f"{names[0]}_modeled_calibrated"].isna().sum()),
    )


def section_d_confidence() -> None:
    """Confidence class of each tract and the columns that give it."""
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")
    table = pd.DataFrame(
        {
            "burden_interval_width": burden["over_6_modeled_high"]
            - burden["over_6_modeled_low"]
        }
    )
    uncertainty = pd.read_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"tract_cost_uncertainty_validation_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")
    table["bill_cv"] = uncertainty["cv"]
    dwellings = _dwellings(f"dwelling_cost_validation_{STATE}.parquet")
    solid = dwellings["fuel"].isin(["propane", "wood"])
    dwellings["solid"] = solid * dwellings["weight"]
    by_tract = dwellings.groupby("GEOID")
    table["wood_propane_share"] = by_tract["solid"].sum() / by_tract["weight"].sum()
    diagnostics = pd.read_csv(
        config.INTERIM / f"reweighting_diagnostics_{config.STOCK_METHOD}_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")
    table["effective_n"] = diagnostics["effective_n"]
    table["small_effective_n"] = (
        table["effective_n"] < config.CONFIDENCE_MIN_EFFECTIVE_N
    ).astype(float)
    population = pd.read_csv(
        config.RAW / "census_2020" / f"P2_dhc2020_tract_{STATE}.csv",
        dtype={"GEOID": str},
    ).pivot(index="GEOID", columns="variable", values="estimate")
    table["rural_share"] = population["P2_003N"] / population["P2_001N"]
    relation = pd.read_csv(
        config.RAW
        / "geography"
        / "relationship_aiannh_tract_2020"
        / "tab20_aiannh20_tract20_natl.txt",
        sep="|",
        dtype=str,
        encoding="utf-8-sig",
    )
    relation = relation[
        relation["GEOID_TRACT_20"].str.startswith(config.STATE_FIPS)
        & relation["GEOID_AIANNH_20"].fillna("").ne("")
    ]
    part = relation.groupby("GEOID_TRACT_20")["AREALAND_PART"].apply(
        lambda x: x.astype(float).sum()
    )
    whole = (
        relation.groupby("GEOID_TRACT_20")["AREALAND_TRACT_20"].first().astype(float)
    )
    table["tribal_area_share"] = (part / whole).clip(upper=1.0)
    table["tribal_area_share"] = table["tribal_area_share"].fillna(0.0)
    table["confidence"] = utils.confidence_class(
        table, config.CONFIDENCE_LOW, config.CONFIDENCE_MEDIUM
    )
    table = table.reset_index().rename(columns={"index": "GEOID"})
    table.to_csv(
        config.ROOT / "data" / "processed" / f"tract_confidence_{STATE}.csv",
        index=False,
    )
    counts = table["confidence"].value_counts().to_dict()
    logging.info("confidence of the tracts: %s", counts)


def section_e_priority_probability(expected: bool) -> None:
    """Probability of each tract of being in the priority class, by draws."""
    suffix = "_expected" if expected else ""
    draws = pd.read_parquet(config.INTERIM / f"burden_draws{suffix}_{STATE}.parquet")
    out = None
    for name in ("over_6", "poor_residual"):
        wide = draws.pivot(index="GEOID", columns="draw", values=name)
        rank = wide.rank(ascending=False, method="first")
        cutoff = max(1, int(round(config.PRIORITY_SHARE * len(wide))))
        part = pd.DataFrame(
            {
                f"{name}_probability_priority": (rank <= cutoff).mean(axis=1),
                f"{name}_rank_p05": rank.quantile(0.05, axis=1),
                f"{name}_rank_p95": rank.quantile(0.95, axis=1),
            }
        )
        out = part if out is None else out.join(part)
    out.reset_index().to_csv(
        config.ROOT
        / "data"
        / "processed"
        / f"tract_priority_probability{suffix}_{STATE}.csv",
        index=False,
    )
    for name in ("over_6", "poor_residual"):
        probability = out[f"{name}_probability_priority"]
        logging.info(
            "%s%s: tracts with probability >= 0.8: %d, 0.5 to 0.8: %d, below 0.5 "
            "but above 0.05: %d",
            name,
            suffix,
            int((probability >= 0.8).sum()),
            int(((probability >= 0.5) & (probability < 0.8)).sum()),
            int(((probability < 0.5) & (probability > 0.05)).sum()),
        )


def _fuel_cases(year: int) -> dict[str, dict]:
    """Scales of the cost of wood and propane for each case of the sensitivity."""
    prices = pd.read_csv(config.TARIFF_REFERENCE / "fuel_prices.csv")
    wood = prices[(prices["energy_type"] == "wood") & (prices["year"] == year)]
    propane = prices[prices["energy_type"] == "propane"]
    base = float(propane.loc[propane["year"] == year, "price_usd_per_mmbtu"].iloc[0])
    cases = {}
    for efficiency in config.WOOD_EFFICIENCY_RANGE:
        cases[f"wood_efficiency_{efficiency:g}"] = {
            "wood": config.WOOD_EFFICIENCY / efficiency
        }
    wood_price = float(wood["price_usd_per_mmbtu"].iloc[0])
    for market in config.WOOD_MARKET_PRICE:
        cases[f"wood_market_{market:g}"] = {"wood": market / wood_price}
    annual = propane[propane["year"].between(*config.PROPANE_PRICE_YEARS)]
    low, high = annual["price_usd_per_mmbtu"].min(), annual["price_usd_per_mmbtu"].max()
    cases["propane_low"] = {"propane": float(low) / base}
    cases["propane_high"] = {"propane": float(high) / base}
    if config.PROPANE_BILL_TO_DECLARED:
        # The bill without the correction to the declared cost (12_energy_cost.py).
        factor = pd.read_csv(
            config.ROOT
            / "data"
            / "results"
            / "tables"
            / f"propane_bill_factor_{STATE}.csv"
        )["factor"][0]
        cases["propane_uncorrected"] = {"propane": 1.0 / float(factor)}
    return cases


def section_c_fuel_sensitivity(expected: bool) -> None:
    """Burden with the cost of wood and propane changed (central estimate only)."""
    suffix = "_expected" if expected else ""
    year = int(config.TARIFF_DATE[:4]) if expected else config.PV_YEAR
    central = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden{suffix}_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")
    columns = [
        "over_6_modeled_calibrated",
        "over_10_modeled_calibrated",
        "poor_residual_modeled_calibrated",
        "poor_highcost_modeled_calibrated",
    ]
    rows = []

    def _summary(label: str, scales: dict, table: pd.DataFrame) -> None:
        weight = table["households_modeled"]
        row = {"case": label, "scales": str(scales)}
        for column in columns:
            row[column] = np.average(table[column].fillna(0), weights=weight)
            row[column + "_rank_corr"] = table[column].corr(
                central[column].reindex(table.index), method="spearman"
            )
        rows.append(row)

    _summary("central", {}, central)
    for label, scales in _fuel_cases(year).items():
        _calibrated_burden(expected, scales, label)
        table = pd.read_csv(
            config.ROOT
            / "data"
            / "processed"
            / f"tract_burden{suffix}_{label}_{STATE}.csv",
            dtype={"GEOID": str},
        ).set_index("GEOID")
        _summary(label, scales, table)
        logging.info("sensitivity %s done", label)
    out = config.ROOT / "data" / "results" / "tables"
    mode = "expected" if expected else "baseline"
    pd.DataFrame(rows).to_csv(out / f"fuel_sensitivity_{mode}_{STATE}.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_calibrated_burden()
    if config.RUN_EXPECTED_COST:
        section_b_expected_burden()
    section_d_confidence()
    if config.RUN_FUEL_SENSITIVITY:
        section_c_fuel_sensitivity(expected=False)
        if config.RUN_EXPECTED_COST:
            section_c_fuel_sensitivity(expected=True)
