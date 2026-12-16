"""Validation of the link between the tracts and the modeled ResStock dwellings.

Run from the project root: ``python analysis/13_validation.py``. It needs the
results of ``02_housing_stock.py`` and the Census tables of ``01_download_data.py``.

Section A. Composition: the dwellings chosen for each tract are compared with the
Census counts of heating fuel, bedrooms, household size and air conditioning
(``data/results/tables/``).

Section B. Energy: the modeled consumption of heating and cooling is compared with
the 2020 Residential Energy Consumption Survey (RECS) households of Utah, by group.

Section C. Energy: the ordering of the tracts is compared with the LEAD tool
expenditure on electricity, gas and other fuels (rank correlation).

Section D. Known population: each county and each PUMA of ResStock is estimated
without using its own dwellings and compared with its true mean (leave-one-unit-out).

Section E. Wake-up and bed times of the time use survey: the rule of
``comfort_gap.sleep_times`` is compared with two published rules (Knutson and
Lauderdale; Basner and Dinges) on the same diaries, with the medians and quartiles
by day type and the window of a household of one to four persons that each rule gives.

Section F. Composition: the energy of each tract by fuel with and without the change
by composition (regression on the Census shares) is compared with the LEAD
expenditure (rank correlation), to see whether adding the change improves the
agreement.

Section G. Seasonal pattern: the modeled natural gas and electricity of each month
are compared with the residential gas and electricity sold in the state that month
(Energy Information Administration, 2018), by the share of the year that falls in each
month and by the error of each month, with the modeled heating and cooling next to the
totals.

Section H. Origin of the seasonal differences: the modeled end uses against the RECS
households, what the monthly pattern would be with some uses at the RECS level, the
billing lag of the monthly series and the gas customers that are not in the model.

Section I. Other states: the end uses of ResStock against RECS and the total gas and
electricity against the totals sold, for the neighbors of the study state and states of
a different climate, to see whether the differences found in section H repeat.

Section J. Cost: the modeled bill of the dwellings billed with the tariffs of
``config.MEASURED_YEAR`` (``12_energy_cost.py``) is compared with the revenue, the
energy sold and the customers that the utilities report to the Energy Information
Administration in the residential sector (form EIA-861): in the territory of Rocky
Mountain Power, the one with a real tariff for most of the state, and in the whole
state. The revenue reported does not include the sales tax (its treatment is not
documented by the agency and is supported by the price check), so the modeled
revenue is the bill less the tax. The households of the 2020 Census are brought to
the households of the survey year with ``config.MEASURED_YEAR_HOUSEHOLDS``, and
both results are written.

Section L. Cost: the order of the tracts by the modeled bill is compared with the LEAD
expenditure, by fuel and in total, and with the order by energy.

Section M. Income: the incomes of the ResStock dwellings (the median of the survey
cell, 2019 dollars) are compared with the incomes of the households of the Census
microdata (American Community Survey public use microdata sample, five years ending
in ``config.PUMS_YEAR`` and that year alone, dollars of the last year of the file) in
each zone of microdata and in the state: mean, quantiles, share of the households
below two limits and share with zero or negative income. The dollars are not
converted between 2019 and 2018 (the price index is not verified), so the levels are
indicative; the shape of the distribution is not affected. Written to
``income_resstock_vs_pums_<state>.csv`` (by zone) and
``income_resstock_vs_pums_state_<state>.csv``.

Section N. Energy burden: the annual bill of the modeled households (tariffs of
``config.TARIFF_VALIDATION_YEAR``) over their ResStock income is compared with the cost
and income declared by the households of the Census microdata that pay their whole
energy cost apart from the rent, for the survey year alone (main comparison) and the
five years (control). The modeled households are reweighted to the mix of tenure and
type of building of the households that declare. Compared: the annual cost by class of
income, the share of households below 25,000 dollars and with no positive income, and
the share with a burden over 6 and 10 percent (no positive income counts as burden) for
the state, by class of income and by zone of microdata. Errors: replicate weights for
the microdata and resampling of the ResStock buildings for the model. The criteria were
fixed before running: cost and income inside the combined 95 percent interval (plus 7
percent of the cost for the five-year file, the spread of the yearly electricity bill
of the state in 2014-2018); burden inside the shares with the modeled bill 7 percent
lower and higher, widened by the interval; the income of ResStock is replaced by the one
of the microdata only if the state is outside the band in either limit or more than
``ZONES_OUTSIDE_LIMIT`` zones are outside it. Written to ``cost_vs_pums_<state>.csv``,
``burden_vs_pums_<state>.csv``, ``pums_not_declared_<state>.csv`` and
``burden_vs_pums_decision_<state>.csv``.

Section O. Energy burden with the incomes of the microdata: the modeled bill of
section N is kept and the income of each ResStock dwelling is replaced by the income
distribution of the five-year microdata households of the same zone of microdata,
tenure and type of building (the cell of the state when the zone has fewer than 20
households), and the result is compared with the survey year alone under the same
criteria. The survey year is part of the five-year sample, so the comparison is not
fully independent. Written to ``burden_vs_pums_substitution_<state>.csv`` and
``burden_vs_pums_substitution_decision_<state>.csv``.

Section P. Income by tract: the share of households in four classes of income of each
tract (five-year survey table of household income, 2014-2018, in 2018 dollars) is
compared with the share of the modeled households of the tract by the income of their
ResStock dwelling in 2018 dollars, and with the mean share of the tracts of the same
zone of microdata, which is what the zone alone explains. Correlation, share of the
variance explained and root mean square error, weighted by households, against the
noise of the survey shares. No income is adjusted. Written to
``income_by_tract_<state>.csv`` and ``income_by_tract_tracts_<state>.csv``.

Section Q. Energy burden with the incomes calibrated to the Census table of each
tract (``14_energy_burden.py``): the comparison of section N is repeated with the
same criteria. The income is calibrated, not validated (same survey); the test is
the pairing of the bill and the income. Written to the files of section N with
``_calibrated`` before the state.

Section R. Energy burden with an extra spread of the bill (sensitivity): section Q
with each modeled bill multiplied by an independent lognormal factor of mean 1 whose
coefficient of variation brings the modeled spread of the detached owner-occupied
homes to the one of the Residential Energy Consumption Survey (``14_energy_burden.py``).
Written to the files of section N with ``_calibrated_spread`` before the state.

Section S. Poverty after the energy cost: the share of households whose income minus
the annual energy bill is below the official poverty line of 2018 of their size
(Census Bureau, weighted average by size), alone and with a bill above the median,
and the share below the line before the energy, of the modeled households with the
calibrated incomes against the microdata households that declare their whole energy
cost, with the criteria of section N. Written to ``poverty_vs_pums_<state>.csv`` and
``poverty_vs_pums_decision_<state>.csv``.

Section T. Poverty before the energy cost against the Census table of the ratio of
income to poverty (``C17002``) of each tract: share of persons below the line, weighted
by persons, with the noise of the table. A control of the level, not an independent
validation. Written to ``poverty_vs_tract_table_<state>.csv``.

Section U. Low and high bills by size of the household: the share of households whose
annual energy cost is below half and above twice the median declared cost of the
households of the same size, modeled against the microdata that declare their whole
cost, with the criteria of section N, for the survey year and for the five years.
Written to ``low_bill_vs_pums_<state>.csv`` and
``low_bill_vs_pums_decision_<state>.csv``.

Section V. Measures of the load of the tract: the value of the tract (sum of the scores
of the counted households over all the households) against the mean score of all the
households, the cut at a score above 0.2, the squared score, the share of counted
households and the share of households with a severe load. For each measure, the
stability across two random halves of the households of each tract (rank correlation,
with the Spearman-Brown correction, mean of 20 splits), and the rank correlation and
the overlap of the fifth of the tracts with the highest value between measures. Needs
the household table of ``19_energy_load.py``. Written to
``load_measures_stability_<state>.csv`` and ``load_measures_agreement_<state>.csv``.

Section K. Baseline-year tables against recent tables: the 5-year survey 2014-2018
moved to the 2020 tracts (``02_housing_stock.py``, section D) is compared with the
survey 2020-2024 table by table. For each tract and category the share changes
and is counted as a real change when it exceeds the combined margins of error at
the 90 percent level; with no real change about 10 percent of the cells would be
flagged by chance. Only categories with at least 2 percent of the households in
one of the periods are compared. Written for all tracts and for the tracts that
did not change their boundaries (``baseline_vs_recent_<state>.csv``), and the state
shares of both periods (``baseline_vs_recent_state_<state>.csv``).

Section AC. Spatial pattern of the load of the baseline year and of the relief of the
measures (without panels), and contrast with LEAD. Global Moran's I of each quantity
with two definitions of neighbor (tracts that touch each other, and the six nearest by
centroid) and a permutation test; local Moran's I with the queen definition, with the
p-values adjusted for the many tests (Benjamini-Hochberg), and the number of tracts in
each kind of cluster. It describes the pattern; it does not validate the values.
Contrast: rank correlation and overlap of the fifth of the tracts with the highest value
between the modeled load and burden and the energy burden that LEAD gives for the same
tracts (LEAD is also a model, built with the same Census tables, so it is a convergence
of two models and not an independent check). The beneficiaries of the HEAT program are
not in the project, so that contrast is not done. Written to
``spatial_autocorrelation_<state>.csv``, ``spatial_clusters_<state>.csv``,
``spatial_cluster_counts_<state>.csv`` and ``load_vs_lead_<state>.csv``.

Section AD. Dwellings with no package of measures. The households that live in a
simulated dwelling to which neither the envelope package nor the heat pump package
applies (``43_scenario_runs.py``) are left out of the relief of every measure. Share of
the households of the state and of each tract, and by period of construction of the
dwelling. Written to ``dwellings_without_package_<state>.csv`` (by tract) and
``dwellings_without_package_by_vintage_<state>.csv``.
"""

import logging
import re
import zipfile

import numpy as np
import pandas as pd

import climate_fit
import config
from utah_ejpi import comfort_gap as cg
from utah_ejpi import energy_requirement as er
from utah_ejpi import gap_uncertainty as gu
from utah_ejpi import (
    hourly,
    housing_stock,
    resstock,
    spatial,
    uncertainty,
    utils,
    validation,
)
from utah_ejpi import justice_distributive as jd
from utah_ejpi.sensitivity import top_share_overlap

STATE_FIPS = config.STATE_FIPS
STATE = config.STATE.lower()
TABLES = {"heating_fuel": "B25117", "bedrooms": "B25042", "household_size": "B25009"}
TABLE_SUFFIX = {"B25117": "us", "B25042": STATE, "B25009": STATE}


def section_a_composition() -> None:
    """Compare the composition implied by the chosen dwellings with the Census."""
    raw, interim = config.RAW, config.INTERIM
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    dwellings = resstock.build_resstock_dwellings(
        resstock.read_resstock_annual(
            raw
            / "resstock"
            / "2025_amy2018_release_1"
            / f"metadata_annual_{STATE}"
            / f"{config.STATE}_upgrade0.parquet"
        )
    )
    weights = pd.read_csv(
        interim / f"tract_type_weights_{STATE}.csv", dtype={"GEOID": str}
    )
    donors = pd.read_csv(
        interim / f"tract_type_donors_{STATE}.csv", dtype={"GEOID": str}
    )
    # Tracts with no dwellings in the survey have nothing to compare.
    weights = weights[weights.groupby("GEOID")["weight"].transform("sum") > 0]
    donors = donors[donors["GEOID"].isin(weights["GEOID"])]

    for name, table in TABLES.items():
        acs = housing_stock.read_acs_table(
            raw / "acs" / "acs5_2024" / f"{table}_tract_{TABLE_SUFFIX[table]}.csv"
        )
        observed = validation.observed_composition(acs, name, STATE_FIPS)
        implied = validation.implied_composition(weights, donors, dwellings, name)
        by_tract, by_class = validation.composition_errors(implied, observed)
        by_tract.to_csv(
            results / f"composition_{name}_by_tract_{STATE}.csv", index=False
        )
        by_class.to_csv(
            results / f"composition_{name}_by_class_{STATE}.csv", index=False
        )
        logging.info(
            "%s: median share of dwellings to reclassify %.3f, 90th percentile %.3f",
            name,
            by_tract["tae_share"].median() / 2,
            by_tract["tae_share"].quantile(0.9) / 2,
        )

    lace = pd.read_csv(
        raw / "ac_prevalence" / "lace_2023" / "LACE_23_Tract.csv",
        dtype={"STATE": str, "COUNTY": str, "TRACT": str},
    )
    ac = validation.air_conditioning_comparison(weights, donors, dwellings, lace)
    ac.to_csv(
        results / f"composition_air_conditioning_by_tract_{STATE}.csv", index=False
    )
    logging.info(
        "air conditioning: mean difference %.3f, median absolute difference %.3f",
        ac["difference"].mean(),
        ac["difference"].abs().median(),
    )


def _energy_inputs():
    """Read the dwellings, weights, donors and degree days of Utah."""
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
    degree_days = pd.read_csv(
        interim / f"climate_degree_days_{STATE}.csv", dtype={"id": str}
    )
    weights = pd.read_csv(
        interim / f"tract_type_weights_{STATE}.csv", dtype={"GEOID": str}
    )
    weights = weights[weights["weight"] > 0]
    keys = ["GEOID", "tenure", "vintage", "building_type"]
    donors = pd.read_csv(
        interim / f"tract_type_donors_{STATE}.csv", dtype={"GEOID": str}
    )
    donors = donors.merge(weights[keys])
    return dwellings, degree_days, weights, donors


def section_b_recs() -> None:
    """Compare the modeled consumption with the RECS households of Utah."""
    dwellings, degree_days, weights, donors = _energy_inputs()
    results = config.ROOT / "data" / "results" / "tables"
    heating = climate_fit.fit_sensitivity("heating", dwellings, degree_days)
    cooling = climate_fit.fit_sensitivity("cooling", dwellings, degree_days)
    donor_energy = er.donor_level_energy(
        weights, donors, dwellings, degree_days, degree_days, heating, cooling, "linear"
    )
    recs = validation.read_recs(
        config.RAW / "recs_2020" / "recs2020_public_v7.csv", config.STATE
    )
    tables = [
        validation.compare_with_recs(recs, dwellings, donor_energy, variable)
        for variable in ("heating_kwh", "cooling_kwh")
    ]
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(results / f"recs_comparison_{STATE}.csv", index=False)
    for _, row in out[out["group_type"] == "all"].iterrows():
        logging.info(
            "%s: RECS %.0f (se %.0f) kWh, ResStock %.0f, tracts %.0f, "
            "tracts corrected %.0f",
            row["variable"],
            row["mean"],
            row["se"],
            row["resstock"],
            row["tracts_uncorrected"],
            row["tracts_corrected"],
        )


def section_c_lead() -> None:
    """Correlate the ordering of the tracts with the LEAD expenditure."""
    dwellings, degree_days, weights, donors = _energy_inputs()
    results = config.ROOT / "data" / "results" / "tables"
    heating = climate_fit.fit_sensitivity("heating", dwellings, degree_days)
    cooling = climate_fit.fit_sensitivity("cooling", dwellings, degree_days)
    energy = er.build_tract_type_energy(
        weights, donors, dwellings, degree_days, degree_days, heating, cooling, "linear"
    )
    lead = validation.read_lead_tract_means(
        config.RAW / "lead_2022" / f"{config.STATE}-2022-LEAD-data.zip",
        f"{config.STATE} AMI Census Tracts 2022.csv",
    )
    out = validation.lead_convergence(energy, lead)
    out.to_csv(results / f"lead_convergence_{STATE}.csv", index=False)
    logging.info("rank correlation with LEAD: %s", out.to_dict("records"))


def section_d_known_population() -> None:
    """Leave one county or PUMA out and compare the estimate with its true mean."""
    dwellings, degree_days, _, _ = _energy_inputs()
    results = config.ROOT / "data" / "results" / "tables"
    extra, extra_stations = climate_fit.extra_fit_data(dwellings, degree_days)
    for unit in ("county", "puma"):
        table = uncertainty.known_population_test(
            dwellings,
            degree_days,
            unit=unit,
            n_draws=config.N_DRAWS,
            seed=config.SEED,
            extra_fit_dwellings=extra,
            extra_fit_stations=extra_stations,
        )
        table.to_csv(results / f"known_population_{unit}_{STATE}.csv", index=False)
        summary = uncertainty.known_population_summary(table)
        summary.to_csv(
            results / f"known_population_summary_{unit}_{STATE}.csv", index=False
        )
        big = table[table["dwellings"] >= 30]
        summary_big = uncertainty.known_population_summary(big)
        summary_big.to_csv(
            results / f"known_population_summary_{unit}_30dwellings_{STATE}.csv",
            index=False,
        )
        logging.info(
            "%s (%d units, %d with 30 or more dwellings):\n%s",
            unit,
            len(table),
            len(big),
            summary.round(3).to_string(index=False),
        )


def _weighted_quantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    """Weighted quantile of the values that are not missing."""
    ok = values.notna()
    v, w = values[ok].to_numpy(float), weights[ok].to_numpy(float)
    order = np.argsort(v)
    cumulative = np.cumsum(w[order]) / w.sum()
    return float(v[order][np.searchsorted(cumulative, q)])


def section_e_sleep_rules() -> None:
    """Compare the sleep rule of the study with two published rules."""
    atus = config.RAW / "atus"

    def read(zip_name, member, columns):
        with zipfile.ZipFile(atus / zip_name) as z, z.open(member) as f:
            return pd.read_csv(f, usecols=columns)

    resp = read(
        "atusresp-0324.zip",
        "atusresp_0324.dat",
        ["TUCASEID", "TULINENO", "TUFNWGTP", "TUDIARYDAY", "TUYEAR"],
    )
    cps = read(
        "atuscps-0324.zip",
        "atuscps_0324.dat",
        ["TUCASEID", "TULINENO", "PRTAGE", "GESTFIPS"],
    )
    acts = read(
        "atusact-0324.zip",
        "atusact_0324.dat",
        ["TUCASEID", "TUSTARTTIM", "TUSTOPTIME", "TRCODEP"],
    )
    resp = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
    resp = resp[(resp["TUYEAR"] >= 2014) & (resp["TUYEAR"] != 2020)]
    resp = resp[resp["PRTAGE"] >= 15]
    acts = acts[acts["TUCASEID"].isin(resp["TUCASEID"])]
    rules = {
        "study": cg.sleep_times(acts),
        "knutson_lauderdale": cg.sleep_times_published(acts, "knutson_lauderdale"),
        "basner_dinges": cg.sleep_times_published(acts, "basner_dinges"),
    }
    weekend = resp["TUDIARYDAY"].isin([1, 7])
    groups = {
        "all": resp.index == resp.index,
        "weekday": ~weekend,
        "weekend": weekend,
        "state": resp["GESTFIPS"] == int(config.STATE_FIPS),
    }
    rows, windows = [], []
    for rule, times in rules.items():
        data = resp.merge(times, on="TUCASEID", how="left")
        data["bed"] = data["bed_min"].where(
            data["bed_min"] >= 720, data["bed_min"] + 1440
        )
        for group, mask in groups.items():
            d = data[np.asarray(mask)]
            row = {
                "rule": rule,
                "group": group,
                "respondents": len(d),
                "wake_identified": float(d["wake_min"].notna().mean()),
                "bed_identified": float(d["bed_min"].notna().mean()),
            }
            for name, column in (("wake", "wake_min"), ("bed", "bed")):
                for q in (0.25, 0.5, 0.75):
                    row[f"{name}_p{int(q * 100)}"] = (
                        _weighted_quantile(d[column], d["TUFNWGTP"], q) % 1440
                    )
            rows.append(row)
        table = cg.household_window_table(data, seed=config.SEED)
        windows.append(table.assign(rule=rule))
    results = config.ROOT / "data" / "results" / "tables"
    pd.DataFrame(rows).to_csv(results / f"atus_sleep_rules_{STATE}.csv", index=False)
    pd.concat(windows).to_csv(
        results / f"atus_sleep_rules_windows_{STATE}.csv", index=False
    )
    logging.info("sleep rules compared in %d respondents", len(resp))


def section_f_composition_vs_lead() -> None:
    """Compare the tract energy with and without the change by composition."""
    raw = config.RAW
    results = config.ROOT / "data" / "results" / "tables"
    dwellings = climate_fit.read_dwellings(config.STATE)
    degree_days = pd.read_csv(
        config.INTERIM / f"climate_degree_days_{STATE}.csv", dtype={"id": str}
    )
    heating = climate_fit.fit_sensitivity("heating", dwellings, degree_days)
    cooling = climate_fit.fit_sensitivity("cooling", dwellings, degree_days)
    base = pd.read_csv(
        config.INTERIM / f"tract_dwelling_weights_type_{STATE}.csv",
        dtype={"GEOID": str},
    )
    frame = er.weighted_dwelling_energy(
        base, dwellings, degree_days, degree_days, heating, cooling, "linear"
    )
    means = er.weighted_tract_means(frame)
    columns = [
        "heating_kwh_natural_gas",
        "heating_kwh_electricity",
        "heating_kwh_propane",
        "heating_kwh_fuel_oil",
        "cooling_kwh_electricity",
    ]
    stock = dwellings[dwellings["occupied"]]
    counts = housing_stock.acs_type_counts(
        housing_stock.read_acs_table(raw / "acs" / "acs5_2024" / "B25127_tract_us.csv"),
        config.STATE_FIPS,
    )
    observed = {
        name: validation.observed_composition(
            housing_stock.read_acs_table(
                raw
                / "acs"
                / "acs5_2024"
                / f"{table}_tract_{STATE if scope == 'state' else scope}.csv"
            ),
            name,
            config.STATE_FIPS,
        )
        for name, (table, scope) in config.COMPOSITION_TABLES.items()
    }
    shift = gu.composition_shift_regression(
        base,
        stock.set_index("building_id")[columns],
        housing_stock.class_indicators(stock),
        housing_stock.composition_shares(counts, observed),
        pd.get_dummies(
            stock.set_index("building_id")[
                ["tenure", "vintage", "building_type"]
            ].astype(str)
        ).astype(float),
    )
    lead = validation.read_lead_tract_means(
        raw / "lead_2022" / f"{config.STATE}-2022-LEAD-data.zip",
        f"{config.STATE} AMI Census Tracts 2022.csv",
    )
    tract = means[["GEOID", "dwellings", *columns]].copy()
    shifted = tract.copy()
    change = shift.reindex(shifted["GEOID"]).fillna(0.0)
    for column in columns:
        shifted[column] = (shifted[column].to_numpy() + change[column].to_numpy()).clip(
            min=0
        )
    rows = []
    for label, energy in (("type only", tract), ("type and composition", shifted)):
        table = validation.lead_convergence(energy, lead)
        table.insert(0, "energy", label)
        rows.append(table)
    pd.concat(rows).to_csv(results / f"composition_lead_check_{STATE}.csv", index=False)


def section_g_monthly_vs_eia() -> None:
    """Compare the modeled energy by month with the monthly totals of the state.

    The modeled natural gas and electricity (every use, electricity net of the
    generation of the panels already installed, as the sales to customers are) of
    each month are scaled to the households of the state of ``MEASURED_YEAR`` and
    compared with the residential gas and electricity sold in that month. The level
    was checked before for the whole year, so the pattern of the year is judged on
    the share of the annual total that falls in each month. The modeled heating,
    cooling and the rest of the uses (water heating, cooking, lighting, appliances)
    are written next to the totals to read where a seasonal difference comes from.
    """
    results = config.ROOT / "data" / "results" / "tables"
    directory = config.RAW / f"eia_state_totals_{STATE}"
    measured = validation.read_eia_monthly_residential(
        directory, config.STATE, config.MEASURED_YEAR
    )
    summary = pd.read_csv(
        config.INTERIM / f"tract_energy_summary_linear_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")["dwellings"]
    modeled = hourly.state_monthly_means(
        config.ROOT / "data" / "processed" / f"hourly_profiles_{STATE}", summary
    )
    households = float(config.MEASURED_YEAR_HOUSEHOLDS)
    parts = {
        "natural_gas": {
            "total": modeled["natural_gas"],
            "heating": modeled["natural_gas_heating"],
            "cooling": 0.0 * modeled["natural_gas"],
        },
        "electricity": {
            "total": modeled["electricity"] + modeled["electricity_pv"],
            "heating": modeled["electricity_heating"],
            "cooling": modeled["electricity_cooling"],
        },
    }
    rows = []
    for fuel, part in parts.items():
        observed = measured[f"{fuel}_kwh"].to_numpy()
        model = part["total"].to_numpy() * households
        share_model, share_observed = model / model.sum(), observed / observed.sum()
        for m in range(12):
            rows.append(
                {
                    "fuel": fuel,
                    "month": m + 1,
                    "measured_kwh": observed[m],
                    "modeled_kwh": model[m],
                    "error_percent": 100.0 * (model[m] / observed[m] - 1.0),
                    "share_measured_percent": 100.0 * share_observed[m],
                    "share_modeled_percent": 100.0 * share_model[m],
                    "share_error_points": 100.0 * (share_model[m] - share_observed[m]),
                    "modeled_heating_kwh": part["heating"].to_numpy()[m] * households,
                    "modeled_cooling_kwh": part["cooling"].to_numpy()[m] * households,
                }
            )
    table = pd.DataFrame(rows)
    table["modeled_other_kwh"] = (
        table["modeled_kwh"]
        - table["modeled_heating_kwh"]
        - table["modeled_cooling_kwh"]
    )
    table.to_csv(results / f"monthly_state_check_{STATE}.csv", index=False)
    for fuel, sub in table.groupby("fuel"):
        logging.info(
            "%s: year %.1f %%, correlation of the shares %.3f, largest share "
            "error %.2f points, peak month modeled %d measured %d",
            fuel,
            100.0 * (sub["modeled_kwh"].sum() / sub["measured_kwh"].sum() - 1.0),
            np.corrcoef(sub["share_modeled_percent"], sub["share_measured_percent"])[
                0, 1
            ],
            sub["share_error_points"].abs().max(),
            int(sub.loc[sub["modeled_kwh"].idxmax(), "month"]),
            int(sub.loc[sub["measured_kwh"].idxmax(), "month"]),
        )


GAS_USES = {
    "heating": (
        ("natural_gas_heating", "natural_gas_heating_hp_bkup"),
        ("BTUNGSPH",),
    ),
    "water heating": (("natural_gas_hot_water",), ("BTUNGWTH",)),
    "cooking": (("natural_gas_range_oven",), ("BTUNGCOK",)),
    "clothes dryer": (("natural_gas_clothes_dryer",), ("BTUNGCDR",)),
    "pool and spa heaters": (
        ("natural_gas_pool_heater", "natural_gas_permanent_spa_heat"),
        ("BTUNGPLHEAT", "BTUNGHTBHEAT"),
    ),
    "fireplace, grill and lighting": (
        ("natural_gas_fireplace", "natural_gas_grill", "natural_gas_lighting"),
        ("BTUNGNEC",),
    ),
}
ELECTRICITY_USES = {
    "heating": (
        (
            "electricity_heating",
            "electricity_heating_hp_bkup",
            "electricity_heating_hp_bkup_fa",
            "electricity_heating_fans_pumps",
        ),
        ("BTUELSPH", "BTUELAHUHEAT"),
    ),
    "cooling": (
        ("electricity_cooling", "electricity_cooling_fans_pumps"),
        ("BTUELCOL", "BTUELAHUCOL"),
    ),
    "water heating": (("electricity_hot_water",), ("BTUELWTH",)),
    "refrigerator and freezer": (
        ("electricity_refrigerator", "electricity_freezer"),
        ("BTUELRFG", "BTUELFRZ"),
    ),
    "cooking": (("electricity_range_oven",), ("BTUELCOK", "BTUELMICRO")),
    "clothes dryer": (("electricity_clothes_dryer",), ("BTUELCDR",)),
    "washer and dishwasher": (
        ("electricity_clothes_washer", "electricity_dishwasher"),
        ("BTUELCW", "BTUELDWH"),
    ),
    "lighting": (
        (
            "electricity_lighting_interior",
            "electricity_lighting_exterior",
            "electricity_lighting_garage",
        ),
        ("BTUELLGT",),
    ),
    "television": (("electricity_television",), ("BTUELTVREL",)),
    "electric vehicle": (("electricity_ev_charging",), ("BTUELEVCHRG",)),
    "pool and spa": (
        (
            "electricity_pool_pump",
            "electricity_pool_heater",
            "electricity_permanent_spa_pump",
            "electricity_permanent_spa_heat",
        ),
        ("BTUELPLPMP", "BTUELHTBPMP", "BTUELHTBHEAT"),
    ),
}
SEASONS = {"winter": [10, 11, 0, 1, 2], "shoulder": [3, 4, 8, 9], "summer": [5, 6, 7]}
REST = "rest of the uses"


def _uses_by_hour(state, uses, fuel):
    """Hourly series of each group of uses and of the rest of the fuel (kWh)."""
    series = {
        name: state[[c + "_kwh" for c in cols]].sum(axis=1).to_numpy()
        for name, (cols, _) in uses.items()
    }
    used = {c + "_kwh" for cols, _ in uses.values() for c in cols}
    rest = [
        c
        for c in state.columns
        if c.startswith(fuel + "_") and c not in used and c != "electricity_pv_kwh"
    ]
    series[REST] = state[rest].sum(axis=1).to_numpy()
    return series


def _month_sums(x, months, lag_days=0):
    """Monthly sums of an hourly series whose use is billed ``lag_days`` later."""
    x = np.roll(x, lag_days * 24)
    return np.array([x[months == k].sum() for k in range(1, 13)])


def _scenario_row(name, fuel, modeled, observed, months, lag_days=0):
    """Error of a monthly series by season and the error of its shares."""
    monthly = _month_sums(modeled, months, lag_days)
    share, share_obs = monthly / monthly.sum(), observed / observed.sum()
    row = {
        "fuel": fuel,
        "scenario": name,
        "lag_days": lag_days,
        "year_error_percent": 100.0 * (monthly.sum() / observed.sum() - 1.0),
    }
    for season, idx in SEASONS.items():
        row[f"{season}_error_percent"] = 100.0 * (
            monthly[idx].sum() / observed[idx].sum() - 1.0
        )
    rmse = float(np.sqrt(((share - share_obs) ** 2).mean()))
    row["share_rmse_points"] = 100.0 * rmse
    row["share_correlation"] = float(np.corrcoef(share, share_obs)[0, 1])
    return row


def _end_use_table(state, fuel, uses, recs_path):
    """Modeled annual energy of each end use against the RECS households (kWh)."""
    hours = _uses_by_hour(state, uses, fuel)
    recs = validation.recs_end_use_means(
        recs_path, config.STATE, {k: v[1] for k, v in uses.items()}
    ).set_index("use")
    total_column = "BTUNG" if fuel == "natural_gas" else "BTUEL"
    total = validation.recs_end_use_means(
        recs_path, config.STATE, {"total": (total_column,)}
    ).loc[0]
    rows = []
    for use, values in hours.items():
        row = {"fuel": fuel, "use": use, "modeled_kwh": float(values.sum())}
        if use in recs.index:
            row["recs_kwh"] = recs.loc[use, "mean_kwh"]
            row["recs_se_kwh"] = recs.loc[use, "se_kwh"]
            row["recs_share_with_use"] = recs.loc[use, "share_with_use"]
            row["recs_households_with_use"] = int(recs.loc[use, "n_with_use"])
        rows.append(row)
    table = pd.DataFrame(rows)
    rest = table["use"] == REST
    if float(table.loc[rest, "modeled_kwh"].iloc[0]) == 0.0:
        table = table[~rest].reset_index(drop=True)
        rest = table["use"] == REST
    table.loc[rest, "recs_kwh"] = total["mean_kwh"] - table.loc[~rest, "recs_kwh"].sum()
    table.loc[len(table)] = {
        "fuel": fuel,
        "use": "total",
        "modeled_kwh": float(sum(hours.values()).sum()),
        "recs_kwh": total["mean_kwh"],
        "recs_se_kwh": total["se_kwh"],
        "recs_share_with_use": total["share_with_use"],
        "recs_households_with_use": int(total["n_with_use"]),
    }
    table["ratio_modeled_over_recs"] = table["modeled_kwh"] / table["recs_kwh"]
    return table, hours


def _modeled_gas_households_share() -> float:
    """Share of the dwellings of the model whose donor uses natural gas."""
    meta = pd.read_parquet(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    ).set_index("bldg_id")
    weights = pd.read_csv(
        config.INTERIM / f"tract_dwelling_weights_type_{STATE}.csv",
        dtype={"GEOID": str},
    )
    summary = pd.read_csv(
        config.INTERIM / f"tract_energy_summary_linear_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")["dwellings"]
    share = weights["weight"] / weights.groupby("GEOID")["weight"].transform("sum")
    count = (share * weights["GEOID"].map(summary)).groupby(weights["building_id"])
    dwellings = count.sum().reindex(meta.index).fillna(0.0)
    uses_gas = meta["out.natural_gas.total.energy_consumption..kwh"] > 0
    return float((dwellings * uses_gas).sum() / dwellings.sum())


def section_h_origin_of_the_difference() -> None:
    """Look for the origin of the seasonal differences with the monthly totals.

    Four checks, each written to ``data/results/tables/``:

    * ``monthly_end_use_check``: the modeled annual energy of each end use against
      the 2020 RECS households of the state (jackknife error), for natural gas and
      electricity. RECS is not metered and its Utah sample is below the totals
      sold (section B), so only large differences count.
    * ``monthly_scenarios``: the monthly pattern if some modeled uses were at the
      RECS level (and, in the last ones, with the level of the year matched). They
      are diagnoses of which change moves the pattern in the right direction, not
      corrections: none is adopted.
    * ``monthly_lag_sensitivity``: the error of the pattern when the use of each
      month is billed up to 28 days later (the monthly series of the Energy
      Information Administration are by billing month, not calendar month).
    * ``monthly_gas_coverage``: the residential gas customers against the
      dwellings of the model that use gas, and the gas that the difference would
      represent if those customers used a quarter, half or all of the mean.
    """
    results = config.ROOT / "data" / "results" / "tables"
    directory = config.RAW / f"eia_state_totals_{STATE}"
    households = float(config.MEASURED_YEAR_HOUSEHOLDS)
    measured = validation.read_eia_monthly_residential(
        directory, config.STATE, config.MEASURED_YEAR
    )
    summary = pd.read_csv(
        config.INTERIM / f"tract_energy_summary_linear_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")["dwellings"]
    state = hourly.state_hourly_means(
        config.ROOT / "data" / "processed" / f"hourly_profiles_{STATE}", summary
    )
    months = state.index.month.to_numpy()
    recs_path = config.RAW / "recs_2020" / "recs2020_public_v7.csv"
    gas_table, gas_hours = _end_use_table(state, "natural_gas", GAS_USES, recs_path)
    el_table, el_hours = _end_use_table(
        state, "electricity", ELECTRICITY_USES, recs_path
    )
    both = pd.concat([gas_table, el_table], ignore_index=True)
    both["difference_gwh_state"] = (
        (both["recs_kwh"] - both["modeled_kwh"]) * households / 1e6
    )
    both.to_csv(results / f"monthly_end_use_check_{STATE}.csv", index=False)

    gas = {k: v * households for k, v in gas_hours.items()}
    gas_obs = measured["natural_gas_kwh"].to_numpy()
    base = sum(gas.values())
    gas_ratio = gas_table.set_index("use")["ratio_modeled_over_recs"].rdiv(1.0)
    others = [k for k in GAS_USES if k != "heating"]
    elec = {k: v * households for k, v in el_hours.items()}
    pv = state["electricity_pv_kwh"].to_numpy() * households
    e_obs = measured["electricity_kwh"].to_numpy()
    e_base = sum(elec.values()) + pv
    e_ratio = el_table.set_index("use")["ratio_modeled_over_recs"].rdiv(1.0)

    def at_recs(parts, ratio, chosen, extra=0.0):
        return (
            sum(ratio[k] * parts[k] if k in chosen else parts[k] for k in parts) + extra
        )

    rows = []
    for lag in (0, 7):
        hot = at_recs(gas, gas_ratio, ["water heating"])
        every = at_recs(gas, gas_ratio, others)
        full = at_recs(gas, gas_ratio, list(GAS_USES))
        matched = full * gas_obs.sum() / _month_sums(full, months).sum()
        for name, x in (
            ("model as it is", base),
            ("water heating at the RECS level", hot),
            ("every use except heating at the RECS level", every),
            ("every use at the RECS level, year matched", matched),
        ):
            rows.append(_scenario_row(name, "natural_gas", x, gas_obs, months, lag))
    for lag in (0, 3):
        part = at_recs(elec, e_ratio, ["heating", "lighting"], pv)
        part = part * e_obs.sum() / _month_sums(part, months).sum()
        full = at_recs(elec, e_ratio, list(ELECTRICITY_USES), pv)
        full = full * e_obs.sum() / _month_sums(full, months).sum()
        for name, x in (
            ("model as it is", e_base),
            ("heating and lighting at the RECS level, year matched", part),
            ("every use at the RECS level, year matched", full),
        ):
            rows.append(_scenario_row(name, "electricity", x, e_obs, months, lag))
    pd.DataFrame(rows).to_csv(results / f"monthly_scenarios_{STATE}.csv", index=False)

    lags = []
    for lag in (0, 3, 7, 10, 14, 21, 28):
        lags.append(
            _scenario_row("model as it is", "natural_gas", base, gas_obs, months, lag)
        )
        lags.append(
            _scenario_row("model as it is", "electricity", e_base, e_obs, months, lag)
        )
    pd.DataFrame(lags).to_csv(
        results / f"monthly_lag_sensitivity_{STATE}.csv", index=False
    )

    customers = validation.read_eia_gas_customers(
        directory, config.STATE, config.MEASURED_YEAR
    )
    share_gas = _modeled_gas_households_share()
    extra = customers - share_gas * households
    per_customer = float(gas_obs.sum()) / customers
    coverage = {
        "gas_customers": customers,
        "households_of_the_state": households,
        "modeled_share_with_gas": share_gas,
        "customers_not_in_the_model": extra,
        "measured_kwh_per_customer": per_customer,
        "gap_gwh_year": float(gas_obs.sum() - base.sum()) / 1e6,
    }
    for fraction in (0.25, 0.5, 1.0):
        key = f"gwh_if_extra_customers_use_{int(fraction * 100)}_percent"
        coverage[key] = extra * per_customer * fraction / 1e6
    pd.DataFrame([coverage]).to_csv(
        results / f"monthly_gas_coverage_{STATE}.csv", index=False
    )
    logging.info("origin of the difference: %s", coverage)


_KWH_PER_KBTU = 1.0 / 3.41214

STATE_USES = {
    "natural_gas": {
        "heating": (
            ("out.natural_gas.heating.energy_consumption..kwh",),
            ("BTUNGSPH",),
        ),
        "water heating": (
            ("out.natural_gas.hot_water.energy_consumption..kwh",),
            ("BTUNGWTH",),
        ),
        "cooking": (
            ("out.natural_gas.range_oven.energy_consumption..kwh",),
            ("BTUNGCOK",),
        ),
        "clothes dryer": (
            ("out.natural_gas.clothes_dryer.energy_consumption..kwh",),
            ("BTUNGCDR",),
        ),
        "pool and spa heaters": (
            (
                "out.natural_gas.pool_heater.energy_consumption..kwh",
                "out.natural_gas.permanent_spa_heat.energy_consumption..kwh",
            ),
            ("BTUNGPLHEAT", "BTUNGHTBHEAT"),
        ),
        "fireplace, grill and lighting": (
            (
                "out.natural_gas.fireplace.energy_consumption..kwh",
                "out.natural_gas.grill.energy_consumption..kwh",
                "out.natural_gas.lighting.energy_consumption..kwh",
            ),
            ("BTUNGNEC",),
        ),
        "total": (("out.natural_gas.total.energy_consumption..kwh",), ("BTUNG",)),
    },
    "electricity": {
        "heating": (
            (
                "out.electricity.heating.energy_consumption..kwh",
                "out.electricity.heating_hp_bkup.energy_consumption..kwh",
                "out.electricity.heating_fans_pumps.energy_consumption..kwh",
            ),
            ("BTUELSPH", "BTUELAHUHEAT"),
        ),
        "cooling": (
            (
                "out.electricity.cooling.energy_consumption..kwh",
                "out.electricity.cooling_fans_pumps.energy_consumption..kwh",
            ),
            ("BTUELCOL", "BTUELAHUCOL"),
        ),
        "lighting": (
            (
                "out.electricity.lighting_interior.energy_consumption..kwh",
                "out.electricity.lighting_exterior.energy_consumption..kwh",
                "out.electricity.lighting_garage.energy_consumption..kwh",
            ),
            ("BTUELLGT",),
        ),
        "water heating": (
            ("out.electricity.hot_water.energy_consumption..kwh",),
            ("BTUELWTH",),
        ),
        "total": (
            ("out.electricity.total.energy_consumption..kwh",),
            ("BTUEL",),
        ),
    },
}


def section_i_other_states() -> None:
    """Check in other states whether the differences found in the study state repeat.

    For each state of ``config.COMPARISON_STATES`` (and for the study state) the
    annual energy per occupied dwelling of each end use of the ResStock release is
    compared with the households of the same state in the 2020 RECS (jackknife
    error), and the total gas and electricity per household with the residential
    totals sold in the state in ``MEASURED_YEAR`` (Energy Information
    Administration). The households of a state are the occupied dwellings that the
    ResStock weights represent. If the shortfall of water heating gas, the excess of
    electric heating and lighting, or the shortfall of the total gas appear in
    most states, they are a property of ResStock and not of the Utah sample.
    The RECS totals of each state are also compared with the totals sold in the year
    of the survey. Tables: ``states_end_use_check``, ``states_total_check`` and
    ``states_recs_vs_totals``.
    """
    results = config.ROOT / "data" / "results" / "tables"
    release = config.RAW / "resstock" / "2025_amy2018_release_1"
    recs_path = config.RAW / "recs_2020" / "recs2020_public_v7.csv"
    rows, totals = [], []
    for state in [config.STATE, *config.COMPARISON_STATES]:
        path = (
            release / f"metadata_annual_{state.lower()}" / f"{state}_upgrade0.parquet"
        )
        for fuel, uses in STATE_USES.items():
            means, households = validation.resstock_end_use_means(
                path, {k: v[0] for k, v in uses.items()}
            )
            recs = validation.recs_end_use_means(
                recs_path, state, {k: v[1] for k, v in uses.items()}
            ).set_index("use")
            for use in uses:
                rows.append(
                    {
                        "state": state,
                        "fuel": fuel,
                        "use": use,
                        "resstock_kwh": means[use],
                        "recs_kwh": recs.loc[use, "mean_kwh"],
                        "recs_se_kwh": recs.loc[use, "se_kwh"],
                        "recs_households_with_use": int(recs.loc[use, "n_with_use"]),
                        "ratio_resstock_over_recs": means[use]
                        / recs.loc[use, "mean_kwh"],
                        "difference_in_errors": (means[use] - recs.loc[use, "mean_kwh"])
                        / recs.loc[use, "se_kwh"],
                    }
                )
            measured = validation.read_eia_residential_totals(
                config.RAW / f"eia_state_totals_{state.lower()}",
                state,
                config.MEASURED_YEAR,
            )
            key = "natural_gas_kwh" if fuel == "natural_gas" else "electricity_kwh"
            net = means["total"]
            if fuel == "electricity":
                pv = validation.resstock_end_use_means(
                    path, {"pv": ("out.electricity.pv.energy_consumption..kwh",)}
                )[0]["pv"]
                net = means["total"] + pv
            totals.append(
                {
                    "state": state,
                    "fuel": fuel,
                    "households_resstock": households,
                    "resstock_total_gwh": net * households / 1e6,
                    "measured_total_gwh": measured[key] / 1e6,
                    "error_percent": 100.0 * (net * households / measured[key] - 1.0),
                }
            )
    table = pd.DataFrame(rows)
    recs_totals = []
    recs_all = pd.read_csv(
        recs_path, usecols=["state_postal", "NWEIGHT", "BTUNG", "BTUEL"]
    )
    for state in [config.STATE, *config.COMPARISON_STATES]:
        sub = recs_all[recs_all["state_postal"] == state]
        sold = validation.read_eia_residential_totals(
            config.RAW / f"eia_state_totals_{state.lower()}", state, config.RECS_YEAR
        )
        recs_totals.append(
            {
                "state": state,
                "gas_error_percent": 100.0
                * (
                    (sub["BTUNG"] * sub["NWEIGHT"]).sum()
                    * _KWH_PER_KBTU
                    / sold["natural_gas_kwh"]
                    - 1.0
                ),
                "electricity_error_percent": 100.0
                * (
                    (sub["BTUEL"] * sub["NWEIGHT"]).sum()
                    * _KWH_PER_KBTU
                    / sold["electricity_kwh"]
                    - 1.0
                ),
            }
        )
    pd.DataFrame(recs_totals).to_csv(
        results / f"states_recs_vs_totals_{STATE}.csv", index=False
    )
    table.to_csv(results / f"states_end_use_check_{STATE}.csv", index=False)
    pd.DataFrame(totals).to_csv(
        results / f"states_total_check_{STATE}.csv", index=False
    )
    summary = table.groupby(["fuel", "use"])[
        ["ratio_resstock_over_recs", "difference_in_errors"]
    ].median()
    logging.info("median over states:\n%s", summary.round(2))


#: Categories of a table are compared when they hold at least this share of the
#: households of the tract in one of the two periods; empty cells would dilute the
#: share of real changes.
MIN_SHARE = 0.02
COMPARED_TABLES = ("B25127", "B25117", "B25042", "B25009", "B25040", "B25002")


def _share_table(long: pd.DataFrame) -> pd.DataFrame:
    """Share of each category in the table total with its margin of error.

    The margin of a proportion follows the Census Bureau rule: the square root of
    the squared margin of the category less the squared share times the squared
    margin of the total, over the total; when that is negative, the sum is used.
    """
    wide = long.copy()
    wide["is_total"] = wide["variable"].str.endswith("_001")
    wide["estimate"] = pd.to_numeric(wide["estimate"], errors="coerce")
    wide["moe"] = pd.to_numeric(wide["moe"], errors="coerce")
    total = wide[wide["is_total"]].set_index("GEOID")[["estimate", "moe"]]
    part = wide[~wide["is_total"]].join(total, on="GEOID", rsuffix="_total")
    part = part[part["estimate_total"] > 0].copy()
    part["share"] = part["estimate"] / part["estimate_total"]
    radicand = part["moe"] ** 2 - part["share"] ** 2 * part["moe_total"] ** 2
    fallback = part["moe"] ** 2 + part["share"] ** 2 * part["moe_total"] ** 2
    part["share_moe"] = (
        np.sqrt(radicand.where(radicand > 0, fallback)) / part["estimate_total"]
    )
    return part[["GEOID", "variable", "share", "share_moe", "estimate_total"]]


def _collapse_years_built(long: pd.DataFrame) -> pd.DataFrame:
    """Merge the two newest periods of the table of year built (B25127).

    The 2014-2018 survey splits the dwellings in "built 2010 or later" and "2000 to
    2009" and the 2020-2024 survey in "2020 or later" and "2000 to 2019", so the
    two newest periods are merged into "2000 or later"; the older periods are the
    same in both. The table has 87 cells: the total, then for each tenure (owner
    from cell 2, renter from cell 45) its total and six periods of one total and
    six types of building each. Margins of error are combined as the root of the
    sum of squares.
    """
    n = long["variable"].str[-3:].astype(int)
    keep = long[n > 1].copy()
    n = n[n > 1]
    tenure = np.where(n < 45, "owner", "renter")
    offset = n - np.where(n < 45, 3, 46)
    period = np.where(offset < 0, -1, offset // 7)
    within = np.where(offset < 0, -1, offset % 7)
    merged = np.where(
        period <= 1, "2000_or_later", "period" + pd.Series(period).astype(str)
    )
    kind = np.where(within == 0, "all", "type" + pd.Series(within).astype(str))
    kind = np.where(period < 0, "tenure_total", kind)
    merged = np.where(period < 0, "all", merged)
    keep["variable"] = [
        f"B25127_{t}_{m}_{k}" for t, m, k in zip(tenure, merged, kind, strict=True)
    ]
    keep["estimate"] = pd.to_numeric(keep["estimate"], errors="coerce")
    keep["moe_sq"] = pd.to_numeric(keep["moe"], errors="coerce") ** 2
    out = keep.groupby(["GEOID", "variable"], as_index=False).agg(
        estimate=("estimate", "sum"), moe_sq=("moe_sq", "sum")
    )
    out["moe"] = np.sqrt(out.pop("moe_sq"))
    total = long[long["variable"].str.endswith("_001")][
        ["GEOID", "variable", "estimate", "moe"]
    ]
    return pd.concat([total, out], ignore_index=True)


def section_k_baseline_vs_recent() -> None:
    """Compare the 2014-2018 tables with the 2020-2024 ones by tract."""
    old = config.INTERIM / f"acs5_{config.ACS_BASELINE_YEAR}_tracts2020"
    new = config.RAW / "acs" / f"acs5_{config.ACS_YEAR}"
    crosswalk = pd.read_csv(
        config.INTERIM / f"tract_crosswalk_2010_2020_{STATE}.csv",
        dtype={"GEOID_TRACT_10": str, "GEOID_TRACT_20": str},
    )
    whole = crosswalk[crosswalk["share"] > 0.999]
    sources = crosswalk.groupby("GEOID_TRACT_20")["GEOID_TRACT_10"].nunique()
    unchanged = set(whole["GEOID_TRACT_20"]) & set(sources[sources == 1].index)
    rows, state_rows = [], []
    for table in COMPARED_TABLES:
        a = pd.read_csv(old / f"{table}_tract_{STATE}.csv", dtype={"GEOID": str})
        recent = new / f"{table}_tract_{STATE}.csv"
        if not recent.exists():
            recent = new / f"{table}_tract_us.csv"
        b = pd.read_csv(recent, dtype={"GEOID": str}).query(
            "GEOID.str.startswith(@STATE_FIPS)", engine="python"
        )
        if table == "B25127":
            a, b = _collapse_years_built(a), _collapse_years_built(b)
        sa, sb = _share_table(a), _share_table(b)
        both = sa.merge(sb, on=["GEOID", "variable"], suffixes=("_old", "_new"))
        both = both[
            (both["estimate_total_old"] >= 50) & (both["estimate_total_new"] >= 50)
        ]
        both = both[both[["share_old", "share_new"]].max(axis=1) >= MIN_SHARE]
        both["change"] = both["share_new"] - both["share_old"]
        both["real"] = both["change"].abs() > np.sqrt(
            both["share_moe_old"] ** 2 + both["share_moe_new"] ** 2
        )
        for scope, part in (
            ("all_tracts", both),
            ("unchanged_tracts", both[both["GEOID"].isin(unchanged)]),
        ):
            rows.append(
                {
                    "table": table,
                    "scope": scope,
                    "tracts": part["GEOID"].nunique(),
                    "cells": len(part),
                    "share_real_change": part["real"].mean(),
                    "median_abs_change_points": part["change"].abs().median() * 100,
                    "mean_change_points": part["change"].mean() * 100,
                }
            )
        shares = {}
        for label, frame in (("share_2014_2018", a), ("share_2020_2024", b)):
            frame = frame.copy()
            frame["estimate"] = pd.to_numeric(frame["estimate"], errors="coerce")
            is_total = frame["variable"].str.endswith("_001")
            total = frame[is_total]["estimate"].sum()
            shares[label] = (
                frame[~is_total].groupby("variable")["estimate"].sum() / total
            )
        state_rows.append(pd.DataFrame(shares).assign(table=table).reset_index())
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(results / f"baseline_vs_recent_{STATE}.csv", index=False)
    state = pd.concat(state_rows, ignore_index=True)
    state.to_csv(results / f"baseline_vs_recent_state_{STATE}.csv", index=False)
    logging.info("baseline against recent tables:\n%s", summary.round(3).to_string())


def section_j_cost_vs_eia() -> None:
    """Compare the modeled residential electricity revenue with the EIA-861."""
    totals = pd.read_csv(
        config.INTERIM / f"tract_cost_validation_by_tariff_{STATE}.csv",
        dtype={"GEOID": str},
    )
    totals = totals[totals["energy_type"] == "electricity"]
    eia = pd.read_csv(
        config.RAW / "eia861_2018" / f"sales_residential_{STATE.upper()}_2018.csv"
    )
    reported = {
        "rocky_mountain_power": eia[eia["name"] == "PacifiCorp"],
        "state": eia,
    }
    scope = {
        "rocky_mountain_power": totals[
            totals["tariff_id"].str.startswith("rmp_")
            & totals["tier"].eq("real_tariff")
        ],
        "state": totals,
    }
    factor = config.MEASURED_YEAR_HOUSEHOLDS / totals["households"].sum()
    rows = []
    for name, part in scope.items():
        observed = reported[name]
        for label, scale in (
            ("census_2020_households", 1.0),
            ("survey_year_households", factor),
        ):
            revenue = part["revenue"].sum() * scale / 1e3
            with_tax = part["total"].sum() * scale / 1e3
            mwh = part["kwh"].sum() * scale / 1e3
            households = part["households"].sum() * scale
            rows.append(
                {
                    "scope": name,
                    "households_basis": label,
                    "modeled_households": households,
                    "eia_customers": observed["cust"].sum(),
                    "modeled_revenue_thousand_usd": revenue,
                    "modeled_revenue_with_tax_thousand_usd": with_tax,
                    "eia_revenue_thousand_usd": observed["rev"].sum(),
                    "modeled_mwh": mwh,
                    "eia_mwh": observed["mwh"].sum(),
                    "modeled_cents_per_kwh": revenue / mwh * 100,
                    "eia_cents_per_kwh": observed["rev"].sum()
                    / observed["mwh"].sum()
                    * 100,
                    "revenue_difference_pct": 100
                    * (revenue / observed["rev"].sum() - 1),
                    "revenue_with_tax_difference_pct": 100
                    * (with_tax / observed["rev"].sum() - 1),
                    "energy_difference_pct": 100 * (mwh / observed["mwh"].sum() - 1),
                }
            )
    table = pd.DataFrame(rows)
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / f"cost_vs_eia_{STATE}.csv", index=False)
    logging.info("cost against the EIA-861:\n%s", table.round(1).T.to_string())


def section_l_cost_vs_lead() -> None:
    """Order of the tracts by the modeled bill against the LEAD expenditure.

    The rank correlation between tracts of the modeled annual bill (every use,
    tariffs of the year ``config.TARIFF_VALIDATION_YEAR``) and the mean annual
    expenditure of LEAD, by fuel and in total, next to the correlation of the
    energy itself with the same expenditure: the difference says whether the tariffs
    and taxes change the order of the tracts. LEAD is a model of reported spending,
    not a measurement (``doe_2024_lead_methodology``); the correlation says nothing
    about the level. Writes ``cost_vs_lead_<state>.csv``.
    """
    costs = pd.read_csv(
        config.INTERIM / f"tract_cost_validation_{STATE}.csv", dtype={"GEOID": str}
    )
    lead = validation.read_lead_tract_means(
        config.RAW / "lead_2022" / f"{config.STATE}-2022-LEAD-data.zip",
        f"{config.STATE} AMI Census Tracts 2022.csv",
    ).set_index("GEOID")
    wide = costs.pivot_table(
        index="GEOID", columns="energy_type", values=["total", "kwh"], fill_value=0.0
    )
    other = wide["total"].reindex(columns=["propane", "fuel_oil"], fill_value=0.0)
    modeled = pd.DataFrame(
        {
            "electricity_bill": wide["total"]["electricity"],
            "electricity_kwh": wide["kwh"]["electricity"],
            "gas_bill": wide["total"]["natural_gas"],
            "gas_kwh": wide["kwh"]["natural_gas"],
            "other_fuel_bill": other.sum(axis=1),
        }
    )
    modeled["total_bill"] = (
        modeled["electricity_bill"] + modeled["gas_bill"] + modeled["other_fuel_bill"]
    )
    lead["total_usd"] = lead[["electricity_usd", "gas_usd", "other_fuel_usd"]].sum(
        axis=1, min_count=1
    )
    # LEAD gives the mean cost of each fuel among the households with a cost for it
    # (data dictionary: the mean is the sum of the cost times the units over the units
    # without a null value), and its gas expenditure includes bottled gas (the
    # households that heat with it report their cost as gas), while the other fuels
    # are oil, wood and coal. The comparable modeled values are the means among the
    # dwellings that burn natural gas or propane, and fuel oil or wood.
    dwellings = pd.read_parquet(
        config.INTERIM / f"dwelling_cost_validation_{STATE}.parquet"
    )
    per_user = {}
    for name, types in (
        ("gas", ["natural_gas", "propane"]),
        ("other_fuel", ["fuel_oil", "wood"]),
    ):
        part = dwellings[dwellings["energy_type"].isin(types)]
        by_dwelling = part.groupby(["GEOID", "building_id"]).agg(
            total=("total", "sum"), kwh=("kwh", "sum"), weight=("weight", "max")
        )
        users = by_dwelling[by_dwelling["kwh"] > 0].reset_index()
        users["cost"] = users["total"] * users["weight"]
        grouped = users.groupby("GEOID")
        per_user[name] = grouped["cost"].sum() / grouped["weight"].sum()
    modeled["gas_bill_per_user"] = per_user["gas"]
    modeled["other_fuel_bill_per_user"] = per_user["other_fuel"]
    modeled["total_bill_per_user"] = (
        modeled["electricity_bill"]
        + modeled["gas_bill_per_user"].fillna(0.0)
        + modeled["other_fuel_bill_per_user"].fillna(0.0)
    )
    pairs = [
        ("electricity_bill", "electricity_usd"),
        ("electricity_kwh", "electricity_usd"),
        ("gas_bill", "gas_usd"),
        ("gas_bill_per_user", "gas_usd"),
        ("gas_kwh", "gas_usd"),
        ("other_fuel_bill", "other_fuel_usd"),
        ("other_fuel_bill_per_user", "other_fuel_usd"),
        ("total_bill", "total_usd"),
        ("total_bill_per_user", "total_usd"),
    ]
    rows = []
    for mod, ref in pairs:
        joined = modeled[[mod]].join(lead[[ref]], how="inner")
        joined = joined[(joined[mod] > 0) & joined[ref].notna()]
        rows.append(
            {
                "modeled": mod,
                "lead": ref,
                "spearman": joined[mod].corr(joined[ref], method="spearman"),
                "tracts": len(joined),
            }
        )
    table = pd.DataFrame(rows)
    results = config.ROOT / "data" / "results" / "tables"
    table.to_csv(results / f"cost_vs_lead_{STATE}.csv", index=False)
    logging.info("modeled bill against LEAD: %s", table.round(3).to_dict("records"))
    confidence_file = (
        config.ROOT / "data" / "processed" / f"tract_confidence_{STATE}.csv"
    )
    if confidence_file.exists():
        area = pd.read_csv(confidence_file, dtype={"GEOID": str}).set_index("GEOID")
        groups = {
            "urban (rural share below 5 %)": area["rural_share"] < 0.05,
            "mixed (5 % to 50 %)": (area["rural_share"] >= 0.05)
            & (area["rural_share"] < 0.5),
            "rural (50 % or more)": area["rural_share"] >= 0.5,
            "with 5 % or more propane or wood": area["wood_propane_share"] >= 0.05,
            "with less than 5 % propane or wood": area["wood_propane_share"] < 0.05,
        }
        rows = []
        for label, mask in groups.items():
            members = area.index[mask.fillna(False)]
            for mod, ref in pairs:
                joined = modeled[[mod]].join(lead[[ref]], how="inner")
                joined = joined[(joined[mod] > 0) & joined[ref].notna()]
                joined = joined[joined.index.isin(members)]
                rows.append(
                    {
                        "group": label,
                        "modeled": mod,
                        "lead": ref,
                        "spearman": joined[mod].corr(joined[ref], method="spearman")
                        if len(joined) > 5
                        else np.nan,
                        "tracts": len(joined),
                    }
                )
        pd.DataFrame(rows).to_csv(
            results / f"cost_vs_lead_by_area_{STATE}.csv", index=False
        )


def section_m_income_vs_pums() -> None:
    """Incomes of the ResStock dwellings against those of the Census microdata.

    Both sources are summarised by zone of microdata (2010 geography) and for the
    whole state with the weights of each; see the module docstring. Needs
    ``DOWNLOAD_PUMS`` and ``DOWNLOAD_RESSTOCK`` done before.
    """
    modeled = validation.resstock_household_incomes(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    results = config.ROOT / "data" / "results" / "tables"
    by_zone = []
    state_rows = []
    for period in ("5-Year", "1-Year"):
        observed = validation.read_pums_households(
            config.RAW / "pums_2018" / period / f"psam_h{STATE_FIPS}.csv"
        )
        zones = validation.compare_income_summaries(
            validation.income_summary(modeled),
            validation.income_summary(observed),
        )
        zones.insert(0, "period", period)
        by_zone.append(zones)
        for source, table in (("resstock", modeled), ("pums", observed)):
            whole = validation.income_summary(table.assign(state=config.STATE), "state")
            whole.insert(0, "source", source)
            whole.insert(0, "period", period)
            state_rows.append(whole)
    by_zone = pd.concat(by_zone, ignore_index=True)
    state_table = pd.concat(state_rows, ignore_index=True)
    by_zone.to_csv(results / f"income_resstock_vs_pums_{STATE}.csv", index=False)
    state_table.to_csv(
        results / f"income_resstock_vs_pums_state_{STATE}.csv", index=False
    )
    logging.info("incomes, state:\n%s", state_table.round(1).to_string())
    logging.info(
        "median income of ResStock over the microdata by zone, five-year file: "
        "min %.2f, median %.2f, max %.2f",
        *by_zone.loc[by_zone["period"] == "5-Year", "q50_ratio"].quantile([0, 0.5, 1]),
    )


INCOME_CLASS_LIMITS = (25000.0, 50000.0, 100000.0)
INCOME_CLASS_LABELS = ("under_25k", "25k_50k", "50k_100k", "100k_plus")
BURDEN_THRESHOLDS = (0.06, 0.10)
BILL_BAND = 0.07
ZONES_OUTSIDE_LIMIT = 3
Z_95 = 1.96


def _income_class(income: pd.Series) -> pd.Series:
    """Class of household income (dollars) used in section N."""
    edges = [-np.inf, *INCOME_CLASS_LIMITS, np.inf]
    return pd.cut(income, edges, right=False, labels=list(INCOME_CLASS_LABELS)).astype(
        str
    )


def _burden_flag(bill: pd.Series, income: pd.Series, threshold: float) -> pd.Series:
    """1 when the bill exceeds ``threshold`` of the income or income is not positive."""
    with np.errstate(divide="ignore", invalid="ignore"):
        over = (bill / income) > threshold
    return ((income <= 1.0) | over).astype(float)


def _modeled_households() -> pd.DataFrame:
    """Modeled households by tract, dwelling and zone of microdata.

    The annual bill of every dwelling in every tract (2018 tariffs, electricity net
    of the panels the dwellings already have) is joined with the income and the
    class of the ResStock dwelling and split among the zones of microdata that hold
    the tract (``tract_puma_share``).
    """
    dwellings = pd.read_parquet(
        config.INTERIM / f"dwelling_cost_validation_{STATE}.parquet"
    )
    per_dwelling = (
        dwellings.groupby(["GEOID", "building_id"])
        .agg(bill=("total", "sum"), weight=("weight", "max"))
        .reset_index()
    )
    attributes = validation.resstock_household_incomes(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    ).drop(columns=["puma", "weight"])
    share = pd.read_csv(
        config.INTERIM / f"tract_puma_share_{STATE}.csv", dtype={"GEOID": str}
    )
    share["puma"] = share["resstock_puma"].str[-5:]
    out = per_dwelling.merge(attributes, on="building_id", how="inner").merge(
        share[["GEOID", "puma", "share"]], on="GEOID", how="inner"
    )
    out["weight"] = out["weight"] * out["share"]
    out["income_class"] = _income_class(out["income"])
    out["state"] = config.STATE
    return out.drop(columns="share")


def _cell_weights(observed: pd.DataFrame, modeled: pd.DataFrame) -> pd.DataFrame:
    """Weights of the modeled households that follow the mix of the observed ones.

    The households that declare their whole energy cost are not a random subset:
    those that pay it inside the rent are left out. The modeled households are
    reweighted, for the whole state, so that their mix of tenure and type of
    building is the one of the households that declare the cost.
    """
    cells = ["tenure_group", "building_group"]
    declared = observed[observed["cost_observed"]]
    want = declared.groupby(cells)["weight"].sum()
    want = want / want.sum()
    have = modeled.groupby(cells)["weight"].sum()
    have = have / have.sum()
    factor = (want / have).rename("factor").dropna()
    out = modeled.join(factor, on=cells)
    out["adjusted"] = out["weight"] * out["factor"].fillna(0.0)
    covered = float(want.reindex(factor.index).sum())
    logging.info(
        "cells of the declared costs found in ResStock: %.1f %%", 100 * covered
    )
    return out


def _compare_rows(
    period: str,
    quantity: str,
    level: str,
    observed: pd.DataFrame,
    modeled: pd.DataFrame,
    key: str,
    low: pd.DataFrame | None = None,
    high: pd.DataFrame | None = None,
    year_band: bool = False,
) -> pd.DataFrame:
    """Join an observed and a modeled estimate with their errors and the checks."""
    out = observed.rename(
        columns={"estimate": "observed", "se": "se_observed", "sample": "sample"}
    ).merge(
        modeled.rename(columns={"estimate": "modeled", "se": "se_modeled"}),
        on=key,
        how="inner",
    )
    out["difference"] = out["modeled"] - out["observed"]
    out["se_difference"] = np.hypot(out["se_observed"], out["se_modeled"])
    out["inside_interval"] = out["difference"].abs() <= Z_95 * out["se_difference"]
    if low is not None and high is not None:
        edges = low.merge(high, on=key, suffixes=("_low", "_high"))
        out = out.merge(
            edges[[key, "estimate_low", "estimate_high"]], on=key, how="left"
        )
        lower = out[["estimate_low", "estimate_high"]].min(axis=1)
        upper = out[["estimate_low", "estimate_high"]].max(axis=1)
        out["band_low"], out["band_high"] = lower, upper
        slack = Z_95 * out["se_difference"]
        out["inside_band"] = (out["observed"] >= lower - slack) & (
            out["observed"] <= upper + slack
        )
    elif year_band:
        slack = Z_95 * out["se_difference"] + BILL_BAND * out["observed"]
        out["inside_band"] = out["difference"].abs() <= slack
    out.insert(0, "group", out.pop(key).astype(str))
    out.insert(0, "level", level)
    out.insert(0, "quantity", quantity)
    out.insert(0, "period", period)
    return out


def _modeled_ratio(
    rows: pd.DataFrame, key: str, numerator: pd.Series, denominator: pd.Series
) -> pd.DataFrame:
    """Bootstrap ratio of the modeled households over the ResStock buildings."""
    frame = pd.DataFrame(
        {
            key: rows[key].to_numpy(),
            "unit": rows["building_id"].to_numpy(),
            "num": numerator.to_numpy(),
            "den": denominator.to_numpy(),
        }
    )
    return validation.bootstrap_ratio(frame, key, "unit", "num", "den")


def section_n_burden_vs_pums(
    modeled: pd.DataFrame | None = None, suffix: str = "", spread_cv: float = 0.0
) -> None:
    """Cost, income and energy burden of ResStock against the Census microdata.

    For the file of the survey year alone (the main comparison) and the five-year
    file (the control), the households of the microdata that declare their whole
    energy cost are compared with the modeled households reweighted to the same mix
    of tenure and type of building: the annual cost by class of income, the share of
    the households below two incomes, and the share with an energy burden over 6
    and 10 percent, for the state, by class of income and by zone of microdata. The
    observed errors come from the replicate weights and the modeled ones from
    resampling the ResStock buildings; the tolerance of the burden is the share with
    the modeled bill 7 percent lower and higher. Writes ``cost_vs_pums_<state>.csv``,
    ``burden_vs_pums_<state>.csv``, ``pums_not_declared_<state>.csv`` and
    ``burden_vs_pums_decision_<state>.csv``. Needs ``DOWNLOAD_PUMS``,
    ``DOWNLOAD_RESSTOCK`` and ``12_energy_cost.py``. With ``modeled`` (households with
    another income, as in section Q) the files carry ``suffix`` before the state; with
    ``spread_cv`` the modeled burden is the probability under an extra spread of the
    bill (section R).
    """
    results = config.ROOT / "data" / "results" / "tables"
    if modeled is None:
        modeled = _modeled_households()
    cost_rows, burden_rows, declared_rows, decision_rows = [], [], [], []
    for period in ("1-Year", "5-Year"):
        observed = validation.read_pums_households(
            config.RAW / "pums_2018" / period / f"psam_h{STATE_FIPS}.csv",
            replicate_weights=True,
        )
        observed["income_class"] = _income_class(observed["income"])
        observed["state"] = config.STATE
        rows = _cell_weights(observed, modeled)
        declared = observed[observed["cost_observed"]]
        summary = (
            observed.groupby("income_class")
            .apply(
                lambda g: pd.Series(
                    {
                        "households": g["weight"].sum(),
                        "not_declared_percent": 100
                        * g.loc[~g["cost_observed"], "weight"].sum()
                        / g["weight"].sum(),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )
        summary.insert(0, "period", period)
        declared_rows.append(summary)

        for key in ("state", "income_class"):
            obs = validation.replicate_ratio(declared, key, "annual_cost")
            mod = _modeled_ratio(
                rows, key, rows["adjusted"] * rows["bill"], rows["adjusted"]
            )
            cost_rows.append(
                _compare_rows(
                    period,
                    "annual_cost",
                    key,
                    obs,
                    mod,
                    key,
                    year_band=period == "5-Year",
                )
            )
        everyone = observed.assign(
            below_25000=(observed["income"] < 25000.0).astype(float),
            nonpositive=(observed["income"] <= 0.0).astype(float),
        )
        for name, column in (
            ("below_25000", "below_25000"),
            ("nonpositive", "nonpositive"),
        ):
            obs = validation.replicate_ratio(everyone, "state", column)
            if name == "below_25000":
                flag = (rows["income"] < 25000.0).astype(float)
            else:
                flag = (rows["income"] <= 1.0).astype(float)
            mod = _modeled_ratio(rows, "state", rows["weight"] * flag, rows["weight"])
            cost_rows.append(
                _compare_rows(period, f"income_{name}", "state", obs, mod, "state")
            )

        for limit in BURDEN_THRESHOLDS:
            label = f"burden_over_{round(100 * limit)}"
            observed[label] = np.where(
                observed["cost_observed"],
                _burden_flag(observed["annual_cost"], observed["income"], limit),
                np.nan,
            )
            for key in ("state", "income_class", "puma"):
                obs = validation.replicate_ratio(observed, key, label)
                edges = {}
                for scale, tag in (
                    (1.0, "central"),
                    (1 - BILL_BAND, "low"),
                    (1 + BILL_BAND, "high"),
                ):
                    flag = jd.burden_probability(
                        rows["bill"].to_numpy() * scale,
                        rows["income"].to_numpy(),
                        limit,
                        spread_cv,
                    )
                    edges[tag] = _modeled_ratio(
                        rows, key, rows["adjusted"] * flag, rows["adjusted"]
                    )
                burden_rows.append(
                    _compare_rows(
                        period,
                        label,
                        key,
                        obs,
                        edges["central"],
                        key,
                        low=edges["low"],
                        high=edges["high"],
                    )
                )

    cost = pd.concat(cost_rows, ignore_index=True)
    burden = pd.concat(burden_rows, ignore_index=True)
    declared_table = pd.concat(declared_rows, ignore_index=True)
    cost.to_csv(results / f"cost_vs_pums{suffix}_{STATE}.csv", index=False)
    burden.to_csv(results / f"burden_vs_pums{suffix}_{STATE}.csv", index=False)
    declared_table.to_csv(
        results / f"pums_not_declared{suffix}_{STATE}.csv", index=False
    )
    for period in ("1-Year", "5-Year"):
        part = burden[burden["period"] == period]
        state_out = part[(part["level"] == "state") & ~part["inside_band"]]
        zones = part[part["level"] == "puma"]
        outside = zones.groupby("quantity")["inside_band"].apply(
            lambda s: int((~s).sum())
        )
        decision_rows.append(
            {
                "period": period,
                "state_outside_band": ", ".join(state_out["quantity"]) or "none",
                "zones": int(zones["group"].nunique()),
                "zones_outside_6": int(outside.get("burden_over_6", 0)),
                "zones_outside_10": int(outside.get("burden_over_10", 0)),
                "substitute_income": bool(
                    len(state_out) > 0
                    or outside.get("burden_over_6", 0) > ZONES_OUTSIDE_LIMIT
                    or outside.get("burden_over_10", 0) > ZONES_OUTSIDE_LIMIT
                ),
            }
        )
    decision = pd.DataFrame(decision_rows)
    decision.to_csv(
        results / f"burden_vs_pums_decision{suffix}_{STATE}.csv", index=False
    )
    logging.info(
        "cost and income:\n%s", cost.drop(columns=["level"]).round(3).to_string()
    )
    logging.info(
        "burden, state and income classes:\n%s",
        burden[burden["level"] != "puma"].round(3).to_string(),
    )
    logging.info("not declared by class:\n%s", declared_table.round(1).to_string())
    logging.info("decision:\n%s", decision.to_string())


MIN_POOL_HOUSEHOLDS = 20


def _income_pools(pool: pd.DataFrame) -> dict:
    """Incomes of the microdata households of each zone and cell, with state fallback.

    Returns the households of each zone and cell, the households of each cell in the
    whole state (used when a zone and cell has fewer than ``MIN_POOL_HOUSEHOLDS``) and
    the function that turns them into arrays of income, normalized weight and class
    of income.
    """
    cells = ["tenure_group", "building_group"]
    pool = pool.dropna(subset=cells)
    state = {key: g for key, g in pool.groupby(cells)}
    zone = {key: g for key, g in pool.groupby(["puma", *cells])}

    def build(g: pd.DataFrame) -> tuple:
        weight = g["weight"].to_numpy(float)
        return (
            g["income"].to_numpy(float),
            weight / weight.sum(),
            g["income_class"].to_numpy(),
        )

    return {"zone": zone, "state": state, "build": build}


def _substituted_burden(
    rows: pd.DataFrame, pools: dict, limit: float, scale: float
) -> tuple[pd.DataFrame, int]:
    """Burden of each modeled row paired with the incomes of the microdata households.

    A modeled household with a bill in a zone and a cell (tenure and type of
    building) is given the income distribution of the microdata households of the
    same zone and cell, instead of the single income of its ResStock dwelling. For
    each row the result is the probability of a burden over ``limit`` (no positive
    income counts as burden) and the probability of each class of income, and the
    same probability within each class.
    """
    n = len(rows)
    over = np.zeros(n)
    prob = {k: np.zeros(n) for k in INCOME_CLASS_LABELS}
    over_in = {k: np.zeros(n) for k in INCOME_CLASS_LABELS}
    fallback = 0
    cells = ["puma", "tenure_group", "building_group"]
    for zone_key, idx in rows.groupby(cells).indices.items():
        pool = pools["zone"].get(zone_key)
        if pool is None or len(pool) < MIN_POOL_HOUSEHOLDS:
            pool = pools["state"].get(zone_key[1:])
            fallback += len(idx)
        if pool is None:
            continue
        income, weight, label = pools["build"](pool)
        bill = rows["bill"].to_numpy()[idx] * scale
        burden = (income[None, :] <= 0.0) | (
            bill[:, None] > limit * np.maximum(income[None, :], 1e-9)
        )
        over[idx] = burden @ weight
        for k in INCOME_CLASS_LABELS:
            member = (label == k) * weight
            prob[k][idx] = member.sum()
            over_in[k][idx] = burden @ member
    out = pd.DataFrame({"over": over})
    for k in INCOME_CLASS_LABELS:
        out[f"p_{k}"] = prob[k]
        out[f"over_{k}"] = over_in[k]
    return out, fallback


def section_o_income_substitution() -> None:
    """Energy burden with the incomes of the microdata instead of those of ResStock.

    The modeled bill of each household is kept; its income is replaced by the income
    distribution of the five-year microdata households of the same zone, tenure and
    type of building (or of the state when the zone has fewer than
    ``MIN_POOL_HOUSEHOLDS``). The result is compared with the households of the
    survey year alone that declare their whole energy cost, as in section N, with the
    same criteria. The survey year is part of the five-year sample used for the
    incomes, so the comparison is not fully independent. Writes
    ``burden_vs_pums_substitution_<state>.csv`` and
    ``burden_vs_pums_substitution_decision_<state>.csv``. Needs section N inputs.
    """
    results = config.ROOT / "data" / "results" / "tables"
    modeled = _modeled_households()
    path = config.RAW / "pums_2018" / "{}" / f"psam_h{STATE_FIPS}.csv"
    observed = validation.read_pums_households(
        str(path).format("1-Year"), replicate_weights=True
    )
    observed["income_class"] = _income_class(observed["income"])
    observed["state"] = config.STATE
    pool = validation.read_pums_households(str(path).format("5-Year"))
    pool["income_class"] = _income_class(pool["income"])
    pools = _income_pools(pool)
    rows = _cell_weights(observed, modeled)
    rows = rows[rows["adjusted"] > 0].reset_index(drop=True)
    table = []
    for limit in BURDEN_THRESHOLDS:
        label = f"burden_over_{round(100 * limit)}"
        observed[label] = np.where(
            observed["cost_observed"],
            _burden_flag(observed["annual_cost"], observed["income"], limit),
            np.nan,
        )
        parts = {}
        for scale, tag in (
            (1.0, "central"),
            (1 - BILL_BAND, "low"),
            (1 + BILL_BAND, "high"),
        ):
            result, fallback = _substituted_burden(rows, pools, limit, scale)
            logging.info(
                "%s, bill x%.2f: rows with the state pool %.1f %%",
                label,
                scale,
                100 * fallback / len(rows),
            )
            parts[tag] = result
        for key in ("state", "income_class", "puma"):
            obs = validation.replicate_ratio(observed, key, label)
            edges = {}
            for tag, result in parts.items():
                if key == "income_class":
                    pieces = []
                    for k in INCOME_CLASS_LABELS:
                        sub = rows.assign(income_class=k)
                        pieces.append(
                            _modeled_ratio(
                                sub,
                                key,
                                rows["adjusted"] * result[f"over_{k}"],
                                rows["adjusted"] * result[f"p_{k}"],
                            )
                        )
                    edges[tag] = pd.concat(pieces, ignore_index=True)
                else:
                    edges[tag] = _modeled_ratio(
                        rows, key, rows["adjusted"] * result["over"], rows["adjusted"]
                    )
            table.append(
                _compare_rows(
                    "1-Year",
                    label,
                    key,
                    obs,
                    edges["central"],
                    key,
                    low=edges["low"],
                    high=edges["high"],
                )
            )
    out = pd.concat(table, ignore_index=True)
    out.to_csv(results / f"burden_vs_pums_substitution_{STATE}.csv", index=False)
    state_out = out[(out["level"] == "state") & ~out["inside_band"]]
    zones = out[out["level"] == "puma"]
    outside = zones.groupby("quantity")["inside_band"].apply(lambda s: int((~s).sum()))
    decision = pd.DataFrame(
        [
            {
                "state_outside_band": ", ".join(state_out["quantity"]) or "none",
                "zones_outside_6": int(outside.get("burden_over_6", 0)),
                "zones_outside_10": int(outside.get("burden_over_10", 0)),
            }
        ]
    )
    decision.to_csv(
        results / f"burden_vs_pums_substitution_decision_{STATE}.csv", index=False
    )
    logging.info(
        "burden with microdata incomes, state and classes:\n%s",
        out[out["level"] != "puma"].round(3).to_string(),
    )
    logging.info("decision:\n%s", decision.to_string())


B19001_CLASS_VARIABLES = {
    "under_25k": [f"B19001_{i:03d}" for i in range(2, 6)],
    "25k_50k": [f"B19001_{i:03d}" for i in range(6, 11)],
    "50k_100k": [f"B19001_{i:03d}" for i in range(11, 14)],
    "100k_plus": [f"B19001_{i:03d}" for i in range(14, 18)],
}


def _weighted_fit(observed: pd.Series, estimate: pd.Series, weight: pd.Series) -> dict:
    """Weighted correlation, share of variance explained and root mean square error."""
    w = weight / weight.sum()
    mean_o = (w * observed).sum()
    sst = (w * (observed - mean_o) ** 2).sum()
    sse = (w * (observed - estimate) ** 2).sum()
    mean_e = (w * estimate).sum()
    cov = (w * (observed - mean_o) * (estimate - mean_e)).sum()
    var_e = (w * (estimate - mean_e) ** 2).sum()
    return {
        "correlation": float(cov / np.sqrt(sst * var_e)) if var_e > 0 else np.nan,
        "explained": float(1.0 - sse / sst),
        "rmse": float(np.sqrt(sse)),
        "sd_observed": float(np.sqrt(sst)),
        "sd_estimate": float(np.sqrt(var_e)),
    }


def section_p_income_by_tract() -> None:
    """Compare the income mix of each tract in ResStock and in the Census table.

    For each tract, the share of households in four classes of income (under 25,000,
    25,000 to 50,000, 50,000 to 100,000 and over 100,000 dollars) from the
    five-year survey table of household income (``B19001``, 2014-2018, 2018
    dollars, moved to the 2020 tracts) is compared with the share of the modeled
    households of the tract, whose income is the one of their ResStock dwelling in
    2018 dollars. As a reference of what the zone alone explains, each tract is also
    given the mean share of the tracts of its main zone of microdata. The fit is
    weighted by households; the noise floor is the root mean square standard error
    of the survey shares (from the margins of error). Writes
    ``income_by_tract_<state>.csv`` (one row per class and estimate) and
    ``income_by_tract_tracts_<state>.csv`` (shares by tract). No income is adjusted:
    the result decides whether an adjustment is needed. Needs
    ``DOWNLOAD_ACS_BASELINE``, ``DOWNLOAD_RESSTOCK`` and ``12_energy_cost.py``.
    """
    results = config.ROOT / "data" / "results" / "tables"
    table = pd.read_csv(
        config.INTERIM
        / f"acs5_{config.ACS_BASELINE_YEAR}_tracts2020"
        / f"B19001_tract_{STATE}.csv",
        dtype={"GEOID": str},
    )
    wide_e = table.pivot(index="GEOID", columns="variable", values="estimate")
    wide_m = table.pivot(index="GEOID", columns="variable", values="moe")
    total = wide_e["B19001_001"]
    observed = pd.DataFrame({"households": total})
    noise = pd.DataFrame(index=observed.index)
    for label, names in B19001_CLASS_VARIABLES.items():
        count = wide_e[names].sum(axis=1)
        se_count = np.sqrt((wide_m[names] ** 2).sum(axis=1)) / 1.645
        observed[label] = count / total
        noise[label] = se_count / total
    observed = observed[total > 0]

    modeled = _modeled_households()
    by_tract = (
        modeled.groupby(["GEOID", "income_class"])["weight"]
        .sum()
        .unstack(fill_value=0.0)
    )
    by_tract = by_tract.reindex(columns=list(INCOME_CLASS_LABELS), fill_value=0.0)
    by_tract = by_tract.div(by_tract.sum(axis=1), axis=0)

    share = pd.read_csv(
        config.INTERIM / f"tract_puma_share_{STATE}.csv", dtype={"GEOID": str}
    )
    main = (
        share.sort_values("share", ascending=False)
        .drop_duplicates("GEOID")
        .set_index("GEOID")["resstock_puma"]
        .str[-5:]
    )
    common = observed.index.intersection(by_tract.index).intersection(main.index)
    observed, by_tract = observed.loc[common], by_tract.loc[common]
    zone = main.loc[common]
    weight = observed["households"]

    rows, tracts = [], observed.copy()
    for label in INCOME_CLASS_LABELS:
        zone_mean = (observed[label] * weight).groupby(zone).transform(
            "sum"
        ) / weight.groupby(zone).transform("sum")
        tracts[f"modeled_{label}"] = by_tract[label]
        tracts[f"zone_{label}"] = zone_mean
        floor = float(
            np.sqrt((weight / weight.sum() * noise.loc[common, label] ** 2).sum())
        )
        for name, estimate in (("resstock", by_tract[label]), ("zone_mean", zone_mean)):
            rows.append(
                {
                    "income_class": label,
                    "estimate": name,
                    "tracts": len(common),
                    "noise_floor_rmse": floor,
                    **_weighted_fit(observed[label], estimate, weight),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(results / f"income_by_tract_{STATE}.csv", index=False)
    tracts.reset_index().to_csv(
        results / f"income_by_tract_tracts_{STATE}.csv", index=False
    )
    logging.info(
        "income mix by tract, ResStock and zone mean:\n%s", out.round(3).to_string()
    )


def _calibrated_households() -> pd.DataFrame:
    """Modeled households with the incomes of ``14_energy_burden.py``."""
    modeled = _modeled_households().drop(columns=["income", "income_class"])
    calibrated = pd.read_parquet(config.INTERIM / f"calibrated_incomes_{STATE}.parquet")
    modeled = modeled.merge(calibrated, on=["GEOID", "building_id"], how="inner")
    modeled["weight"] = modeled["weight"] * modeled["fraction"]
    modeled["income_class"] = _income_class(modeled["income"])
    return modeled


def section_q_calibrated_burden_vs_pums() -> None:
    """Compare the burden with the incomes calibrated to the Census table.

    The incomes of the modeled households are the ones of
    ``14_energy_burden.py`` (ResStock order, distribution of the Census table of
    each tract), with the bill of each dwelling unchanged, and the comparison of
    section N is repeated with the same criteria. The table and the microdata come
    from the same survey, so the income is calibrated and not validated; what the
    comparison tests is the pairing of bill and income. Written to the files of
    section N with ``_calibrated`` before the state. Needs ``14_energy_burden.py``.
    """
    section_n_burden_vs_pums(_calibrated_households(), "_calibrated")


def section_r_spread_burden_vs_pums() -> None:
    """Compare the burden with an extra spread of the bill, as a sensitivity.

    Section Q with every modeled bill multiplied by an independent lognormal factor
    of mean 1 whose coefficient of variation is the one of
    ``14_energy_burden.py`` (``bill_spread_<state>.csv``): the modeled bills are less
    spread than the surveyed ones (Residential Energy Consumption Survey and the
    microdata), which leaves out the households with a high bill. It is a
    sensitivity, not the main result. Written to the files of section N with
    ``_calibrated_spread`` before the state. Needs ``14_energy_burden.py``.
    """
    spread = float(
        pd.read_csv(config.INTERIM / f"bill_spread_{STATE}.csv").loc[0, "extra_cv"]
    )
    modeled = _calibrated_households()
    section_n_burden_vs_pums(modeled, "_calibrated_spread", spread)


POVERTY_MEASURES = ("poverty_before_energy", "poor_residual", "poor_highcost")


def _observed_poverty(observed: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Flag poverty before and after the energy cost of the microdata households.

    The poverty before the energy cost is flagged for every household; the one after
    it only for the households that declare their whole energy cost. Returns the
    table and the median declared cost, the reference of the high cost.
    """
    out = observed.copy()
    declared = out["cost_observed"]
    line = jd.poverty_line(out["persons"])
    residual = out["income"] - out["annual_cost"]
    median = jd.weighted_median(
        out.loc[declared, "annual_cost"].to_numpy(),
        out.loc[declared, "weight"].to_numpy(),
    )
    poor = residual < line
    out["poverty_before_energy"] = (out["income"] < line).astype(float)
    out["poor_residual"] = np.where(declared, poor, np.nan)
    high = poor & (out["annual_cost"] > median)
    out["poor_highcost"] = np.where(declared, high, np.nan)
    return out, median


def _modeled_poverty(rows: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Flag poverty before and after the energy cost of the modeled households."""
    bill = rows["bill"].to_numpy() * scale
    line = jd.poverty_line(rows["occupants"])
    median = jd.weighted_median(bill, rows["adjusted"].to_numpy())
    poor = (rows["income"].to_numpy() - bill) < line
    return rows.assign(
        poverty_before_energy=(rows["income"].to_numpy() < line).astype(float),
        poor_residual=poor.astype(float),
        poor_highcost=(poor & (bill > median)).astype(float),
    )


def section_s_poverty_vs_pums() -> None:
    """Compare the poverty after the energy cost with the Census microdata.

    The measure is the share of households whose income minus the annual energy bill
    is below the official poverty line of 2018 of their size (Census Bureau, weighted
    average by size), alone and with a bill above the median of the households of the
    comparison, and the share with income below the line before the energy. The
    modeled households (incomes calibrated to the Census table, section Q) are
    reweighted to the mix of tenure and type of building of the households that
    declare their whole energy cost and compared with them for the survey year alone
    (main comparison) and for the five years (control), for the state, by class of
    income and by zone of microdata. The poverty before the energy does not depend on
    the cost, so it is compared with all the households, modeled and surveyed (the
    microdata that declare the cost are less poor than all the households: they leave
    out those who pay the energy inside the rent). The criteria are those of
    section N: the modeled bill 7 percent lower and higher gives the band,
    widened by the interval of the difference, and the decision is the same (state
    outside the band, or more than three of the zones outside). The size of the
    household is the number of persons of the microdata and the occupants of the
    ResStock dwelling. The income is calibrated, not validated. Writes
    ``poverty_vs_pums_<state>.csv`` and ``poverty_vs_pums_decision_<state>.csv``.
    Needs ``14_energy_burden.py``.
    """
    results = config.ROOT / "data" / "results" / "tables"
    modeled = _calibrated_households()
    everyone = modeled.assign(adjusted=modeled["weight"])
    table, medians = [], {}
    for period in ("1-Year", "5-Year"):
        observed = validation.read_pums_households(
            config.RAW / "pums_2018" / period / f"psam_h{STATE_FIPS}.csv",
            replicate_weights=True,
        )
        observed["income_class"] = _income_class(observed["income"])
        observed["state"] = config.STATE
        observed, median_observed = _observed_poverty(observed)
        rows = _cell_weights(observed, modeled)
        rows = rows[rows["adjusted"] > 0].reset_index(drop=True)
        logging.info("%s median declared cost %.0f", period, median_observed)
        medians[period] = median_observed
        for label in POVERTY_MEASURES:
            base = everyone if label == "poverty_before_energy" else rows
            edges_by_scale = {
                tag: _modeled_poverty(base, scale)
                for scale, tag in (
                    (1.0, "central"),
                    (1 - BILL_BAND, "low"),
                    (1 + BILL_BAND, "high"),
                )
            }
            for key in ("state", "income_class", "puma"):
                obs = validation.replicate_ratio(observed, key, label)
                edges = {
                    tag: _modeled_ratio(
                        frame, key, frame["adjusted"] * frame[label], frame["adjusted"]
                    )
                    for tag, frame in edges_by_scale.items()
                }
                table.append(
                    _compare_rows(
                        period,
                        label,
                        key,
                        obs,
                        edges["central"],
                        key,
                        low=edges["low"],
                        high=edges["high"],
                    )
                )
    out = pd.concat(table, ignore_index=True)
    out.to_csv(results / f"poverty_vs_pums_{STATE}.csv", index=False)
    decision_rows = []
    for period in ("1-Year", "5-Year"):
        part = out[out["period"] == period]
        state_out = part[(part["level"] == "state") & ~part["inside_band"]]
        zones = part[part["level"] == "puma"]
        outside = zones.groupby("quantity")["inside_band"].apply(
            lambda s: int((~s).sum())
        )
        decision_rows.append(
            {
                "period": period,
                "state_outside_band": ", ".join(state_out["quantity"]) or "none",
                **{
                    f"zones_outside_{q}": int(outside.get(q, 0))
                    for q in POVERTY_MEASURES
                },
                "median_declared_cost": medians[period],
            }
        )
    decision = pd.DataFrame(decision_rows)
    decision.to_csv(results / f"poverty_vs_pums_decision_{STATE}.csv", index=False)
    logging.info(
        "poverty, state and classes:\n%s",
        out[out["level"] != "puma"].round(3).to_string(),
    )
    logging.info("decision:\n%s", decision.to_string())


def section_t_poverty_vs_tract_table() -> None:
    """Compare the poverty before the energy cost with the Census table of each tract.

    The share of persons below the poverty line before paying the energy (modeled
    households with ResStock incomes and with incomes calibrated to the Census table of
    household income, ``14_energy_burden.py``) is compared, tract by tract, with the
    share of persons with income under 1.00 times the poverty line of the Census table
    of ratio of income to poverty (``C17002``, 2014-2018, 2020 tracts). Both come from
    the same survey, so this is a control of the level and not an independent
    validation; the modeled share counts households and sizes of ResStock and the
    table counts persons with poverty status determined. Weighted by persons; writes
    ``poverty_vs_tract_table_<state>.csv``.
    """
    results = config.ROOT / "data" / "results" / "tables"
    table = pd.read_csv(
        config.INTERIM
        / f"acs5_{config.ACS_BASELINE_YEAR}_tracts2020"
        / f"C17002_tract_{STATE}.csv",
        dtype={"GEOID": str},
    )
    est = table.pivot(index="GEOID", columns="variable", values="estimate")
    moe = table.pivot(index="GEOID", columns="variable", values="moe")
    persons = est["C17002_001"]
    observed = (est["C17002_002"] + est["C17002_003"]) / persons
    se = np.sqrt(moe["C17002_002"] ** 2 + moe["C17002_003"] ** 2) / 1.645 / persons
    tracts = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    ).set_index("GEOID")
    rows = []
    for label in ("resstock", "calibrated"):
        estimate = tracts[f"poor_before_energy_persons_{label}"]
        common = estimate.dropna().index.intersection(observed.dropna().index)
        weight = persons.loc[common]
        fit = _weighted_fit(observed.loc[common], estimate.loc[common], weight)
        w = weight / weight.sum()
        rows.append(
            {
                "estimate": label,
                "tracts": len(common),
                "mean_observed": float((w * observed.loc[common]).sum()),
                "mean_modeled": float((w * estimate.loc[common]).sum()),
                "noise_floor_rmse": float(np.sqrt((w * se.loc[common] ** 2).sum())),
                **fit,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(results / f"poverty_vs_tract_table_{STATE}.csv", index=False)
    logging.info(
        "poverty before the energy, tract table:\n%s", out.round(3).to_string()
    )


LOW_BILL_MEASURES = ("bill_below_half_median", "bill_above_twice_median")
SIZE_CAP = 6


def _reference_by_size(declared: pd.DataFrame) -> pd.Series:
    """Median declared annual cost by size of the household (1 to ``SIZE_CAP``)."""
    sized = declared.assign(size=declared["persons"].clip(upper=SIZE_CAP))
    return sized.groupby("size").apply(
        lambda g: jd.weighted_median(
            g["annual_cost"].to_numpy(), g["weight"].to_numpy()
        ),
        include_groups=False,
    )


def section_u_low_bill_vs_pums() -> None:
    """Compare the low and high bills by size of the household with the microdata.

    A household has a low bill when its annual energy cost is below half, and a high
    bill when it is above twice, the median declared cost of the households of the
    same size (1 to 6 or more persons) of the same microdata file. The modeled
    households (incomes calibrated to the Census table, section Q) are reweighted to
    the mix of tenure and type of building of the households that declare their whole
    cost, and the size is the number of occupants of the ResStock dwelling. The
    comparison is for the survey year alone (main) and for the five years (control),
    for the state, by class of income and by zone of microdata, with the criteria of
    section N (the modeled bill 7 percent lower and higher gives the band). Modeled
    bills follow the same rules for every household, so the comparison says whether
    the model reproduces the low bills of the dwellings, not whether there is
    rationing. Writes ``low_bill_vs_pums_<state>.csv`` and
    ``low_bill_vs_pums_decision_<state>.csv``. Needs ``14_energy_burden.py``.
    """
    results = config.ROOT / "data" / "results" / "tables"
    modeled = _calibrated_households()
    table, decision_rows = [], []
    for period in ("1-Year", "5-Year"):
        observed = validation.read_pums_households(
            config.RAW / "pums_2018" / period / f"psam_h{STATE_FIPS}.csv",
            replicate_weights=True,
        )
        observed["income_class"] = _income_class(observed["income"])
        observed["state"] = config.STATE
        declared = observed["cost_observed"]
        reference = _reference_by_size(observed[declared])
        median = reference.reindex(observed["persons"].clip(upper=SIZE_CAP)).to_numpy()
        cost = observed["annual_cost"].to_numpy()
        observed["bill_below_half_median"] = np.where(
            declared, cost < 0.5 * median, np.nan
        )
        observed["bill_above_twice_median"] = np.where(
            declared, cost > 2.0 * median, np.nan
        )
        rows = _cell_weights(observed, modeled)
        rows = rows[rows["adjusted"] > 0].reset_index(drop=True)
        ref_rows = reference.reindex(rows["occupants"].clip(upper=SIZE_CAP)).to_numpy()
        frames = {}
        for scale, tag in (
            (1.0, "central"),
            (1 - BILL_BAND, "low"),
            (1 + BILL_BAND, "high"),
        ):
            bill = rows["bill"].to_numpy() * scale
            frames[tag] = rows.assign(
                bill_below_half_median=(bill < 0.5 * ref_rows).astype(float),
                bill_above_twice_median=(bill > 2.0 * ref_rows).astype(float),
            )
        for label in LOW_BILL_MEASURES:
            for key in ("state", "income_class", "puma"):
                obs = validation.replicate_ratio(observed, key, label)
                edges = {
                    tag: _modeled_ratio(
                        frame, key, frame["adjusted"] * frame[label], frame["adjusted"]
                    )
                    for tag, frame in frames.items()
                }
                table.append(
                    _compare_rows(
                        period,
                        label,
                        key,
                        obs,
                        edges["central"],
                        key,
                        low=edges["low"],
                        high=edges["high"],
                    )
                )
        logging.info(
            "%s median declared cost by size: %s",
            period,
            reference.round(0).to_dict(),
        )
    out = pd.concat(table, ignore_index=True)
    out.to_csv(results / f"low_bill_vs_pums_{STATE}.csv", index=False)
    for period in ("1-Year", "5-Year"):
        part = out[out["period"] == period]
        state_out = part[(part["level"] == "state") & ~part["inside_band"]]
        zones = part[part["level"] == "puma"]
        outside = zones.groupby("quantity")["inside_band"].apply(
            lambda s: int((~s).sum())
        )
        decision_rows.append(
            {
                "period": period,
                "state_outside_band": ", ".join(state_out["quantity"]) or "none",
                **{
                    f"zones_outside_{q}": int(outside.get(q, 0))
                    for q in LOW_BILL_MEASURES
                },
            }
        )
    decision = pd.DataFrame(decision_rows)
    decision.to_csv(results / f"low_bill_vs_pums_decision_{STATE}.csv", index=False)
    logging.info(
        "low and high bills, state and classes:\n%s",
        out[out["level"] != "puma"].round(3).to_string(),
    )
    logging.info("decision:\n%s", decision.to_string())


def _load_measure_values(table: pd.DataFrame) -> pd.DataFrame:
    """Tract value of each measure of the load, one column per measure."""
    score = table["score"]
    counted = table["counted"] > 0
    flags = pd.DataFrame(
        {
            "GEOID": table["GEOID"],
            "weight": table["weight"],
            "load_value": score * counted,
            "mean_of_all": score,
            "cut_above_0.2": score * (score > 0.2 + 1e-9),
            "squared_counted": score**2 * counted,
            "share_counted": counted * 1.0,
            "severe_share": (counted & (score >= 0.6 - 1e-9)) * 1.0,
        }
    )
    columns = [c for c in flags.columns if c not in ("GEOID", "weight")]
    num = flags[columns].mul(flags["weight"], axis=0).groupby(flags["GEOID"]).sum()
    return num.div(flags.groupby("GEOID")["weight"].sum(), axis=0)


def section_v_load_measures(splits: int = 20) -> None:
    """Stability and agreement of the measures of the load of the tract."""
    table = pd.read_parquet(config.INTERIM / f"load_households_{STATE}.parquet")
    buildings = table.groupby("GEOID")["building_id"].nunique()
    keep = buildings.index[buildings >= config.MIN_BURDEN_BUILDINGS]
    table = table[table["GEOID"].isin(keep)]
    full = _load_measure_values(table)
    rng = np.random.default_rng(config.INDICATOR_SEED)
    rho = {m: [] for m in full.columns}
    for _ in range(splits):
        half = rng.integers(0, 2, len(table))
        a = _load_measure_values(table[half == 0])
        b = _load_measure_values(table[half == 1])
        common = a.index.intersection(b.index)
        for m in full.columns:
            rho[m].append(a.loc[common, m].corr(b.loc[common, m], method="spearman"))
    stability = pd.DataFrame(
        {
            "measure": list(full.columns),
            "half_correlation": [float(np.mean(rho[m])) for m in full.columns],
        }
    )
    stability["full_sample_reliability"] = (
        2 * stability["half_correlation"] / (1 + stability["half_correlation"])
    )
    stability["tracts"] = len(full)
    top = {m: full[m] >= full[m].quantile(0.8) for m in full.columns}
    agreement = pd.DataFrame(
        [
            {
                "measure": a,
                "other": b,
                "spearman": float(full[a].corr(full[b], method="spearman")),
                "top_fifth_overlap": float((top[a] & top[b]).sum() / top[a].sum()),
            }
            for a in full.columns
            for b in full.columns
        ]
    )
    results = config.ROOT / "data" / "results" / "tables"
    results.mkdir(parents=True, exist_ok=True)
    stability.to_csv(results / f"load_measures_stability_{STATE}.csv", index=False)
    agreement.to_csv(results / f"load_measures_agreement_{STATE}.csv", index=False)
    logging.info(
        "stability of the load measures:%s%s", chr(10), stability.round(3).to_string()
    )
    logging.info(
        "agreement with the value of the tract:%s%s",
        chr(10),
        agreement[agreement["measure"] == "load_value"].round(3).to_string(),
    )


def _monthly_per_household(path) -> pd.DataFrame:
    """Mean energy per household and month of the dwellings of a monthly table."""
    return _monthly_per_household_table(pd.read_parquet(path))


def _monthly_per_household_table(table: pd.DataFrame) -> pd.DataFrame:
    """Mean energy per household and month of a monthly table already read."""
    energy = [
        c for c in table.columns if c.endswith("_kwh") and c != "electricity_pv_kwh"
    ]
    table["electricity"] = table[
        [c for c in energy if c.startswith("electricity_")]
    ].sum(axis=1)
    table["natural_gas"] = table[
        [c for c in energy if c.startswith("natural_gas_")]
    ].sum(axis=1)
    weighted = table[["electricity", "natural_gas"]].mul(table["coef"], axis=0)
    weighted["month"] = table["month"]
    weighted["coef"] = table["coef"]
    by_month = weighted.groupby("month").sum()
    return by_month[["electricity", "natural_gas"]].div(by_month["coef"], axis=0)


def section_w_expected_year_vs_2026() -> None:
    """Control of the expected year with the monthly sales of the year (not a fit).

    The ratio of the energy per household of the expected year to that of the
    baseline year, month by month, is compared with the same ratio measured by the
    Energy Information Administration (residential electricity per customer and
    residential natural gas volume) for the months of ``config.EXPECTED_YEAR`` that
    are published, over the same months of ``config.PV_YEAR``. Nothing is calibrated.
    The sales are net of the generation of the panels that customers installed after
    2018, so a measured ratio below the modeled one is expected. The gas customers
    of the last year with a count stand in for those of the expected year.
    """
    processed = config.ROOT / "data" / "processed"
    base = _monthly_per_household(processed / f"end_use_monthly_{STATE}.parquet")
    expected = _monthly_per_household(
        processed / f"end_use_monthly_expected_{STATE}.parquet"
    )
    directory = config.RAW / f"eia_state_totals_{STATE}"
    sales = pd.read_excel(
        directory / "sales_revenue.xlsx",
        sheet_name="Monthly-States",
        header=None,
        skiprows=3,
    ).iloc[:, :7]
    sales.columns = ["year", "month", "state", "status", "revenue", "mwh", "customers"]
    sales = sales[sales["state"] == config.STATE]
    text = re.sub(
        r"<[^>]+>|&nbsp;",
        " ",
        (directory / "n3010ut2m.htm").read_text(encoding="utf-8", errors="replace"),
    )

    def gas(year: int) -> np.ndarray:
        found = re.search(rf"(?<!\d){year}((?:\s+[\d,]+)+)", text)
        values = [float(v.replace(",", "")) for v in found.group(1).split()]
        return np.array(values[: 12 if year != config.EXPECTED_YEAR else len(values)])

    gas_expected = [v for v in gas(config.EXPECTED_YEAR)]
    months = len(gas_expected)
    gas_customers = _eia_gas_customers(directory)
    rows = []
    for m in range(1, months + 1):
        s0 = sales[(sales["year"] == config.PV_YEAR) & (sales["month"] == m)].iloc[0]
        s1 = sales[
            (sales["year"] == config.EXPECTED_YEAR) & (sales["month"] == m)
        ].iloc[0]
        measured_e = (s1["mwh"] / s1["customers"]) / (s0["mwh"] / s0["customers"])
        measured_g = (gas_expected[m - 1] / gas(config.PV_YEAR)[m - 1]) / (
            gas_customers["last"] / gas_customers["base"]
        )
        rows.append(
            {
                "month": m,
                "electricity_modeled_ratio": expected["electricity"][m]
                / base["electricity"][m],
                "electricity_measured_ratio": measured_e,
                "natural_gas_modeled_ratio": expected["natural_gas"][m]
                / base["natural_gas"][m],
                "natural_gas_measured_ratio": measured_g,
            }
        )
    table = pd.DataFrame(rows)
    weather = _weather_adjusted_ratios(
        processed / f"end_use_monthly_expected_{STATE}.parquet", base, months
    )
    if weather is not None:
        table = table.merge(weather, on="month", how="left")
        table["electricity_weather_difference_percent"] = 100 * (
            table["electricity_weather_ratio"] / table["electricity_measured_ratio"] - 1
        )
        table["natural_gas_weather_difference_percent"] = 100 * (
            table["natural_gas_weather_ratio"] / table["natural_gas_measured_ratio"] - 1
        )
    table["electricity_difference_percent"] = 100 * (
        table["electricity_modeled_ratio"] / table["electricity_measured_ratio"] - 1
    )
    table["natural_gas_difference_percent"] = 100 * (
        table["natural_gas_modeled_ratio"] / table["natural_gas_measured_ratio"] - 1
    )
    results = config.ROOT / "data" / "results" / "tables"
    table.to_csv(results / f"expected_year_monthly_check_{STATE}.csv", index=False)
    logging.info("expected year against the published months:\n%s", table.round(3))


def _weather_adjusted_ratios(path, base: pd.DataFrame, months: int):
    """Ratio to the baseline year with the weather of the year of the results.

    The heating columns of the expected-year monthly table (expected climate) are
    multiplied by the ratio of the degree days of each month of the year of the
    results to those of the window (state mean, households as weights), damped with
    ``config.EXPECTED_HEATING_RESPONSE_SCALE``; the cooling columns with the cooling
    degree days and ``config.EXPECTED_COOLING_RESPONSE_SCALE``. Returns ``None``
    when the monthly degree days have not been computed (``26_expected_year.py``,
    section D).
    """
    file = config.INTERIM / f"climate_monthly_{STATE}.csv"
    if not file.exists():
        return None
    dd = pd.read_csv(file, dtype={"id": str})
    table = pd.read_parquet(path)
    weight = table[table["month"] == 1].groupby("GEOID")["coef"].sum()
    window = dd[dd["year"].isin(config.EXPECTED_WINDOW)]
    window = window.groupby(["id", "month"])[["hdd", "cdd"]].mean().reset_index()
    actual = dd[dd["year"] == config.EXPECTED_YEAR]

    def state(frame: pd.DataFrame, column: str) -> pd.Series:
        wide = frame.pivot(index="id", columns="month", values=column)
        w = weight.reindex(wide.index).fillna(0.0)
        return wide.mul(w, axis=0).sum() / w.sum()

    factors = {}
    for kind, column, scale in (
        ("heating", "hdd", config.EXPECTED_HEATING_RESPONSE_SCALE),
        ("cooling", "cdd", config.EXPECTED_COOLING_RESPONSE_SCALE),
    ):
        ratio = state(actual, column) / state(window, column)
        factors[kind] = 1.0 + scale * (ratio - 1.0)
    energy = [
        c for c in table.columns if c.endswith("_kwh") and c != "electricity_pv_kwh"
    ]
    for c in energy:
        for kind in ("heating", "cooling"):
            if f"_{kind}" in c:
                table[c] = table[c] * table["month"].map(factors[kind]).fillna(1.0)
    adjusted = _monthly_per_household_table(table)
    out = pd.DataFrame(
        {
            "month": range(1, months + 1),
            "electricity_weather_ratio": [
                adjusted["electricity"][m] / base["electricity"][m]
                for m in range(1, months + 1)
            ],
            "natural_gas_weather_ratio": [
                adjusted["natural_gas"][m] / base["natural_gas"][m]
                for m in range(1, months + 1)
            ],
        }
    )
    return out


def section_x_rank_stability() -> None:
    """Stability of the order of the tracts between the baseline and the expected year.

    Compares, for the burden indicators and the value of the load, the rank
    correlation between 2018 and 2026, the share of tracts that change quintile
    and the overlap of the 10 % of tracts with the highest value. Writes
    ``rank_stability_baseline_expected_<state>.csv``.
    """
    processed = config.ROOT / "data" / "processed"
    columns = [
        ("burden", "over_6_modeled_calibrated"),
        ("burden", "over_10_modeled_calibrated"),
        ("burden", "poor_residual_modeled_calibrated"),
        ("burden", "poor_highcost_modeled_calibrated"),
        ("load", "load_value"),
    ]
    tables = {
        "burden": ("tract_burden_{}.csv", "tract_burden_expected_{}.csv"),
        "load": ("tract_load_{}.csv", "tract_load_expected_{}.csv"),
    }
    rows = []
    for kind, column in columns:
        base_file, year_file = (n.format(STATE) for n in tables[kind])
        base = pd.read_csv(processed / base_file, dtype={"GEOID": str})
        year = pd.read_csv(processed / year_file, dtype={"GEOID": str})
        both = base[["GEOID", column]].merge(
            year[["GEOID", column]], on="GEOID", suffixes=("_2018", "_2026")
        )
        both = both.dropna()
        a, b = both[f"{column}_2018"], both[f"{column}_2026"]
        quintile_a = pd.qcut(a.rank(method="first"), 5, labels=False)
        quintile_b = pd.qcut(b.rank(method="first"), 5, labels=False)
        top = max(1, int(round(0.1 * len(both))))
        top_a = set(both.loc[a.nlargest(top).index, "GEOID"])
        top_b = set(both.loc[b.nlargest(top).index, "GEOID"])
        rows.append(
            {
                "indicator": column,
                "tracts": len(both),
                "rank_correlation": a.corr(b, method="spearman"),
                "share_changing_quintile": float((quintile_a != quintile_b).mean()),
                "share_two_or_more_quintiles": float(
                    ((quintile_a - quintile_b).abs() >= 2).mean()
                ),
                "top_decile_overlap": len(top_a & top_b) / top,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"rank_stability_baseline_expected_{STATE}.csv",
        index=False,
    )
    logging.info("rank stability 2018 to 2026: %s", out.round(3).to_dict("records"))


def section_y_rank_noise() -> None:
    """How much of the change of order between 2018 and 2026 is sampling error.

    The tables of income by tract are survey estimates, so two draws of the same
    year already give different orders of the tracts. With the draws saved by
    ``14_energy_burden.py`` the rank correlation of the tracts is computed between
    two independent draws of the same year (``within_2018`` and ``within_2026``, the
    ceiling that a year can reach against itself) and between a draw of 2018 and one
    of 2026 (``between_years``); the observed correlation of the central estimates is
    ``central_between_years``. If ``between_years`` is close to the ceilings, the
    change of order is sampling error; if it is much lower, part of it is real.
    Writes ``rank_noise_baseline_expected_<state>.csv``.
    """
    base = pd.read_parquet(config.INTERIM / f"burden_draws_{STATE}.parquet")
    year = pd.read_parquet(config.INTERIM / f"burden_draws_expected_{STATE}.parquet")
    stability = pd.read_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"rank_stability_baseline_expected_{STATE}.csv"
    ).set_index("indicator")
    pairs = [(2 * k, 2 * k + 1) for k in range(len(base["draw"].unique()) // 2)]
    rows = []
    for name, central in (
        ("over_6", "over_6_modeled_calibrated"),
        ("over_10", "over_10_modeled_calibrated"),
        ("poor_residual", "poor_residual_modeled_calibrated"),
        ("poor_highcost", "poor_highcost_modeled_calibrated"),
    ):
        wide_a = base.pivot(index="GEOID", columns="draw", values=name)
        wide_b = year.pivot(index="GEOID", columns="draw", values=name)
        common = wide_a.index.intersection(wide_b.index)
        wide_a, wide_b = wide_a.loc[common], wide_b.loc[common]
        within_a = [wide_a[i].corr(wide_a[j], method="spearman") for i, j in pairs]
        within_b = [wide_b[i].corr(wide_b[j], method="spearman") for i, j in pairs]
        between = [wide_a[i].corr(wide_b[i], method="spearman") for i, _ in pairs]
        rows.append(
            {
                "indicator": central,
                "within_2018": float(np.mean(within_a)),
                "within_2026": float(np.mean(within_b)),
                "between_years": float(np.mean(between)),
                "central_between_years": float(
                    stability.loc[central, "rank_correlation"]
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"rank_noise_baseline_expected_{STATE}.csv",
        index=False,
    )
    logging.info("rank noise: %s", out.round(3).to_dict("records"))


def section_z_census_variable_quality() -> None:
    """Coefficient of variation and quality class of every census variable by tract.

    For every variable of the tables of ``data/raw/acs/acs5_<last year>`` (state
    tracts), the share of tracts with a zero estimate, the median coefficient of
    variation (margin of error over 1.645 times the estimate, in percent) of the
    others and the share of them in each quality class (high below 12 %, medium
    12 % to 40 %, low above 40 %, ``utils.cv_quality``). Writes
    ``acs_variable_quality_<state>.csv``.
    """
    folder = config.RAW / "acs" / f"acs5_{config.ACS_YEAR}"
    rows = []
    for path in sorted(folder.glob("*_tract_*.csv")):
        table = pd.read_csv(path, dtype={"GEOID": str})
        table = table[table["GEOID"].str.startswith(config.STATE_FIPS)]
        for variable, group in table.groupby("variable"):
            positive = group[(group["estimate"] > 0) & group["moe"].notna()]
            cv = utils.coefficient_of_variation(positive["estimate"], positive["moe"])
            quality = utils.cv_quality(cv)
            share = {
                name: float((quality == name).mean()) if len(cv) else np.nan
                for name in ("high", "medium", "low")
            }
            rows.append(
                {
                    "table": path.name.split("_")[0],
                    "variable": variable,
                    "tracts": len(group),
                    "share_zero": float((group["estimate"] == 0).mean()),
                    "median_cv_percent": float(np.nanmedian(cv)) if len(cv) else np.nan,
                    "share_high": share["high"],
                    "share_medium": share["medium"],
                    "share_low": share["low"],
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"acs_variable_quality_{STATE}.csv",
        index=False,
    )
    logging.info("quality of %d census variables written", len(out))


def section_aa_reweighting_variants() -> None:
    """How much the energy of the tracts depends on the tables used to reweight.

    The energy by tract was computed with four sets of Census tables (type of
    dwelling; plus heating fuel; plus bedrooms; plus household size). For the
    corrected heating, the cooling, the natural gas and the propane of heating, the
    state mean per dwelling (weighted by dwellings) of each variant and the rank
    correlation of the tracts of each variant with the one of
    ``config.STOCK_METHOD``. Writes ``reweighting_variants_<state>.csv``.
    """
    variants = [
        "type",
        "type_fuel",
        "type_fuel_bedrooms",
        "type_fuel_bedrooms_size",
    ]
    columns = [
        "heating_kwh",
        "cooling_kwh",
        "heating_kwh_natural_gas",
        "heating_kwh_propane",
    ]
    tables = {
        v: pd.read_csv(
            config.INTERIM / f"tract_energy_summary_reweighted_{v}_{STATE}.csv",
            dtype={"GEOID": str},
        ).set_index("GEOID")
        for v in variants
    }
    chosen = tables[config.STOCK_METHOD]
    rows = []
    for variant, table in tables.items():
        for column in columns:
            rows.append(
                {
                    "variant": variant,
                    "quantity": column,
                    "state_mean_kwh": float(
                        np.average(table[column], weights=table["dwellings"])
                    ),
                    "rank_correlation_with_chosen": table[column].corr(
                        chosen[column], method="spearman"
                    ),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"reweighting_variants_{STATE}.csv",
        index=False,
    )
    logging.info("reweighting variants: %s", out.round(3).to_dict("records"))


def _eia_gas_customers(directory) -> dict:
    """Residential gas customers of the base year and of the last year with a count."""
    page = directory / "na1501_sut_8a.htm"
    table = next(t for t in pd.read_html(page) if "Decade" in t.columns)
    series = {}
    for row in table.itertuples(index=False):
        decade = int(str(row[0])[:4])
        for k, value in enumerate(row[1:]):
            if pd.notna(value):
                series[decade + k] = float(value)
    return {"base": series[config.PV_YEAR], "last": series[max(series)]}


def section_ab_heat_pump_bills_vs_recs() -> None:
    """Compare the energy bill of homes with a central heat pump and with a gas furnace.

    The Residential Energy Consumption Survey of 2020 measures the yearly energy cost
    of each home. In homes of a cold climate (heating degree days of 5,000 or more, and
    4,000 to 7,000), the difference of the cost of the homes whose main heating is a
    central heat pump against those with a gas furnace is estimated with the size of
    the home, the degree days, tenure and persons as covariates and the replicate
    weights of the survey. It is a cross section with its confounders (income,
    insulation), so it checks the sign and the order of magnitude of the saving of the
    bill of a heat pump (``29_entry_balance.py``), not its value. Writes
    ``heat_pump_bill_vs_recs_<state>.csv`` in ``data/results/tables``.
    """
    path = config.RAW / "recs_2020" / "recs2020_public_v7.csv"
    recs = pd.read_csv(path)
    replicate = [f"NWEIGHT{i}" for i in range(1, 61)]
    recs["group"] = np.where(
        (recs["EQUIPM"] == 3) & (recs["FUELHEAT"] == 1),
        "gas_furnace",
        np.where(recs["EQUIPM"] == 4, "central_heat_pump", ""),
    )
    recs = recs[
        (recs["group"] != "") & (recs["TOTSQFT_EN"] > 0) & (recs["TOTALDOL"] > 0)
    ]
    recs = recs.assign(
        log_area=np.log(recs["TOTSQFT_EN"]),
        heating_degree_days=recs["HDD65"] / 1000.0,
        cooling_degree_days=recs["CDD65"] / 1000.0,
        owner=(recs["KOWNRENT"] == 1).astype(float),
        persons=recs["NHSLDMEM"].astype(float),
    )
    covariates = [
        "log_area",
        "heating_degree_days",
        "cooling_degree_days",
        "owner",
        "persons",
    ]
    samples = {
        "heating degree days 5000 or more": recs["HDD65"] >= 5000,
        "heating degree days 4000 to 7000": recs["HDD65"].between(4000, 7000),
        "Mountain North division (Utah, Colorado, Idaho, Montana, Wyoming)": (
            recs["DIVISION"] == "Mountain North"
        ),
    }
    rows = []
    for label, keep in samples.items():
        sample = recs[keep]
        out = validation.log_cost_difference(
            sample, "TOTALDOL", "group", "gas_furnace", covariates, "NWEIGHT", replicate
        )
        gas = sample[sample["group"] == "gas_furnace"]
        mean_gas = float(np.average(gas["TOTALDOL"], weights=gas["NWEIGHT"]))
        row = out.iloc[0]
        rows.append(
            {
                "sample": label,
                "gas_furnace_homes": int(len(gas)),
                "heat_pump_homes": int(row["households"]),
                "mean_cost_gas_furnace": mean_gas,
                "difference_dollars": mean_gas * row["difference_pct"] / 100.0,
                "half_width_95_dollars": 1.96
                * mean_gas
                * float(np.exp(row["se_log"]) - 1.0),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"heat_pump_bill_vs_recs_{STATE}.csv",
        index=False,
    )
    logging.info(
        "heat pump against gas furnace, yearly energy cost:\n%s",
        result.round(0).to_string(index=False),
    )


def _tract_geometries(tracts: list[str]):
    """Polygons of the tracts in meters (Conus Albers), in the order of ``tracts``."""
    import geopandas as gpd

    path = (
        config.RAW
        / "geography"
        / f"cartographic_2020_tract_{STATE}"
        / f"cb_2020_{STATE_FIPS}_tract_500k.shp"
    )
    shapes = gpd.read_file(path).to_crs(5070).set_index("GEOID")
    return shapes.loc[tracts, "geometry"].tolist()


def _lead_burden() -> pd.DataFrame:
    """Energy burden of the tracts in LEAD: aggregate and share of households over."""
    member = f"{config.STATE} AMI Census Tracts 2022.csv"
    zip_path = config.RAW / "lead_2022" / f"{config.STATE}-2022-LEAD-data.zip"
    with zipfile.ZipFile(zip_path) as archive, archive.open(member) as handle:
        table = pd.read_csv(handle, dtype={"FIP": str})
    spend = table["ELEP*UNITS"] + table["GASP*UNITS"] + table["FULP*UNITS"]
    income = table["HINCP*UNITS"]
    over = (spend / income.where(income > 0)) > config.LOAD_COST_LIMIT
    frame = pd.DataFrame(
        {
            "GEOID": table["FIP"],
            "units": table["UNITS"],
            "spend": spend,
            "income": income,
            "over": table["UNITS"] * over.fillna(False),
        }
    )
    by = frame.groupby("GEOID").sum()
    return pd.DataFrame(
        {
            "lead_burden": by["spend"] / by["income"],
            "lead_share_over": by["over"] / by["units"],
        }
    )


def section_ac_spatial_pattern(permutations: int = 999) -> None:
    """Moran's I of the load and the relief, and the contrast with LEAD."""
    tables = config.ROOT / "data" / "results" / "tables"
    seed = config.LABEL_SEED
    load = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_load_{STATE}.csv",
        dtype={"GEOID": str},
    )
    load = load[~load["few_buildings"]].set_index("GEOID")
    relief = pd.read_csv(tables / f"scenario_relief_{STATE}.csv", dtype={"GEOID": str})
    measures = ("envelope", "heat_pump", "dual_fuel", "combined")
    relief = relief[relief["scenario"].isin(measures)]
    quantities = {"load_2018": load["load_value"]}
    for (scenario, variant, year), part in relief.groupby(
        ["scenario", "variant", "year"]
    ):
        quantities[f"relief_{scenario}_{variant}_{year}"] = part.set_index("GEOID")[
            "relief"
        ]
    summary, clusters, counts = [], [], []
    for name, values in quantities.items():
        values = values.dropna()
        tracts = sorted(values.index)
        shapes = _tract_geometries(tracts)
        x = values.loc[tracts].to_numpy(float)
        centroids = np.array([[g.centroid.x, g.centroid.y] for g in shapes])
        definitions = {
            "queen": spatial.queen_weights(shapes, buffer=100.0),
            "nearest_6": spatial.knn_weights(centroids[:, 0], centroids[:, 1], k=6),
        }
        for kind, weights in definitions.items():
            test = spatial.global_morans_i(x, weights, permutations, seed)
            summary.append(
                {"quantity": name, "neighbors": kind, "tracts": len(x), **test}
            )
        local = spatial.local_morans_i(x, definitions["queen"], permutations, seed)
        local.insert(0, "GEOID", tracts)
        local.insert(0, "quantity", name)
        clusters.append(local)
        kinds = local[local["significant"]].groupby("quadrant").size()
        counts.append(
            {
                "quantity": name,
                "tracts": len(x),
                **{q: int(kinds.get(q, 0)) for q in ("HH", "LL", "HL", "LH")},
            }
        )
        logging.info("spatial pattern %s done", name)
    pd.DataFrame(summary).to_csv(
        tables / f"spatial_autocorrelation_{STATE}.csv", index=False
    )
    pd.concat(clusters, ignore_index=True).to_csv(
        tables / f"spatial_clusters_{STATE}.csv", index=False
    )
    pd.DataFrame(counts).to_csv(
        tables / f"spatial_cluster_counts_{STATE}.csv", index=False
    )
    lead = _lead_burden()
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    )
    burden = burden[~burden["few_buildings"]].set_index("GEOID")
    pairs = {
        "load_value_vs_lead_burden": (load["load_value"], lead["lead_burden"]),
        "modeled_share_over_vs_lead_share_over": (
            burden["over_6_modeled_calibrated"],
            lead["lead_share_over"],
        ),
        "modeled_share_over_vs_lead_burden": (
            burden["over_6_modeled_calibrated"],
            lead["lead_burden"],
        ),
    }
    rows = []
    for name, (model, other) in pairs.items():
        both = pd.concat([model, other], axis=1, join="inner").dropna()
        rows.append(
            {
                "pair": name,
                "tracts": len(both),
                "spearman": both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman"),
                "top_fifth_overlap": top_share_overlap(
                    both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
                ),
            }
        )
    pd.DataFrame(rows).to_csv(tables / f"load_vs_lead_{STATE}.csv", index=False)
    logging.info("load against LEAD: %s", rows)


def section_ad_dwellings_without_package() -> None:
    """Share of households in dwellings that no package of measures applies to."""
    tables = config.ROOT / "data" / "results" / "tables"
    baseline = pd.read_parquet(
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet",
        columns=["bldg_id", "in.vintage"],
    )
    packaged = pd.read_csv(
        config.INTERIM / f"scenario_models_{STATE}" / "dwellings.csv",
        usecols=["bldg_id"],
    )
    weights = (
        pd.read_parquet(
            config.INTERIM / f"dwelling_cost_validation_{STATE}.parquet",
            columns=["GEOID", "building_id", "weight"],
        )
        .groupby(["GEOID", "building_id"], as_index=False)["weight"]
        .max()
        .merge(baseline, left_on="building_id", right_on="bldg_id", how="left")
    )
    weights["without"] = ~weights["building_id"].isin(set(packaged["bldg_id"]))
    weights["weight_without"] = weights["weight"] * weights["without"]
    by_tract = weights.groupby("GEOID")[["weight", "weight_without"]].sum()
    by_tract["share_without_package"] = by_tract["weight_without"] / by_tract["weight"]
    by_tract.reset_index().to_csv(
        tables / f"dwellings_without_package_{STATE}.csv", index=False
    )
    by_vintage = weights.groupby("in.vintage")[["weight", "weight_without"]].sum()
    by_vintage["share_without_package"] = (
        by_vintage["weight_without"] / by_vintage["weight"]
    )
    by_vintage["share_of_households"] = (
        by_vintage["weight"] / by_vintage["weight"].sum()
    )
    by_vintage.reset_index().to_csv(
        tables / f"dwellings_without_package_by_vintage_{STATE}.csv", index=False
    )
    logging.info(
        "households without a package: %.3f; by tract median %.3f, maximum %.3f",
        weights["weight_without"].sum() / weights["weight"].sum(),
        by_tract["share_without_package"].median(),
        by_tract["share_without_package"].max(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_composition()
    section_b_recs()
    section_c_lead()
    section_d_known_population()
    section_e_sleep_rules()
    section_f_composition_vs_lead()
    section_g_monthly_vs_eia()
    section_h_origin_of_the_difference()
    section_i_other_states()
    section_j_cost_vs_eia()
    section_k_baseline_vs_recent()
    section_l_cost_vs_lead()
    section_m_income_vs_pums()
    section_n_burden_vs_pums()
    section_o_income_substitution()
    section_p_income_by_tract()
    section_q_calibrated_burden_vs_pums()
    section_r_spread_burden_vs_pums()
    section_s_poverty_vs_pums()
    section_t_poverty_vs_tract_table()
    section_u_low_bill_vs_pums()
    section_v_load_measures()
    section_w_expected_year_vs_2026()
    section_x_rank_stability()
    section_y_rank_noise()
    section_z_census_variable_quality()
    section_aa_reweighting_variants()
    section_ab_heat_pump_bills_vs_recs()
    section_ac_spatial_pattern()
    section_ad_dwellings_without_package()
