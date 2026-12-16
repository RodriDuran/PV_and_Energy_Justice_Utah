"""Validation of the link between the tracts and the modeled ResStock dwellings.

The base method builds the types of dwelling of a tract from the Census table of
tenure by year built by units in structure, so it reproduces that table by
construction. What can fail is everything else: the modeled dwellings chosen for
each type may not look like the dwellings of the tract in characteristics that
the Census also publishes for each tract and that matter for the energy used.
This module compares, tract by tract, the composition implied by the chosen
dwellings with the Census counts for

* the main heating fuel by tenure (ACS table B25117),
* the number of bedrooms by tenure (B25042),
* the household size by tenure (B25009), and
* the presence of air conditioning (Census Bureau local estimates, LACE).

The measures follow the quality checks of synthetic populations: the total
absolute error, which adds the absolute differences between the synthetic and the
Census counts, and the absolute percentage difference of each category (Jiang et
al. 2024, ``jiang_2024_synthetic``). The comparison is made on the mix, not on the
totals: the implied counts of a tenure are scaled to the Census total of that
tenure in the compared table, so that the small differences between two ACS
tables do not count as errors.

References
----------
Jiang et al. (2024), synthetic population of the United States
(``jiang_2024_synthetic``); Kuh et al. (2022, ``kuh_2022_loo_mrp``) warn that
errors measured on single dwellings say little about the error of an area, which
is why the comparison is made for each tract.
"""

from __future__ import annotations

import os
import re
import zipfile
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "COMPARISONS",
    "GROUP_TYPES",
    "compare_income_summaries",
    "compare_with_recs",
    "income_summary",
    "lead_convergence",
    "log_cost_difference",
    "base_load_heating_factor",
    "bootstrap_ratio",
    "measured_level_factors",
    "read_eia_gas_customers",
    "read_eia_monthly_residential",
    "read_eia_residential_totals",
    "read_lead_tract_means",
    "read_pums_households",
    "read_recs",
    "replicate_ratio",
    "resstock_household_incomes",
    "INCOME_2019_TO_2018",
    "recs_end_use_means",
    "resstock_end_use_means",
    "recs_share",
    "recs_means",
    "composition_classes",
    "air_conditioning_comparison",
    "composition_errors",
    "implied_composition",
    "observed_composition",
    "resstock_class",
    "weighted_quantile",
]

#: Comparisons by tenure: name -> (ACS table, ResStock column that gives the class).
COMPARISONS = {
    "heating_fuel": ("B25117", "heating_fuel"),
    "bedrooms": ("B25042", "bedrooms"),
    "household_size": ("B25009", "occupants"),
}

# ResStock heating fuels -> comparison classes. Fuel oil, other fuel and no
# heating fuel are grouped with the rare Census fuels (fuel oil, coal, solar,
# other fuel, no fuel used) in the class "other", because the two sources do not
# distinguish them in the same way.
_FUEL_CLASS = {
    "Natural Gas": "utility_gas",
    "Propane": "propane",
    "Electricity": "electricity",
    "Wood": "wood",
}


def composition_classes() -> pd.DataFrame:
    """Return the classes in which the Census tables are compared.

    Returns
    -------
    pandas.DataFrame
        Columns ``table`` (``heating_fuel``, ``bedrooms`` or ``household_size``),
        ``variable`` (variable of the ACS table), ``tenure``, ``class``, ``source`` and
        ``evidence_url`` (the table of the Census Bureau API that gives the labels).
        Built from the variable labels of the Census Bureau API for the tables
        B25117, B25042 and B25009; the totals and subtotals are not included.
        Bedrooms "none" and "1" form one class because ResStock has no
        dwelling with no bedroom; household sizes of 7 or more form one class.

    Examples
    --------
    >>> classes = composition_classes()
    >>> classes.columns.tolist()
    ['table', 'variable', 'tenure', 'class', 'source', 'evidence_url']
    """
    path = resources.files("utah_ejpi") / "data" / "composition_classes.csv"
    with resources.as_file(path) as file:
        return pd.read_csv(file, dtype=str)


def resstock_class(dwellings: pd.DataFrame, table: str) -> pd.Series:
    """Give each modeled dwelling its class for one comparison.

    Parameters
    ----------
    dwellings : pandas.DataFrame
        Contract ``resstock_dwellings`` with the columns ``heating_fuel``,
        ``bedrooms`` and ``occupants``.
    table : {"heating_fuel", "bedrooms", "household_size"}
        Comparison.

    Returns
    -------
    pandas.Series
        Class of each dwelling, with the labels of :func:`composition_classes`.

    Raises
    ------
    KeyError
        If the comparison is unknown.

    Notes
    -----
    ResStock codes bedrooms from 1 to 5 and the enumeration does not say that 5
    means "5 or more"; its technical reference guide (2025 release 1, section on
    the Bedrooms characteristic) states that more than 5 bedrooms are labeled 5 and
    0 bedrooms are labeled 1, so it is compared with the Census class "5 or more"
    (and the Census class "0 or 1" holds the 1).

    Examples
    --------
    >>> resstock_class(dwellings, "bedrooms")  # doctest: +SKIP
    """
    if table == "heating_fuel":
        return dwellings["heating_fuel"].map(_FUEL_CLASS).fillna("other")
    if table == "bedrooms":
        bed = dwellings["bedrooms"]
        return bed.map(
            lambda n: "0 or 1" if n <= 1 else ("5 or more" if n >= 5 else str(n))
        )
    if table == "household_size":
        size = dwellings["occupants"].astype(int)
        return size.map(lambda n: "7 or more" if n >= 7 else str(n))
    raise KeyError(f"Unknown comparison {table!r}.")


def observed_composition(
    acs_table: pd.DataFrame, table: str, state_fips: str
) -> pd.DataFrame:
    """Count the dwellings of each tract by tenure and class from a Census table.

    Parameters
    ----------
    acs_table : pandas.DataFrame
        ACS table in long format (``GEOID``, ``variable``, ``estimate``).
    table : {"heating_fuel", "bedrooms", "household_size"}
        Comparison; selects the table and the classes.
    state_fips : str
        Two-digit state FIPS code.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``tenure``, ``class`` and ``observed`` (dwellings), adding the
        Census categories that form each class.

    Examples
    --------
    >>> table = read_acs_table("B25117_tract_us.csv")  # from housing_stock
    ...     # doctest: +SKIP
    >>> observed_composition(table, "heating_fuel", "49")  # doctest: +SKIP
    """
    classes = composition_classes()
    classes = classes[classes["table"] == table]
    rows = acs_table[acs_table["GEOID"].str.startswith(state_fips)]
    joined = rows.merge(classes, on="variable", how="inner")
    return (
        joined.groupby(["GEOID", "tenure", "class"], as_index=False)["estimate"]
        .sum()
        .rename(columns={"estimate": "observed"})
    )


def implied_composition(
    weights: pd.DataFrame, donors: pd.DataFrame, dwellings: pd.DataFrame, table: str
) -> pd.DataFrame:
    """Count the dwellings of each tract by tenure and class implied by the donors.

    Parameters
    ----------
    weights : pandas.DataFrame
        Contract ``tract_type_weights`` (dwellings of each type in each tract).
    donors : pandas.DataFrame
        Contract ``tract_type_donors``.
    dwellings : pandas.DataFrame
        Contract ``resstock_dwellings`` with the columns of the comparison.
    table : {"heating_fuel", "bedrooms", "household_size"}
        Comparison.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``tenure``, ``class`` and ``implied``: for every type of
        dwelling, its Census count is distributed among the classes in proportion
        to the weights of the modeled dwellings that stand for it, and the
        results are added over the types of the same tenure. The tenure is the
        one of the Census type: tenure is part of the type, so donors always
        have the tenure of the type they represent, except when the nearest
        year-built class is used, which keeps tenure too.

    Examples
    --------
    >>> implied_composition(weights, donors, dwellings, "heating_fuel")
    ...     # doctest: +SKIP
    """
    attrs = dwellings[["building_id"]].assign(
        **{"class": resstock_class(dwellings, table)}
    )
    keys = ["GEOID", "tenure", "vintage", "building_type"]
    joined = donors.merge(attrs, on="building_id", how="left", validate="many_to_one")
    if joined["class"].isna().any():
        raise ValueError("Some donors are not in the dwellings table.")
    share = joined.groupby([*keys, "class"], as_index=False)["donor_weight"].sum()
    share = share.merge(weights[[*keys, "weight"]], on=keys, validate="many_to_one")
    share["implied"] = share["donor_weight"] * share["weight"]
    return share.groupby(["GEOID", "tenure", "class"], as_index=False)["implied"].sum()


def composition_errors(
    implied: pd.DataFrame, observed: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the implied composition with the Census counts.

    Parameters
    ----------
    implied, observed : pandas.DataFrame
        Outputs of :func:`implied_composition` and :func:`observed_composition`.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(by_tract, by_class)``. ``by_tract`` has ``GEOID``, ``dwellings`` (Census
        total of the compared table), ``tae`` (total absolute error: the sum over
        tenure and class of the absolute difference between the implied and the
        Census counts, after scaling the implied counts of each tenure to the
        Census total of that tenure) and ``tae_share`` (``tae`` over
        ``dwellings``; it is twice the share of dwellings that would have to
        change class to match the Census). ``by_class`` has, for the state,
        ``tenure``, ``class``, ``observed``, ``implied``, ``difference`` and
        ``apd`` (absolute percentage difference of the class).

    Notes
    -----
    A tract with no Census dwellings of a tenure contributes nothing for that
    tenure. The tracts of the Census table that lack donors are left out.

    Examples
    --------
    >>> composition_errors(implied, observed)  # doctest: +SKIP
    """
    both = observed.merge(implied, on=["GEOID", "tenure", "class"], how="outer").fillna(
        {"observed": 0.0, "implied": 0.0}
    )
    obs_total = both.groupby(["GEOID", "tenure"])["observed"].transform("sum")
    imp_total = both.groupby(["GEOID", "tenure"])["implied"].transform("sum")
    # Scale the implied counts to the Census total of the tenure so that only
    # the mix is compared.
    scale = np.where(
        imp_total > 0, obs_total / imp_total.where(imp_total > 0, 1.0), 0.0
    )
    both["implied"] = both["implied"] * scale
    both["abs_error"] = (both["implied"] - both["observed"]).abs()
    by_tract = both.groupby("GEOID").agg(
        dwellings=("observed", "sum"), tae=("abs_error", "sum")
    )
    by_tract["tae_share"] = by_tract["tae"] / by_tract["dwellings"].where(
        by_tract["dwellings"] > 0
    )
    by_tract = by_tract.reset_index()
    by_class = both.groupby(["tenure", "class"], as_index=False)[
        ["observed", "implied"]
    ].sum()
    by_class["difference"] = by_class["implied"] - by_class["observed"]
    by_class["apd"] = by_class["difference"].abs() / by_class["observed"].where(
        by_class["observed"] > 0
    )
    return by_tract, by_class


def air_conditioning_comparison(
    weights: pd.DataFrame,
    donors: pd.DataFrame,
    dwellings: pd.DataFrame,
    lace: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the share of dwellings with cooling with the Census estimates.

    Parameters
    ----------
    weights : pandas.DataFrame
        Contract ``tract_type_weights``.
    donors : pandas.DataFrame
        Contract ``tract_type_donors``.
    dwellings : pandas.DataFrame
        Contract ``resstock_dwellings`` with the column ``cooling_type``.
    lace : pandas.DataFrame
        Census Bureau local estimates of air conditioning (LACE) by tract, with
        the columns ``STATE``, ``COUNTY``, ``TRACT``, ``HSE_OCC_E`` (occupied
        dwellings) and ``AC_E`` (occupied dwellings with air conditioning).

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``observed_share`` (``AC_E / HSE_OCC_E``), ``implied_share``
        (share of the tract's dwellings whose modeled donors have a cooling
        system, weighting donors and types as in :func:`implied_composition`) and
        ``difference`` (implied minus observed).

    Notes
    -----
    LACE is a model-based estimate of the Census Bureau, not a count, and it is
    not stated whether evaporative coolers count as air conditioning (NO
    VERIFICADO). ResStock does not model evaporative coolers, so dwellings that
    have one are modeled with no cooling or with another system.

    Examples
    --------
    >>> air_conditioning_comparison(weights, donors, dwellings, lace)  # doctest: +SKIP
    """
    cooled = dwellings[["building_id"]].assign(
        cooled=(dwellings["cooling_type"] != "None").astype(float)
    )
    keys = ["GEOID", "tenure", "vintage", "building_type"]
    joined = donors.merge(cooled, on="building_id", how="left", validate="many_to_one")
    joined["cooled"] = joined["cooled"] * joined["donor_weight"]
    share = joined.groupby(keys, as_index=False)["cooled"].sum()
    share = share.merge(weights[[*keys, "weight"]], on=keys, validate="many_to_one")
    share["with_ac"] = share["cooled"] * share["weight"]
    by_tract = share.groupby("GEOID").agg(
        with_ac=("with_ac", "sum"), total=("weight", "sum")
    )
    by_tract["implied_share"] = by_tract["with_ac"] / by_tract["total"].where(
        by_tract["total"] > 0
    )
    geoid = lace["STATE"].astype(str).str.zfill(2) + lace["COUNTY"].astype(
        str
    ).str.zfill(3)
    geoid = geoid + lace["TRACT"].astype(str).str.zfill(6)
    obs = pd.DataFrame(
        {
            "GEOID": geoid,
            "observed_share": lace["AC_E"]
            / lace["HSE_OCC_E"].where(lace["HSE_OCC_E"] > 0),
        }
    )
    out = obs.merge(by_tract[["implied_share"]].reset_index(), on="GEOID", how="inner")
    out["difference"] = out["implied_share"] - out["observed_share"]
    return out


# ---------------------------------------------------------------------------
# Comparison of the energy with reference data
# ---------------------------------------------------------------------------

#: Thousand Btu in a kilowatt-hour (1 kWh = 3,412.14 Btu).
KBTU_PER_KWH = 3.41214

#: Number of jackknife replicate weights of the 2020 RECS and the Student t
#: quantile of the 97.5 percentile for its 59 nominal degrees of freedom.
RECS_REPLICATES = 60
T_975_59_DF = 2.001

_STRUCTURE_RECS = {
    1: "mobile_home",
    2: "single_family",
    3: "single_family",
    4: "multifamily_2_to_4",
    5: "multifamily_5_or_more",
}
_STRUCTURE_RESSTOCK = {
    "1": "single_family",
    "2 to 4": "multifamily_2_to_4",
    "5 to 19": "multifamily_5_or_more",
    "20 to 49": "multifamily_5_or_more",
    "50 or more": "multifamily_5_or_more",
    "mobile": "mobile_home",
}
_FUEL_RECS = {1: "utility_gas", 5: "electricity", 2: "propane"}
_FUEL_RESSTOCK = {
    "Natural Gas": "utility_gas",
    "Electricity": "electricity",
    "Propane": "propane",
}
GROUP_TYPES = ("all", "tenure", "structure", "heating_fuel")


def read_recs(path: str | os.PathLike, state: str) -> pd.DataFrame:
    """Read the households of one state from the 2020 RECS public file.

    Parameters
    ----------
    path : path-like
        ``recs2020_public_v7.csv`` of the U.S. Energy Information Administration.
    state : str
        Two-letter postal code of the state.

    Returns
    -------
    pandas.DataFrame
        The households of the state with their final weight ``NWEIGHT``, the 60
        replicate weights ``NWEIGHT1`` to ``NWEIGHT60``, and the columns used in
        the comparison: ``KOWNRENT``, ``TYPEHUQ``, ``FUELHEAT``, ``TOTALBTUSPH``
        (space heating, all fuels, thousand Btu), ``KWHCOL`` (electricity for
        cooling, kWh) and ``ACEQUIPM_PUB`` (main air conditioning equipment; 6 is
        an evaporative or swamp cooler).

    Notes
    -----
    The end uses of the RECS are not metered: the codebook calls them
    "calibrated" usage, estimated from bills and adjusted to totals. The cooling
    figure includes evaporative coolers, which ResStock does not model, and the
    heating figure includes main and secondary equipment.

    Examples
    --------
    >>> read_recs("recs2020_public_v7.csv", "UT").head()  # doctest: +SKIP
    """
    columns = [
        "state_postal",
        "NWEIGHT",
        *[f"NWEIGHT{i}" for i in range(1, RECS_REPLICATES + 1)],
        "KOWNRENT",
        "TYPEHUQ",
        "FUELHEAT",
        "TOTALBTUSPH",
        "KWHCOL",
        "ACEQUIPM_PUB",
    ]
    recs = pd.read_csv(path, usecols=columns)
    return recs[recs["state_postal"] == state].reset_index(drop=True)


def recs_share(
    recs: pd.DataFrame, column: str, values: int | tuple[int, ...]
) -> tuple[float, float]:
    """Share of the households of a RECS state with a value of a variable.

    Parameters
    ----------
    recs : pandas.DataFrame
        Output of :func:`read_recs`.
    column : str
        Variable of the file (for example ``"ACEQUIPM_PUB"``).
    values : int or tuple of int
        Codes that count.

    Returns
    -------
    tuple of float
        ``(share, standard_error)`` of the share of households, weighted with
        ``NWEIGHT``; the error follows the jackknife formula of the RECS guide
        with the 60 replicate weights, as in :func:`recs_means`.

    Raises
    ------
    KeyError
        If the variable is not in ``recs``.

    Examples
    --------
    >>> recs = pd.DataFrame({"x": [6, 1], "NWEIGHT": [1.0, 3.0]})
    >>> for i in range(1, 61):
    ...     recs[f"NWEIGHT{i}"] = recs["NWEIGHT"]
    >>> recs_share(recs, "x", 6)
    (0.25, 0.0)

    References
    ----------
    U.S. Energy Information Administration (2023), 2020 RECS microdata guide
    (``eia_2023_recs2020``), section on the jackknife method.
    """
    flag = recs[column].isin(np.atleast_1d(values)).astype(float)
    share = float((flag * recs["NWEIGHT"]).sum() / recs["NWEIGHT"].sum())
    reps = [f"NWEIGHT{i}" for i in range(1, RECS_REPLICATES + 1)]
    estimates = recs[reps].mul(flag, axis=0).sum() / recs[reps].sum()
    se = np.sqrt(
        (RECS_REPLICATES - 1) / RECS_REPLICATES * ((estimates - share) ** 2).sum()
    )
    return share, float(se)


def _recs_labels(recs: pd.DataFrame) -> pd.DataFrame:
    """Add the group labels and the values of the comparison to RECS households."""
    out = recs.copy()
    out["all"] = "all"
    # Households that occupy without paying rent count as renters, as in the
    # Census tables.
    out["tenure"] = np.where(out["KOWNRENT"] == 1, "Owner", "Renter")
    out["structure"] = out["TYPEHUQ"].map(_STRUCTURE_RECS)
    out["heating_fuel"] = out["FUELHEAT"].map(_FUEL_RECS).fillna("other")
    out["heating_kwh"] = out["TOTALBTUSPH"] / KBTU_PER_KWH
    out["cooling_kwh"] = out["KWHCOL"]
    return out


def recs_means(recs: pd.DataFrame, variable: str) -> pd.DataFrame:
    """Compute the weighted mean of a RECS variable by group, with its error.

    Parameters
    ----------
    recs : pandas.DataFrame
        Output of :func:`read_recs`.
    variable : {"heating_kwh", "cooling_kwh"}
        Annual space heating (all fuels) or cooling electricity, in kWh.

    Returns
    -------
    pandas.DataFrame
        ``group_type`` (``all``, ``tenure``, ``structure`` or ``heating_fuel``),
        ``group``, ``mean``, ``se`` and ``n`` (households in the sample). The
        standard error follows the jackknife formula of the RECS guide:
        ``sqrt((R - 1) / R * sum((estimate_r - estimate) ** 2))`` over the ``R``
        = 60 replicate weights.


    Examples
    --------
    >>> recs_means(recs, "heating_kwh")  # doctest: +SKIP

    References
    ----------
    U.S. Energy Information Administration (2023), 2020 RECS microdata guide
    (``eia_2023_recs2020``), section on the jackknife method.
    """
    data = _recs_labels(recs)
    replicate_cols = [f"NWEIGHT{i}" for i in range(1, RECS_REPLICATES + 1)]
    rows = []
    for group_type in GROUP_TYPES:
        for group, sub in data.groupby(group_type):
            value = sub[variable]
            mean = (value * sub["NWEIGHT"]).sum() / sub["NWEIGHT"].sum()
            reps = (sub[replicate_cols].mul(value, axis=0)).sum() / sub[
                replicate_cols
            ].sum()
            se = np.sqrt(
                (RECS_REPLICATES - 1) / RECS_REPLICATES * ((reps - mean) ** 2).sum()
            )
            rows.append((group_type, group, mean, se, len(sub)))
    return pd.DataFrame(rows, columns=["group_type", "group", "mean", "se", "n"])


def _modeled_groups(
    frame: pd.DataFrame, tenure: str, building_type: str, fuel: str
) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["all"] = "all"
    out["tenure"] = frame[tenure]
    out["structure"] = frame[building_type].map(_STRUCTURE_RESSTOCK)
    out["heating_fuel"] = frame[fuel].map(_FUEL_RESSTOCK).fillna("other")
    return out


def _weighted_means(
    groups: pd.DataFrame, values: pd.Series, weights: pd.Series, name: str
) -> pd.DataFrame:
    rows = []
    for group_type in GROUP_TYPES:
        frame = pd.DataFrame(
            {"g": groups[group_type], "v": values * weights, "w": weights}
        )
        sums = frame.groupby("g")[["v", "w"]].sum()
        for group, row in sums.iterrows():
            rows.append(
                (group_type, group, row["v"] / row["w"] if row["w"] > 0 else np.nan)
            )
    return pd.DataFrame(rows, columns=["group_type", "group", name])


def compare_with_recs(
    recs: pd.DataFrame,
    dwellings: pd.DataFrame,
    donor_energy: pd.DataFrame,
    variable: str,
) -> pd.DataFrame:
    """Compare the modeled consumption with the RECS means, by group.

    Three modeled versions are compared with the RECS to separate causes: the
    occupied dwellings of ResStock with their own weights (``resstock``), the
    dwellings of the tracts built with the Census counts without the climate
    correction (``tracts_uncorrected``) and with it (``tracts_corrected``).

    Parameters
    ----------
    recs : pandas.DataFrame
        Output of :func:`read_recs`.
    dwellings : pandas.DataFrame
        Contract ``resstock_dwellings`` with the consumption columns.
    donor_energy : pandas.DataFrame
        Output of :func:`utah_ejpi.energy_requirement.donor_level_energy`.
    variable : {"heating_kwh", "cooling_kwh"}
        Annual space heating (all fuels) or cooling electricity, in kWh.

    Returns
    -------
    pandas.DataFrame
        One row per group with the RECS ``mean``, ``se`` and ``n``, the three
        modeled means, ``ratio`` (corrected tract mean over the RECS mean),
        ``low`` and ``high`` (95 % interval of the RECS mean, with the t quantile
        of 59 degrees of freedom) and ``consistent`` (the corrected mean lies in
        that interval). The variable is written in ``variable``.

    Notes
    -----
    The RECS interval covers only the sampling error of the survey, not the
    error of the model that produced its end uses.

    Examples
    --------
    >>> compare_with_recs(recs, dwellings, donor_energy, "heating_kwh")
    ...     # doctest: +SKIP
    """
    reference = recs_means(recs, variable)
    use = variable.split("_")[0]
    native = dwellings[dwellings["occupied"]]
    cols = [c for c in native.columns if c.startswith(f"{use}_kwh_")]
    native_values = native[cols].sum(axis=1)
    native_groups = _modeled_groups(native, "tenure", "building_type", "heating_fuel")
    modeled = _weighted_means(
        native_groups, native_values, native["weight"], "resstock"
    )
    groups = _modeled_groups(donor_energy, "tenure", "building_type", "heating_fuel")
    for name, column in (
        ("tracts_uncorrected", f"{variable}_uncorrected"),
        ("tracts_corrected", variable),
    ):
        part = _weighted_means(
            groups, donor_energy[column], donor_energy["weight"], name
        )
        modeled = modeled.merge(part, on=["group_type", "group"], how="outer")
    out = reference.merge(modeled, on=["group_type", "group"], how="left")
    out["ratio"] = out["tracts_corrected"] / out["mean"]
    out["low"] = out["mean"] - T_975_59_DF * out["se"]
    out["high"] = out["mean"] + T_975_59_DF * out["se"]
    out["consistent"] = (out["tracts_corrected"] >= out["low"]) & (
        out["tracts_corrected"] <= out["high"]
    )
    out.insert(0, "variable", variable)
    return out


_KWH_PER_KBTU = 1.0 / 3.41214  # kWh in one thousand Btu


def _seds_gas_trillion_btu(text: str, year: int) -> float:
    """Natural gas of the residential table of the State Energy Data System.

    The table in trillion Btu has one row per year with the fuels in order: coal,
    natural gas, distillate fuel oil, ...; the table in physical units above it has
    no decimals in its rows and is skipped.
    """
    for line in text.splitlines():
        fields = line.split()
        if (
            len(fields) >= 12
            and fields[0] == str(year)
            and re.fullmatch(r"\d+\.\d", fields[2])
        ):
            return float(fields[2])
    raise ValueError(f"No row of {year} in trillion Btu in the table of the state.")


def read_eia_residential_totals(
    directory: str | os.PathLike, state: str, year: int
) -> dict[str, float]:
    """Read the residential natural gas and electricity sold in a state in a year.

    Uses the files of :func:`utah_ejpi.download.download_eia_state_totals`: the
    residential table of the State Energy Data System (natural gas in trillion Btu,
    which avoids a heat content) and the sales of electricity by state and sector.
    They are totals sold by the utilities for the whole state, so they check the
    level of the modeled energy and not its split by use or tract.

    Parameters
    ----------
    directory : path-like
        Folder with ``use_res_<ST>.pdf`` and ``sales_annual.xlsx``.
    state : str
        Two-letter postal code.
    year : int
        Calendar year; the sales workbook must include it.

    Returns
    -------
    dict
        ``natural_gas_kwh``, ``electricity_kwh`` and the values they come from,
        ``natural_gas_trillion_btu`` and ``electricity_mwh``.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    ValueError
        If the year or the state is not in the files.
    ImportError
        If ``pypdf`` or ``openpyxl`` (optional dependencies) are not installed.


    Examples
    --------
    >>> read_eia_residential_totals("data/raw/eia_state_totals_ut", "UT", 2018)
    ...     # doctest: +SKIP

    References
    ----------
    eia_2025_seds_consumption, eia_state_electricity_sales.
    """
    from pypdf import PdfReader

    directory = Path(directory)
    code = state.upper()
    pdf, xlsx = directory / f"use_res_{code}.pdf", directory / "sales_annual.xlsx"
    for path in (pdf, xlsx):
        if not path.exists():
            raise FileNotFoundError(f"EIA file not found: {path}")
    text = "\n".join(page.extract_text() for page in PdfReader(str(pdf)).pages)
    gas_tbtu = _seds_gas_trillion_btu(text, year)
    sales = pd.read_excel(xlsx, header=1)
    row = sales[
        (sales["State"] == code)
        & (sales["Year"] == year)
        & (sales["Industry Sector Category"] == "Total Electric Industry")
    ]
    if row.empty:
        raise ValueError(f"No sales of {code} in {year} in {xlsx.name}.")
    mwh = float(row["Residential"].iloc[0])
    return {
        "natural_gas_trillion_btu": gas_tbtu,
        "natural_gas_kwh": gas_tbtu * 1e9 * _KWH_PER_KBTU,
        "electricity_mwh": mwh,
        "electricity_kwh": mwh * 1000.0,
    }


def read_eia_monthly_residential(
    directory: str | os.PathLike, state: str, year: int
) -> pd.DataFrame:
    """Read the residential natural gas and electricity sold in a state by month.

    Uses the monthly files of :func:`utah_ejpi.download.download_eia_monthly`. The
    natural gas of the monthly series is in million cubic feet; it is taken to kWh
    with the heat content that the annual table of the State Energy Data System
    implies for the same year (annual energy over annual volume), so the twelve
    months add up to the annual total of :func:`read_eia_residential_totals`. It
    assumes that the heat content does not change within the year. The gas is the
    volume delivered to customers in each billing month, which runs about two weeks
    behind the calendar month.

    Parameters
    ----------
    directory : path-like
        Folder with ``n3010<st>2m.htm``, ``sales_revenue.xlsx``, ``use_res_<ST>.pdf``
        and ``sales_annual.xlsx``.
    state : str
        Two-letter postal code.
    year : int
        Calendar year; both monthly series must have its twelve months.

    Returns
    -------
    pandas.DataFrame
        Twelve rows (``month`` 1 to 12) with ``natural_gas_mmcf``,
        ``natural_gas_kwh``, ``electricity_mwh``, ``electricity_kwh``,
        ``electricity_customers`` and ``kwh_per_mmcf``.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    ValueError
        If the year or the state is not complete in the files.
    ImportError
        If ``pypdf`` or ``openpyxl`` (optional dependencies) are not installed.


    Examples
    --------
    >>> read_eia_monthly_residential("data/raw/eia_state_totals_ut", "UT", 2018)
    ...     # doctest: +SKIP

    References
    ----------
    eia_ng_residential_consumption_monthly, eia_861m_monthly_sales,
    eia_2025_seds_consumption.
    """
    directory = Path(directory)
    code = state.upper()
    page, workbook = (
        directory / f"n3010{code.lower()}2m.htm",
        (directory / "sales_revenue.xlsx"),
    )
    for path in (page, workbook):
        if not path.exists():
            raise FileNotFoundError(f"EIA file not found: {path}")
    text = re.sub(
        r"<[^>]+>|&nbsp;", " ", page.read_text(encoding="utf-8", errors="replace")
    )
    found = re.search(rf"(?<!\d){year}((?:\s+[\d,]+){{12}})", text)
    if found is None:
        raise ValueError(f"No complete year {year} in {page.name}.")
    mmcf = np.array([float(v.replace(",", "")) for v in found.group(1).split()])
    sales = pd.read_excel(
        workbook, sheet_name="Monthly-States", header=None, skiprows=3
    )
    sales = sales.iloc[:, :7]
    sales.columns = ["year", "month", "state", "status", "revenue", "mwh", "customers"]
    rows = sales[(sales["state"] == code) & (sales["year"] == year)].sort_values(
        "month"
    )
    if len(rows) != 12:
        raise ValueError(f"No complete year {year} of {code} in {workbook.name}.")
    annual = read_eia_residential_totals(directory, code, year)["natural_gas_kwh"]
    per_mmcf = annual / float(mmcf.sum())
    return pd.DataFrame(
        {
            "month": np.arange(1, 13),
            "natural_gas_mmcf": mmcf,
            "natural_gas_kwh": mmcf * per_mmcf,
            "electricity_mwh": rows["mwh"].to_numpy(dtype=float),
            "electricity_kwh": rows["mwh"].to_numpy(dtype=float) * 1000.0,
            "electricity_customers": rows["customers"].to_numpy(dtype=float),
            "kwh_per_mmcf": per_mmcf,
        }
    )


def recs_end_use_means(
    path: str | os.PathLike, state: str, groups: dict[str, Sequence[str]]
) -> pd.DataFrame:
    """Mean annual energy of groups of RECS end uses per household of a state.

    Parameters
    ----------
    path : path-like
        ``recs2020_public_v7.csv`` of the U.S. Energy Information Administration.
    state : str
        Two-letter postal code of the state.
    groups : dict
        Name of each group -> columns of the file that are added up (annual use in
        thousand Btu, for example ``("BTUNGWTH",)`` for natural gas water heating).

    Returns
    -------
    pandas.DataFrame
        One row per group with ``mean_kwh`` (per household of the state, those
        that do not use the fuel count as zero), ``se_kwh`` (jackknife error with
        the 60 replicate weights, as in :func:`recs_means`), ``share_with_use``
        (share of households with a positive value) and ``n_with_use`` (households
        of the sample with a positive value).

    Raises
    ------
    KeyError
        If a column is not in the file.

    Notes
    -----
    The end uses of the RECS are not metered: the codebook calls them "calibrated"
    usage, estimated from bills and adjusted to totals. In the file, the column
    ``BTUNGOTH`` is the sum of the end uses other than space and water heating, so
    it must not be added to its own parts.

    Examples
    --------
    >>> recs_end_use_means(
    ...     "recs2020_public_v7.csv", "UT", {"water": ("BTUNGWTH",)}
    ... )  # doctest: +SKIP

    References
    ----------
    U.S. Energy Information Administration (2023), 2020 RECS microdata guide
    (``eia_2023_recs2020``), section on the jackknife method.
    """
    needed = sorted({c for cols in groups.values() for c in cols})
    replicates = [f"NWEIGHT{i}" for i in range(1, RECS_REPLICATES + 1)]
    frame = pd.read_csv(path, usecols=["state_postal", "NWEIGHT", *replicates, *needed])
    frame = frame[frame["state_postal"] == state.upper()]
    rows = []
    for name, cols in groups.items():
        value = frame[list(cols)].sum(axis=1) * _KWH_PER_KBTU
        mean = float((value * frame["NWEIGHT"]).sum() / frame["NWEIGHT"].sum())
        reps = frame[replicates].mul(value, axis=0).sum() / frame[replicates].sum()
        se = float(
            np.sqrt(
                (RECS_REPLICATES - 1) / RECS_REPLICATES * ((reps - mean) ** 2).sum()
            )
        )
        rows.append(
            {
                "use": name,
                "mean_kwh": mean,
                "se_kwh": se,
                "share_with_use": float(
                    (frame["NWEIGHT"] * (value > 0)).sum() / frame["NWEIGHT"].sum()
                ),
                "n_with_use": int((value > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def read_eia_gas_customers(
    directory: str | os.PathLike, state: str, year: int
) -> float:
    """Read the residential natural gas customers of a state in a year.

    Parameters
    ----------
    directory : path-like
        Folder with ``na1501_s<st>_8a.htm`` (see
        :func:`utah_ejpi.download.download_eia_monthly`).
    state : str
        Two-letter postal code.
    year : int
        Calendar year, 1990 or later (the table lists the 1980s from 1987).

    Returns
    -------
    float
        Number of residential natural gas consumers (meters served) in the year.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If the year is not in the table.

    Examples
    --------
    >>> read_eia_gas_customers("data/raw/eia_state_totals_ut", "UT", 2018)
    ...     # doctest: +SKIP

    References
    ----------
    eia_ng_residential_consumers.
    """
    path = Path(directory) / f"na1501_s{state.lower()}_8a.htm"
    if not path.exists():
        raise FileNotFoundError(f"EIA file not found: {path}")
    text = re.sub(
        r"<[^>]+>|&nbsp;", " ", path.read_text(encoding="utf-8", errors="replace")
    )
    decade = year // 10 * 10
    found = re.search(rf"{decade}'s((?:\s+[\d,]+)+)", text)
    values = [] if found is None else found.group(1).split()
    if year < 1990 or len(values) <= year - decade:
        raise ValueError(f"No customers of {state.upper()} in {year} in {path.name}.")
    return float(values[year - decade].replace(",", ""))


def resstock_end_use_means(
    path: str | os.PathLike, groups: dict[str, Sequence[str]]
) -> tuple[pd.Series, float]:
    """Mean annual energy per occupied dwelling of groups of ResStock end uses.

    Parameters
    ----------
    path : path-like
        Annual results of a state (``<ST>_upgrade0.parquet`` of the ResStock
        release, one row per modeled dwelling).
    groups : dict
        Name of each group -> columns of the file (kWh per year, for example
        ``"out.natural_gas.hot_water.energy_consumption..kwh"``) that are added up.

    Returns
    -------
    tuple
        ``(means, households)``: kWh per occupied dwelling and year of each group
        (dwellings that do not use the fuel count as zero), weighted with the
        sample weight of each modeled dwelling, and the number of occupied
        dwellings that the weights represent.

    Raises
    ------
    KeyError
        If a column is not in the file.

    Examples
    --------
    >>> resstock_end_use_means(
    ...     "UT_upgrade0.parquet",
    ...     {"water": ("out.natural_gas.hot_water.energy_consumption..kwh",)},
    ... )  # doctest: +SKIP
    """
    needed = sorted({c for cols in groups.values() for c in cols})
    frame = pd.read_parquet(path, columns=["weight", "in.vacancy_status", *needed])
    frame = frame[frame["in.vacancy_status"] == "Occupied"]
    weight = frame["weight"]
    means = {
        name: float((frame[list(cols)].sum(axis=1) * weight).sum() / weight.sum())
        for name, cols in groups.items()
    }
    return pd.Series(means), float(weight.sum())


def base_load_heating_factor(
    measured: Sequence[float],
    modeled_heating: Sequence[float],
    modeled_other: Sequence[float],
    summer_months: Sequence[int] = (6, 7, 8),
) -> dict[str, float]:
    """Level of the gas heating implied by the gas that is used without heating.

    In the months without heating the gas sold is the gas of the other uses (water
    heating, cooking, drying, pool and spa heaters). The factor that takes the
    modeled other uses to the gas sold in those months is applied to the whole year
    (the seasonal shape of those uses is the modeled one), and the heating is what
    the annual total leaves. It has two numbers fitted (the factor of the other uses
    on the summer months and the factor of the heating on the year) and uses the
    modeled shape of the other uses, so it is a bound of the heating level and not a
    calibration of the model: the months not used in the fit are the test.

    Parameters
    ----------
    measured, modeled_heating, modeled_other : sequence of float
        Twelve monthly values (January to December) in the same unit: the gas sold
        in the state, the modeled gas for heating and the rest of the modeled gas.
    summer_months : sequence of int
        Months (1 to 12) in which the heating is taken as the small modeled value.

    Returns
    -------
    dict
        ``other_uses_factor`` (factor of the modeled other uses),
        ``heating_factor`` (factor of the modeled heating) and
        ``out_of_sample_error`` (relative error of the modeled total, after both
        factors, in the months that were not used for ``other_uses_factor``).

    Raises
    ------
    ValueError
        If a series does not have twelve values or if the heating factor is not
        positive.

    Examples
    --------
    >>> heating = [10.0, 8, 5, 2, 0, 0, 0, 0, 0, 2, 5, 10]
    >>> other = [1.0] * 12
    >>> measured = [h + 2 * o for h, o in zip(heating, other)]
    >>> out = base_load_heating_factor(measured, heating, other)
    >>> round(out["other_uses_factor"], 3), round(out["heating_factor"], 3)
    (2.0, 1.0)
    """
    measured, heat, other = (
        np.asarray(x, dtype=float) for x in (measured, modeled_heating, modeled_other)
    )
    if not (len(measured) == len(heat) == len(other) == 12):
        raise ValueError("Each series needs the twelve months.")
    idx = np.array(summer_months) - 1
    other_factor = (measured[idx].sum() - heat[idx].sum()) / other[idx].sum()
    heating_factor = (measured.sum() - other_factor * other.sum()) / heat.sum()
    if heating_factor <= 0:
        raise ValueError("The gas of the other uses leaves no gas for heating.")
    rest = np.setdiff1d(np.arange(12), idx)
    predicted = heating_factor * heat + other_factor * other
    return {
        "other_uses_factor": float(other_factor),
        "heating_factor": float(heating_factor),
        "out_of_sample_error": float(
            predicted[rest].sum() / measured[rest].sum() - 1.0
        ),
    }


def measured_level_factors(
    measured: dict[str, float],
    modeled: dict[str, float],
    households_measured: float,
    allocation: str = "use",
) -> dict[str, float]:
    """Factors that take the modeled heating and cooling to the measured totals.

    The totals sold include every use of the fuel, so the factor of a use depends on
    where the difference between the modeled and the measured total is assumed to
    be. With ``allocation="use"`` all of it is in the use (the widest range that
    the data allow: if the rest of the fuel is right, the use carries the whole
    difference); with ``"proportional"`` every use of the fuel is off by the same
    factor.

    Parameters
    ----------
    measured : dict
        ``natural_gas_kwh`` and ``electricity_kwh`` sold to the households of the
        state in the year (:func:`read_eia_residential_totals`).
    modeled : dict
        Mean kWh per dwelling and year (:func:`utah_ejpi.hourly.state_annual_means`):
        ``natural_gas``, ``natural_gas_heating``, ``electricity`` and
        ``electricity_cooling``.
    households_measured : float
        Households of the state in the year of the measured totals; the totals are
        divided by them to compare with the means per dwelling.
    allocation : {"use", "proportional"}
        Where the difference is assumed to be.

    Returns
    -------
    dict
        ``heating`` (factor of the heating with natural gas) and ``cooling`` (factor
        of the electric cooling); the factor of the other fuels of heating is one.

    Raises
    ------
    ValueError
        If the allocation is unknown or a factor is not positive.

    Examples
    --------
    >>> measured = {"natural_gas_kwh": 120.0, "electricity_kwh": 90.0}
    >>> modeled = {"natural_gas": 100.0, "natural_gas_heating": 80.0,
    ...            "electricity": 100.0, "electricity_cooling": 40.0}
    >>> measured_level_factors(measured, modeled, 1.0)
    {'heating': 1.25, 'cooling': 0.75}
    >>> measured_level_factors(measured, modeled, 1.0, "proportional")
    {'heating': 1.2, 'cooling': 0.9}
    """
    if allocation not in ("use", "proportional"):
        raise ValueError("allocation must be 'use' or 'proportional'.")
    gas = measured["natural_gas_kwh"] / households_measured
    electricity = measured["electricity_kwh"] / households_measured
    heat, cool = modeled["natural_gas_heating"], modeled["electricity_cooling"]
    if allocation == "use":
        heating = (gas - (modeled["natural_gas"] - heat)) / heat
        cooling = (electricity - (modeled["electricity"] - cool)) / cool
    else:
        heating = gas / modeled["natural_gas"]
        cooling = electricity / modeled["electricity"]
    if heating <= 0 or cooling <= 0:
        raise ValueError("The measured totals leave a non-positive factor.")
    return {"heating": float(heating), "cooling": float(cooling)}


def read_lead_tract_means(zip_path: str | os.PathLike, member: str) -> pd.DataFrame:
    """Read the mean annual energy expenditure by tract from the LEAD data.

    Parameters
    ----------
    zip_path : path-like
        Zip file of the LEAD tool data of a state (U.S. Department of Energy).
    member : str
        File of the zip with the tract tables by income; every tract appears
        split in rows by income bracket, tenure, year built, building type and
        heating fuel.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``households`` and the mean annual household expenditure in
        dollars on electricity (``electricity_usd``), gas (``gas_usd``) and other
        fuels (``other_fuel_usd``). The mean of a tract is the sum of
        ``<fuel>*UNITS`` over the rows divided by the sum of ``<fuel> UNITS``.

    Notes
    -----
    LEAD is a model of the spending reported to the Census survey, calibrated to
    sales of the utilities (Ma et al. 2024, ``doe_2024_lead_methodology``); the
    expenditure covers every use of the dwelling, not only heating and cooling.

    Examples
    --------
    >>> read_lead_tract_means("UT-2022-LEAD-data.zip",
    ...     "UT AMI Census Tracts 2022.csv")  # doctest: +SKIP
    """
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as fh:
        table = pd.read_csv(fh, dtype={"FIP": str})
    fuels = {"ELEP": "electricity_usd", "GASP": "gas_usd", "FULP": "other_fuel_usd"}
    cols = ["FIP", "UNITS"]
    for key in fuels:
        cols += [f"{key}*UNITS", f"{key} UNITS"]
    sums = table[cols].groupby("FIP").sum()
    out = pd.DataFrame({"households": sums["UNITS"]})
    for key, name in fuels.items():
        out[name] = sums[f"{key}*UNITS"] / sums[f"{key} UNITS"].where(
            sums[f"{key} UNITS"] > 0
        )
    out.index.name = "GEOID"
    return out.reset_index()


def lead_convergence(tract_energy: pd.DataFrame, lead: pd.DataFrame) -> pd.DataFrame:
    """Correlate the modeled consumption of the tracts with the LEAD expenditure.

    Parameters
    ----------
    tract_energy : pandas.DataFrame
        Output of :func:`utah_ejpi.energy_requirement.build_tract_type_energy`
        with the consumption by fuel.
    lead : pandas.DataFrame
        Output of :func:`read_lead_tract_means`.

    Returns
    -------
    pandas.DataFrame
        For each pair of modeled consumption and LEAD expenditure: ``modeled``,
        ``lead``, ``spearman`` (rank correlation among tracts) and ``tracts``.

    Notes
    -----
    The pairs are heating with natural gas against gas expenditure, electricity
    for heating and cooling against electricity expenditure, and heating with
    propane and fuel oil against other-fuel expenditure. The rank correlation
    says whether the tracts are ordered alike by two independent models; it says
    nothing about the level.

    Examples
    --------
    >>> lead_convergence(tract_energy, lead)  # doctest: +SKIP
    """
    w = tract_energy["dwellings"]
    frame = pd.DataFrame({"GEOID": tract_energy["GEOID"], "w": w})
    modeled = {
        "heating_kwh_natural_gas": tract_energy["heating_kwh_natural_gas"],
        "electricity_kwh": tract_energy["heating_kwh_electricity"]
        + tract_energy["cooling_kwh_electricity"],
        "propane_fuel_oil_kwh": tract_energy["heating_kwh_propane"]
        + tract_energy["heating_kwh_fuel_oil"],
    }
    for name, values in modeled.items():
        frame[name] = values * w
    sums = frame.groupby("GEOID").sum()
    sums = sums[sums["w"] > 0]
    means = sums[list(modeled)].div(sums["w"], axis=0).reset_index()
    joined = means.merge(lead, on="GEOID", how="inner")
    pairs = [
        ("heating_kwh_natural_gas", "gas_usd"),
        ("electricity_kwh", "electricity_usd"),
        ("propane_fuel_oil_kwh", "other_fuel_usd"),
    ]
    rows = []
    for mod, ref in pairs:
        both = joined[[mod, ref]].dropna()
        rows.append((mod, ref, both[mod].corr(both[ref], method="spearman"), len(both)))
    return pd.DataFrame(rows, columns=["modeled", "lead", "spearman", "tracts"])


# ---------------------------------------------------------------------------
# Household incomes: ResStock against the Census microdata
# ---------------------------------------------------------------------------

_PUMS_COLUMNS = (
    "SERIALNO",
    "PUMA",
    "TYPE",
    "WGTP",
    "NP",
    "TEN",
    "BLD",
    "YBL",
    "BDSP",
    "HFL",
    "ELEFP",
    "ELEP",
    "GASFP",
    "GASP",
    "FULFP",
    "FULP",
    "HINCP",
    "ADJINC",
    "ADJHSG",
)


def weighted_quantile(
    values: np.ndarray | pd.Series,
    weights: np.ndarray | pd.Series,
    probs: Sequence[float] | float,
) -> np.ndarray | float:
    """Quantiles of a weighted sample, interpolating the cumulative share of weight.

    The cumulative share of weight is computed at each observation in increasing
    order and the quantile is read from it by linear interpolation.

    Parameters
    ----------
    values : array-like
        Observations.
    weights : array-like
        Non-negative weights, one per observation.
    probs : float or sequence of float
        Probabilities between 0 and 1.

    Returns
    -------
    float or numpy.ndarray
        The quantiles, in the order of ``probs``.

    Examples
    --------
    >>> float(weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 0.5))
    1.5
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(x)
    cum = np.cumsum(w[order]) / w.sum()
    return np.interp(probs, cum, x[order])


_PUMS_BUILDING_GROUPS = {
    1: "mobile",
    2: "detached",
    3: "attached",
    4: "small_multi",
    5: "small_multi",
    6: "mid_multi",
    7: "mid_multi",
    8: "large_multi",
    9: "large_multi",
}
INCOME_2019_TO_2018 = 1.0181179

_RESSTOCK_BUILDING_GROUPS = {
    "Mobile Home": "mobile",
    "Single-Family Detached": "detached",
    "Single-Family Attached": "attached",
    "2 Unit": "small_multi",
    "3 or 4 Unit": "small_multi",
    "5 to 9 Unit": "mid_multi",
    "10 to 19 Unit": "mid_multi",
    "20 to 49 Unit": "large_multi",
    "50 or more Unit": "large_multi",
}


#: Names that the survey changed after 2018: type of housing record and year built.
_PUMS_RENAMED = {"TYPEHUGQ": "TYPE", "YRBLT": "YBL"}


def read_pums_households(
    path: str | os.PathLike, replicate_weights: bool = False
) -> pd.DataFrame:
    r"""Read the occupied housing units of a PUMS housing file with their incomes.

    The household income (``HINCP``) is brought to the dollars of the last year of
    the file with the factor of each record (``ADJINC``), and the costs of
    electricity (monthly), gas (monthly) and other fuels (yearly) with the housing
    factor (``ADJHSG``), both with six implied decimals (data dictionary of the
    survey). A cost is missing when the household does not pay it separately:
    it is included in the rent or the condominium fee, or the gas is included in
    the electricity payment (flags ``ELEFP``, ``GASFP``, ``FULFP``). The annual
    cost of a household is observed only when none of its costs is in that case;
    a fuel that is not used or not charged counts as zero.

    Parameters
    ----------
    path : path-like
        ``psam_h<state FIPS>.csv`` of the American Community Survey public use
        microdata sample.
    replicate_weights : bool
        Also return the 80 replicate weights (``rw1`` to ``rw80``) that give the
        sampling error with the successive difference replication method.

    Returns
    -------
    pandas.DataFrame
        One row per occupied housing unit with columns ``puma`` (five characters,
        2010 geography for the 2018 files), ``weight``, ``persons``, ``tenure``,
        ``building``, ``year_built``, ``bedrooms``, ``heating_fuel`` (survey
        codes), ``tenure_group`` (``owner`` or ``renter``; occupied without rent
        counts as renter), ``building_group`` (``mobile``, ``detached``,
        ``attached``, ``small_multi`` of 2 to 4 units, ``mid_multi`` of 5 to 19
        and ``large_multi`` of 20 or more; missing for boats and vehicles),
        ``income``, ``electricity_month``, ``gas_month`` and ``other_fuel_year``
        (dollars, missing when not paid separately), ``cost_observed`` (bool) and
        ``annual_cost`` (dollars: 12 months of electricity and gas plus the
        other fuels; missing unless ``cost_observed``).

    Raises
    ------
    ValueError
        If a column of the survey is missing from the file.

    References
    ----------
    U.S. Census Bureau, 2014-2018 ACS PUMS data dictionary
    (``census_2020_pums_dictionary``). The files of later years name the type of
    record ``TYPEHUGQ`` and the year built ``YRBLT``; both are read as ``TYPE`` and
    ``YBL`` (the codes of the year built differ between files).

    Examples
    --------
    >>> import io
    >>> text = (
    ...     "SERIALNO,PUMA,TYPE,WGTP,NP,TEN,BLD,YBL,BDSP,HFL,ELEFP,ELEP,GASFP,GASP,"
    ...     "FULFP,FULP,HINCP,ADJINC,ADJHSG\n"
    ...     "1,03001,1,20,2,1,2,5,3,1,3,100,4,50,3,,60000,1013097,1000000\n"
    ... )
    >>> out = read_pums_households(io.StringIO(text))
    >>> out["income"].round().tolist(), out["annual_cost"].tolist()
    ([60786.0], [1800.0])
    """
    raw = pd.read_csv(path, dtype={"PUMA": str, "SERIALNO": str}, low_memory=False)
    raw = raw.rename(
        columns={
            old: new
            for old, new in _PUMS_RENAMED.items()
            if old in raw.columns and new not in raw.columns
        }
    )
    wanted = list(_PUMS_COLUMNS)
    replicates = [f"WGTP{i}" for i in range(1, 81)]
    if replicate_weights:
        wanted += replicates
    missing = set(wanted) - set(raw.columns)
    if missing:
        raise ValueError(f"Columns missing from the microdata file: {sorted(missing)}")
    raw = raw[(raw["TYPE"] == 1) & raw["HINCP"].notna()]
    housing = raw["ADJHSG"] / 1e6
    electricity = raw["ELEP"].where(raw["ELEFP"] == 3) * housing
    gas = raw["GASP"].where(raw["GASFP"] == 4) * housing
    other = raw["FULP"].where(raw["FULFP"] == 3) * housing
    observed = (
        raw["ELEFP"].isin([2, 3])
        & raw["GASFP"].isin([3, 4])
        & raw["FULFP"].isin([2, 3])
    )
    annual = 12 * electricity.fillna(0.0) + 12 * gas.fillna(0.0) + other.fillna(0.0)
    out = pd.DataFrame(
        {
            "puma": raw["PUMA"].str.zfill(5),
            "weight": raw["WGTP"].astype(float),
            "persons": raw["NP"],
            "tenure": raw["TEN"],
            "building": raw["BLD"],
            "year_built": raw["YBL"],
            "bedrooms": raw["BDSP"],
            "heating_fuel": raw["HFL"],
            "tenure_group": np.where(raw["TEN"].isin([1, 2]), "owner", "renter"),
            "building_group": raw["BLD"].map(_PUMS_BUILDING_GROUPS),
            "income": raw["HINCP"] * raw["ADJINC"] / 1e6,
            "electricity_month": electricity,
            "gas_month": gas,
            "other_fuel_year": other,
            "cost_observed": observed,
            "annual_cost": annual.where(observed),
        }
    )
    if replicate_weights:
        for i, name in enumerate(replicates, start=1):
            out[f"rw{i}"] = raw[name].astype(float)
    return out.reset_index(drop=True)


def resstock_household_incomes(
    path: str | os.PathLike, dollar_factor: float = INCOME_2019_TO_2018
) -> pd.DataFrame:
    """Read the occupied dwellings of ResStock with the income of each.

    The income of a dwelling is ``in.representative_income``: the weighted median of
    the incomes of the 2015-2019 survey households in its cell, in 2019 dollars, with
    zero and negative values set to 1 (technical reference guide, sections 4.11.1
    and 4.11.2). Incomes above 1 are divided by ``dollar_factor`` to give 2018
    dollars; the value 1 that marks a household without positive income is kept.
    The last five characters of ``in.puma`` are the code of the 2010 zone of
    microdata.

    Parameters
    ----------
    path : path-like
        ``<state>_upgrade0.parquet`` of the annual results of ResStock.
    dollar_factor : float
        Divisor from 2019 to 2018 dollars. The default is the second factor of the
        2018 income adjustment in the data dictionary of the 2015-2019 survey
        (``census_2020_pums_dictionary``). Use 1 to keep 2019 dollars.

    Returns
    -------
    pandas.DataFrame
        Columns ``building_id``, ``puma``, ``weight``, ``income``, ``occupants``
        (``10+`` is 10), ``tenure_group`` and ``building_group`` (same classes as
        :func:`read_pums_households`) for the occupied dwellings.

    Examples
    --------
    >>> resstock_household_incomes("UT_upgrade0.parquet")  # doctest: +SKIP
    """
    raw = pd.read_parquet(
        path,
        columns=[
            "bldg_id",
            "in.puma",
            "in.representative_income",
            "weight",
            "in.vacancy_status",
            "in.tenure",
            "in.geometry_building_type_acs",
            "in.occupants",
        ],
    )
    raw = raw[raw["in.vacancy_status"] == "Occupied"]
    income = raw["in.representative_income"].astype(float)
    income = income.where(income <= 1.0, income / dollar_factor)
    return pd.DataFrame(
        {
            "building_id": raw["bldg_id"],
            "puma": raw["in.puma"].str[-5:],
            "weight": raw["weight"].astype(float),
            "income": income,
            "occupants": raw["in.occupants"]
            .str.replace("+", "", regex=False)
            .astype(int),
            "tenure_group": raw["in.tenure"].str.lower(),
            "building_group": raw["in.geometry_building_type_acs"].map(
                _RESSTOCK_BUILDING_GROUPS
            ),
        }
    ).reset_index(drop=True)


def income_summary(
    table: pd.DataFrame,
    by: str = "puma",
    probs: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
    thresholds: Sequence[float] = (15000.0, 25000.0),
) -> pd.DataFrame:
    """Summarise the weighted distribution of household income by group.

    Parameters
    ----------
    table : pandas.DataFrame
        Columns ``income``, ``weight`` and the grouping column.
    by : str
        Grouping column.
    probs : sequence of float
        Probabilities of the quantiles.
    thresholds : sequence of float
        Income limits (dollars) of the shares below them.

    Returns
    -------
    pandas.DataFrame
        One row per group: ``sample`` (records), ``households`` (sum of weights),
        ``mean``, ``q<percent>`` for each probability, ``below_<limit>`` and
        ``nonpositive`` (percent of households with an income of 1 dollar or
        less, the value that ResStock gives to zero and negative incomes).

    Examples
    --------
    >>> t = pd.DataFrame(
    ...     {"puma": ["a"] * 3, "income": [0.0, 20000.0, 90000.0], "weight": [1.0] * 3}
    ... )
    >>> float(income_summary(t, thresholds=(25000.0,)).loc[0, "below_25000"])
    66.7
    """
    rows = []
    for key, g in table.groupby(by):
        w = g["weight"].to_numpy()
        x = g["income"].to_numpy()
        row = {
            by: key,
            "sample": len(g),
            "households": float(w.sum()),
            "mean": float(np.average(x, weights=w)),
        }
        for p, q in zip(probs, weighted_quantile(x, w, probs), strict=True):
            row[f"q{round(100 * p)}"] = float(q)
        for t in thresholds:
            row[f"below_{round(t)}"] = round(100 * w[x < t].sum() / w.sum(), 1)
        row["nonpositive"] = round(100 * w[x <= 1.0].sum() / w.sum(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_income_summaries(
    modeled: pd.DataFrame, observed: pd.DataFrame, by: str = "puma"
) -> pd.DataFrame:
    """Put two income summaries side by side with their ratios.

    Parameters
    ----------
    modeled, observed : pandas.DataFrame
        Output of :func:`income_summary`.
    by : str
        Grouping column.

    Returns
    -------
    pandas.DataFrame
        The groups present in both, with every column of each summary suffixed
        ``_modeled`` and ``_observed`` and the ratio of the means and medians
        (``mean_ratio``, ``q50_ratio``).

    Examples
    --------
    >>> a = pd.DataFrame({"puma": ["a"], "mean": [110.0], "q50": [100.0]})
    >>> b = pd.DataFrame({"puma": ["a"], "mean": [100.0], "q50": [80.0]})
    >>> compare_income_summaries(a, b)[["mean_ratio", "q50_ratio"]].round(2).values
    array([[1.1 , 1.25]])
    """
    out = modeled.merge(observed, on=by, suffixes=("_modeled", "_observed"))
    out["mean_ratio"] = out["mean_modeled"] / out["mean_observed"]
    out["q50_ratio"] = out["q50_modeled"] / out["q50_observed"]
    return out


def replicate_ratio(
    table: pd.DataFrame,
    group: str | Sequence[str],
    numerator: str,
    denominator: str | None = None,
    weight: str = "weight",
    replicate_prefix: str = "rw",
    factor: float = 4.0 / 80.0,
) -> pd.DataFrame:
    """Weighted ratio by group with its standard error from replicate weights.

    The estimate is the sum of ``weight * numerator`` over the sum of
    ``weight * denominator`` in each group (a mean, or a share when the numerator
    is 0 or 1). The standard error follows the successive difference replication
    of the American Community Survey: ``sqrt(factor * sum((x_r - x)^2))`` over the
    replicate estimates ``x_r`` (80 replicate weights, factor 4/80).

    Parameters
    ----------
    table : pandas.DataFrame
        One row per household with the weight, the replicate weights
        (``<prefix>1``, ``<prefix>2``, ...) and the columns used.
    group : str or sequence of str
        Grouping columns.
    numerator, denominator : str
        Columns; a missing denominator is one for every row. Rows with a missing
        numerator or denominator are left out.
    weight : str
        Weight column.
    replicate_prefix : str
        Prefix of the replicate weight columns.
    factor : float
        Variance factor of the replicates.

    Returns
    -------
    pandas.DataFrame
        The group columns, ``estimate``, ``se`` and ``sample`` (records).

    References
    ----------
    U.S. Census Bureau, 2014-2018 ACS PUMS README, section VIII.B
    (``census_2020_pums_dictionary``).

    Examples
    --------
    >>> t = pd.DataFrame({"g": ["a"] * 4, "x": [1.0, 2.0, 3.0, 4.0], "weight": 1.0})
    >>> for i in range(1, 5):
    ...     t[f"rw{i}"] = 1.0
    >>> float(replicate_ratio(t, "g", "x", factor=0.25).loc[0, "estimate"])
    2.5
    """
    keys = [group] if isinstance(group, str) else list(group)
    reps = [
        c
        for c in table.columns
        if c.startswith(replicate_prefix) and c[len(replicate_prefix) :].isdigit()
    ]
    num = table[numerator].astype(float)
    den = (
        table[denominator].astype(float)
        if denominator
        else pd.Series(1.0, index=table.index)
    )
    keep = num.notna() & den.notna()
    t = table.loc[keep]
    num, den = num[keep], den[keep]
    labels = [t[k] for k in keys]
    top_full = (t[weight] * num).groupby(labels).sum()
    bottom_full = (t[weight] * den).groupby(labels).sum()
    est = top_full / bottom_full
    top = t[reps].mul(num, axis=0).groupby(labels).sum()
    bottom = t[reps].mul(den, axis=0).groupby(labels).sum()
    spread = ((top / bottom).sub(est, axis=0) ** 2).sum(axis=1)
    out = pd.DataFrame(
        {
            "estimate": est,
            "se": np.sqrt(factor * spread),
            "sample": t.groupby(labels).size(),
        }
    )
    return out.reset_index()


def bootstrap_ratio(
    table: pd.DataFrame,
    group: str,
    unit: str,
    numerator: str,
    denominator: str,
    draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Weighted ratio by group with its standard error from resampling the units.

    Each row is already weighted: the estimate of a group is the sum of its
    numerators over the sum of its denominators. A draw resamples the sampled
    units (for example the ResStock buildings) with replacement, keeping every row
    of a unit together, and the standard error is the standard deviation of the
    estimate over the draws.

    Parameters
    ----------
    table : pandas.DataFrame
        Weighted numerators and denominators, with the group and the sampled unit.
    group, unit : str
        Group and unit columns.
    numerator, denominator : str
        Columns with the weighted numerator and denominator.
    draws : int
        Number of resamples.
    seed : int
        Seed of the random generator.

    Returns
    -------
    pandas.DataFrame
        ``group``, ``estimate`` and ``se``.

    Examples
    --------
    >>> t = pd.DataFrame(
    ...     {"g": ["a"] * 4, "u": [1, 2, 3, 4], "n": [1.0, 0.0, 1.0, 0.0], "d": 1.0}
    ... )
    >>> float(bootstrap_ratio(t, "g", "u", "n", "d", draws=50).loc[0, "estimate"])
    0.5
    """
    units = pd.Index(table[unit].unique())
    groups = pd.Index(sorted(table[group].unique()))
    idx_u = units.get_indexer(table[unit])
    idx_g = groups.get_indexer(table[group])
    num = np.zeros((len(groups), len(units)))
    den = np.zeros_like(num)
    np.add.at(num, (idx_g, idx_u), table[numerator].to_numpy(float))
    np.add.at(den, (idx_g, idx_u), table[denominator].to_numpy(float))
    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(
        len(units), np.full(len(units), 1.0 / len(units)), size=draws
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (multiplicity @ num.T) / (multiplicity @ den.T)
        est = num.sum(axis=1) / den.sum(axis=1)
    return pd.DataFrame(
        {group: groups, "estimate": est, "se": np.nanstd(reps, axis=0, ddof=1)}
    )


def log_cost_difference(
    data: pd.DataFrame,
    outcome: str,
    group: str,
    reference: str,
    covariates: list[str],
    weight: str,
    replicate_weights: list[str],
) -> pd.DataFrame:
    """Difference of an outcome between groups, with covariates, in percent.

    Weighted least squares of the logarithm of the outcome on the group dummies and
    the covariates. The standard error uses the replicate weights of the survey
    (delete-one jackknife with the factor ``(R - 1) / R`` of ``R`` replicates, as the
    Residential Energy Consumption Survey prescribes).

    Parameters
    ----------
    data : pandas.DataFrame
        One row per household, with no missing value in the used columns.
    outcome : str
        Column with a positive outcome (for example the yearly energy cost).
    group : str
        Column with the group of each household.
    reference : str
        Group that the others are compared with.
    covariates : list of str
        Numeric columns that enter the regression (take their logarithm before if
        needed).
    weight : str
        Column with the weight of the household.
    replicate_weights : list of str
        Columns with the replicate weights.

    Returns
    -------
    pandas.DataFrame
        One row per group other than the reference: ``group``, ``households``
        (unweighted), ``difference_pct`` (percent difference against the reference)
        and ``se_log`` (standard error of the coefficient of the logarithm).

    Raises
    ------
    ValueError
        If the reference is not among the groups or the outcome is not positive.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> n = 400
    >>> df = pd.DataFrame({
    ...     "g": rng.choice(["a", "b"], n), "x": rng.normal(size=n), "w": np.ones(n)})
    >>> df["y"] = np.exp(1.0 + 0.1 * df["x"] + np.where(df["g"] == "b", 0.2, 0.0))
    >>> reps = []
    >>> for i in range(10):
    ...     df[f"r{i}"] = np.where(np.arange(n) % 10 == i, 0.0, 1.0)
    ...     reps.append(f"r{i}")
    >>> out = log_cost_difference(df, "y", "g", "a", ["x"], "w", reps)
    >>> round(float(out["difference_pct"].iloc[0]), 1)
    22.1
    """
    if reference not in set(data[group]):
        raise ValueError(f"reference {reference!r} is not among the groups")
    if (data[outcome] <= 0.0).any():
        raise ValueError("the outcome must be positive")
    others = sorted(set(data[group]) - {reference})
    design = pd.DataFrame({"constant": 1.0}, index=data.index)
    for name in others:
        design[name] = (data[group] == name).astype(float)
    for name in covariates:
        design[name] = data[name].astype(float)
    y = np.log(data[outcome].to_numpy(float))

    def fit(w: pd.Series) -> np.ndarray:
        root = np.sqrt(w.to_numpy(float))[:, None]
        return np.linalg.lstsq(design.to_numpy() * root, y * root[:, 0], rcond=None)[0]

    beta = fit(data[weight])
    reps = np.array([fit(data[r]) for r in replicate_weights])
    n = len(replicate_weights)
    se = np.sqrt((n - 1) / n * ((reps - beta) ** 2).sum(axis=0))
    rows = []
    for name in others:
        k = list(design.columns).index(name)
        rows.append(
            {
                group: name,
                "households": int((data[group] == name).sum()),
                "difference_pct": 100.0 * (np.exp(beta[k]) - 1.0),
                "se_log": float(se[k]),
            }
        )
    return pd.DataFrame(rows)
