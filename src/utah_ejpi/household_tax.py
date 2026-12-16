"""Income tax of the household that limits the use of the credits for the equipment.

The federal credits for solar panels, heat pumps and insulation, and the credit of
the state of Utah for solar panels, are not refundable: they lower the tax that the
household owes in the year and nothing more. A household with little tax cannot use
a credit that its income level would give it on paper.

The module estimates the tax that each household of the public microdata of the
American Community Survey (one record per person, with income by source) owes before
the credits, and the part of it that is free for the credits for the equipment:

* The tax unit is the reference person, the spouse (joint return) and the
  dependents (children, grandchildren, siblings and foster children of 18 years or
  less, or of 23 years or less if they attend school). Other adults of the household
  are not part of the unit and their income is not added to it.
* The adjusted gross income adds wages, self-employment, interest and other property
  income, retirement income and the taxable part of the social security benefits.
  Public assistance, supplemental security income and the residual category of other
  incomes are left out (they are mostly not taxable).
* The federal tax applies the standard deduction (plus the one for the aged) and the
  brackets of the year, and the child tax credit and the credit for other dependents
  are taken out of it first, as the tax form does. What is left is the tax that a
  credit for the equipment can lower.
* The tax of Utah is the flat rate on the adjusted gross income less the taxpayer
  credit (6 percent of the standard deduction and the personal exemptions of the
  dependents, reduced 1.3 percent of the income above a limit).

Each dwelling of the housing stock receives the tax of the real households with a
similar income and size, and the credit that it can use is the average of the
smaller of the credit and each tax. The rules and amounts are in the tables
``tax_parameters`` and ``tax_brackets`` that ship with the package.

The estimate leaves out the itemized deductions, the earned income credit and the
other credits, and it takes the reference person as the owner of the dwelling. The
parameters of Utah are stored for 2018 and 2023 only, the years in which a credit
for the equipment exists.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "carry_forward_value",
    "household_tax_pool",
    "income_tax",
    "match_households",
    "read_tax_table",
    "social_security_taxable",
    "tax_units",
    "usable_credit",
]

# Relationship codes of the person records (2014-2018 files use RELP, later files
# RELSHIPP), from the data dictionaries of the survey.
_ROLES = {
    "RELP": {
        "reference": (0,),
        "spouse": (1,),
        "kin": (2, 3, 4, 5, 7, 14),
    },
    "RELSHIPP": {
        "reference": (20,),
        "spouse": (21, 23),
        "kin": (25, 26, 27, 28, 30, 35),
    },
}
_INCOME_COLUMNS = ("WAGP", "SEMP", "INTP", "RETP", "SSP")
_STATUSES = ("joint", "hoh", "single")


def read_tax_table(name: str) -> pd.DataFrame:
    """Read one of the tables of tax rules that ship with the package.

    Parameters
    ----------
    name : {"tax_parameters", "tax_brackets"}
        Table of amounts and rules, or table of the brackets of the federal rate.

    Returns
    -------
    pandas.DataFrame
        The table, with its source and link columns.

    Raises
    ------
    ValueError
        If the name is not one of the two.

    Examples
    --------
    >>> read_tax_table("tax_brackets").columns[:4].tolist()
    ['year', 'status', 'lower_bound_usd', 'rate']
    """
    if name not in ("tax_parameters", "tax_brackets"):
        raise ValueError("name must be 'tax_parameters' or 'tax_brackets'.")
    return pd.read_csv(Path(__file__).parent / "data" / f"{name}.csv")


def _parameter(
    table: pd.DataFrame, year: int, jurisdiction: str, parameter: str, status: str = ""
) -> float:
    rows = table[
        (table["year"] == year)
        & (table["jurisdiction"] == jurisdiction)
        & (table["parameter"] == parameter)
        & (table["status"].fillna("") == status)
    ]
    if rows.empty:
        raise ValueError(
            f"No value of {jurisdiction} {parameter} {status} for {year} in the table."
        )
    return float(rows["value"].iloc[0])


def income_tax(
    taxable_income: np.ndarray, status: np.ndarray, year: int, brackets: pd.DataFrame
) -> np.ndarray:
    """Federal tax before credits by the brackets of the year.

    Parameters
    ----------
    taxable_income : numpy.ndarray
        Income after the deductions, in dollars.
    status : numpy.ndarray
        Filing status of each unit: ``"joint"``, ``"hoh"`` (head of household) or
        ``"single"``.
    year : int
        Year of the brackets.
    brackets : pandas.DataFrame
        Table ``tax_brackets``.

    Returns
    -------
    numpy.ndarray
        Tax in dollars (zero when the income is not positive).

    Raises
    ------
    ValueError
        If the year has no brackets.

    Examples
    --------
    >>> b = read_tax_table("tax_brackets")
    >>> income_tax(np.array([100000.0]), np.array(["joint"]), 2018, b).round().tolist()
    [13879.0]
    """
    income = np.maximum(np.asarray(taxable_income, float), 0.0)
    status = np.asarray(status)
    tax = np.zeros_like(income)
    year_rows = brackets[brackets["year"] == year]
    if year_rows.empty:
        raise ValueError(f"No brackets for {year}.")
    for name in _STATUSES:
        rows = year_rows[year_rows["status"] == name].sort_values("lower_bound_usd")
        lower = rows["lower_bound_usd"].to_numpy(float)
        rate = rows["rate"].to_numpy(float)
        upper = np.append(lower[1:], np.inf)
        mask = status == name
        if not mask.any():
            continue
        x = income[mask][:, None]
        tax[mask] = (rate * (np.clip(x, lower, upper) - lower)).sum(axis=1)
    return tax


def social_security_taxable(
    benefits: np.ndarray,
    other_income: np.ndarray,
    joint: np.ndarray,
    year: int,
    parameters: pd.DataFrame,
) -> np.ndarray:
    """Taxable part of the social security benefits.

    Half of the benefits plus the other income is the provisional income. Up to the
    base amount nothing is taxable; between the base and the adjusted base, half of
    the excess; above it, 85 percent of the excess plus the smaller of half of the
    benefits and half of the band (rules of the tax authority).

    Parameters
    ----------
    benefits, other_income : numpy.ndarray
        Yearly benefits, and adjusted gross income without them.
    joint : numpy.ndarray
        True for joint returns.
    year : int
        Year of the amounts.
    parameters : pandas.DataFrame
        Table ``tax_parameters``.

    Returns
    -------
    numpy.ndarray
        Taxable benefits, never more than 85 percent of them.

    Examples
    --------
    >>> p = read_tax_table("tax_parameters")
    >>> out = social_security_taxable(
    ...     np.array([20000.0]), np.array([30000.0]), np.array([False]), 2018, p
    ... )
    >>> round(float(out[0]))
    9600
    """
    benefits = np.asarray(benefits, float)
    joint = np.asarray(joint, bool)
    base = np.where(
        joint,
        _parameter(parameters, year, "federal", "social_security_base", "joint"),
        _parameter(parameters, year, "federal", "social_security_base", "other"),
    )
    top = np.where(
        joint,
        _parameter(
            parameters, year, "federal", "social_security_adjusted_base", "joint"
        ),
        _parameter(
            parameters, year, "federal", "social_security_adjusted_base", "other"
        ),
    )
    provisional = np.asarray(other_income, float) + 0.5 * benefits
    middle = np.minimum(0.5 * (provisional - base), 0.5 * benefits)
    upper = np.minimum(
        0.85 * benefits,
        0.85 * (provisional - top) + np.minimum(0.5 * benefits, 0.5 * (top - base)),
    )
    taxable = np.where(
        provisional <= base, 0.0, np.where(provisional <= top, middle, upper)
    )
    return np.maximum(taxable, 0.0)


def _roles(persons: pd.DataFrame) -> pd.Series:
    column = "RELP" if "RELP" in persons.columns else "RELSHIPP"
    codes = _ROLES[column]
    relation = pd.to_numeric(persons[column], errors="coerce")
    role = pd.Series("other", index=persons.index)
    for name, values in codes.items():
        role[relation.isin(values)] = name
    return role


def tax_units(
    persons: pd.DataFrame, year: int, parameters: pd.DataFrame, brackets: pd.DataFrame
) -> pd.DataFrame:
    """Tax of the unit of the reference person of each household.

    Parameters
    ----------
    persons : pandas.DataFrame
        Person records with ``SERIALNO``, the relationship (``RELP`` or
        ``RELSHIPP``), ``AGEP``, ``SCH``, the incomes by source ``WAGP``, ``SEMP``,
        ``INTP``, ``RETP`` and ``SSP`` in dollars of the year, and ``ADJINC``.
    year : int
        Year of the rules.
    parameters, brackets : pandas.DataFrame
        Tables ``tax_parameters`` and ``tax_brackets``.

    Returns
    -------
    pandas.DataFrame
        One row per household with ``SERIALNO``, ``status``, ``dependents``,
        ``agi``, ``federal_tax`` (before credits), ``child_credits`` and
        ``federal_free`` (tax left after the child credits, the part that a credit
        for the equipment can lower), ``utah_tax`` (after the taxpayer credit).

    Raises
    ------
    ValueError
        If the year has no rules of Utah in the table.

    Examples
    --------
    >>> p = read_tax_table("tax_parameters")
    >>> b = read_tax_table("tax_brackets")
    >>> people = pd.DataFrame(
    ...     {
    ...         "SERIALNO": ["1", "1", "1"],
    ...         "RELP": [0, 1, 2],
    ...         "AGEP": [40, 38, 5],
    ...         "SCH": [1, 1, 2],
    ...         "WAGP": [60000.0, 20000.0, 0.0],
    ...         "SEMP": 0.0,
    ...         "INTP": 0.0,
    ...         "RETP": 0.0,
    ...         "SSP": 0.0,
    ...         "ADJINC": 1000000,
    ...     }
    ... )
    >>> out = tax_units(people, 2018, p, b)
    >>> out[["status", "dependents"]].values.tolist()
    [['joint', 1]]
    >>> round(float(out["federal_free"].iloc[0]))
    4339
    """
    d = persons.copy()
    d["role"] = _roles(d)
    d["age"] = pd.to_numeric(d["AGEP"], errors="coerce")
    scale = pd.to_numeric(d["ADJINC"], errors="coerce") / 1e6
    for column in _INCOME_COLUMNS:
        d[column] = pd.to_numeric(d[column], errors="coerce").fillna(0.0) * scale
    school = pd.to_numeric(d["SCH"], errors="coerce").isin([2, 3])
    young = (d["age"] <= 18) | ((d["age"] <= 23) & school)
    d["dependent"] = (d["role"] == "kin") & young
    d["child_credit"] = d["dependent"] & (d["age"] <= 16)
    d["other_credit"] = d["dependent"] & ~d["child_credit"]
    members = d["role"].isin(["reference", "spouse"])
    key = d["SERIALNO"]
    adults = d[members]
    income = adults.groupby("SERIALNO")[list(_INCOME_COLUMNS)].sum()
    income["spouse"] = (adults["role"] == "spouse").groupby(adults["SERIALNO"]).any()
    income["aged"] = (adults["age"] >= 65).groupby(adults["SERIALNO"]).sum()
    counts = d.groupby(key)[["dependent", "child_credit", "other_credit"]].sum()
    out = income.join(counts, how="left").fillna(0).reset_index()
    out = out.rename(columns={"dependent": "dependents"})
    out["status"] = np.where(
        out["spouse"], "joint", np.where(out["dependents"] > 0, "hoh", "single")
    )
    joint = out["status"].to_numpy() == "joint"
    other = out["WAGP"] + out["SEMP"] + out["INTP"] + out["RETP"]
    out["agi"] = other + social_security_taxable(
        out["SSP"].to_numpy(), other.to_numpy(), joint, year, parameters
    )
    standard = (
        out["status"]
        .map(
            {
                s: _parameter(parameters, year, "federal", "standard_deduction", s)
                for s in _STATUSES
            }
        )
        .to_numpy()
    )
    aged_amount = np.where(
        joint,
        _parameter(parameters, year, "federal", "aged_deduction_married"),
        _parameter(parameters, year, "federal", "aged_deduction_unmarried"),
    )
    deduction = standard + aged_amount * out["aged"].to_numpy()
    tax = income_tax(
        (out["agi"] - deduction).to_numpy(), out["status"].to_numpy(), year, brackets
    )
    per_child = _parameter(parameters, year, "federal", "child_tax_credit_per_child")
    per_other = _parameter(parameters, year, "federal", "other_dependent_credit")
    start = np.where(
        joint,
        _parameter(parameters, year, "federal", "child_credit_phaseout_start", "joint"),
        _parameter(parameters, year, "federal", "child_credit_phaseout_start", "other"),
    )
    steps = np.ceil(np.maximum(out["agi"].to_numpy() - start, 0.0) / 1000.0)
    credits = np.maximum(
        per_child * out["child_credit"].to_numpy()
        + per_other * out["other_credit"].to_numpy()
        - 50.0 * steps,
        0.0,
    )
    out["federal_tax"] = tax
    out["child_credits"] = np.minimum(credits, tax)
    out["federal_free"] = tax - out["child_credits"]
    out["utah_tax"] = _utah_tax(out, deduction, year, parameters)
    return out[
        [
            "SERIALNO",
            "status",
            "dependents",
            "agi",
            "federal_tax",
            "child_credits",
            "federal_free",
            "utah_tax",
        ]
    ]


def _utah_tax(
    units: pd.DataFrame, deduction: np.ndarray, year: int, parameters: pd.DataFrame
) -> np.ndarray:
    rate = _parameter(parameters, year, "utah", "income_tax_rate")
    exemption = _parameter(parameters, year, "utah", "personal_exemption_per_dependent")
    initial = _parameter(parameters, year, "utah", "credit_rate_on_deductions")
    phase = _parameter(parameters, year, "utah", "credit_phaseout_rate")
    start = (
        units["status"]
        .map(
            {
                s: _parameter(parameters, year, "utah", "credit_phaseout_start", s)
                for s in _STATUSES
            }
        )
        .to_numpy()
    )
    agi = np.maximum(units["agi"].to_numpy(), 0.0)
    credit = initial * (exemption * units["dependents"].to_numpy() + deduction)
    credit = np.maximum(credit - phase * np.maximum(agi - start, 0.0), 0.0)
    return np.maximum(rate * agi - credit, 0.0)


def household_tax_pool(
    persons_path: str | os.PathLike,
    housing_path: str | os.PathLike,
    year: int,
    parameters: pd.DataFrame | None = None,
    brackets: pd.DataFrame | None = None,
    income_factor: float = 1.0,
) -> pd.DataFrame:
    """Tax of every occupied housing unit of the public microdata of the survey.

    Parameters
    ----------
    persons_path, housing_path : path-like
        ``psam_p<state FIPS>.csv`` and ``psam_h<state FIPS>.csv`` of the same file.
    year : int
        Year of the rules. The incomes of the survey are in the dollars of the last
        year of the file; ``income_factor`` moves them to the dollars of ``year``.
    parameters, brackets : pandas.DataFrame, optional
        Tables of rules; the ones of the package by default.
    income_factor : float
        Price ratio that multiplies every income (household and by source).

    Returns
    -------
    pandas.DataFrame
        Columns of :func:`tax_units` plus ``weight``, ``persons`` and ``income``
        (household income in dollars of the file).

    Raises
    ------
    ValueError
        If a column of the survey is missing.
    """
    parameters = read_tax_table("tax_parameters") if parameters is None else parameters
    brackets = read_tax_table("tax_brackets") if brackets is None else brackets
    head = pd.read_csv(housing_path, nrows=0).columns
    type_column = "TYPE" if "TYPE" in head else "TYPEHUGQ"
    housing = pd.read_csv(
        housing_path,
        usecols=["SERIALNO", "WGTP", "NP", "HINCP", "ADJINC", type_column],
        dtype={"SERIALNO": str},
    )
    housing = housing[(housing[type_column] == 1) & housing["HINCP"].notna()]
    housing["income"] = housing["HINCP"] * housing["ADJINC"] / 1e6 * income_factor
    head = pd.read_csv(persons_path, nrows=0).columns
    relation = "RELP" if "RELP" in head else "RELSHIPP"
    columns = ["SERIALNO", relation, "AGEP", "SCH", "ADJINC", *_INCOME_COLUMNS]
    missing = set(columns) - set(head)
    if missing:
        raise ValueError(f"Columns missing from the person file: {sorted(missing)}")
    persons = pd.read_csv(persons_path, usecols=columns, dtype={"SERIALNO": str})
    persons["ADJINC"] = persons["ADJINC"] * income_factor
    units = tax_units(persons, year, parameters, brackets)
    pool = housing[["SERIALNO", "WGTP", "NP", "income"]].merge(units, on="SERIALNO")
    return pool.rename(columns={"WGTP": "weight", "NP": "persons"}).reset_index(
        drop=True
    )


def match_households(
    income: np.ndarray,
    persons: np.ndarray,
    pool: pd.DataFrame,
    neighbors: int = 60,
) -> np.ndarray:
    """Positions in the pool of the real households closest in income and size.

    Parameters
    ----------
    income : numpy.ndarray
        Household income of each dwelling (missing counts as zero).
    persons : numpy.ndarray
        Number of occupants of each dwelling (five or more form one class).
    pool : pandas.DataFrame
        Output of :func:`household_tax_pool`, in dollars of the same year.
    neighbors : int
        Households taken for each dwelling: the ones next to it in the order of
        income within its size class.

    Returns
    -------
    numpy.ndarray
        Integer matrix of ``len(income)`` rows and ``neighbors`` columns with row
        positions of ``pool``.

    Raises
    ------
    ValueError
        If a size class has fewer households than ``neighbors``.

    Examples
    --------
    >>> pool = pd.DataFrame(
    ...     {"persons": [1] * 6, "income": [10.0, 20, 30, 40, 50, 60]}
    ... )
    >>> match_households(np.array([32.0]), np.array([1]), pool, 3).tolist()
    [[2, 3, 4]]
    """
    income = np.nan_to_num(np.asarray(income, float), nan=0.0)
    size = np.clip(np.nan_to_num(np.asarray(persons, float), nan=2.0), 1, 5)
    pool_size = np.clip(pool["persons"].to_numpy(float), 1, 5)
    out = np.zeros((len(income), neighbors), dtype=np.int64)
    for k in np.unique(size):
        members = np.flatnonzero(pool_size == k)
        if len(members) < neighbors:
            raise ValueError(f"Fewer than {neighbors} households of size {int(k)}.")
        order = members[np.argsort(pool["income"].to_numpy()[members], kind="stable")]
        sorted_income = pool["income"].to_numpy()[order]
        rows = np.flatnonzero(size == k)
        position = np.searchsorted(sorted_income, income[rows])
        start = np.clip(position - neighbors // 2, 0, len(order) - neighbors)
        out[rows] = order[start[:, None] + np.arange(neighbors)]
    return out


def usable_credit(
    credit: np.ndarray,
    available: np.ndarray,
    weights: np.ndarray,
    matches: np.ndarray,
) -> np.ndarray:
    """Credit that a dwelling can use in the year: the smaller of credit and tax.

    Parameters
    ----------
    credit : numpy.ndarray
        Credit of each dwelling, in dollars.
    available : numpy.ndarray
        Tax that the credit can lower, for each household of the pool.
    weights : numpy.ndarray
        Survey weight of each household of the pool.
    matches : numpy.ndarray
        Output of :func:`match_households`.

    Returns
    -------
    numpy.ndarray
        Average, over the matched households, of the smaller of the credit and
        the tax.

    Examples
    --------
    >>> usable_credit(
    ...     np.array([1000.0]),
    ...     np.array([0.0, 500.0, 2000.0]),
    ...     np.array([1.0, 1.0, 2.0]),
    ...     np.array([[0, 1, 2]]),
    ... ).round(1).tolist()
    [625.0]
    """
    w = np.asarray(weights, float)[matches]
    free = np.asarray(available, float)[matches]
    used = np.minimum(np.asarray(credit, float)[:, None], free)
    return (used * w).sum(axis=1) / w.sum(axis=1)


def carry_forward_value(
    credit: np.ndarray,
    available: np.ndarray,
    weights: np.ndarray,
    matches: np.ndarray,
    years: int,
    discount_rate: float,
) -> np.ndarray:
    """Present value of a credit whose unused part is carried to later years.

    Each matched household uses, every year, the smaller of what is left of the
    credit and its tax (the same each year); the amounts used after the first year
    are discounted.

    Parameters
    ----------
    credit, available, weights, matches
        As in :func:`usable_credit`.
    years : int
        Years in which the credit can be carried (the life of the equipment).
    discount_rate : float
        Real yearly rate of the discount.

    Returns
    -------
    numpy.ndarray
        Average present value, in dollars of the first year.

    Examples
    --------
    >>> carry_forward_value(
    ...     np.array([1000.0]), np.array([500.0]), np.array([1.0]),
    ...     np.array([[0]]), 5, 0.0,
    ... ).tolist()
    [1000.0]
    """
    w = np.asarray(weights, float)[matches]
    free = np.asarray(available, float)[matches]
    remaining = np.repeat(np.asarray(credit, float)[:, None], matches.shape[1], axis=1)
    value = np.zeros_like(remaining)
    for t in range(years):
        used = np.minimum(remaining, free)
        value += used / (1.0 + discount_rate) ** t
        remaining = remaining - used
    return (value * w).sum(axis=1) / w.sum(axis=1)
