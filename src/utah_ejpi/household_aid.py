"""Aid to low-income households: payments and credits that lower the energy bill.

Three aids are modeled for Utah in 2018. The first is the payment of the HEAT
program (Home Energy Assistance Target, the state version of the federal LIHEAP
program), paid once per season to a household with an income of at most 150 percent
of the poverty line. Its amount depends on the household income (as a percent of
poverty), on its energy burden (the share of its income that goes to energy, with a
cap) and on two add-ons: one for households with children under 6 years, elderly or
disabled persons, and one for households that heat with propane or fuel oil. The
other two are credits that a company applies to the bill of the households that
receive HEAT: a monthly credit of the electric company and a yearly credit of the gas
company.

The rules live in a table (``aid_programs``) with their dates, so no amount is written
in the code. A household receives aid under one of three scenarios: ``"none"``
(nobody), ``"observed"`` (each eligible household receives it with the share of
participation observed) and ``"all"`` (every eligible household). Only the eligible
households by income can receive aid.

The amount of the HEAT payment is calibrated: the benefit worksheet gives the amounts
of the households and one factor, the same for all, makes the mean payment of the
eligible households equal to the mean benefit published for the state.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "AGE_BLOCK_STARTS",
    "AID_COLUMNS",
    "AID_KINDS",
    "AID_SCENARIOS",
    "calibration_factor",
    "combine_group_probabilities",
    "draw_by_shares",
    "draw_group",
    "draw_rent_included",
    "draw_recipients",
    "eligible_by_income",
    "federal_rebate",
    "group_person_shares",
    "heat_benefit",
    "household_aid",
    "energy_cost_standard",
    "household_group_probability",
    "is_apartment",
    "percent_of_poverty",
    "read_aid_table",
    "rent_included_shares",
    "read_cost_standards",
    "rural_loan_probability",
    "standard_fuel",
]

AID_KINDS = ("fixed_monthly", "fixed_annual", "heat_formula")
AID_SCENARIOS = ("none", "observed", "all")
AID_COLUMNS = (
    "program_id",
    "kind",
    "valid_from",
    "valid_to",
    "applies_to",
    "fuel",
    "role",
    "requires",
    "income_limit_poverty",
    "amount_usd",
    "base_usd",
    "poverty_usd_per_point",
    "burden_usd_per_point",
    "burden_cap_points",
    "target_group_usd",
    "propane_oil_usd",
    "calibration_mean_usd",
    "participation",
    "source",
    "evidence_url",
)
_NUMERIC = (
    "income_limit_poverty",
    "amount_usd",
    "base_usd",
    "poverty_usd_per_point",
    "burden_usd_per_point",
    "burden_cap_points",
    "target_group_usd",
    "propane_oil_usd",
    "calibration_mean_usd",
    "participation",
)
_FORMULA_REQUIRED = (
    "base_usd",
    "poverty_usd_per_point",
    "burden_usd_per_point",
    "burden_cap_points",
    "target_group_usd",
    "propane_oil_usd",
    "participation",
)


def read_aid_table(path: str | Path) -> pd.DataFrame:
    r"""Read and check a table of aid programs.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns of ``AID_COLUMNS``.

    Returns
    -------
    pandas.DataFrame
        The table, with the numeric columns as floats (empty cells as NaN).

    Raises
    ------
    ValueError
        If a column is missing, a program kind is unknown, a date is not an ISO date,
        a program that needs another one points to a missing program, or a program
        of kind ``"heat_formula"`` lacks one of its constants.

    Examples
    --------
    >>> import tempfile, os
    >>> row = dict.fromkeys(AID_COLUMNS, "")
    >>> row.update(program_id="a", kind="fixed_annual", valid_from="2018-01-01",
    ...            applies_to="t", role="central", amount_usd="10")
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = os.path.join(d, "aid.csv")
    ...     pd.DataFrame([row]).to_csv(f, index=False)
    ...     read_aid_table(f)["amount_usd"].tolist()
    [10.0]
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in AID_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    for col in _NUMERIC:
        df[col] = pd.to_numeric(
            df[col].mask(df[col] == "", np.nan), errors="raise"
        ).astype(float)
    problems: list[str] = []
    bad = sorted(set(df["kind"]) - set(AID_KINDS))
    if bad:
        problems.append(f"unknown kind: {bad}")
    for col in ("valid_from", "valid_to"):
        parsed = pd.to_datetime(df[col].replace("", pd.NA), errors="coerce")
        if (parsed.isna() & df[col].ne("")).any():
            problems.append(f"{col} has values that are not ISO dates")
    needs = set(df.loc[df["requires"] != "", "requires"]) - set(df["program_id"])
    if needs:
        problems.append(f"required programs not in the table: {sorted(needs)}")
    formula = df[df["kind"] == "heat_formula"]
    for col in _FORMULA_REQUIRED:
        if formula[col].isna().any():
            problems.append(f"a heat_formula program lacks {col}")
    fixed = df[df["kind"].isin(("fixed_monthly", "fixed_annual"))]
    if fixed["amount_usd"].isna().any():
        problems.append("a fixed program lacks amount_usd")
    if problems:
        raise ValueError("; ".join(problems))
    return df


def eligible_by_income(
    income: np.ndarray | pd.Series,
    poverty_line: np.ndarray | pd.Series,
    limit: float = 1.5,
) -> np.ndarray:
    """Households whose income is at most ``limit`` times the poverty line.

    Parameters
    ----------
    income, poverty_line : array-like
        Annual income and poverty threshold of each household, in dollars.
    limit : float
        Income limit as a multiple of the poverty line (1.5 for HEAT).

    Returns
    -------
    numpy.ndarray of bool
        ``True`` where ``income <= limit * poverty_line``. A household with no
        income is eligible.

    Examples
    --------
    >>> eligible_by_income([0, 18000, 19170, 30000], [12784] * 4).tolist()
    [True, True, True, False]
    """
    inc = np.asarray(income, dtype=float)
    line = np.asarray(poverty_line, dtype=float)
    return inc <= limit * line + 1e-9


def percent_of_poverty(
    income: np.ndarray | pd.Series, poverty_line: np.ndarray | pd.Series
) -> np.ndarray:
    """Percent of the poverty line of each household, rounded up as in the manual.

    Parameters
    ----------
    income, poverty_line : array-like
        Annual income and poverty threshold, in dollars.

    Returns
    -------
    numpy.ndarray
        ``ceil(100 * income / line)``, with a minimum of zero.

    Examples
    --------
    >>> percent_of_poverty([6392, 12784, 0], [12784] * 3).tolist()
    [50.0, 100.0, 0.0]
    """
    inc = np.maximum(np.asarray(income, dtype=float), 0.0)
    line = np.asarray(poverty_line, dtype=float)
    return np.ceil(np.round(100.0 * inc / line, 9))


STANDARD_FUELS = (
    "natural_gas",
    "propane_kerosene",
    "oil",
    "electricity",
    "coal_other_steam",
    "wood",
)
_STANDARD_COLUMNS = (
    "valid_from",
    "valid_to",
    "fuel",
    "house_usd",
    "apartment_usd",
    "source",
    "evidence_url",
)
_RESSTOCK_FUELS = {
    "Natural Gas": "natural_gas",
    "Propane": "propane_kerosene",
    "Fuel Oil": "oil",
    "Electricity": "electricity",
    "Other Fuel": "coal_other_steam",
    "Wood": "wood",
    "None": "electricity",
}
_APARTMENT_TYPES = (
    "3 or 4 Unit",
    "5 to 9 Unit",
    "10 to 19 Unit",
    "20 to 49 Unit",
    "50 or more Unit",
)


_PUMS_TENURE = {1: "Owner", 2: "Owner", 3: "Renter", 4: "Renter"}
_PUMS_BUILDING = {
    1: "Mobile Home",
    2: "Single-Family Detached",
    3: "Single-Family Attached",
    4: "2 Unit",
    5: "3 or 4 Unit",
    6: "5 to 9 Unit",
    7: "10 to 19 Unit",
    8: "20 to 49 Unit",
    9: "50 or more Unit",
}
RENT_DEFINITIONS = ("broad", "strict")


def rent_included_shares(pums: pd.DataFrame, definition: str = "broad") -> pd.DataFrame:
    """Share of households whose energy is included in the rent, by tenure and building.

    A household that has the cost of its heating fuel (``strict``) or the cost of its
    heating fuel or of its electricity (``broad``) included in the rent or in the
    condominium fee is one that does not pay all of its energy directly, so the HEAT
    program measures its burden with the table of cost standards.

    Parameters
    ----------
    pums : pandas.DataFrame
        Households of the Public Use Microdata Sample of the American Community
        Survey (the Census Bureau's anonymized household records) with ``WGTP``,
        ``TYPE``, ``TEN``, ``BLD``, ``HFL``, ``ELEFP``, ``GASFP`` and ``FULFP``.
    definition : {"broad", "strict"}
        See above.

    Returns
    -------
    pandas.DataFrame
        One row per tenure (``"Owner"`` or ``"Renter"``) and building type (the
        labels of ResStock) with ``share`` (weighted share of households with the
        energy included in the rent) and ``households`` (sample size).

    Raises
    ------
    ValueError
        If the definition is unknown.

    Examples
    --------
    >>> hh = pd.DataFrame({
    ...     "WGTP": [10, 10, 10, 10], "TYPE": [1] * 4, "TEN": [3, 3, 1, 1],
    ...     "BLD": [5, 5, 2, 2], "HFL": [3, 1, 1, 1], "ELEFP": [1, 4, 4, 4],
    ...     "GASFP": [3, 1, 4, 4], "FULFP": [2, 2, 2, 2]})
    >>> out = rent_included_shares(hh)
    >>> out.set_index(["tenure", "building"])["share"].to_dict()
    {('Owner', 'Single-Family Detached'): 0.0, ('Renter', '3 or 4 Unit'): 1.0}
    """
    if definition not in RENT_DEFINITIONS:
        raise ValueError(f"unknown definition: {definition}")
    h = pums[(pums["TYPE"] == 1) & (pums["WGTP"] > 0)].copy()
    fuel = h["HFL"].astype("Int64").astype(str)
    heating = np.where(
        fuel == "1",
        h["GASFP"],
        np.where(
            fuel == "3",
            h["ELEFP"],
            np.where(fuel.isin(["2", "4", "5", "6", "8"]), h["FULFP"], -1),
        ),
    )
    included = heating == 1
    if definition == "broad":
        included = included | (h["ELEFP"] == 1)
    h["included"] = included.astype(float)
    h["tenure"] = h["TEN"].map(_PUMS_TENURE)
    h["building"] = h["BLD"].map(_PUMS_BUILDING)
    h = h.dropna(subset=["tenure", "building"])
    h["w_included"] = h["WGTP"] * h["included"]
    grouped = h.groupby(["tenure", "building"]).agg(
        w=("WGTP", "sum"), w_included=("w_included", "sum"), households=("WGTP", "size")
    )
    grouped["share"] = grouped["w_included"] / grouped["w"]
    return grouped.reset_index()[["tenure", "building", "share", "households"]]


def draw_rent_included(
    tenure: Sequence[str],
    building: Sequence[str],
    shares: pd.DataFrame,
    seed: int = 0,
) -> np.ndarray:
    """Draw which dwellings have their energy included in the rent.

    Parameters
    ----------
    tenure, building : sequence of str
        Tenure (``"Owner"`` or ``"Renter"``) and building type of each dwelling, with
        the labels of ResStock.
    shares : pandas.DataFrame
        Table of :func:`rent_included_shares`.
    seed : int
        Seed of the draw.

    Returns
    -------
    numpy.ndarray of bool
        True for the dwellings drawn with the energy included in the rent. A dwelling
        whose tenure and building have no row takes a share of zero.

    Examples
    --------
    >>> shares = pd.DataFrame({"tenure": ["Renter"], "building": ["2 Unit"],
    ...                        "share": [1.0], "households": [5]})
    >>> draw_rent_included(["Renter", "Owner"], ["2 Unit", "2 Unit"], shares).tolist()
    [True, False]
    """
    key = pd.MultiIndex.from_arrays([np.asarray(tenure), np.asarray(building)])
    table = shares.set_index(["tenure", "building"])["share"]
    probability = table.reindex(key).fillna(0.0).to_numpy(dtype=float)
    return np.random.default_rng(seed).random(len(probability)) < probability


def read_cost_standards(path: str | Path) -> pd.DataFrame:
    """Read and check the table of monthly energy cost standards of the HEAT program.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns ``valid_from``, ``valid_to``, ``fuel``,
        ``house_usd``, ``apartment_usd``, ``source`` and ``evidence_url``.

    Returns
    -------
    pandas.DataFrame
        The table, with the dates as timestamps (an empty ``valid_to`` is NaT).

    Raises
    ------
    ValueError
        If a column is missing or a fuel is not one of ``STANDARD_FUELS``.

    Examples
    --------
    >>> import tempfile, os
    >>> row = dict.fromkeys(_STANDARD_COLUMNS, "")
    >>> row.update(valid_from="2023-03-01", fuel="wood", house_usd=343,
    ...            apartment_usd=260)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = os.path.join(d, "standards.csv")
    ...     pd.DataFrame([row]).to_csv(f, index=False)
    ...     read_cost_standards(f)["house_usd"].tolist()
    [343.0]
    """
    table = pd.read_csv(path)
    missing = [c for c in _STANDARD_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns in the cost standards: {missing}")
    unknown = sorted(set(table["fuel"]) - set(STANDARD_FUELS))
    if unknown:
        raise ValueError(f"unknown fuel in the cost standards: {unknown}")
    table = table.copy()
    table["valid_from"] = pd.to_datetime(table["valid_from"])
    table["valid_to"] = pd.to_datetime(table["valid_to"])
    for column in ("house_usd", "apartment_usd"):
        table[column] = table[column].astype(float)
    return table


def standard_fuel(heating_fuel: Sequence[str]) -> np.ndarray:
    """Fuel of the cost standards that matches the heating fuel of a ResStock dwelling.

    Parameters
    ----------
    heating_fuel : sequence of str
        Values of ``in.heating_fuel`` of ResStock.

    Returns
    -------
    numpy.ndarray
        The fuel key of ``STANDARD_FUELS`` of each dwelling. ``"Other Fuel"`` takes the
        row of coal, other and steam, and a dwelling without heating takes electricity.

    Raises
    ------
    ValueError
        If a heating fuel is unknown.

    Examples
    --------
    >>> standard_fuel(["Natural Gas", "Propane", "None"]).tolist()
    ['natural_gas', 'propane_kerosene', 'electricity']
    """
    values = np.asarray(heating_fuel, dtype=object)
    unknown = sorted({str(v) for v in values} - set(_RESSTOCK_FUELS))
    if unknown:
        raise ValueError(f"unknown heating fuel: {unknown}")
    return np.array([_RESSTOCK_FUELS[v] for v in values], dtype=object)


def is_apartment(building_type: Sequence[str]) -> np.ndarray:
    """Dwellings that take the apartment standard of the HEAT cost table.

    The table gives the house standard to single-family homes, mobile homes and
    duplexes, and the apartment standard to buildings of three or more dwellings.

    Parameters
    ----------
    building_type : sequence of str
        Values of ``in.geometry_building_type_acs`` of ResStock.

    Returns
    -------
    numpy.ndarray of bool
        True for the buildings of three or more dwellings.

    Examples
    --------
    >>> is_apartment(["Single-Family Detached", "2 Unit", "3 or 4 Unit"]).tolist()
    [False, False, True]
    """
    return np.isin(np.asarray(building_type, dtype=object), _APARTMENT_TYPES)


def energy_cost_standard(
    fuel: Sequence[str],
    apartment: Sequence[bool],
    standards: pd.DataFrame,
    date: str,
) -> np.ndarray:
    """Annual energy cost of the standard table for each household.

    The program measures the energy burden of a household with the monthly cost of the
    table for its heating fuel and type of dwelling; the annual cost is twelve times
    that amount, so that its ratio to the yearly income is the monthly ratio.

    Parameters
    ----------
    fuel : sequence of str
        Fuel keys of ``STANDARD_FUELS`` (see :func:`standard_fuel`).
    apartment : sequence of bool
        True when the dwelling takes the apartment standard (see :func:`is_apartment`).
    standards : pandas.DataFrame
        Table read with :func:`read_cost_standards`.
    date : str
        ISO date: the rows in force on that date apply.

    Returns
    -------
    numpy.ndarray
        Annual cost in dollars of each household.

    Raises
    ------
    ValueError
        If a fuel has no row in force on the date.

    Examples
    --------
    >>> table = pd.DataFrame({
    ...     "valid_from": [pd.Timestamp("2023-03-01")], "valid_to": [pd.NaT],
    ...     "fuel": ["natural_gas"], "house_usd": [211.0], "apartment_usd": [161.0]})
    >>> energy_cost_standard(["natural_gas"] * 2, [False, True], table,
    ...                      "2026-06-01").tolist()
    [2532.0, 1932.0]
    """
    when = pd.Timestamp(date)
    active = standards[
        (standards["valid_from"] <= when)
        & (standards["valid_to"].isna() | (standards["valid_to"] >= when))
    ].set_index("fuel")
    keys = np.asarray(fuel, dtype=object)
    missing = sorted({str(k) for k in keys} - set(active.index))
    if missing:
        raise ValueError(f"no cost standard in force on {when.date()} for {missing}")
    house = active["house_usd"].reindex(keys).to_numpy(dtype=float)
    flat = active["apartment_usd"].reindex(keys).to_numpy(dtype=float)
    return 12.0 * np.where(np.asarray(apartment, dtype=bool), flat, house)


def heat_benefit(
    percent_poverty: np.ndarray,
    burden_points: np.ndarray,
    target_group: np.ndarray,
    propane_oil: np.ndarray,
    program: pd.Series,
) -> np.ndarray:
    """Payment of the benefit worksheet, before calibration.

    The payment is ``base - slope * percent_of_poverty`` (not below zero) plus
    ``burden_rate`` per point of energy burden (up to the cap) plus the add-on of the
    target group and the add-on of propane or fuel oil.

    Parameters
    ----------
    percent_poverty : numpy.ndarray
        Percent of the poverty line of each household.
    burden_points : numpy.ndarray
        Energy burden in points (percent of income), rounded; capped here.
    target_group, propane_oil : numpy.ndarray of bool
        Household with children under 6, elderly or disabled persons; household that
        heats with propane or fuel oil.
    program : pandas.Series
        Row of the aid table of kind ``"heat_formula"``.

    Returns
    -------
    numpy.ndarray
        Payment in dollars of each household.

    Examples
    --------
    >>> row = pd.Series({
    ...     "base_usd": 300.0, "poverty_usd_per_point": 1.0,
    ...     "burden_usd_per_point": 10.0, "burden_cap_points": 25.0,
    ...     "target_group_usd": 150.0, "propane_oil_usd": 150.0})
    >>> heat_benefit(
    ...     np.array([60.0]), np.array([10.0]), np.array([True]), np.array([False]), row
    ... ).tolist()
    [490.0]
    """
    income_part = np.maximum(
        program["base_usd"] - program["poverty_usd_per_point"] * percent_poverty, 0.0
    )
    capped = np.minimum(np.maximum(burden_points, 0.0), program["burden_cap_points"])
    return (
        income_part
        + program["burden_usd_per_point"] * capped
        + program["target_group_usd"] * np.asarray(target_group, dtype=float)
        + program["propane_oil_usd"] * np.asarray(propane_oil, dtype=float)
    )


def calibration_factor(
    raw: np.ndarray,
    weight: np.ndarray,
    eligible: np.ndarray,
    target_mean: float,
) -> float:
    """Factor that makes the mean payment of the eligible households a given value.

    Parameters
    ----------
    raw : numpy.ndarray
        Payment of each household before calibration.
    weight : numpy.ndarray
        Households that each row represents.
    eligible : numpy.ndarray of bool
        Eligible households.
    target_mean : float
        Mean payment to reach, in dollars.

    Returns
    -------
    float
        ``target_mean`` over the weighted mean of ``raw`` among the eligible; 1 if
        there is no eligible household or the mean is zero.

    Examples
    --------
    >>> calibration_factor(
    ...     np.array([100.0, 300.0, 999.0]),
    ...     np.ones(3),
    ...     np.array([True, True, False]),
    ...     100.0,
    ... )
    0.5
    """
    w = np.asarray(weight, dtype=float) * np.asarray(eligible, dtype=float)
    total = float(w.sum())
    if total <= 0.0:
        return 1.0
    mean = float(np.sum(np.asarray(raw, dtype=float) * w) / total)
    return target_mean / mean if mean > 0.0 else 1.0


def draw_recipients(
    eligible: np.ndarray, participation: float, scenario: str, seed: int = 0
) -> np.ndarray:
    """Households that receive aid under a scenario.

    Parameters
    ----------
    eligible : numpy.ndarray of bool
        Eligible households by income.
    participation : float
        Share of the eligible households that receive aid under ``"observed"``.
    scenario : {"none", "observed", "all"}
        Nobody, a random share of the eligible households or every eligible
        household.
    seed : int
        Seed of the draw, so the result can be repeated.

    Returns
    -------
    numpy.ndarray of bool

    Raises
    ------
    ValueError
        If the scenario is unknown or the participation is outside [0, 1].

    Examples
    --------
    >>> draw_recipients(np.array([True, False, True]), 1.0, "observed").tolist()
    [True, False, True]
    >>> draw_recipients(np.array([True, True]), 0.5, "none").tolist()
    [False, False]
    """
    if scenario not in AID_SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    if not 0.0 <= participation <= 1.0:
        raise ValueError("participation must be between 0 and 1")
    ok = np.asarray(eligible, dtype=bool)
    if scenario == "none":
        return np.zeros(ok.shape, dtype=bool)
    if scenario == "all":
        return ok.copy()
    draw = np.random.default_rng(seed).random(ok.shape)
    return ok & (draw < participation)


def _in_force(table: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    start = pd.to_datetime(table["valid_from"])
    end = pd.to_datetime(table["valid_to"].replace("", pd.NA))
    return table[(start <= when) & (end.isna() | (end >= when))]


def household_aid(
    households: pd.DataFrame,
    aid: pd.DataFrame,
    date: str,
    scenario: str = "observed",
    seed: int = 0,
    programs: Sequence[str] | None = None,
    burden_cost: np.ndarray | None = None,
    factor: float | None = None,
) -> pd.DataFrame:
    """Annual aid of each household under a scenario.

    Parameters
    ----------
    households : pandas.DataFrame
        One row per dwelling with ``income`` and ``poverty_line`` (dollars per
        year), ``bill`` (annual energy bill in dollars, which gives the energy
        burden), ``weight`` (households represented), ``target_group`` and
        ``propane_oil`` (bool), and ``electric_tariff`` and ``gas_tariff``
        (identifier of the tariff of each fuel, empty when the dwelling has none).
    aid : pandas.DataFrame
        Table read with :func:`read_aid_table`.
    date : str
        ISO date: the programs in force on that date apply.
    scenario : {"none", "observed", "all"}
        See :func:`draw_recipients`.
    seed : int
        Seed of the draw.
    programs : sequence of str, optional
        Programs to apply; by default those of role ``"central"``.
    burden_cost : numpy.ndarray, optional
        Annual energy cost in dollars that gives the energy burden of each household;
        by default its ``bill``. The standard table gives it with
        :func:`energy_cost_standard`.
    factor : float, optional
        Calibration factor of the HEAT payment; by default it is computed so that the
        mean payment of the eligible households is the published one. Passing the
        factor of a first call keeps the payment scale when the burden changes.

    Returns
    -------
    pandas.DataFrame
        Same index as ``households`` with ``eligible`` and ``recipient`` (bool),
        ``heat``, ``electric_credit``, ``gas_credit`` and ``total`` (dollars per
        year). The credits go only to the recipients of the program that they
        require and to the dwellings of the tariff they apply to. The calibration
        factor used is in ``attrs["calibration_factor"]``.

    Raises
    ------
    ValueError
        If the scenario is unknown or no program of kind ``"heat_formula"`` is in
        force.

    Examples
    --------
    >>> aid = pd.DataFrame([{
    ...     "program_id": "h", "kind": "heat_formula", "valid_from": "2018-01-01",
    ...     "valid_to": "2018-12-31", "applies_to": "all", "fuel": "any",
    ...     "role": "central", "requires": "", "income_limit_poverty": 1.5,
    ...     "amount_usd": np.nan, "base_usd": 300.0, "poverty_usd_per_point": 1.0,
    ...     "burden_usd_per_point": 10.0, "burden_cap_points": 25.0,
    ...     "target_group_usd": 150.0, "propane_oil_usd": 150.0,
    ...     "calibration_mean_usd": 400.0, "participation": 1.0}])
    >>> hh = pd.DataFrame({
    ...     "income": [10000.0, 60000.0], "poverty_line": [12784.0] * 2,
    ...     "bill": [1000.0, 1500.0], "weight": [1.0, 1.0],
    ...     "target_group": [False, False], "propane_oil": [False, False],
    ...     "electric_tariff": ["x", "x"], "gas_tariff": ["", ""]})
    >>> out = household_aid(hh, aid, "2018-06-01", "all")
    >>> out["recipient"].tolist(), round(float(out["heat"].iloc[0]), 1)
    ([True, False], 400.0)
    """
    if scenario not in AID_SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    when = pd.Timestamp(date)
    active = _in_force(aid, when)
    if programs is None:
        active = active[active["role"] == "central"]
    else:
        active = active[active["program_id"].isin(list(programs))]
    heat_rows = active[active["kind"] == "heat_formula"]
    if heat_rows.empty:
        raise ValueError(f"no heat_formula program in force on {when.date()}")
    heat_row = heat_rows.iloc[0]
    income = households["income"].to_numpy(dtype=float)
    line = households["poverty_line"].to_numpy(dtype=float)
    weight = households["weight"].to_numpy(dtype=float)
    eligible = eligible_by_income(income, line, heat_row["income_limit_poverty"])
    recipient = draw_recipients(eligible, heat_row["participation"], scenario, seed)
    cost = (
        households["bill"].to_numpy(dtype=float)
        if burden_cost is None
        else np.asarray(burden_cost, dtype=float)
    )
    burden = np.round(100.0 * cost / np.maximum(income, 1.0))
    raw = heat_benefit(
        percent_of_poverty(income, line),
        burden,
        households["target_group"].to_numpy(dtype=bool),
        households["propane_oil"].to_numpy(dtype=bool),
        heat_row,
    )
    target = heat_row["calibration_mean_usd"]
    if factor is None:
        factor = 1.0
        if not pd.isna(target):
            factor = calibration_factor(raw, weight, eligible, target)
    out = pd.DataFrame(index=households.index)
    out.attrs["calibration_factor"] = float(factor)
    out["eligible"] = eligible
    out["recipient"] = recipient
    out["heat"] = np.where(recipient, factor * raw, 0.0)
    out["electric_credit"] = 0.0
    out["gas_credit"] = 0.0
    for row in active[active["kind"] != "heat_formula"].itertuples():
        column = "electric_credit" if row.fuel == "electricity" else "gas_credit"
        tariff = households[
            "electric_tariff" if row.fuel == "electricity" else "gas_tariff"
        ]
        amount = row.amount_usd * (12.0 if row.kind == "fixed_monthly" else 1.0)
        applies = recipient & (tariff.to_numpy() == row.applies_to)
        out[column] = out[column] + np.where(applies, amount, 0.0)
    out["total"] = out["heat"] + out["electric_credit"] + out["gas_credit"]
    return out


AGE_BLOCK_STARTS = (2, 15, 28, 41, 54, 67, 80, 93, 106, 119)
_CHILD_BLOCK = 2
_ELDERLY_BLOCKS = (106, 119)
_HALF_BLOCK = 93
_DISABILITY_TOTALS = (2, 5, 8)
_DISABILITY_WITH = (3, 6, 9)


def _bands(start: int) -> list[str]:
    """Variables of the five bands below 1.5 times the poverty line of an age block."""
    return [f"B17024_{start + i:03d}" for i in range(1, 6)]


def group_person_shares(
    age_poverty: pd.DataFrame, disability_poverty: pd.DataFrame
) -> pd.DataFrame:
    """Shares of the low-income persons of each tract in the target groups.

    The target groups of the HEAT program are children under 6 years, persons of 60
    years or more and persons with a disability. The tables of the American Community
    Survey count persons, not households, and cut the ages at 55-64 and 65: the
    persons of 60 or more are taken as those of 65 or more plus half of those of 55
    to 64. Low income means a ratio of income to the poverty line below 1.5.

    Parameters
    ----------
    age_poverty : pandas.DataFrame
        Table ``B17024`` (age by ratio of income to poverty level) in long format
        with ``GEOID``, ``variable`` (for example ``"B17024_003"``) and
        ``estimate``.
    disability_poverty : pandas.DataFrame
        Table ``C18131`` (ratio of income to poverty level by disability status) in
        the same format.

    Returns
    -------
    pandas.DataFrame
        One row per tract with ``low_income_persons`` (persons below 1.5 in the age
        table) and the shares ``child_share``, ``elderly_share`` (of those persons)
        and ``disabled_share`` (of the persons below 1.5 in the disability table).
        A tract with no low-income persons has missing shares.

    Examples
    --------
    >>> age = pd.DataFrame({
    ...     "GEOID": ["t"] * 2, "variable": ["B17024_003", "B17024_107"],
    ...     "estimate": [10, 30]})
    >>> dis = pd.DataFrame({
    ...     "GEOID": ["t"] * 2, "variable": ["C18131_002", "C18131_003"],
    ...     "estimate": [20, 5]})
    >>> out = group_person_shares(age, dis).iloc[0]
    >>> out["child_share"], out["elderly_share"], out["disabled_share"]
    (0.25, 0.75, 0.25)
    """
    ages = age_poverty.pivot_table(
        index="GEOID", columns="variable", values="estimate", aggfunc="sum"
    ).fillna(0.0)

    def total(variables: list[str]) -> pd.Series:
        present = [v for v in variables if v in ages.columns]
        return ages[present].sum(axis=1) if present else pd.Series(0.0, ages.index)

    low = total([v for start in AGE_BLOCK_STARTS for v in _bands(start)])
    children = total(_bands(_CHILD_BLOCK))
    elderly = total([v for start in _ELDERLY_BLOCKS for v in _bands(start)])
    elderly = elderly + 0.5 * total(_bands(_HALF_BLOCK))
    dis = disability_poverty.pivot_table(
        index="GEOID", columns="variable", values="estimate", aggfunc="sum"
    ).fillna(0.0)

    def dtotal(rows: tuple[int, ...]) -> pd.Series:
        names = [f"C18131_{r:03d}" for r in rows if f"C18131_{r:03d}" in dis.columns]
        return dis[names].sum(axis=1) if names else pd.Series(0.0, dis.index)

    persons = dtotal(_DISABILITY_TOTALS)
    out = pd.DataFrame({"low_income_persons": low})
    out["child_share"] = (children / low.where(low > 0)).to_numpy()
    out["elderly_share"] = (elderly / low.where(low > 0)).to_numpy()
    out["disabled_share"] = (
        dtotal(_DISABILITY_WITH) / persons.where(persons > 0)
    ).reindex(out.index)
    return out.reset_index()


def household_group_probability(
    person_share: np.ndarray | pd.Series, household_size: float | np.ndarray
) -> np.ndarray:
    """Probability that a household has at least one person of a group.

    A person belongs to the group with probability ``person_share``; a household of
    ``household_size`` persons has at least one with probability ``1 - (1 - s) ** n``
    (persons independent of each other, which overstates the probability of the
    groups that cluster in a household).

    Parameters
    ----------
    person_share : array-like
        Share of the persons that belong to the group.
    household_size : float or array-like
        Mean number of persons of the households.

    Returns
    -------
    numpy.ndarray
        Probability between 0 and 1; missing shares stay missing.

    Examples
    --------
    >>> household_group_probability([0.0, 0.5, 1.0], 2.0).tolist()
    [0.0, 0.75, 1.0]
    """
    share = np.clip(np.asarray(person_share, dtype=float), 0.0, 1.0)
    return 1.0 - (1.0 - share) ** np.asarray(household_size, dtype=float)


def combine_group_probabilities(*probabilities: np.ndarray) -> np.ndarray:
    """Probability of belonging to at least one of several independent groups.

    Parameters
    ----------
    *probabilities : numpy.ndarray
        Probability of each group, same length.

    Returns
    -------
    numpy.ndarray
        ``1 - prod(1 - p)``. A missing probability counts as zero.

    Examples
    --------
    >>> combine_group_probabilities(np.array([0.5]), np.array([0.5])).tolist()
    [0.75]
    """
    stacked = np.nan_to_num(np.asarray(probabilities, dtype=float), nan=0.0)
    return 1.0 - np.prod(1.0 - stacked, axis=0)


def draw_group(probability: np.ndarray, seed: int = 0) -> np.ndarray:
    """Draw the membership of each household in a group.

    Parameters
    ----------
    probability : numpy.ndarray
        Probability of each household (between 0 and 1).
    seed : int
        Seed of the draw.

    Returns
    -------
    numpy.ndarray of bool

    Examples
    --------
    >>> draw_group(np.array([0.0, 1.0])).tolist()
    [False, True]
    """
    p = np.nan_to_num(np.asarray(probability, dtype=float), nan=0.0)
    return np.random.default_rng(seed).random(p.shape) < p


def draw_by_shares(
    geoid: pd.Series, assignment: pd.DataFrame, column: str = "tariff_id", seed: int = 0
) -> pd.Series:
    """Draw for each dwelling one category of the shares of its tract.

    A tract can be served by more than one company; the table of shares gives the
    proportion of its households in each. Each dwelling takes one category with that
    probability, so the aid that depends on the company can be given to whole
    households.

    Parameters
    ----------
    geoid : pandas.Series
        Tract of each dwelling.
    assignment : pandas.DataFrame
        One row per tract and category with ``GEOID``, the category in ``column`` and
        ``share`` (they are normalized within each tract).
    column : str
        Name of the column with the category.
    seed : int
        Seed of the draw.

    Returns
    -------
    pandas.Series
        Category of each dwelling (same index as ``geoid``); an empty string for the
        dwellings whose tract is not in the table.

    Examples
    --------
    >>> table = pd.DataFrame({
    ...     "GEOID": ["a", "a", "b"], "tariff_id": ["x", "y", "z"],
    ...     "share": [1.0, 0.0, 1.0]})
    >>> draw_by_shares(pd.Series(["a", "b", "c"]), table).tolist()
    ['x', 'z', '']
    """
    rng = np.random.default_rng(seed)
    draw = rng.random(len(geoid))
    out = np.full(len(geoid), "", dtype=object)
    position = pd.Series(np.arange(len(geoid)), index=geoid.index)
    shares = assignment.groupby("GEOID")
    for tract, rows in position.groupby(geoid.to_numpy()):
        if tract not in shares.groups:
            continue
        group = assignment.loc[shares.groups[tract]]
        cum = group["share"].to_numpy(dtype=float).cumsum()
        if cum[-1] <= 0:
            continue
        cum = cum / cum[-1]
        which = np.minimum(
            np.searchsorted(cum, draw[rows.to_numpy()], side="right"), len(cum) - 1
        )
        out[rows.to_numpy()] = group[column].to_numpy()[which]
    return pd.Series(out, index=geoid.index)


def rural_loan_probability(
    income: np.ndarray,
    weight: np.ndarray,
    area: np.ndarray,
    eligible_area_share: np.ndarray,
    owner: np.ndarray,
    mobile: np.ndarray,
    income_share: float = 0.5,
) -> np.ndarray:
    """Probability that a household can take the repair loan of the rural program.

    The section 504 loan of the Department of Agriculture is for owners who live in
    the home, with an income that does not exceed the very low income limit of the
    county, in an eligible rural area; a manufactured home gets loans only to remove
    hazards, not for general improvements. The very low income limit is approximated
    by ``income_share`` of the weighted median income of the households of the area
    (the published limit depends on the county and on the size of the household).
    The probability is the share of the households of the tract that live in an
    eligible area, times 1 for an owner of a home that is not manufactured whose
    income is under the limit, and 0 otherwise. Credit history, assets and the
    capacity to repay are not modeled.

    Parameters
    ----------
    income, weight : numpy.ndarray
        Yearly income and weight of each household.
    area : numpy.ndarray
        Area of each household whose median sets the limit (for example the county).
    eligible_area_share : numpy.ndarray
        Share of the households of the tract of each household in an eligible area.
    owner, mobile : numpy.ndarray
        Boolean: the household owns its home; the home is a manufactured home.
    income_share : float
        Share of the median income of the area that is the limit.

    Returns
    -------
    numpy.ndarray
        Probability between 0 and 1 for each household.

    Examples
    --------
    >>> rural_loan_probability(
    ...     np.array([10.0, 10.0, 100.0, 10.0]), np.ones(4), np.array(["a"] * 4),
    ...     np.array([1.0, 1.0, 1.0, 0.5]), np.array([True, False, True, True]),
    ...     np.array([False, False, False, False]), income_share=1.0).tolist()
    [1.0, 0.0, 0.0, 0.5]
    """
    frame = pd.DataFrame(
        {
            "income": np.asarray(income, float),
            "weight": np.asarray(weight, float),
            "area": np.asarray(area),
        }
    )

    def median(group: pd.DataFrame) -> float:
        order = np.argsort(group["income"].to_numpy())
        cumulative = np.cumsum(group["weight"].to_numpy()[order])
        return float(
            group["income"].to_numpy()[order][
                np.searchsorted(cumulative, 0.5 * cumulative[-1])
            ]
        )

    medians = frame.groupby("area").apply(median, include_groups=False)
    limit = frame["area"].map(medians).to_numpy(float) * income_share
    under = frame["income"].to_numpy() <= limit
    ok = under & np.asarray(owner, bool) & ~np.asarray(mobile, bool)
    return np.where(ok, np.asarray(eligible_area_share, float), 0.0)


def federal_rebate(
    income: np.ndarray,
    weight: np.ndarray,
    area: np.ndarray,
    gross_cost: np.ndarray,
    net_cost: np.ndarray,
    technology: str,
    rules: pd.DataFrame,
    whole_home_saving: np.ndarray | None = None,
) -> np.ndarray:
    """Federal home energy rebate of each household, if the programs were in force.

    Two programs of the Inflation Reduction Act are applied. The rebate for
    high-efficiency electric homes pays a share of the project cost up to a cap per
    measure: all of it for a household with an income under 80 percent of the median
    of its area, half of it from 80 to 150 percent, and nothing above. The whole-home
    rebate pays a share of the cost that depends on the modeled saving of the whole
    home (20 percent or more), with a larger amount for an income under 80 percent of
    the median. The two cannot be combined for the same upgrade, so the household
    gets the larger one. The rebate cannot exceed the cost that is still to be paid
    after the other aid. The median of the area is approximated by the weighted median
    income of the households of the area (the published one depends on the size of the
    household), so the result is an approximation of the eligibility.

    Parameters
    ----------
    income, weight : numpy.ndarray
        Yearly income and weight of each household; a missing income gets no rebate.
    area : numpy.ndarray
        Area of each household whose median sets the limits (for example the county).
    gross_cost, net_cost : numpy.ndarray
        Cost of the measure before aid and after the aid already counted.
    technology : str
        ``"heat_pump"`` or ``"envelope"`` (rows of the table ``policy_rules``).
    rules : pandas.DataFrame
        Table ``policy_rules`` with the rows ``federal_rebate_*``.
    whole_home_saving : numpy.ndarray or None
        Share of the energy of the whole home that the measure saves. With ``None``
        only the rebate for high-efficiency electric homes applies.

    Returns
    -------
    numpy.ndarray
        Rebate in dollars of each household (zero where it does not apply).

    Raises
    ------
    ValueError
        If the technology has no rows in the table.

    Examples
    --------
    >>> rules = pd.DataFrame({
    ...     "year": 2026,
    ...     "instrument": ["federal_rebate_low_income",
    ...                    "federal_rebate_moderate_income"],
    ...     "technology": "heat_pump", "rate": [1.0, 0.5], "cap_usd": 8000.0})
    >>> federal_rebate(
    ...     np.array([10.0, 20.0, 100.0]), np.ones(3), np.array(["a"] * 3),
    ...     np.array([12000.0] * 3), np.array([12000.0] * 3), "heat_pump",
    ...     rules).tolist()
    [8000.0, 6000.0, 0.0]

    References
    ----------
    42 U.S.C. 18795 and 18795a (sections 50121 and 50122 of the Inflation Reduction
    Act).
    """
    rows = rules[rules["year"] == 2026]

    def row(instrument: str) -> tuple[float, float]:
        found = rows[
            (rows["instrument"] == instrument) & (rows["technology"] == technology)
        ]
        if found.empty:
            return 0.0, 0.0
        return float(found["rate"].iloc[0]), float(found["cap_usd"].iloc[0])

    low_rate, low_cap = row("federal_rebate_low_income")
    mod_rate, mod_cap = row("federal_rebate_moderate_income")
    if low_cap == 0.0 and mod_cap == 0.0:
        raise ValueError(f"no federal rebate rows for technology {technology!r}")
    frame = pd.DataFrame(
        {
            "income": np.asarray(income, float),
            "weight": np.asarray(weight, float),
            "area": np.asarray(area),
        }
    )
    known = frame["income"].notna()

    def median(group: pd.DataFrame) -> float:
        group = group[group["income"].notna()]
        order = np.argsort(group["income"].to_numpy())
        cumulative = np.cumsum(group["weight"].to_numpy()[order])
        return float(
            group["income"].to_numpy()[order][
                np.searchsorted(cumulative, 0.5 * cumulative[-1])
            ]
        )

    medians = frame.groupby("area").apply(median, include_groups=False)
    ratio = (frame["income"] / frame["area"].map(medians)).to_numpy(float)
    low = known.to_numpy() & (ratio < 0.8)
    moderate = known.to_numpy() & (ratio >= 0.8) & (ratio < 1.5)
    gross = np.asarray(gross_cost, float)
    rebate = np.where(
        low,
        np.minimum(low_cap, low_rate * gross),
        np.where(moderate, np.minimum(mod_cap, mod_rate * gross), 0.0),
    )
    if whole_home_saving is not None:
        saving = np.asarray(whole_home_saving, float)
        for suffix, mask in (("", ~low), ("_low_income", low)):
            share, cap = np.zeros(len(gross)), np.zeros(len(gross))
            for level, lower, upper in (("20_35", 0.20, 0.35), ("35", 0.35, np.inf)):
                r, c = row(f"federal_rebate_homes_{level}{suffix}")
                inside = (saving >= lower) & (saving < upper) & mask
                share = np.where(inside, r, share)
                cap = np.where(inside, c, cap)
            rebate = np.maximum(rebate, np.minimum(cap, share * gross))
    return np.minimum(rebate, np.maximum(np.asarray(net_cost, float), 0.0))
