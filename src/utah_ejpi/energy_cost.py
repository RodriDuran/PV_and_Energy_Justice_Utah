"""Cost of the energy a dwelling consumes, from tariff tables.

A *tariff* is the schedule of prices, charges, adjustments and taxes that a
utility or a jurisdiction applies; a *bill* is the result of applying it to the
quantity consumed in one month. This module keeps the two apart: the tariffs
are data (tables loaded from files, one row per component and period of
validity) and the code contains no price, rate or tax. Another state or another
year is a different file.

Three tables describe the inputs:

``tariff_components``
    Components of a utility tariff: fixed charges, tiered energy charges, a
    minimum bill and percentage adjustments applied on other components.
``tax_components``
    Taxes of a jurisdiction (city or county), as percentages on the bill
    subtotal or on other taxes. Taxes depend on where the household lives, not
    on who sells the energy.
``tract_tariff_assignment``
    Utility and tax jurisdiction of each census tract and energy type, with the
    share of the tract's households when a tract has more than one.

The layout of the energy charges follows the rate records of the public
OpenEI Utility Rate Database (``openei_urdb``): tiers inside periods, a fixed
charge with its unit and a minimum charge. The percentage adjustments and the
taxes are not in that database and are added here. ``urdb_record_to_tariff``
converts a record of that database into the first table.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from utah_ejpi.utils import TableContract, validate_table

__all__ = [
    "ASSIGNMENT_CONTRACT",
    "TARIFF_CONTRACT",
    "TAX_CONTRACT",
    "aggregate_tract_cost",
    "assignment_in_force",
    "compute_dwelling_bills",
    "eia_average_tariffs",
    "monthly_bill",
    "parse_months",
    "read_assignment_table",
    "read_eia861_residential_sales",
    "read_tariff_table",
    "read_tax_table",
    "urdb_record_to_tariff",
    "validate_tariff_table",
]

KINDS = ("fixed", "energy_tier", "minimum", "percent")
MONEY_UNITS = ("usd_per_month", "usd_per_year")
ENERGY_UNITS = ("usd_per_kwh", "usd_per_dth", "usd_per_therm", "usd_per_gallon")
ASSIGNMENT_TIERS = ("real_tariff", "eia_average", "state_average")
SUBTOTAL = "subtotal"

_STR_COLUMNS = (
    "component_id",
    "kind",
    "valid_from",
    "valid_to",
    "customer_class",
    "months",
    "unit",
    "base",
    "source",
    "evidence_url",
)
_NUM_COLUMNS = ("tier_from", "tier_to", "value", "order")


def _contract(name: str, id_column: str, energy_type: bool) -> TableContract:
    columns = {id_column: "str", **dict.fromkeys(_STR_COLUMNS, "str")}
    columns.update(dict.fromkeys(("tier_from", "tier_to", "value"), "float"))
    columns["order"] = "int"
    if energy_type:
        columns["energy_type"] = "str"
    key = (
        id_column,
        "energy_type",
        "component_id",
        "valid_from",
        "customer_class",
        "months",
    )
    return TableContract(name, (*key, "tier_from"), columns, (_check_tariff_rows,))


def _check_assignment(df: pd.DataFrame) -> list[str]:
    out = []
    sums = df.groupby(["GEOID", "energy_type"])["share"].sum().sub(1.0).abs()
    if (sums > 1e-6).any():
        out.append(f"share does not add to 1 in {int((sums > 1e-6).sum())} tracts")
    if ((df["share"] < 0) | (df["share"] > 1)).any():
        out.append("share outside [0, 1]")
    bad = sorted(set(df["tier"]) - set(ASSIGNMENT_TIERS))
    if bad:
        out.append(f"unknown assignment tier: {bad}")
    return out


def _check_tariff_rows(df: pd.DataFrame) -> list[str]:
    """Return the structural problems of a tariff or tax table."""
    problems: list[str] = []
    bad_kind = sorted(set(df["kind"]) - set(KINDS))
    if bad_kind:
        problems.append(f"unknown kind: {bad_kind}")
    for kind, units in (
        ("fixed", MONEY_UNITS),
        ("minimum", MONEY_UNITS),
        ("energy_tier", ENERGY_UNITS),
        ("percent", ("fraction",)),
    ):
        sub = df[df["kind"] == kind]
        wrong = sorted(set(sub["unit"]) - set(units))
        if wrong:
            problems.append(f"unit {wrong} not allowed for kind {kind}")
    for col in ("valid_from", "valid_to"):
        parsed = pd.to_datetime(df[col].replace("", pd.NA), errors="coerce")
        if (parsed.isna() & df[col].ne("")).any():
            problems.append(f"{col} has values that are not ISO dates")
    try:
        for spec in df["months"].unique():
            parse_months(spec)
    except ValueError as exc:
        problems.append(str(exc))
    id_col = "tariff_id" if "tariff_id" in df.columns else "jurisdiction_id"
    group = [id_col, "component_id", "valid_from", "customer_class", "months"]
    for keys, g in df[df["kind"] == "energy_tier"].groupby(group):
        g = g.sort_values("tier_from")
        starts = g["tier_from"].to_numpy()
        ends = g["tier_to"].to_numpy()
        if starts[0] != 0 or (len(g) > 1 and not np.array_equal(ends[:-1], starts[1:])):
            problems.append(f"tiers of {keys[:2]} are not contiguous from zero")
        if len(g) > 1 and np.isnan(ends[:-1]).any():
            problems.append(f"open tier before the last one in {keys[:2]}")
    problems.extend(_check_percent_bases(df, id_col))
    return problems


def _check_percent_bases(df: pd.DataFrame, id_col: str) -> list[str]:
    problems = []
    for owner, g in df.groupby(id_col):
        order = g.groupby("component_id")["order"].agg(["min", "max"])
        if (order["min"] != order["max"]).any():
            problems.append(f"{owner}: a component has more than one order")
        for _, row in g[g["kind"] == "percent"].iterrows():
            for ref in [b for b in row["base"].split(";") if b]:
                if ref == SUBTOTAL:
                    continue
                if ref not in order.index:
                    problems.append(f"{owner}: base {ref} of {row['component_id']}")
                elif order.loc[ref, "max"] >= row["order"]:
                    problems.append(
                        f"{owner}: {row['component_id']} must come after its base {ref}"
                    )
    return problems


TARIFF_CONTRACT = _contract("tariff_components", "tariff_id", True)
TAX_CONTRACT = _contract("tax_components", "jurisdiction_id", True)
ASSIGNMENT_CONTRACT = TableContract(
    "tract_tariff_assignment",
    ("GEOID", "energy_type", "tariff_id", "jurisdiction_id", "tier"),
    {
        "GEOID": "str",
        "energy_type": "str",
        "tariff_id": "str",
        "jurisdiction_id": "str",
        "share": "float",
        "tier": "str",
    },
    (_check_assignment,),
)


def parse_months(spec: str) -> list[int]:
    """Expand a month specification into month numbers.

    Parameters
    ----------
    spec : str
        ``"all"``, or tokens separated by ``;`` where each token is a month
        (``"6"``) or a range (``"6-9"``; a range may wrap the year, ``"10-5"``).

    Returns
    -------
    list of int
        Sorted month numbers from 1 to 12.

    Raises
    ------
    ValueError
        If a token is not a month or a range of months.

    Examples
    --------
    >>> parse_months("10-5")
    [1, 2, 3, 4, 5, 10, 11, 12]
    >>> parse_months("6;8")
    [6, 8]
    """
    if spec.strip().lower() == "all":
        return list(range(1, 13))
    months: set[int] = set()
    for token in spec.split(";"):
        m = re.fullmatch(r"\s*(\d{1,2})(?:\s*-\s*(\d{1,2}))?\s*", token)
        if not m:
            raise ValueError(f"invalid month specification: {spec!r}")
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        if not (1 <= a <= 12 and 1 <= b <= 12):
            raise ValueError(f"month outside 1-12 in: {spec!r}")
        months.update(range(a, b + 1) if a <= b else [*range(a, 13), *range(1, b + 1)])
    return sorted(months)


def _read(path: str | Path, contract: TableContract) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    for col in _NUM_COLUMNS:
        df[col] = pd.to_numeric(df[col].mask(df[col] == ""))
    df["tier_from"] = df["tier_from"].fillna(0.0)
    df["order"] = df["order"].astype(int)
    return validate_table(df, contract)


def read_tariff_table(path: str | Path) -> pd.DataFrame:
    """Read and check a table of tariff components.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns of ``TARIFF_CONTRACT``. Empty cells are
        allowed in ``valid_to``, ``tier_to``, ``base`` and the text columns; an
        empty ``tier_from`` is read as zero.

    Returns
    -------
    pandas.DataFrame
        The table, with numeric columns converted.

    Raises
    ------
    ValueError
        If the table does not satisfy the contract; the message lists every
        problem.
    """
    return _read(path, TARIFF_CONTRACT)


def read_tax_table(path: str | Path) -> pd.DataFrame:
    """Read and check a table of tax components.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns of ``TAX_CONTRACT``.

    Returns
    -------
    pandas.DataFrame
        The table, with numeric columns converted.

    Raises
    ------
    ValueError
        If the table does not satisfy the contract.
    """
    return _read(path, TAX_CONTRACT)


def read_assignment_table(path: str | Path) -> pd.DataFrame:
    """Read and check the assignment of tariffs and jurisdictions to tracts.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns of ``ASSIGNMENT_CONTRACT``.

    Returns
    -------
    pandas.DataFrame
        The table; the shares of each tract and energy type add to one.

    Raises
    ------
    ValueError
        If the table does not satisfy the contract.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df["share"] = pd.to_numeric(df["share"])
    return validate_table(df, ASSIGNMENT_CONTRACT)


def assignment_in_force(
    assignment: pd.DataFrame,
    fallback: pd.DataFrame,
    tariff: pd.DataFrame,
    date: str,
) -> pd.DataFrame:
    """Keep the tariffs of an assignment that exist on a date, else use a fallback.

    A tract and energy type whose assignment includes a tariff with no row in force
    on ``date`` takes all its rows from ``fallback`` (the assignment of the period
    that contains ``date``); the other tracts keep their rows. This prices the
    consumption of one year with the tariffs of another year while the service
    territories stay those of the first year wherever their tariffs still exist.

    Parameters
    ----------
    assignment : pandas.DataFrame
        Assignment table (``ASSIGNMENT_CONTRACT``) to keep where it is in force.
    fallback : pandas.DataFrame
        Assignment table used for the tracts that are not in force on ``date``.
    tariff : pandas.DataFrame
        Tariff table (``TARIFF_CONTRACT``) with ``valid_from`` and ``valid_to``
        (empty ``valid_to`` means still in force).
    date : str
        Date in ISO format.

    Returns
    -------
    pandas.DataFrame
        Assignment table with the columns of ``assignment``. The attribute
        ``replaced`` holds the number of tract and energy type pairs taken from the
        fallback.

    Raises
    ------
    ValueError
        If a tract that must be replaced is missing from ``fallback``.

    Examples
    --------
    >>> a = pd.DataFrame({"GEOID": ["1", "2"], "energy_type": ["electricity"] * 2,
    ...                   "tariff_id": ["old", "keep"], "share": [1.0, 1.0]})
    >>> f = pd.DataFrame({"GEOID": ["1"], "energy_type": ["electricity"],
    ...                   "tariff_id": ["new"], "share": [1.0]})
    >>> t = pd.DataFrame({"tariff_id": ["old", "keep", "new"],
    ...                   "valid_from": ["2018-01-01"] * 3,
    ...                   "valid_to": ["2018-12-31", "", ""]})
    >>> assignment_in_force(a, f, t, "2026-11-18")["tariff_id"].tolist()
    ['new', 'keep']
    """
    stamp = pd.Timestamp(date)
    start = pd.to_datetime(tariff["valid_from"])
    end = pd.to_datetime(tariff["valid_to"].replace("", pd.NA))
    alive = set(
        tariff.loc[(start <= stamp) & (end.isna() | (stamp <= end)), "tariff_id"]
    )
    keys = ["GEOID", "energy_type"]
    dead = ~assignment["tariff_id"].isin(alive)
    pairs = assignment.loc[dead, keys].drop_duplicates()
    marked = assignment.merge(pairs.assign(_replace=True), on=keys, how="left")
    replace = marked["_replace"].eq(True).to_numpy()
    new = fallback.merge(pairs, on=keys, how="inner")
    missing = len(pairs) - len(new[keys].drop_duplicates())
    if missing:
        raise ValueError(f"{missing} tracts to replace are missing from the fallback")
    out = pd.concat(
        [assignment[~replace], new[assignment.columns]], ignore_index=True
    ).sort_values(keys, kind="stable", ignore_index=True)
    out.attrs["replaced"] = len(pairs)
    return out


def validate_tariff_table(df: pd.DataFrame, kind: str = "tariff") -> pd.DataFrame:
    """Check a tariff or tax table already in memory.

    Parameters
    ----------
    df : pandas.DataFrame
        Table to check.
    kind : {"tariff", "tax"}
        Which contract to apply.

    Returns
    -------
    pandas.DataFrame
        The same table.

    Raises
    ------
    ValueError
        If the table does not satisfy the contract.
    """
    return validate_table(df, TARIFF_CONTRACT if kind == "tariff" else TAX_CONTRACT)


def _active(
    table: pd.DataFrame,
    owner_col: str,
    owner: str,
    energy_type: str,
    date: pd.Timestamp,
    month: int,
    customer_class: str,
) -> pd.DataFrame:
    start = pd.to_datetime(table["valid_from"])
    end = pd.to_datetime(table["valid_to"].replace("", pd.NA))
    on_date = (start <= date) & (end.isna() | (date <= end))
    in_month = table["months"].map(lambda s: month in parse_months(s))
    cls = table["customer_class"].isin(["all", customer_class])
    keep = (
        (table[owner_col] == owner)
        & (table["energy_type"] == energy_type)
        & on_date
        & in_month
        & cls
    )
    return table[keep].sort_values(["order", "tier_from"])


def _amounts(
    rows: pd.DataFrame,
    quantity: np.ndarray,
    start: np.ndarray,
    subtotal_is_start: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Evaluate the components of ``rows`` in order.

    ``start`` is the amount already accumulated. The token ``subtotal`` in a
    percentage base means the running total, or ``start`` itself when
    ``subtotal_is_start`` (taxes are charged on the pre-tax subtotal).
    """
    amounts: dict[str, np.ndarray] = {}
    running = start.copy()
    for cid, g in rows.groupby("component_id", sort=False):
        kind = g["kind"].iloc[0]
        if kind in ("fixed", "minimum"):
            val = g["value"].iloc[0]
            if g["unit"].iloc[0] == "usd_per_year":
                val = val / 12.0
            amt = np.full(quantity.shape, val)
            if kind == "minimum":
                amt = np.maximum(val - running, 0.0)
        elif kind == "energy_tier":
            amt = np.zeros(quantity.shape)
            for _, t in g.iterrows():
                top = np.inf if np.isnan(t["tier_to"]) else t["tier_to"]
                width = top - t["tier_from"]
                amt += t["value"] * np.clip(quantity - t["tier_from"], 0, width)
        else:
            row = g.iloc[0]
            base = np.zeros(quantity.shape)
            for ref in [b for b in row["base"].split(";") if b]:
                if ref == SUBTOTAL:
                    base += start if subtotal_is_start else running
                else:
                    base += amounts.get(ref, 0.0)
            amt = row["value"] * base
        amounts[cid] = amt
        running = running + amt
    return amounts, running


def monthly_bill(
    quantity: np.ndarray | pd.Series | float,
    month: int,
    date: str | pd.Timestamp,
    tariff: pd.DataFrame,
    tariff_id: str,
    energy_type: str,
    taxes: pd.DataFrame | None = None,
    jurisdiction_id: str | None = None,
    customer_class: str = "all",
) -> pd.DataFrame:
    """Bill of one billing month for one or more dwellings.

    Parameters
    ----------
    quantity : array-like or float
        Energy consumed in the month, in the unit of the tariff's energy tiers
        (for example kWh, or dekatherms); one value per dwelling.
    month : int
        Billing month, 1 to 12; selects the seasonal components.
    date : str or pandas.Timestamp
        Date the bill is calculated for; selects the rows in force.
    tariff : pandas.DataFrame
        Table of tariff components.
    tariff_id : str
        Tariff to apply.
    energy_type : str
        Energy type of the quantity, for example ``"electricity"``.
    taxes : pandas.DataFrame, optional
        Table of tax components; if omitted no tax is added.
    jurisdiction_id : str, optional
        Jurisdiction whose taxes apply; required when ``taxes`` is given.
    customer_class : str
        Class of the dwelling (``"single_family"``, ``"multi_family"``,
        ``"all"``); rows of class ``"all"`` always apply.

    Returns
    -------
    pandas.DataFrame
        One row per dwelling, one column per component (named by
        ``component_id``) plus ``subtotal`` (before taxes), ``tax`` and
        ``total``.

    Raises
    ------
    ValueError
        If no tariff row is in force for the tariff, date, month and class.

    Examples
    --------
    >>> t = pd.DataFrame({
    ...     "tariff_id": ["a"] * 2, "energy_type": ["electricity"] * 2,
    ...     "component_id": ["fixed", "energy"], "kind": ["fixed", "energy_tier"],
    ...     "valid_from": ["2020-01-01"] * 2, "valid_to": ["", ""],
    ...     "customer_class": ["all"] * 2, "months": ["all"] * 2,
    ...     "tier_from": [0.0, 0.0], "tier_to": [np.nan, np.nan],
    ...     "value": [5.0, 0.1], "unit": ["usd_per_month", "usd_per_kwh"],
    ...     "base": ["", ""], "order": [1, 2], "source": ["", ""],
    ...     "evidence_url": ["", ""]})
    >>> monthly_bill([100.0], 3, "2021-03-01", t, "a", "electricity")["total"].tolist()
    [15.0]
    """
    q = np.atleast_1d(np.asarray(quantity, dtype=float))
    when = pd.Timestamp(date)
    rows = _active(
        tariff, "tariff_id", tariff_id, energy_type, when, month, customer_class
    )
    if rows.empty:
        raise ValueError(
            f"no row of tariff {tariff_id!r} in force on {when.date()} "
            f"for month {month} and class {customer_class!r}"
        )
    amounts, subtotal = _amounts(rows, q, np.zeros(q.shape), False)
    tax = np.zeros(q.shape)
    if taxes is not None:
        if jurisdiction_id is None:
            raise ValueError("jurisdiction_id is required when taxes are given")
        trows = _active(
            taxes, "jurisdiction_id", jurisdiction_id, energy_type, when, month, "all"
        )
        if not trows.empty:
            tax_amounts, after = _amounts(trows, q, subtotal, True)
            amounts.update(tax_amounts)
            tax = after - subtotal
    out = pd.DataFrame(amounts)
    out["subtotal"] = subtotal
    out["tax"] = tax
    out["total"] = subtotal + tax
    return out


def compute_dwelling_bills(
    usage: pd.DataFrame,
    assignment: pd.DataFrame,
    tariff: pd.DataFrame,
    taxes: pd.DataFrame | None,
    year: int | None = None,
    tariff_date: str | None = None,
) -> pd.DataFrame:
    """Annual bill of each representative dwelling of each tract.

    Parameters
    ----------
    usage : pandas.DataFrame
        One row per tract, dwelling type, energy type and month with columns
        ``GEOID``, ``dwelling_id``, ``energy_type``, ``month`` (1 to 12),
        ``quantity`` (in the tariff's unit), ``customer_class`` and ``weight``
        (households represented).
    assignment : pandas.DataFrame
        Table that satisfies ``ASSIGNMENT_CONTRACT``.
    tariff : pandas.DataFrame
        Table of tariff components.
    taxes : pandas.DataFrame or None
        Table of tax components; ``None`` calculates the bill without taxes.
    year : int, optional
        Calendar year to bill: each month uses the rows in force on its first
        day. Use it to reproduce a past year.
    tariff_date : str, optional
        ISO date: every month is billed with the rows in force on that date.
        Use it to estimate the annual cost under the tariff of a given day.
        Exactly one of ``year`` and ``tariff_date`` must be given.

    Returns
    -------
    pandas.DataFrame
        One row per tract, dwelling type, energy type, tariff and jurisdiction
        with ``annual_bill``, ``annual_tax`` and ``weight`` (households times
        the share of the tract assigned to that tariff).

    Raises
    ------
    ValueError
        If a tract in ``usage`` has no assignment, a tariff has no row in
        force, or the choice between ``year`` and ``tariff_date`` is not
        exactly one.
    """
    if (year is None) == (tariff_date is None):
        raise ValueError("give exactly one of year and tariff_date")
    validate_table(assignment, ASSIGNMENT_CONTRACT)
    merged = usage.merge(assignment, on=["GEOID", "energy_type"], how="left")
    if merged["tariff_id"].isna().any():
        missing = merged.loc[merged["tariff_id"].isna(), "GEOID"].unique()
        raise ValueError(f"tracts without assignment: {list(missing[:5])}")
    merged["bill"] = np.nan
    merged["tax"] = np.nan
    group = ["tariff_id", "jurisdiction_id", "energy_type", "month", "customer_class"]
    for (tid, jid, etype, month, cls), idx in merged.groupby(group).groups.items():
        bill = monthly_bill(
            merged.loc[idx, "quantity"].to_numpy(),
            int(month),
            tariff_date or f"{year}-{int(month):02d}-01",
            tariff,
            tid,
            etype,
            taxes,
            jid,
            cls,
        )
        merged.loc[idx, "bill"] = bill["total"].to_numpy()
        merged.loc[idx, "tax"] = bill["tax"].to_numpy()
    merged["weight"] = merged["weight"] * merged["share"]
    keys = [
        "GEOID",
        "dwelling_id",
        "energy_type",
        "tariff_id",
        "jurisdiction_id",
        "tier",
    ]
    out = (
        merged.groupby(keys)
        .agg(
            annual_bill=("bill", "sum"),
            annual_tax=("tax", "sum"),
            weight=("weight", "first"),
        )
        .reset_index()
    )
    return out


def aggregate_tract_cost(bills: pd.DataFrame) -> pd.DataFrame:
    """Household-weighted mean annual bill of each tract and energy type.

    Parameters
    ----------
    bills : pandas.DataFrame
        Output of ``compute_dwelling_bills``.

    Returns
    -------
    pandas.DataFrame
        One row per ``GEOID`` and ``energy_type`` with ``mean_annual_bill``,
        ``mean_annual_tax``, ``households`` (sum of weights) and
        ``share_real_tariff`` (share of households whose bill used a real
        tariff and not an average price).

    Examples
    --------
    >>> b = pd.DataFrame({"GEOID": ["49001000100"] * 2,
    ...     "energy_type": ["electricity"] * 2, "annual_bill": [1000.0, 2000.0],
    ...     "annual_tax": [0.0, 0.0], "weight": [3.0, 1.0],
    ...     "tier": ["real_tariff"] * 2})
    >>> aggregate_tract_cost(b)["mean_annual_bill"].tolist()
    [1250.0]
    """
    b = bills.copy()
    b["w_bill"] = b["annual_bill"] * b["weight"]
    b["w_tax"] = b["annual_tax"] * b["weight"]
    b["w_real"] = b["weight"] * b["tier"].eq("real_tariff")
    g = b.groupby(["GEOID", "energy_type"])
    out = g[["w_bill", "w_tax", "w_real", "weight"]].sum()
    res = pd.DataFrame(
        {
            "mean_annual_bill": out["w_bill"] / out["weight"],
            "mean_annual_tax": out["w_tax"] / out["weight"],
            "households": out["weight"],
            "share_real_tariff": out["w_real"] / out["weight"],
        }
    )
    return res.reset_index()


_URDB_UNITS = {"kWh": "usd_per_kwh"}
_URDB_FIXED_UNITS = {"$/month": 1.0, "$/year": 1.0, "$/day": 365.0 / 12.0}


def _urdb_date(value: object) -> str:
    if isinstance(value, dict):
        value = value.get("$date", "")
        if isinstance(value, dict):
            return ""
    return str(value)[:10] if value else ""


def _urdb_periods_by_month(record: dict) -> dict[int, int]:
    """Period index of each month; fails for rates that vary within the day."""
    weekday = record["energyWeekdaySched"]
    weekend = record.get("energyWeekendSched") or weekday
    out: dict[int, int] = {}
    for m in range(12):
        used = set(weekday[m]) | set(weekend[m])
        if len(used) != 1:
            raise NotImplementedError(
                "time-of-use rates are not supported: the period changes "
                f"within the day or between weekdays and weekends in month {m + 1}"
            )
        out[m + 1] = int(used.pop())
    return out


def urdb_record_to_tariff(
    record: dict,
    tariff_id: str | None = None,
    energy_type: str = "electricity",
) -> pd.DataFrame:
    """Convert a record of the OpenEI Utility Rate Database to tariff rows.

    Parameters
    ----------
    record : dict
        One record of the bulk JSON file (fields ``energyRateStrux``,
        ``energyWeekdaySched``, ``fixedChargeFirstMeter``, ``fixedChargeUnits``,
        ``effectiveDate``, ``rateName`` and others).
    tariff_id : str, optional
        Identifier for the new rows; by default ``"urdb:"`` plus the record
        identifier.
    energy_type : str
        Energy type written in the rows.

    Returns
    -------
    pandas.DataFrame
        Rows that satisfy ``TARIFF_CONTRACT``: a fixed charge, the tiered
        energy charge of each season, the per-kWh adjustment (``adj``) as a
        separate component, and the minimum charge when the record has one.
        The values are those of the registry; they are not compared here with
        the sheets of the utility.

    Raises
    ------
    NotImplementedError
        If the rate changes within the day (time-of-use).
    ValueError
        If a unit of the record is not supported.

    References
    ----------
    OpenEI Utility Rate Database, ``openei_urdb``.

    Examples
    --------
    >>> rec = {"_id": {"$oid": "x1"}, "rateName": "Schedule 1",
    ...        "effectiveDate": {"$date": "2018-01-01T07:00:00Z"},
    ...        "fixedChargeFirstMeter": 6.0, "fixedChargeUnits": "$/month",
    ...        "energyRateStrux": [{"energyRateTiers": [{"max": 400.0,
    ...            "unit": "kWh", "rate": 0.09}, {"unit": "kWh", "rate": 0.11}]}],
    ...        "energyWeekdaySched": [[0] * 24] * 12}
    >>> urdb_record_to_tariff(rec)["component_id"].tolist()
    ['fixed', 'energy', 'energy']
    """
    oid = record.get("_id", {})
    oid = oid.get("$oid") if isinstance(oid, dict) else oid
    tid = tariff_id or f"urdb:{oid}"
    name = str(record.get("rateName", ""))
    cls = "all"
    if re.search(r"multi[ -]?family", name, re.I):
        cls = "multi_family"
    elif re.search(r"single[ -]?family", name, re.I):
        cls = "single_family"
    common = {
        "tariff_id": tid,
        "energy_type": energy_type,
        "valid_from": _urdb_date(record.get("effectiveDate")),
        "valid_to": _urdb_date(record.get("endDate")),
        "customer_class": cls,
        "base": "",
        "source": f"OpenEI Utility Rate Database record {oid}: {name}",
        "evidence_url": str(record.get("sourceReference", "") or ""),
    }
    rows: list[dict] = []

    def money(kind: str, cid: str, value: float, units: str, order: int) -> None:
        if units not in _URDB_FIXED_UNITS:
            raise ValueError(f"unsupported charge unit: {units!r}")
        per = "usd_per_year" if units == "$/year" else "usd_per_month"
        rows.append(
            {
                **common,
                "component_id": cid,
                "kind": kind,
                "months": "all",
                "tier_from": 0.0,
                "tier_to": np.nan,
                "value": float(value) * _URDB_FIXED_UNITS[units],
                "unit": per,
                "order": order,
            }
        )

    fixed = record.get("fixedChargeFirstMeter")
    if fixed is not None:
        money("fixed", "fixed", fixed, record.get("fixedChargeUnits", "$/month"), 1)
    month_period = _urdb_periods_by_month(record)
    for p, period in enumerate(record["energyRateStrux"]):
        months = ";".join(str(m) for m, q in month_period.items() if q == p)
        if not months:
            continue
        start = 0.0
        for tier in period["energyRateTiers"]:
            unit = _URDB_UNITS.get(tier.get("unit", "kWh"))
            if unit is None:
                raise ValueError(f"unsupported energy unit: {tier.get('unit')!r}")
            end = float(tier["max"]) if "max" in tier else np.nan
            for cid, field, order in (("energy", "rate", 2), ("adjustment", "adj", 3)):
                value = float(tier.get(field, 0.0) or 0.0)
                if field == "rate" or value != 0.0:
                    rows.append(
                        {
                            **common,
                            "component_id": cid,
                            "kind": "energy_tier",
                            "months": months,
                            "tier_from": start,
                            "tier_to": end,
                            "value": value,
                            "unit": unit,
                            "order": order,
                        }
                    )
            start = end
    minimum = record.get("minCharge")
    if minimum:
        money("minimum", "minimum", minimum, record.get("minChargeUnits", "$/month"), 4)
    return validate_tariff_table(pd.DataFrame(rows))


def read_eia861_residential_sales(path: str | Path, state: str) -> pd.DataFrame:
    """Read the residential sales of the utilities of one state from EIA-861.

    Parameters
    ----------
    path : path-like
        ``Sales_Ult_Cust_<year>.xlsx`` of the annual survey of electric power
        utilities of the U.S. Energy Information Administration (EIA-861).
    state : str
        USPS code of the state whose sales are kept.

    Returns
    -------
    pandas.DataFrame
        Columns ``year``, ``utility_id``, ``name``, ``part``, ``service_type``,
        ``data_type`` (``O`` observed, ``I`` imputed), ``state``, ``ownership``,
        ``revenue_thousand_usd``, ``sales_mwh`` and ``customers``, one row per
        utility and state.

    Raises
    ------
    ValueError
        If the file does not have the layout of the survey.

    References
    ----------
    U.S. Energy Information Administration, Form EIA-861 annual electric power
    industry report, ``eia_861``.
    """
    raw = pd.read_excel(path, header=None, skiprows=3)
    head = pd.read_excel(path, header=None, skiprows=2, nrows=1).iloc[0]
    if not str(head.iloc[0]).startswith("Data Year") or "Utility Number" not in str(
        head.iloc[1]
    ):
        raise ValueError("unexpected layout of the EIA-861 sales file")
    cols = {
        0: "year",
        1: "utility_id",
        2: "name",
        3: "part",
        4: "service_type",
        5: "data_type",
        6: "state",
        7: "ownership",
        9: "revenue_thousand_usd",
        10: "sales_mwh",
        11: "customers",
    }
    out = raw[list(cols)].rename(columns=cols)
    out = out[out["state"] == state].copy()
    for col in ("revenue_thousand_usd", "sales_mwh", "customers"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["utility_id"] = out["utility_id"].astype(int)
    return out.reset_index(drop=True)


def eia_average_tariffs(
    sales: pd.DataFrame,
    year: int,
    evidence_url: str = "",
    state_id: str | None = None,
) -> pd.DataFrame:
    """Tariff rows that charge each utility's average residential price.

    The average price is the residential revenue divided by the residential
    sales that each utility reports to the EIA. It includes fixed charges, so it
    is a rougher tariff than a real one and is used only where no real tariff
    is available.

    Parameters
    ----------
    sales : pandas.DataFrame
        Output of ``read_eia861_residential_sales``.
    year : int
        Year of the sales; the rows are valid from 1 January to 31 December.
    evidence_url : str
        Address of the source file, written in the ``evidence_url`` column.
    state_id : str, optional
        Identifier of one extra tariff with the average price of all the
        utilities of the table (for example ``"eia2025_state_UT"``); omitted if
        not given.

    Returns
    -------
    pandas.DataFrame
        Rows that satisfy ``TARIFF_CONTRACT`` with one energy tier without limit
        in ``usd_per_kwh``. The identifier of each utility is
        ``"eia<year>_<utility_id>"``. Utilities with no sales or no revenue are
        left out. ``evidence_url`` is the address of the source file.

    Notes
    -----
    The rows that the survey labels ``Adjustment`` (corrections that belong to
    no utility) are left out; a utility that appears in more than one row is
    added up.

    Raises
    ------
    ValueError
        If no utility has sales and revenue.

    Examples
    --------
    >>> s = pd.DataFrame({"utility_id": [1], "name": ["A"], "part": ["A"],
    ...     "service_type": ["Bundled"], "revenue_thousand_usd": [120.0],
    ...     "sales_mwh": [1000.0], "customers": [10.0]})
    >>> eia_average_tariffs(s, 2025)["value"].tolist()
    [0.12]
    """
    d = sales[
        (sales["service_type"] == "Bundled")
        & (sales["sales_mwh"] > 0)
        & (sales["revenue_thousand_usd"] > 0)
        & ~sales["name"].astype(str).str.startswith("Adjustment")
    ]
    d = d.groupby(["utility_id", "name"], as_index=False)[
        ["revenue_thousand_usd", "sales_mwh"]
    ].sum()
    if d.empty:
        raise ValueError("no utility with residential sales and revenue")
    base = {
        "energy_type": "electricity",
        "component_id": "average_price",
        "kind": "energy_tier",
        "valid_from": f"{year}-01-01",
        "valid_to": f"{year}-12-31",
        "customer_class": "all",
        "months": "all",
        "tier_from": 0.0,
        "tier_to": np.nan,
        "unit": "usd_per_kwh",
        "base": "",
        "order": 1,
        "evidence_url": evidence_url,
    }
    rows = [
        {
            **base,
            "tariff_id": f"eia{year}_{int(r.utility_id)}",
            "value": r.revenue_thousand_usd / r.sales_mwh,
            "source": f"EIA-861 {year} residential revenue over sales: {r.name}",
        }
        for r in d.itertuples()
    ]
    if state_id:
        rows.append(
            {
                **base,
                "tariff_id": state_id,
                "value": d["revenue_thousand_usd"].sum() / d["sales_mwh"].sum(),
                "source": f"EIA-861 {year} residential revenue over sales (state)",
            }
        )
    cols = list(TARIFF_CONTRACT.columns)
    return validate_tariff_table(pd.DataFrame(rows)[cols])
