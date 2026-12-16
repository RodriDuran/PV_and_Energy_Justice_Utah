"""Bill of a household with rooftop panels: purchases, exports and the credit.

A household with panels buys from the grid what its panels do not cover in an hour and
exports what they produce in excess. The energy bought is billed with the tariff of the
household (its tiers depend on the energy bought in the month). The energy exported
earns a credit under the rule of the company of the household: a price per exported
kWh (a few companies credit a kWh for each kWh, at the retail price). The credit lowers
the energy charges of the month, not the fixed charge; the part of the credit that the
month does not use is carried to the next month of the year and what is left at the end
of the year is lost.

The rules live in a table (``export_rules``) with their dates, so no price is written in
the code. The netting of purchases and exports is done in each hour of the series that
is given (hourly series; some rules net every 15 minutes, which this resolution
cannot see, so the self-consumption of the hour is slightly overstated).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .energy_cost import monthly_bill, parse_months

__all__ = [
    "EXPORT_COLUMNS",
    "active_rule",
    "annual_bill_with_generation",
    "annual_bills_with_generation",
    "hourly_balance",
    "monthly_balance",
    "net_monthly_payments",
    "read_export_rules",
]

EXPORT_COLUMNS = (
    "rule_id",
    "territory",
    "valid_from",
    "valid_to",
    "months",
    "credit_kind",
    "value",
    "expiry_month",
    "source",
    "evidence_url",
)
_CREDIT_KINDS = ("usd_per_kwh", "kwh_for_kwh")


def read_export_rules(path: str | Path) -> pd.DataFrame:
    r"""Read and check a table of export credit rules.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with the columns of ``EXPORT_COLUMNS``.

    Returns
    -------
    pandas.DataFrame
        The table with ``value`` and ``expiry_month`` as numbers.

    Raises
    ------
    ValueError
        If a column is missing, a credit kind is unknown, a date or a month
        specification is not valid, or the rows of one rule overlap in a month.

    Examples
    --------
    >>> import tempfile, os
    >>> row = dict.fromkeys(EXPORT_COLUMNS, "")
    >>> row.update(rule_id="r", territory="t", valid_from="2018-01-01", months="all",
    ...            credit_kind="usd_per_kwh", value="0.05", expiry_month="3")
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = os.path.join(d, "rules.csv")
    ...     pd.DataFrame([row]).to_csv(f, index=False)
    ...     read_export_rules(f)["value"].tolist()
    [0.05]
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in EXPORT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["value"] = pd.to_numeric(df["value"], errors="raise")
    df["expiry_month"] = pd.to_numeric(df["expiry_month"], errors="raise")
    problems: list[str] = []
    bad = sorted(set(df["credit_kind"]) - set(_CREDIT_KINDS))
    if bad:
        problems.append(f"unknown credit_kind: {bad}")
    for col in ("valid_from", "valid_to"):
        parsed = pd.to_datetime(df[col].replace("", pd.NA), errors="coerce")
        if (parsed.isna() & df[col].ne("")).any():
            problems.append(f"{col} has values that are not ISO dates")
    for rule, group in df.groupby("rule_id"):
        seen: list[int] = []
        for spec in group["months"]:
            seen += parse_months(spec)
        if len(seen) != len(set(seen)):
            problems.append(f"{rule}: months overlap")
    if problems:
        raise ValueError("; ".join(problems))
    return df


def active_rule(
    rules: pd.DataFrame, territory: str, date: str, default_territory: str | None = None
) -> pd.DataFrame:
    """Rows of the rule in force for a territory on a date.

    Parameters
    ----------
    rules : pandas.DataFrame
        Table read with :func:`read_export_rules`.
    territory : str
        Tariff identifier of the company of the household.
    date : str
        ISO date.
    default_territory : str, optional
        Territory whose rule is used when ``territory`` has none in force (the rule
        of the main company of the state, declared as an assumption).

    Returns
    -------
    pandas.DataFrame
        The rows of the rule (one per season); empty if there is none.

    Examples
    --------
    >>> r = pd.DataFrame({
    ...     "rule_id": ["a"], "territory": ["t"], "valid_from": ["2018-01-01"],
    ...     "valid_to": [""], "months": ["all"]})
    >>> len(active_rule(r, "t", "2018-05-01")), len(active_rule(r, "u", "2018-05-01"))
    (1, 0)
    """
    when = pd.Timestamp(date)
    start = pd.to_datetime(rules["valid_from"])
    end = pd.to_datetime(rules["valid_to"].replace("", pd.NA))
    live = rules[(start <= when) & (end.isna() | (end >= when))]
    own = live[live["territory"] == territory]
    if own.empty and default_territory is not None:
        own = live[live["territory"] == default_territory]
    return own


def hourly_balance(
    load_kwh: np.ndarray, generation_kwh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Energy bought from and exported to the grid in each hour.

    Parameters
    ----------
    load_kwh, generation_kwh : numpy.ndarray
        Consumption of the household and generation of its panels in each hour (kWh,
        non-negative, same length).

    Returns
    -------
    tuple of numpy.ndarray
        ``(purchased, exported)``: ``max(load - generation, 0)`` and
        ``max(generation - load, 0)``.

    Raises
    ------
    ValueError
        If the series differ in length or have negative values.

    Examples
    --------
    >>> p, e = hourly_balance(np.array([2.0, 1.0]), np.array([1.0, 3.0]))
    >>> p.tolist(), e.tolist()
    ([1.0, 0.0], [0.0, 2.0])
    """
    load = np.asarray(load_kwh, dtype=float)
    gen = np.asarray(generation_kwh, dtype=float)
    if load.shape != gen.shape:
        raise ValueError("load and generation must have the same length")
    if (load < 0).any() or (gen < 0).any():
        raise ValueError("load and generation must not be negative")
    return np.maximum(load - gen, 0.0), np.maximum(gen - load, 0.0)


def monthly_balance(
    load_kwh: np.ndarray, generation_kwh: np.ndarray, month_of_hour: np.ndarray
) -> pd.DataFrame:
    """Energy bought and exported in each month.

    Parameters
    ----------
    load_kwh, generation_kwh : numpy.ndarray
        Hourly series (see :func:`hourly_balance`).
    month_of_hour : numpy.ndarray
        Month, 1 to 12, of each hour.

    Returns
    -------
    pandas.DataFrame
        Twelve rows (months 1 to 12) with ``purchased``, ``exported``, ``load`` and
        ``generation`` in kWh.

    Examples
    --------
    >>> m = monthly_balance(
    ...     np.array([2.0, 1.0]), np.array([1.0, 3.0]), np.array([1, 2]))
    >>> m.loc[1, "purchased"], m.loc[2, "exported"]
    (1.0, 2.0)
    """
    purchased, exported = hourly_balance(load_kwh, generation_kwh)
    month = np.asarray(month_of_hour, dtype=int)
    frame = pd.DataFrame(
        {
            "purchased": purchased,
            "exported": exported,
            "load": np.asarray(load_kwh, dtype=float),
            "generation": np.asarray(generation_kwh, dtype=float),
            "month": month,
        }
    )
    return frame.groupby("month").sum().reindex(range(1, 13), fill_value=0.0)


def net_monthly_payments(
    fixed: np.ndarray,
    variable: np.ndarray,
    tax_rate: np.ndarray,
    credit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | float]:
    """Monthly payment after the credit, carrying the unused credit through the year.

    The credit of a month, plus what was carried, lowers the variable part of the bill
    (the energy charges); the fixed charge is always paid. The taxes are those of the
    net subtotal. What is left at the end of the year is lost.

    Parameters
    ----------
    fixed, variable : numpy.ndarray
        Fixed and variable part of the bill of each month, before taxes: 12 values or
        an array of shape (households, 12).
    tax_rate : numpy.ndarray
        Taxes over the subtotal in each month (same shape; fraction).
    credit : numpy.ndarray
        Credit earned in each month, in dollars (same shape).

    Returns
    -------
    tuple
        The payment of each month (same shape) and the credit lost at the end of the
        year (one value, or one per household).

    Examples
    --------
    >>> pay, lost = net_monthly_payments(
    ...     np.full(12, 10.0), np.full(12, 5.0), np.zeros(12),
    ...     np.array([20.0] + [0.0] * 11))
    >>> pay[:3].tolist(), float(lost)
    ([10.0, 10.0, 10.0], 0.0)
    """
    fixed = np.asarray(fixed, dtype=float)
    variable = np.asarray(variable, dtype=float)
    tax_rate = np.asarray(tax_rate, dtype=float)
    credit = np.asarray(credit, dtype=float)
    pay = np.zeros(variable.shape)
    carry = np.zeros(variable.shape[:-1])
    for i in range(12):
        available = carry + credit[..., i]
        used = np.minimum(available, variable[..., i])
        carry = available - used
        subtotal = fixed[..., i] + variable[..., i] - used
        pay[..., i] = subtotal * (1.0 + tax_rate[..., i])
    return pay, carry


def _rule_for_month(
    rules: pd.DataFrame,
    tariff_id: str,
    when: pd.Timestamp,
    month: int,
    default_territory: str | None,
):
    """Row of the export rule in force for a tariff in a month, or ``None``."""
    rows = active_rule(rules, tariff_id, str(when.date()), default_territory)
    for row in rows.itertuples():
        if month in parse_months(row.months):
            return row
    return None


def annual_bills_with_generation(
    load_kwh: np.ndarray,
    generation_kwh: np.ndarray,
    month_of_hour: np.ndarray,
    tariff: pd.DataFrame,
    tariff_id: str,
    rules: pd.DataFrame,
    year: int,
    taxes: pd.DataFrame | None = None,
    jurisdiction_id: str | None = None,
    customer_class: str = "all",
    default_territory: str | None = None,
    tariff_date: str | None = None,
) -> dict[str, np.ndarray]:
    """Electricity bills of many households with panels that share a tariff.

    All the households have the same tariff, tax jurisdiction and class, so each month
    is billed with one call to :func:`utah_ejpi.energy_cost.monthly_bill`.

    Parameters
    ----------
    load_kwh, generation_kwh : numpy.ndarray
        Hourly consumption and generation, shape (households, hours), in kWh.
    month_of_hour : numpy.ndarray
        Month, 1 to 12, of each hour (length ``hours``).
    tariff, taxes : pandas.DataFrame
        Tariff and tax tables (see :func:`utah_ejpi.energy_cost.monthly_bill`).
    tariff_id : str
        Tariff of the households; it is also the territory of their export rule.
    rules : pandas.DataFrame
        Table read with :func:`read_export_rules`.
    year : int
        Year to bill; each month uses the rows in force on its first day.
    jurisdiction_id : str, optional
        Jurisdiction of the taxes; required when ``taxes`` is given.
    customer_class : str
        Class of the dwellings.
    default_territory : str, optional
        Territory whose export rule applies when the company has none.
    tariff_date : str, optional
        ISO date. If given, the tariff rows and the export rule in force on this date
        are used in every month (the seasons still follow the month), as in the bills
        of a reference date; ``year`` is then ignored.

    Returns
    -------
    dict of numpy.ndarray
        ``purchased``, ``exported`` and ``credit`` (kWh, kWh and dollars earned),
        ``payment`` (the bill of each month after the credit, taxes included) and
        ``bill_without_panels``, all of shape (households, 12); and ``lost_credit``
        (dollars lost at the end of the year, one per household).

    Raises
    ------
    ValueError
        If no export rule is in force for the territory in a month in which a
        household exports energy, and there is no default territory.

    Examples
    --------
    >>> t = pd.DataFrame({
    ...     "tariff_id": ["a"] * 2, "energy_type": ["electricity"] * 2,
    ...     "component_id": ["customer_charge", "energy"],
    ...     "kind": ["fixed", "energy_tier"], "valid_from": ["2018-01-01"] * 2,
    ...     "valid_to": ["", ""], "customer_class": ["all"] * 2,
    ...     "months": ["all"] * 2, "tier_from": [0.0, 0.0],
    ...     "tier_to": [np.nan, np.nan], "value": [5.0, 0.1],
    ...     "unit": ["usd_per_month", "usd_per_kwh"], "base": ["", ""],
    ...     "order": [1, 2], "source": ["", ""], "evidence_url": ["", ""]})
    >>> r = pd.DataFrame({
    ...     "rule_id": ["r"], "territory": ["a"], "valid_from": ["2018-01-01"],
    ...     "valid_to": [""], "months": ["all"], "credit_kind": ["usd_per_kwh"],
    ...     "value": [0.05], "expiry_month": [3]})
    >>> load = np.full((2, 12), 100.0)
    >>> generation = np.vstack([[300.0] + [0.0] * 11, np.zeros(12)])
    >>> out = annual_bills_with_generation(
    ...     load, generation, np.arange(1, 13), t, "a", r, 2018)
    >>> out["payment"][0, :3].tolist(), out["payment"][1, :2].tolist()
    ([5.0, 5.0, 15.0], [15.0, 15.0])
    """
    load = np.atleast_2d(np.asarray(load_kwh, dtype=float))
    gen = np.atleast_2d(np.asarray(generation_kwh, dtype=float))
    if load.shape != gen.shape:
        raise ValueError("load and generation must have the same shape")
    if (load < 0).any() or (gen < 0).any():
        raise ValueError("load and generation must not be negative")
    months = np.asarray(month_of_hour, dtype=int)
    n = load.shape[0]
    net = load - gen
    purchased = np.zeros((n, 12))
    exported = np.zeros((n, 12))
    reference = np.zeros((n, 12))
    for i in range(12):
        sel = months == i + 1
        purchased[:, i] = np.maximum(net[:, sel], 0.0).sum(axis=1)
        exported[:, i] = np.maximum(-net[:, sel], 0.0).sum(axis=1)
        reference[:, i] = load[:, sel].sum(axis=1)
    fixed_ids = set(
        tariff.loc[
            (tariff["tariff_id"] == tariff_id) & (tariff["kind"] == "fixed"),
            "component_id",
        ]
    )
    fixed = np.zeros((n, 12))
    variable = np.zeros((n, 12))
    tax = np.zeros((n, 12))
    credit = np.zeros((n, 12))
    payment_plain = np.zeros((n, 12))
    carried_kwh = np.zeros(n)
    for i in range(12):
        month = i + 1
        when = (
            pd.Timestamp(tariff_date)
            if tariff_date is not None
            else pd.Timestamp(year=year, month=month, day=1)
        )
        rule = _rule_for_month(rules, tariff_id, when, month, default_territory)
        if rule is None and (exported[:, i] > 0.0).any():
            raise ValueError(
                f"no export rule in force for {tariff_id!r} in {when.date()}"
            )
        billed = purchased[:, i].copy()
        if rule is not None and rule.credit_kind == "kwh_for_kwh":
            earned = carried_kwh + exported[:, i] * rule.value
            offset = np.minimum(billed, earned)
            carried_kwh = earned - offset
            billed = billed - offset
        elif rule is not None:
            credit[:, i] = exported[:, i] * rule.value
        bill = monthly_bill(
            billed,
            month,
            when,
            tariff,
            tariff_id,
            "electricity",
            taxes,
            jurisdiction_id,
            customer_class,
        )
        fixed_part = sum(
            (bill[c].to_numpy() for c in fixed_ids if c in bill.columns),
            np.zeros(n),
        )
        subtotal = bill["subtotal"].to_numpy()
        fixed[:, i] = fixed_part
        variable[:, i] = np.maximum(subtotal - fixed_part, 0.0)
        tax[:, i] = np.divide(
            bill["tax"].to_numpy(), subtotal, out=np.zeros(n), where=subtotal > 0
        )
        full = monthly_bill(
            reference[:, i],
            month,
            when,
            tariff,
            tariff_id,
            "electricity",
            taxes,
            jurisdiction_id,
            customer_class,
        )
        payment_plain[:, i] = full["total"].to_numpy()
    payment, lost = net_monthly_payments(fixed, variable, tax, credit)
    return {
        "purchased": purchased,
        "exported": exported,
        "credit": credit,
        "payment": payment,
        "bill_without_panels": payment_plain,
        "lost_credit": np.asarray(lost, dtype=float),
    }


def annual_bill_with_generation(
    load_kwh: np.ndarray,
    generation_kwh: np.ndarray,
    month_of_hour: np.ndarray,
    tariff: pd.DataFrame,
    tariff_id: str,
    rules: pd.DataFrame,
    year: int,
    taxes: pd.DataFrame | None = None,
    jurisdiction_id: str | None = None,
    customer_class: str = "all",
    default_territory: str | None = None,
) -> pd.DataFrame:
    """Electricity bill of each month of one household with panels.

    The same calculation as :func:`annual_bills_with_generation` for a single
    household.

    Parameters
    ----------
    load_kwh, generation_kwh, month_of_hour : numpy.ndarray
        Hourly consumption and generation of the household and the month of each
        hour.
    tariff, taxes : pandas.DataFrame
        Tariff and tax tables (see :func:`utah_ejpi.energy_cost.monthly_bill`).
    tariff_id : str
        Tariff of the household; it is also the territory of its export rule.
    rules : pandas.DataFrame
        Table read with :func:`read_export_rules`.
    year : int
        Year to bill; each month uses the rows in force on its first day.
    jurisdiction_id : str, optional
        Jurisdiction of the taxes; required when ``taxes`` is given.
    customer_class : str
        Class of the dwelling.
    default_territory : str, optional
        Territory whose export rule applies when the company has none.

    Returns
    -------
    pandas.DataFrame
        Twelve rows with ``purchased``, ``exported``, ``credit`` (dollars earned in
        the month), ``bill_without_panels`` and ``payment`` (the bill of the month
        after the credit, taxes included); the credit lost at the end of the year is
        stored in ``lost_credit`` of the last row.

    Raises
    ------
    ValueError
        If no export rule is in force for the territory and, without a default, the
        household exports energy.

    Examples
    --------
    >>> t = pd.DataFrame({
    ...     "tariff_id": ["a"] * 2, "energy_type": ["electricity"] * 2,
    ...     "component_id": ["customer_charge", "energy"],
    ...     "kind": ["fixed", "energy_tier"], "valid_from": ["2018-01-01"] * 2,
    ...     "valid_to": ["", ""], "customer_class": ["all"] * 2,
    ...     "months": ["all"] * 2, "tier_from": [0.0, 0.0],
    ...     "tier_to": [np.nan, np.nan], "value": [5.0, 0.1],
    ...     "unit": ["usd_per_month", "usd_per_kwh"], "base": ["", ""],
    ...     "order": [1, 2], "source": ["", ""], "evidence_url": ["", ""]})
    >>> r = pd.DataFrame({
    ...     "rule_id": ["r"], "territory": ["a"], "valid_from": ["2018-01-01"],
    ...     "valid_to": [""], "months": ["all"], "credit_kind": ["usd_per_kwh"],
    ...     "value": [0.05], "expiry_month": [3]})
    >>> load = np.full(12, 100.0)
    >>> generation = np.array([300.0] + [0.0] * 11)
    >>> out = annual_bill_with_generation(
    ...     load, generation, np.arange(1, 13), t, "a", r, 2018)
    >>> out["payment"].iloc[:3].tolist()
    [5.0, 5.0, 15.0]
    """
    out = annual_bills_with_generation(
        np.asarray(load_kwh, dtype=float)[None, :],
        np.asarray(generation_kwh, dtype=float)[None, :],
        month_of_hour,
        tariff,
        tariff_id,
        rules,
        year,
        taxes,
        jurisdiction_id,
        customer_class,
        default_territory,
    )
    frame = pd.DataFrame(
        {k: out[k][0] for k in ("purchased", "exported", "credit")},
        index=pd.RangeIndex(1, 13, name="month"),
    )
    frame["bill_without_panels"] = out["bill_without_panels"][0]
    frame["payment"] = out["payment"][0]
    frame["lost_credit"] = 0.0
    frame.iloc[-1, frame.columns.get_loc("lost_credit")] = float(out["lost_credit"][0])
    return frame
