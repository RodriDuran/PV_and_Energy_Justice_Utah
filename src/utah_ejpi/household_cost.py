"""Monthly bill of each modeled dwelling, by fuel and by end use.

The bill is the result of applying a tariff (see :mod:`utah_ejpi.energy_cost`) to
the energy that a dwelling uses in a month (see
:mod:`utah_ejpi.end_use_monthly`). The tiers of a tariff depend on the whole
consumption of the month and the fixed charge does not depend on it, so the bill is
computed dwelling by dwelling and month by month and the dwellings of a tract are
averaged afterwards.

Cost by end use. The bill of a month of a dwelling is split in two parts: the fixed
part, which is what the same dwelling would pay with no consumption (fixed charges
and what is charged over them, taxes included), and the variable part, the rest.
The variable part is shared among the end uses in proportion to their energy of
the month. The fixed part is reported on its own, so the end uses and the fixed
part add up exactly to the bill. This is a descriptive split: it does not say what
the bill would be without an end use, because the tiers make the price of an end
use depend on what else the dwelling consumes. The effect of a change (a
replacement of equipment, for example) is the difference between the bills of the
dwelling before and after the change, computed with the same function, not a
share of this split.

A dwelling that uses no energy of a fuel in the whole year has no service of that
fuel and pays nothing for it (no fixed charge).

Propane and fuel oil have no tariff table: they are bought by the unit at a price
that does not depend on the quantity. Their cost is the energy times the average
residential price of the state of the year (a table of prices, ``fuel_prices``),
with no fixed charge and no tiers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .energy_cost import ASSIGNMENT_CONTRACT, monthly_bill
from .utils import validate_table

__all__ = [
    "KWH_PER_DTH",
    "RESPONSE_GRID",
    "annual_dwelling_costs",
    "annual_tract_costs",
    "annual_totals_by_tariff",
    "bill_response",
    "customer_class_of",
    "household_bills",
    "interpolate_bill_response",
    "add_gap_energy",
    "add_monthly_change",
    "largest_increase",
    "end_use_costs",
    "mean_cost_of_users",
    "reduce_bills",
    "scale_fuel_prices",
]

#: kWh in a dekatherm (10 therms, 1,000,000 Btu): 1 kWh is 3,412.141633 Btu
#: (International Table), a definition of units and not a heating value.
KWH_PER_DTH = 1_000_000.0 / 3412.141633
#: Fuels with a tariff in the tables, and the factor from kWh to the unit of the
#: tariff's energy tiers.
_UNIT_FACTOR = {"electricity": 1.0, "natural_gas": 1.0 / KWH_PER_DTH}
#: Fuels bought at a price per million Btu (1 million Btu is 1 dekatherm).
_PRICED_FUELS = ("propane", "fuel_oil", "wood")
PRICE_CONTRACT = ("energy_type", "year", "price_usd_per_mmbtu")
#: Multipliers of the energy of an end use at which the annual bill is computed to
#: describe how the bill responds to the level of the energy.
RESPONSE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def customer_class_of(building_type: pd.Series) -> pd.Series:
    """Class of customer of the tariffs for each type of dwelling of ResStock.

    Parameters
    ----------
    building_type : pandas.Series
        Type of building in the classes of the American Community Survey that
        ResStock uses, for example ``"Single-Family Detached"``, ``"Mobile Home"``
        or ``"50 or more Unit"``.

    Returns
    -------
    pandas.Series
        ``"single_family"`` for single-family detached and attached dwellings and
        mobile homes, ``"multi_family"`` for the rest. The tariff sheets read do not
        define the two classes, so attached single-family dwellings
        and mobile homes are assigned by their usual meaning.

    Examples
    --------
    >>> types = pd.Series(["Single-Family Detached", "50 or more Unit"])
    >>> customer_class_of(types).tolist()
    ['single_family', 'multi_family']
    """
    single = building_type.str.startswith("Single-Family") | (
        building_type == "Mobile Home"
    )
    return pd.Series(
        np.where(single, "single_family", "multi_family"), index=building_type.index
    )


def household_bills(
    monthly: pd.DataFrame,
    assignment: pd.DataFrame,
    tariff: pd.DataFrame,
    taxes: pd.DataFrame | None,
    tract_households: pd.Series,
    customer_class: pd.Series,
    year: int | None = None,
    tariff_date: str | None = None,
    fuel_prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Monthly bill of every dwelling in every tract, by fuel and end use.

    Parameters
    ----------
    monthly : pandas.DataFrame
        Output of :func:`utah_ejpi.end_use_monthly.group_monthly`: ``GEOID``,
        ``building_id``, ``month``, ``coef`` and one column per group and fuel in
        kWh (``"<group>_<fuel>_kwh"``). Only electricity and natural gas have a
        tariff; the other fuels are left out (their cost needs a price per unit,
        not a tariff table). If it has the column
        ``"solar_generation_electricity_kwh"`` (negative), the electricity billed
        is the net of the month, with a floor of zero: surpluses are not credited.
    assignment : pandas.DataFrame
        Table that satisfies ``ASSIGNMENT_CONTRACT``.
    tariff, taxes : pandas.DataFrame
        Tables of tariff and tax components (``taxes`` may be ``None``).
    tract_households : pandas.Series
        Occupied dwellings of each tract, indexed by ``GEOID``; they weight the
        dwellings across tracts.
    customer_class : pandas.Series
        Class of customer (``"single_family"`` or ``"multi_family"``) of each
        ``building_id`` (see :func:`customer_class_of`).
    year, tariff_date
        As in :func:`utah_ejpi.energy_cost.compute_dwelling_bills`: exactly one.
    fuel_prices : pandas.DataFrame, optional
        Average residential price of propane and fuel oil with the columns
        ``energy_type`` (``"propane"``, ``"fuel_oil"`` or ``"wood"``), ``year`` and
        ``price_usd_per_mmbtu``. A fuel is priced with the row of the year of the
        bill (the year of ``tariff_date`` in that mode) or, when the year is later
        than the last one in the table, with the last year. Without this table
        those fuels are left out.

    Returns
    -------
    pandas.DataFrame
        One row per tract, dwelling, month, energy type and tariff of the tract
        with ``GEOID``, ``building_id``, ``month``, ``energy_type``, ``tariff_id``,
        ``jurisdiction_id``, ``tier``, ``weight`` (households that the row
        stands for: share of the dwelling in the tract times the share of the tract
        assigned to the tariff times its households), ``kwh`` (energy billed),
        ``fixed`` (bill with no consumption), ``variable`` (the rest), ``tax``
        (included in both), ``total``, and one column ``cost_<group>`` per end use
        with its share of ``variable``.

    Raises
    ------
    ValueError
        If the choice between ``year`` and ``tariff_date`` is not exactly one, a
        tract has no assignment, or a tariff has no row in force.

    Examples
    --------
    >>> household_bills(monthly, assignment, tariff, taxes, households, classes,
    ...     tariff_date="2026-11-18")  # doctest: +SKIP
    """
    if (year is None) == (tariff_date is None):
        raise ValueError("give exactly one of year and tariff_date")
    validate_table(assignment, ASSIGNMENT_CONTRACT)
    solar = "solar_generation_electricity_kwh"
    ids = ["GEOID", "building_id", "month", "coef"]
    parts = []
    price_year = year if year is not None else pd.Timestamp(tariff_date).year
    price_kwh = {}
    if fuel_prices is not None:
        missing_columns = [c for c in PRICE_CONTRACT if c not in fuel_prices.columns]
        if missing_columns:
            raise ValueError(f"fuel_prices lacks the columns {missing_columns}")
        for fuel in _PRICED_FUELS:
            table = fuel_prices[fuel_prices["energy_type"] == fuel]
            table = table[table["year"] <= price_year]
            if not table.empty:
                row = table.sort_values("year").iloc[-1]
                price_kwh[fuel] = row["price_usd_per_mmbtu"] / KWH_PER_DTH
    for fuel in (*_UNIT_FACTOR, *price_kwh):
        suffix = f"_{fuel}_kwh"
        uses = [
            c
            for c in monthly.columns
            if c.endswith(suffix) and c not in ids and c != solar
        ]
        if not uses:
            continue
        frame = monthly[ids + uses].rename(
            columns={c: "use_" + c.removesuffix(suffix) for c in uses}
        )
        use_names = [c for c in frame.columns if c.startswith("use_")]
        gross = frame[use_names].sum(axis=1)
        net = gross
        if fuel == "electricity" and solar in monthly.columns:
            net = (gross + monthly[solar]).clip(lower=0.0)
        frame["kwh"] = net
        frame["gross_kwh"] = gross
        yearly = frame.groupby(["GEOID", "building_id"])["gross_kwh"].transform("sum")
        frame["service"] = yearly > 0
        frame["energy_type"] = fuel
        if fuel in price_kwh:
            frame["tariff_id"] = "state_average_price"
            frame["jurisdiction_id"] = ""
            frame["tier"] = "state_average"
            frame["share"] = 1.0
        else:
            frame = frame.merge(
                assignment[assignment["energy_type"] == fuel].drop(
                    columns="energy_type"
                ),
                on="GEOID",
                how="left",
            )
        if frame["tariff_id"].isna().any():
            missing = frame.loc[frame["tariff_id"].isna(), "GEOID"].unique()
            raise ValueError(f"tracts without assignment: {list(missing[:5])}")
        parts.append(frame)
    out = pd.concat(parts, ignore_index=True)
    use_names = [c for c in out.columns if c.startswith("use_")]
    out[use_names] = out[use_names].fillna(0.0)
    out["customer_class"] = out["building_id"].map(customer_class)
    if out["customer_class"].isna().any():
        raise ValueError("some dwellings have no customer class")
    out["weight"] = out["coef"] * out["share"] * out["GEOID"].map(tract_households)
    n = len(out)
    fixed, variable, tax, total = (np.zeros(n) for _ in range(4))
    cost = np.zeros((n, len(use_names)))
    kwh = out["kwh"].to_numpy()
    gross = out["gross_kwh"].to_numpy()
    service = out["service"].to_numpy()
    use_kwh = out[use_names].to_numpy()
    keys = ["energy_type", "tariff_id", "jurisdiction_id", "month", "customer_class"]
    for (etype, tid, jid, month, cls), position in out.groupby(
        keys, sort=False
    ).indices.items():
        if etype in price_kwh:
            amount = kwh[position] * price_kwh[etype] * service[position]
            total[position] = amount
            variable[position] = amount
            g = gross[position]
            share = np.divide(
                use_kwh[position],
                g[:, None],
                out=np.zeros((len(position), len(use_names))),
                where=g[:, None] > 0,
            )
            cost[position] = amount[:, None] * share
            continue
        date = tariff_date or f"{year}-{int(month):02d}-01"
        quantity = kwh[position] * _UNIT_FACTOR[etype]
        with_use = monthly_bill(
            quantity, int(month), date, tariff, tid, etype, taxes, jid, cls
        )
        no_use = monthly_bill(
            np.zeros(len(position)),
            int(month),
            date,
            tariff,
            tid,
            etype,
            taxes,
            jid,
            cls,
        )
        on = service[position]
        fixed[position] = no_use["total"].to_numpy() * on
        total[position] = with_use["total"].to_numpy() * on
        tax[position] = with_use["tax"].to_numpy() * on
        variable[position] = total[position] - fixed[position]
        g = gross[position]
        share = np.divide(
            use_kwh[position],
            g[:, None],
            out=np.zeros((len(position), len(use_names))),
            where=g[:, None] > 0,
        )
        cost[position] = variable[position][:, None] * share
    result = out[
        [
            "GEOID",
            "building_id",
            "month",
            "energy_type",
            "tariff_id",
            "jurisdiction_id",
            "tier",
            "weight",
            "kwh",
        ]
    ].copy()
    result["fixed"] = fixed
    result["variable"] = variable
    result["tax"] = tax
    result["total"] = total
    for j, name in enumerate(use_names):
        result["cost_" + name.removeprefix("use_")] = cost[:, j]
    return result


def annual_dwelling_costs(bills: pd.DataFrame) -> pd.DataFrame:
    """Annual bill of every dwelling in every tract, by energy type.

    A tract with several tariffs splits the weight of a dwelling among them; the
    result is the weighted mean over those splits (the expected bill of the
    dwelling) with the weight added up.

    Parameters
    ----------
    bills : pandas.DataFrame
        Output of :func:`household_bills`.

    Returns
    -------
    pandas.DataFrame
        One row per tract, dwelling and energy type with ``weight`` (households
        that the dwelling represents in the tract), and the annual ``kwh``,
        ``variable`` (the part of the bill that depends on the energy, with its
        taxes, which is the one split among the end uses) and ``total`` bill of one
        household.

    Examples
    --------
    >>> annual_dwelling_costs(bills)  # doctest: +SKIP
    """
    keys = ["GEOID", "building_id", "energy_type", "tariff_id", "tier", "weight"]
    yearly = bills.groupby(keys, as_index=False)[["kwh", "variable", "total"]].sum()
    for column in ("kwh", "variable", "total"):
        yearly[column] *= yearly["weight"]
    out = yearly.groupby(["GEOID", "building_id", "energy_type"], as_index=False)[
        ["weight", "kwh", "variable", "total"]
    ].sum()
    for column in ("kwh", "variable", "total"):
        out[column] /= out["weight"]
    return out


def annual_tract_costs(bills: pd.DataFrame) -> pd.DataFrame:
    """Household-weighted mean annual cost of each tract and energy type.

    Parameters
    ----------
    bills : pandas.DataFrame
        Output of :func:`household_bills`.

    Returns
    -------
    pandas.DataFrame
        One row per tract and energy type with ``households`` (sum of the weights
        over the dwellings), and the mean annual ``kwh``, ``fixed``, ``variable``,
        ``tax`` and ``total`` and the mean annual ``cost_<group>`` of each end use
        per household, with ``share_real_tariff`` (share of households whose bill
        used a real tariff and not an average price).

    Examples
    --------
    >>> annual_tract_costs(bills)  # doctest: +SKIP
    """
    value_columns = [
        c
        for c in bills.columns
        if c in ("kwh", "fixed", "variable", "tax", "total") or c.startswith("cost_")
    ]
    keys = ["GEOID", "building_id", "energy_type", "tariff_id", "tier", "weight"]
    yearly = bills.groupby(keys, as_index=False)[value_columns].sum()
    weight = yearly["weight"]
    weighted = yearly[value_columns].mul(weight, axis=0)
    weighted["GEOID"] = yearly["GEOID"]
    weighted["energy_type"] = yearly["energy_type"]
    weighted["households"] = weight
    weighted["real"] = weight * yearly["tier"].eq("real_tariff")
    total = weighted.groupby(["GEOID", "energy_type"]).sum()
    out = total[value_columns].div(total["households"], axis=0)
    out["households"] = total["households"]
    out["share_real_tariff"] = total["real"] / total["households"]
    return out.reset_index()


def annual_totals_by_tariff(bills: pd.DataFrame) -> pd.DataFrame:
    """Annual totals of the households of each tract, energy type and tariff.

    Parameters
    ----------
    bills : pandas.DataFrame
        Output of :func:`household_bills`.

    Returns
    -------
    pandas.DataFrame
        One row per tract, energy type, tariff and tier with ``households`` and the
        annual totals (sum over the households, not the mean) of ``kwh``, ``tax``
        and ``total`` in dollars, and ``revenue`` (``total`` less ``tax``: what the
        utility keeps, to compare with the revenue it reports).

    Examples
    --------
    >>> annual_totals_by_tariff(bills)  # doctest: +SKIP
    """
    work = bills[["GEOID", "building_id", "energy_type", "tariff_id", "tier"]].copy()
    weight = bills["weight"]
    for name in ("kwh", "tax", "total"):
        work[name] = bills[name] * weight
    work["households"] = weight.where(bills["month"] == bills["month"].min(), 0.0)
    keys = ["GEOID", "energy_type", "tariff_id", "tier"]
    out = work.groupby(keys, as_index=False)[
        ["households", "kwh", "tax", "total"]
    ].sum()
    out["revenue"] = out["total"] - out["tax"]
    return out


def bill_response(
    monthly: pd.DataFrame,
    scaled: Mapping[str, Sequence[str]],
    grid: Sequence[float] = RESPONSE_GRID,
    tracts_per_block: int = 100,
    workers: int = 1,
    **bill_arguments,
) -> pd.DataFrame:
    """Mean annual bill of each tract when some end uses are multiplied by a factor.

    The bill is not proportional to the energy (tiers, fixed charges and the floor
    of the net metering), so the effect of an error in the energy on the bill is
    obtained by computing the bill at several multipliers of the energy of the
    end uses that carry the error and interpolating between them
    (:func:`interpolate_bill_response`).

    Parameters
    ----------
    monthly : pandas.DataFrame
        Input of :func:`household_bills`.
    scaled : mapping of str to sequence of str
        Scenario name and the energy columns of ``monthly`` that are multiplied in
        that scenario (for example ``{"heating": ["heating_natural_gas_kwh"]}``).
        Every scenario is computed on its own, with the other columns unchanged.
    grid : sequence of float
        Multipliers; it must contain ``1.0`` and be increasing.
    tracts_per_block, workers : int
        Blocks of tracts and processes, as in :func:`reduce_bills`.
    **bill_arguments
        The other arguments of :func:`household_bills` (``assignment``, ``tariff``,
        ``taxes``, ``tract_households``, ``customer_class``, ``year`` or
        ``tariff_date``, ``fuel_prices``).

    Returns
    -------
    pandas.DataFrame
        One row per scenario, multiplier, tract and energy type with ``scenario``,
        ``scale``, ``GEOID``, ``energy_type`` and the mean annual ``total`` bill per
        household.

    Raises
    ------
    ValueError
        If the grid lacks ``1.0``, is not increasing, or a column is not in
        ``monthly``.

    Examples
    --------
    >>> scaled = {"heating": ["heating_natural_gas_kwh"]}
    >>> bill_response(monthly, scaled, **arguments)  # doctest: +SKIP
    """
    levels = np.asarray(grid, dtype=float)
    if 1.0 not in levels or np.any(np.diff(levels) <= 0):
        raise ValueError("The grid must be increasing and contain 1.0.")
    missing = sorted({c for cols in scaled.values() for c in cols} - set(monthly))
    if missing:
        raise ValueError(f"Columns not in the monthly table: {missing}.")
    base = reduce_bills(
        monthly,
        {"costs": annual_tract_costs},
        tracts_per_block,
        workers,
        **bill_arguments,
    )["costs"][["GEOID", "energy_type", "total"]]
    parts = []
    for name, columns in scaled.items():
        for scale in levels:
            if scale == 1.0:
                result = base
            else:
                work = monthly.copy()
                work[list(columns)] = work[list(columns)] * scale
                result = reduce_bills(
                    work,
                    {"costs": annual_tract_costs},
                    tracts_per_block,
                    workers,
                    **bill_arguments,
                )["costs"][["GEOID", "energy_type", "total"]]
            parts.append(result.assign(scenario=name, scale=scale))
    return pd.concat(parts, ignore_index=True)


def interpolate_bill_response(
    response: pd.DataFrame,
    scenario: str,
    energy_type: str,
    ratios: pd.DataFrame,
) -> pd.DataFrame:
    """Bill of each tract at the multipliers of its simulated energy.

    Parameters
    ----------
    response : pandas.DataFrame
        Output of :func:`bill_response`.
    scenario, energy_type : str
        The scenario and the energy type to read.
    ratios : pandas.DataFrame
        Columns ``GEOID``, ``draw`` and ``ratio`` (energy of the simulation over
        the energy of the tract that the bill was computed with).

    Returns
    -------
    pandas.DataFrame
        ``ratios`` with the column ``total``: the bill at that ratio, linear
        between the points of the grid and, beyond its ends, along the last
        segment (never below zero). A tract with no row in the response gets 0.

    Examples
    --------
    >>> response = pd.DataFrame(
    ...     {
    ...         "scenario": "heating",
    ...         "energy_type": "natural_gas",
    ...         "GEOID": "49001000100",
    ...         "scale": [0.0, 1.0, 2.0],
    ...         "total": [0.0, 500.0, 900.0],
    ...     }
    ... )
    >>> ratios = pd.DataFrame(
    ...     {"GEOID": "49001000100", "draw": [0, 1], "ratio": [0.5, 3.0]}
    ... )
    >>> interpolate_bill_response(response, "heating", "natural_gas", ratios)[
    ...     "total"
    ... ].tolist()
    [250.0, 1300.0]
    """
    rows = response[
        (response["scenario"] == scenario) & (response["energy_type"] == energy_type)
    ]
    curves = {
        geoid: part.sort_values("scale")[["scale", "total"]].to_numpy()
        for geoid, part in rows.groupby("GEOID")
    }
    out = ratios.copy()
    out["total"] = 0.0
    for geoid, index in out.groupby("GEOID").groups.items():
        if geoid not in curves:
            continue
        x, y = curves[geoid].T
        r = out.loc[index, "ratio"].to_numpy()
        value = np.interp(r, x, y)
        low, high = r < x[0], r > x[-1]
        value[high] = y[-1] + (r[high] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        value[low] = y[0] + (r[low] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        out.loc[index, "total"] = np.maximum(value, 0.0)
    return out


def add_monthly_change(
    grouped: pd.DataFrame, change: pd.DataFrame, group: str = "scenario"
) -> pd.DataFrame:
    """Add to the monthly energy of every dwelling the change of a simulated measure.

    The change of each month and fuel (kWh, negative where the measure saves energy)
    comes from the simulation of the dwelling with the measure and without it. It goes
    to a group of its own, ``"<group>_<fuel>_kwh"``, so that the bill of the dwelling
    with the measure is the bill of the energy of the dwelling plus the change.

    Parameters
    ----------
    grouped : pandas.DataFrame
        Input of :func:`household_bills` (``GEOID``, ``building_id``, ``month``,
        ``coef`` and the columns ``"<group>_<fuel>_kwh"``).
    change : pandas.DataFrame
        One row per ``building_id`` and ``month`` (or per ``GEOID``, ``building_id``
        and ``month`` when the change depends on the tract) and one column per fuel
        (``electricity``, ``natural_gas``, ``propane``, ``fuel_oil``) in kWh. A
        dwelling or fuel that is not in it keeps its energy.
    group : str
        Name of the new group of end uses.

    Returns
    -------
    pandas.DataFrame
        Copy of ``grouped`` with the new columns; the energy of a fuel in a month
        never falls below zero (the change is limited to what the dwelling uses).

    Examples
    --------
    >>> g = pd.DataFrame({"GEOID": "a", "building_id": 1, "month": [1, 2],
    ...                   "coef": 1.0, "heating_natural_gas_kwh": [30.0, 10.0]})
    >>> c = pd.DataFrame({"building_id": [1, 1], "month": [1, 2],
    ...                   "natural_gas": [-20.0, -40.0]})
    >>> add_monthly_change(g, c)["scenario_natural_gas_kwh"].tolist()
    [-20.0, -10.0]
    """
    out = grouped.copy()
    names = (
        ["GEOID", "building_id", "month"]
        if "GEOID" in change
        else [
            "building_id",
            "month",
        ]
    )
    keys = out[names]
    table = change.set_index(names)
    index = pd.MultiIndex.from_frame(keys)
    for fuel in table.columns:
        use = out[
            [
                c
                for c in out.columns
                if c.endswith(f"_{fuel}_kwh")
                and c != "solar_generation_electricity_kwh"
                and not c.startswith(f"{group}_")
            ]
        ].sum(axis=1)
        delta = table[fuel].reindex(index).fillna(0.0).to_numpy()
        out[f"{group}_{fuel}_kwh"] = np.maximum(use.to_numpy() + delta, 0.0) - use
    return out


def add_gap_energy(
    grouped: pd.DataFrame, gap: pd.DataFrame, positive_only: bool = False
) -> pd.DataFrame:
    """Add to the monthly energy of every dwelling the energy that closes its gap.

    The gap is the energy that keeps the dwelling between 18 and 26 degrees Celsius
    while there is someone at home and that its equipment does not supply today. Its
    annual value is spread over the months with the monthly shape of the heating (or
    cooling) energy of the same dwelling; a dwelling with none takes the mean shape
    of all the dwellings. The heating fuel gap goes to the non-electric fuel the
    dwelling heats with (natural gas when it has none), the electricity gaps to the
    electricity columns.

    Parameters
    ----------
    grouped : pandas.DataFrame
        Input of :func:`household_bills` (``GEOID``, ``building_id``, ``month``,
        ``coef`` and the columns ``"<group>_<fuel>_kwh"``).
    gap : pandas.DataFrame
        Indexed by ``building_id`` with the annual kWh ``heating_fuel_kwh``,
        ``heating_electricity_kwh`` and ``cooling_electricity_kwh`` to add (they can
        be negative when the dwelling uses more than the standard). Dwellings not in
        it keep their energy.
    positive_only : bool
        Add only the positive gaps, that is, the energy that the dwelling lacks and
        not the one that it uses above the standard.

    Returns
    -------
    pandas.DataFrame
        Copy of ``grouped`` with the columns changed, never below zero.

    Examples
    --------
    >>> g = pd.DataFrame({"GEOID": "a", "building_id": 1, "month": [1, 2],
    ...                   "coef": 0.5, "heating_natural_gas_kwh": [30.0, 10.0],
    ...                   "heating_electricity_kwh": 0.0,
    ...                   "cooling_electricity_kwh": 0.0})
    >>> gap = pd.DataFrame({"heating_fuel_kwh": [40.0],
    ...                     "heating_electricity_kwh": [0.0],
    ...                     "cooling_electricity_kwh": [0.0]}, index=[1])
    >>> add_gap_energy(g, gap)["heating_natural_gas_kwh"].tolist()
    [60.0, 20.0]
    """
    out = grouped.copy()
    keys = [out["GEOID"], out["building_id"]]
    amounts = gap.copy()
    if positive_only:
        amounts = amounts.clip(lower=0.0)
    building = out["building_id"].map
    heat_fuels = [
        c
        for c in out.columns
        if c.startswith("heating_")
        and c.endswith("_kwh")
        and c != "heating_electricity_kwh"
    ]
    if "heating_natural_gas_kwh" not in heat_fuels:
        out["heating_natural_gas_kwh"] = 0.0
        heat_fuels.append("heating_natural_gas_kwh")

    def shape(energy: pd.Series) -> pd.Series:
        total = energy.groupby(keys).transform("sum")
        share = (energy / total.where(total > 0)).fillna(0.0)
        mean = share[total > 0].groupby(out["month"][total > 0]).mean()
        mean = mean / mean.sum() if len(mean) else mean
        fallback = out["month"].map(mean).fillna(1.0 / 12.0)
        return share.where(total > 0, fallback)

    heating = out[heat_fuels + ["heating_electricity_kwh"]].sum(axis=1)
    heat_share = shape(heating)
    cool_share = shape(out["cooling_electricity_kwh"])
    annual = out[heat_fuels].groupby(keys).transform("sum")
    main = annual.idxmax(axis=1).where(
        annual.max(axis=1) > 0, "heating_natural_gas_kwh"
    )
    fuel_added = building(amounts["heating_fuel_kwh"]).fillna(0.0) * heat_share
    for column in heat_fuels:
        out[column] = out[column] + np.where(main == column, fuel_added, 0.0)
    out["heating_electricity_kwh"] += (
        building(amounts["heating_electricity_kwh"]).fillna(0.0) * heat_share
    )
    out["cooling_electricity_kwh"] += (
        building(amounts["cooling_electricity_kwh"]).fillna(0.0) * cool_share
    )
    changed = heat_fuels + ["heating_electricity_kwh", "cooling_electricity_kwh"]
    out[changed] = out[changed].clip(lower=0.0)
    return out


def largest_increase(prices: pd.Series, years: int = 1) -> tuple[float, int]:
    """Largest relative rise of a yearly price series over a number of years.

    Parameters
    ----------
    prices : pandas.Series
        Price indexed by year.
    years : int
        Length of the window in years (1 for the largest yearly rise, 3 for the
        largest rise over three years).

    Returns
    -------
    tuple of (float, int)
        The largest ``price[t] / price[t - years] - 1`` and the year ``t`` where it
        happens.

    Raises
    ------
    ValueError
        If the series is shorter than the window.

    Examples
    --------
    >>> p = pd.Series([10.0, 11.0, 10.0, 15.0], index=[2000, 2001, 2002, 2003])
    >>> rise, year = largest_increase(p)
    >>> round(rise, 2), year
    (0.5, 2003)
    """
    ordered = prices.sort_index()
    if len(ordered) <= years:
        raise ValueError("The series is shorter than the window.")
    change = ordered / ordered.shift(years) - 1.0
    year = int(change.idxmax())
    return float(change.loc[year]), year


_FUELS = ("electricity", "natural_gas", "propane", "fuel_oil", "wood")


def end_use_costs(annual: pd.DataFrame, price: pd.DataFrame) -> pd.DataFrame:
    """Annual cost of each group of end uses of every dwelling.

    The part of the bill that depends on the energy (``variable`` of
    :func:`annual_dwelling_costs`: energy charges with their taxes) is shared among
    the end uses of each fuel in proportion to their kWh; the fixed monthly charge is
    not allocated. The cost of a group is the sum over fuels of its kWh times the
    variable price per kWh that the dwelling pays for that fuel.

    Parameters
    ----------
    annual : pandas.DataFrame
        One row per dwelling, indexed as ``price``, with one column per group and
        fuel named ``"<group>_<fuel>_kwh"`` (output of
        :func:`utah_ejpi.end_use_monthly.group_monthly` added over the year).
    price : pandas.DataFrame
        Same index, with one column ``"price_<fuel>"`` (dollars per kWh) for each
        fuel that appears in ``annual``.

    Returns
    -------
    pandas.DataFrame
        One column ``"cost_<group>"`` per group, in dollars per year.

    Raises
    ------
    ValueError
        If a column of ``annual`` does not end in ``_<fuel>_kwh`` with a known
        fuel, or the price of a fuel is missing.

    Examples
    --------
    >>> a = pd.DataFrame({"heating_natural_gas_kwh": [100.0],
    ...                   "hot_water_natural_gas_kwh": [50.0]})
    >>> p = pd.DataFrame({"price_natural_gas": [0.04]})
    >>> end_use_costs(a, p).round(2).to_dict("records")
    [{'cost_heating': 4.0, 'cost_hot_water': 2.0}]
    """
    out: dict[str, pd.Series] = {}
    for column in annual.columns:
        fuel = next((f for f in _FUELS if column.endswith(f"_{f}_kwh")), None)
        if fuel is None:
            raise ValueError(f"Unknown fuel in column {column!r}.")
        if f"price_{fuel}" not in price.columns:
            raise ValueError(f"Missing price of {fuel}.")
        group = column[: -len(f"_{fuel}_kwh")]
        cost = annual[column] * price[f"price_{fuel}"]
        out[f"cost_{group}"] = out.get(f"cost_{group}", 0.0) + cost
    return pd.DataFrame(out, index=annual.index)


def scale_fuel_prices(prices: pd.DataFrame, fuel: str, factor: float) -> pd.DataFrame:
    """Multiply the price of one fuel of a price table by a factor.

    Propane, fuel oil and wood are billed as energy times a price with no fixed
    charge and no tiers, so scaling the price scales the bill of the dwellings that
    burn the fuel by the same factor, in every year of the table.

    Parameters
    ----------
    prices : pandas.DataFrame
        Table with the columns of ``PRICE_CONTRACT``.
    fuel : str
        ``"propane"``, ``"fuel_oil"`` or ``"wood"``.
    factor : float
        Positive multiplier of ``price_usd_per_mmbtu``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``prices`` with the rows of ``fuel`` scaled.

    Raises
    ------
    ValueError
        If the fuel has no price in the table, is not a priced fuel, or the factor
        is not positive.

    Examples
    --------
    >>> t = pd.DataFrame({"energy_type": ["propane", "wood"], "year": [2018, 2018],
    ...                   "price_usd_per_mmbtu": [20.0, 10.0]})
    >>> scale_fuel_prices(t, "propane", 0.5)["price_usd_per_mmbtu"].tolist()
    [10.0, 10.0]
    """
    if fuel not in _PRICED_FUELS:
        raise ValueError(f"{fuel!r} is not a priced fuel: {_PRICED_FUELS}.")
    if not factor > 0:
        raise ValueError("The factor must be positive.")
    missing = [c for c in PRICE_CONTRACT if c not in prices.columns]
    if missing:
        raise ValueError(f"prices lacks the columns {missing}")
    rows = prices["energy_type"] == fuel
    if not rows.any():
        raise ValueError(f"The table has no price of {fuel!r}.")
    out = prices.copy()
    out.loc[rows, "price_usd_per_mmbtu"] = out.loc[rows, "price_usd_per_mmbtu"] * factor
    return out


def mean_cost_of_users(
    bills: pd.DataFrame, fuel: str, users: pd.MultiIndex | None = None
) -> float:
    """Mean annual bill of a fuel among the households that use it.

    Parameters
    ----------
    bills : pandas.DataFrame
        Output of :func:`household_bills`.
    fuel : str
        Energy type, for example ``"propane"``.
    users : pandas.MultiIndex, optional
        ``(GEOID, building_id)`` of the dwellings that count as users (for example
        the ones that heat with the fuel). Without it every dwelling with energy
        billed of the fuel counts.

    Returns
    -------
    float
        Mean over the households (weighted) of the annual total of the fuel.

    Raises
    ------
    ValueError
        If no dwelling uses the fuel.

    Examples
    --------
    >>> b = pd.DataFrame({"GEOID": ["a", "a"], "building_id": [1, 2],
    ...     "month": [1, 1], "energy_type": "propane", "tariff_id": "p",
    ...     "tier": "state_average", "weight": [1.0, 3.0], "kwh": [10.0, 10.0],
    ...     "variable": [100.0, 200.0], "total": [100.0, 200.0]})
    >>> mean_cost_of_users(b, "propane")
    175.0
    """
    annual = annual_dwelling_costs(bills)
    annual = annual[(annual["energy_type"] == fuel) & (annual["kwh"] > 0)]
    if users is not None:
        keys = pd.MultiIndex.from_frame(annual[["GEOID", "building_id"]])
        annual = annual[keys.isin(users)]
    if annual.empty:
        raise ValueError(f"No dwelling uses {fuel!r}.")
    return float((annual["total"] * annual["weight"]).sum() / annual["weight"].sum())


def _bills_of_block(
    block: pd.DataFrame,
    reducers: Mapping[str, Callable[[pd.DataFrame], pd.DataFrame]],
    bill_arguments: Mapping,
) -> dict[str, pd.DataFrame]:
    """Bills of one block of tracts reduced to the annual tables."""
    bills = household_bills(block, **bill_arguments)
    return {name: reducer(bills) for name, reducer in reducers.items()}


def reduce_bills(
    monthly: pd.DataFrame,
    reducers: Mapping[str, Callable[[pd.DataFrame], pd.DataFrame]],
    tracts_per_block: int = 100,
    workers: int = 1,
    **bill_arguments,
) -> dict[str, pd.DataFrame]:
    """Compute the bills block by block and keep only the annual results.

    The bill table has one row per dwelling, month, fuel and tariff, which is
    millions of rows for a state. The annual results are computed tract by tract, so
    the tracts can be processed in blocks, in parallel if wanted, without changing any
    number, and only the reduced tables are kept in memory.

    Parameters
    ----------
    monthly : pandas.DataFrame
        Input of :func:`household_bills`.
    reducers : mapping of str to callable
        Module-level functions that take the bills of a block of tracts and return
        an annual table whose rows belong to a single tract (for example
        :func:`annual_tract_costs`, :func:`annual_dwelling_costs` or
        :func:`annual_totals_by_tariff`).
    tracts_per_block : int
        Tracts processed together.
    workers : int
        Processes that compute blocks at the same time (1 computes them one after
        the other in this process). Each one holds the bills of one block.
    **bill_arguments
        The other arguments of :func:`household_bills`.

    Returns
    -------
    dict of str to pandas.DataFrame
        For each name of ``reducers``, the tables of all the blocks together, in the
        order of the tracts of ``monthly``.

    Raises
    ------
    ValueError
        If ``tracts_per_block`` or ``workers`` is not positive.

    Examples
    --------
    >>> reduce_bills(monthly, {"costs": annual_tract_costs}, assignment=a,
    ...     tariff=t, taxes=x, tract_households=h, customer_class=c,
    ...     tariff_date="2026-11-18")  # doctest: +SKIP
    """
    if tracts_per_block < 1 or workers < 1:
        raise ValueError("tracts_per_block and workers must be positive.")
    geoids = monthly["GEOID"].unique()
    blocks = (
        monthly[monthly["GEOID"].isin(geoids[start : start + tracts_per_block])]
        for start in range(0, len(geoids), tracts_per_block)
    )
    if workers == 1:
        results = [_bills_of_block(b, reducers, bill_arguments) for b in blocks]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_bills_of_block, b, reducers, bill_arguments)
                for b in blocks
            ]
            results = [f.result() for f in futures]
    return {
        name: pd.concat([r[name] for r in results], ignore_index=True)
        for name in reducers
    }
