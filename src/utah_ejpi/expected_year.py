"""Expected year: demand of a later year from the modeled year and measured sales.

The modeled energy of the dwellings corresponds to the weather of the base year. The
demand of a later year is the base one with two changes: the climate of the later year
(heating and cooling move with the degree days of the tract) and the level of use of
each electric company (what the sales per customer measured by the utilities show
beyond the climate). The hourly shape of the base year is kept; only the monthly
levels move.

Nothing here reads files: the functions take tables and arrays, so the caller chooses
the years, the climate windows and the sources.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .energy_requirement import DegreeDaySensitivity, climate_factor

__all__ = [
    "climate_multipliers",
    "company_level_summary",
    "gas_level_factor",
    "summarize_levels",
    "project_monthly",
    "damped_multiplier",
    "electricity_climate_ratio",
    "level_factors",
    "sales_per_customer",
    "window_mean",
]


def window_mean(table: pd.DataFrame, years: list[int], value_columns: list[str]):
    """Mean over a window of years of the values of each place.

    Parameters
    ----------
    table : pandas.DataFrame
        Columns ``id``, ``year`` and the value columns.
    years : list of int
        Years of the window; every year must be in the table for every place.
    value_columns : list of str
        Columns to average.

    Returns
    -------
    pandas.DataFrame
        One row per ``id`` with the mean of each value column.

    Raises
    ------
    ValueError
        If a year of the window is missing for some place.

    Examples
    --------
    >>> t = pd.DataFrame({"id": ["a", "a", "b", "b"], "year": [1, 2, 1, 2],
    ...                   "hdd": [10.0, 20.0, 30.0, 50.0]})
    >>> window_mean(t, [1, 2], ["hdd"])["hdd"].tolist()
    [15.0, 40.0]
    """
    sub = table[table["year"].isin(years)]
    counts = sub.groupby("id")["year"].nunique()
    if (counts != len(set(years))).any() or len(counts) != table["id"].nunique():
        raise ValueError("Some place has no data for every year of the window.")
    return sub.groupby("id")[value_columns].mean().reset_index()


def damped_multiplier(multiplier, scale: float):
    """Scale the response of a multiplier around one.

    Parameters
    ----------
    multiplier : array-like
        Multiplicative factors of the model (one means no change).
    scale : float
        Ratio between the response to be used and the response of the model; one
        keeps the model, 0.79 reduces by a fifth how far the multiplier moves from one.

    Returns
    -------
    numpy.ndarray
        ``1 + scale * (multiplier - 1)``.

    Examples
    --------
    >>> damped_multiplier([1.2, 0.8], 0.5).tolist()
    [1.1, 0.9]
    """
    m = np.asarray(multiplier, dtype=float)
    return 1.0 + scale * (m - 1.0)


def climate_multipliers(
    sensitivity: DegreeDaySensitivity,
    degree_days_year,
    degree_days_base,
    response_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Factor that takes the energy of a use from the base-year climate to another year.

    Parameters
    ----------
    sensitivity : DegreeDaySensitivity
        Line of the use (heating or cooling) with the degree days, as fitted for the
        comparison of places.
    degree_days_year, degree_days_base : array-like
        Degree days of the places in the target year and in the base year.
    response_scale : float
        Share of the response of the line that is kept (see :func:`damped_multiplier`).

    Returns
    -------
    tuple of numpy.ndarray
        ``(multiplier, outside)``: the factor of each place and whether the target year
        is outside the range of the degree days of the fit.

    Examples
    --------
    >>> s = DegreeDaySensitivity("heating", 0.0, 1.0, np.eye(2), 10, 3, 1.0, 3.0)
    >>> m, out = climate_multipliers(s, [2000.0], [1000.0], response_scale=0.5)
    >>> m.round(3).tolist(), out.tolist()
    ([1.5], [False])
    """
    raw, outside = climate_factor(sensitivity, degree_days_year, degree_days_base)
    return damped_multiplier(raw, response_scale), outside


def electricity_climate_ratio(
    total_kwh,
    heating_kwh,
    cooling_kwh,
    heating_multiplier,
    cooling_multiplier,
    weight=None,
    groups=None,
) -> pd.Series | float:
    """Electricity of the target-year climate over that of the base year.

    The electricity of heating and cooling is multiplied by its factor; the rest stays.

    Parameters
    ----------
    total_kwh, heating_kwh, cooling_kwh : array-like
        Annual electricity of each dwelling: all uses, heating and cooling.
    heating_multiplier, cooling_multiplier : array-like
        Climate factor of the place of each dwelling.
    weight : array-like, optional
        Households that each dwelling represents (one if omitted).
    groups : array-like, optional
        Label of the group (for example the electric company) of each dwelling. If
        given, one ratio per group is returned.

    Returns
    -------
    float or pandas.Series
        The ratio, overall or by group.

    Examples
    --------
    >>> electricity_climate_ratio([100.0, 100.0], [40.0, 0.0], [0.0, 0.0], [1.5, 1.0],
    ...                           [1.0, 1.0])
    1.1
    >>> r = electricity_climate_ratio([100.0, 100.0], [40.0, 0.0], [0.0, 0.0],
    ...                               [1.5, 1.0], [1.0, 1.0], groups=["a", "b"])
    >>> r.round(2).to_dict()
    {'a': 1.2, 'b': 1.0}
    """
    total = np.asarray(total_kwh, dtype=float)
    heat = np.asarray(heating_kwh, dtype=float)
    cool = np.asarray(cooling_kwh, dtype=float)
    w = np.ones_like(total) if weight is None else np.asarray(weight, dtype=float)
    changed = (
        total
        + heat * (np.asarray(heating_multiplier, dtype=float) - 1.0)
        + cool * (np.asarray(cooling_multiplier, dtype=float) - 1.0)
    )
    if groups is None:
        return float((w * changed).sum() / (w * total).sum())
    frame = pd.DataFrame(
        {"group": np.asarray(groups), "num": w * changed, "den": w * total}
    )
    sums = frame.groupby("group")[["num", "den"]].sum()
    return sums["num"] / sums["den"]


def sales_per_customer(sales_mwh, customers) -> np.ndarray:
    """Annual sales per customer in kWh.

    Parameters
    ----------
    sales_mwh : array-like
        Sales to the residential class in MWh.
    customers : array-like
        Residential customers; a place without customers returns NaN.

    Returns
    -------
    numpy.ndarray
        kWh per customer.

    Examples
    --------
    >>> sales_per_customer([9000.0], [1000.0]).tolist()
    [9000.0]
    """
    s = np.asarray(sales_mwh, dtype=float)
    c = np.asarray(customers, dtype=float)
    out = np.full(s.shape, np.nan)
    ok = c > 0
    out[ok] = s[ok] * 1000.0 / c[ok]
    return out


def level_factors(
    per_customer_base,
    per_customer_target,
    climate_ratio_target,
    climate_ratio_base=1.0,
) -> np.ndarray:
    """Change of the use of electricity of each company beyond the climate.

    The measured sales per customer of the target year over those of the base year,
    divided by what the climate alone would have done. What is left is the change of
    level: equipment, behavior, composition of the customers and panels already
    installed (the sales are net of what those panels produce and use).

    Parameters
    ----------
    per_customer_base, per_customer_target : array-like
        kWh per customer of each company in the two years.
    climate_ratio_target, climate_ratio_base : array-like or float
        Electricity that the climate of each year gives, over the one of the base
        year, from :func:`electricity_climate_ratio`.

    Returns
    -------
    numpy.ndarray
        Level factor of each company.

    Raises
    ------
    ValueError
        If a base value or a climate ratio is not positive.

    Examples
    --------
    >>> level_factors([8000.0], [8800.0], [1.05]).round(4).tolist()
    [1.0476]
    """
    base = np.asarray(per_customer_base, dtype=float)
    target = np.asarray(per_customer_target, dtype=float)
    cr_t = np.asarray(climate_ratio_target, dtype=float)
    cr_b = np.asarray(climate_ratio_base, dtype=float)
    if (base <= 0).any() or (cr_t <= 0).any() or (cr_b <= 0).any():
        raise ValueError("Sales per customer and climate ratios must be positive.")
    return (target / base) / (cr_t / cr_b)


def company_level_summary(
    levels: pd.DataFrame,
    customers,
    recent_years: Sequence[int],
    earlier_years: Sequence[int],
    min_recent: int = 3,
) -> pd.DataFrame:
    """Level factor of each company from the factors of several years.

    The level of a company is the mean of its yearly factors over the recent years
    (the years after the change of level of the state, see the module notes). A
    company that has fewer than ``min_recent`` recent years takes the level of the
    state of the recent years times its own deviation from the state in the earlier
    years, or the level of the state if it has no earlier year either.

    Parameters
    ----------
    levels : pandas.DataFrame
        Yearly level factors (see :func:`level_factors`); one row per company and one
        column per year, missing when the company did not report.
    customers : array-like
        Customers of each company in the base year, aligned with ``levels``, used
        as weights of the state.
    recent_years, earlier_years : sequence of int
        Columns of ``levels`` of the recent and of the earlier years.
    min_recent : int
        Fewest recent years for a company to use its own mean.

    Returns
    -------
    pandas.DataFrame
        Same index as ``levels``: ``level_factor``, ``recent_years`` (number of
        years averaged), ``recent_sd`` (spread between those years),
        ``earlier_mean`` and ``source`` (``"company"``, ``"relative"`` or
        ``"state"``). The level of the state is in ``attrs["state_level"]``.

    Raises
    ------
    ValueError
        If no company has ``min_recent`` recent years.

    Examples
    --------
    >>> lv = pd.DataFrame({2019: [1.0, 0.9, 1.1], 2020: [1.1, 1.0, np.nan],
    ...                    2021: [1.1, 1.0, np.nan]}, index=["a", "b", "c"])
    >>> out = company_level_summary(lv, [100.0, 100.0, 100.0], [2020, 2021], [2019],
    ...                             min_recent=2)
    >>> out["source"].tolist(), out["level_factor"].round(3).tolist()
    (['company', 'company', 'relative'], [1.1, 1.0, 1.216])
    """
    recent = levels[list(recent_years)]
    earlier = levels[list(earlier_years)]
    n_recent = recent.notna().sum(axis=1)
    mean_recent = recent.mean(axis=1)
    mean_earlier = earlier.mean(axis=1)
    weight = pd.Series(np.asarray(customers, dtype=float), index=levels.index)
    own = n_recent >= min_recent
    if not own.any():
        raise ValueError("No company has enough recent years.")
    state_recent = float(np.average(mean_recent[own], weights=weight[own]))
    comparable = own & mean_earlier.notna()
    state_earlier = float(
        np.average(mean_earlier[comparable], weights=weight[comparable])
    )
    level = mean_recent.where(own)
    source = pd.Series("company", index=levels.index)
    relative = ~own & mean_earlier.notna()
    level[relative] = state_recent * mean_earlier[relative] / state_earlier
    source[relative] = "relative"
    none = ~own & ~relative
    level[none] = state_recent
    source[none] = "state"
    out = pd.DataFrame(
        {
            "level_factor": level,
            "recent_years": n_recent,
            "recent_sd": recent.std(axis=1),
            "earlier_mean": mean_earlier,
            "source": source,
        }
    )
    out.attrs["state_level"] = state_recent
    return out


def gas_level_factor(
    per_customer_base: float,
    per_customer_target: float,
    degree_days_base: float,
    degree_days_target: float,
    slope_per_1000_dd: float,
    unit_scale: float = 1.0,
) -> float:
    """Change of the natural-gas use per customer beyond the climate.

    The measured change of the gas per customer is compared with what the change of the
    degree days alone would give with the measured slope of the gas per household
    against the heating degree days of the year.

    Parameters
    ----------
    per_customer_base, per_customer_target : float
        Gas per customer in the two years, in any unit.
    degree_days_base, degree_days_target : float
        Heating degree days of the state in the two years (households as weights).
    slope_per_1000_dd : float
        Measured change of the gas per household for 1000 degree days, in the unit
        of the per-customer values multiplied by ``unit_scale``.
    unit_scale : float
        Factor that takes the per-customer values to the unit of the slope.

    Returns
    -------
    float
        Measured ratio over the ratio that the climate gives.

    Raises
    ------
    ValueError
        If the climate alone would give a non-positive amount.

    Examples
    --------
    >>> round(gas_level_factor(20000.0, 19000.0, 3000.0, 2900.0, 5000.0), 4)
    0.9744
    """
    base = per_customer_base * unit_scale
    climate = base + slope_per_1000_dd * (degree_days_target - degree_days_base) / 1000
    if climate <= 0:
        raise ValueError("The climate alone gives a non-positive use of gas.")
    return float((per_customer_target * unit_scale) / climate)


def summarize_levels(factors) -> dict[str, float]:
    """Mean, spread and standard error of the level factors of several years.

    Parameters
    ----------
    factors : array-like
        Level factor of each year (see :func:`gas_level_factor`).

    Returns
    -------
    dict
        ``mean``, ``sd`` (sample standard deviation between years), ``se`` (standard
        error of the mean), ``n`` (number of years), ``min`` and ``max``.

    Raises
    ------
    ValueError
        If there are fewer than two factors.

    Examples
    --------
    >>> out = summarize_levels([0.98, 1.02, 1.00])
    >>> round(out["mean"], 3), round(out["sd"], 3), out["n"]
    (1.0, 0.02, 3.0)
    """
    f = np.asarray(factors, dtype=float)
    if f.size < 2:
        raise ValueError("At least two years are needed to measure the spread.")
    sd = float(f.std(ddof=1))
    return {
        "mean": float(f.mean()),
        "sd": sd,
        "se": sd / float(np.sqrt(f.size)),
        "n": float(f.size),
        "min": float(f.min()),
        "max": float(f.max()),
    }


def project_monthly(
    monthly: pd.DataFrame,
    heating_multiplier,
    cooling_multiplier,
    electricity_level,
    gas_level: float,
) -> pd.DataFrame:
    """Carry the monthly energy of the dwellings to another year.

    Heating and cooling columns are multiplied by the climate factor of the dwelling's
    tract; then all the electricity by the level factor of its company and all the
    natural gas by the level factor of the state. Propane and fuel oil follow the
    climate only (there are no sales by company or state for them in this source).
    The production of the panels already installed is not changed.

    Parameters
    ----------
    monthly : pandas.DataFrame
        One row per dwelling and month with columns ``<fuel>_<use>_kwh``.
    heating_multiplier, cooling_multiplier, electricity_level : array-like
        One value per row of ``monthly``.
    gas_level : float
        Level factor of the natural gas.

    Returns
    -------
    pandas.DataFrame
        Copy of ``monthly`` with the energy columns projected.

    Examples
    --------
    >>> m = pd.DataFrame({"electricity_heating_kwh": [10.0],
    ...                   "electricity_cooling_kwh": [10.0],
    ...                   "electricity_plug_loads_kwh": [10.0],
    ...                   "natural_gas_heating_kwh": [100.0]})
    >>> out = project_monthly(m, [2.0], [0.5], [1.1], 0.9)
    >>> out.iloc[0].round(2).tolist()
    [22.0, 5.5, 11.0, 180.0]
    """
    out = monthly.copy()
    heating = np.asarray(heating_multiplier, dtype=float)
    cooling = np.asarray(cooling_multiplier, dtype=float)
    level = np.asarray(electricity_level, dtype=float)
    for col in out.columns:
        if not col.endswith("_kwh") or col == "electricity_pv_kwh":
            continue
        values = out[col].to_numpy(dtype=float)
        is_heating = "_heating" in col
        is_cooling = "_cooling" in col
        if is_heating:
            values = values * heating
        elif is_cooling:
            values = values * cooling
        if col.startswith("electricity_"):
            values = values * level
        elif col.startswith("natural_gas_"):
            values = values * gas_level
        out[col] = values.astype(out[col].dtype)
    return out
