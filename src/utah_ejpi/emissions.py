"""Emission factors of the electric grid and of the fuels burned in the dwelling.

The grid factors come from the Cambium 2023 data set (month-hour averages of one
generation and emission area), the fuel factors from the best-practice guidance of the
Office of Energy Efficiency and Renewable Energy. Hourly series of 8,760 values follow
the calendar of a year without leap day, in local standard time (no daylight saving),
the convention of the Cambium timestamps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "FUEL_KG_PER_MMBTU",
    "KWH_PER_MMBTU",
    "fuel_factor",
    "gea_of_state",
    "grid_factor",
    "hour_calendar",
    "profile_factor",
    "read_cambium_month_hour",
    "read_historical_intensity",
]

HOURS = 8760
KWH_PER_MMBTU = 293.07107

#: kg of CO2e per million Btu burned on site: (combustion, combustion and
#: precombustion). Table 2 of the guidance (``doe_bto_2025``).
FUEL_KG_PER_MMBTU: dict[str, tuple[float, float]] = {
    "natural_gas": (53.11, 66.81),
    "propane": (64.25, 80.65),
    "fuel_oil": (74.21, 88.86),
}

_METRICS = {
    "lrmer": ("lrmer_co2e_c", "lrmer_co2e"),
    "aer_load": ("aer_load_co2e_c", "aer_load_co2e"),
    "srmer": ("srmer_co2e_c", "srmer_co2e"),
}


def hour_calendar() -> tuple[np.ndarray, np.ndarray]:
    """Return the month (1 to 12) and the hour of the day (0 to 23) of each hour.

    Returns
    -------
    tuple of numpy.ndarray
        Two integer arrays of 8,760 values, for a year without leap day.

    Examples
    --------
    >>> month, hour = hour_calendar()
    >>> int(month[0]), int(hour[25]), len(month)
    (1, 1, 8760)
    """
    index = pd.date_range("2018-01-01", periods=HOURS, freq="h")
    return index.month.to_numpy(), index.hour.to_numpy()


def fuel_factor(fuel: str, precombustion: bool = False) -> float:
    """Return the emission factor of a fuel burned on site, in kg CO2e per kWh.

    Parameters
    ----------
    fuel : str
        ``"natural_gas"``, ``"propane"`` or ``"fuel_oil"``.
    precombustion : bool, default False
        Add the emissions of extraction, processing and transport.

    Returns
    -------
    float
        kg of CO2e per kWh of fuel energy.

    Raises
    ------
    KeyError
        If the fuel has no factor.

    Examples
    --------
    >>> round(fuel_factor("natural_gas"), 4)
    0.1812

    References
    ----------
    U.S. Department of Energy (2025), Best Practices for Determining Greenhouse Gas
    Emissions Factors for Building Technology Office Tools, Table 2.
    """
    if fuel not in FUEL_KG_PER_MMBTU:
        raise KeyError(f"no emission factor for the fuel {fuel!r}.")
    return FUEL_KG_PER_MMBTU[fuel][1 if precombustion else 0] / KWH_PER_MMBTU


def gea_of_state(path: str | Path, state: str) -> str:
    """Return the Cambium generation and emission area that covers a state.

    Parameters
    ----------
    path : str or pathlib.Path
        County-to-area table of Cambium (``county_to_gea_mapping_cambium23.csv``).
    state : str
        Two-letter state abbreviation.

    Returns
    -------
    str
        The area of the state.

    Raises
    ------
    ValueError
        If the state is missing or its counties belong to more than one area (the
        caller must then work by county).
    """
    table = pd.read_csv(path, dtype=str)
    areas = table.loc[table["State Abbr"] == state, "Cambium GEA"].unique()
    if len(areas) != 1:
        raise ValueError(f"the state {state!r} has {len(areas)} Cambium areas.")
    return str(areas[0])


def read_cambium_month_hour(path: str | Path, gea: str) -> pd.DataFrame:
    """Read the month-hour table of Cambium and keep one generation area.

    Parameters
    ----------
    path : str or pathlib.Path
        ``Cambium23_allScenarios_month-hour_gea.csv`` (it has five lines of header
        before the column names).
    gea : str
        Generation and emission area, for example ``"NorthernGrid_South"``.

    Returns
    -------
    pandas.DataFrame
        Columns ``scenario``, ``t`` (year), ``month``, ``hour`` and the emission
        metrics, one row per scenario, year, month and hour of the day.

    Raises
    ------
    ValueError
        If the area is not in the table.
    """
    table = pd.read_csv(path, skiprows=5, low_memory=False)
    out = table[table["gea"] == gea]
    if out.empty:
        raise ValueError(f"the area {gea!r} is not in the Cambium table.")
    return out.reset_index(drop=True)


def read_historical_intensity(
    path: str | Path, gea: str, year: int, gwp_ch4: float, gwp_n2o: float
) -> float:
    """Return the in-region combustion intensity of the grid in kg CO2e per kWh.

    Parameters
    ----------
    path : str or pathlib.Path
        Table of historical combustion intensities of the Cambium areas.
    gea : str
        Generation and emission area.
    year : int
        Historical year.
    gwp_ch4, gwp_n2o : float
        100-year global warming potentials used to add methane and nitrous oxide.

    Returns
    -------
    float
        Combustion-only intensity of the generation of the area.

    Raises
    ------
    ValueError
        If the area and year are not in the table.
    """
    table = pd.read_csv(path, skiprows=3)
    row = table[(table["gea"] == gea) & (table["year"] == year)]
    if row.empty:
        raise ValueError(f"no historical intensity for {gea!r} in {year}.")
    r = row.iloc[0]
    kg = (
        r["co2_kg_per_mwh"]
        + gwp_ch4 * r["ch4_kg_per_mwh"]
        + gwp_n2o * r["n2o_kg_per_mwh"]
    )
    return float(kg / 1000.0)


def grid_factor(
    table: pd.DataFrame,
    scenario: str,
    year: float,
    metric: str = "lrmer",
    precombustion: bool = True,
) -> np.ndarray:
    """Return the hourly emission factor of the grid of a year, in kg CO2e per kWh.

    The month-hour averages of the solve years on either side of ``year`` are
    interpolated linearly.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`read_cambium_month_hour`.
    scenario : str
        Cambium scenario, for example ``"MidCase"``.
    year : float
        Year of the factor; it must lie within the solve years of the table.
    metric : {"lrmer", "aer_load", "srmer"}, default "lrmer"
        Long-run marginal, average (of the load) or short-run marginal rate.
    precombustion : bool, default True
        Include the precombustion emissions.

    Returns
    -------
    numpy.ndarray
        8,760 values.

    Raises
    ------
    KeyError
        If the metric is unknown.
    ValueError
        If the year is outside the table or the scenario is missing.

    Examples
    --------
    >>> rows = [
    ...     {"scenario": "S", "t": t, "month": m, "hour": h, "lrmer_co2e": v,
    ...      "lrmer_co2e_c": v / 2}
    ...     for t, v in ((2025, 200.0), (2030, 100.0))
    ...     for m in range(1, 13) for h in range(24)
    ... ]
    >>> factor = grid_factor(pd.DataFrame(rows), "S", 2027.5)
    >>> round(float(factor[0]), 3)
    0.15
    """
    if metric not in _METRICS:
        raise KeyError(f"unknown metric {metric!r}.")
    column = _METRICS[metric][1 if precombustion else 0]
    sub = table[table["scenario"] == scenario]
    years = np.array(sorted(sub["t"].unique()), float)
    if sub.empty or year < years.min() or year > years.max():
        raise ValueError("the scenario or the year is not in the Cambium table.")
    grid = sub.pivot_table(index=["month", "hour"], columns="t", values=column)
    low = years[years <= year].max()
    high = years[years >= year].min()
    weight = 0.0 if high == low else (year - low) / (high - low)
    values = (1 - weight) * grid[int(low)] + weight * grid[int(high)]
    month, hour = hour_calendar()
    index = pd.MultiIndex.from_arrays([month, hour])
    return values.reindex(index).to_numpy(float) / 1000.0


def profile_factor(profile: np.ndarray, factor: np.ndarray) -> float:
    """Return the factor of a generation or load profile (weighted mean, kg/kWh).

    Parameters
    ----------
    profile : numpy.ndarray
        Hourly energy of the profile (8,760 values, not all zero).
    factor : numpy.ndarray
        Hourly factor of the grid.

    Returns
    -------
    float
        ``sum(profile * factor) / sum(profile)``.

    Raises
    ------
    ValueError
        If the lengths differ or the profile adds up to zero.

    Examples
    --------
    >>> round(profile_factor(np.array([1.0, 3.0]), np.array([0.2, 0.4])), 2)
    0.35
    """
    profile = np.asarray(profile, float)
    factor = np.asarray(factor, float)
    if profile.shape != factor.shape:
        raise ValueError("profile and factor must have the same length.")
    total = profile.sum()
    if total == 0:
        raise ValueError("the profile adds up to zero.")
    return float((profile * factor).sum() / total)
