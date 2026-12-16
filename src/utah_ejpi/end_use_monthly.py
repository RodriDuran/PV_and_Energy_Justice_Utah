"""Monthly energy of each modeled dwelling by end use and fuel.

The cost of the energy of a household is the bill of a month, and the tiers of a
tariff depend on the whole consumption of the month, so the bill has to be
computed for each modeled dwelling and averaged afterwards: the bill of the mean
consumption of a tract is not the mean bill of its dwellings. This module reduces
the 15-minute series of ResStock (see :mod:`utah_ejpi.hourly`) to the energy of
every calendar month, for each dwelling in each tract that it stands for.

The energy of a dwelling in a tract is the same quantity that the hourly profile
of the tract adds up (:func:`utah_ejpi.hourly.build_tract_profiles`): the end uses
of heating and cooling are multiplied by the climate factor of the dwelling in the
tract, and, when the daily temperatures are given, they take the monthly shape of
the response of the load of the dwelling to the temperature of the tract; the
other end uses are taken as modeled. Weighting the rows of a tract by ``coef``
(which adds up to one) gives the monthly energy of the tract of the profile.

The end uses of ResStock are about 40 combinations of fuel and use. They are kept
as they are, and the groups by energy need live in a table of equivalences
(``data/end_use_groups.csv``, :func:`read_end_use_groups`) that can be changed
without recomputing anything: :func:`group_monthly` adds the end uses of each
group.

Time. The months are those of the local standard time of the state, after
rotating each series by its clock shift (see :mod:`utah_ejpi.hourly`). The
billing months of the utilities do not coincide with the calendar months; the
effect on the monthly pattern was measured against the totals of the Energy
Information Administration.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Collection, Mapping, Sequence
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .hourly import (
    HOURS,
    fit_temperature_response,
    hourly_components,
    read_dwelling_hourly,
    reshape_load,
    short_name,
    tract_hourly_temperature,
)

__all__ = [
    "ID_COLUMNS",
    "SOLAR_GROUP",
    "build_dwelling_monthly",
    "group_monthly",
    "read_end_use_groups",
    "tract_monthly_means",
]

logger = logging.getLogger(__name__)

#: Columns that identify a row of the monthly table.
ID_COLUMNS = ("GEOID", "building_id", "month", "coef")
#: Group of the photovoltaic generation of the dwellings that already have panels.
SOLAR_GROUP = "solar_generation"
#: Kilowatt hours in one thousand Btu.
KWH_PER_KBTU = 0.293071
_HEATING = re.compile(r"\.heating")
_COOLING = re.compile(r"\.cooling")


def read_end_use_groups(path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Read the table that assigns each end use of ResStock to a group.

    Parameters
    ----------
    path : path-like, optional
        A table with the columns ``fuel``, ``end_use`` and ``group``. By default
        the table that comes with the package.

    Returns
    -------
    pandas.DataFrame
        The table plus ``column``, the short name of the energy column of the
        series (for example ``"electricity_heating_kwh"``).

    Raises
    ------
    ValueError
        If a column is missing or a combination of fuel and end use is repeated.

    Examples
    --------
    >>> groups = read_end_use_groups()
    >>> groups.loc[groups["column"] == "natural_gas_hot_water_kwh", "group"].item()
    'hot_water'
    """
    if path is None:
        source = resources.files("utah_ejpi").joinpath("data/end_use_groups.csv")
        table = pd.read_csv(str(source))
    else:
        table = pd.read_csv(path)
    missing = {"fuel", "end_use", "group"} - set(table.columns)
    if missing:
        raise ValueError(f"The table of groups lacks the columns {sorted(missing)}.")
    table["column"] = table["fuel"] + "_" + table["end_use"] + "_kwh"
    repeated = table.loc[table["column"].duplicated(), "column"].tolist()
    if repeated:
        raise ValueError(f"End uses assigned to more than one group: {repeated}.")
    return table


def _climate_use(column: str) -> str:
    """Climate group of a ResStock column: heating, cooling or none."""
    if _HEATING.search(column):
        return "heating"
    if _COOLING.search(column):
        return "cooling"
    return "none"


def build_dwelling_monthly(
    coefficients: pd.DataFrame,
    series_dir: str | os.PathLike,
    clock_shift_hours: int | Mapping[int, int] | pd.Series,
    upgrade: int = 0,
    tract_daily_temperature: pd.DataFrame | None = None,
    station_daily_temperature: pd.DataFrame | None = None,
    dwelling_station: Mapping[int, str] | pd.Series | None = None,
    groups: pd.DataFrame | None = None,
    wood_dwellings: Collection[int] | None = None,
    wood_efficiency: float = 0.57,
) -> pd.DataFrame:
    """Monthly energy by end use of every modeled dwelling in every tract it serves.

    Each series is read once. The energy of a dwelling in a tract is the monthly
    sum of its hourly series, with the heating and cooling columns multiplied by
    the climate factor of the dwelling in the tract and, when the daily
    temperatures are given, distributed over the months with the shape of the
    response of its load to the temperature of the tract (as in
    :func:`utah_ejpi.hourly.build_tract_profiles`, so that the annual energy is the
    same with or without the shape).

    Parameters
    ----------
    coefficients : pandas.DataFrame
        Output of :func:`utah_ejpi.hourly.donor_coefficients`: ``GEOID``,
        ``building_id``, ``coef``, ``coef_heating`` and ``coef_cooling``.
    series_dir : path-like
        Folder with ``<building id>-<upgrade>.parquet`` for every dwelling used.
    clock_shift_hours : int or mapping or pandas.Series
        Hours by which the clock of the series runs ahead of the local standard
        time: one value, or one per ``building_id``.
    upgrade : int
        ResStock upgrade of the files (0 is the baseline).
    tract_daily_temperature, station_daily_temperature, dwelling_station
        As in :func:`utah_ejpi.hourly.build_tract_profiles`; all three or none.
    groups : pandas.DataFrame, optional
        Table of end uses (:func:`read_end_use_groups`). It is used to check that
        every energy column of the series belongs to a group.
    wood_dwellings : collection of int, optional
        Buildings that heat with wood. ResStock does not report the wood they burn,
        so their heating load is divided by ``wood_efficiency`` and written in the
        column ``wood_heating_kwh`` (zero for the other dwellings); the column is
        added only when this argument is given.
    wood_efficiency : float
        Share of the energy of the wood that reaches the air of the home (0.57 is
        the ratio of the heat that ResStock delivers to its wood dwellings to the
        wood that the households of the 2020 Residential Energy Consumption Survey
        burn for heating).

    Returns
    -------
    pandas.DataFrame
        One row per tract, dwelling and month (1 to 12) with ``GEOID``,
        ``building_id``, ``month``, ``coef`` (share of the tract that the dwelling
        stands for, without the climate factor) and one column per fuel and end use
        in kWh per dwelling and month (for example
        ``"electricity_heating_kwh"``; the photovoltaic generation is negative).

    Raises
    ------
    FileNotFoundError
        If a series is missing.
    ValueError
        If only some of the three arguments of the shape are given, a tract or
        station lacks daily temperatures, a dwelling lacks a clock shift, an
        energy column of the series belongs to no group, or the efficiency of the
        wood is not positive.

    Examples
    --------
    >>> build_dwelling_monthly(coefficients, series_dir, 2)  # doctest: +SKIP
    """
    shaping = [
        tract_daily_temperature is not None,
        station_daily_temperature is not None,
        dwelling_station is not None,
    ]
    if any(shaping) and not all(shaping):
        raise ValueError(
            "The shape needs the daily temperatures of the tracts and of the "
            "stations and the station of each dwelling."
        )
    if wood_dwellings is not None and wood_efficiency <= 0.0:
        raise ValueError("The efficiency of the wood must be positive.")
    wood_set = set(wood_dwellings) if wood_dwellings is not None else None
    series_dir = Path(series_dir)
    ids = np.sort(coefficients["building_id"].unique())

    def file_of(building_id: int) -> Path:
        return series_dir / f"{int(building_id)}-{upgrade}.parquet"

    if isinstance(clock_shift_hours, (int, np.integer)):
        fixed = int(clock_shift_hours)

        def shift_of(building_id: int) -> int:
            return fixed

    else:
        shifts = dict(clock_shift_hours)
        missing = set(ids) - set(shifts)
        if missing:
            raise ValueError(f"No clock shift for {len(missing)} dwellings.")

        def shift_of(building_id: int) -> int:
            return int(shifts[building_id])

    first = file_of(ids[0])
    if not first.exists():
        raise FileNotFoundError(f"Time series not found: {first}")
    components = hourly_components(pq.read_schema(first).names)
    energy = [c for c in components if c.endswith("..kwh")]
    names = [short_name(c) for c in energy]
    if groups is None:
        groups = read_end_use_groups()
    unassigned = sorted(set(names) - set(groups["column"]))
    if unassigned:
        raise ValueError(f"Energy columns that belong to no group: {unassigned}.")
    climate = np.array([_climate_use(c) for c in energy])
    out_names = names
    if wood_set is not None:
        out_names = [*names, "wood_heating_kwh"]
        climate = np.append(climate, "heating")
    outdoor = short_name("out.outdoor_air_drybulb_temp..c")
    load_names = {
        use: [
            short_name(c)
            for c in components
            if c.startswith("out.load.") and _climate_use(c) == use
        ]
        for use in ("heating", "cooling")
    }
    if all(shaping):
        missing = set(coefficients["GEOID"]) - set(tract_daily_temperature.index)
        if missing:
            raise ValueError(f"No daily temperatures for {len(missing)} tracts.")
        dwelling_station = dict(dwelling_station)
        missing = set(dwelling_station.values()) - set(station_daily_temperature.index)
        if missing:
            raise ValueError(f"No daily temperatures for stations {sorted(missing)}.")

    month_of_hour = pd.date_range("2018-01-01", periods=HOURS, freq="h").month
    one_hot = (month_of_hour.to_numpy()[:, None] == np.arange(1, 13)).astype(np.float64)
    by_building = {b: g for b, g in coefficients.groupby("building_id")}
    blocks: list[np.ndarray] = []
    keys: list[tuple[str, int, float]] = []
    for n, building_id in enumerate(ids, start=1):
        use = by_building[building_id]
        series = read_dwelling_hourly(
            file_of(building_id),
            components,
            shift_of(building_id),
        )
        hourly = series[names].to_numpy(dtype=np.float64)
        base = one_hot.T @ hourly
        if wood_set is not None:
            wood = np.zeros(HOURS)
            if int(building_id) in wood_set:
                heat_load = series[load_names["heating"]].sum(axis=1).to_numpy()
                wood = heat_load * KWH_PER_KBTU / wood_efficiency
            hourly = np.column_stack([hourly, wood])
            base = one_hot.T @ hourly
        annual = hourly.sum(axis=0)
        shapes: dict[str, np.ndarray] = {}
        if all(shaping):
            station_daily = station_daily_temperature.loc[
                dwelling_station[building_id]
            ].to_numpy()
            tract_t = tract_hourly_temperature(
                series[outdoor].to_numpy(),
                station_daily,
                tract_daily_temperature.loc[use["GEOID"]].to_numpy(),
            )
            for kind in ("heating", "cooling"):
                kind_load = series[load_names[kind]].sum(axis=1).to_numpy()
                response = fit_temperature_response(
                    kind_load, series[outdoor].to_numpy(), kind
                )
                if response is not None:
                    shapes[kind] = reshape_load(
                        kind_load, response, series[outdoor].to_numpy(), tract_t
                    )
        coef = use["coef"].to_numpy()
        factor = {
            "none": np.ones(len(use)),
            "heating": use["coef_heating"].to_numpy() / coef,
            "cooling": use["coef_cooling"].to_numpy() / coef,
        }
        for k, (geoid, share) in enumerate(zip(use["GEOID"], coef, strict=True)):
            block = base.copy()
            for kind in ("heating", "cooling"):
                mask = climate == kind
                shape = shapes.get(kind)
                total = shape[k].sum() if shape is not None else 0.0
                if total > 0:
                    month_share = one_hot.T @ (shape[k] / total)
                    block[:, mask] = np.outer(month_share, annual[mask])
                block[:, mask] *= factor[kind][k]
            blocks.append(block.astype(np.float32))
            keys.append((geoid, int(building_id), float(share)))
        if n % 500 == 0:
            logger.info("dwellings read: %d of %d", n, len(ids))

    values = np.concatenate(blocks, axis=0)
    out = pd.DataFrame(values, columns=out_names)
    out.insert(0, "coef", np.repeat([k[2] for k in keys], 12))
    out.insert(0, "month", np.tile(np.arange(1, 13), len(keys)))
    out.insert(0, "building_id", np.repeat([k[1] for k in keys], 12))
    out.insert(0, "GEOID", np.repeat([k[0] for k in keys], 12))
    return out


def group_monthly(
    monthly: pd.DataFrame,
    groups: pd.DataFrame | None = None,
    include_solar: bool = False,
) -> pd.DataFrame:
    """Add the end uses of each group, by fuel.

    Parameters
    ----------
    monthly : pandas.DataFrame
        Output of :func:`build_dwelling_monthly`.
    groups : pandas.DataFrame, optional
        Table of end uses (:func:`read_end_use_groups`); by default the table that
        comes with the package.
    include_solar : bool
        If false (the default) the photovoltaic generation of the dwellings that
        already have panels is left out, so that the energy is the one the dwelling
        uses; if true it is added as the group :data:`SOLAR_GROUP`, and the
        electricity of the dwelling is the net that the utility delivers.

    Returns
    -------
    pandas.DataFrame
        The identifying columns of :data:`ID_COLUMNS` and one column per group and
        fuel in kWh, named ``"<group>_<fuel>_kwh"`` (for example
        ``"heating_natural_gas_kwh"``), only for the combinations that exist.

    Raises
    ------
    ValueError
        If an energy column of the table belongs to no group.

    Examples
    --------
    >>> group_monthly(monthly)  # doctest: +SKIP
    """
    if groups is None:
        groups = read_end_use_groups()
    energy = [c for c in monthly.columns if c not in ID_COLUMNS]
    unassigned = sorted(set(energy) - set(groups["column"]))
    if unassigned:
        raise ValueError(f"Energy columns that belong to no group: {unassigned}.")
    out = monthly[list(ID_COLUMNS)].copy()
    table = groups[groups["column"].isin(energy)]
    if not include_solar:
        table = table[table["group"] != SOLAR_GROUP]
    for (group, fuel), part in table.groupby(["group", "fuel"]):
        out[f"{group}_{fuel}_kwh"] = monthly[part["column"].tolist()].sum(axis=1)
    return out


def tract_monthly_means(
    frame: pd.DataFrame, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Mean energy of the dwellings of each tract and month, weighted by ``coef``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`build_dwelling_monthly` or :func:`group_monthly`.
    columns : sequence of str, optional
        Energy columns to average; by default every column that is not an
        identifier.

    Returns
    -------
    pandas.DataFrame
        One row per tract and month with the weighted mean of each column (kWh per
        dwelling and month), which is the monthly energy of the tract of the
        hourly profile.

    Examples
    --------
    >>> tract_monthly_means(monthly)  # doctest: +SKIP
    """
    if columns is None:
        columns = [c for c in frame.columns if c not in ID_COLUMNS]
    weighted = frame[list(columns)].mul(frame["coef"], axis=0)
    weighted["GEOID"] = frame["GEOID"]
    weighted["month"] = frame["month"]
    totals = weighted.groupby(["GEOID", "month"])[list(columns)].sum()
    weights = frame.groupby(["GEOID", "month"])["coef"].sum()
    return totals.div(weights, axis=0).reset_index()
