"""Rooftop photovoltaic potential of the modeled dwellings.

The roof of each modeled dwelling (ResStock gives the area of its own roof) is turned
into the area of modules that it could host, with national statistics of the roof area
that is suitable for photovoltaics. A dwelling is suitable or not by a random draw
whose probability depends on the size class of the building, so that the share of
dwellings with no usable roof is kept. The area of modules is split among the
orientations of the roof planes, the system is sized by the smaller of the usable area
and the annual consumption of the household, and the hourly generation is the area
times the hourly energy per square meter of module of the pixel of the dwelling
(computed outside this package, one column per orientation).

The suitability criteria are the ones of Gagnon and others (2016): shading, azimuth
from east to west through south, tilt up to 60 degrees and at least 10 square meters of
suitable area. Probabilities, area shares and the module-to-roof ratios come from the
same report and from Gagnon and others (2018). They are national statistics, not
measurements of the roofs of the state; the size class of a dwelling and the split of
the southeast and southwest planes are assumptions of this package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utah_ejpi.justice_distributive import resampled_ratios

__all__ = [
    "MODULE_DENSITY_KW_PER_M2",
    "MODULE_TO_ROOF_RATIO",
    "ORIENTATION_SHARES",
    "SUITABLE_AREA_SHARE",
    "SUITABLE_PROBABILITY",
    "SEASON_OF_MONTH",
    "combine_seasonal_summaries",
    "effective_hourly_yield",
    "installed_price_summary",
    "module_band_by_year",
    "pv_generation",
    "scale_by_season",
    "season_scale",
    "size_system",
    "tract_pv_summary",
    "usable_module_area",
]

#: Probability that a building has at least one suitable roof plane, by size class of
#: its footprint: small (below 5,000 square feet), medium (5,000 to 25,000) and large.
#: Gagnon and others (2018): 82 percent of the small buildings of the country and more
#: than 99 percent of the larger ones.
SUITABLE_PROBABILITY = {"small": 0.82, "medium": 0.99, "large": 0.99}

#: Share of the total roof area of the buildings of each class that is suitable,
#: including the buildings with no suitable plane (Gagnon and others, 2016, 128
#: cities with lidar data).
SUITABLE_AREA_SHARE = {"small": 0.26, "medium": 0.49, "large": 0.66}

#: Ratio of module area to suitable roof area (Gagnon and others, 2016, table 1).
MODULE_TO_ROOF_RATIO = {"pitched": 0.98, "flat": 0.70}

#: Share of the module area on each orientation for pitched roofs: the national mean
#: distribution of the planes of small buildings (Gagnon and others, 2016, table A-3),
#: with the southeast and southwest planes split in halves between south and east and
#: between south and west (a simplification of this package).
ORIENTATION_SHARES = {"south": 0.49, "east": 0.26, "west": 0.25}

#: Season of each month, as the photovoltaic chain adds its seasonal totals
#: (winter is December to February).
SEASON_OF_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON",
}  # fmt: skip

#: Power per square meter of module of the chain that gives the hourly energy: module
#: efficiency of 0.20 at 1 kW per square meter (``eta_ref`` of its planes).
MODULE_DENSITY_KW_PER_M2 = 0.20


def usable_module_area(
    roof_area_m2: np.ndarray,
    size_class: np.ndarray,
    flat: np.ndarray,
    rng: np.random.Generator,
    min_area_m2: float = 10.0,
    probability: dict[str, float] | None = None,
    area_share: dict[str, float] | None = None,
    ratio: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Area of modules that the roof of each dwelling can host, with a random draw.

    A dwelling is suitable with the probability of its size class. When it is, its
    suitable roof area is the area share of the class divided by that probability (so
    that the mean over all the buildings of the class is the area share) times its roof
    area, and the module area is that times the module-to-roof ratio. A dwelling whose
    module area is below ``min_area_m2`` is not suitable. A dwelling with no roof (the
    intermediate floors of a building of five or more units) has no usable area.

    Parameters
    ----------
    roof_area_m2 : numpy.ndarray
        Area of the roof of the dwelling, in square meters (NaN or 0 when it has none).
    size_class : numpy.ndarray
        ``"small"``, ``"medium"`` or ``"large"``, the footprint class of the building.
    flat : numpy.ndarray
        True for a flat roof (module-to-roof ratio of flat roofs).
    rng : numpy.random.Generator
        Source of the suitability draws.
    min_area_m2 : float
        Smallest module area of a suitable dwelling.
    probability, area_share, ratio : dict, optional
        Replace :data:`SUITABLE_PROBABILITY`, :data:`SUITABLE_AREA_SHARE` and
        :data:`MODULE_TO_ROOF_RATIO`.

    Returns
    -------
    pandas.DataFrame
        ``suitable`` (1.0 or 0.0) and ``module_area_m2``.

    Raises
    ------
    ValueError
        If a size class is not known.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> out = usable_module_area(
    ...     np.full(1000, 100.0), np.full(1000, "small"), np.zeros(1000, bool), rng)
    >>> bool(abs(out["module_area_m2"].mean() - 100 * 0.26 * 0.98) < 1.5)
    True
    """
    probability = SUITABLE_PROBABILITY if probability is None else probability
    area_share = SUITABLE_AREA_SHARE if area_share is None else area_share
    ratio = MODULE_TO_ROOF_RATIO if ratio is None else ratio
    size_class = np.asarray(size_class)
    unknown = set(np.unique(size_class)) - set(probability)
    if unknown:
        raise ValueError(f"unknown size class: {sorted(unknown)}")
    p = np.array([probability[c] for c in size_class], float)
    conditional = np.minimum(
        np.array([area_share[c] for c in size_class], float) / p, 1.0
    )
    roof = np.nan_to_num(np.asarray(roof_area_m2, float), nan=0.0)
    to_roof = np.where(np.asarray(flat, bool), ratio["flat"], ratio["pitched"])
    draw = rng.random(len(roof)) < p
    area = draw * conditional * roof * to_roof
    area = np.where(area >= min_area_m2, area, 0.0)
    return pd.DataFrame(
        {"suitable": (area > 0.0).astype(float), "module_area_m2": area}
    )


def effective_hourly_yield(
    hourly_yield: pd.DataFrame,
    shares: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hourly energy per square meter of module of a pitched and of a flat roof.

    A pitched roof is the mean of the orientations weighted by ``shares``; a flat roof
    is approximated by the south orientation.

    Parameters
    ----------
    hourly_yield : pandas.DataFrame
        One row per hour and the columns ``south``, ``east`` and ``west``, in kWh per
        square meter of module.
    shares : dict, optional
        Replaces :data:`ORIENTATION_SHARES`; it must add up to 1.

    Returns
    -------
    tuple of numpy.ndarray
        Yield of a pitched roof and of a flat roof, one value per hour.

    Raises
    ------
    ValueError
        If the shares do not add up to 1.

    Examples
    --------
    >>> y = pd.DataFrame({"south": [1.0, 2.0], "east": [0.5, 1.0], "west": [0.5, 1.0]})
    >>> pitched, flat = effective_hourly_yield(y, {"south": 0.5, "east": 0.25,
    ...                                            "west": 0.25})
    >>> pitched.tolist(), flat.tolist()
    ([0.75, 1.5], [1.0, 2.0])
    """
    shares = ORIENTATION_SHARES if shares is None else shares
    if not np.isclose(sum(shares.values()), 1.0):
        raise ValueError("orientation shares must add up to 1")
    pitched = sum(
        share * hourly_yield[name].to_numpy(float) for name, share in shares.items()
    )
    return np.asarray(pitched, float), hourly_yield["south"].to_numpy(float)


def size_system(
    usable_area_m2: np.ndarray,
    annual_consumption_kwh: np.ndarray,
    annual_yield_kwh_per_m2: np.ndarray,
    density_kw_per_m2: float = MODULE_DENSITY_KW_PER_M2,
) -> pd.DataFrame:
    """Size of the system: the smaller of the usable area and the consumption.

    The area that would generate the annual electricity consumption of the household
    is its consumption over the annual energy per square meter of module; the system
    uses the smaller of that area and the usable area of the roof, so that a large roof
    is not credited with generation that the household cannot use.

    Parameters
    ----------
    usable_area_m2 : numpy.ndarray
        Area of modules that the roof can host.
    annual_consumption_kwh : numpy.ndarray
        Annual electricity consumption of the household.
    annual_yield_kwh_per_m2 : numpy.ndarray
        Annual energy per square meter of module at the pixel of the dwelling.
    density_kw_per_m2 : float
        Power per square meter of module.

    Returns
    -------
    pandas.DataFrame
        ``area_m2``, ``capacity_kw`` and ``annual_kwh``.

    Examples
    --------
    >>> out = size_system(np.array([40.0, 40.0]), np.array([2000.0, 20000.0]),
    ...                   np.array([250.0, 250.0]))
    >>> out["area_m2"].tolist(), out["capacity_kw"].tolist()
    ([8.0, 40.0], [1.6, 8.0])
    """
    usable = np.asarray(usable_area_m2, float)
    consumption = np.maximum(np.asarray(annual_consumption_kwh, float), 0.0)
    yield_ = np.asarray(annual_yield_kwh_per_m2, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        needed = np.where(yield_ > 0.0, consumption / yield_, 0.0)
    area = np.minimum(usable, needed)
    return pd.DataFrame(
        {
            "area_m2": area,
            "capacity_kw": area * density_kw_per_m2,
            "annual_kwh": area * yield_,
        }
    )


def pv_generation(
    area_m2: np.ndarray,
    flat: np.ndarray,
    pitched_yield: np.ndarray,
    flat_yield: np.ndarray,
) -> np.ndarray:
    """Hourly generation of each dwelling.

    Parameters
    ----------
    area_m2 : numpy.ndarray
        Area of modules of each dwelling (``area_m2`` of :func:`size_system`).
    flat : numpy.ndarray
        True for a flat roof.
    pitched_yield, flat_yield : numpy.ndarray
        Hourly energy per square meter of module (:func:`effective_hourly_yield`).

    Returns
    -------
    numpy.ndarray
        Array of shape (dwellings, hours) in kWh.

    Examples
    --------
    >>> g = pv_generation(np.array([10.0, 10.0]), np.array([False, True]),
    ...                   np.array([0.5, 1.0]), np.array([1.0, 2.0]))
    >>> g.tolist()
    [[5.0, 10.0], [10.0, 20.0]]
    """
    area = np.asarray(area_m2, float)
    is_flat = np.asarray(flat, bool)
    return np.outer(area * ~is_flat, pitched_yield) + np.outer(
        area * is_flat, flat_yield
    )


def tract_pv_summary(
    table: pd.DataFrame,
    min_buildings: int = 30,
    unit: str = "building_id",
    weight: str = "weight",
    draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Rooftop potential of each tract, with an interval from resampling the dwellings.

    The interval covers the sampling of the modeled dwellings of the tract for one
    realization of the suitability draw; the variation between draws is obtained by
    repeating :func:`usable_module_area` and summarizing the results.

    Parameters
    ----------
    table : pandas.DataFrame
        ``GEOID``, ``unit``, ``weight``, ``suitable`` (:func:`usable_module_area`),
        ``capacity_kw``, ``annual_kwh`` (:func:`size_system`) and
        ``consumption_kwh`` (annual electricity of the household).
    min_buildings : int
        Tracts with fewer modeled buildings are marked ``few_buildings``.
    unit, weight, draws, seed
        As in :func:`utah_ejpi.justice_distributive.resampled_ratios`.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``buildings``, ``few_buildings`` and, each with ``_low`` and
        ``_high``: ``no_roof_share`` (households whose roof cannot host a system),
        ``mean_capacity_kw``, ``mean_annual_kwh`` (per household) and ``coverage``
        (generation over consumption).

    Examples
    --------
    >>> t = pd.DataFrame({"GEOID": "a", "building_id": [1, 2], "weight": 1.0,
    ...                   "suitable": [1.0, 0.0], "capacity_kw": [4.0, 0.0],
    ...                   "annual_kwh": [6000.0, 0.0],
    ...                   "consumption_kwh": [6000.0, 6000.0]})
    >>> out = tract_pv_summary(t, draws=20).iloc[0]
    >>> out["no_roof_share"], out["mean_annual_kwh"], out["coverage"]
    (0.5, 3000.0, 0.5)
    """
    t = table.copy()
    t["_no_roof"] = 1.0 - t["suitable"].to_numpy(float)
    specs = {
        "no_roof_share": ("_no_roof", None),
        "mean_capacity_kw": ("capacity_kw", None),
        "mean_annual_kwh": ("annual_kwh", None),
        "coverage": ("annual_kwh", "consumption_kwh"),
    }
    out = resampled_ratios(t, specs, unit=unit, weight=weight, draws=draws, seed=seed)
    buildings = t.groupby("GEOID")[unit].nunique().rename("buildings").reset_index()
    out = buildings.merge(out, on="GEOID")
    out.insert(2, "few_buildings", out["buildings"] < min_buildings)
    return out


def combine_seasonal_summaries(
    summaries: list[pd.DataFrame], years: list[int]
) -> pd.DataFrame:
    """Mean over several periods of the seasonal energy by site and plane.

    Each summary is the mean of one run of the chain over some years; the combined
    table is the mean over all the years, each run weighted by its number of years.

    Parameters
    ----------
    summaries : list of pandas.DataFrame
        Tables with ``site_id``, ``plane`` and numeric columns (for example
        ``kwh_m2_DJF``), one per run.
    years : list of int
        Number of years of each run.

    Returns
    -------
    pandas.DataFrame
        One row per site and plane with the weighted mean of the numeric columns of
        the first table that every summary has.

    Raises
    ------
    ValueError
        If the lists differ in length or the runs do not have the same sites and
        planes.

    Examples
    --------
    >>> a = pd.DataFrame({"site_id": ["s"], "plane": ["roof_south"], "kwh_m2": [10.0]})
    >>> b = a.assign(kwh_m2=40.0)
    >>> combine_seasonal_summaries([a, b], [1, 3])["kwh_m2"].tolist()
    [32.5]
    """
    if len(summaries) != len(years):
        raise ValueError("There must be one number of years for each summary.")
    keys = ["site_id", "plane"]
    indexed = [t.set_index(keys).sort_index() for t in summaries]
    for t in indexed[1:]:
        if not t.index.equals(indexed[0].index):
            raise ValueError("The runs do not have the same sites and planes.")
    columns = [
        c
        for c in indexed[0].columns
        if all(c in t.columns for t in indexed)
        and all(pd.api.types.is_numeric_dtype(t[c]) for t in indexed)
    ]
    weights = np.asarray(years, dtype=float)
    total = sum(w * t[columns] for w, t in zip(weights, indexed, strict=True))
    return (total / weights.sum()).reset_index()


def season_scale(
    base: pd.DataFrame,
    target: pd.DataFrame,
    shares: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Ratio of the seasonal energy of a target period to that of a base period.

    The hourly series of the base year keep their shape; each season is multiplied by
    the ratio of the mean energy of the target period over the energy of the base year
    at the same site, so that the radiation level of the target period is reproduced.

    Parameters
    ----------
    base, target : pandas.DataFrame
        Seasonal energy per square meter by site and plane: columns ``site_id``,
        ``plane`` (``roof_south``, ``roof_east``, ``roof_west``) and ``kwh_m2_DJF``,
        ``kwh_m2_MAM``, ``kwh_m2_JJA``, ``kwh_m2_SON``.
    shares : dict, optional
        Shares of the orientations of a pitched roof (default
        :data:`ORIENTATION_SHARES`).

    Returns
    -------
    pandas.DataFrame
        One row per site with ``pitched_DJF`` ... ``pitched_SON`` (roof with the mix
        of orientations) and ``flat_DJF`` ... ``flat_SON`` (south plane).

    Raises
    ------
    ValueError
        If a site or a plane of the base is missing in the target.

    Examples
    --------
    >>> cols = ["kwh_m2_DJF", "kwh_m2_MAM", "kwh_m2_JJA", "kwh_m2_SON"]
    >>> rows = [("s", p, 10.0, 20.0, 30.0, 40.0)
    ...         for p in ("roof_south", "roof_east", "roof_west")]
    >>> b = pd.DataFrame(rows, columns=["site_id", "plane", *cols])
    >>> t = b.assign(kwh_m2_JJA=33.0)
    >>> season_scale(b, t).loc["s", ["pitched_JJA", "flat_DJF"]].round(2).tolist()
    [1.1, 1.0]
    """
    shares = ORIENTATION_SHARES if shares is None else shares
    seasons = ["DJF", "MAM", "JJA", "SON"]
    columns = [f"kwh_m2_{s}" for s in seasons]
    b = base.set_index(["site_id", "plane"])[columns]
    t = target.set_index(["site_id", "plane"])[columns]
    if not b.index.isin(t.index).all():
        raise ValueError("Some site or plane of the base is missing in the target.")
    t = t.loc[b.index]
    out = {}
    weights = {f"roof_{k}": v for k, v in shares.items()}
    for name, planes in (("pitched", weights), ("flat", {"roof_south": 1.0})):
        num = sum(t.xs(p, level="plane") * w for p, w in planes.items())
        den = sum(b.xs(p, level="plane") * w for p, w in planes.items())
        ratio = num / den
        ratio.columns = [f"{name}_{s}" for s in seasons]
        out[name] = ratio
    return pd.concat(out.values(), axis=1)


def scale_by_season(
    hourly: np.ndarray, month_of_hour: np.ndarray, factors: np.ndarray
) -> np.ndarray:
    """Multiply the hours of each season by its factor.

    Parameters
    ----------
    hourly : numpy.ndarray
        Hourly series, shape (sites, hours).
    month_of_hour : numpy.ndarray
        Month, 1 to 12, of each hour.
    factors : numpy.ndarray
        Factor of each site and season, shape (sites, 4), in the order DJF, MAM, JJA
        and SON.

    Returns
    -------
    numpy.ndarray
        Scaled series, same shape as ``hourly``.

    Examples
    --------
    >>> h = np.ones((1, 4))
    >>> scale_by_season(h, np.array([1, 4, 7, 10]), np.array([[2.0, 3.0, 4.0, 5.0]]))
    array([[2., 3., 4., 5.]])
    """
    order = ["DJF", "MAM", "JJA", "SON"]
    column = np.array([order.index(SEASON_OF_MONTH[int(m)]) for m in month_of_hour])
    return np.asarray(hourly, dtype=float) * np.asarray(factors, dtype=float)[:, column]


def module_band_by_year(
    table: pd.DataFrame,
    year: str = "year",
    power_w: str = "nameplate_capacity_module_1",
    efficiency: str = "efficiency_module_1",
    half_width: float = 0.07,
) -> pd.DataFrame:
    """Find the representative module of each year: the power band around the median.

    A single model covers only a few percent of the installed systems, so the
    module of a year is taken from the systems whose module power is within
    ``half_width`` of the median power of that year: its power and efficiency are
    the medians of that band, and its area is the power over the efficiency at the
    standard irradiance of 1 kW per square meter. Rows without a positive power or
    efficiency (the public data of Berkeley Lab mark missing values with -1) are left
    out.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per system with the year, the nameplate power of its module in
        watts and its efficiency (fraction).
    year, power_w, efficiency : str
        Names of the columns.
    half_width : float
        Half width of the band, as a fraction of the median power.

    Returns
    -------
    pandas.DataFrame
        One row per year with ``systems`` (with module identified), ``median_power_w``,
        ``band_systems``, ``band_share``, ``module_power_w``, ``module_efficiency`` and
        ``module_area_m2``.

    Raises
    ------
    ValueError
        If ``half_width`` is not between 0 and 1.

    Examples
    --------
    >>> t = pd.DataFrame({"year": [2020] * 5,
    ...     "nameplate_capacity_module_1": [300.0, 320.0, 330.0, 340.0, 500.0],
    ...     "efficiency_module_1": [0.18, 0.19, 0.2, 0.2, 0.22]})
    >>> out = module_band_by_year(t).iloc[0]
    >>> int(out["band_systems"]), out["module_power_w"], round(out["module_area_m2"], 2)
    (3, 330.0, 1.65)
    """
    if not 0.0 < half_width < 1.0:
        raise ValueError("half_width must be between 0 and 1")
    valid = table[(table[power_w] > 0) & (table[efficiency] > 0)]
    rows = []
    for key, group in valid.groupby(year):
        median = float(group[power_w].median())
        band = group[
            (group[power_w] >= (1 - half_width) * median)
            & (group[power_w] <= (1 + half_width) * median)
        ]
        power = float(band[power_w].median())
        eff = float(band[efficiency].median())
        rows.append(
            {
                "year": key,
                "systems": len(group),
                "median_power_w": median,
                "band_systems": len(band),
                "band_share": len(band) / len(group),
                "module_power_w": power,
                "module_efficiency": eff,
                "module_area_m2": power / (1000.0 * eff),
            }
        )
    return pd.DataFrame(rows)


def installed_price_summary(
    table: pd.DataFrame,
    by: str | list[str],
    price: str = "total_installed_price",
    size_kw: str = "PV_system_size_DC",
) -> pd.DataFrame:
    """Summarize the installed price per watt of photovoltaic systems by group.

    The price per watt is the installed price paid by the owner before incentives
    over the size in direct current. Rows without a positive price or size (the
    public data of Berkeley Lab mark missing values with -1) are left out.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per system with the price (dollars), the size (kW of direct
        current) and the columns of ``by``.
    by : str or list of str
        Columns that define the groups (for example state and install year).
    price, size_kw : str
        Names of the price and size columns.

    Returns
    -------
    pandas.DataFrame
        One row per group with ``systems``, the 10th, 25th, 50th, 75th and 90th
        percentiles of the price per watt (``p10`` to ``p90``) and the median
        size in kW (``median_kw``).

    Examples
    --------
    >>> t = pd.DataFrame({"state": ["UT"] * 3 + ["CO"],
    ...     "total_installed_price": [30000.0, 24000.0, -1.0, 20000.0],
    ...     "PV_system_size_DC": [10.0, 8.0, 5.0, 5.0]})
    >>> out = installed_price_summary(t, "state")
    >>> out.set_index("state")["p50"].round(2).to_dict()
    {'CO': 4.0, 'UT': 3.0}
    """
    keys = [by] if isinstance(by, str) else list(by)
    valid = table[(table[price] > 0) & (table[size_kw] > 0)].copy()
    valid["_per_watt"] = valid[price] / (1000.0 * valid[size_kw])
    grouped = valid.groupby(keys)
    out = grouped["_per_watt"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    out.columns = ["p10", "p25", "p50", "p75", "p90"]
    out.insert(0, "systems", grouped.size())
    out["median_kw"] = grouped[size_kw].median()
    return out.reset_index()
