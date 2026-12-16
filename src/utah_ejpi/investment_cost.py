"""Entry cost of rooftop panels, heat pumps and envelope measures, and its evaluation.

The block turns a technology into the money a household has to put up, in the
prices and with the aids of one year, and compares it with what the household earns
and saves. Every price and rule lives in a table of the package (``investment_costs``,
``policy_rules``, ``financing_cases`` and ``price_indices``), each row with its source
and a link, so no amount is written in the code.

Gross cost. Panels cost the installed price per watt of the year times the power of
the system, which is a whole number of modules of the module of the year. A heat pump
costs the equipment and the installation of a typical ducted unit of 3 tons (Energy
Information Administration), brought to the year with the producer price index of
heating and cooling equipment for the equipment and the consumer price index for the
installation and the switching of fuel, plus a per-ton slope for the size of each
dwelling. The envelope costs the unit prices per square foot of the National
Residential Efficiency Measures Database times the area of the dwelling.

Net entry cost. The credits and caps of the year are subtracted from the gross cost
and the result is never below zero. A year or a technology with no rule has no aid.

Two evaluations. The first compares the net entry cost with the income of the
household. The second spreads it in equal yearly payments (an annuity) with the rate
and the term of a real financing case and compares the payment with the yearly
saving of the bill.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources

import numpy as np
import pandas as pd

__all__ = [
    "HEAT_PUMP_ORIGINS",
    "annual_payment",
    "annuity_factor",
    "central_ac_gross_cost",
    "central_ac_tons",
    "cost_value",
    "credit_amounts",
    "joint_credit_cap",
    "entry_burden_by_decile",
    "mix_by_group",
    "envelope_gross_cost",
    "financing_payment",
    "heat_pump_gross_cost",
    "heat_pump_origin",
    "index_ratio",
    "module_of_year",
    "net_annual_balance",
    "net_entry_cost",
    "pv_gross_cost",
    "read_package_table",
    "read_policy_registry",
    "utility_rebate_amounts",
    "size_system_by_modules",
]

#: Fuels and equipment that a heat pump can replace and the switching item of each
#: (a dwelling that already has a heat pump has no switching cost).
HEAT_PUMP_ORIGINS = {
    "natural_gas_furnace": "switching_natural_gas_furnace_to_ashp_mountain",
    "fuel_oil_furnace": "switching_fuel_oil_furnace_to_ashp_mountain",
    "propane_furnace": "switching_propane_furnace_to_ashp_mountain",
    "electric_furnace": "switching_electric_furnace_to_ashp_mountain",
    "wood_stove": "switching_wood_stove_to_ashp_mountain",
    "natural_gas_boiler": "switching_natural_gas_boiler_to_ashp_mountain",
    "fuel_oil_boiler": "switching_fuel_oil_boiler_to_ashp_mountain",
    "electric_unit_heater": "switching_electric_unit_heater_to_ashp_mountain",
    "heat_pump": None,
}
#: Tons of the reference unit of the equipment and installation costs.
REFERENCE_TONS = 3.0
LEVELS = ("low", "central", "high")


def read_package_table(name: str) -> pd.DataFrame:
    """Read one of the tables of rules and prices that ship with the package.

    Parameters
    ----------
    name : str
        ``"investment_costs"``, ``"policy_rules"``, ``"financing_cases"``,
        ``"price_indices"``, ``"utility_rebates"``, ``"pv_prices"`` or
        ``"pv_modules"``.

    Returns
    -------
    pandas.DataFrame
        The table, with its source and link columns.

    Raises
    ------
    ValueError
        If the table is not one of the seven.

    Examples
    --------
    >>> read_package_table("price_indices").columns[:3].tolist()
    ['year', 'cpi_u', 'ppi_hvac']
    """
    if name not in {
        "investment_costs",
        "policy_rules",
        "financing_cases",
        "price_indices",
        "utility_rebates",
        "pv_prices",
        "pv_modules",
    }:
        raise ValueError(f"unknown table: {name}")
    source = resources.files("utah_ejpi").joinpath(f"data/{name}.csv")
    with resources.as_file(source) as path:
        return pd.read_csv(path)


POLICY_LEVELS = ("federal", "state", "utility", "municipal", "tribal", "market")


def read_policy_registry(state: str | None = None) -> pd.DataFrame:
    """Read the registry of the policies that were consulted.

    Parameters
    ----------
    state : str, optional
        Two-letter code of a state. When given, the result keeps the federal and
        market policies that apply to every state (``state == "US"``) plus the
        policies of that state; when omitted, the whole registry is returned.

    Returns
    -------
    pandas.DataFrame
        One row per policy with its level, jurisdiction, instrument, technologies,
        years, rule, eligibility, source and local evidence files. To add another
        state, append rows with its two-letter code to ``data/policy_registry.csv``.

    Raises
    ------
    ValueError
        If a row has an unknown level.

    Examples
    --------
    >>> utah = read_policy_registry("UT")
    >>> bool((utah["state"].isin(["US", "UT"])).all())
    True
    """
    source = resources.files("utah_ejpi").joinpath("data/policy_registry.csv")
    with resources.as_file(source) as path:
        table = pd.read_csv(path)
    unknown = set(table["level"]) - set(POLICY_LEVELS)
    if unknown:
        raise ValueError(f"unknown policy level: {sorted(unknown)}")
    if state is not None:
        table = table[table["state"].isin(["US", state.upper()])]
    return table.reset_index(drop=True)


def cost_value(costs: pd.DataFrame, item: str) -> float:
    """Value of one item of the table of costs.

    Parameters
    ----------
    costs : pandas.DataFrame
        Table ``investment_costs``.
    item : str
        Name of the item.

    Returns
    -------
    float
        Its value.

    Raises
    ------
    KeyError
        If the item is not in the table or appears more than once.

    Examples
    --------
    >>> cost_value(read_package_table("investment_costs"), "pv_life_years")
    30.0
    """
    rows = costs.loc[costs["item"] == item, "value"]
    if len(rows) != 1:
        raise KeyError(f"item {item!r} appears {len(rows)} times in the table")
    return float(rows.iloc[0])


def index_ratio(
    indices: pd.DataFrame, column: str, from_year: int, to_year: int
) -> float:
    """Ratio of a price index between two years.

    Parameters
    ----------
    indices : pandas.DataFrame
        Table ``price_indices``.
    column : str
        ``"cpi_u"`` (consumer prices) or ``"ppi_hvac"`` (producer prices of heating
        and cooling equipment).
    from_year, to_year : int
        Year of the amount and year to bring it to.

    Returns
    -------
    float
        The index of ``to_year`` over the index of ``from_year``.

    Raises
    ------
    KeyError
        If a year is not in the table.

    Examples
    --------
    >>> t = pd.DataFrame({"year": [2018, 2022], "cpi_u": [250.0, 300.0]})
    >>> index_ratio(t, "cpi_u", 2018, 2022)
    1.2
    """
    series = indices.set_index("year")[column]
    for year in (from_year, to_year):
        if year not in series.index:
            raise KeyError(f"year {year} is not in the price index table")
    return float(series[to_year] / series[from_year])


def annuity_factor(rate: float | np.ndarray, years: float | np.ndarray):
    """Share of a principal that is paid each year in equal yearly payments.

    Parameters
    ----------
    rate : float or numpy.ndarray
        Yearly rate (0.05 for 5 percent). A rate of zero spreads the principal evenly.
    years : float or numpy.ndarray
        Number of yearly payments.

    Returns
    -------
    float or numpy.ndarray
        ``rate / (1 - (1 + rate) ** -years)``, or ``1 / years`` at a zero rate.

    Examples
    --------
    >>> round(annuity_factor(0.05, 10), 4)
    0.1295
    >>> annuity_factor(0.0, 20)
    0.05
    """
    r = np.asarray(rate, float)
    n = np.asarray(years, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(r == 0.0, 1.0 / n, r / (1.0 - np.power(1.0 + r, -n)))
    return float(factor) if factor.ndim == 0 else factor


def annual_payment(
    principal: float | np.ndarray,
    rate: float | np.ndarray,
    years: float | np.ndarray,
    markup: float = 0.0,
):
    """Equal yearly payment that pays a principal in a number of years.

    Parameters
    ----------
    principal : float or numpy.ndarray
        Amount to finance (the net entry cost).
    rate : float or numpy.ndarray
        Yearly rate.
    years : float or numpy.ndarray
        Number of yearly payments.
    markup : float
        Fees added to the principal, as a share of it (0.30 for fees that raise the
        principal 30 percent above the cash price).

    Returns
    -------
    float or numpy.ndarray
        The yearly payment.

    Examples
    --------
    >>> round(annual_payment(10000.0, 0.05, 10), 1)
    1295.0
    >>> round(annual_payment(10000.0, 0.0, 10, markup=0.3), 1)
    1300.0
    """
    return np.asarray(principal, float) * (1.0 + markup) * annuity_factor(rate, years)


def module_of_year(year: int, table: pd.DataFrame | None = None) -> dict[str, float]:
    """Find the representative module of a year: power, efficiency and area.

    Parameters
    ----------
    year : int
        Year of the system.
    table : pandas.DataFrame, optional
        Table ``pv_modules``; the one of the package by default.

    Returns
    -------
    dict
        ``power_w``, ``efficiency`` and ``area_m2`` of the module.

    Raises
    ------
    ValueError
        If the table has no module for the year.

    Examples
    --------
    >>> module_of_year(2018)["power_w"]
    315.0
    """
    table = read_package_table("pv_modules") if table is None else table
    rows = table[table["year"] == year]
    if rows.empty:
        raise ValueError(f"No representative module for {year}.")
    row = rows.iloc[0]
    return {
        "power_w": float(row["module_power_w"]),
        "efficiency": float(row["module_efficiency"]),
        "area_m2": float(row["module_area_m2"]),
    }


def size_system_by_modules(
    usable_area_m2: np.ndarray,
    annual_consumption_kwh: np.ndarray,
    annual_yield_kwh_per_m2: np.ndarray,
    module_area_m2: float,
    module_power_w: float,
) -> pd.DataFrame:
    """Size of the system in whole modules: the smaller of the roof and the consumption.

    The roof hosts the whole modules that fit in its usable area. The consumption asks
    for the whole modules that generate the annual consumption of the household. The
    system takes the smaller of the two numbers.

    Parameters
    ----------
    usable_area_m2 : numpy.ndarray
        Area of modules that the roof can host.
    annual_consumption_kwh : numpy.ndarray
        Annual electricity consumption of the household.
    annual_yield_kwh_per_m2 : numpy.ndarray
        Annual energy per square meter of module at the dwelling.
    module_area_m2 : float
        Area of one module.
    module_power_w : float
        Nameplate power of one module, in watts.

    Returns
    -------
    pandas.DataFrame
        ``modules``, ``area_m2``, ``capacity_kw`` and ``annual_kwh``.

    Raises
    ------
    ValueError
        If the area or the power of the module is not positive.

    Examples
    --------
    >>> out = size_system_by_modules(
    ...     np.array([20.0, 4.0]), np.array([30000.0, 30000.0]),
    ...     np.array([250.0, 250.0]), 2.0, 400.0)
    >>> out["modules"].tolist(), out["capacity_kw"].tolist()
    ([10.0, 2.0], [4.0, 0.8])
    """
    if module_area_m2 <= 0.0 or module_power_w <= 0.0:
        raise ValueError("the area and the power of the module must be positive")
    usable = np.nan_to_num(np.asarray(usable_area_m2, float), nan=0.0)
    consumption = np.maximum(np.asarray(annual_consumption_kwh, float), 0.0)
    yield_ = np.asarray(annual_yield_kwh_per_m2, float)
    fit = np.floor(usable / module_area_m2)
    with np.errstate(divide="ignore", invalid="ignore"):
        needed_area = np.where(yield_ > 0.0, consumption / yield_, 0.0)
    asked = np.ceil(needed_area / module_area_m2)
    modules = np.minimum(fit, asked)
    area = modules * module_area_m2
    return pd.DataFrame(
        {
            "modules": modules,
            "area_m2": area,
            "capacity_kw": modules * module_power_w / 1000.0,
            "annual_kwh": area * yield_,
        }
    )


def pv_gross_cost(
    capacity_kw: np.ndarray, price_usd_per_watt: float | np.ndarray
) -> np.ndarray:
    """Gross cost of a system of panels.

    Parameters
    ----------
    capacity_kw : numpy.ndarray
        Power of the system.
    price_usd_per_watt : float or numpy.ndarray
        Installed price per watt of the year (a percentile of the installed prices of
        the state in that year).

    Returns
    -------
    numpy.ndarray
        Cost in dollars of the year of the price.

    Examples
    --------
    >>> pv_gross_cost(np.array([5.0]), 3.72).tolist()
    [18600.0]
    """
    return np.asarray(capacity_kw, float) * 1000.0 * price_usd_per_watt


def heat_pump_origin(heating_type_and_fuel: pd.Series) -> pd.Series:
    """Key of :data:`HEAT_PUMP_ORIGINS` for each heating system of ResStock.

    A wall or floor furnace is treated as a furnace and a shared system as a boiler;
    a baseboard, an electric wall furnace and an electric boiler as an electric unit
    heater; the fuels other than gas, propane and electricity as a wood stove; and
    a propane boiler as a propane furnace. A dwelling that already has an air-source
    or mini-split heat pump keeps its key ``"heat_pump"``. A dwelling with no heating
    system has no key (missing).

    Parameters
    ----------
    heating_type_and_fuel : pandas.Series
        Column ``in.hvac_heating_type_and_fuel`` of ResStock.

    Returns
    -------
    pandas.Series
        The key of each dwelling.

    Examples
    --------
    >>> s = pd.Series(["Natural Gas Fuel Furnace", "Electricity Baseboard", "None"])
    >>> heat_pump_origin(s).tolist()
    ['natural_gas_furnace', 'electric_unit_heater', nan]
    """
    fuel = heating_type_and_fuel.str.split(" ").str[0]
    text = heating_type_and_fuel.astype(str)
    shared = text.str.contains("Shared") | text.str.contains("Boiler")
    out = pd.Series(np.nan, index=heating_type_and_fuel.index, dtype=object)
    gas = fuel == "Natural"
    out[gas & ~shared] = "natural_gas_furnace"
    out[gas & shared] = "natural_gas_boiler"
    elec = fuel == "Electricity"
    out[elec & text.str.contains("Furnace") & ~text.str.contains("Wall")] = (
        "electric_furnace"
    )
    out[elec & (text.str.contains("Baseboard") | text.str.contains("Wall Furnace"))] = (
        "electric_unit_heater"
    )
    out[elec & (text.str.contains("Boiler") | text.str.contains("Shared"))] = (
        "electric_unit_heater"
    )
    out[elec & (text.str.contains("ASHP") | text.str.contains("MSHP"))] = "heat_pump"
    out[fuel == "Propane"] = "propane_furnace"
    out[fuel == "Other"] = "wood_stove"
    return out


def heat_pump_gross_cost(
    tons: np.ndarray,
    year: int,
    costs: pd.DataFrame,
    indices: pd.DataFrame,
    origin: str = "natural_gas_furnace",
    level: str = "central",
) -> np.ndarray:
    """Gross cost of a ducted air-source heat pump that replaces a heating system.

    The cost of the reference unit of 3 tons that replaces a gas furnace is a value
    of 2023 chosen among the published costs of installed projects (the lowest, the
    median and an upper value of the sources: levels ``low``, ``central`` and
    ``high``), brought to the year with the consumer price index. A dwelling that
    replaces another system adds the difference between the cost of switching from
    that system and from a gas furnace (a survey of switching costs of the Mountain
    division). The size of the dwelling adds the per-ton slope of the cost database
    (a regression of retail prices times its installation multiplier).

    Parameters
    ----------
    tons : numpy.ndarray
        Cooling capacity of the unit of each dwelling, in tons. Sizes outside the
        range of the database (1.5 to 5 tons) are brought to its limits: a larger
        dwelling is priced as a unit of 5 tons.
    year : int
        Year of the prices.
    costs, indices : pandas.DataFrame
        Tables ``investment_costs`` and ``price_indices``.
    origin : str
        Key of :data:`HEAT_PUMP_ORIGINS`.
    level : str
        ``"low"``, ``"central"`` or ``"high"``.

    Returns
    -------
    numpy.ndarray
        Cost in dollars of the year.

    Raises
    ------
    ValueError
        If the origin or the level is not known.

    Examples
    --------
    >>> costs = read_package_table("investment_costs")
    >>> idx = read_package_table("price_indices")
    >>> c = heat_pump_gross_cost(np.array([3.0]), 2023, costs, idx)
    >>> float(c[0])
    12200.0
    """
    if origin not in HEAT_PUMP_ORIGINS:
        raise ValueError(f"unknown origin: {origin}")
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level}")
    tons = np.clip(
        np.asarray(tons, float),
        cost_value(costs, "ashp_size_min_tons"),
        cost_value(costs, "ashp_size_max_tons"),
    )
    to_2023 = index_ratio(indices, "cpi_u", 2023, year)
    item = HEAT_PUMP_ORIGINS[origin]
    extra = 0.0 if item is None else cost_value(costs, item)
    extra -= cost_value(costs, HEAT_PUMP_ORIGINS["natural_gas_furnace"])
    base = cost_value(costs, f"hp_reference_cost_{level}") * to_2023
    base = base + extra * index_ratio(indices, "cpi_u", 2022, year)
    slope = (
        cost_value(costs, "remdb_ashp_ducted_retail_per_ton_mid")
        * cost_value(costs, "remdb_ashp_ducted_installation_multiplier")
        * to_2023
    )
    return base + slope * (tons - REFERENCE_TONS)


def central_ac_tons(
    floor_sqft: np.ndarray, costs: pd.DataFrame, clip: bool = True
) -> np.ndarray:
    """Size in tons of the central air conditioner of a dwelling of a given area.

    The size is a straight line of the floor area fitted to the central air
    conditioners of the dwellings of the state that have one (items
    ``central_ac_size_intercept_tons`` and ``central_ac_size_per_1000sqft_tons`` of
    the table of costs); it is a mean, and the dispersion around it is large.

    Parameters
    ----------
    floor_sqft : numpy.ndarray
        Floor area of each dwelling, in square feet.
    costs : pandas.DataFrame
        Table ``investment_costs``.
    clip : bool, default True
        Bring the size to the range of the cost regression (1.5 to 5 tons).

    Returns
    -------
    numpy.ndarray
        Size in tons.

    Examples
    --------
    >>> costs = read_package_table("investment_costs")
    >>> [round(float(t), 2) for t in central_ac_tons(np.array([500.0, 2000.0]), costs)]
    [1.5, 2.16]
    """
    tons = cost_value(costs, "central_ac_size_intercept_tons") + cost_value(
        costs, "central_ac_size_per_1000sqft_tons"
    ) * (np.asarray(floor_sqft, float) / 1000.0)
    if clip:
        tons = np.clip(
            tons,
            cost_value(costs, "central_ac_size_min_tons"),
            cost_value(costs, "central_ac_size_max_tons"),
        )
    return tons


def central_ac_gross_cost(
    tons: np.ndarray,
    seer: float,
    year: int,
    costs: pd.DataFrame,
    indices: pd.DataFrame,
    level: str = "central",
) -> np.ndarray:
    """Gross installed cost of a central air conditioner, in dollars of the year.

    The retail price is the regression of the cost database (per ton, per unit of
    SEER and an intercept; the lines of the low and high levels are the ones of the
    database) and the installed cost is the retail price times the installation
    multiplier. The result is brought from 2023 to the year with the consumer price
    index.

    Parameters
    ----------
    tons : numpy.ndarray
        Size of the unit of each dwelling, in tons; sizes outside the range of the
        regression (1.5 to 5) are brought to its limits.
    seer : float
        Seasonal efficiency of the unit (SEER1); it must lie in the range of the
        regression (13 to 24).
    year : int
        Year of the prices.
    costs, indices : pandas.DataFrame
        Tables ``investment_costs`` and ``price_indices``.
    level : {"low", "central", "high"}
        Level of the regression.

    Returns
    -------
    numpy.ndarray
        Cost in dollars of the year.

    Raises
    ------
    ValueError
        If the level is not known or the efficiency is outside the range.

    Examples
    --------
    >>> costs = read_package_table("investment_costs")
    >>> idx = read_package_table("price_indices")
    >>> round(float(central_ac_gross_cost(np.array([3.0]), 13.0, 2023, costs, idx)[0]))
    4241
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level}")
    if not (
        cost_value(costs, "central_ac_seer_min")
        <= seer
        <= cost_value(costs, "central_ac_seer_max")
    ):
        raise ValueError("the efficiency is outside the range of the regression.")
    key = {"low": "low", "central": "mid", "high": "high"}[level]
    tons = np.clip(
        np.asarray(tons, float),
        cost_value(costs, "central_ac_size_min_tons"),
        cost_value(costs, "central_ac_size_max_tons"),
    )
    retail = (
        cost_value(costs, f"remdb_central_ac_retail_per_ton_{key}") * tons
        + cost_value(costs, f"remdb_central_ac_retail_per_seer_{key}") * seer
        + cost_value(costs, f"remdb_central_ac_retail_intercept_{key}")
    )
    installed = retail * cost_value(costs, "remdb_central_ac_installation_multiplier")
    return installed * index_ratio(indices, "cpi_u", 2023, year)


def envelope_gross_cost(
    areas_sqft: dict[str, np.ndarray],
    year: int,
    costs: pd.DataFrame,
    indices: pd.DataFrame,
    level: str = "central",
    attic_r: float | np.ndarray = 49.0,
    wall_r: float | np.ndarray = 13.0,
    air_reduction: float | np.ndarray = 0.5,
    duct_reduction: float | np.ndarray = 0.5,
    duct_insulation_r: float | np.ndarray = 8.0,
) -> pd.DataFrame:
    """Gross cost of the envelope package, by measure, in dollars of the year.

    The measures are the loose-fill insulation of the attic floor, the loose-fill
    insulation of the walls, the air sealing, the duct sealing and the duct
    insulation. Each costs its
    unit price per square foot of the database (the regression at the level chosen
    times the installation multiplier of retrofits) times the area that it treats,
    brought to the year with the consumer price index.

    Parameters
    ----------
    areas_sqft : dict of numpy.ndarray
        Area that each measure treats: keys ``"attic"``, ``"wall"``, ``"air"`` (floor
        area of the dwelling), ``"duct"`` (surface of the ducts that the sealing
        treats) and ``"duct_insulation"`` (surface of the ducts that are insulated).
        A measure with no key costs nothing.
    year : int
        Year of the prices.
    costs, indices : pandas.DataFrame
        Tables ``investment_costs`` and ``price_indices``.
    level : str
        ``"low"``, ``"central"`` or ``"high"`` (the intercept of the regression).
    attic_r, wall_r : float or numpy.ndarray
        R-value that the insulation adds (one value or one per dwelling).
    duct_insulation_r : float or numpy.ndarray
        R-value of the duct insulation that is installed.
    air_reduction, duct_reduction : float or numpy.ndarray
        Share of the leakage that the sealing removes. The database has one price
        for a reduction up to 40 percent of the air leakage and another above.

    Returns
    -------
    pandas.DataFrame
        One column per measure and ``total``.

    Raises
    ------
    ValueError
        If the level is not known.

    Examples
    --------
    >>> costs = read_package_table("investment_costs")
    >>> idx = read_package_table("price_indices")
    >>> out = envelope_gross_cost({"attic": np.array([1000.0])}, 2023, costs, idx)
    >>> 1700.0 < float(out["attic"].iloc[0]) < 1900.0
    True
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level}")
    suffix = {"low": "low", "central": "mid", "high": "high"}[level]
    ratio = index_ratio(indices, "cpi_u", 2023, year)

    def unit(prefix: str, driver, slope_item: str | None):
        slope = cost_value(costs, slope_item) * driver if slope_item else 0.0
        return slope + cost_value(costs, f"{prefix}_intercept_{suffix}")

    reduction = np.asarray(air_reduction, float)
    air_over = unit(
        "remdb_air_sealing", reduction, "remdb_air_sealing_per_reduction_mid"
    )
    air_under = unit(
        "remdb_air_sealing_under40",
        reduction,
        "remdb_air_sealing_under40_per_reduction_mid",
    )
    unit_cost = {
        "attic": unit(
            "remdb_attic_loose_fill", attic_r, "remdb_attic_loose_fill_per_r_mid"
        )
        * cost_value(costs, "remdb_attic_loose_fill_retrofit_multiplier"),
        "wall": unit("remdb_wall_loose_fill", wall_r, "remdb_wall_loose_fill_per_r_mid")
        * cost_value(costs, "remdb_wall_loose_fill_retrofit_multiplier"),
        "air": np.where(reduction > 0.4, air_over, air_under),
        "duct": unit(
            "remdb_duct_sealing", duct_reduction, "remdb_duct_sealing_per_reduction_mid"
        ),
        "duct_insulation": unit(
            "remdb_duct_insulation",
            duct_insulation_r,
            "remdb_duct_insulation_per_r_mid",
        )
        * cost_value(costs, "remdb_duct_insulation_retrofit_multiplier"),
    }
    out = {
        key: np.asarray(areas_sqft[key], float) * unit_cost[key] * ratio
        for key in unit_cost
        if key in areas_sqft
    }
    table = pd.DataFrame(out)
    table["total"] = table.sum(axis=1)
    return table


def credit_amounts(
    gross_cost: np.ndarray,
    year: int,
    technology: str,
    rules: pd.DataFrame,
    eligible_cost: np.ndarray | None = None,
) -> pd.DataFrame:
    """Credits of a year for a technology: a rate of the cost, up to the yearly cap.

    Parameters
    ----------
    gross_cost : numpy.ndarray
        Gross cost of the installation.
    year : int
        Year of the rules.
    technology : str
        ``"pv"``, ``"heat_pump"`` or ``"envelope"``.
    rules : pandas.DataFrame
        Table ``policy_rules``. A year or a technology with no row has no credit.
    eligible_cost : numpy.ndarray, optional
        Part of the cost on which the rate is applied (for example the materials of
        the envelope, because labor does not count); the default is the whole cost.

    Returns
    -------
    pandas.DataFrame
        ``federal_credit`` and ``state_credit``, in dollars.

    Examples
    --------
    >>> rules = read_package_table("policy_rules")
    >>> out = credit_amounts(np.array([20000.0]), 2018, "pv", rules)
    >>> out["federal_credit"].tolist(), out["state_credit"].tolist()
    ([6000.0], [1600.0])
    >>> none = credit_amounts(np.array([20000.0]), 2026, "pv", rules)
    >>> none["federal_credit"].tolist()
    [0.0]
    """
    gross = np.asarray(gross_cost, float)
    base = gross if eligible_cost is None else np.asarray(eligible_cost, float)
    out = {}
    for instrument in ("federal_credit", "state_credit"):
        rows = rules[
            (rules["year"] == year)
            & (rules["instrument"] == instrument)
            & (rules["technology"] == technology)
        ]
        if rows.empty:
            out[instrument] = np.zeros_like(gross)
            continue
        row = rows.iloc[0]
        amount = base * float(row["rate"])
        cap = row["cap_usd"]
        if not pd.isna(cap):
            amount = np.minimum(amount, float(cap))
        out[instrument] = amount
    return pd.DataFrame(out)


def joint_credit_cap(
    credit_a: np.ndarray,
    credit_b: np.ndarray,
    year: int,
    technologies: str,
    rules: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale two federal credits that share one combined limit.

    Parameters
    ----------
    credit_a, credit_b : numpy.ndarray
        Credits of the two technologies of each dwelling, in dollars.
    year : int
        Year of the rules.
    technologies : str
        Technologies that share the limit, as in the table (``"envelope_heat_pump"``).
    rules : pandas.DataFrame
        Table ``policy_rules`` (instrument ``federal_credit_joint_cap``). A year with
        no row has no joint limit.

    Returns
    -------
    tuple of numpy.ndarray
        The two credits, both multiplied by the same factor so that their sum does
        not exceed the limit.

    Examples
    --------
    >>> rules = read_package_table("policy_rules")
    >>> a, b = joint_credit_cap(
    ...     np.array([500.0]), np.array([300.0]), 2018, "envelope_heat_pump", rules
    ... )
    >>> float(a[0] + b[0])
    500.0
    """
    a = np.asarray(credit_a, float)
    b = np.asarray(credit_b, float)
    rows = rules[
        (rules["year"] == year)
        & (rules["instrument"] == "federal_credit_joint_cap")
        & (rules["technology"] == technologies)
    ]
    if rows.empty:
        return a, b
    total = a + b
    cap = float(rows.iloc[0]["cap_usd"])
    factor = np.where(total > cap, cap / np.where(total > 0, total, 1.0), 1.0)
    return a * factor, b * factor


def utility_rebate_amounts(
    rebates: pd.DataFrame,
    year: int,
    measure: str,
    quantity: np.ndarray,
    heating: np.ndarray,
    cooling: np.ndarray,
    gross_cost: np.ndarray,
    providers: tuple[str, ...] | None = None,
    tons: np.ndarray | None = None,
) -> np.ndarray:
    """Rebates of the electric and gas companies for a measure, by dwelling.

    Every row of the table of the year and the measure that the dwelling meets pays
    a flat amount plus an amount per square foot and an amount per ton of the
    equipment, up to its cap; the rows add up (an electric company and a gas company
    can both pay) and the total never exceeds the gross cost, because the programs
    do not pay more than the cost of the project. The condition of a row is the
    heating system of the dwelling (``electric``, ``gas``, ``propane``,
    ``gas_or_propane`` or ``non_electric``, which is any system that is not electric;
    ``any`` has no condition) and its cooling (``electric`` or ``any``).

    Parameters
    ----------
    rebates : pandas.DataFrame
        Table ``utility_rebates``.
    year : int
        Year of the rules.
    measure : str
        For example ``"attic"`` or ``"heat_pump_conversion_ducted"``.
    quantity : numpy.ndarray
        Square feet that the measure treats (ignored by the flat rows).
    heating : numpy.ndarray
        ``"electric"``, ``"gas"``, ``"propane"`` or ``"other"`` for the main heating of
        each dwelling.
    cooling : numpy.ndarray
        ``"electric"`` or ``"none"``.
    gross_cost : numpy.ndarray
        Gross cost of the measure.
    providers : tuple of str, optional
        Companies whose rows count (column ``provider`` of the table, for example
        ``("rocky_mountain_power",)``); by default every row of the table counts.
    tons : numpy.ndarray, optional
        Size of the equipment of each dwelling in tons; needed only by the rows that
        pay an amount per ton (``per_ton_usd``).

    Returns
    -------
    numpy.ndarray
        Rebate in dollars; zero for a dwelling that no row covers.

    Examples
    --------
    >>> table = pd.DataFrame({
    ...     "year": [2018], "measure": ["attic"], "heating": ["electric"],
    ...     "cooling": ["any"], "flat_usd": [0.0], "per_sqft_usd": [0.65],
    ...     "cap_usd": [np.nan]})
    >>> utility_rebate_amounts(
    ...     table, 2018, "attic", np.array([100.0, 100.0]),
    ...     np.array(["electric", "gas"]), np.array(["none", "none"]),
    ...     np.array([500.0, 500.0])).tolist()
    [65.0, 0.0]

    A row that pays per ton of the equipment:

    >>> table = pd.DataFrame({
    ...     "year": [2023], "measure": ["heat_pump_dual_fuel"], "heating": ["any"],
    ...     "cooling": ["any"], "flat_usd": [0.0], "per_sqft_usd": [0.0],
    ...     "per_ton_usd": [100.0], "cap_usd": [np.nan]})
    >>> utility_rebate_amounts(
    ...     table, 2023, "heat_pump_dual_fuel", np.array([1.0]),
    ...     np.array(["gas"]), np.array(["electric"]), np.array([9000.0]),
    ...     tons=np.array([3.0])).tolist()
    [300.0]
    """
    qty = np.nan_to_num(np.asarray(quantity, float), nan=0.0)
    heat = np.asarray(heating)
    cool = np.asarray(cooling)
    gross = np.nan_to_num(np.asarray(gross_cost, float), nan=0.0)
    total = np.zeros_like(qty)
    rows = rebates[(rebates["year"] == year) & (rebates["measure"] == measure)]
    if providers is not None:
        rows = rows[rows["provider"].isin(providers)]
    size = None if tons is None else np.nan_to_num(np.asarray(tons, float), nan=0.0)
    for _, row in rows.iterrows():
        need = row["heating"]
        if need == "any":
            heat_ok = np.ones(len(qty), bool)
        elif need == "non_electric":
            heat_ok = heat != "electric"
        elif need == "gas_or_propane":
            heat_ok = np.isin(heat, ["gas", "propane"])
        else:
            heat_ok = heat == need
        cool_ok = (
            np.ones(len(qty), bool) if row["cooling"] == "any" else cool == "electric"
        )
        amount = float(row["flat_usd"]) + float(row["per_sqft_usd"]) * qty
        per_ton = float(row.get("per_ton_usd", 0.0))
        if per_ton == per_ton and per_ton:
            if size is None:
                raise ValueError(f"the rows of {measure} pay per ton: give tons")
            amount = amount + per_ton * size
        if not pd.isna(row["cap_usd"]):
            amount = np.minimum(amount, float(row["cap_usd"]))
        total += np.where(heat_ok & cool_ok & (qty > 0.0), amount, 0.0)
    return np.minimum(total, gross)


def net_entry_cost(
    gross_cost: np.ndarray, aids: Sequence[np.ndarray] | pd.DataFrame
) -> np.ndarray:
    """Net entry cost: the gross cost minus the aids, never below zero.

    Parameters
    ----------
    gross_cost : numpy.ndarray
        Gross cost.
    aids : sequence of numpy.ndarray or pandas.DataFrame
        Aids of each kind (credits, rebates, cost covered by a program).

    Returns
    -------
    numpy.ndarray
        Net cost in dollars.

    Examples
    --------
    >>> net_entry_cost(np.array([1000.0, 1000.0]), [np.array([300.0, 1500.0])]).tolist()
    [700.0, 0.0]
    """
    gross = np.asarray(gross_cost, float)
    if isinstance(aids, pd.DataFrame):
        total = aids.to_numpy(float).sum(axis=1)
    else:
        total = np.sum([np.asarray(a, float) for a in aids], axis=0)
    return np.maximum(gross - total, 0.0)


def financing_payment(
    net_cost: np.ndarray,
    year: int,
    case: str,
    technology: str,
    cases: pd.DataFrame,
    life_years: float | None = None,
    cash_rate: float = 0.02,
) -> pd.DataFrame:
    """Yearly payment of the net entry cost in a real financing case.

    Cash has no loan: the cost is spread over the life of the equipment at ``cash_rate``
    (the social rate of discount), the annual cost of owning it. A loan case takes its
    rate, term and fees from the table ``financing_cases`` (a row with no year applies
    to every year).

    Parameters
    ----------
    net_cost : numpy.ndarray
        Net entry cost.
    year : int
        Year of the rates.
    case : str
        ``"cash"`` or a case of the table.
    technology : str
        ``"pv"``, ``"heat_pump"`` or ``"envelope"``; the case must cover it.
    cases : pandas.DataFrame
        Table ``financing_cases``.
    life_years : float, optional
        Life of the equipment, the term of the cash case.
    cash_rate : float
        Yearly rate of the cash case.

    Returns
    -------
    pandas.DataFrame
        ``payment`` (dollars per year), ``rate``, ``term_years`` and ``markup``
        (columns with one value).

    Raises
    ------
    ValueError
        If the case has no row for the year and the technology, or the cash case has no
        life.

    Examples
    --------
    >>> cases = read_package_table("financing_cases")
    >>> out = financing_payment(
    ...     np.array([10000.0]), 2018, "mortgage", "heat_pump", cases)
    >>> round(float(out["payment"].iloc[0]), 0)
    617.0
    """
    net = np.asarray(net_cost, float)
    if case == "cash":
        if life_years is None:
            raise ValueError("the cash case needs the life of the equipment")
        rate, term, markup = cash_rate, float(life_years), 0.0
    else:
        rows = cases[
            (cases["case"] == case)
            & ((cases["year"] == year) | cases["year"].isna())
            & cases["technology"].str.split(";").apply(lambda t: technology in t)
        ]
        if rows.empty:
            raise ValueError(
                f"no financing row for {case!r}, {year} and {technology!r}"
            )
        row = rows.iloc[0]
        rate, term, markup = (
            float(row["rate"]),
            float(row["term_years"]),
            float(row["principal_markup"]),
        )
    return pd.DataFrame(
        {
            "payment": annual_payment(net, rate, term, markup),
            "rate": rate,
            "term_years": term,
            "markup": markup,
        }
    )


def net_annual_balance(yearly_saving: np.ndarray, payment: np.ndarray) -> np.ndarray:
    """Yearly balance of an installation: what it saves less what it costs per year.

    Parameters
    ----------
    yearly_saving : numpy.ndarray
        Saving of the bill, in dollars per year (negative when the bill goes up).
    payment : numpy.ndarray
        Yearly payment of the net entry cost.

    Returns
    -------
    numpy.ndarray
        Positive when the installation pays for itself.

    Examples
    --------
    >>> net_annual_balance(np.array([500.0, -50.0]), np.array([400.0, 100.0])).tolist()
    [100.0, -150.0]
    """
    return np.asarray(yearly_saving, float) - np.asarray(payment, float)


def entry_burden_by_decile(
    net_cost: np.ndarray,
    income: np.ndarray,
    weights: np.ndarray | None = None,
    thresholds: Sequence[float] = (0.10, 0.25, 0.50),
) -> pd.DataFrame:
    """Net entry cost over the yearly income, by decile of income.

    The households are ordered by income and cut in ten groups of equal weight. For
    each group the table gives the median of the share of the yearly income that the
    entry cost represents and the share of its households above each threshold. The
    thresholds are a help to read the distribution, not a limit of any program.

    Parameters
    ----------
    net_cost : numpy.ndarray
        Net entry cost of each household.
    income : numpy.ndarray
        Yearly income of each household (households with no positive income are left
        out).
    weights : numpy.ndarray, optional
        Weight of each household (all one by default).
    thresholds : sequence of float
        Shares of the yearly income.

    Returns
    -------
    pandas.DataFrame
        One row per decile: ``decile``, ``median_income``, ``median_share`` and one
        ``share_above_<threshold>`` column per threshold.

    Examples
    --------
    >>> out = entry_burden_by_decile(np.full(20, 1000.0), np.arange(1, 21) * 1000.0)
    >>> out["decile"].tolist() == list(range(1, 11)), out["median_share"].iloc[0]
    (True, 0.5)
    """
    cost = np.asarray(net_cost, float)
    inc = np.asarray(income, float)
    w = np.ones_like(inc) if weights is None else np.asarray(weights, float)
    keep = np.isfinite(inc) & (inc > 0.0) & np.isfinite(cost)
    cost, inc, w = cost[keep], inc[keep], w[keep]
    order = np.argsort(inc, kind="stable")
    cost, inc, w = cost[order], inc[order], w[order]
    cum = (np.cumsum(w) - 0.5 * w) / w.sum()
    decile = np.minimum((cum * 10.0).astype(int) + 1, 10)
    share = cost / inc
    rows = []
    for d in range(1, 11):
        sel = decile == d
        if not sel.any():
            continue
        s, ww = share[sel], w[sel]
        order_s = np.argsort(s)
        half = np.cumsum(ww[order_s]) >= 0.5 * ww.sum()
        row = {
            "decile": d,
            "median_income": float(np.median(inc[sel])),
            "median_share": float(s[order_s][half.argmax()]),
        }
        for t in thresholds:
            row[f"share_above_{t:g}"] = float(ww[s > t].sum() / ww.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def mix_by_group(
    table: pd.DataFrame,
    shares: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    groups: tuple[str, ...] | None = None,
    base: str = "rmp",
) -> pd.DataFrame:
    """Combine the cost columns of the groups of utilities with the shares of a tract.

    The rebates depend on the electric utility that serves the household. The table
    of costs holds, for each column, the value for the base group (``rmp``) under its
    name and the values of the other groups with the suffix ``_<group>``. A dwelling of
    a tract served by several utilities gets the average of the groups weighted by the
    share of the households of the tract in each group (its expected value); a tract
    with no share known is served by the base group.

    Parameters
    ----------
    table : pandas.DataFrame
        Dwellings with a column ``GEOID`` and the columns to combine.
    shares : pandas.DataFrame
        Share of the households of each tract in each group: index ``GEOID`` and one
        column per group.
    columns : sequence of str
        Columns to combine, for example ``["rebates", "net_all"]``.
    groups : tuple of str, optional
        Groups besides the base one; by default every column of ``shares`` but the
        base one.
    base : str
        Name of the base group.

    Returns
    -------
    pandas.DataFrame
        Copy of ``table`` with the combined columns.

    Examples
    --------
    >>> t = pd.DataFrame({"GEOID": ["a", "b"], "rebates": [100.0, 100.0],
    ...     "rebates_uamps": [40.0, 40.0], "rebates_other": [0.0, 0.0]})
    >>> s = pd.DataFrame({"rmp": [1.0, 0.5], "uamps": [0.0, 0.5],
    ...     "other": [0.0, 0.0]}, index=pd.Index(["a", "b"], name="GEOID"))
    >>> mix_by_group(t, s, ["rebates"])["rebates"].tolist()
    [100.0, 70.0]
    """
    if groups is None:
        groups = tuple(c for c in shares.columns if c != base)
    weight = shares.reindex(table["GEOID"].to_numpy())
    out = table.copy()
    share_base = weight[base].fillna(1.0).to_numpy()
    share_of = {g: weight[g].fillna(0.0).to_numpy() for g in groups}
    for column in columns:
        mixed = share_base * table[column].to_numpy()
        for group in groups:
            mixed = mixed + share_of[group] * table[f"{column}_{group}"].to_numpy()
        out[column] = mixed
    return out
