"""Thermal comfort, under-demand, dwelling efficiency and low bills, by tract.

Run from the project root: ``python analysis/15_comfort_indicators.py``. It needs the
comfort and energy of every dwelling (``06_resimulation.py`` to ``08_sensitivities.py``,
file ``comfort_gap_by_dwelling_<state>.csv``), the annual bill of every dwelling
(``12_energy_cost.py``, mode by year), the incomes calibrated to the Census table
(``14_energy_burden.py``) and the five-year microdata (``config.DOWNLOAD_PUMS``).

Section A. Indicators by tract, each with a 95 percent interval from resampling the
modeled dwellings of the tract (``config.INDICATOR_DRAWS`` resamples; the interval
does not include the error of the Census table of income, which the burden
indicators of ``14_energy_burden.py`` do). Income enters only the last group.

* Modeled thermal comfort deficit (no income, no cost): share of households whose
  dwelling is outside 18-26 degrees Celsius for more than 3 percent of the hours
  with someone at home (``comfort_gap.py``), the same split into cold (below 18) and
  heat (above 26), and the mean degree-hours of the households with a deficit.
* Thermal under-demand: share of households whose current heating and cooling energy
  is below 50 percent (main), 75 and 90 percent of the energy that keeps the
  dwelling in range (normative energy), for heating, cooling and both.
* Low and high annual bill by size of the household (the "half the median" and
  "twice the median" of the energy poverty literature): share of households whose
  modeled bill is below half and above twice the median declared annual cost of the
  households of the same size (1 to 6 or more persons) in the five-year microdata
  of the state. The reference is the surveyed cost, not the modeled one. Modeled
  bills follow the same rules for every household, so this measures the dwelling and
  the fuel, not rationing; the surveyed counterpart by zone is in
  ``13_validation.py``, section U.
* Inefficient dwelling: normative heating and cooling energy per square foot above
  the median of the state; and, with income, share of households below the poverty
  line after paying the energy (``14_energy_burden.py``) who live in an inefficient
  dwelling.

Writes ``data/processed/tract_indicators_<state>.csv``.

Section B. Price of the comfort gap (needs ``config.RUN_REQUIRED_COST`` in
``12_energy_cost.py``): the under-spending (cost of the energy that the dwelling lacks
to reach the standard) by tract, as dollars, as a share of the current bill and as a
share of the income, its mean among the households that demand less than half of the
normative energy, and the poverty after paying the bill with the energy of the
standard, alone and with a high required cost. Writes
``data/processed/tract_gap_cost_<state>.csv``.

Section C. Cost of closing the gap with the equipment of the dwelling (linear
projection of the current cost of each end use), against the exact cost, against a
heat pump that delivers the gap and, with the energy of the standard, against a heat
pump that replaces the equipment; the cost per degree-hour of discomfort. Writes
``data/processed/tract_own_technology_<state>.csv``. Valid for Utah, with the state
as argument of the paths and files.
"""

import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import justice_distributive as jd
from utah_ejpi import validation

STATE = config.STATE.lower()
TOLERANCE = 0.03
SIZE_CAP = 6


def _dwellings() -> pd.DataFrame:
    """Bill, weight, occupants and floor area of every dwelling of every tract."""
    bills = pd.read_parquet(
        config.INTERIM / f"dwelling_cost_validation_{STATE}.parquet"
    )
    per_dwelling = (
        bills.groupby(["GEOID", "building_id"])
        .agg(bill=("total", "sum"), weight=("weight", "max"))
        .reset_index()
    )
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    attributes = validation.resstock_household_incomes(path)[
        ["building_id", "occupants"]
    ]
    area = pd.read_parquet(path, columns=["bldg_id", "in.sqft..ft2"]).rename(
        columns={"bldg_id": "building_id", "in.sqft..ft2": "sqft"}
    )
    out = per_dwelling.merge(attributes, on="building_id", how="inner")
    return out.merge(area, on="building_id", how="left")


def _reference_costs() -> pd.Series:
    """Median declared annual cost by size of the household, five-year microdata."""
    pums = validation.read_pums_households(
        config.RAW / "pums_2018" / "5-Year" / f"psam_h{config.STATE_FIPS}.csv"
    )
    declared = pums[pums["cost_observed"]].copy()
    declared["size"] = declared["persons"].clip(upper=SIZE_CAP)
    return declared.groupby("size").apply(
        lambda g: jd.weighted_median(
            g["annual_cost"].to_numpy(), g["weight"].to_numpy()
        ),
        include_groups=False,
    )


def section_a_indicators() -> None:
    """Compute the indicators by tract and write the table."""
    tables = config.ROOT / "data" / "results" / "tables"
    comfort = pd.read_csv(tables / f"comfort_gap_by_dwelling_{STATE}.csv")
    dwellings = _dwellings().merge(comfort, on="building_id", how="inner")
    dwellings["deficit"] = dwellings["over_annual_tolerance_current"].astype(float)
    dwellings["cold"] = (dwellings["low_share_current"] > TOLERANCE).astype(float)
    dwellings["hot"] = (dwellings["high_share_current"] > TOLERANCE).astype(float)
    hours = dwellings["degree_hours_current"]
    dwellings["deficit_hours"] = hours * dwellings["deficit"]
    specs = {
        "comfort_deficit": ("deficit", None),
        "comfort_deficit_cold": ("cold", None),
        "comfort_deficit_hot": ("hot", None),
        "comfort_deficit_hours": ("deficit_hours", "deficit"),
    }
    parts = {
        "heating": (dwellings["cur_heating"], dwellings["norm_heating"]),
        "cooling": (dwellings["cur_cooling"], dwellings["norm_cooling"]),
        "thermal": (
            dwellings["cur_heating"] + dwellings["cur_cooling"],
            dwellings["norm_heating"] + dwellings["norm_cooling"],
        ),
    }
    for label, (cur, norm) in parts.items():
        flags = jd.thermal_underdemand(cur, norm)
        for column in ("below_50", "below_75", "below_90"):
            name = f"underdemand_{label}_{column.split('_')[1]}"
            dwellings[name] = flags[column].to_numpy()
            specs[name] = (name, None)
    reference = _reference_costs()
    logging.info("median declared cost by size: %s", reference.round(0).to_dict())
    median_cost = reference.reindex(
        dwellings["occupants"].clip(upper=SIZE_CAP)
    ).to_numpy()
    dwellings["bill_low"] = (dwellings["bill"].to_numpy() < 0.5 * median_cost).astype(
        float
    )
    dwellings["bill_high"] = (dwellings["bill"].to_numpy() > 2.0 * median_cost).astype(
        float
    )
    specs["bill_below_half_median"] = ("bill_low", None)
    specs["bill_above_twice_median"] = ("bill_high", None)
    intensity = (dwellings["norm_heating"] + dwellings["norm_cooling"]) / dwellings[
        "sqft"
    ]
    cut = jd.weighted_median(intensity.to_numpy(), dwellings["weight"].to_numpy())
    dwellings["inefficient"] = (intensity > cut).astype(float)
    specs["inefficient_dwelling"] = ("inefficient", None)
    logging.info("median normative thermal energy per square foot: %.2f", cut)
    tracts = jd.resampled_ratios(
        dwellings, specs, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
    )
    calibrated = pd.read_parquet(config.INTERIM / f"calibrated_incomes_{STATE}.parquet")
    rows = calibrated.merge(
        dwellings[
            ["GEOID", "building_id", "bill", "weight", "occupants", "inefficient"]
        ],
        on=["GEOID", "building_id"],
        how="inner",
    )
    rows["weight"] = rows["weight"] * rows["fraction"]
    line = jd.poverty_line(rows["occupants"])
    poor = (rows["income"] - rows["bill"]) < line
    rows["poor_residual"] = poor.astype(float)
    rows["poor_inefficient"] = (poor & (rows["inefficient"] > 0)).astype(float)
    income = jd.resampled_ratios(
        rows,
        {
            "poor_residual_inefficient": ("poor_inefficient", None),
            "poor_residual_check": ("poor_residual", None),
        },
        draws=config.INDICATOR_DRAWS,
        seed=config.INDICATOR_SEED,
    )
    tracts = tracts.merge(income, on="GEOID", how="left")
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    )[["GEOID", "buildings", "few_buildings"]]
    tracts = tracts.merge(burden, on="GEOID", how="left")
    processed = config.ROOT / "data" / "processed"
    tracts.to_csv(processed / f"tract_indicators_{STATE}.csv", index=False)
    weight = dwellings.groupby("GEOID")["weight"].sum().reindex(tracts["GEOID"])
    for name in specs:
        logging.info(
            "%s: households of the tracts %.3f, tracts median %.3f",
            name,
            np.average(tracts[name].fillna(0), weights=weight.to_numpy()),
            tracts[name].median(),
        )
    logging.info(
        "poor after energy and in an inefficient dwelling: %.3f (poor after energy "
        "%.3f)",
        np.average(
            tracts["poor_residual_inefficient"].fillna(0), weights=weight.to_numpy()
        ),
        np.average(tracts["poor_residual_check"].fillna(0), weights=weight.to_numpy()),
    )


def _annual_bills(label: str) -> pd.Series:
    """Annual bill of every dwelling of every tract from a bill file of section E."""
    path = config.INTERIM / f"dwelling_cost_validation_{label}_{STATE}.parquet"
    if not path.exists():
        raise SystemExit(
            f"{path.name} not found: set RUN_REQUIRED_COST = True in config.py and run "
            "12_energy_cost.py first"
        )
    bills = pd.read_parquet(path)
    return bills.groupby(["GEOID", "building_id"])["total"].sum()


def section_b_gap_cost() -> None:
    """Price of the comfort gap by tract: under-spending and required cost.

    The under-spending of a dwelling is the annual cost of the energy that it lacks
    to stay between 18 and 26 degrees Celsius while there is someone at home
    (``deficit`` bill of ``12_energy_cost.py``, section E, minus the current bill).
    By tract: the mean under-spending, its share of the current bill, its share of
    the income of the tract, and the mean under-spending of the households that demand
    less than half of the normative energy (the depth of the under-demand). With the
    energy of the standard (``required`` bill), the share of households below the
    poverty line after paying it, alone and with a required cost above the median, as
    a sensitivity of the cost of the low-income high-cost measure. Intervals as in
    section A. Writes ``data/processed/tract_gap_cost_<state>.csv``.
    """
    tables = config.ROOT / "data" / "results" / "tables"
    comfort = pd.read_csv(tables / f"comfort_gap_by_dwelling_{STATE}.csv")
    dwellings = _dwellings().merge(comfort, on="building_id", how="inner")
    keys = pd.MultiIndex.from_frame(dwellings[["GEOID", "building_id"]])
    for label in ("required", "deficit"):
        dwellings[f"bill_{label}"] = _annual_bills(label).reindex(keys).to_numpy()
    extra = dwellings["bill_deficit"] - dwellings["bill"]
    dwellings["subgasto"] = extra.clip(lower=0)
    thermal_cur = dwellings["cur_heating"] + dwellings["cur_cooling"]
    thermal_norm = dwellings["norm_heating"] + dwellings["norm_cooling"]
    flag = jd.thermal_underdemand(thermal_cur, thermal_norm)["below_50"]
    dwellings["underdemand_50"] = flag.to_numpy()
    dwellings["subgasto_underdemand"] = (
        dwellings["subgasto"] * dwellings["underdemand_50"]
    )
    calibrated = pd.read_parquet(config.INTERIM / f"calibrated_incomes_{STATE}.parquet")
    rows = calibrated.merge(
        dwellings[
            [
                "GEOID",
                "building_id",
                "bill",
                "bill_required",
                "weight",
                "occupants",
                "subgasto",
            ]
        ],
        on=["GEOID", "building_id"],
        how="inner",
    )
    rows["weight"] = rows["weight"] * rows["fraction"]
    line = jd.poverty_line(rows["occupants"])
    median_required = jd.weighted_median(
        dwellings["bill_required"].to_numpy(), dwellings["weight"].to_numpy()
    )
    poor = (rows["income"] - rows["bill_required"]) < line
    rows["poor_required"] = poor.astype(float)
    rows["poor_highcost_required"] = (
        poor & (rows["bill_required"] > median_required)
    ).astype(float)
    rows["subgasto_over_income_num"] = rows["subgasto"]
    rows["income_den"] = rows["income"].clip(lower=1.0)
    seed, draws = config.INDICATOR_SEED, config.INDICATOR_DRAWS
    first = jd.resampled_ratios(
        dwellings.assign(one=1.0),
        {
            "subgasto_mean": ("subgasto", None),
            "subgasto_share_of_bill": ("subgasto", "bill"),
            "subgasto_underdemand_mean": (
                "subgasto_underdemand",
                "underdemand_50",
            ),
        },
        draws=draws,
        seed=seed,
    )
    second = jd.resampled_ratios(
        rows,
        {
            "subgasto_share_of_income": ("subgasto_over_income_num", "income_den"),
            "poor_residual_required": ("poor_required", None),
            "poor_highcost_required": ("poor_highcost_required", None),
        },
        draws=draws,
        seed=seed,
    )
    out = first.merge(second, on="GEOID", how="outer")
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    )[["GEOID", "buildings", "few_buildings"]]
    out = out.merge(burden, on="GEOID", how="left")
    out.to_csv(
        config.ROOT / "data" / "processed" / f"tract_gap_cost_{STATE}.csv", index=False
    )
    weight = dwellings.groupby("GEOID")["weight"].sum().reindex(out["GEOID"])
    logging.info("median required bill of the state %.0f", median_required)
    for name in (
        "subgasto_mean",
        "subgasto_share_of_bill",
        "subgasto_underdemand_mean",
        "subgasto_share_of_income",
        "poor_residual_required",
        "poor_highcost_required",
    ):
        logging.info(
            "%s: households of the tracts %.3f, tracts median %.3f",
            name,
            np.average(out[name].fillna(0), weights=weight.to_numpy()),
            out[name].median(),
        )


KBTU_PER_KWH = 3.412
FUEL_OF_COLUMN = {
    "heating_natural_gas_kwh": "natural_gas",
    "heating_propane_kwh": "propane",
    "heating_fuel_oil_kwh": "fuel_oil",
    "heating_electricity_kwh": "electricity",
}


def _own_technology_inputs(expected: bool = False) -> pd.DataFrame:
    """Efficiency and variable price of the heating and cooling of every dwelling.

    The final energy that every dwelling uses today for heating and cooling (the
    sum of the months of ``end_use_monthly``) against its useful energy gives the
    efficiency of its own equipment (the coefficient of performance of the cooling
    system); the variable bill per kWh of each fuel of the dwelling (the part of the
    bill that depends on the energy, with its taxes, over the energy) is its price.
    With ``expected`` the energy and the tariffs are those of the expected year.
    """
    from utah_ejpi import end_use_monthly as eum

    suffix = "_expected" if expected else ""
    label = "expected" if expected else "validation"
    monthly = pd.read_parquet(
        config.ROOT / "data" / "processed" / f"end_use_monthly{suffix}_{STATE}.parquet"
    )
    grouped = eum.group_monthly(monthly, include_solar=False)
    first = grouped.drop_duplicates("building_id")[["GEOID", "building_id"]]
    grouped = grouped.merge(first, on=["GEOID", "building_id"])
    columns = list(FUEL_OF_COLUMN) + ["cooling_electricity_kwh"]
    final = grouped.groupby("building_id")[columns].sum()
    bills = pd.read_parquet(config.INTERIM / f"dwelling_cost_{label}_{STATE}.parquet")
    if "variable" not in bills.columns:
        raise SystemExit(
            f"dwelling_cost_{label} lacks 'variable': run 12_energy_cost.py again"
        )
    price = (
        bills.groupby(["GEOID", "building_id", "energy_type"])
        .agg(variable=("variable", "sum"), kwh=("kwh", "sum"))
        .reset_index()
    )
    price["price"] = price["variable"] / price["kwh"].where(price["kwh"] > 1.0)
    table = price.pivot_table(
        index=["GEOID", "building_id"], columns="energy_type", values="price"
    )
    table.columns = [f"price_{c}" for c in table.columns]
    table = table.reset_index()
    for column in table.columns[2:]:
        mean = table.groupby("GEOID")[column].transform("mean")
        table[column] = table[column].fillna(mean).fillna(table[column].mean())
    return table.merge(final.reset_index(), on="building_id", how="left")


def own_technology_dwellings(expected: bool = False) -> pd.DataFrame:
    """Heating and cooling cost of every dwelling, own equipment against heat pump.

    Per dwelling: the cost of closing the comfort gap with the equipment of the
    dwelling, the annual cost of heating and cooling today (``current_hvac``), with the
    energy of the standard and the own equipment (``hvac_standard_own``) and with a
    heat pump that replaces the equipment (``hvac_standard_hp``), and their difference
    (``hvac_change_hp``). Tariffs of the baseline year. It is the first part of
    ``section_c_own_technology``. With ``expected`` the final energy and the tariffs are
    those of the expected year, and the useful energy of the standard and of the heat
    pump is scaled by the change of the final energy of each end use of the dwelling
    (an approximation: the comfort gap is not simulated again for the expected year).
    """
    tables = config.ROOT / "data" / "results" / "tables"
    comfort = pd.read_csv(tables / f"comfort_gap_by_dwelling_{STATE}.csv")
    inputs = _own_technology_inputs(expected)
    d = _dwellings().merge(comfort, on="building_id", how="inner")
    if expected:
        base = _own_technology_inputs(False).set_index("building_id")
        base = base.groupby(level=0).first()
        now = inputs.set_index("building_id").groupby(level=0).first()
        heat = [c for c in FUEL_OF_COLUMN]
        ratio_heat = (
            now[heat].sum(axis=1)
            / base[heat].sum(axis=1).where(base[heat].sum(axis=1) > 0)
        ).fillna(1.0)
        ratio_cool = (
            now["cooling_electricity_kwh"]
            / base["cooling_electricity_kwh"].where(base["cooling_electricity_kwh"] > 0)
        ).fillna(1.0)
        for column in (
            "cur_heating",
            "gap_over_heating",
            "heat_pump_replacement_heating_kwh",
            "heat_pump_auxiliary_heating_kwh",
        ):
            d[column] = d[column] * d["building_id"].map(ratio_heat)
        for column in (
            "cur_cooling",
            "gap_over_cooling",
            "heat_pump_replacement_cooling_kwh",
            "heat_pump_auxiliary_cooling_kwh",
        ):
            d[column] = d[column] * d["building_id"].map(ratio_cool)
    d = d.merge(inputs, on=["GEOID", "building_id"], how="left")
    fuel_columns = list(FUEL_OF_COLUMN)
    final_heat = d[fuel_columns].sum(axis=1)
    main = (
        d[fuel_columns].idxmax(axis=1).where(final_heat > 0, "heating_electricity_kwh")
    )
    fuel = main.map(FUEL_OF_COLUMN)
    fuels = ("natural_gas", "propane", "fuel_oil", "electricity")
    missing = pd.Series(np.nan, index=d.index)
    price_heat = np.select(
        [fuel == f for f in fuels],
        [d.get(f"price_{f}", missing) for f in fuels],
        default=np.nan,
    )
    price_heat = np.where(np.isnan(price_heat), d["price_electricity"], price_heat)
    eta_heat = (d["cur_heating"] / KBTU_PER_KWH) / final_heat.where(final_heat > 0)
    lack_heat = d["gap_over_heating"] / KBTU_PER_KWH
    d["cost_heating_own"] = (lack_heat / eta_heat).fillna(0.0) * price_heat
    has_system = d["cur_cooling"] > 0
    cop = (d["cur_cooling"] / KBTU_PER_KWH) / d["cooling_electricity_kwh"].where(
        d["cooling_electricity_kwh"] > 0
    )
    lack_cool = d["gap_over_cooling"] / KBTU_PER_KWH
    d["cost_cooling_own"] = np.where(
        has_system, (lack_cool / cop).fillna(0.0) * d["price_electricity"], 0.0
    )
    d["no_cooling_system"] = (~has_system).astype(float)
    d["cost_own"] = d["cost_heating_own"] + d["cost_cooling_own"]
    d["cost_no_system_hp"] = np.where(
        has_system, 0.0, d["heat_pump_auxiliary_cooling_kwh"] * d["price_electricity"]
    )
    d["cost_hp_gap"] = (
        d["heat_pump_auxiliary_heating_kwh"] + d["heat_pump_auxiliary_cooling_kwh"]
    ) * d["price_electricity"]
    current_hvac = (
        np.where(final_heat > 0, final_heat * price_heat, 0.0)
        + d["cooling_electricity_kwh"].fillna(0.0) * d["price_electricity"]
    )
    d["hvac_standard_own"] = current_hvac + d["cost_own"] + d["cost_no_system_hp"]
    d["hvac_standard_hp"] = (
        d["heat_pump_replacement_heating_kwh"] + d["heat_pump_replacement_cooling_kwh"]
    ) * d["price_electricity"]
    d["hvac_change_hp"] = d["hvac_standard_hp"] - d["hvac_standard_own"]
    d["current_hvac"] = current_hvac
    d["main_heating_fuel"] = fuel
    d["current_heating_cost"] = np.where(final_heat > 0, final_heat * price_heat, 0.0)
    d["current_cooling_cost"] = (
        d["cooling_electricity_kwh"].fillna(0.0) * d["price_electricity"]
    )
    d["heat_pump_cost"] = d["hvac_standard_hp"]
    return d


def section_c_own_technology() -> None:
    """Cost of closing the comfort gap with the equipment of the dwelling.

    Linear projection of the current cost of each end use: the useful energy that
    the dwelling lacks (the positive part of the gap, ``gap_over_*``) is divided by
    the efficiency of its own equipment (useful over final energy today) and priced
    with the variable bill per kWh of the fuel it uses for that end use. A dwelling
    with no cooling system has no equipment: its cost is left apart and priced with a
    heat pump. Compared with the exact cost of ``12_energy_cost.py`` (section E) and
    with a heat pump that delivers the gap (``heat_pump_auxiliary_*``, same price of
    electricity), and, to see the effect of the heat pump, the annual cost of heating
    and cooling with the energy of the standard with the dwelling's own equipment
    (today's cost plus the cost of the lacking energy) and with a heat pump that
    replaces it (``heat_pump_replacement_*``). Also the cost of the lacking energy per
    degree-hour of discomfort. Writes
    ``data/processed/tract_own_technology_<state>.csv``.
    """
    d = own_technology_dwellings()
    deficit = d["over_annual_tolerance_current"].astype(float)
    d["deficit"] = deficit
    d["gap_cost_deficit"] = (d["cost_own"] + d["cost_no_system_hp"]) * deficit
    d["degree_hours_deficit"] = d["degree_hours_current"] * deficit
    specs = {
        "gap_cost_own": ("cost_own", None),
        "gap_cost_no_system_heat_pump": ("cost_no_system_hp", None),
        "gap_cost_heat_pump": ("cost_hp_gap", None),
        "no_cooling_system": ("no_cooling_system", None),
        "hvac_cost_current": ("current_hvac", None),
        "hvac_cost_standard_own": ("hvac_standard_own", None),
        "hvac_cost_standard_heat_pump": ("hvac_standard_hp", None),
        "hvac_change_heat_pump": ("hvac_change_hp", None),
        "gap_cost_per_degree_hour": ("gap_cost_deficit", "degree_hours_deficit"),
    }
    out = jd.resampled_ratios(
        d, specs, draws=config.INDICATOR_DRAWS, seed=config.INDICATOR_SEED
    )
    burden = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_burden_{STATE}.csv",
        dtype={"GEOID": str},
    )[["GEOID", "buildings", "few_buildings"]]
    out = out.merge(burden, on="GEOID", how="left")
    out.to_csv(
        config.ROOT / "data" / "processed" / f"tract_own_technology_{STATE}.csv",
        index=False,
    )
    exact = (
        _annual_bills("deficit")
        .reindex(pd.MultiIndex.from_frame(d[["GEOID", "building_id"]]))
        .to_numpy()
        - d["bill"].to_numpy()
    )
    d["exact"] = np.clip(exact, 0.0, None)
    w = d["weight"].to_numpy()
    tract_weight = d.groupby("GEOID")["weight"].sum().reindex(out["GEOID"]).to_numpy()
    for name in specs:
        logging.info(
            "%s: households of the tracts %.3f, tracts median %.3f",
            name,
            np.average(out[name].fillna(0), weights=tract_weight),
            out[name].median(),
        )
    both = d["cost_own"] + d["cost_no_system_hp"]
    logging.info(
        "linear projection %.1f against the exact cost %.1f (correlation %.3f)",
        np.average(both, weights=w),
        np.average(d["exact"], weights=w),
        float(np.corrcoef(both, d["exact"])[0, 1]),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    section_a_indicators()
    section_b_gap_cost()
    section_c_own_technology()
