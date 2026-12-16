"""Annual cost of the energy of each tract, by fuel and by end use.

Run from the project root: ``python analysis/12_energy_cost.py``. It needs the
monthly energy of every dwelling (``03_energy_requirement.py``, section D), the
assignment of tariffs and tax jurisdictions (``11_tariff_assignment.py``) and the
reference tables in ``data/reference/<state>``.

Section A. Bill of every dwelling in every tract and month, in the two modes of the
cost: by year (each month with the tariff in force that month,
``config.TARIFF_VALIDATION_YEAR``; the electricity is the net of the panels that
the dwellings already have, as the utilities bill it, and it is the mode used to
compare with the Energy Information Administration) and by reference date (every
month with the tariff of ``config.TARIFF_DATE``; the electricity is the one the
dwelling uses, without its panels). Writes the annual cost per tract, fuel and end
use (``tract_cost_<mode>_ut.csv`` in ``data/interim``) and the annual totals of the
households by tract and tariff (``tract_cost_<mode>_by_tariff_ut.csv``), which the
validation against the Energy Information Administration reads, and the annual bill
of every dwelling in every tract (``dwelling_cost_<mode>_ut.parquet``), which the
comparison of the burden with the Census microdata reads (``13_validation.py``,
section N).

Electricity and natural gas are billed with their tariff tables. Propane and fuel
oil have no tariff: they are priced with the average residential price of the
state of the year (``data/reference/<state>/fuel_prices.csv``, Energy Information
Administration, State Energy Data System), with no fixed charge and no taxes, and
the year after the last one of the table uses the last one.

With ``config.PROPANE_BILL_TO_DECLARED`` the price of propane is multiplied by the
factor that brings the mean annual bill of the dwellings that heat with propane (prices
of ``config.TARIFF_VALIDATION_YEAR``) to the cost declared by the Utah households that
heat with bottled or tank gas in the five-year microdata 2014-2018. The factor, with the
declared mean, its standard error and the modeled mean, is written to
``propane_bill_factor_<state>.csv`` in ``data/results/tables`` and applies to every
section and year.

Section B (only with ``config.RUN_BILL_UNCERTAINTY``). Uncertainty of the annual bill
of each tract from the simulations of its energy (``05_uncertainty.py``): the bill
is computed with the heating and with the cooling energy of every dwelling
multiplied by a grid of factors, and each simulation of the tract (its energy over
the mean energy of the simulations, by fuel) is carried to the bill by
interpolation. The error of the heating and of the cooling is the one of the
simulations; the other end uses are taken as modeled, and the monthly shape is not
perturbed. Writes the simulations of the bill and its summary by tract.

Section D (same flag, only the mode by year). Sensitivity of the bill to the heating
fuel mix: the dwellings are reweighted by their heating fuel (natural gas,
electricity, other) with the ratio between the share of occupied dwellings of the 5-year
survey 2014-2018 and of 2020-2024 (table B25040), first with the ratio of the whole
state and then with the ratio of each tract (limited to 0.5 to 2), and the weights of
the tract are normalized to one. Writes ``tract_cost_fuel_mix_<state>.csv``.

Section E (only with ``config.RUN_REQUIRED_COST``, mode by year). Annual bill of every
dwelling when the energy that closes its comfort gap is added to the heating and
cooling it uses: heating fuel and electricity (``gap_fuel_heating_kwh``,
``gap_electricity_heating_kwh``) with the dwelling's own equipment, and cooling
electricity with its own system (``gap_electricity_cooling_kwh``) or, if it has no
cooling system, with the electricity of a heat pump that delivers the gap
(``heat_pump_auxiliary_cooling_kwh``). The annual gap is spread over the months with the
monthly shape of the same energy of the dwelling. Two bills: ``required`` (the energy of
the standard, which can be below the current one when the dwelling is over-conditioned)
and ``deficit`` (only the energy that the dwelling lacks). Writes
``dwelling_cost_validation_required_<state>.parquet`` and
``dwelling_cost_validation_deficit_<state>.parquet`` in ``data/interim``.

Section F (only with ``config.RUN_SCENARIO_BILLS``, mode by year). Annual bill of every
dwelling in a colder or warmer year: the heating and the cooling energy of each dwelling
are multiplied by its climate factor for each shift of
``config.CLIMATE_SCENARIO_SHIFTS``
(``data/interim/climate_factors_<state>.csv``, from ``16_scenarios.py``, section A) and
the bill is computed again with the tariffs of the validation year. Writes
``dwelling_cost_validation_shift_<shift>_<state>.parquet`` in ``data/interim``.

Section G (only with ``config.RUN_EXPECTED_COST``). Bill of every dwelling in the
expected year: the monthly energy of ``26_expected_year.py``
(``end_use_monthly_expected_<state>.parquet``) with the tariffs of
``config.TARIFF_DATE``, as the mode by reference date (the electricity is the one the
dwelling uses, without its panels). Writes ``tract_cost_expected_<state>.csv``,
``tract_cost_expected_by_tariff_<state>.csv`` and
``dwelling_cost_expected_<state>.parquet`` in ``data/interim``.

Section C (same flag, only the mode by year). Sensitivity of the bill to the monthly
pattern of the energy: the energy of every month and fuel is multiplied by the ratio
between the share of the year that the Energy Information Administration measured
in that month and the share that the model gives (``monthly_state_check_<state>.csv``
of ``13_validation.py``), which keeps the annual energy and moves only its monthly
shape. Writes ``tract_cost_monthly_pattern_<state>.csv`` in ``data/results/tables``.
"""

import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import end_use_monthly as eum
from utah_ejpi import energy_cost as ec
from utah_ejpi import household_cost as hc
from utah_ejpi import validation as vd

STATE = config.STATE.lower()
REF = config.TARIFF_REFERENCE
MONTHLY = config.ROOT / "data" / "processed" / f"end_use_monthly_{STATE}.parquet"
BASELINE_ASSIGNMENT = "electricity_validation"
MODES = {
    "validation": {
        "year": config.TARIFF_VALIDATION_YEAR,
        "solar": True,
        "assignment": BASELINE_ASSIGNMENT,
    },
    "current": {
        "tariff_date": config.TARIFF_DATE,
        "solar": False,
        "assignment": "electricity_current",
    },
}


def _tract_households() -> pd.Series:
    """Occupied housing units of each tract (Census 2020, summed from the blocks)."""
    h3 = pd.read_csv(
        config.RAW / "census_2020" / f"H3_dhc2020_block_{STATE}.csv",
        dtype={"GEOID_BLOCK": str},
    )
    units = h3.set_index("GEOID_BLOCK")["H3_002N"]
    return units.groupby(units.index.str[:11]).sum()


def _customer_class() -> pd.Series:
    """Class of customer of every modeled dwelling of ResStock."""
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    meta = pd.read_parquet(path, columns=["bldg_id", "in.geometry_building_type_acs"])
    types = meta.set_index("bldg_id")["in.geometry_building_type_acs"]
    return hc.customer_class_of(types)


def _tariffs() -> pd.DataFrame:
    """Real tariffs plus the average prices of the EIA.

    The latest average price (year ``config.EIA_CURRENT_YEAR``) is the newest one
    that exists, so it is kept in force from its year onward; the average price of
    the validation year only applies to that year.
    """
    real = ec.read_tariff_table(REF / "tariff_components.csv")
    average = ec.read_tariff_table(config.INTERIM / f"tariff_eia_average_{STATE}.csv")
    latest = average["tariff_id"].str.startswith(f"eia{config.EIA_CURRENT_YEAR}_")
    average.loc[latest, "valid_to"] = ""
    return pd.concat([real, average], ignore_index=True)


def _ratios() -> dict[str, pd.DataFrame]:
    """Energy of each simulation over the mean of the simulations of its tract."""
    draws = pd.read_parquet(
        config.INTERIM / f"tract_energy_draws_linear_{STATE}.parquet"
    )
    draws = draws[draws["group"] == "all"]
    out = {}
    for name in (
        "heating_kwh_electricity",
        "heating_kwh_natural_gas",
        "heating_kwh_propane",
        "cooling_kwh_electricity",
    ):
        mean = draws.groupby("GEOID")[name].transform("mean")
        ratio = (draws[name] / mean).where(mean > 0, 1.0)
        out[name] = pd.DataFrame(
            {"GEOID": draws["GEOID"], "draw": draws["draw"], "ratio": ratio}
        )
    return out


def _declared_propane_cost() -> tuple[float, float]:
    """Mean annual gas cost declared by the households that heat with propane.

    Twelve times the monthly gas cost (bottled and tank gas is declared there) of the
    occupied dwellings whose main heating fuel is bottled, tank or liquefied gas, in
    the five-year microdata 2014-2018 (dollars of 2018), with its standard error from
    the replicate weights.
    """
    path = config.RAW / "pums_2018" / "5-Year" / f"psam_h{config.STATE_FIPS}.csv"
    pums = vd.read_pums_households(path, replicate_weights=True)
    users = pums[pums["heating_fuel"] == config.PUMS_HEATING_FUEL_PROPANE].copy()
    users["propane_year"] = 12 * users["gas_month"]
    users["group"] = "propane"
    out = vd.replicate_ratio(users, "group", "propane_year")
    return float(out["estimate"].iloc[0]), float(out["se"].iloc[0])


def _write_propane_factor(
    monthly: pd.DataFrame,
    households: pd.Series,
    classes: pd.Series,
    tariff: pd.DataFrame,
    taxes: pd.DataFrame,
    assignment: pd.DataFrame,
) -> None:
    """Compute and write the factor that brings the propane bill to the declared cost.

    The modeled bill of the dwellings that heat with propane is 52 % above the cost
    that the households declare. The factor is the declared mean over the modeled mean
    of those dwellings with the prices of ``config.TARIFF_VALIDATION_YEAR``; the
    propane bill is linear in its price, so the factor multiplies the price of every
    year. Writes ``propane_bill_factor_<state>.csv`` in ``data/results/tables``.
    """
    prices = pd.read_csv(REF / "fuel_prices.csv")
    declared, error = _declared_propane_cost()
    propane = monthly[["GEOID", "building_id", "month", "coef"]].copy()
    propane["heating_propane_kwh"] = monthly["heating_propane_kwh"]
    bills = hc.household_bills(
        propane,
        assignment,
        tariff,
        taxes,
        households,
        classes,
        year=config.TARIFF_VALIDATION_YEAR,
        fuel_prices=prices,
    )
    heating = monthly.groupby(["GEOID", "building_id"])["heating_propane_kwh"].sum()
    modeled = hc.mean_cost_of_users(bills, "propane", heating[heating > 0].index)
    factor = declared / modeled
    pd.DataFrame(
        [
            {
                "declared_mean_usd": declared,
                "declared_standard_error": error,
                "modeled_mean_usd": modeled,
                "factor": factor,
                "factor_low": (declared - 1.96 * error) / modeled,
                "factor_high": (declared + 1.96 * error) / modeled,
            }
        ]
    ).to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"propane_bill_factor_{STATE}.csv",
        index=False,
    )
    logging.info(
        "propane bill: modeled %.0f, declared %.0f (standard error %.0f), factor %.3f",
        modeled,
        declared,
        error,
        factor,
    )


def _fuel_prices() -> pd.DataFrame:
    """Prices of propane, fuel oil and wood, with the propane factor if it applies."""
    prices = pd.read_csv(REF / "fuel_prices.csv")
    if not config.PROPANE_BILL_TO_DECLARED:
        return prices
    path = (
        config.ROOT / "data" / "results" / "tables" / f"propane_bill_factor_{STATE}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(f"Run section A first: {path} is missing.")
    return hc.scale_fuel_prices(
        prices, "propane", float(pd.read_csv(path)["factor"][0])
    )


def section_a_costs() -> None:
    """Annual cost per tract, fuel and end use in both modes."""
    monthly = pd.read_parquet(MONTHLY)
    households = _tract_households()
    classes = _customer_class()
    tariff = _tariffs()
    taxes = ec.read_tax_table(REF / "tax_components.csv")
    gas = ec.read_assignment_table(config.INTERIM / f"tract_assignment_gas_{STATE}.csv")
    if config.PROPANE_BILL_TO_DECLARED:
        first = ec.read_assignment_table(
            config.INTERIM / f"tract_assignment_{BASELINE_ASSIGNMENT}_{STATE}.csv"
        )
        _write_propane_factor(
            eum.group_monthly(monthly, include_solar=False),
            households,
            classes,
            tariff,
            taxes,
            pd.concat([first, gas], ignore_index=True),
        )
    prices = _fuel_prices()
    for label, mode in MODES.items():
        electricity = ec.read_assignment_table(
            config.INTERIM / f"tract_assignment_{mode['assignment']}_{STATE}.csv"
        )
        assignment = pd.concat([electricity, gas], ignore_index=True)
        grouped = eum.group_monthly(monthly, include_solar=mode["solar"])
        reduced = hc.reduce_bills(
            grouped,
            {
                "costs": hc.annual_tract_costs,
                "dwellings": hc.annual_dwelling_costs,
                "tariffs": hc.annual_totals_by_tariff,
            },
            config.BILL_TRACTS_PER_BLOCK,
            config.BILL_WORKERS,
            assignment=assignment,
            tariff=tariff,
            taxes=taxes,
            tract_households=households,
            customer_class=classes,
            year=mode.get("year"),
            tariff_date=mode.get("tariff_date"),
            fuel_prices=prices,
        )
        costs = reduced["costs"]
        costs.to_csv(config.INTERIM / f"tract_cost_{label}_{STATE}.csv", index=False)
        reduced["dwellings"].to_parquet(
            config.INTERIM / f"dwelling_cost_{label}_{STATE}.parquet", index=False
        )
        reduced["tariffs"].to_csv(
            config.INTERIM / f"tract_cost_{label}_by_tariff_{STATE}.csv", index=False
        )
        if config.RUN_BILL_UNCERTAINTY:
            arguments = dict(
                assignment=assignment,
                tariff=tariff,
                taxes=taxes,
                tract_households=households,
                customer_class=classes,
                year=mode.get("year"),
                tariff_date=mode.get("tariff_date"),
                fuel_prices=prices,
            )
            _uncertainty(label, grouped, arguments, costs)
            if mode.get("year") is not None:
                _monthly_pattern(grouped, arguments, costs)
                _fuel_mix(grouped, arguments, costs)
        total = costs.groupby("energy_type").apply(
            lambda g: (g["total"] * g["households"]).sum() / g["households"].sum(),
            include_groups=False,
        )
        logging.info(
            "%s: mean annual bill per household by fuel (USD): %s",
            label,
            total.round(0).to_dict(),
        )


def section_g_expected_costs() -> None:
    """Annual cost per tract, fuel and end use in the expected year."""
    monthly = pd.read_parquet(
        config.ROOT / "data" / "processed" / f"end_use_monthly_expected_{STATE}.parquet"
    )
    mode = MODES["current"]
    electricity = ec.read_assignment_table(
        config.INTERIM / f"tract_assignment_{mode['assignment']}_{STATE}.csv"
    )
    gas = ec.read_assignment_table(config.INTERIM / f"tract_assignment_gas_{STATE}.csv")
    reduced = hc.reduce_bills(
        eum.group_monthly(monthly, include_solar=mode["solar"]),
        {
            "costs": hc.annual_tract_costs,
            "dwellings": hc.annual_dwelling_costs,
            "tariffs": hc.annual_totals_by_tariff,
        },
        config.BILL_TRACTS_PER_BLOCK,
        config.BILL_WORKERS,
        assignment=pd.concat([electricity, gas], ignore_index=True),
        tariff=_tariffs(),
        taxes=ec.read_tax_table(REF / "tax_components.csv"),
        tract_households=_tract_households(),
        customer_class=_customer_class(),
        year=None,
        tariff_date=mode["tariff_date"],
        fuel_prices=_fuel_prices(),
    )
    costs = reduced["costs"]
    costs.to_csv(config.INTERIM / f"tract_cost_expected_{STATE}.csv", index=False)
    reduced["dwellings"].to_parquet(
        config.INTERIM / f"dwelling_cost_expected_{STATE}.parquet", index=False
    )
    reduced["tariffs"].to_csv(
        config.INTERIM / f"tract_cost_expected_by_tariff_{STATE}.csv", index=False
    )
    total = costs.groupby("energy_type").apply(
        lambda g: (g["total"] * g["households"]).sum() / g["households"].sum(),
        include_groups=False,
    )
    logging.info("expected: mean bill by fuel (USD): %s", total.round(0).to_dict())


def _monthly_pattern(grouped: pd.DataFrame, arguments: dict, costs: pd.DataFrame):
    """Section C: bill with the monthly shape of the measured state totals."""
    check = pd.read_csv(
        config.ROOT / "data" / "results" / "tables" / f"monthly_state_check_{STATE}.csv"
    )
    check["ratio"] = check["share_measured_percent"] / check["share_modeled_percent"]
    work = grouped.copy()
    for fuel in ("electricity", "natural_gas"):
        ratio = check[check["fuel"] == fuel].set_index("month")["ratio"]
        columns = [
            c
            for c in work.columns
            if c.endswith(f"_{fuel}_kwh") and not c.startswith("solar_generation")
        ]
        work[columns] = work[columns].mul(work["month"].map(ratio), axis=0)
    shaped = hc.reduce_bills(
        work,
        {"costs": hc.annual_tract_costs},
        config.BILL_TRACTS_PER_BLOCK,
        config.BILL_WORKERS,
        **arguments,
    )["costs"]
    table = costs[["GEOID", "energy_type", "total"]].merge(
        shaped[["GEOID", "energy_type", "total"]],
        on=["GEOID", "energy_type"],
        suffixes=("_central", "_pattern"),
    )
    table["change_percent"] = (
        100 * (table["total_pattern"] / table["total_central"] - 1)
    ).where(table["total_central"] > 0)
    table.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"tract_cost_monthly_pattern_{STATE}.csv",
        index=False,
    )
    for fuel, part in table.groupby("energy_type"):
        change = part["change_percent"].dropna()
        if len(change):
            logging.info(
                "monthly pattern, %s: change in the annual bill, median %.1f %%, "
                "p05 %.1f %%, p95 %.1f %%",
                fuel,
                change.median(),
                change.quantile(0.05),
                change.quantile(0.95),
            )


def _heating_class() -> pd.Series:
    """Heating fuel class (gas, electricity, other) of every modeled dwelling."""
    path = (
        config.RAW
        / "resstock"
        / "2025_amy2018_release_1"
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade0.parquet"
    )
    fuel = pd.read_parquet(path, columns=["bldg_id", "in.heating_fuel"]).set_index(
        "bldg_id"
    )["in.heating_fuel"]
    return fuel.map({"Natural Gas": "gas", "Electricity": "electricity"}).fillna(
        "other"
    )


def _fuel_shares() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Heating fuel shares by tract in 2014-2018 and in 2020-2024 (table B25040)."""
    codes = {"B25040_002": "gas", "B25040_004": "electricity"}
    old = pd.read_csv(
        config.INTERIM / "acs5_2018_tracts2020" / f"B25040_tract_{STATE}.csv",
        dtype={"GEOID": str},
    )
    new = pd.read_csv(
        config.RAW / "acs" / "acs5_2024" / "B25040_tract_us.csv", dtype={"GEOID": str}
    )
    out = []
    for table in (old, new):
        table = table[table["GEOID"].str.startswith(config.STATE_FIPS)]
        wide = table.pivot(index="GEOID", columns="variable", values="estimate")
        shares = pd.DataFrame({name: wide[code] for code, name in codes.items()}).div(
            wide["B25040_001"], axis=0
        )
        shares["other"] = 1 - shares.sum(axis=1)
        shares["total"] = wide["B25040_001"]
        out.append(shares)
    return out[0], out[1]


def _fuel_mix(grouped: pd.DataFrame, arguments: dict, costs: pd.DataFrame) -> None:
    """Section D: bill with the heating fuel mix of 2014-2018."""
    old, new = _fuel_shares()
    classes = ["gas", "electricity", "other"]
    state = {
        c: (old[c] * old["total"]).sum()
        / old["total"].sum()
        / ((new[c] * new["total"]).sum() / new["total"].sum())
        for c in classes
    }
    logging.info(
        "state ratio of heating fuel shares 2014-2018 over 2020-2024: %s", state
    )
    kind = _heating_class().reindex(grouped["building_id"]).to_numpy()
    rows = []
    for name in ("state", "tract"):
        if name == "state":
            factor = pd.DataFrame({c: state[c] for c in classes}, index=new.index)
        else:
            factor = (old[classes] / new[classes].where(new[classes] > 0)).reindex(
                new.index
            )
            factor = factor.fillna(1.0).clip(0.5, 2.0)
        key = factor.reindex(grouped["GEOID"]).to_numpy()
        index = np.array([classes.index(k) for k in kind])
        weight = grouped["coef"].to_numpy() * np.where(
            np.isnan(key[np.arange(len(kind)), index]),
            1.0,
            key[np.arange(len(kind)), index],
        )
        work = grouped.copy()
        work["coef"] = weight
        work["coef"] = work["coef"] / work.groupby(["GEOID", "month"])[
            "coef"
        ].transform("sum")
        shaped = hc.reduce_bills(
            work,
            {"costs": hc.annual_tract_costs},
            config.BILL_TRACTS_PER_BLOCK,
            config.BILL_WORKERS,
            **arguments,
        )["costs"]
        table = costs[["GEOID", "energy_type", "total"]].merge(
            shaped[["GEOID", "energy_type", "total"]],
            on=["GEOID", "energy_type"],
            suffixes=("_central", "_mix"),
        )
        table["factors"] = name
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    table["change_percent"] = (
        100 * (table["total_mix"] / table["total_central"] - 1)
    ).where(table["total_central"] > 0)
    table.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"tract_cost_fuel_mix_{STATE}.csv",
        index=False,
    )
    total = (
        table.groupby(["factors", "GEOID"])[["total_central", "total_mix"]]
        .sum()
        .assign(change=lambda t: 100 * (t["total_mix"] / t["total_central"] - 1))
    )
    for (name, fuel), part in table.groupby(["factors", "energy_type"]):
        change = part["change_percent"].dropna()
        if len(change):
            logging.info(
                "fuel mix (%s factors), %s: change in the annual bill, median %.1f %%, "
                "p05 %.1f %%, p95 %.1f %%",
                name,
                fuel,
                change.median(),
                change.quantile(0.05),
                change.quantile(0.95),
            )
    for name, part in total.groupby("factors"):
        logging.info(
            "fuel mix (%s factors), all fuels: median change %.1f %%, p05 %.1f %%, "
            "p95 %.1f %%",
            name,
            part["change"].median(),
            part["change"].quantile(0.05),
            part["change"].quantile(0.95),
        )


def _uncertainty(
    label: str, grouped: pd.DataFrame, arguments: dict, costs: pd.DataFrame
) -> None:
    """Section B: simulations of the annual bill of each tract and their summary."""
    ratios = _ratios()
    scaled = {
        "heating": [
            c
            for c in (
                "heating_electricity_kwh",
                "heating_natural_gas_kwh",
                "heating_propane_kwh",
            )
            if c in grouped
        ],
        "cooling": ["cooling_electricity_kwh"],
    }
    response = hc.bill_response(
        grouped,
        scaled,
        tracts_per_block=config.BILL_TRACTS_PER_BLOCK,
        workers=config.BILL_WORKERS,
        **arguments,
    )
    one = response[response["scale"] == 1.0].drop_duplicates(["GEOID", "energy_type"])
    base = one.set_index(["GEOID", "energy_type"])["total"]
    parts = {}
    for fuel, scenario, key in (
        ("natural_gas", "heating", "heating_kwh_natural_gas"),
        ("propane", "heating", "heating_kwh_propane"),
    ):
        parts[fuel] = hc.interpolate_bill_response(
            response, scenario, fuel, ratios[key]
        )
    heat = hc.interpolate_bill_response(
        response, "heating", "electricity", ratios["heating_kwh_electricity"]
    )
    cool = hc.interpolate_bill_response(
        response, "cooling", "electricity", ratios["cooling_kwh_electricity"]
    )
    keys = ["GEOID", "draw"]
    electricity = heat.merge(cool, on=keys, suffixes=("_h", "_c"))
    reference = (
        electricity["GEOID"]
        .map(base.xs("electricity", level="energy_type"))
        .fillna(0.0)
    )
    electricity["electricity"] = np.maximum(
        electricity["total_h"] + electricity["total_c"] - reference, 0.0
    )
    draws = electricity[keys + ["electricity"]]
    for fuel, part in parts.items():
        draws = draws.merge(
            part[keys + ["total"]].rename(columns={"total": fuel}), on=keys, how="left"
        )
    draws = draws.fillna(0.0)
    fuels = ["electricity", "natural_gas", "propane"]
    draws["total"] = draws[fuels].sum(axis=1)
    draws.to_parquet(
        config.INTERIM / f"tract_cost_draws_{label}_{STATE}.parquet", index=False
    )
    central = (
        costs.pivot_table(index="GEOID", columns="energy_type", values="total")
        .reindex(columns=fuels)
        .fillna(0.0)
    )
    summary = draws.groupby("GEOID")["total"].agg(
        mean="mean",
        sd="std",
        p05=lambda x: x.quantile(0.05),
        p95=lambda x: x.quantile(0.95),
    )
    summary["central"] = central.sum(axis=1)
    summary["cv"] = summary["sd"] / summary["mean"]
    for fuel in fuels:
        summary[f"central_{fuel}"] = central[fuel]
        summary[f"sd_{fuel}"] = draws.groupby("GEOID")[fuel].std()
    summary.reset_index().to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"tract_cost_uncertainty_{label}_{STATE}.csv",
        index=False,
    )
    logging.info(
        "%s: bill uncertainty, median coefficient of variation %.3f, "
        "mean of simulations over central bill %.3f",
        label,
        summary["cv"].median(),
        (summary["mean"] / summary["central"]).median(),
    )


def section_e_required_costs() -> None:
    """Annual bill of every dwelling with the energy that closes its comfort gap."""
    comfort = pd.read_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"comfort_gap_by_dwelling_{STATE}.csv"
    ).set_index("building_id")
    cooling = np.where(
        comfort["cur_cooling"] <= 0.0,
        comfort["heat_pump_auxiliary_cooling_kwh"],
        comfort["gap_electricity_cooling_kwh"],
    )
    gap = pd.DataFrame(
        {
            "heating_fuel_kwh": comfort["gap_fuel_heating_kwh"],
            "heating_electricity_kwh": comfort["gap_electricity_heating_kwh"],
            "cooling_electricity_kwh": cooling,
        },
        index=comfort.index,
    )
    monthly = pd.read_parquet(MONTHLY)
    households = _tract_households()
    classes = _customer_class()
    tariff = _tariffs()
    taxes = ec.read_tax_table(REF / "tax_components.csv")
    prices = _fuel_prices()
    gas = ec.read_assignment_table(config.INTERIM / f"tract_assignment_gas_{STATE}.csv")
    mode = MODES["validation"]
    electricity = ec.read_assignment_table(
        config.INTERIM / f"tract_assignment_{mode['assignment']}_{STATE}.csv"
    )
    assignment = pd.concat([electricity, gas], ignore_index=True)
    grouped = eum.group_monthly(monthly, include_solar=mode["solar"])
    for label, positive in (("required", False), ("deficit", True)):
        work = hc.add_gap_energy(grouped, gap, positive_only=positive)
        annual = hc.reduce_bills(
            work,
            {"dwellings": hc.annual_dwelling_costs},
            config.BILL_TRACTS_PER_BLOCK,
            config.BILL_WORKERS,
            assignment=assignment,
            tariff=tariff,
            taxes=taxes,
            tract_households=households,
            customer_class=classes,
            year=mode.get("year"),
            tariff_date=mode.get("tariff_date"),
            fuel_prices=prices,
        )["dwellings"]
        annual.to_parquet(
            config.INTERIM / f"dwelling_cost_validation_{label}_{STATE}.parquet",
            index=False,
        )
        per_dwelling = (
            annual.groupby(["GEOID", "building_id"])
            .agg(total=("total", "sum"), weight=("weight", "max"))
            .reset_index()
        )
        logging.info(
            "%s: mean annual bill per household %.0f USD",
            label,
            np.average(per_dwelling["total"], weights=per_dwelling["weight"]),
        )


def section_f_scenario_bills(expected: bool = False) -> None:
    """Annual bill of every dwelling with the climate factor of each shift.

    With ``expected`` the energy is the monthly energy of the expected year, the
    tariffs those in force on ``config.TARIFF_DATE`` and the files are named
    ``dwelling_cost_expected_shift_<shift>_<state>.parquet``.
    """
    factors = pd.read_csv(config.INTERIM / f"climate_factors_{STATE}.csv").set_index(
        "building_id"
    )
    monthly = pd.read_parquet(
        config.ROOT / "data" / "processed" / f"end_use_monthly_expected_{STATE}.parquet"
        if expected
        else MONTHLY
    )
    households = _tract_households()
    classes = _customer_class()
    tariff = _tariffs()
    taxes = ec.read_tax_table(REF / "tax_components.csv")
    prices = _fuel_prices()
    gas = ec.read_assignment_table(config.INTERIM / f"tract_assignment_gas_{STATE}.csv")
    mode = MODES["current" if expected else "validation"]
    electricity = ec.read_assignment_table(
        config.INTERIM / f"tract_assignment_{mode['assignment']}_{STATE}.csv"
    )
    assignment = pd.concat([electricity, gas], ignore_index=True)
    grouped = eum.group_monthly(monthly, include_solar=mode["solar"])
    label = "expected" if expected else "validation"
    heating = [
        c for c in grouped.columns if c.startswith("heating_") and c.endswith("_kwh")
    ]
    for shift in config.CLIMATE_SCENARIO_SHIFTS:
        work = grouped.copy()
        heat = work["building_id"].map(factors[f"heating_{shift:+g}"]).fillna(1.0)
        cool = work["building_id"].map(factors[f"cooling_{shift:+g}"]).fillna(1.0)
        work[heating] = work[heating].mul(heat, axis=0)
        work["cooling_electricity_kwh"] = work["cooling_electricity_kwh"] * cool
        annual = hc.reduce_bills(
            work,
            {"dwellings": hc.annual_dwelling_costs},
            config.BILL_TRACTS_PER_BLOCK,
            config.BILL_WORKERS,
            assignment=assignment,
            tariff=tariff,
            taxes=taxes,
            tract_households=households,
            customer_class=classes,
            year=mode.get("year"),
            tariff_date=mode.get("tariff_date"),
            fuel_prices=prices,
        )["dwellings"]
        annual.to_parquet(
            config.INTERIM / f"dwelling_cost_{label}_shift_{shift:+g}_{STATE}.parquet",
            index=False,
        )
        logging.info("shift %+g done", shift)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not MONTHLY.exists():
        raise SystemExit(
            f"{MONTHLY.name} not found: set BUILD_END_USE_MONTHLY = True in config.py "
            "and run 03_energy_requirement.py first"
        )
    section_a_costs()
    if config.RUN_EXPECTED_COST:
        section_g_expected_costs()
    if config.RUN_REQUIRED_COST:
        section_e_required_costs()
    if config.RUN_SCENARIO_BILLS:
        section_f_scenario_bills()
