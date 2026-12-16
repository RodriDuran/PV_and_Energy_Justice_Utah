"""Saving of the bill of each measure, from the simulated energy, at two thermostats.

Run from the project root: ``python analysis/44_scenario_savings.py``. It needs the
series of ``43_scenario_runs.py`` (``data/interim/scenario_models_<state>``), the
monthly energy of the dwellings (``03_energy_requirement.py``) and the tariffs
(``11_tariff_assignment.py``, ``12_energy_cost.py``). It takes a few minutes per
measure and variant (``config.RUN_SCENARIO_SAVINGS``).

For each dwelling and measure (``envelope``, ``heat_pump``, ``dual_fuel``,
``combined``) the monthly
change of the energy of every fuel is the simulated energy of the whole home with the
measure minus the simulated energy without it, in the same tool, added to the monthly
energy of the dwelling of ``end_use_monthly`` and billed with the exact tariff of its
tract (tiers, seasons, fixed charge and taxes: ``utah_ejpi.household_cost``). Three
variants:

``current``
    The household keeps its behavior: energy with the measure at the current
    thermostat minus energy at the current thermostat without it.
``normative``
    The home with the measure is kept inside the comfort band (18 to 26 °C when
    someone is at home and awake, with pre-conditioning): energy with the measure at
    the normative thermostat minus today's energy. It includes the energy that the
    household does not use today and the measure supplies (the comfort gap).
``like_for_like``
    The same comfort with and without the measure: energy with the measure at the
    normative thermostat minus energy without it at the normative thermostat. It
    separates the effect of the technology from the closing of the gap.

The measure ``dual_fuel`` is a heat pump added to the furnace of the home: each hour
is the one of the simulation with the heat pump when the outdoor temperature is at or
above ``config.DUAL_FUEL_SWITCHOVER_F`` and the one of the simulation without it
otherwise (``utah_ejpi.heat_pump.dual_fuel_series``).

The measure ``own_equipment`` (the baseline home at the normative thermostat minus
today) is the cost of closing the gap with the equipment that the dwelling has. The
bill is that of the tariffs of the validation year (2018, electricity net of the panels
that some dwellings already have) and, for the expected year, that of the tariffs of
``config.TARIFF_DATE``. The energy of fuels other than electricity, natural gas,
propane and fuel oil (wood) is not changed. Writes
``data/processed/scenario_savings_<state>.parquet``: per tract, dwelling and year,
the bill today and with the measure, the saving and the annual change of energy by
fuel.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import cooling_access as ca
from utah_ejpi import end_use_monthly as eum
from utah_ejpi import energy_cost as ec
from utah_ejpi import heat_pump as hp
from utah_ejpi import household_cost as hc

STATE = config.STATE.lower()
KEYS = ["GEOID", "building_id"]
BASELINE_YEAR = 2018
EXPECTED_YEAR = config.EXPECTED_YEAR
MODELS = config.INTERIM / f"scenario_models_{STATE}"
PROCESSED = config.ROOT / "data" / "processed"
MEASURES = {
    "envelope": "envelope",
    "heat_pump": "heat_pump",
    "dual_fuel": "dual_fuel",
    "combined": "combined",
    "own_equipment": "base",
}
VARIANTS = ("current", "normative", "like_for_like")
FUELS = {
    "fac_electricity": "electricity",
    "fac_natural_gas": "natural_gas",
    "fac_propane": "propane",
    "fac_fuel_oil": "fuel_oil",
}
#: Hours of each calendar month of a year of 8,760 hours (2018).
HOURS_OF_MONTH = np.array([744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744])
MONTH_OF_HOUR = np.repeat(np.arange(1, 13), HOURS_OF_MONTH)


def _costs():
    return importlib.import_module("12_energy_cost")


def _series(building: int, version: str) -> pd.DataFrame | None:
    if version == "dual_fuel":
        base, heat_pump = _series(building, "base"), _series(building, "heat_pump")
        if base is None or heat_pump is None:
            return None
        return hp.dual_fuel_series(
            base, heat_pump, (config.DUAL_FUEL_SWITCHOVER_F - 32.0) / 1.8
        )
    path = MODELS / f"bldg{building:07d}" / f"series_{version}.parquet"
    return pd.read_parquet(path) if path.exists() else None


KBTU_PER_KWH = 3.412141633
HEAT_METERS = {
    "e_heat": "electricity",
    "g_heat": "natural_gas",
    "p_heat": "propane",
    "o_heat": "fuel_oil",
}


def _by_month(values) -> np.ndarray:
    return np.bincount(MONTH_OF_HOUR - 1, weights=np.asarray(values, float))


def monthly_energy(
    series: pd.DataFrame, mode: str, ac_seer: float | None = None
) -> dict[str, pd.DataFrame]:
    """Energy of a home by calendar month (kWh), one mode.

    ``total``: the whole home by fuel. ``heat``: the heating meters by fuel plus the
    fans (electricity). ``cool``: the cooling electricity. With ``ac_seer`` the
    electricity of an air conditioner that delivers the useful cooling of the series
    (the home has no cooling system and the ideal system of the simulation uses no
    metered electricity) is added to the total electricity.
    """
    total = pd.DataFrame(
        {fuel: _by_month(series[f"{column}_{mode}"]) for column, fuel in FUELS.items()},
        index=np.arange(1, 13),
    )
    heat = pd.DataFrame(
        {
            fuel: _by_month(series[f"{column}_{mode}"]) / KBTU_PER_KWH
            for column, fuel in HEAT_METERS.items()
        },
        index=np.arange(1, 13),
    )
    if ac_seer is not None:
        total["electricity"] += _by_month(
            ca.ac_electricity_kwh(series[f"cool_{mode}"].to_numpy(), ac_seer)
        )
    heat["electricity"] += _by_month(series[f"e_fans_{mode}"]) / KBTU_PER_KWH
    cool = pd.DataFrame(
        {"electricity": _by_month(series[f"e_cool_{mode}"]) / KBTU_PER_KWH},
        index=np.arange(1, 13),
    )
    return {"total": total, "heat": heat, "cool": cool}


def monthly_change(
    building: int,
    measure: str,
    variant: str,
    ac_seer: float | None = None,
    no_cooling: bool = False,
):
    """Monthly change of a dwelling with a measure, by kind (total, heat, cool).

    In the normative thermostat a dwelling without cooling system gets, where the
    version has no cooling equipment (the base and the envelope), an air conditioner of
    efficiency ``ac_seer`` (see :func:`monthly_energy`).
    """
    with_measure = _series(building, MEASURES[measure])
    base = _series(building, "base")
    if with_measure is None or base is None:
        return None
    modes = {
        "current": ("cur", "cur"),
        "normative": ("norm", "cur"),
        "like_for_like": ("norm", "norm"),
    }[variant]
    seer_after = (
        ac_seer
        if no_cooling
        and modes[0] == "norm"
        and MEASURES[measure] in ("base", "envelope")
        else None
    )
    seer_before = ac_seer if no_cooling and modes[1] == "norm" else None
    after = monthly_energy(with_measure, modes[0], seer_after)
    before = monthly_energy(base, modes[1], seer_before)
    return {kind: after[kind] - before[kind] for kind in after}


def climate_ratios(grouped: pd.DataFrame) -> pd.DataFrame:
    """Return the ratio of the energy of each tract and dwelling to the simulated one.

    The energy of today of a dwelling in a tract carries the correction by the climate
    of the tract; the change of energy of a measure comes from the simulation with
    the weather of the county, so it is multiplied by this ratio (heating changes by
    the ratio of heating, cooling changes by the ratio of cooling), limited to 0.25 to
    4. A dwelling that heats with wood, or with no simulated heating, keeps the ratio 1.
    """
    heat_columns = [
        c for c in grouped.columns if c.startswith("heating_") and c.endswith("_kwh")
    ]
    keys = ["GEOID", "building_id"]
    pipe = grouped.groupby(keys)[heat_columns].sum()
    out = pd.DataFrame(
        {
            "pipe_heat": pipe.sum(axis=1),
            "wood": pipe.get("heating_wood_kwh", pd.Series(0.0, index=pipe.index)),
            "pipe_cool": grouped.groupby(keys)["cooling_electricity_kwh"].sum(),
        }
    ).reset_index()
    sim_heat, sim_cool = {}, {}
    for b in out["building_id"].unique():
        base = _series(int(b), "base")
        if base is None:
            continue
        sim_heat[b] = (
            base[[f"{c}_cur" for c in HEAT_METERS]].to_numpy().sum() / KBTU_PER_KWH
        )
        sim_cool[b] = base["e_cool_cur"].sum() / KBTU_PER_KWH
    out["sim_heat"] = out["building_id"].map(sim_heat)
    out["sim_cool"] = out["building_id"].map(sim_cool)

    def ratio(pipe_value, sim_value, ok):
        r = (pipe_value / sim_value.where(sim_value > 100)).clip(0.25, 4.0)
        return r.where(ok).fillna(1.0)

    not_wood = out["wood"] <= 0.5 * out["pipe_heat"]
    out["r_heat"] = ratio(out["pipe_heat"], out["sim_heat"], not_wood)
    out["r_cool"] = ratio(out["pipe_cool"], out["sim_cool"], out["pipe_cool"] > 100)
    return out[["GEOID", "building_id", "r_heat", "r_cool"]]


def change_table(
    buildings,
    measure: str,
    variant: str,
    ratios,
    year_ratio=None,
    ac_seer: float | None = None,
    no_cooling=frozenset(),
):
    """Monthly changes by tract and dwelling for the dwellings with the measure."""
    parts = []
    for b in buildings:
        found = monthly_change(int(b), measure, variant, ac_seer, int(b) in no_cooling)
        if found is None:
            continue
        frame = pd.DataFrame(index=found["total"].index)
        for fuel in FUELS.values():
            frame[f"total_{fuel}"] = found["total"][fuel]
            frame[f"heat_{fuel}"] = found["heat"][fuel]
        frame["cool_electricity"] = found["cool"]["electricity"]
        frame = frame.rename_axis("month").reset_index()
        frame.insert(0, "building_id", int(b))
        parts.append(frame)
    if not parts:
        return pd.DataFrame()
    per_building = pd.concat(parts, ignore_index=True)
    table = ratios.merge(per_building, on="building_id")
    scale = (
        table["building_id"].map(year_ratio).fillna(1.0).to_numpy()
        if year_ratio is not None
        else 1.0
    )
    for fuel in FUELS.values():
        change = (
            table[f"total_{fuel}"] + (table["r_heat"] - 1.0) * table[f"heat_{fuel}"]
        )
        if fuel == "electricity":
            change = change + (table["r_cool"] - 1.0) * table["cool_electricity"]
        table[fuel] = change.to_numpy() * scale
    return table[["GEOID", "building_id", "month", *FUELS.values()]]


def _arguments(year: int) -> dict:
    """Arguments of the bills of the baseline year (2018) or of the expected year."""
    costs = _costs()
    mode = costs.MODES["validation" if year == BASELINE_YEAR else "current"]
    gas = ec.read_assignment_table(config.INTERIM / f"tract_assignment_gas_{STATE}.csv")
    electricity = ec.read_assignment_table(
        config.INTERIM / f"tract_assignment_{mode['assignment']}_{STATE}.csv"
    )
    return dict(
        assignment=pd.concat([electricity, gas], ignore_index=True),
        tariff=costs._tariffs(),
        taxes=ec.read_tax_table(costs.REF / "tax_components.csv"),
        tract_households=costs._tract_households(),
        customer_class=costs._customer_class(),
        year=mode.get("year"),
        tariff_date=mode.get("tariff_date"),
        fuel_prices=costs._fuel_prices(),
    )


def _bills(grouped: pd.DataFrame, arguments: dict) -> pd.DataFrame:
    """Annual bill of every dwelling in every tract (all energy types added)."""
    reduced = hc.reduce_bills(
        grouped,
        {"dwellings": hc.annual_dwelling_costs},
        config.BILL_TRACTS_PER_BLOCK,
        config.BILL_WORKERS,
        **arguments,
    )["dwellings"]
    return (
        reduced.groupby(["GEOID", "building_id"])
        .agg(total=("total", "sum"), weight=("weight", "max"))
        .reset_index()
    )


def _expected_ratio(grouped_now: pd.DataFrame, grouped_before: pd.DataFrame):
    """Return the final energy of heating of the expected year over that of 2018."""
    comfort = importlib.import_module("15_comfort_indicators")
    columns = list(comfort.FUEL_OF_COLUMN)

    def heating(grouped):
        first = grouped.drop_duplicates("building_id")[["GEOID", "building_id"]]
        grouped = grouped.merge(first, on=["GEOID", "building_id"])
        return grouped.groupby("building_id")[columns].sum().sum(axis=1)

    now, before = heating(grouped_now), heating(grouped_before)
    return (now / before.where(before > 0)).fillna(1.0)


def section_a_savings(
    buildings=None, years=(BASELINE_YEAR, EXPECTED_YEAR), output=None, measures=None
):
    """Bill today and with each measure and variant for the dwellings simulated.

    The change of the energy in the expected year is the one of 2018 times the ratio
    between the final energy of heating of the dwelling in the expected year and in
    2018 (the same declared approximation as for the envelope alone; the simulation is
    not repeated with the weather of the expected year).

    With ``measures`` (a tuple of names of ``MEASURES``) only those measures are
    computed and their rows replace the ones of the table already written, so a new
    measure can be added without repeating the others.
    """
    dwellings = pd.read_csv(MODELS / "dwellings.csv")
    if buildings is not None:
        dwellings = dwellings[dwellings["bldg_id"].isin(buildings)]
    ids = set(dwellings["bldg_id"])
    no_cooling = set(dwellings.loc[dwellings["no_cooling"], "bldg_id"])
    paths = {
        BASELINE_YEAR: _costs().MONTHLY,
        EXPECTED_YEAR: PROCESSED / f"end_use_monthly_expected_{STATE}.parquet",
    }
    grouped = {}
    for year in years:
        monthly = pd.read_parquet(paths[year])
        monthly = monthly[monthly["building_id"].isin(ids)]
        grouped[year] = eum.group_monthly(monthly, include_solar=year == BASELINE_YEAR)
    ratio = None
    if EXPECTED_YEAR in years:
        base = eum.group_monthly(
            pd.read_parquet(paths[BASELINE_YEAR]).query("building_id in @ids"),
            include_solar=False,
        )
        ratio = _expected_ratio(
            eum.group_monthly(
                pd.read_parquet(paths[EXPECTED_YEAR]).query("building_id in @ids"),
                include_solar=False,
            ),
            base,
        )
    ratios = climate_ratios(
        eum.group_monthly(
            pd.read_parquet(paths[BASELINE_YEAR]).query("building_id in @ids"),
            include_solar=False,
        )
    )
    rows = []
    for year in years:
        arguments = _arguments(year)
        today = _bills(grouped[year], arguments).rename(columns={"total": "bill_today"})
        for measure in measures or MEASURES:
            for variant in VARIANTS:
                if measure == "own_equipment" and variant != "normative":
                    continue
                change = change_table(
                    sorted(ids),
                    measure,
                    variant,
                    ratios,
                    None if year == BASELINE_YEAR else ratio,
                    config.AC_SEER[year],
                    no_cooling,
                )
                if change.empty:
                    continue
                have = set(change["building_id"])
                part = grouped[year][grouped[year]["building_id"].isin(have)]
                after = _bills(hc.add_monthly_change(part, change), arguments)
                out = today.merge(
                    after.rename(columns={"total": "bill_after"})[
                        ["GEOID", "building_id", "bill_after"]
                    ],
                    on=["GEOID", "building_id"],
                )
                annual = change.groupby(KEYS)[list(FUELS.values())].sum()
                annual.columns = [f"d_{c}_kwh" for c in annual.columns]
                out = out.merge(annual.reset_index(), on=KEYS)
                out["saving"] = out["bill_today"] - out["bill_after"]
                out["measure"], out["variant"], out["year"] = measure, variant, year
                rows.append(out)
                logging.info(
                    "%d %s %s: %d rows, mean saving %.1f",
                    year,
                    measure,
                    variant,
                    len(out),
                    np.average(out["saving"], weights=out["weight"]),
                )
    table = pd.concat(rows, ignore_index=True)
    table["climate_scaled"] = True
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = output or PROCESSED / f"scenario_savings_{STATE}.parquet"
    if measures and path.exists():
        kept = pd.read_parquet(path)
        kept = kept[~kept["measure"].isin(measures)]
        table = pd.concat([kept, table], ignore_index=True)
    table.to_parquet(path, index=False)
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.RUN_SCENARIO_SAVINGS:
        section_a_savings(config.SCENARIO_SAVINGS_BUILDINGS)
