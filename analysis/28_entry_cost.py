"""Entry cost of heat pumps and the envelope package of every modeled dwelling.

Run from the project root: ``python analysis/28_entry_cost.py``. It needs the annual
results of ResStock (``config.RESSTOCK_UPGRADES`` includes 0, 4 and 16) and the
calibrated incomes and dwelling weights of ``14_energy_burden.py`` and
``16_scenarios.py``. It takes about a minute and writes in ``data/processed`` and
``data/results/tables``.

Section A. Gross cost of the heat pump (upgrade 4 of ResStock: size of the unit in
tons, replacing the heating system of the dwelling), of the same heat pump added to a
ducted gas or propane furnace that the household keeps (``dual_fuel``), of the envelope
package
(upgrade 16: attic floor insulation, air sealing, duct sealing and insulation and wall
insulation, with the area that each measure treats) and of the central air conditioner
that the dwellings without cooling need to reach the normative comfort (size from the
floor area, ``53_ac_size_rule.py``), in the prices of 2018, 2023 and 2026, at the low,
central and high levels, the credits of each year, the rebates of the electric and gas
companies of each group of utilities (``GROUPS``; the table keeps the columns of Rocky
Mountain Power under their name and the other groups with the suffix ``_<group>``) and
the net entry cost. Writes ``entry_cost_dwelling_<state>.parquet``.

Section B. Net entry cost over the yearly income, by decile of income, in 2018 with
the incomes of the baseline and in 2023 and 2026 with the incomes of the expected year
(moved to the dollars of 2023 with the consumer price index), with and without the
aids (credits, credits limited by the tax of the household, and the program of free
weatherization for the envelope of households with an income up to 200 percent of the
poverty line). The credits are not refundable: the credit that a dwelling uses is the
smaller of the credit and the federal tax of the real households of similar income and
size (``30_household_tax.py``, which must run before). Writes
``entry_burden_by_decile_<state>.csv``.

Panels are not here: their size depends on the module of each year and is part of the
single recomputation of the photovoltaic chain.
"""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_tax as ht
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
INTERIM = config.INTERIM
RESSTOCK = (
    config.RAW / "resstock" / "2025_amy2018_release_1" / f"metadata_annual_{STATE}"
)
YEARS = (2018, 2023, 2026)
LEVELS = ("low", "central", "high")
KEYS = ["GEOID", "building_id"]
WALL_TARGET_R = 13.0
# Highest existing R-value of the attic and of the wall that the program of the electric
# company accepts, by year: 2018 trade ally manual (attic up to R-20, wall up to R-10);
# program pages read in 2026 (attic up to R-19, wall without insulation). The 2023 rule
# is the one of 2026 (no document of 2023 with the requirements).
ATTIC_MAX_EXISTING_R = {2018: 20.0, 2023: 19.0, 2026: 19.0}
WALL_MAX_EXISTING_R = {2018: 10.0, 2023: 0.0, 2026: 0.0}
# Utah program of the electric company: manufactured homes do not qualify for the heat
# pump replacement and conversion with ducts in 2018 (heat pump application, first two
# columns of the line "Manufactured homes do not qualify") and for any measure of the
# program pages of 2026 (and of 2023 as an estimate).
MOBILE_EXCLUDED_2018 = ("heat_pump_conversion_ducted", "heat_pump_upgrade")
# Programs of the electric company that reach the households, by group of utility
# (column ``rebate_group`` of ``electric_territories.csv``): Rocky Mountain Power; the
# partners of the municipal program UAMPS; the utilities with a program of their own
# that was read (Provo, Logan, Garkane, St. George); and the other utilities, whose
# programs are either for new construction only (Dixie Power), not a rebate of the
# equipment (Moon Lake) or not found (Flowell and the others). The gas company pays
# every dwelling heated with gas.
ELECTRIC_PROVIDERS = {
    "rmp": ("rocky_mountain_power",),
    "uamps": ("uamps",),
    "provo": ("provo_city_power",),
    "logan": ("logan_city_light_power",),
    "garkane": ("garkane_energy",),
    "stgeorge": ("uamps", "st_george_energy_services"),
    "other": (),
}
GROUPS = {g: (*p, "gas_company") for g, p in ELECTRIC_PROVIDERS.items()}
OTHER_GROUPS = tuple(g for g in GROUPS if g != "rmp")
# Columns that depend on the group; the table keeps the ones of Rocky Mountain Power
# under their name and the others with the suffix ``_<group>``.
MIXED = ("credits", "net_credits", "rebates", "net_all")
# Dwellings that can keep their furnace and add a heat pump: ducted gas or propane.
DUAL_FUEL_ORIGINS = ("natural_gas_furnace", "propane_furnace")
THRESHOLDS = (0.10, 0.25, 0.50)
POVERTY_MULTIPLE = 2.0

AREA = "out.params.floor_area_attic..ft2"
ATTIC_DELTA = "out.params.floor_area_attic_insulation_increase..ft2_delta_r_value"
AIR_DELTA = "out.params.floor_area_conditioned_infiltration_reduction..ft2_delta_ach50"
DUCT_AREA = "out.params.duct_unconditioned_surface_area..ft2"
WALL_AREA = "out.params.wall_area_above_grade_exterior..ft2"
COOLING_SIZE = "out.params.size_cooling_system_primary..kbtu_per_hr"
HEATING_SIZE = "out.params.size_heating_system_primary..kbtu_per_hr"


def _read(upgrade: int, columns: list[str]) -> pd.DataFrame:
    path = RESSTOCK / f"{config.STATE}_upgrade{upgrade}.parquet"
    return pd.read_parquet(path, columns=["bldg_id", *columns]).set_index("bldg_id")


def _existing_wall_r(label: pd.Series) -> pd.Series:
    """R-value of the wall insulation of ResStock (``Wood Stud, R-11``; 0 if none)."""
    found = label.str.extract(r"R-(\d+)", flags=re.I)[0].astype(float)
    return found.fillna(0.0)


def _duct_r(label: pd.Series) -> pd.Series:
    """R-value of the duct insulation of ResStock (``..., R-8``; 0 if uninsulated)."""
    found = label.astype(str).str.extract(r"R-(\d+)", flags=re.I)[0].astype(float)
    return found.fillna(0.0)


def _quantities() -> pd.DataFrame:
    """Size of the heat pump and area of each measure, by dwelling of ResStock."""
    base = _read(
        0,
        [
            "in.sqft..ft2",
            "in.infiltration",
            "in.hvac_heating_type_and_fuel",
            "in.hvac_cooling_type",
            "in.insulation_ceiling",
            "in.occupants",
            "in.geometry_building_type_acs",
        ],
    )
    heat_pump = _read(4, [COOLING_SIZE, HEATING_SIZE, "applicability"])
    package = _read(
        16,
        [
            AREA,
            ATTIC_DELTA,
            AIR_DELTA,
            DUCT_AREA,
            WALL_AREA,
            "in.insulation_wall",
            "in.duct_leakage_and_insulation",
            "upgrade.duct_leakage_and_insulation",
            "applicability",
        ],
    )
    out = pd.DataFrame(index=base.index)
    out["floor_sqft"] = base["in.sqft..ft2"].astype(float)
    out["occupants"] = pd.to_numeric(
        base["in.occupants"].astype(str).str.replace("+", "", regex=False),
        errors="coerce",
    )
    out["mobile"] = (base["in.geometry_building_type_acs"] == "Mobile Home").to_numpy()
    out["origin"] = ic.heat_pump_origin(base["in.hvac_heating_type_and_fuel"])
    out["heating"] = np.select(
        [
            out["origin"].isin(
                ["electric_furnace", "electric_unit_heater", "heat_pump"]
            ),
            out["origin"].isin(["natural_gas_furnace", "natural_gas_boiler"]),
        ],
        ["electric", "gas"],
        default="other",
    )
    out["cooling"] = np.where(
        base["in.hvac_cooling_type"].isin(
            ["Central AC", "Ducted Heat Pump", "Non-Ducted Heat Pump"]
        ),
        "electric",
        "none",
    )
    out["ceiling_r"] = _existing_wall_r(base["in.insulation_ceiling"])
    size = heat_pump[COOLING_SIZE].where(
        heat_pump[COOLING_SIZE] > 0.0, heat_pump[HEATING_SIZE]
    )
    out["tons"] = size / 12.0
    out["heat_pump_applies"] = heat_pump["applicability"].astype(bool)
    attic = package[AREA].astype(float)
    out["attic_sqft"] = attic
    out["attic_delta_r"] = np.where(
        attic > 0.0, package[ATTIC_DELTA] / attic.where(attic > 0.0), 0.0
    )
    baseline_ach = pd.to_numeric(
        base["in.infiltration"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )
    delta_ach = package[AIR_DELTA] / out["floor_sqft"]
    reduction = (delta_ach / baseline_ach.where(baseline_ach > 0.0)).clip(0.0, 1.0)
    out["air_sqft"] = np.where(reduction > 0.0, out["floor_sqft"], 0.0)
    out["air_reduction"] = reduction.fillna(0.0)
    out["duct_sqft"] = package[DUCT_AREA].astype(float)
    duct_now = _duct_r(package["in.duct_leakage_and_insulation"])
    duct_new = _duct_r(package["upgrade.duct_leakage_and_insulation"])
    insulated = duct_new > duct_now
    out["duct_insulation_sqft"] = np.where(insulated, out["duct_sqft"], 0.0)
    out["duct_insulation_r"] = np.where(insulated, duct_new, 0.0)
    wall_gap = (WALL_TARGET_R - _existing_wall_r(package["in.insulation_wall"])).clip(
        lower=0.0
    )
    out["wall_sqft"] = np.where(wall_gap > 0.0, package[WALL_AREA], 0.0)
    out["wall_delta_r"] = wall_gap
    out["wall_r_existing"] = _existing_wall_r(package["in.insulation_wall"])
    out["envelope_applies"] = package["applicability"].astype(bool)
    return out


def _mobile_excluded(year: int, measure: str) -> bool:
    """Whether the program of the electric company excludes manufactured homes."""
    return measure in MOBILE_EXCLUDED_2018 if year == 2018 else True


def heat_pump_entry(
    q: pd.DataFrame,
    tons: pd.Series,
    year: int,
    level: str,
    costs: pd.DataFrame,
    indices: pd.DataFrame,
    rebates: pd.DataFrame,
    exclude_mobile: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Gross cost and utility rebate of the heat pump of each dwelling.

    ``tons`` is the size of the unit; the package of ResStock gives the size for the
    dwelling as it is, and the combined package with the envelope uses a smaller one.
    ``rebates`` holds the rows of the programs that reach the dwellings (see
    ``GROUPS``); with ``exclude_mobile`` the manufactured homes are left out of the
    measures that the program of Rocky Mountain Power excludes them from.
    """
    origin = q["origin"].fillna("natural_gas_furnace")
    hp = np.zeros(len(q))
    for key in origin.unique():
        mask = (origin == key).to_numpy()
        hp[mask] = ic.heat_pump_gross_cost(
            tons.loc[mask].to_numpy(),
            year,
            costs,
            indices,
            origin=key,
            level=level,
        )
    hp = np.where(q["heat_pump_applies"] & tons.notna(), hp, np.nan)
    heat, cool = q["heating"].to_numpy(), q["cooling"].to_numpy()
    ones = np.ones(len(q))
    measure = np.select(
        [
            q["origin"] == "electric_furnace",
            q["origin"] == "electric_unit_heater",
            q["origin"] == "heat_pump",
        ],
        [
            "heat_pump_conversion_ducted",
            "heat_pump_conversion_ductless",
            "heat_pump_upgrade",
        ],
        default="heat_pump_conversion_other",
    )
    hp_rebate = np.zeros(len(q))
    for key in np.unique(measure):
        mask = measure == key
        if exclude_mobile and _mobile_excluded(year, str(key)):
            mask = mask & ~q["mobile"].to_numpy()
        hp_rebate[mask] = ic.utility_rebate_amounts(
            rebates,
            year,
            str(key),
            ones[mask],
            heat[mask],
            cool[mask],
            np.nan_to_num(hp[mask]),
            tons=_paid_tons(tons, costs).to_numpy()[mask],
        )
    return hp, hp_rebate


def _paid_tons(tons: pd.Series, costs: pd.DataFrame) -> pd.Series:
    """Size of the unit inside the range of sizes that the cost database prices."""
    return tons.clip(
        ic.cost_value(costs, "ashp_size_min_tons"),
        ic.cost_value(costs, "ashp_size_max_tons"),
    )


def dual_fuel_entry(
    q: pd.DataFrame,
    tons: pd.Series,
    year: int,
    level: str,
    costs: pd.DataFrame,
    indices: pd.DataFrame,
    rebates: pd.DataFrame,
    exclude_mobile: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Gross cost and rebates of a heat pump added to a gas or propane furnace.

    The household keeps its furnace as the backup of the cold hours and adds the ducted
    heat pump of the package of ResStock; the cost is the one of that heat pump (the
    furnace is not replaced, and the cost of the controls and of the connection to the
    ducts is taken to be the one of the heat pump that replaces the furnace, which is an
    upper bound). Only dwellings with a ducted gas or propane furnace qualify (NaN for
    the others). The rebates are the ones of the measure ``heat_pump_dual_fuel`` of
    the companies of the group, at the lowest amount published when the amount that
    applies is not certain.
    """
    origin = q["origin"].fillna("natural_gas_furnace")
    eligible = origin.isin(DUAL_FUEL_ORIGINS).to_numpy()
    hp = np.full(len(q), np.nan)
    for key in DUAL_FUEL_ORIGINS:
        mask = (origin == key).to_numpy()
        if mask.any():
            hp[mask] = ic.heat_pump_gross_cost(
                tons.loc[mask].to_numpy(), year, costs, indices, origin=key, level=level
            )
    hp = np.where(eligible & q["heat_pump_applies"] & tons.notna(), hp, np.nan)
    fuel = np.where(origin == "natural_gas_furnace", "gas", "propane")
    out_mobile = q["mobile"].to_numpy() & (
        exclude_mobile and _mobile_excluded(year, "heat_pump_dual_fuel")
    )
    use = eligible & ~out_mobile
    quantity = np.where(use, 1.0, 0.0)
    rebate = ic.utility_rebate_amounts(
        rebates,
        year,
        "heat_pump_dual_fuel",
        quantity,
        fuel,
        q["cooling"].to_numpy(),
        np.nan_to_num(hp),
        tons=_paid_tons(tons, costs).to_numpy(),
    )
    return hp, rebate


def _air_conditioner_cost(
    q: pd.DataFrame, year: int, level: str, costs: pd.DataFrame, indices: pd.DataFrame
) -> np.ndarray:
    """Gross cost of the central air conditioner of the dwellings without cooling.

    The size follows the floor area (``53_ac_size_rule.py``) and the efficiency is the
    federal minimum of the year (``config.AC_SEER``). Dwellings that already have
    cooling have no cost (NaN).
    """
    no_cooling = pd.read_csv(
        config.INTERIM / f"scenario_models_{STATE}" / "dwellings.csv"
    ).set_index("bldg_id")["no_cooling"]
    flag = q.index.to_series().map(no_cooling).fillna(False).astype(bool).to_numpy()
    tons = ic.central_ac_tons(q["floor_sqft"].to_numpy(), costs)
    cost = ic.central_ac_gross_cost(
        tons, config.AC_SEER[year], year, costs, indices, level
    )
    return np.where(flag, cost, np.nan)


def _envelope_rebates(
    q: pd.DataFrame,
    env: pd.DataFrame,
    year: int,
    rebates: pd.DataFrame,
    electric_providers: tuple[str, ...] = ("rocky_mountain_power",),
) -> dict[str, np.ndarray]:
    """Rebates of the electric and gas companies of each item of the envelope.

    The program of the electric company excludes manufactured homes in 2023 and 2026
    (program pages of 2026) and requires, by year, a highest existing R-value of the
    attic and of the wall. Duct sealing is paid for every dwelling with ducts in
    unconditioned space; the duct insulation adds the difference between the amount of
    duct sealing and insulation and the one of duct sealing alone.
    ``electric_providers`` are the programs of the electric company that reach the
    dwelling (empty when there is none); the gas company pays every dwelling heated
    with gas.

    Returns
    -------
    dict
        Rebate in dollars by item: ``attic``, ``wall``, ``air``, ``duct_sealing`` and
        ``duct_insulation``.
    """
    heat, cool = q["heating"].to_numpy(), q["cooling"].to_numpy()
    exclude = year != 2018 and "rocky_mountain_power" in electric_providers
    mobile = q["mobile"].to_numpy() if exclude else np.zeros(len(q), bool)
    attic_ok = (q["ceiling_r"] <= ATTIC_MAX_EXISTING_R[year]).to_numpy()
    wall_ok = (q["wall_r_existing"] <= WALL_MAX_EXISTING_R[year]).to_numpy()
    items = {
        "attic": ("attic", np.where(attic_ok, q["attic_sqft"], 0.0), env["attic"]),
        "wall": ("wall", np.where(wall_ok, q["wall_sqft"], 0.0), env["wall"]),
        "air": ("air_sealing", q["air_sqft"].to_numpy(), env["air"]),
        "duct_sealing": (
            "duct_sealing",
            (q["duct_sqft"] > 0.0).astype(float).to_numpy(),
            env["duct"],
        ),
        "duct_insulation": (
            "duct_insulation_addition",
            (q["duct_insulation_sqft"] > 0.0).astype(float).to_numpy(),
            env["duct_insulation"],
        ),
    }
    out = {}
    for name, (measure, quantity, cost) in items.items():
        cost = cost.to_numpy()
        electric = ic.utility_rebate_amounts(
            rebates,
            year,
            measure,
            np.where(mobile, 0.0, quantity),
            heat,
            cool,
            cost,
            providers=electric_providers,
        )
        gas = ic.utility_rebate_amounts(
            rebates,
            year,
            measure,
            quantity,
            heat,
            cool,
            cost,
            providers=("gas_company",),
        )
        out[name] = np.minimum(electric + gas, np.nan_to_num(cost))
    return out


def section_a_gross_and_net() -> pd.DataFrame:
    """Gross and net entry cost of the heat pump and the envelope, by dwelling."""
    costs = ic.read_package_table("investment_costs")
    indices = ic.read_package_table("price_indices")
    rules = ic.read_package_table("policy_rules")
    rebates = ic.read_package_table("utility_rebates")
    q = _quantities()
    rows = []
    for year in YEARS:
        for level in LEVELS:
            env = ic.envelope_gross_cost(
                {
                    "attic": q["attic_sqft"].to_numpy(),
                    "wall": q["wall_sqft"].to_numpy(),
                    "air": q["air_sqft"].to_numpy(),
                    "duct": q["duct_sqft"].to_numpy(),
                    "duct_insulation": q["duct_insulation_sqft"].to_numpy(),
                },
                year,
                costs,
                indices,
                level=level,
                duct_insulation_r=q["duct_insulation_r"].to_numpy(),
                attic_r=q["attic_delta_r"].to_numpy(),
                wall_r=q["wall_delta_r"].to_numpy(),
                air_reduction=q["air_reduction"].to_numpy(),
            )
            env_total = env["total"].to_numpy()
            env_eligible = np.where(
                q["envelope_applies"],
                env[["attic", "wall", "air", "duct_insulation"]].sum(axis=1),
                np.nan,
            )
            env_total = np.where(q["envelope_applies"], env_total, np.nan)
            ac = _air_conditioner_cost(q, year, level, costs, indices)
            for group, providers in GROUPS.items():
                group_rebates = rebates[rebates["provider"].isin(providers)]
                hp, hp_rebate = heat_pump_entry(
                    q,
                    q["tons"],
                    year,
                    level,
                    costs,
                    indices,
                    group_rebates,
                    exclude_mobile=group == "rmp",
                )
                dual, dual_rebate = dual_fuel_entry(
                    q,
                    q["tons"],
                    year,
                    level,
                    costs,
                    indices,
                    group_rebates,
                    exclude_mobile=group == "rmp",
                )
                ac_rebate = ic.utility_rebate_amounts(
                    group_rebates,
                    year,
                    "central_ac",
                    np.where(np.isnan(ac), 0.0, 1.0),
                    q["heating"].to_numpy(),
                    q["cooling"].to_numpy(),
                    np.nan_to_num(ac),
                )
                parts = _envelope_rebates(
                    q, env, year, group_rebates, ELECTRIC_PROVIDERS[group]
                )
                envelope_rebate = sum(parts.values())
                credit_basis = np.maximum(
                    np.nan_to_num(env_eligible) * config.CREDIT_MATERIAL_SHARE
                    - (
                        parts["attic"]
                        + parts["wall"]
                        + parts["air"]
                        + parts["duct_insulation"]
                    ),
                    0.0,
                )
                for technology, gross, rebate in (
                    ("heat_pump", hp, hp_rebate),
                    ("dual_fuel", dual, dual_rebate),
                    ("envelope", env_total, envelope_rebate),
                    ("air_conditioner", ac, ac_rebate),
                ):
                    eligible = None
                    if technology == "envelope":
                        eligible = credit_basis
                    elif technology in ("heat_pump", "dual_fuel"):
                        eligible = np.maximum(np.nan_to_num(gross) - rebate, 0.0)
                    credit = ic.credit_amounts(
                        np.nan_to_num(gross),
                        year,
                        "heat_pump" if technology == "dual_fuel" else technology,
                        rules,
                        eligible,
                    )
                    net = ic.net_entry_cost(np.nan_to_num(gross), credit)
                    net_all = ic.net_entry_cost(
                        np.nan_to_num(gross), [credit.sum(axis=1).to_numpy(), rebate]
                    )
                    rows.append(
                        pd.DataFrame(
                            {
                                "bldg_id": q.index,
                                "year": year,
                                "level": level,
                                "technology": technology,
                                "group": group,
                                "gross": gross,
                                "credits": credit.sum(axis=1).to_numpy(),
                                "net_credits": np.where(np.isnan(gross), np.nan, net),
                                "rebates": np.where(np.isnan(gross), np.nan, rebate),
                                "net_all": np.where(np.isnan(gross), np.nan, net_all),
                            }
                        )
                    )
    long = pd.concat(rows, ignore_index=True)
    keys = ["bldg_id", "year", "level", "technology"]
    table = long[long["group"] == "rmp"].drop(columns="group")
    for group in OTHER_GROUPS:
        part = long[long["group"] == group][[*keys, *MIXED]].rename(
            columns={c: f"{c}_{group}" for c in MIXED}
        )
        table = table.merge(part, on=keys, how="left")
    table = table.merge(
        q[["occupants", "origin", "tons", "floor_sqft"]],
        left_on="bldg_id",
        right_index=True,
    )
    table.to_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
    summary = (
        table[table["level"] == "central"]
        .groupby(["technology", "year"])[
            ["gross", "credits", "rebates", "net_credits", "net_all"]
        ]
        .median()
        .round(0)
    )
    logging.info("median costs by dwelling:\n%s", summary.to_string())
    return table


def _weights_and_incomes(expected: bool) -> pd.DataFrame:
    suffix = "_expected" if expected else ""
    label = "expected" if expected else "validation"
    incomes = pd.read_parquet(
        config.INTERIM / f"calibrated_incomes{suffix}_{STATE}.parquet"
    )
    weights = pd.read_parquet(config.INTERIM / f"dwelling_cost_{label}_{STATE}.parquet")
    weights = weights.groupby(KEYS)["weight"].max().reset_index()
    rows = incomes.merge(weights, on=KEYS, how="left")
    rows["weight"] = rows["weight"] * rows["fraction"]
    rows["income"] = rows["income"].where(rows["income"] > 1.0)
    return rows


def _poverty_line(occupants: pd.Series, year: int) -> pd.Series:
    """Poverty line of 2018 by size of household, brought to the year with prices."""
    lines = pd.read_csv(
        Path(ic.__file__).parent / "data" / "poverty_thresholds_us_2018.csv"
    ).set_index("size")["weighted_average_threshold"]
    size = occupants.clip(lower=1, upper=lines.index.max())
    base = size.map(lines)
    indices = ic.read_package_table("price_indices")
    return base * ic.index_ratio(indices, "cpi_u", 2018, year)


def rebate_group_shares() -> pd.DataFrame:
    """Share of the households of each tract in each group of electric utilities.

    Read from ``tract_rebate_groups_<state>.csv`` (section D of
    ``11_tariff_assignment.py``); one row per ``GEOID`` and one column per group.
    """
    path = INTERIM / f"tract_rebate_groups_{STATE}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found: run section D of 11_tariff_assignment.py"
        )
    long = pd.read_csv(path, dtype={"GEOID": str})
    wide = long.pivot(index="GEOID", columns="group", values="share").fillna(0.0)
    for group in GROUPS:
        if group not in wide:
            wide[group] = 0.0
    if config.REBATE_GROUP_OTHER == "rmp":
        wide["rmp"] = wide["rmp"] + wide["other"]
        wide["other"] = 0.0
    return wide


def section_b_burden(table: pd.DataFrame) -> None:
    """Entry cost over yearly income, by decile of income, with and without aids."""
    outputs = []
    indices = ic.read_package_table("price_indices")
    for year, expected in ((2018, False), (2023, True), (2026, True)):
        rows = _weights_and_incomes(expected)
        if year != (config.INCOME_PRICE_YEAR if expected else 2018):
            rows["income"] = rows["income"] * ic.index_ratio(
                indices, "cpi_u", config.INCOME_PRICE_YEAR, year
            )
        rows = rows.merge(
            table[(table["year"] == year)][
                [
                    "bldg_id",
                    "level",
                    "technology",
                    "gross",
                    "credits",
                    "rebates",
                    "net_credits",
                    "net_all",
                    "occupants",
                    *[f"{c}_{g}" for c in MIXED for g in OTHER_GROUPS],
                ]
            ],
            left_on="building_id",
            right_on="bldg_id",
        )
        rows = rows[rows["gross"].notna()]
        rows = ic.mix_by_group(rows, rebate_group_shares(), MIXED)
        pool = None
        if year in config.TAX_YEARS:
            pool = pd.read_parquet(INTERIM / f"household_tax_{year}_{STATE}.parquet")
        line = _poverty_line(rows["occupants"].fillna(2.0), year)
        weatherization = rows["income"] <= POVERTY_MULTIPLE * line
        for (technology, level), group in rows.groupby(["technology", "level"]):
            scenarios = {
                "no_aid": group["gross"],
                "credits": group["net_credits"],
                "credits_and_rebates": group["net_all"],
            }
            if pool is not None:
                usable = ht.usable_credit(
                    group["credits"].to_numpy(),
                    pool["federal_free"].to_numpy(),
                    pool["weight"].to_numpy(),
                    ht.match_households(
                        group["income"].to_numpy(),
                        group["occupants"].to_numpy(),
                        pool,
                        config.TAX_MATCH_NEIGHBORS,
                    ),
                )
                scenarios["credits_tax_limited"] = group["gross"] - usable
                scenarios["credits_tax_limited_and_rebates"] = (
                    group["gross"] - usable - group["rebates"].fillna(0.0)
                )
            if technology == "envelope":
                scenarios["credits_rebates_and_weatherization"] = group[
                    "net_all"
                ].where(~weatherization.loc[group.index], 0.0)
            for aid, cost in scenarios.items():
                out = ic.entry_burden_by_decile(
                    cost.to_numpy(),
                    group["income"].to_numpy(),
                    group["weight"].to_numpy(),
                    THRESHOLDS,
                )
                out.insert(0, "aid", aid)
                out.insert(0, "level", level)
                out.insert(0, "technology", technology)
                out.insert(0, "year", year)
                outputs.append(out)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(TABLES / f"entry_burden_by_decile_{STATE}.csv", index=False)
    pick = result[(result["level"] == "central") & (result["aid"] == "credits")]
    logging.info(
        "median share of the yearly income by decile (credits, central):\n%s",
        pick.pivot_table(
            index="decile", columns=["technology", "year"], values="median_share"
        )
        .round(3)
        .to_string(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = section_a_gross_and_net()
    section_b_burden(table[table["technology"] != "air_conditioner"])
