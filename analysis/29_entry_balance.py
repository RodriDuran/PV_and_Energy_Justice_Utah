"""Yearly balance of a heat pump and of the envelope: saving against payment.

Run from the project root: ``python analysis/29_entry_balance.py``. It needs the
outputs of ``28_entry_cost.py``, the dwelling costs of ``15_comfort_indicators.py`` and
``12_energy_cost.py``, and the calibrated incomes of ``14_energy_burden.py``. It takes
about a minute.

Section A. Heat pump, in 2018 with the baseline energy and tariffs and in 2026 with
the expected year (energy of the comfort standard). The saving is the spending of
today in heating and cooling minus the cost with a heat pump that replaces the
equipment (only the price of the energy, no maintenance). In 2026 the useful energy
of the standard and of the heat pump is scaled by the change of the final energy of
each end use of the dwelling between the two years.

Section B. Envelope package (attic, air sealing, duct sealing and wall insulation of
upgrade 16 of ResStock). The saving is the change of the annual energy of each fuel
that ResStock gives for the package, at the behavior of the dwelling today, times the
variable price of that fuel in its bill (so the tiers enter through the average
variable price). It is the saving of the bill; the comfort that a household that
today goes without heating gains is reported apart (``15_comfort_indicators.py``).

For each technology and year: the yearly payment of the net entry cost in real
financing cases, the balance (saving minus payment) by decile of income, the share of
households with a positive balance, and the saving at the realization rates observed
in the programs of weatherization (51 and 38 percent). Writes
``entry_balance_<state>.csv`` in ``data/results/tables``.
"""

import functools
import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
PROCESSED = config.ROOT / "data" / "processed"
TABLES = config.ROOT / "data" / "results" / "tables"
RESSTOCK = (
    config.RAW / "resstock" / "2025_amy2018_release_1" / f"metadata_annual_{STATE}"
)
YEARS = ((2018, False), (2026, True))
CASES = {
    "heat_pump": ("cash", "mortgage", "personal_loan"),
    "dual_fuel": ("cash", "mortgage", "personal_loan"),
    "envelope": ("cash", "mortgage", "personal_loan"),
}
#: Technologies whose financing and life are those of the heat pump.
HEAT_PUMP_LIKE = ("heat_pump", "dual_fuel")
REALIZATION = (1.0, 0.51, 0.38)
KEYS = ["GEOID", "building_id"]
FUELS = {
    "natural_gas": "out.natural_gas.total.energy_consumption..kwh",
    "propane": "out.propane.total.energy_consumption..kwh",
    "fuel_oil": "out.fuel_oil.total.energy_consumption..kwh",
    "electricity": "out.electricity.total.energy_consumption..kwh",
}


def _comfort():
    return importlib.import_module("15_comfort_indicators")


def exact_saving(measure: str, year: int, expected: bool) -> pd.DataFrame:
    """Return the saving of the bill of a measure with the exact tariffs, by fuel.

    The total is the saving of ``44_scenario_savings.py`` in the variant
    ``config.SAVING_VARIANT``. The fuel columns are the change of the energy of each
    fuel times its variable price; the difference with the exact total (the tariff
    tiers and fixed charges) goes to electricity, so the columns add up to the total
    and the price-rise cases of ``32_tract_labels.py`` keep working.
    """
    columns = [*KEYS, "saving", *[f"d_{f}_kwh" for f in FUELS]]
    table = pd.read_parquet(PROCESSED / f"scenario_savings_{STATE}.parquet")
    table = table[
        (table["measure"] == measure)
        & (table["variant"] == config.SAVING_VARIANT)
        & (table["year"] == year)
    ][columns]
    inputs = _comfort()._own_technology_inputs(expected)
    prices = [f"price_{f}" for f in FUELS if f"price_{f}" in inputs]
    inputs = inputs[[*KEYS, *prices]].drop_duplicates(KEYS)
    out = table.merge(inputs, on=KEYS, how="left")
    fallback = out["price_electricity"]
    for fuel in FUELS:
        price = out.get(f"price_{fuel}", pd.Series(np.nan, index=out.index))
        out[f"saving_{fuel}"] = -out[f"d_{fuel}_kwh"] * price.fillna(fallback)
    parts = [f"saving_{f}" for f in FUELS]
    out["saving_electricity"] += out["saving"] - out[parts].sum(axis=1)
    return out[[*KEYS, "saving", *parts]]


def _with_exact_saving(
    saving: pd.DataFrame, technology: str, expected: bool, year: int
) -> pd.DataFrame:
    """Replace the saving of a technology by the exact one, where it applies."""
    exact = exact_saving(technology, year, expected)
    keep = [c for c in saving.columns if c not in exact.columns or c in KEYS]
    return saving[keep].merge(exact, on=KEYS, how="inner")


def _savings_heat_pump(expected: bool) -> pd.DataFrame:
    d = _comfort().own_technology_dwellings(expected)
    d = d[
        [
            *KEYS,
            "weight",
            "current_hvac",
            "hvac_standard_hp",
            "main_heating_fuel",
            "current_heating_cost",
            "current_cooling_cost",
            "heat_pump_cost",
        ]
    ].copy()
    d["saving"] = d["current_hvac"] - d["hvac_standard_hp"]
    return d[
        [
            *KEYS,
            "weight",
            "saving",
            "main_heating_fuel",
            "current_heating_cost",
            "current_cooling_cost",
            "heat_pump_cost",
        ]
    ]


def _savings_envelope(expected: bool) -> pd.DataFrame:
    comfort = _comfort()
    inputs = comfort._own_technology_inputs(expected)
    base = pd.read_parquet(
        RESSTOCK / f"{config.STATE}_upgrade0.parquet",
        columns=["bldg_id", *FUELS.values()],
    ).set_index("bldg_id")
    package = pd.read_parquet(
        RESSTOCK / f"{config.STATE}_upgrade16.parquet",
        columns=["bldg_id", "applicability", *FUELS.values()],
    ).set_index("bldg_id")
    delta = (base[list(FUELS.values())] - package[list(FUELS.values())]).where(
        package["applicability"].astype(bool)
    )
    delta.columns = list(FUELS)
    if expected:
        base_inputs = comfort._own_technology_inputs(False)
        heat = list(comfort.FUEL_OF_COLUMN)
        now = inputs.groupby("building_id")[heat].first().sum(axis=1)
        before = base_inputs.groupby("building_id")[heat].first().sum(axis=1)
        ratio = (now / before.where(before > 0)).fillna(1.0)
        delta = delta.mul(ratio.reindex(delta.index).fillna(1.0), axis=0)
    out = inputs[[*KEYS, *[f"price_{f}" for f in FUELS if f"price_{f}" in inputs]]]
    out = out.merge(delta.reset_index().rename(columns={"bldg_id": "building_id"}))
    saving = np.zeros(len(out))
    for fuel in FUELS:
        price = out.get(f"price_{fuel}", pd.Series(np.nan, index=out.index))
        price = price.fillna(out["price_electricity"])
        out[f"saving_{fuel}"] = out[fuel].to_numpy() * price.to_numpy()
        saving += out[f"saving_{fuel}"].to_numpy()
    out["saving"] = np.where(out[list(FUELS)].isna().any(axis=1), np.nan, saving)
    weights = comfort._dwellings()[[*KEYS, "weight"]]
    return out[[*KEYS, "saving", *[f"saving_{f}" for f in FUELS]]].merge(
        weights, on=KEYS
    )


GROUP_COLUMNS = ["credits", "net_credits", "rebates", "net_all"]


def other_groups() -> tuple[str, ...]:
    """Return the groups of electric utilities besides Rocky Mountain Power."""
    return importlib.import_module("28_entry_cost").OTHER_GROUPS


@functools.cache
def _rebate_group_shares() -> pd.DataFrame:
    """Share of the households of each tract in each group of electric utilities."""
    return importlib.import_module("28_entry_cost").rebate_group_shares()


def _rows(
    technology: str,
    year: int,
    expected: bool,
    level: str = "central",
    reading: bool = False,
    with_ac: bool = True,
) -> pd.DataFrame:
    """Dwellings of a technology with saving, costs and income.

    Columns ``gross_ac`` and ``net_ac`` are the cost of the central air conditioner
    that a dwelling without cooling needs to reach the normative comfort. It is
    charged only to the envelope in the normative variant (the heat pump replaces the
    cooling) and with ``with_ac=True``; it is zero otherwise. It is a separate line
    with the life of the air conditioner and no aid.

    With ``reading=True`` the envelope is taken as in the central reading of the
    study: the cost level ``config.ENVELOPE_READING_LEVEL`` and the saving multiplied
    by the realization rate ``config.ENVELOPE_READING_REALIZATION`` (the programs of
    weatherization realize about half of the modeled saving). Other technologies are
    not changed.
    """
    scale = 1.0
    if reading and technology == "envelope":
        level = config.ENVELOPE_READING_LEVEL
        scale = config.ENVELOPE_READING_REALIZATION
    if technology == "heat_pump":
        base = _savings_heat_pump(expected)
    elif technology == "dual_fuel":
        base = _comfort()._dwellings()[[*KEYS, "weight"]]
    else:
        base = _savings_envelope(expected)[[*KEYS, "weight"]]
    saving = _with_exact_saving(base, technology, expected, year)
    cost = pd.read_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
    cost = cost[
        (cost["year"] == year)
        & (cost["technology"] == technology)
        & (cost["level"] == level)
        & cost["gross"].notna()
    ][
        [
            "bldg_id",
            "gross",
            "occupants",
            *GROUP_COLUMNS,
            *[f"{c}_{g}" for c in GROUP_COLUMNS for g in other_groups()],
        ]
    ]
    saving = saving.assign(saving=saving["saving"] * scale)
    d = saving.merge(cost, left_on="building_id", right_on="bldg_id", how="inner")
    suffix = "_expected" if expected else ""
    incomes = pd.read_parquet(
        config.INTERIM / f"calibrated_incomes{suffix}_{STATE}.parquet"
    )
    d = d.merge(incomes, on=KEYS, how="inner")
    d = ic.mix_by_group(d, _rebate_group_shares(), GROUP_COLUMNS)
    d = d.drop(columns=[f"{c}_{g}" for c in GROUP_COLUMNS for g in other_groups()])
    d["weight"] = d["weight"] * d["fraction"]
    d["income"] = d["income"].where(d["income"] > 1.0)
    d = d[d["saving"].notna()]
    d = _with_air_conditioner(d, technology, year, level, with_ac)
    if technology == "envelope":
        line = _poverty_line(d["occupants"].fillna(2.0), year)
        d["free"] = d["income"] <= 2.0 * line
    else:
        d["free"] = False
    return d


def _with_air_conditioner(
    d: pd.DataFrame, technology: str, year: int, level: str, with_ac: bool
) -> pd.DataFrame:
    """Add the cost of the air conditioner of the dwellings without cooling."""
    d = d.assign(gross_ac=0.0, net_ac=0.0)
    normative = config.SAVING_VARIANT == "normative"
    if not (with_ac and technology == "envelope" and normative):
        return d
    cost = air_conditioner_cost(year, level)
    d["gross_ac"] = d["building_id"].map(cost["gross"]).fillna(0.0)
    d["net_ac"] = air_conditioner_net(d, cost)
    return d


def air_conditioner_net(d: pd.DataFrame, cost: pd.DataFrame) -> np.ndarray:
    """Net cost of the air conditioner of each row, mixed by group of utilities.

    The rebates of the air conditioner depend on the electric utility, so the net cost
    of each dwelling is the average over the groups of its tract weighted by the
    share of the households of the tract in each group (``GEOID`` of ``d``).
    """
    columns = ["net_all", *[f"net_all_{g}" for g in other_groups()]]
    frame = pd.DataFrame({"GEOID": d["GEOID"].to_numpy()})
    for column in columns:
        frame[column] = d["building_id"].map(cost[column]).fillna(0.0).to_numpy()
    mixed = ic.mix_by_group(frame, _rebate_group_shares(), ["net_all"])
    return mixed["net_all"].to_numpy()


def air_conditioner_cost(year: int, level: str = "central") -> pd.DataFrame:
    """Gross and net cost of the air conditioner by dwelling without cooling.

    Columns ``gross``, ``net_all`` (Rocky Mountain Power) and ``net_all_<group>`` for
    the other groups of electric utilities.
    """
    cost = pd.read_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
    cost = cost[
        (cost["technology"] == "air_conditioner")
        & (cost["year"] == year)
        & (cost["level"] == level)
        & cost["gross"].notna()
    ]
    columns = ["gross", "net_all", *[f"net_all_{g}" for g in other_groups()]]
    return cost.set_index("bldg_id")[columns]


def ac_payment(
    d: pd.DataFrame, year: int, case: str, cash_rate: float = 0.02
) -> np.ndarray:
    """Yearly payment of the air conditioner of each row (zero when it has none)."""
    net = d["net_ac"].to_numpy(float) if "net_ac" in d else np.zeros(len(d))
    if not net.any():
        return np.zeros(len(d))
    costs = ic.read_package_table("investment_costs")
    cases = ic.read_package_table("financing_cases")
    return ic.financing_payment(
        net,
        year,
        case,
        "air_conditioner",
        cases,
        ic.cost_value(costs, "central_ac_life_years"),
        cash_rate,
    )["payment"].to_numpy()


def _poverty_line(occupants: pd.Series, year: int) -> pd.Series:
    from pathlib import Path

    lines = pd.read_csv(
        Path(ic.__file__).parent / "data" / "poverty_thresholds_us_2018.csv"
    ).set_index("size")["weighted_average_threshold"]
    size = occupants.clip(lower=1, upper=lines.index.max())
    indices = ic.read_package_table("price_indices")
    return size.map(lines) * ic.index_ratio(indices, "cpi_u", 2018, year)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    keep = np.isfinite(values)
    if not keep.any():
        return float("nan")
    order = np.argsort(values[keep])
    cumulative = np.cumsum(weights[keep][order])
    return float(values[keep][order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _summaries(d: pd.DataFrame, pay: np.ndarray, factor: float) -> list[dict]:
    w = d["weight"].to_numpy()
    saving = d["saving"].to_numpy() * factor
    balance = ic.net_annual_balance(saving, pay)
    keep = d["income"].notna().to_numpy()
    order = np.argsort(d["income"].to_numpy()[keep], kind="stable")
    cum = (np.cumsum(w[keep][order]) - 0.5 * w[keep][order]) / w[keep].sum()
    decile = np.minimum((cum * 10).astype(int) + 1, 10)
    index = np.flatnonzero(keep)[order]
    groups = {0: np.arange(len(d))}
    groups.update({k: index[decile == k] for k in range(1, 11)})
    rows = []
    for k, sel in groups.items():
        ws = w[sel]
        rows.append(
            {
                "decile": k,
                "median_saving": _weighted_median(saving[sel], ws),
                "median_payment": _weighted_median(pay[sel], ws),
                "median_balance": _weighted_median(balance[sel], ws),
                "share_positive": float(ws[balance[sel] > 0.0].sum() / ws.sum()),
            }
        )
    return rows


def section_ab_balance() -> None:
    """Compute the balance of the heat pump and of the envelope by decile of income."""
    costs = ic.read_package_table("investment_costs")
    cases = ic.read_package_table("financing_cases")
    lives = {
        "heat_pump": ic.cost_value(costs, "ashp_life_years"),
        "dual_fuel": ic.cost_value(costs, "ashp_life_years"),
        "envelope": ic.cost_value(costs, "envelope_life_years"),
    }
    out = []
    for technology in ("heat_pump", "dual_fuel", "envelope"):
        for year, expected in YEARS:
            for level in ("central", "low", "high"):
                d = _rows(technology, year, expected, level)
                scenarios = {"credits_and_rebates": d["net_all"], "no_aid": d["gross"]}
                if technology == "envelope":
                    scenarios["credits_rebates_and_weatherization"] = d[
                        "net_all"
                    ].where(~d["free"], 0.0)
                for aid, net in scenarios.items():
                    if level != "central" and aid != "credits_and_rebates":
                        continue
                    for case in CASES[technology]:
                        pay = ic.financing_payment(
                            net.to_numpy(),
                            year,
                            case,
                            "heat_pump" if technology in HEAT_PUMP_LIKE else technology,
                            cases,
                            lives[technology],
                        )["payment"].to_numpy() + ac_payment(d, year, case)
                        wide = aid == "credits_and_rebates" and level == "central"
                        for factor in REALIZATION if wide else (1.0,):
                            for row in _summaries(d, pay, factor):
                                out.append(
                                    {
                                        "technology": technology,
                                        "year": year,
                                        "level": level,
                                        "aid": aid,
                                        "case": case,
                                        "realization": factor,
                                        **row,
                                    }
                                )
    table = pd.DataFrame(out)
    table.to_csv(TABLES / config.tagged("entry_balance"), index=False)
    pick = table[
        (table["decile"] == 0)
        & (table["level"] == "central")
        & (table["realization"] == 1.0)
        & (table["case"].isin(["cash", "mortgage"]))
    ]
    logging.info(
        "all households, median per year:\n%s",
        pick[
            [
                "technology",
                "year",
                "aid",
                "case",
                "median_saving",
                "median_payment",
                "median_balance",
                "share_positive",
            ]
        ]
        .round(2)
        .to_string(index=False),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    TABLES.mkdir(parents=True, exist_ok=True)
    section_ab_balance()
