"""Yearly balance and tract labels of the panels combined with an envelope or a pump.

Run from the project root: ``python analysis/47_scenario_pv_balance.py``. It needs the
panels of ``45_scenario_pv.py``, the savings of ``44_scenario_savings.py``, the costs
of ``28_entry_cost.py``, the combined simulation of ``35_combined_full.py`` and the tax
of the households of ``30_household_tax.py`` (``config.RUN_SCENARIO_PV_BALANCE``).

Scenarios (the four with panels of ``45_scenario_pv.py``): ``pv``, ``pv_envelope``,
``pv_heat_pump`` and ``pv_envelope_heat_pump`` (the dwellings where only one package
applies take that package). The saving of a dwelling is the saving of the measure plus
the saving that the panels add to the bill of the dwelling with the measure, in the
variant ``config.SAVING_VARIANT``.

The entry cost is the cost of the panels plus the cost of each measure, every part
with its own life and its own financing. Aid. The rebates of the utilities lower the
cost of the measure. The federal credits of the panels and of the measures share one
limit: the tax of the household in the year (``household_tax.py``); the credit of
Utah for the panels has its own limit, the tax of Utah. What the tax absorbs is
shared among the parts in proportion to their credit. Years without a pool of tax
(2026) use the credit of the rules of the year in full.

Realization of the saving (decision of the author, 2026-12-10): the rates of the
weatherization programs (100, 51 and 38 percent) apply to the saving of the measure
only; the saving of the panels is always taken whole, because no observed rate exists
for them. The label is given for each of the three cost levels over the three price
levels of ``32_tract_labels.py``, at the single rate ``config.LABEL_REALIZATION``
(51 percent), with the same weight each and the rule of ``config.LABEL_THRESHOLD``.
The counts of the other rates stay in the sensitivity table.

Financing cases: ``cash`` (the net cost spread over the life of each part at the real
rate) and ``loan`` (solar loan for the panels and renovation mortgage for the
measures). Writes ``scenario_pv_balance_<state>_<variant>.csv`` (by decile of income),
``scenario_pv_labels_...``, ``scenario_pv_label_summary_...`` and
``scenario_pv_label_sensitivity_...`` in ``data/results/tables``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import household_tax as ht
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
PROCESSED = config.ROOT / "data" / "processed"
INTERIM = config.INTERIM
TABLES = config.ROOT / "data" / "results" / "tables"
KEYS = ["GEOID", "building_id"]
FUELS = ("natural_gas", "propane", "fuel_oil", "electricity")
YEARS = ((2018, False), (2026, True))
LEVELS = ("low", "central", "high")
REALIZATION = (1.0, 0.51, 0.38)
CASES = ("cash", "loan")
SCENARIO_MEASURE = {
    "pv": None,
    "pv_envelope": "envelope",
    "pv_heat_pump": "heat_pump",
    "pv_envelope_heat_pump": "combined",
}
LOAN_CASE = {
    "pv": "solar_loan_low",
    "heat_pump": "mortgage",
    "envelope": "mortgage",
    "air_conditioner": "mortgage",
}
LIFE_ITEM = {
    "pv": "pv_life_years",
    "heat_pump": "ashp_life_years",
    "envelope": "envelope_life_years",
    "air_conditioner": "central_ac_life_years",
}
CASH_RATE = 0.02
UTAH_CARRY_YEARS = 4


def _mod(name: str):
    return importlib.import_module(name)


def _tagged(stem: str) -> str:
    return f"{stem}_{STATE}_{config.SAVING_VARIANT}.csv"


def _occupants() -> pd.Series:
    cost = pd.read_parquet(PROCESSED / f"entry_cost_dwelling_{STATE}.parquet")
    return cost.drop_duplicates("bldg_id").set_index("bldg_id")["occupants"]


def _panels(scenario: str, year: int) -> pd.DataFrame:
    """Return the dwellings of a scenario with the capacity and saving of the panels."""
    d = pd.read_parquet(
        PROCESSED / f"scenario_pv_{STATE}.parquet",
        columns=[*KEYS, "weight", "income", "saving", "capacity_kw"],
        filters=[
            ("scenario", "==", scenario),
            ("variant", "==", config.SAVING_VARIANT),
            ("year", "==", year),
        ],
    ).rename(columns={"saving": "saving_pv"})
    d["income"] = d["income"].where(d["income"] > 1.0)
    d["occupants"] = d["building_id"].map(_occupants())
    return d.reset_index(drop=True)


def _measure(measure: str | None, year: int, expected: bool, level: str):
    """Return, by dwelling, the cost parts and the saving by fuel of the measure."""
    if measure is None:
        return None
    combined = _mod("36_combined_balance")
    if measure == "combined":
        d = combined.combined_dwellings(year, expected, level)
    else:
        d = combined._rows_of(measure, year, expected, level)
        zero = np.zeros(len(d))
        other = "env" if measure == "heat_pump" else "hp"
        mine = "hp" if measure == "heat_pump" else "env"
        d[f"gross_{mine}"] = d["gross"].to_numpy()
        d[f"net_{mine}"] = d["net_all"].to_numpy()
        d[f"credit_{mine}"] = d["credits"].to_numpy()
        d[f"gross_{other}"] = zero
        d[f"net_{other}"] = zero
        d[f"credit_{other}"] = zero
    if "gross_ac" not in d:
        d["gross_ac"] = 0.0
        d["net_ac"] = 0.0
    fuels = [f"saving_{f}" for f in FUELS]
    keep = [*KEYS, "gross_hp", "net_hp", "gross_env", "net_env", *fuels]
    keep += ["credit_hp", "credit_env"]
    keep += ["gross_ac", "net_ac"]
    return d.drop_duplicates(KEYS)[keep]


def _own_equipment_air_conditioner(d: pd.DataFrame, year: int, level: str):
    """Add the air conditioner of the dwellings without cooling (panels alone).

    Only the normative variant needs it: the dwelling keeps its equipment and, to reach
    the normative comfort, the dwellings without cooling install one.
    """
    d = d.assign(gross_ac=0.0, net_ac=0.0)
    if config.SAVING_VARIANT != "normative":
        return d
    cost = _mod("29_entry_balance").air_conditioner_cost(year, level)
    d["gross_ac"] = d["building_id"].map(cost["gross"]).fillna(0.0)
    d["net_ac"] = _mod("29_entry_balance").air_conditioner_net(d, cost)
    return d


def _net_parts(
    d: pd.DataFrame, year: int, price: float, matches, pool
) -> dict[str, np.ndarray]:
    """Net cost of each part with one tax limit shared by the federal credits."""
    rules = ic.read_package_table("policy_rules")
    gross = {"pv": ic.pv_gross_cost(d["capacity_kw"].to_numpy(), price)}
    credit = ic.credit_amounts(gross["pv"], year, "pv", rules)
    federal = {"pv": credit["federal_credit"].to_numpy(float)}
    state = credit["state_credit"].to_numpy(float)
    rebate = {"pv": np.zeros(len(d))}
    gross["air_conditioner"] = d["gross_ac"].to_numpy(float)
    federal["air_conditioner"] = np.zeros(len(d))
    rebate["air_conditioner"] = np.maximum(
        d["gross_ac"].to_numpy(float) - d["net_ac"].to_numpy(float), 0.0
    )
    for tech, suffix in (("heat_pump", "hp"), ("envelope", "env")):
        g = np.nan_to_num(d[f"gross_{suffix}"].to_numpy(float))
        net = np.nan_to_num(d[f"net_{suffix}"].to_numpy(float))
        fed = np.nan_to_num(d[f"credit_{suffix}"].to_numpy(float))
        gross[tech] = g
        federal[tech] = fed
        rebate[tech] = np.maximum(g - fed - net, 0.0)
    total = sum(federal.values())
    if pool is None:
        used_fed, used_state = total, state
    else:
        w = pool["weight"].to_numpy()
        used_fed = ht.usable_credit(total, pool["federal_free"].to_numpy(), w, matches)
        used_state = ht.usable_credit(state, pool["utah_tax"].to_numpy(), w, matches)
    out = {}
    for tech in gross:
        share = np.divide(federal[tech], total, out=np.zeros(len(d)), where=total > 0)
        net = gross[tech] - rebate[tech] - used_fed * share
        if tech == "pv":
            net = net - used_state
        out[tech] = np.maximum(net, 0.0)
    return out


def _payment(net: dict[str, np.ndarray], year: int, case: str) -> np.ndarray:
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    pay = np.zeros(len(next(iter(net.values()))))
    for tech, value in net.items():
        if not value.any():
            continue
        part = "cash" if case == "cash" else LOAN_CASE[tech]
        pay += ic.financing_payment(
            value,
            year,
            part,
            tech,
            financing,
            ic.cost_value(costs, LIFE_ITEM[tech]),
            CASH_RATE,
        )["payment"].to_numpy()
    return pay


def _saving(d: pd.DataFrame, has_measure: bool, rise: dict, factor: float):
    """Return the saving under a price rise: measure at ``factor``, panels whole."""
    lab = _mod("32_tract_labels")
    panels = d["saving_pv"].to_numpy(float) * (1.0 + rise["electricity"])
    if not has_measure:
        return panels
    return lab._saving_under_prices("envelope", d, rise) * factor + panels


def _pool(year: int):
    if year not in config.TAX_YEARS:
        return None
    return pd.read_parquet(INTERIM / f"household_tax_{year}_{STATE}.parquet")


def _counts(labelled: pd.DataFrame) -> dict[str, int]:
    counts = labelled["label"].value_counts()
    return {k: int(counts.get(k, 0)) for k in ("benefit", "neutral", "cost")}


def run_scenario(scenario: str, year: int, expected: bool):
    """Label the tracts of one scenario and year; return labels, deciles and counts."""
    lab = _mod("32_tract_labels")
    entry = _mod("29_entry_balance")
    prices = ic.read_package_table("pv_prices")
    rises = lab._price_levels()
    measure = SCENARIO_MEASURE[scenario]
    base = _panels(scenario, year)
    pool = _pool(year)
    matches = None
    if pool is not None:
        matches = ht.match_households(
            base["income"].to_numpy(),
            base["occupants"].to_numpy(),
            pool,
            config.TAX_MATCH_NEIGHBORS,
        )
    scenarios = {
        case: {
            "bill_saving": {"central": []},
            "balance": {level: [] for level in LEVELS},
        }
        for case in CASES
    }
    sensitivity, deciles = [], []
    for level in LEVELS:
        part = _measure(measure, year, expected, level)
        d = base if part is None else base.merge(part, on=KEYS, how="inner")
        if part is None:
            for column in (
                "gross_hp",
                "net_hp",
                "gross_env",
                "net_env",
                "credit_hp",
                "credit_env",
            ):
                d[column] = 0.0
            d = _own_equipment_air_conditioner(d, year, level)
        elif len(d) < 0.95 * len(base):
            logging.warning(
                "%s %s %s: %d of %d panel rows have the measure",
                scenario,
                year,
                level,
                len(d),
                len(base),
            )
        d = d.reset_index(drop=True)
        d_matches = matches
        if matches is not None and len(d) != len(base):
            d_matches = ht.match_households(
                d["income"].to_numpy(),
                d["occupants"].to_numpy(),
                pool,
                config.TAX_MATCH_NEIGHBORS,
            )
        price = float(
            prices[(prices["year"] == year) & (prices["level"] == level)][
                "usd_per_watt"
            ].iloc[0]
        )
        net = _net_parts(d, year, price, d_matches, pool)
        for case in CASES:
            pay = _payment(net, year, case)
            for name, rise in rises.items():
                for factor in REALIZATION if measure else (1.0,):
                    saving = _saving(d, measure is not None, rise, factor)
                    labelled = lab._tract_table(d, ic.net_annual_balance(saving, pay))
                    if factor == (config.LABEL_REALIZATION if measure else 1.0):
                        scenarios[case]["balance"][level].append(labelled)
                    sensitivity.append(
                        {
                            "scenario": scenario,
                            "year": year,
                            "case": case,
                            "level": level,
                            "prices": name,
                            "realization": factor,
                            **_counts(labelled),
                        }
                    )
                    if level == "central" and factor == (
                        config.LABEL_REALIZATION if measure else 1.0
                    ):
                        scenarios[case]["bill_saving"]["central"].append(
                            lab._tract_table(d, saving)
                        )
                    if level == "central" and name == "none":
                        d2 = d.assign(saving=saving)
                        for row in entry._summaries(d2, pay, 1.0):
                            deciles.append(
                                {
                                    "scenario": scenario,
                                    "year": year,
                                    "case": case,
                                    "realization": factor,
                                    "median_net_cost": float(
                                        np.median(sum(net.values()))
                                    ),
                                    **row,
                                }
                            )
        logging.info("%s %s %s done (%d rows)", scenario, year, level, len(d))
    labels = []
    for case, parts in scenarios.items():
        labels += lab._combine(parts, technology=scenario, year=year, case=case)
    return pd.concat(labels, ignore_index=True), deciles, sensitivity


def section_a_balance():
    """Label every tract in the four scenarios with panels, both years."""
    labels, deciles, sens = [], [], []
    for year, expected in YEARS:
        for scenario in SCENARIO_MEASURE:
            a, b, c = run_scenario(scenario, year, expected)
            labels.append(a)
            deciles += b
            sens += c
            logging.info("labelled %s %s", scenario, year)
    table = pd.concat(labels, ignore_index=True)
    table.to_csv(TABLES / _tagged("scenario_pv_labels"), index=False)
    summary = (
        table.groupby(["technology", "year", "case", "measure", "label"])
        .agg(tracts=("GEOID", "size"))
        .reset_index()
    )
    summary.to_csv(TABLES / _tagged("scenario_pv_label_summary"), index=False)
    pd.DataFrame(deciles).to_csv(TABLES / _tagged("scenario_pv_balance"), index=False)
    pd.DataFrame(sens).to_csv(
        TABLES / _tagged("scenario_pv_label_sensitivity"), index=False
    )
    logging.info("tracts by label:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    TABLES.mkdir(parents=True, exist_ok=True)
    if config.RUN_SCENARIO_PV_BALANCE:
        section_a_balance()
