"""Combined heat pump and envelope: saving, balance and label by tract.

Run from the project root: ``python analysis/36_combined_balance.py``. It needs the
outputs of ``35_combined_full.py`` (annual energy of each donor dwelling simulated again
with and without both improvements), of ``28_entry_cost.py`` and ``29_entry_balance.py``
(costs and savings of each improvement alone), ``32_tract_labels.py`` and
``33_label_sensitivity.py`` (the labels of the other technologies and the sensitivity,
to which the combination is added). It takes about half an hour.

Section A. The combined dwellings of a year and cost level. Where both packages of
ResStock apply, the saving of each fuel is the change of the annual energy between the
home simulated as it is and the home with the envelope and the heat pump together
(``35_combined_full.py``; the simulated levels agree with the published ones, so the
kWh are used as they come), times the variable price of that fuel as in the envelope
package. The heat pump of the combined home is smaller (its capacity follows the design
load of the improved home), so its cost is computed again with its size; the cost of the
envelope is that of the package alone. Where only one package applies the measure is
that package alone, with the saving and the cost already computed. In 2026 the energy
changes are scaled by the change of the heating energy of the dwelling between the two
years, as for the envelope.

Section B. Benefit, neutral or cost label of every tract with the scenarios of
``32_tract_labels.py`` (one label per cost level over the fuel prices, with the single
realization rate ``config.LABEL_REALIZATION``; cash and mortgage
cases; the payment is the sum of the payment of the heat pump and of the envelope, each
with its own loan life) and addition to ``tract_labels_<state>.csv`` and
``tract_label_summary_<state>.csv``.

Section C. Sensitivity of the label to each assumption by itself, as in
``33_label_sensitivity.py``, added to ``label_sensitivity_<state>.csv``.

Section D. Comparison of the combined saving with the sum of the savings of each
improvement alone (``combined_vs_sum_<state>.csv``).
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
KEYS = ["GEOID", "building_id"]
ROW = [*KEYS, "fraction", "income", "dup"]
FUELS = ("natural_gas", "propane", "fuel_oil", "electricity")
YEARS = ((2018, False), (2026, True))
LEVELS = ("low", "central", "high")
REALIZATION = (1.0, 0.51, 0.38)
CASES = ("cash", "mortgage")
TECHNOLOGY = "combined"


def _mod(name: str):
    return importlib.import_module(name)


def _donor_savings(expected: bool, year: int) -> pd.DataFrame:
    """Give the saving of the combined home by fuel (exact tariffs) and its pump scale.

    The saving is the one of ``44_scenario_savings.py`` for the measure ``combined``
    in the variant ``config.SAVING_VARIANT``; the scale of the heat pump
    (``capacity_scale``) comes from the simulation of ``35_combined_full.py``, which
    sizes the smaller pump.
    """
    entry = _mod("29_entry_balance")
    energy = pd.read_csv(TABLES / f"combined_full_energy_{STATE}.csv")
    scale = (
        energy[energy["version"] == "combined"]
        .drop_duplicates("bldg_id")
        .rename(columns={"bldg_id": "building_id"})[["building_id", "capacity_scale"]]
    )
    exact = entry.exact_saving("combined", year, expected)
    return exact.merge(scale, on="building_id", how="left")[
        [*KEYS, "capacity_scale", *[f"saving_{f}" for f in FUELS]]
    ]


def _heat_pump_by_fuel(hp: pd.DataFrame) -> pd.DataFrame:
    """Give the saving of each fuel of a heat pump alone (already split by ``29_``)."""
    return hp.copy()


def _scaled_heat_pump_net(
    buildings: pd.Series, scale: pd.Series, year: int, level: str
) -> pd.DataFrame:
    """Gross and net cost of the smaller heat pump of the combined home.

    The net cost and the credit are given for each group of electric utilities
    (``28_entry_cost.GROUPS``): the columns of Rocky Mountain Power keep their name and
    the others have the suffix ``_uamps`` and ``_other``.
    """
    cost = _mod("28_entry_cost")
    costs = ic.read_package_table("investment_costs")
    indices = ic.read_package_table("price_indices")
    rules = ic.read_package_table("policy_rules")
    rebates = ic.read_package_table("utility_rebates")
    q = cost._quantities().loc[buildings]
    tons = q["tons"] * scale.to_numpy()
    out = {}
    for group, providers in cost.GROUPS.items():
        gross, rebate = cost.heat_pump_entry(
            q,
            tons,
            year,
            level,
            costs,
            indices,
            rebates[rebates["provider"].isin(providers)],
            exclude_mobile=group == "rmp",
        )
        credit = ic.credit_amounts(
            np.nan_to_num(gross),
            year,
            "heat_pump",
            rules,
            np.maximum(np.nan_to_num(gross) - rebate, 0.0),
        )
        net = ic.net_entry_cost(
            np.nan_to_num(gross), [credit.sum(axis=1).to_numpy(), rebate]
        )
        suffix = "" if group == "rmp" else f"_{group}"
        out["gross_hp"] = gross
        out[f"net_hp{suffix}"] = np.where(np.isnan(gross), np.nan, net)
        out[f"credit_hp{suffix}"] = credit.sum(axis=1).to_numpy()
    return pd.DataFrame(out, index=buildings.to_numpy())


def _share_credit_limit(both: pd.DataFrame, year: int) -> pd.DataFrame:
    """Apply the combined limit of the federal credit to the home with both measures.

    The 2018 credit has one lifetime limit for the envelope and the equipment
    together; what the two credits exceed it is added back to the net cost of each
    part in proportion to its credit.
    """
    rules = ic.read_package_table("policy_rules")
    env, hp = ic.joint_credit_cap(
        both["credit_env"].to_numpy(float),
        both["credit_hp"].to_numpy(float),
        year,
        "envelope_heat_pump",
        rules,
    )
    both = both.copy()
    both["net_env"] = both["net_env"] + (both["credit_env"].to_numpy(float) - env)
    both["net_hp"] = both["net_hp"] + (both["credit_hp"].to_numpy(float) - hp)
    both["credit_env"] = env
    both["credit_hp"] = hp
    return both


def _rows_of(
    technology: str, year: int, expected: bool, level: str, with_ac: bool = True
) -> pd.DataFrame:
    """Rows of one technology with a key that identifies each income row.

    ``with_ac`` adds the air conditioner of the dwellings without cooling to the
    envelope (see ``29_entry_balance._rows``); the combined home does not need it.
    """
    d = _mod("29_entry_balance")._rows(
        technology, year, expected, level, with_ac=with_ac
    )
    d["dup"] = d.groupby([*KEYS, "fraction", "income"], dropna=False).cumcount()
    return d


def combined_dwellings(year: int, expected: bool, level: str) -> pd.DataFrame:
    """Dwellings with their combined measure: saving by fuel and cost of each part."""
    hp = _rows_of("heat_pump", year, expected, level)
    en = _rows_of("envelope", year, expected, level, with_ac=False)
    donors = _donor_savings(expected, year)
    fuels = [f"saving_{f}" for f in FUELS]
    hp = _heat_pump_by_fuel(hp)
    hp["net_env"] = 0.0
    hp["gross_env"] = 0.0
    hp["credit_env"] = 0.0
    hp = hp.rename(
        columns={"net_all": "net_hp", "gross": "gross_hp", "credits": "credit_hp"}
    )
    en = en.copy()
    en["net_hp"] = 0.0
    en["gross_hp"] = 0.0
    en["credit_hp"] = 0.0
    en = en.rename(
        columns={"net_all": "net_env", "gross": "gross_env", "credits": "credit_env"}
    )
    in_both = hp[ROW].merge(en[ROW])
    keep = [*ROW, "weight", "free", "bldg_id", "net_hp", "net_env"]
    keep += ["gross_hp", "gross_env", "credit_hp", "credit_env", *fuels]
    only_hp = hp.merge(in_both, on=ROW, how="left", indicator=True)
    only_hp = only_hp[only_hp["_merge"] == "left_only"].assign(free=False)[keep]
    only_en = en.merge(in_both, on=ROW, how="left", indicator=True)
    only_en = only_en[only_en["_merge"] == "left_only"][keep]
    both = en.drop(columns=fuels + ["saving", "net_hp", "gross_hp"]).merge(
        in_both, on=ROW
    )
    both = both.merge(donors, on=KEYS, how="left")
    missing = both["capacity_scale"].isna().sum()
    if missing:
        logging.warning("%d combined dwellings without a simulation", missing)
    both = both[both["capacity_scale"].notna()]
    unit = both.drop_duplicates("bldg_id")
    scaled = _scaled_heat_pump_net(unit["bldg_id"], unit["capacity_scale"], year, level)
    for column in scaled.columns:
        both[column] = both["bldg_id"].map(scaled[column])
    both = both[both["net_hp"].notna()]
    both = ic.mix_by_group(
        both, _mod("28_entry_cost").rebate_group_shares(), ["net_hp", "credit_hp"]
    )
    both = _share_credit_limit(both, year)[keep]
    both["package"] = "both"
    only_hp["package"] = "heat_pump_only"
    only_en["package"] = "envelope_only"
    out = pd.concat([both, only_hp, only_en], ignore_index=True)
    out["saving"] = out[fuels].sum(axis=1)
    out["net_all"] = out["net_hp"] + out["net_env"]
    out["gross"] = out["gross_hp"] + out["gross_env"]
    logging.info(
        "combined %s %s: %d dwellings (both %d, heat pump only %d, envelope only %d)",
        year,
        level,
        len(out),
        len(both),
        len(only_hp),
        len(only_en),
    )
    return out


def _payment(d: pd.DataFrame, year: int, case: str) -> np.ndarray:
    costs = ic.read_package_table("investment_costs")
    financing = ic.read_package_table("financing_cases")
    pay = np.zeros(len(d))
    for technology, column, life in (
        ("heat_pump", "net_hp", "ashp_life_years"),
        ("envelope", "net_env", "envelope_life_years"),
    ):
        pay += ic.financing_payment(
            d[column].to_numpy(),
            year,
            case,
            technology,
            financing,
            ic.cost_value(costs, life),
        )["payment"].to_numpy()
    return pay


def section_b_labels(rows: dict) -> pd.DataFrame:
    """Label every tract and add it to the label tables of the other technologies."""
    lab = _mod("32_tract_labels")
    prices = lab._price_levels()
    tables = []
    for (year, _expected), by_level in rows.items():
        for case in CASES:
            scenarios = {
                "bill_saving": {"central": []},
                "balance": {level: [] for level in by_level},
            }
            for level, d in by_level.items():
                pay = _payment(d, year, case)
                for rise in prices.values():
                    base = lab._saving_under_prices("envelope", d, rise)
                    saving = base * config.LABEL_REALIZATION
                    scenarios["balance"][level].append(
                        lab._tract_table(d, ic.net_annual_balance(saving, pay))
                    )
                    if level == "central":
                        scenarios["bill_saving"]["central"].append(
                            lab._tract_table(d, saving)
                        )
            tables += lab._combine(
                scenarios, technology=TECHNOLOGY, year=year, case=case
            )
            logging.info("labelled %s %s %s", TECHNOLOGY, year, case)
    new = pd.concat(tables, ignore_index=True)
    path = TABLES / config.tagged("tract_labels")
    old = pd.read_csv(path, dtype={"GEOID": str})
    new["GEOID"] = new["GEOID"].astype(str)
    table = pd.concat([old[old["technology"] != TECHNOLOGY], new], ignore_index=True)
    table.to_csv(path, index=False)
    summary = (
        table.groupby(["technology", "year", "case", "measure", "label"])
        .agg(tracts=("GEOID", "size"))
        .reset_index()
    )
    summary.to_csv(TABLES / config.tagged("tract_label_summary"), index=False)
    logging.info(
        "tracts by label:\n%s",
        summary[summary["technology"] == TECHNOLOGY].to_string(index=False),
    )
    return new


def section_c_sensitivity(rows: dict) -> pd.DataFrame:
    """Label of each variant of one assumption and tracts that change."""
    lab = _mod("32_tract_labels")
    sens = _mod("33_label_sensitivity")
    reference = sens._reference()
    prices = lab._price_levels()
    out = []
    for (year, _), by_level in rows.items():
        for level, d in by_level.items():
            pay = _payment(d, year, "cash")
            for name, rise in prices.items():
                base = lab._saving_under_prices("envelope", d, rise)
                for factor in REALIZATION:
                    labelled = lab._tract_table(
                        d, ic.net_annual_balance(base * factor, pay)
                    )
                    variant = f"cost {level}, realization {factor:.2f}, prices {name}"
                    out.append(
                        sens._row(reference, TECHNOLOGY, year, variant, labelled)
                    )
        logging.info("sensitivity %s %s", TECHNOLOGY, year)
    new = pd.DataFrame(out)
    path = TABLES / config.tagged("label_sensitivity")
    old = pd.read_csv(path)
    pd.concat([old[old["technology"] != TECHNOLOGY], new], ignore_index=True).to_csv(
        path, index=False
    )
    summary = new.groupby(["technology", "year"])["differs_from_main"].describe()
    logging.info("tracts that change label:\n%s", summary.to_string())
    return new


def section_d_against_sum(rows: dict) -> pd.DataFrame:
    """Compare the combined saving with the sum of each improvement alone."""
    out = []
    for (year, expected), by_level in rows.items():
        d = by_level["central"]
        both = d[d["package"] == "both"]
        hp = _rows_of("heat_pump", year, expected, "central")[[*ROW, "saving"]].rename(
            columns={"saving": "hp"}
        )
        en = _rows_of("envelope", year, expected, "central")[[*ROW, "saving"]].rename(
            columns={"saving": "env"}
        )
        m = both.merge(hp, on=ROW).merge(en, on=ROW)
        w = m["weight"].to_numpy()
        mean = {c: float(np.average(m[c], weights=w)) for c in ("saving", "hp", "env")}
        out.append(
            {
                "year": year,
                "dwellings": len(m),
                "combined": mean["saving"],
                "heat_pump_alone": mean["hp"],
                "envelope_alone": mean["env"],
                "sum_alone": mean["hp"] + mean["env"],
                "combined_over_sum": mean["saving"] / (mean["hp"] + mean["env"]),
            }
        )
    table = pd.DataFrame(out)
    table.to_csv(TABLES / config.tagged("combined_vs_sum"), index=False)
    logging.info(
        "combined against the sum of the savings alone:\n%s", table.to_string()
    )
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    data = {
        (year, expected): {
            level: combined_dwellings(year, expected, level) for level in LEVELS
        }
        for year, expected in YEARS
    }
    section_d_against_sum(data)
    section_b_labels(data)
    section_c_sensitivity(data)
