"""Sensitivity of the assumptions of the implementer that the author reviewed.

Run from the project root: ``python analysis/42_assumption_sensitivity.py``. It needs
the outputs of ``29_entry_balance.py``, ``28_entry_cost.py``, ``36_combined_balance.py``
and the records of ``data/raw/hmda_ut``. It takes about five minutes.

Section A. Approval of the loans (``utah_ejpi.credit_access``): mean probability of
approval of the dwellings of the envelope in 2018 and 2026 and its change by tract with
a minimum of 10 and 20 applications, with 4 and 8 classes of income instead of 6,
without the effect of the tract and, for 2026, with the applications of 2018. Writes
``sensitivity_credit_access_<state>.csv``.

Section B. Scaling of 2026 of the combined heat pump and envelope: mean saving and share
with a positive balance in cash with the heating ratio of 2026 over 2018 and without it.
Writes ``sensitivity_combined_scaling_<state>.csv``.

Section D. Dwellings with only one applicable package in the combined measure: their
share of the households, mean saving and cost, and the mean cash balance of every tract
with all the dwellings and with only those where both packages apply. Writes
``sensitivity_single_package_<state>.csv`` (by package),
``sensitivity_single_package_comparison_<state>.csv`` and
``sensitivity_single_package_by_tract_<state>.csv``.

Section E. How far the saving of the median household is from paying the yearly
payment of the heat pump and the envelope (the factor of the saving that makes the
balance zero), in cash and with the credits and rebates. Writes
``sensitivity_break_even_<state>.csv``.

Section F. Benefit over cost of the envelope seen as the participant cost test: present
value of the yearly saving over 30 years (discount rates of 2 and 6 percent) over the
gross and over the net cost, with the saving of all the fuels and with the electricity
only (the test of the electric utility counts only the electricity). Writes
``sensitivity_participant_test_<state>.csv``.

Section G. Why the envelope pays: saving and cost of each measure of the package
(``upgrade`` 11 air sealing, 12 attic, 13 ducts, 14 walls with air sealing, 15 and 16)
with the published ResStock energy and the cost model. Writes
``sensitivity_envelope_measures_<state>.csv``.

Section H. Envelope with costs closer to the market: the adopted cost (which includes
the insulation of the ducts that the package installs), the same without the duct
insulation (the case before the correction), the high level of cost of the database,
and the high level without duct insulation; share of households with a positive
balance in cash (30 years, 2 percent) with 100 and 51 percent of the saving. Writes
``sensitivity_envelope_costs_<state>.csv``.

Section C. Credits and rebates of the two improvements added: size over the gross cost
and against the legal cap of the credits (1,200 and 2,000 dollars) and the cap of 70
percent of the cost of the rebates of the tariff. Writes
``sensitivity_credits_rebates_<state>.csv``.
"""

import importlib
import logging

import numpy as np
import pandas as pd

import config
from utah_ejpi import credit_access as ca
from utah_ejpi import investment_cost as ic

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
HMDA = config.RAW / "hmda_ut"
SCENARIOS = ((2018, False, 2018), (2026, True, 2024))
CLASSES = {
    "baseline_6_classes": ca.INCOME_BREAKS,
    "4_classes": (50_000, 100_000, 150_000),
    "8_classes": (30_000, 50_000, 70_000, 90_000, 110_000, 150_000, 200_000),
}


def _fit(year: int, breaks: tuple, minimum: int, effect: bool, crosswalk):
    path = HMDA / f"hmda_{config.STATE}_{year}_home_improvement.csv"
    cols = ["action_taken", "income", "census_tract"]
    apps = ca.decided_applications(pd.read_csv(path, usecols=cols), breaks)
    rates = ca.denial_by_income_class(apps, breaks)
    tract = ca.tract_denial_effect(apps, rates, min_applications=minimum)
    if year < 2022:
        tract = ca.move_effect_to_2020_tracts(tract, crosswalk)
    return rates, (tract[["tract", "effect"]] if effect else None)


def _approval(d, fit, factor):
    rates, effect = fit
    p = ca.denial_probability(
        d["income"].to_numpy(float) * factor, d["GEOID"].astype(str), rates, effect
    )
    known = np.isfinite(p)
    w = d["weight"].to_numpy(float) * known
    table = pd.DataFrame(
        {"GEOID": d["GEOID"].astype(str), "w": w, "a": (1 - np.nan_to_num(p)) * w}
    )
    by_tract = table.groupby("GEOID").sum()
    clipped = float(np.mean(((p <= 0.0051) | (p >= 0.9949))[known]))
    return by_tract["a"] / by_tract["w"], float(table["a"].sum() / w.sum()), clipped


def section_a_credit_access() -> pd.DataFrame:
    """Change of the approval of the loans with each assumption."""
    entry = importlib.import_module("29_entry_balance")
    crosswalk = pd.read_csv(
        config.INTERIM / f"tract_crosswalk_2010_2020_{STATE}.csv",
        dtype={"GEOID_TRACT_10": str, "GEOID_TRACT_20": str},
    )
    indices = ic.read_package_table("price_indices")
    rows = []
    for year, expected, hmda_year in SCENARIOS:
        d = entry._rows("envelope", year, expected, "central")
        d = d[d["income"].notna()]
        factor = ic.index_ratio(indices, "cpi_u", year, hmda_year) if expected else 1.0
        base, mean0, clipped = _approval(
            d, _fit(hmda_year, ca.INCOME_BREAKS, 5, True, crosswalk), factor
        )
        variants = {
            "baseline": (hmda_year, ca.INCOME_BREAKS, 5, True, factor),
            "minimum_10_applications": (hmda_year, ca.INCOME_BREAKS, 10, True, factor),
            "minimum_20_applications": (hmda_year, ca.INCOME_BREAKS, 20, True, factor),
            "4_classes": (hmda_year, CLASSES["4_classes"], 5, True, factor),
            "8_classes": (hmda_year, CLASSES["8_classes"], 5, True, factor),
            "without_tract_effect": (hmda_year, ca.INCOME_BREAKS, 5, False, factor),
        }
        if expected:
            variants["applications_of_2018"] = (
                2018,
                ca.INCOME_BREAKS,
                5,
                True,
                ic.index_ratio(indices, "cpi_u", year, 2018),
            )
        for name, (hy, breaks, minimum, effect, f) in variants.items():
            tract, mean, _ = _approval(
                d, _fit(hy, breaks, minimum, effect, crosswalk), f
            )
            both = pd.concat([base, tract], axis=1).dropna()
            gap = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
            rows.append(
                {
                    "year": year,
                    "variant": name,
                    "mean_approval": mean,
                    "difference_points": 100 * (mean - mean0),
                    "tract_rank_correlation": both.iloc[:, 0].corr(
                        both.iloc[:, 1], method="spearman"
                    ),
                    "tract_median_abs_difference_points": 100 * float(gap.median()),
                    "tract_max_abs_difference_points": 100 * float(gap.max()),
                    "share_at_probability_limits": clipped,
                }
            )
        logging.info("credit access sensitivity %s", year)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_credit_access_{STATE}.csv", index=False)
    return table


def section_b_scaling() -> pd.DataFrame:
    """Mean saving and positive balance of the combined 2026, scaled or not."""
    combined = importlib.import_module("36_combined_balance")
    comfort = importlib.import_module("15_comfort_indicators")
    d = combined.combined_dwellings(2026, True, "central")
    d = d[d["package"] == "both"].copy()
    heat = list(comfort.FUEL_OF_COLUMN)
    now = comfort._own_technology_inputs(True).groupby("building_id")[heat].first()
    before = comfort._own_technology_inputs(False).groupby("building_id")[heat].first()
    ratio = (now.sum(axis=1) / before.sum(axis=1).where(before.sum(axis=1) > 0)).fillna(
        1.0
    )
    d["ratio"] = d["building_id"].map(ratio).fillna(1.0)
    w = d["weight"].to_numpy(float)
    saving = d["saving"].to_numpy(float)
    pay = combined._payment(d, 2026, "cash")
    rows = []
    for name, value in (
        ("scaled", saving),
        ("without_scaling", saving / d["ratio"].to_numpy()),
    ):
        rows.append(
            {
                "variant": name,
                "mean_saving": float(np.average(value, weights=w)),
                "share_positive_cash_balance": float(
                    w[(value - pay) > 0].sum() / w.sum()
                ),
                "ratio_mean": float(np.average(d["ratio"], weights=w)),
                "ratio_p05": float(d["ratio"].quantile(0.05)),
                "ratio_p95": float(d["ratio"].quantile(0.95)),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_combined_scaling_{STATE}.csv", index=False)
    return table


def section_c_credits_rebates() -> pd.DataFrame:
    """Credits and rebates of the heat pump and the envelope added, over the cost.

    For a dwelling served by Rocky Mountain Power (the columns of the table of costs
    without suffix); the other groups of electric utilities have their own rebates.
    """
    t = pd.read_parquet(
        config.ROOT / "data" / "processed" / f"entry_cost_dwelling_{STATE}.parquet"
    )
    t = t[t["level"] == "central"]
    rows = []
    for year in (2018, 2023, 2026):
        hp = t[(t["year"] == year) & (t["technology"] == "heat_pump")].set_index(
            "bldg_id"
        )
        env = t[(t["year"] == year) & (t["technology"] == "envelope")].set_index(
            "bldg_id"
        )
        ids = hp.index[hp["gross"].notna()].intersection(
            env.index[env["gross"].notna()]
        )
        hp, env = hp.loc[ids], env.loc[ids]
        capped = ic.joint_credit_cap(
            env["credits"].to_numpy(float),
            hp["credits"].to_numpy(float),
            year,
            "envelope_heat_pump",
            ic.read_package_table("policy_rules"),
        )
        credit = pd.Series(capped[0] + capped[1], index=ids)
        rebate = hp["rebates"] + env["rebates"]
        gross = hp["gross"] + env["gross"]
        aid = (credit + rebate) / gross
        rows.append(
            {
                "year": year,
                "dwellings": len(ids),
                "credits_mean": float(credit.mean()),
                "credits_max": float(credit.max()),
                "rebates_mean": float(rebate.mean()),
                "rebates_max": float(rebate.max()),
                "rebates_over_gross_max": float((rebate / gross).max()),
                "aid_over_gross_mean": float(aid.mean()),
                "aid_over_gross_max": float(aid.max()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_credits_rebates_{STATE}.csv", index=False)
    return table


def section_d_single_package() -> pd.DataFrame:
    """Compare the combined measure with all the dwellings and with those with both."""
    combined = importlib.import_module("36_combined_balance")
    d = combined.combined_dwellings(2018, False, "central")
    d["balance"] = d["saving"] - combined._payment(d, 2018, "cash")
    d["cost"] = d["net_hp"] + d["net_env"]
    total = d["weight"].sum()
    rows = []
    for name, part in d.groupby("package"):
        w = part["weight"].to_numpy(float)
        rows.append(
            {
                "package": name,
                "share_of_households": float(w.sum() / total),
                "mean_saving": float(np.average(part["saving"], weights=w)),
                "mean_net_cost": float(np.average(part["cost"], weights=w)),
                "mean_cash_balance": float(np.average(part["balance"], weights=w)),
            }
        )

    def tract_mean(x: pd.DataFrame) -> pd.Series:
        t = (
            x.assign(wb=x["weight"] * x["balance"])
            .groupby("GEOID")[["wb", "weight"]]
            .sum()
        )
        return t["wb"] / t["weight"]

    only_both = d[d["package"] == "both"]
    by_tract = pd.concat(
        [tract_mean(d), tract_mean(only_both)], axis=1, keys=["all", "both_only"]
    ).dropna()
    single = (
        d.assign(s=(d["package"] != "both") * d["weight"])
        .groupby("GEOID")[["s", "weight"]]
        .sum()
    )
    by_tract["share_single_package"] = single["s"] / single["weight"]
    by_tract.reset_index().to_csv(
        TABLES / f"sensitivity_single_package_by_tract_{STATE}.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "tracts": len(by_tract),
                "rank_correlation": float(
                    by_tract["all"].corr(by_tract["both_only"], method="spearman")
                ),
                "tracts_with_different_sign": int(
                    ((by_tract["all"] > 0) != (by_tract["both_only"] > 0)).sum()
                ),
                "state_mean_balance_difference": float(
                    np.average(only_both["balance"], weights=only_both["weight"])
                    - np.average(d["balance"], weights=d["weight"])
                ),
            }
        ]
    ).to_csv(TABLES / f"sensitivity_single_package_comparison_{STATE}.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_single_package_{STATE}.csv", index=False)
    return table


def section_e_break_even() -> pd.DataFrame:
    """Factor of the saving that makes the balance of the median household zero."""
    t = pd.read_csv(TABLES / config.tagged("entry_balance"))
    t = t[
        (t["decile"] == 0)
        & (t["level"] == "central")
        & (t["realization"] == 1.0)
        & (t["aid"] == "credits_and_rebates")
        & (t["case"].isin(["cash", "mortgage"]))
    ]
    t = t.assign(break_even_factor=t["median_payment"] / t["median_saving"])
    out = t[
        [
            "technology",
            "year",
            "case",
            "median_saving",
            "median_payment",
            "break_even_factor",
        ]
    ]
    out.to_csv(TABLES / f"sensitivity_break_even_{STATE}.csv", index=False)
    return out


def section_f_participant_test() -> pd.DataFrame:
    """Compute the participant cost test of the envelope with the saving by fuel."""
    entry = importlib.import_module("29_entry_balance")
    rows = []
    for year, expected in ((2018, False), (2026, True)):
        d = entry._rows("envelope", year, expected, "central")
        w = d["weight"].to_numpy(float)
        gross = float(np.average(d["gross"], weights=w))
        net = float(np.average(d["net_all"], weights=w))
        saving = {
            f: float(np.average(d[f"saving_{f}"].fillna(0.0), weights=w))
            for f in ("natural_gas", "propane", "fuel_oil", "electricity")
        }
        total = sum(saving.values())
        for rate in (0.02, 0.06):
            factor = (1 - (1 + rate) ** -30) / rate
            rows.append(
                {
                    "year": year,
                    "discount_rate": rate,
                    "mean_gross_cost": gross,
                    "mean_net_cost": net,
                    "mean_saving_all_fuels": total,
                    "mean_saving_electricity": saving["electricity"],
                    "electricity_share": saving["electricity"] / total,
                    "all_fuels_over_net": total * factor / net,
                    "all_fuels_over_gross": total * factor / gross,
                    "electricity_over_net": saving["electricity"] * factor / net,
                    "electricity_over_gross": saving["electricity"] * factor / gross,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_participant_test_{STATE}.csv", index=False)
    return table


def _envelope_costs(level: str, insulation_factor: float = 1.0):
    """Gross cost by component of the envelope package, by modeled dwelling."""
    quantities = importlib.import_module("28_entry_cost")._quantities()
    costs = ic.read_package_table("investment_costs")
    indices = ic.read_package_table("price_indices")
    env = ic.envelope_gross_cost(
        {
            "attic": quantities["attic_sqft"].to_numpy(),
            "wall": quantities["wall_sqft"].to_numpy(),
            "air": quantities["air_sqft"].to_numpy(),
            "duct": quantities["duct_sqft"].to_numpy(),
            "duct_insulation": quantities["duct_insulation_sqft"].to_numpy(),
        },
        2018,
        costs,
        indices,
        level=level,
        attic_r=quantities["attic_delta_r"].to_numpy(),
        wall_r=quantities["wall_delta_r"].to_numpy(),
        air_reduction=quantities["air_reduction"].to_numpy(),
        duct_insulation_r=quantities["duct_insulation_r"].to_numpy(),
    )
    out = pd.DataFrame(
        {
            k: np.asarray(env[k])
            for k in ("attic", "wall", "air", "duct", "duct_insulation")
        },
        index=quantities.index,
    )
    out["duct_insulation"] = out["duct_insulation"] * insulation_factor
    return out


def section_g_measures() -> pd.DataFrame:
    """Compute the saving and cost of each measure of the envelope package (2018)."""
    comfort = importlib.import_module("15_comfort_indicators")
    release = config.RAW / "resstock" / "2025_amy2018_release_1"
    folder = release / f"metadata_annual_{STATE}"
    fuels = {
        "natural_gas": "out.natural_gas.total.energy_consumption..kwh",
        "propane": "out.propane.total.energy_consumption..kwh",
        "fuel_oil": "out.fuel_oil.total.energy_consumption..kwh",
        "electricity": "out.electricity.total.energy_consumption..kwh",
    }
    base = pd.read_parquet(
        folder / f"{config.STATE}_upgrade0.parquet",
        columns=["bldg_id", *fuels.values()],
    ).set_index("bldg_id")
    keys = ["GEOID", "building_id"]
    inputs = comfort._own_technology_inputs(False)
    prices = inputs[[*keys, *[f"price_{f}" for f in fuels if f"price_{f}" in inputs]]]
    rows = prices.merge(comfort._dwellings()[[*keys, "weight"]], on=keys)
    parts = _envelope_costs("central")
    measures = {
        11: ("air_sealing", ["air"]),
        12: ("attic_insulation", ["attic"]),
        13: ("duct_sealing", ["duct", "duct_insulation"]),
        14: ("wall_insulation_with_air_sealing", ["wall", "air"]),
        15: ("air_attic_duct", ["air", "attic", "duct", "duct_insulation"]),
        16: ("package", ["air", "attic", "duct", "duct_insulation", "wall"]),
    }
    total_weight = rows["weight"].sum()
    out = []
    for upgrade, (name, components) in measures.items():
        pkg = pd.read_parquet(
            folder / f"{config.STATE}_upgrade{upgrade}.parquet",
            columns=["bldg_id", "applicability", *fuels.values()],
        ).set_index("bldg_id")
        applies = pkg["applicability"].astype(bool)
        delta = (base[list(fuels.values())] - pkg[list(fuels.values())]).where(applies)
        delta.columns = list(fuels)
        d = rows.merge(
            delta.reset_index().rename(columns={"bldg_id": "building_id"}),
            on="building_id",
        )
        d = d[applies.reindex(d["building_id"]).to_numpy()]
        saving = np.zeros(len(d))
        for fuel in fuels:
            price = d.get(f"price_{fuel}", pd.Series(np.nan, index=d.index))
            price = price.fillna(d["price_electricity"])
            saving += d[fuel].fillna(0.0).to_numpy() * price.to_numpy()
        cost = d["building_id"].map(parts[components].sum(axis=1)).fillna(0.0)
        w = d["weight"].to_numpy(float)
        out.append(
            {
                "measure": name,
                "share_of_households_applicable": float(w.sum() / total_weight),
                "mean_saving_usd_year": float(np.average(saving, weights=w)),
                "mean_cost_usd": float(np.average(cost, weights=w)),
                "saving_over_cost_percent_year": float(
                    100 * np.average(saving, weights=w) / np.average(cost, weights=w)
                ),
                "contribution_to_mean_saving_all_households": float(
                    np.sum(saving * w) / total_weight
                ),
                "contribution_to_mean_cost_all_households": float(
                    np.sum(cost.to_numpy() * w) / total_weight
                ),
            }
        )
    table = pd.DataFrame(out)
    table.to_csv(TABLES / f"sensitivity_envelope_measures_{STATE}.csv", index=False)
    return table


def section_h_envelope_costs() -> pd.DataFrame:
    """Compute the envelope with costs closer to the market (2018, central saving)."""
    entry = importlib.import_module("29_entry_balance")
    d = entry._rows("envelope", 2018, False, "central")
    w = d["weight"].to_numpy(float)
    saving = d["saving"].to_numpy(float)
    base = d["building_id"].map(_envelope_costs("central").sum(axis=1)).to_numpy()
    rows = []
    for name, level, factor in (
        ("adopted_central_cost", "central", 1.0),
        ("previous_case_without_duct_insulation", "central", 0.0),
        ("high_cost_level", "high", 1.0),
        ("high_cost_level_without_duct_insulation", "high", 0.0),
    ):
        gross = (
            d["building_id"].map(_envelope_costs(level, factor).sum(axis=1)).to_numpy()
        )
        net = np.maximum(d["net_all"].to_numpy(float) + (gross - base), 0.0)
        pay = ic.annual_payment(net, 0.02, 30.0, 0.0)
        pay = pay + entry.ac_payment(d, 2018, "cash")
        rows.append(
            {
                "variant": name,
                "mean_gross_cost": float(np.average(gross, weights=w)),
                "saving_over_cost_percent_year": float(
                    100 * np.average(saving, weights=w) / np.average(gross, weights=w)
                ),
                "share_positive_balance_100_percent": float(
                    w[(saving - pay) > 0].sum() / w.sum()
                ),
                "share_positive_balance_51_percent": float(
                    w[(0.51 * saving - pay) > 0].sum() / w.sum()
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"sensitivity_envelope_costs_{STATE}.csv", index=False)
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("\n%s", section_c_credits_rebates().round(3).to_string(index=False))
    logging.info("\n%s", section_b_scaling().round(3).to_string(index=False))
    logging.info("\n%s", section_a_credit_access().round(3).to_string(index=False))
