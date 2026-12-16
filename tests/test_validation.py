"""Tests of the comparison of the chosen dwellings with Census compositions."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import validation as val

T = "49001000100"
A = ("Owner", "1980 to 1999", "1")
B = ("Owner", "2000 to 2019", "1")


def _weights():
    return pd.DataFrame(
        [
            {
                "GEOID": T,
                "tenure": a[0],
                "vintage": a[1],
                "building_type": a[2],
                "weight": w,
            }
            for a, w in ((A, 100.0), (B, 50.0))
        ]
    )


def _donors():
    rows = [(A, 1, 0.5), (A, 2, 0.5), (B, 3, 1.0)]
    return pd.DataFrame(
        [
            {
                "GEOID": T,
                "tenure": k[0],
                "vintage": k[1],
                "building_type": k[2],
                "building_id": i,
                "donor_weight": w,
                "source_level": "puma",
            }
            for k, i, w in rows
        ]
    )


def _dwellings():
    return pd.DataFrame(
        {
            "building_id": [1, 2, 3],
            "heating_fuel": ["Natural Gas", "Electricity", "Fuel Oil"],
            "bedrooms": [3, 1, 5],
            "occupants": [2.0, 4.0, 7.0],
            "cooling_type": ["Central AC", "None", "Room AC"],
        }
    )


def test_every_class_of_the_census_tables_is_listed():
    cells = val.composition_classes()
    assert len(cells) == 44
    assert cells.groupby("table").size().to_dict() == {
        "bedrooms": 12,
        "heating_fuel": 18,
        "household_size": 14,
    }
    bedrooms = cells[cells.table == "bedrooms"]
    assert set(bedrooms["class"]) == {"0 or 1", "2", "3", "4", "5 or more"}
    assert set(cells[cells.table == "heating_fuel"]["class"]) == {
        "utility_gas",
        "propane",
        "electricity",
        "wood",
        "other",
    }


def test_resstock_classes_follow_the_census_classes():
    d = _dwellings()
    assert val.resstock_class(d, "heating_fuel").tolist() == [
        "utility_gas",
        "electricity",
        "other",
    ]
    assert val.resstock_class(d, "bedrooms").tolist() == ["3", "0 or 1", "5 or more"]
    assert val.resstock_class(d, "household_size").tolist() == ["2", "4", "7 or more"]
    with pytest.raises(KeyError):
        val.resstock_class(d, "rooms")


def test_implied_composition_distributes_each_type_by_donor_weight():
    out = val.implied_composition(_weights(), _donors(), _dwellings(), "heating_fuel")
    got = out.set_index("class")["implied"].to_dict()
    assert got == pytest.approx(
        {"utility_gas": 50.0, "electricity": 50.0, "other": 50.0}
    )
    assert out["implied"].sum() == pytest.approx(150.0)


def test_observed_composition_adds_census_categories_into_classes():
    acs = pd.DataFrame(
        {
            "GEOID": [T] * 5 + ["08001000100"],
            # owner: utility gas, electricity, fuel oil, no fuel used; another state
            "variable": [
                "B25117_003",
                "B25117_005",
                "B25117_006",
                "B25117_011",
                "B25117_002",
                "B25117_003",
            ],
            "estimate": [90.0, 60.0, 3.0, 2.0, 999.0, 7.0],
        }
    )
    observed = val.observed_composition(acs, "heating_fuel", "49")
    out = observed.set_index("class")["observed"]
    # the subtotal B25117_002 and the other state are ignored; two categories
    # form the class "other"
    assert out.to_dict() == {"utility_gas": 90.0, "electricity": 60.0, "other": 5.0}


def test_errors_compare_the_mix_after_scaling_to_the_census_total():
    implied = val.implied_composition(
        _weights(), _donors(), _dwellings(), "heating_fuel"
    )
    observed = pd.DataFrame(
        {
            "GEOID": [T] * 3,
            "tenure": ["Owner"] * 3,
            "class": ["utility_gas", "electricity", "other"],
            "observed": [60.0, 60.0, 60.0],
        }
    )
    by_tract, by_class = val.composition_errors(implied, observed)
    # implied 50 / 50 / 50 (150) scaled to 60 / 60 / 60 (180): no difference
    assert by_tract.loc[0, "tae"] == pytest.approx(0.0)
    observed.loc[0, "observed"] = 90.0
    observed.loc[2, "observed"] = 30.0
    by_tract, by_class = val.composition_errors(implied, observed)
    # scaled implied: 60 each; errors 30 + 0 + 30 over 180 dwellings
    assert by_tract.loc[0, "tae"] == pytest.approx(60.0)
    assert by_tract.loc[0, "tae_share"] == pytest.approx(60.0 / 180.0)
    gas = by_class.set_index("class").loc["utility_gas"]
    assert gas["difference"] == pytest.approx(-30.0)
    assert gas["apd"] == pytest.approx(30.0 / 90.0)


def test_air_conditioning_share_is_compared_with_the_census_estimate():
    lace = pd.DataFrame(
        {
            "STATE": [49],
            "COUNTY": [1],
            "TRACT": [100],
            "HSE_OCC_E": [150.0],
            "AC_E": [120.0],
        }
    )
    out = val.air_conditioning_comparison(_weights(), _donors(), _dwellings(), lace)
    # type A: half of its donors are cooled, type B all: (50 + 50) / 150
    assert out.loc[0, "implied_share"] == pytest.approx(100.0 / 150.0)
    assert out.loc[0, "observed_share"] == pytest.approx(0.8)
    assert out.loc[0, "difference"] == pytest.approx(100.0 / 150.0 - 0.8)


def test_weighted_quantile_uses_the_weights():
    x = [1.0, 2.0, 3.0]
    assert val.weighted_quantile(x, [1.0, 1.0, 98.0], 0.5) == pytest.approx(
        2.0 + 48.0 / 98.0 * 1.0, abs=0.6
    )
    assert val.weighted_quantile(x, [98.0, 1.0, 1.0], 0.5) < 1.1


def test_read_pums_households_keeps_occupied_units_and_adjusts_dollars():
    from pathlib import Path

    path = Path(__file__).parent / "data" / "sample_pums_housing.csv"
    raw = pd.read_csv(path, dtype={"PUMA": str})
    out = val.read_pums_households(path)
    occupied = raw[(raw["TYPE"] == 1) & raw["HINCP"].notna()]
    assert len(out) == len(occupied)
    assert (out["puma"].str.len() == 5).all()
    first = occupied.iloc[0]
    assert out.loc[0, "income"] == pytest.approx(first["HINCP"] * first["ADJINC"] / 1e6)
    paid = occupied["ELEFP"] == 3
    assert out["electricity_month"].notna().sum() == int(paid.sum())
    assert out.loc[~out["cost_observed"], "annual_cost"].isna().all()
    assert (out.loc[out["cost_observed"], "annual_cost"] >= 0).all()


def test_read_pums_households_rejects_a_file_without_the_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("PUMA,TYPE\n03001,1\n")
    with pytest.raises(ValueError):
        val.read_pums_households(path)


def test_income_summary_and_comparison():
    t = pd.DataFrame(
        {
            "puma": ["a"] * 4 + ["b"] * 2,
            "income": [1.0, 20000.0, 50000.0, 90000.0, 40000.0, 60000.0],
            "weight": [1.0, 1.0, 1.0, 1.0, 1.0, 3.0],
        }
    )
    s = val.income_summary(t, thresholds=(25000.0,)).set_index("puma")
    assert s.loc["a", "below_25000"] == 50.0
    assert s.loc["a", "nonpositive"] == 25.0
    assert s.loc["b", "mean"] == pytest.approx(55000.0)
    both = val.compare_income_summaries(s.reset_index(), s.reset_index())
    assert both["mean_ratio"].tolist() == [1.0, 1.0]


def test_resstock_household_incomes_keeps_occupied_dwellings(tmp_path):
    pytest.importorskip("pyarrow")
    raw = pd.DataFrame(
        {
            "bldg_id": [1, 2, 3],
            "in.tenure": ["Owner", "Not Available", "Renter"],
            "in.geometry_building_type_acs": [
                "Single-Family Detached",
                "Mobile Home",
                "50 or more Unit",
            ],
            "in.puma": ["G49003001", "G49035002", "G49035002"],
            "in.representative_income": [30000.0, None, 70000.0],
            "in.occupants": ["2", "1", "10+"],
            "weight": [250.0, 250.0, 250.0],
            "in.vacancy_status": ["Occupied", "Vacant", "Occupied"],
        }
    )
    path = tmp_path / "UT_upgrade0.parquet"
    raw.to_parquet(path)
    out = val.resstock_household_incomes(path)
    assert out["puma"].tolist() == ["03001", "35002"]
    assert out["income"].tolist() == pytest.approx(
        [30000.0 / 1.0181179, 70000.0 / 1.0181179]
    )
    same = val.resstock_household_incomes(path, dollar_factor=1.0)
    assert same["income"].tolist() == [30000.0, 70000.0]
    assert out["occupants"].tolist() == [2, 10]
    assert out["tenure_group"].tolist() == ["owner", "renter"]
    assert out["building_group"].tolist() == ["detached", "large_multi"]


def test_replicate_ratio_gives_the_standard_error_of_the_replicates():
    t = pd.DataFrame(
        {"g": ["a"] * 4, "x": [1.0, 2.0, 3.0, 4.0], "weight": [1.0, 1.0, 1.0, 1.0]}
    )
    t["rw1"] = [2.0, 1.0, 1.0, 1.0]
    t["rw2"] = [1.0, 1.0, 1.0, 2.0]
    out = val.replicate_ratio(t, "g", "x", factor=0.5)
    est = 2.5
    r1 = (2 * 1 + 2 + 3 + 4) / 5
    r2 = (1 + 2 + 3 + 2 * 4) / 5
    expected = (0.5 * ((r1 - est) ** 2 + (r2 - est) ** 2)) ** 0.5
    assert out.loc[0, "estimate"] == pytest.approx(est)
    assert out.loc[0, "se"] == pytest.approx(expected)


def test_replicate_ratio_leaves_out_missing_values():
    t = pd.DataFrame({"g": ["a", "a", "a"], "x": [1.0, None, 3.0], "weight": 1.0})
    t["rw1"] = 1.0
    out = val.replicate_ratio(t, "g", "x")
    assert out.loc[0, "estimate"] == pytest.approx(2.0)
    assert out.loc[0, "sample"] == 2


def test_bootstrap_ratio_is_the_ratio_and_varies_with_the_units():
    t = pd.DataFrame(
        {
            "g": ["a"] * 6,
            "u": [1, 2, 3, 4, 5, 6],
            "n": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "d": 1.0,
        }
    )
    out = val.bootstrap_ratio(t, "g", "u", "n", "d", draws=300, seed=1)
    assert out.loc[0, "estimate"] == pytest.approx(1 / 3)
    assert 0.05 < out.loc[0, "se"] < 0.3


def test_read_pums_households_accepts_renamed_columns():
    import io

    text = (
        "SERIALNO,PUMA,TYPEHUGQ,WGTP,NP,TEN,BLD,YRBLT,BDSP,HFL,ELEFP,ELEP,GASFP,GASP,"
        "FULFP,FULP,HINCP,ADJINC,ADJHSG\n"
        "1,03001,1,20,2,1,2,5,3,1,3,100,4,50,3,,60000,1000000,1000000\n"
    )
    out = val.read_pums_households(io.StringIO(text))
    assert out["income"].tolist() == [60000.0]
    assert out["year_built"].tolist() == [5]


def test_log_cost_difference_recovers_the_difference_and_checks_inputs():
    rng = np.random.default_rng(2)
    n = 600
    df = pd.DataFrame(
        {"g": rng.choice(["a", "b", "c"], n), "x": rng.normal(size=n), "w": 1.0}
    )
    df["y"] = np.exp(2.0 + 0.3 * df["x"] + np.where(df["g"] == "b", 0.2, 0.0))
    reps = []
    for i in range(20):
        df[f"r{i}"] = np.where(np.arange(n) % 20 == i, 0.0, 1.0)
        reps.append(f"r{i}")
    out = val.log_cost_difference(df, "y", "g", "a", ["x"], "w", reps)
    by = out.set_index("g")
    assert by.loc["b", "difference_pct"] == pytest.approx(
        100 * (np.exp(0.2) - 1), abs=0.5
    )
    assert abs(by.loc["c", "difference_pct"]) < 1.0
    assert by.loc["b", "households"] > 100 and by["se_log"].gt(0).all()
    with pytest.raises(ValueError):
        val.log_cost_difference(df, "y", "g", "z", ["x"], "w", reps)
    with pytest.raises(ValueError):
        val.log_cost_difference(df.assign(y=-1.0), "y", "g", "a", ["x"], "w", reps)
