"""Tests of the calibration of the income to the Census table and of the burden."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import justice_distributive as jd


def _counts(values):
    return pd.DataFrame([values], index=["a"])


def test_bin_medians_uses_positive_incomes_and_the_share_without_income():
    income = pd.Series([-10.0, 0.0, 2000.0, 6000.0, 12000.0, 14000.0, 250000.0])
    medians, share = jd.bin_medians(income, pd.Series(1.0, index=income.index))
    assert medians[0] == 2000.0
    assert share == pytest.approx(0.5)
    assert medians[1] == 12000.0
    assert medians[2] == 0.5 * (15000.0 + 20000.0)
    assert medians[-1] == 250000.0


def test_calibration_reproduces_the_table_and_keeps_the_order():
    n = 10
    dwellings = pd.DataFrame(
        {
            "GEOID": "a",
            "building_id": np.arange(n),
            "weight": np.linspace(1.0, 3.0, n),
            "income": np.arange(n) * 1000.0 + 1.0,
        }
    )
    counts = _counts([30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0] + [0.0] * 6)
    medians = np.arange(16) * 10000.0 + 5000.0
    out = jd.calibrate_incomes(dwellings, counts, medians, 0.0)
    merged = out.merge(dwellings[["building_id", "weight"]], on="building_id")
    merged["w"] = merged["weight"] * merged["fraction"]
    assert out.groupby("building_id")["fraction"].sum().tolist() == pytest.approx(
        [1.0] * n
    )
    by_income = merged.groupby("income")["w"].sum()
    assert by_income[5000.0] / by_income.sum() == pytest.approx(0.6)
    assert by_income[95000.0] / by_income.sum() == pytest.approx(0.4)
    first = merged.sort_values("building_id").groupby("building_id")["income"].max()
    assert first.is_monotonic_increasing


def test_calibration_marks_the_households_without_income():
    dwellings = pd.DataFrame(
        {
            "GEOID": "a",
            "building_id": [1, 2, 3, 4],
            "weight": 1.0,
            "income": [1.0, 2.0, 3.0, 4.0],
        }
    )
    counts = _counts([4.0] + [0.0] * 15)
    out = jd.calibrate_incomes(dwellings, counts, np.full(16, 5000.0), 0.5)
    assert sorted(out["income"].unique()) == [1.0, 5000.0]
    assert out.loc[out["income"] == 1.0, "fraction"].sum() == pytest.approx(2.0)


def test_calibration_leaves_out_tracts_without_households_in_the_table():
    dwellings = pd.DataFrame(
        {"GEOID": ["a", "b"], "building_id": [1, 2], "weight": 1.0, "income": 1.0}
    )
    counts = pd.DataFrame([[1.0] + [0.0] * 15, [0.0] * 16], index=["a", "b"])
    out = jd.calibrate_incomes(dwellings, counts, np.full(16, 5.0), 0.0)
    assert out["GEOID"].unique().tolist() == ["a"]


def test_energy_burden_counts_households_without_income_as_burdened():
    rows = pd.DataFrame(
        {
            "GEOID": ["a", "a", "a", "b"],
            "bill": [100.0, 100.0, 100.0, 100.0],
            "income": [1.0, 1000.0, 5000.0, 1500.0],
            "weight": [1.0, 1.0, 2.0, 1.0],
        }
    )
    out = jd.energy_burden(rows, thresholds=(0.06, 0.10)).set_index("GEOID")
    assert out.loc["a", "over_6"] == pytest.approx(0.5)
    assert out.loc["a", "over_10"] == pytest.approx(0.25)
    assert out.loc["b", "over_6"] == 1.0
    assert out.loc["b", "over_10"] == 0.0
    higher = jd.energy_burden(rows, thresholds=(0.06,), bill_factor=2.0)
    assert higher.set_index("GEOID").loc["a", "over_6"] == pytest.approx(0.5)
    assert out.loc["a", "households"] == 4.0


def test_sample_bin_counts_stays_near_the_estimate_and_is_not_negative():
    rng = np.random.default_rng(1)
    estimate = np.full((2000, 2), 100.0)
    moe = np.full((2000, 2), 16.45)
    draw = jd.sample_bin_counts(estimate, moe, rng)
    assert draw.min() >= 0.0
    assert draw.mean() == pytest.approx(100.0, abs=1.0)
    assert draw.std() == pytest.approx(10.0, rel=0.1)


def test_extra_spread_combines_the_coefficients_of_variation():
    c = jd.extra_spread_cv(0.5, 0.3)
    assert (1 + 0.3**2) * (1 + c**2) == pytest.approx(1 + 0.5**2)
    assert jd.extra_spread_cv(0.2, 0.3) == 0.0


def test_coefficient_of_variation_is_weighted():
    out = jd.coefficient_of_variation(pd.Series([1.0, 3.0]), pd.Series([1.0, 1.0]))
    assert out == pytest.approx(0.5)


def test_burden_probability_spread_keeps_the_mean_and_widens_the_tail():
    bill = np.array([1000.0, 1000.0, 1000.0])
    income = np.array([40000.0, 10000.0, 1.0])
    exact = jd.burden_probability(bill, income, 0.06)
    assert exact.tolist() == [0.0, 1.0, 1.0]
    spread = jd.burden_probability(bill, income, 0.06, spread_cv=0.4)
    assert 0.0 < spread[0] < 0.1
    assert 0.8 < spread[1] < 1.0
    assert spread[2] == 1.0
    assert (
        jd.burden_probability(np.array([0.0]), np.array([5000.0]), 0.06, 0.4)[0] == 0.0
    )


def test_burden_probability_matches_a_simulation_of_the_factor():
    rng = np.random.default_rng(3)
    cv = 0.35
    sigma = np.sqrt(np.log(1 + cv**2))
    factor = rng.lognormal(-(sigma**2) / 2, sigma, 400000)
    bill, income = 2000.0, 30000.0
    simulated = float(np.mean(bill * factor > 0.10 * income))
    analytic = jd.burden_probability(np.array([bill]), np.array([income]), 0.10, cv)[0]
    assert analytic == pytest.approx(simulated, abs=0.005)


def test_poverty_line_uses_the_threshold_of_the_size_and_caps_at_nine():
    out = jd.poverty_line(np.array([1, 2, 9, 15])).tolist()
    assert out == [12784.0, 16247.0, 51393.0, 51393.0]


def test_residual_poverty_counts_the_households_below_the_line_after_energy():
    rows = pd.DataFrame(
        {
            "GEOID": "a",
            "bill": [3000.0, 500.0, 3000.0, 3000.0],
            "income": [14000.0, 14000.0, 40000.0, 1.0],
            "size": [1, 1, 1, 1],
            "weight": 1.0,
        }
    )
    out = jd.residual_poverty(rows, median_cost=1000.0).iloc[0]
    assert out["poor_before_energy"] == pytest.approx(0.25)
    assert out["poor_residual"] == pytest.approx(0.5)
    assert out["poor_highcost"] == pytest.approx(0.5)
    first = (12784.0 - 11000.0) / 12784.0
    last = (12784.0 - (1.0 - 3000.0)) / 12784.0
    assert out["depth_highcost"] == pytest.approx((first + last) / 2)
    scaled = jd.residual_poverty(rows, median_cost=1000.0, bill_factor=2.0).iloc[0]
    assert scaled["poor_residual"] >= out["poor_residual"]


def test_residual_poverty_weights_persons_by_household_size():
    rows = pd.DataFrame(
        {
            "GEOID": "a",
            "bill": [100.0, 100.0],
            "income": [1000.0, 90000.0],
            "size": [1, 3],
            "weight": 1.0,
        }
    )
    out = jd.residual_poverty(rows, median_cost=0.0).iloc[0]
    assert out["poor_before_energy"] == pytest.approx(0.5)
    assert out["poor_before_energy_persons"] == pytest.approx(0.25)


def test_thermal_underdemand_flags_below_the_cutoffs_and_skips_no_norm():
    out = jd.thermal_underdemand(
        pd.Series([40.0, 60.0, 95.0, 5.0]), pd.Series([100.0, 100.0, 100.0, 0.0])
    )
    assert out["below_50"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert out["below_75"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert out["below_90"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert np.isnan(out["ratio"].iloc[3])


def test_resampled_ratios_gives_the_weighted_share_and_a_valid_interval():
    n = 60
    table = pd.DataFrame(
        {
            "GEOID": ["a"] * n + ["b"] * n,
            "building_id": list(range(n)) * 2,
            "weight": 1.0,
            "flag": [1.0, 0.0] * (n // 2) + [1.0] * n,
        }
    )
    out = jd.resampled_ratios(table, {"share": ("flag", None)}, draws=300).set_index(
        "GEOID"
    )
    assert out.loc["a", "share"] == pytest.approx(0.5)
    assert out.loc["a", "share_low"] < 0.5 < out.loc["a", "share_high"]
    assert out.loc["b", ["share", "share_low", "share_high"]].tolist() == [
        1.0,
        1.0,
        1.0,
    ]


def test_resampled_ratios_keeps_the_rows_of_a_dwelling_together_and_uses_ratios():
    table = pd.DataFrame(
        {
            "GEOID": "a",
            "building_id": [1, 1, 2],
            "weight": [0.5, 0.5, 1.0],
            "hours": [10.0, 10.0, 0.0],
            "flag": [1.0, 1.0, 0.0],
        }
    )
    out = jd.resampled_ratios(
        table, {"depth": ("hours", "flag")}, draws=20, seed=1
    ).iloc[0]
    assert out["depth"] == pytest.approx(10.0)


def test_cost_level_orders_now_then_at_the_limit_then_never():
    now = np.array([1, 1, 0, 0])
    ever = np.array([1, 0, 1, 0])
    assert jd.cost_level(now, ever).tolist() == [2, 2, 1, 0]


def test_comfort_level_thresholds_are_strict_and_underdemand_is_severe():
    norm = np.full(6, 100.0)
    cur = np.full(6, 100.0)
    out = np.array([0.20, 0.2001, 0.03, 0.0301, 0.0, 0.0])
    cur[5] = 49.9
    assert jd.comfort_level(out, cur, norm).tolist() == [1, 2, 0, 1, 0, 2]
    cur[5] = 50.0
    assert jd.comfort_level(out, cur, norm).tolist()[5] == 0


def test_comfort_level_does_not_flag_underdemand_without_normative_energy():
    level = jd.comfort_level(np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert level.tolist() == [0]


def test_comfort_level_uses_the_arguments_for_other_thresholds():
    level = jd.comfort_level(
        np.array([0.07]),
        np.array([100.0]),
        np.array([100.0]),
        severe_hours=0.06,
        moderate_hours=0.01,
    )
    assert level.tolist() == [2]


def test_load_score_points_and_counting_rule():
    cost = np.array([2, 2, 0, 1, 2, 1, 0, 0])
    comfort = np.array([2, 0, 2, 2, 1, 0, 1, 0])
    out = jd.load_score(cost, comfort)
    assert out["score"].round(6).tolist() == [1.0, 0.6, 0.4, 0.6, 0.8, 0.2, 0.2, 0.0]
    assert out["counted"].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert (out["cost_points"] + out["comfort_points"]).tolist() == pytest.approx(
        out["score"].tolist()
    )


def test_load_score_changes_with_weights_and_level_fractions():
    cost, comfort = np.array([2, 1]), np.array([0, 2])
    half = jd.load_score(cost, comfort, cost_weight=0.5, comfort_weight=0.5)
    assert half["score"].tolist() == pytest.approx([0.5, 0.5 / 3 + 0.5])
    quarter = jd.load_score(cost, comfort, at_limit_fraction=0.25)
    assert quarter["score"].tolist()[1] == pytest.approx(0.6 * 0.25 + 0.4)


def test_load_score_rejects_bad_weights_and_levels():
    with pytest.raises(ValueError, match="add up to 1"):
        jd.load_score(np.array([0]), np.array([0]), cost_weight=0.7)
    with pytest.raises(ValueError, match="levels"):
        jd.load_score(np.array([3]), np.array([0]))


def _load_table(cost, comfort, geoid="a", low_income=0.0, weight=1.0):
    t = jd.load_score(np.asarray(cost), np.asarray(comfort))
    t["GEOID"] = geoid
    t["building_id"] = np.arange(len(t))
    t["weight"] = weight
    t["cost"], t["comfort"], t["low_income"] = cost, comfort, low_income
    return t


def test_tract_load_reproduces_the_worked_example_of_ten_households():
    cost = [2, 2, 0, 1, 2, 1, 0, 0, 0, 0]
    comfort = [2, 0, 2, 2, 1, 0, 1, 0, 0, 0]
    row = jd.tract_load(_load_table(cost, comfort), draws=50).iloc[0]
    assert row["share_counted"] == pytest.approx(0.5)
    assert row["mean_score_counted"] == pytest.approx(0.68)
    assert row["load_value"] == pytest.approx(0.34)
    assert row["load_value"] == pytest.approx(
        row["share_counted"] * row["mean_score_counted"]
    )
    assert row["severe_share"] == pytest.approx(0.4)
    assert row["only_cost"] == pytest.approx(0.2)
    assert row["only_comfort"] == pytest.approx(0.2)
    assert row["both"] == pytest.approx(0.1)
    assert row["only_cost"] + row["only_comfort"] + row["both"] == pytest.approx(
        row["share_counted"]
    )
    assert row["at_limit_share"] == pytest.approx(0.1)
    assert row["moderate_share"] == pytest.approx(0.1)
    assert row["buildings"] == 10
    assert bool(row["few_buildings"]) is True


def test_tract_load_with_no_counted_household_is_zero_and_has_no_mean():
    row = jd.tract_load(_load_table([1, 0, 0], [1, 0, 0]), draws=20).iloc[0]
    assert row["load_value"] == 0.0
    assert row["share_counted"] == 0.0
    assert np.isnan(row["mean_score_counted"])


def test_tract_load_weights_the_households_and_keeps_the_interval_ordered():
    t = _load_table([2, 0, 0, 0], [0, 0, 0, 0])
    t["weight"] = [3.0, 1.0, 1.0, 1.0]
    t["low_income"] = [1.0, 0.0, 0.0, 0.0]
    row = jd.tract_load(t, draws=100, min_buildings=2).iloc[0]
    assert row["share_counted"] == pytest.approx(0.5)
    assert row["load_value"] == pytest.approx(0.3)
    assert row["low_income_counted"] == pytest.approx(1.0)
    assert row["load_value_low"] <= row["load_value"] <= row["load_value_high"]
    assert bool(row["few_buildings"]) is False


def test_tract_load_returns_one_row_per_tract():
    a = _load_table([2, 0], [0, 0], geoid="a")
    b = _load_table([0, 0], [2, 2], geoid="b")
    out = jd.tract_load(pd.concat([a, b], ignore_index=True), draws=20)
    assert out["GEOID"].tolist() == ["a", "b"]
    assert out["share_counted"].tolist() == pytest.approx([0.5, 1.0])


def test_weighted_quantiles_interpolate_and_respect_the_weights():
    v = np.array([1.0, 2.0, 3.0])
    assert jd.weighted_quantiles(v, np.ones(3), np.array([0.5, 0.0, 1.0])).tolist() == [
        2.0,
        1.0,
        3.0,
    ]
    heavy = jd.weighted_quantiles(v, np.array([1.0, 1.0, 8.0]), np.array([0.5]))
    assert heavy[0] > 2.5


def test_map_income_by_quantile_keeps_order_and_takes_the_target_distribution():
    native = np.array([30.0, 10.0, 20.0, 40.0])
    target = np.array([100.0, 200.0, 300.0, 400.0])
    new = jd.map_income_by_quantile(native, np.ones(4), target, np.ones(4))
    assert new.tolist() == [300.0, 100.0, 200.0, 400.0]
    assert np.argsort(new).tolist() == np.argsort(native).tolist()


def test_map_income_by_quantile_gives_tied_incomes_the_same_value():
    native = np.array([5.0, 5.0, 9.0, 9.0])
    new = jd.map_income_by_quantile(native, np.ones(4), np.arange(1.0, 5.0), np.ones(4))
    assert new[0] == new[1] and new[2] == new[3] and new[0] < new[2]


def test_load_measures_match_the_tract_value_without_resampling():
    cost = np.array([2, 2, 0, 1, 2, 1, 0, 0, 0, 0])
    comfort = np.array([2, 0, 2, 2, 1, 0, 1, 0, 0, 0])
    t = _load_table(cost, comfort)
    m = jd.load_measures(t)
    row = jd.tract_load(t, draws=30).iloc[0]
    for name in m.index:
        assert m[name] == pytest.approx(row[name])
    assert m["load_value"] == pytest.approx(0.34)


def test_price_factor_ratio_and_missing_year():
    table = pd.DataFrame({"year": [2024, 2026], "index_value": [300.0, 330.0]})
    assert jd.price_factor(table, 2024, 2026) == pytest.approx(1.1)
    with pytest.raises(ValueError, match="2030"):
        jd.price_factor(table, 2024, 2030)


def test_residual_poverty_line_factor_moves_the_line():
    rows = pd.DataFrame(
        {
            "GEOID": "a",
            "bill": [0.0],
            "income": [14000.0],
            "size": [1],
            "weight": 1.0,
        }
    )
    base = jd.residual_poverty(rows, 1.0)
    higher = jd.residual_poverty(rows, 1.0, line_factor=1.2)
    assert base.loc[0, "poor_residual"] == 0.0
    assert higher.loc[0, "poor_residual"] == 1.0


def test_fuel_income_factors_move_the_fuel_to_the_survey_ratio():
    inc = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    fuel = pd.Series(
        ["natural_gas", "natural_gas", "propane", "propane", "wood", "wood"]
    )
    w = pd.Series(1.0, index=inc.index)
    survey = pd.Series([10.0, 10.0, 8.0, 8.0, 5.0, 5.0])
    out = jd.fuel_income_factors(inc, fuel, w, survey, fuel, w)
    assert out.round(3).tolist() == [1.0, 1.0, 0.8, 0.8, 0.5, 0.5]
    only_propane = jd.fuel_income_factors(
        inc, fuel, w, survey, fuel, w, fuels=("propane",)
    )
    assert only_propane.tolist() == [1.0, 1.0, 0.8, 0.8, 1.0, 1.0]


def test_fuel_income_factors_need_the_fuel_in_both_sources():
    inc = pd.Series([10.0, 10.0])
    fuel = pd.Series(["natural_gas", "propane"])
    w = pd.Series(1.0, index=inc.index)
    with pytest.raises(ValueError, match="wood"):
        jd.fuel_income_factors(inc, fuel, w, inc, fuel, w)


def _relief_table():
    return pd.DataFrame(
        {
            "GEOID": ["a", "b", "c", "d", "a", "b", "c", "d"],
            "variant": ["n"] * 4 + ["c"] * 4,
            "relief": [0.1, 0.2, 0.3, -0.05, 0.01, 0.02, 0.0, 0.03],
        }
    )


def test_scale_relief_is_common_to_the_group_and_flags_the_worsened():
    out = jd.scale_relief(_relief_table())
    n = out[out["variant"] == "n"].set_index("GEOID")
    assert n["scale_rank"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0, 0.0])
    assert bool(n.loc["d", "worsened"]) and n.loc["d", "relief_clipped"] == 0.0
    assert n["scale_rank"].between(0, 1).all()


def test_scale_relief_keeps_the_pools_apart_and_zero_relief_is_zero():
    out = jd.scale_relief(_relief_table())
    c = out[out["variant"] == "c"].set_index("GEOID")
    assert c.loc["c", "scale_rank"] == 0.0 and bool(c.loc["c", "no_relief"])
    assert c.loc["d", "scale_rank"] == 1.0


def test_scale_relief_excludes_tracts_and_controls_with_the_percentile():
    out = jd.scale_relief(_relief_table(), exclude={"c"})
    assert out.loc[out["GEOID"] == "c", "scale_rank"].isna().all()
    assert out["scale_p99"].dropna().max() <= 1.0


def test_scale_relief_errors():
    with pytest.raises(KeyError):
        jd.scale_relief(_relief_table().drop(columns="relief"))
    with pytest.raises(ValueError):
        jd.scale_relief(_relief_table().iloc[:1])
