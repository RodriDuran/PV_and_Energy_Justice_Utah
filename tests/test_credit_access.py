"""Tests of the probability of getting a home improvement loan."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import credit_access as ca


def _records(n_per_tract: int = 60, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for tract, extra in (("49035100100", 0.0), ("49035100200", 0.25)):
        income = rng.choice([30.0, 70.0, 120.0], size=n_per_tract)
        base = np.where(income < 50, 0.5, np.where(income < 100, 0.25, 0.15))
        denied = rng.random(n_per_tract) < base + extra
        rows.append(
            pd.DataFrame(
                {
                    "action_taken": np.where(denied, 3, 1),
                    "income": income,
                    "census_tract": float(tract),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_decided_applications_keeps_decisions_and_pads_the_tract():
    raw = _records()
    raw.loc[0, "action_taken"] = 4
    raw.loc[1, "income"] = np.nan
    out = ca.decided_applications(raw)
    assert len(out) == len(raw) - 2
    assert out["tract"].str.len().eq(11).all()
    assert out["income_class"].between(0, len(ca.INCOME_BREAKS)).all()


def test_denial_rate_falls_with_income_and_interval_contains_it():
    apps = ca.decided_applications(_records(400))
    table = ca.denial_by_income_class(apps)
    rates = table["rate"].dropna().to_numpy()
    assert rates[0] > rates[-1]
    full = table.dropna()
    assert ((full["lower"] <= full["rate"]) & (full["rate"] <= full["upper"])).all()


def test_tract_effect_is_shrunk_and_has_the_right_sign():
    apps = ca.decided_applications(_records(60))
    rates = ca.denial_by_income_class(apps)
    out = ca.tract_denial_effect(apps, rates).set_index("tract")
    assert out.loc["49035100200", "effect"] > out.loc["49035100100", "effect"]
    # the shrunk effect is never larger than the raw excess in absolute value
    assert (out["effect"].abs() <= out["excess_rate"].abs() + 1e-12).all()
    assert out.attrs["tau2"] >= 0.0


def test_tract_with_few_applications_gets_no_effect():
    apps = ca.decided_applications(_records(60))
    rates = ca.denial_by_income_class(apps)
    out = ca.tract_denial_effect(apps, rates, min_applications=10_000)
    assert (out["effect"] == 0.0).all()


def test_denial_probability_adds_the_effect_and_clips():
    rates = pd.DataFrame(
        {
            "income_class": [0, 1],
            "income_from": [0.0, 50_000.0],
            "income_to": [50_000.0, np.inf],
            "rate": [0.5, 0.97],
        }
    )
    eff = pd.DataFrame({"tract": ["a"], "effect": [0.2]})
    p = ca.denial_probability([10_000, 90_000], ["a", "a"], rates, eff)
    assert p[0] == pytest.approx(0.7)
    assert p[1] == pytest.approx(0.995)


def test_move_effect_weights_by_occupied_dwellings():
    eff = pd.DataFrame({"tract": ["a", "b"], "effect": [0.0, 0.4]})
    cross = pd.DataFrame(
        {
            "GEOID_TRACT_10": ["a", "b", "b"],
            "GEOID_TRACT_20": ["x", "x", "y"],
            "occupied_units": [300.0, 100.0, 50.0],
        }
    )
    out = ca.move_effect_to_2020_tracts(eff, cross).set_index("tract")["effect"]
    assert out["x"] == pytest.approx(0.1)
    assert out["y"] == pytest.approx(0.4)


def test_draw_approval_is_reproducible_and_follows_the_probability():
    p = np.full(20_000, 0.3)
    first = ca.draw_approval(p, seed=5)
    assert (first == ca.draw_approval(p, seed=5)).all()
    assert first.mean() == pytest.approx(0.7, abs=0.02)
    assert not ca.draw_approval(np.array([np.nan]), seed=1)[0]
