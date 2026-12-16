"""Tests of the energy insecurity model learned from RECS."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi import energy_insecurity as ei


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "renter": rng.integers(0, 2, n).astype(float),
            "building": rng.choice(
                ["detached", "attached", "small_multi", "large_multi", "mobile"], n
            ),
            "persons": rng.integers(1, 7, n).astype(float),
            "sqft": rng.uniform(600, 3000, n),
            "heat_fuel": rng.choice(["gas", "electric", "other"], n),
            "cooling": rng.integers(0, 2, n).astype(float),
            "bill": rng.uniform(300, 4000, n),
            "income": rng.uniform(5000, 150000, n),
        }
    )


def test_income_midpoint_uses_the_class_of_the_survey():
    assert ei.income_midpoint([-5, 4999, 5000, 149999, 150000]).tolist() == [
        2500.0,
        2500.0,
        6250.0,
        125000.0,
        200000.0,
    ]


def test_design_matrix_adds_income_only_when_asked():
    table = _table(10)
    assert "log_income" not in ei.design_matrix(table, False)
    assert "log_income" in ei.design_matrix(table, True)
    assert ei.design_matrix(table, False)["intercept"].eq(1.0).all()


def test_logistic_recovers_the_direction_of_the_effects():
    table = _table(4000)
    x = ei.design_matrix(table, True)
    centered = x["log_income"] - x["log_income"].mean()
    logit = -1.0 + 1.0 * table["renter"] - 0.8 * centered
    draw = np.random.default_rng(1).random(len(x))
    y = (draw < 1 / (1 + np.exp(-logit))).astype(float)
    model = ei.fit_logistic(x, y, np.ones(len(x)))
    beta = dict(zip(model["columns"], model["beta"], strict=True))
    assert beta["renter"] > 0 > beta["log_income"]
    scores = ei.cross_validated_scores(x, y, np.ones(len(x)))
    est, low, high = ei.auc_interval(y, scores, np.ones(len(x)), draws=30)
    assert 0.6 < low < est < high


def test_weighted_auc_counts_ties_as_one_half_and_handles_empty_groups():
    y = np.array([0, 1, 0, 1])
    assert ei.weighted_auc(y, np.ones(4), np.ones(4)) == pytest.approx(0.5)
    assert np.isnan(ei.weighted_auc(np.ones(3), np.arange(3), np.ones(3)))


def test_read_recs_insecurity_maps_the_codes(tmp_path):
    path = tmp_path / "recs.csv"
    pd.DataFrame(
        {
            "state_postal": ["UT", "CO"],
            "NWEIGHT": [100.0, 200.0],
            "KOWNRENT": [1, 2],
            "TYPEHUQ": [2, 5],
            "NHSLDMEM": [7, 2],
            "TOTSQFT_EN": [2000, 700],
            "FUELHEAT": [1, 5],
            "AIRCOND": [1, 0],
            "TOTALDOL": [-150.0, 900.0],
            "MONEYPY": [16, 1],
            "SCALEB": [0, 2],
            "SCALEG": [3, 0],
        }
    ).to_csv(path, index=False)
    out = ei.read_recs_insecurity(path)
    assert out["building"].tolist() == ["detached", "large_multi"]
    assert out["persons"].tolist() == [6.0, 2.0]
    assert out["heat_fuel"].tolist() == ["gas", "electric"]
    assert out["bill"].tolist() == [50.0, 900.0]
    assert out["income"].tolist() == [200000.0, 2500.0]
    assert out["basic_any"].tolist() == [0.0, 1.0]
    assert out["basic_frequent"].tolist() == [0.0, 1.0]
    assert out["unhealthy_any"].tolist() == [1.0, 0.0]
