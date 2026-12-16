"""Tests of Moran's I on a small lattice (no Internet)."""

import numpy as np
import pytest
from shapely.geometry import box

from utah_ejpi.spatial import (
    benjamini_hochberg,
    global_morans_i,
    knn_weights,
    local_morans_i,
    queen_weights,
)


def _grid(n: int = 6):
    return [box(i, j, i + 1, j + 1) for j in range(n) for i in range(n)]


def test_queen_weights_of_a_grid_count_eight_neighbors_inside():
    w = queen_weights(_grid())
    assert w.shape == (36, 36)
    assert np.allclose(np.asarray(w.sum(axis=1)).ravel(), 1.0)
    inner = 2 * 6 + 2
    assert w.getrow(inner).nnz == 8 and w.getrow(0).nnz == 3


def test_queen_island_takes_its_nearest_tract():
    w = queen_weights([box(0, 0, 1, 1), box(1, 0, 2, 1), box(9, 9, 10, 10)])
    assert w.getrow(2).nnz == 1


def test_global_moran_is_high_for_a_gradient_and_near_zero_for_noise():
    w = queen_weights(_grid(10))
    gradient = np.repeat(np.arange(10.0), 10)
    assert global_morans_i(gradient, w, 199)["i"] > 0.8
    noise = np.random.default_rng(1).normal(size=100)
    result = global_morans_i(noise, w, 199, seed=3)
    assert abs(result["i"]) < 0.2 and result["p"] > 0.05


def test_local_moran_finds_a_cluster_and_adjusts_the_p_values():
    w = queen_weights(_grid(8))
    x = np.zeros(64)
    x[[0, 1, 8, 9]] = 5.0
    out = local_morans_i(x, w, 499)
    assert out.loc[[0, 1, 8, 9], "quadrant"].tolist() == ["HH"] * 4
    assert (out["p_adjusted"] >= out["p"]).all()


def test_benjamini_hochberg_matches_a_hand_calculation():
    adjusted = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert adjusted.round(3).tolist() == [0.04, 0.053, 0.053, 0.5]


def test_knn_weights_validates_k():
    with pytest.raises(ValueError):
        knn_weights(np.arange(3.0), np.zeros(3), k=3)
