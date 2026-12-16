"""Tests of the comparison of runs (no Internet)."""

import numpy as np
import pandas as pd
import pytest

from utah_ejpi.sensitivity import change_summary, top_share_overlap


def test_overlap_is_one_without_change_and_zero_when_reversed():
    a = np.arange(10.0)
    assert top_share_overlap(a, a, 0.2) == 1.0
    assert top_share_overlap(a, -a, 0.2) == 0.0


def test_overlap_counts_the_tracts_that_stay():
    a = np.array([5.0, 4, 3, 2, 1])
    b = np.array([1.0, 4, 5, 2, 3])
    assert top_share_overlap(a, b, 0.4) == 0.5


def test_overlap_validates_arguments():
    with pytest.raises(ValueError):
        top_share_overlap(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        top_share_overlap(np.ones(3), np.ones(3), 1.0)
    with pytest.raises(ValueError):
        top_share_overlap(np.array([]), np.array([]))


def test_change_summary_of_a_shift_and_of_missing_tracts():
    a = pd.Series([1.0, 2, 3, 4, 5], index=list("abcde"))
    out = change_summary(a, a + 0.5)
    assert out["median_abs_change"] == 0.5 and out["max_abs_change"] == 0.5
    assert out["rank_correlation"] == pytest.approx(1.0) and out["top_overlap"] == 1.0
    partial = change_summary(a, (a + 1.0).drop("e"))
    assert partial["tracts"] == 4.0
