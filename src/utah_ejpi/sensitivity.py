"""Comparison of the tract values of a run with the ones of a reference run.

Used by the sensitivity of the results to the inputs that are not verified: each
input is changed, the chain is run again and the tract values (load, relief) are
compared with the central ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["change_summary", "top_share_overlap"]


def top_share_overlap(
    reference: np.ndarray, other: np.ndarray, share: float = 0.2
) -> float:
    """Share of the top group of ``reference`` that stays in the top group of ``other``.

    The top group is the ``share`` of the tracts with the highest value (ties broken by
    position). A value of 1 means that the group does not change.

    Parameters
    ----------
    reference, other : numpy.ndarray
        Value of the same tracts in the reference run and in the changed run.
    share : float
        Share of the tracts of the top group, in (0, 1).

    Returns
    -------
    float
        Share between 0 and 1 of the tracts of the group of ``reference`` that are
        also in the group of ``other``.

    Raises
    ------
    ValueError
        If the arrays differ in length, are empty or ``share`` is not in (0, 1).

    Examples
    --------
    >>> top_share_overlap(np.array([5.0, 4, 3, 2, 1]), np.array([1.0, 4, 5, 2, 3]), 0.4)
    0.5
    """
    a = np.asarray(reference, float)
    b = np.asarray(other, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("the two arrays must have the same non-zero length.")
    if not 0.0 < share < 1.0:
        raise ValueError("share must be in (0, 1).")
    k = max(1, int(round(share * a.size)))
    first = set(np.argsort(-a, kind="stable")[:k])
    second = set(np.argsort(-b, kind="stable")[:k])
    return len(first & second) / k


def change_summary(
    reference: pd.Series, other: pd.Series, share: float = 0.2
) -> dict[str, float]:
    """Size of the change of a tract value between a reference run and a changed run.

    Parameters
    ----------
    reference, other : pandas.Series
        Value by tract (index = tract identifier) of the two runs. Only the tracts
        with a value in both are compared.
    share : float
        Share of the tracts of the top group (see :func:`top_share_overlap`).

    Returns
    -------
    dict
        ``tracts`` compared, ``median_abs_change`` and ``max_abs_change`` of the value,
        ``median_change`` (signed), ``rank_correlation`` (Spearman) and
        ``top_overlap`` (share of the top group that stays).

    Examples
    --------
    >>> a = pd.Series([1.0, 2, 3, 4, 5], index=list("abcde"))
    >>> change_summary(a, a + 0.5)["median_abs_change"]
    0.5
    """
    both = pd.concat([reference, other], axis=1, join="inner").dropna()
    both.columns = ["reference", "other"]
    delta = both["other"] - both["reference"]
    rank = both["reference"].rank().corr(both["other"].rank())
    return {
        "tracts": float(len(both)),
        "median_abs_change": float(delta.abs().median()),
        "max_abs_change": float(delta.abs().max()),
        "median_change": float(delta.median()),
        "rank_correlation": float(rank),
        "top_overlap": top_share_overlap(
            both["reference"].to_numpy(), both["other"].to_numpy(), share
        ),
    }
