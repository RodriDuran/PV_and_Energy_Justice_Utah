"""Benefit, neutral or cost label of each tract, with its probability.

The label follows the classification of the change of the bill by tract of Edwards et
al. (2023) (``edwards2023_heat_pump_inequities``): a tract is "benefit" when at least
a given share of the simulations gives a lower bill (a positive saving) for the mean
household of the tract, "cost" when at least that share gives a higher one, and
"neutral" otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["combine_scenario_labels", "tract_label"]


def tract_label(
    table: pd.DataFrame,
    value: str = "value",
    weight: str = "weight",
    tract: str = "GEOID",
    draws: int = 100,
    seed: int = 0,
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Weighted mean of a saving by tract, its probability and its label.

    The simulations resample the dwellings of each tract with replacement, with equal
    probability, as :func:`utah_ejpi.justice_distributive.resampled_ratios` does. In
    each draw the weighted mean of ``value`` of the tract is computed.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per dwelling with the tract, the value (positive is a saving) and the
        weight.
    value, weight, tract : str
        Names of the columns.
    draws : int
        Number of resamples of the dwellings of each tract.
    seed : int
        Seed of the random generator.
    threshold : float
        Share of the draws needed for a "benefit" or a "cost" label.

    Returns
    -------
    pandas.DataFrame
        One row per tract: ``dwellings``, ``mean``, ``share_positive`` (share of the
        weight of dwellings with a positive value), ``probability_benefit`` (share of
        the draws with a positive mean), ``probability_cost`` (share of the draws with
        a negative mean), ``spread`` (standard deviation of the value between
        dwellings, weighted) and ``label`` (``"benefit"``, ``"neutral"`` or ``"cost"``).

    Raises
    ------
    ValueError
        If ``draws`` is lower than 1 or ``threshold`` is not in (0.5, 1].

    References
    ----------
    edwards2023_heat_pump_inequities

    Examples
    --------
    >>> t = pd.DataFrame(
    ...     {"GEOID": ["a"] * 4 + ["b"] * 4,
    ...      "value": [5.0, 6, 7, 8, -10, 10, -10, 10], "weight": 1.0}
    ... )
    >>> tract_label(t, draws=50)[["GEOID", "label"]].to_dict("records")
    [{'GEOID': 'a', 'label': 'benefit'}, {'GEOID': 'b', 'label': 'neutral'}]
    """
    if draws < 1:
        raise ValueError("draws must be at least 1.")
    if not 0.5 < threshold <= 1.0:
        raise ValueError("threshold must be in (0.5, 1].")
    rng = np.random.default_rng(seed)
    rows = []
    for geoid, group in table.groupby(tract, sort=True):
        v = group[value].to_numpy(float)
        w = group[weight].to_numpy(float)
        keep = np.isfinite(v) & np.isfinite(w) & (w > 0)
        v, w = v[keep], w[keep]
        n = len(v)
        if n == 0:
            continue
        mean = float(np.average(v, weights=w))
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
        sums = counts @ (v * w)
        masses = counts @ w
        means = np.divide(sums, masses, out=np.full(draws, np.nan), where=masses > 0)
        means = means[np.isfinite(means)]
        benefit = float(np.mean(means > 0)) if len(means) else np.nan
        cost = float(np.mean(means < 0)) if len(means) else np.nan
        if benefit >= threshold:
            label = "benefit"
        elif cost >= threshold:
            label = "cost"
        else:
            label = "neutral"
        rows.append(
            {
                tract: geoid,
                "dwellings": n,
                "mean": mean,
                "share_positive": float(w[v > 0].sum() / w.sum()),
                "probability_benefit": benefit,
                "probability_cost": cost,
                "spread": float(np.sqrt(np.average((v - mean) ** 2, weights=w))),
                "label": label,
            }
        )
    return pd.DataFrame(rows)


def combine_scenario_labels(
    tables: list[pd.DataFrame], tract: str = "GEOID", threshold: float = 0.9
) -> pd.DataFrame:
    """Label of each tract over several scenarios taken with the same weight.

    Each table is the output of :func:`tract_label` for one scenario (for example one
    realization rate and one cost level). The probabilities are the mean of the
    probabilities of the scenarios, so a tract is "benefit" only when it is so with at
    least ``threshold`` of the weight of all of them.

    Parameters
    ----------
    tables : list of pandas.DataFrame
        Outputs of :func:`tract_label`, one per scenario, with the same tracts.
    tract : str
        Name of the tract column.
    threshold : float
        Share of the weight of the scenarios needed for a "benefit" or a "cost" label.

    Returns
    -------
    pandas.DataFrame
        One row per tract: ``mean`` (mean over the scenarios), ``min_mean`` and
        ``max_mean`` (the extremes between scenarios), ``probability_benefit``,
        ``probability_cost``, ``label`` and, when the tables carry it,
        ``share_positive`` (mean over the scenarios of the share of dwellings with a
        positive value).

    Raises
    ------
    ValueError
        If ``tables`` is empty or ``threshold`` is not in (0.5, 1].

    Examples
    --------
    >>> a = pd.DataFrame({"GEOID": ["x"], "mean": [5.0],
    ...                   "probability_benefit": [1.0], "probability_cost": [0.0]})
    >>> b = a.assign(mean=-3.0, probability_benefit=0.0, probability_cost=1.0)
    >>> combine_scenario_labels([a, b])["label"].tolist()
    ['neutral']
    """
    if not tables:
        raise ValueError("tables must have at least one scenario.")
    if not 0.5 < threshold <= 1.0:
        raise ValueError("threshold must be in (0.5, 1].")
    stacked = pd.concat(tables, ignore_index=True)
    grouped = stacked.groupby(tract, sort=True)
    out = pd.DataFrame(
        {
            "mean": grouped["mean"].mean(),
            "min_mean": grouped["mean"].min(),
            "max_mean": grouped["mean"].max(),
            "probability_benefit": grouped["probability_benefit"].mean(),
            "probability_cost": grouped["probability_cost"].mean(),
        }
    ).reset_index()
    if "share_positive" in stacked:
        out["share_positive"] = grouped["share_positive"].mean().to_numpy()
    out["label"] = np.where(
        out["probability_benefit"] >= threshold,
        "benefit",
        np.where(out["probability_cost"] >= threshold, "cost", "neutral"),
    )
    return out
