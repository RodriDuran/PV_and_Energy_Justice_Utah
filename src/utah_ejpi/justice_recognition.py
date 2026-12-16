"""Recognition of the household: structural position by tract.

The recognition dimension describes the non-energy deprivation of the households of a
tract (unemployment, low education, disability, older persons living alone, single
mothers, crowding) with the tables of the American Community Survey. Each variable is a
proportion over the universe of its own table, with the margin of error that the
Census Bureau publishes. The score of the tract is the mean of the percentile ranks of
its variables; the uncertainty comes from repeating the score with the proportions
redrawn within their margins of error (``census2020_acs_handbook``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utah_ejpi import utils

__all__ = [
    "proportion_with_moe",
    "percentile_rank",
    "component_score",
    "draw_scores",
    "cronbach_alpha",
    "stability",
]


def proportion_with_moe(
    estimate: pd.DataFrame,
    moe: pd.DataFrame,
    numerator: list[str],
    denominator: list[str],
) -> pd.DataFrame:
    """Proportion of a group over its universe, with margin of error and quality.

    Parameters
    ----------
    estimate, moe : pandas.DataFrame
        One row per tract and one column per variable of the table (estimate and
        margin of error of the survey).
    numerator, denominator : list of str
        Variables that add up to the group and to its universe. The numerator must
        be part of the denominator.

    Returns
    -------
    pandas.DataFrame
        ``share``, ``moe`` (of the proportion), ``cv`` (coefficient of variation in
        percent), ``quality`` (``high``, ``medium``, ``low`` or ``undefined``) and
        ``universe`` (estimate of the denominator). The share is NaN where the universe
        is zero.

    Examples
    --------
    >>> est = pd.DataFrame({"a": [20.0, 0.0], "b": [100.0, 50.0]}, index=["x", "y"])
    >>> err = pd.DataFrame({"a": [10.0, 5.0], "b": [30.0, 20.0]}, index=["x", "y"])
    >>> out = proportion_with_moe(est, err, ["a"], ["b"])
    >>> out["share"].tolist(), out["quality"].tolist()
    ([0.2, 0.0], ['medium', 'undefined'])
    """
    num = estimate[numerator].sum(axis=1)
    den = estimate[denominator].sum(axis=1)
    num_moe = np.sqrt((moe[numerator] ** 2).sum(axis=1))
    den_moe = np.sqrt((moe[denominator] ** 2).sum(axis=1))
    share = (num / den).where(den > 0)
    error = utils.moe_proportion(
        num.to_numpy(), den.to_numpy(), num_moe.to_numpy(), den_moe.to_numpy()
    )
    cv = utils.coefficient_of_variation(share.to_numpy(), np.asarray(error))
    return pd.DataFrame(
        {
            "share": share,
            "moe": error,
            "cv": cv,
            "quality": utils.cv_quality(cv).to_numpy(),
            "universe": den,
        }
    )


def percentile_rank(table: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank (0 to 1) of every column among the rows; ties take the mean.

    Examples
    --------
    >>> percentile_rank(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))["a"].round(2).tolist()
    [0.33, 0.67, 1.0]
    """
    return table.rank(pct=True, method="average")


def component_score(shares: pd.DataFrame) -> pd.Series:
    """Mean of the percentile ranks of the variables of a component.

    Examples
    --------
    >>> s = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    >>> component_score(s).round(2).tolist()
    [0.67, 0.67, 0.67]
    """
    return percentile_rank(shares).mean(axis=1)


def draw_scores(
    shares: pd.DataFrame, moes: pd.DataFrame, draws: int = 100, seed: int = 0
) -> pd.DataFrame:
    """Score of each tract with the proportions redrawn within their margins of error.

    Each proportion is drawn from a normal distribution whose standard deviation is
    ``moe / 1.645`` (the margin of the survey is for 90 %), independent between
    variables and tracts, and kept between 0 and 1.

    Parameters
    ----------
    shares, moes : pandas.DataFrame
        One column per variable, one row per tract (``moes`` is the margin of error
        of the proportion).
    draws : int, default 100
        Number of repetitions.
    seed : int, default 0
        Seed of the generator.

    Returns
    -------
    pandas.DataFrame
        One row per repetition and one column per tract.

    Examples
    --------
    >>> sh = pd.DataFrame({"a": [0.1, 0.5]}, index=["x", "y"])
    >>> er = pd.DataFrame({"a": [0.0, 0.0]}, index=["x", "y"])
    >>> draw_scores(sh, er, draws=2).round(2).values.tolist()
    [[0.5, 1.0], [0.5, 1.0]]
    """
    rng = np.random.default_rng(seed)
    se = (moes / utils.ACS_Z).to_numpy()
    base = shares.to_numpy()
    out = np.empty((draws, len(shares)))
    for i in range(draws):
        noise = rng.standard_normal(base.shape)
        simulated = pd.DataFrame(
            np.clip(base + noise * np.nan_to_num(se), 0.0, 1.0),
            index=shares.index,
            columns=shares.columns,
        )
        out[i] = component_score(simulated).to_numpy()
    return pd.DataFrame(out, columns=shares.index)


def cronbach_alpha(shares: pd.DataFrame) -> float:
    """Compute the internal consistency of the variables of a component.

    It is the alpha of Cronbach of the percentile ranks of the variables.

    Examples
    --------
    >>> s = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    >>> round(cronbach_alpha(s), 2)
    1.0
    """
    ranks = percentile_rank(shares)
    k = ranks.shape[1]
    return float(k / (k - 1) * (1.0 - ranks.var().sum() / ranks.sum(axis=1).var()))


def stability(central: pd.Series, draws: pd.DataFrame) -> dict[str, float]:
    """Measure how much the repetitions agree with the central score.

    Returns
    -------
    dict
        ``rank_correlation`` (mean rank correlation of each repetition with the central
        score), ``same_quintile`` (mean share of tracts that stay in their fifth) and
        ``top_decile_kept`` (mean share of the tracts of the highest 10 % that stay in
        it).

    Examples
    --------
    >>> c = pd.Series(np.arange(20.0))
    >>> out = stability(c, pd.DataFrame([np.arange(20.0)] * 3))
    >>> out["rank_correlation"], out["same_quintile"]
    (1.0, 1.0)
    """
    fifth = pd.qcut(central, 5, labels=False, duplicates="drop")
    top = central >= central.quantile(0.9)
    corr, same, kept = [], [], []
    for _, row in draws.iterrows():
        row.index = central.index
        corr.append(central.corr(row, method="spearman"))
        same.append(
            float((pd.qcut(row, 5, labels=False, duplicates="drop") == fifth).mean())
        )
        kept.append(float((row[top] >= row.quantile(0.9)).mean()))
    return {
        "rank_correlation": float(np.mean(corr)),
        "same_quintile": float(np.mean(same)),
        "top_decile_kept": float(np.mean(kept)),
    }
