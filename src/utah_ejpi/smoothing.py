"""Smoothing of the estimates of small areas toward an anchor (Fay and Herriot).

Each tract has an estimate ``y`` with a sampling variance ``v`` (from resampling the
dwellings that represent it) and an anchor ``a``, the value that the tract would have
if it behaved as the rest of the state. The model of Fay and Herriot (1979) says that
``y = a + u + e`` with ``u`` the real difference of the tract from its anchor, of
variance ``s2`` (the same for every tract), and ``e`` the sampling error, of variance
``v``. The composite estimator keeps a share of the distance to the anchor,

    center = a + w * (y - a),    w = s2 / (s2 + v),

so the tracts whose estimate is noisier (large ``v``) move more toward the anchor. The
variance ``s2`` is estimated by the method of moments from all the tracts. Only the
center moves: the interval keeps its width, as decided for the comfort gap (an interval
that shrinks with the mix does not cover the true value of a tract).

References: Fay and Herriot (1979); Rao and Molina (2015, chapter 6).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "benchmark_to_total",
    "between_variance",
    "sampling_variance",
    "shrink_to_anchor",
]

_Z_95 = 1.959964

_TRANSFORMS = {
    "none": (lambda x: x, lambda x: x),
    "log": (np.log, np.exp),
    "logit": (
        lambda x: np.log(x / (1.0 - x)),
        lambda x: 1.0 / (1.0 + np.exp(-x)),
    ),
}


def sampling_variance(
    low: np.ndarray, high: np.ndarray, z: float = _Z_95
) -> np.ndarray:
    """Variance of an estimate from the ends of its interval.

    Parameters
    ----------
    low, high : numpy.ndarray
        Ends of a symmetric interval of the level that ``z`` corresponds to.
    z : float
        Standard normal quantile of the interval (1.96 for 95 percent).

    Returns
    -------
    numpy.ndarray
        ``((high - low) / (2 z)) ** 2``.

    Examples
    --------
    >>> round(float(sampling_variance(np.array([0.0]), np.array([3.92]))[0]), 3)
    1.0
    """
    low = np.asarray(low, float)
    high = np.asarray(high, float)
    return ((high - low) / (2.0 * z)) ** 2


def between_variance(
    estimate: np.ndarray, anchor: np.ndarray, variance: np.ndarray
) -> float:
    """Variance of the real differences between the tracts and their anchors.

    Method of moments: the mean squared distance of the estimates to their anchors
    minus the mean sampling variance, not below zero. Tracts with a missing value are
    left out.

    Parameters
    ----------
    estimate, anchor, variance : numpy.ndarray
        Estimate, anchor and sampling variance of each tract.

    Returns
    -------
    float

    Examples
    --------
    >>> y, a, v = np.array([1.0, -1.0]), np.zeros(2), np.array([0.25, 0.25])
    >>> between_variance(y, a, v)
    0.75
    """
    y = np.asarray(estimate, float)
    a = np.asarray(anchor, float)
    v = np.asarray(variance, float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(v)
    if not ok.any():
        return float("nan")
    return float(max(np.mean((y[ok] - a[ok]) ** 2) - np.mean(v[ok]), 0.0))


def _clip(x: np.ndarray, transform: str, eps: float) -> np.ndarray:
    if transform == "log":
        return np.maximum(x, eps)
    if transform == "logit":
        return np.clip(x, eps, 1.0 - eps)
    return x


def shrink_to_anchor(
    estimate: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    anchor: np.ndarray,
    fit: np.ndarray | None = None,
    transform: str = "none",
    eps: float = 1e-4,
) -> tuple[pd.DataFrame, float]:
    """Move the center of each tract toward its anchor with its Fay-Herriot weight.

    The sampling variance of a share or of a positive mean depends on its level, which
    biases the weights; with ``transform`` the estimate, the anchor and the ends of the
    interval are moved to the logit (shares) or log (positive means) scale, smoothed
    there, and brought back. The width of the interval is then kept on that scale.

    Parameters
    ----------
    estimate, low, high : numpy.ndarray
        Own estimate of each tract and the ends of its 95 percent interval.
    anchor : numpy.ndarray
        Value toward which each estimate is moved.
    fit : numpy.ndarray of bool, optional
        Tracts used to estimate the variance between tracts (for example, leaving out
        the tracts with few modeled dwellings); all by default. The weight is
        computed for every tract.
    transform : {"none", "log", "logit"}
        Scale of the smoothing; values are clipped by ``eps`` (log) or to
        ``[eps, 1 - eps]`` (logit) before the transformation.
    eps : float
        Clipping constant.

    Returns
    -------
    tuple
        A data frame with ``weight`` (of the own estimate, between 0 and 1),
        ``center``, ``low`` and ``high`` (the interval moved by the same amount as the
        center on the scale of the smoothing), and the variance between tracts on that
        scale. A tract with a missing estimate has missing values. When the variance
        between tracts is zero every weight is zero; a tract with no sampling variance
        and a positive variance between tracts has weight one.

    Raises
    ------
    ValueError
        If ``transform`` is not known.

    Examples
    --------
    >>> y = np.array([0.0, 4.0, 2.0])
    >>> out, s2 = shrink_to_anchor(y, y - 1.0, y + 1.0, np.full(3, 2.0))
    >>> bool(((out["weight"] >= 0) & (out["weight"] <= 1)).all())
    True
    >>> out["high"].sub(out["low"]).round(6).tolist()
    [2.0, 2.0, 2.0]
    """
    if transform not in _TRANSFORMS:
        raise ValueError(f"unknown transform: {transform}")
    forward, backward = _TRANSFORMS[transform]
    raw = np.asarray(estimate, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = forward(_clip(raw, transform, eps))
        a = forward(_clip(np.asarray(anchor, float), transform, eps))
        lo = forward(_clip(np.asarray(low, float), transform, eps))
        hi = forward(_clip(np.asarray(high, float), transform, eps))
    v = sampling_variance(lo, hi)
    use = np.ones(len(y), bool) if fit is None else np.asarray(fit, bool)
    s2 = between_variance(y[use], a[use], v[use])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(s2 + v > 0.0, s2 / (s2 + v), 0.0)
    w = np.where(np.isfinite(w), w, np.nan)
    center = a + w * (y - a)
    shift = center - y
    out = pd.DataFrame(
        {
            "weight": w,
            "center": backward(center),
            "low": backward(lo + shift),
            "high": backward(hi + shift),
        }
    )
    out.loc[~np.isfinite(raw), ["weight", "center", "low", "high"]] = np.nan
    return out, s2


def benchmark_to_total(
    center: np.ndarray,
    weight: np.ndarray,
    target: float,
    others: tuple[np.ndarray, ...] = (),
) -> tuple[np.ndarray, ...]:
    """Scale smoothed values so that their weighted total equals a target.

    The smoothed values of the tracts do not add up to the total of the raw estimates
    (the anchor has its own level); multiplying all of them by one factor restores it.
    The same factor is applied to ``others`` (the ends of the interval, for example).

    Parameters
    ----------
    center : numpy.ndarray
        Smoothed value of each tract (missing values are left out of the total).
    weight : numpy.ndarray
        Weight of each tract, for example its households.
    target : float
        Weighted total (mean times total weight) that the values must reach, over the
        tracts with a value.
    others : tuple of numpy.ndarray
        Arrays scaled with the same factor.

    Returns
    -------
    tuple of numpy.ndarray
        The scaled ``center`` followed by the scaled ``others``.

    Examples
    --------
    >>> c, = benchmark_to_total(np.array([1.0, 3.0]), np.array([1.0, 1.0]), 6.0)
    >>> c.tolist()
    [1.5, 4.5]
    """
    c = np.asarray(center, float)
    w = np.asarray(weight, float)
    ok = np.isfinite(c)
    current = float(np.sum(c[ok] * w[ok]))
    factor = target / current if current > 0.0 else 1.0
    return (c * factor, *(np.asarray(o, float) * factor for o in others))
