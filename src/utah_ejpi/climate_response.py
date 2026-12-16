"""Fit of the amplitude of the climate correction to simulated changes.

The climate correction multiplies the energy of a dwelling by the factor of its
line of sensitivity to the degree days. Resimulating dwellings with the weather
moved by a fixed number of degrees gives the true change of each dwelling, and the
functions here fit an exponent of that factor, so that the correction keeps its
shape and only its amplitude is changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "apply_exponent",
    "fit_exponent",
    "leave_group_out_error",
    "weighted_total_error",
]


def apply_exponent(factor: np.ndarray | pd.Series, exponent: float) -> np.ndarray:
    """Raise a positive climate factor to an exponent.

    Parameters
    ----------
    factor : array-like
        Climate factors (energy of the new climate over the energy of the base
        climate), not negative.
    exponent : float
        Amplitude of the correction: 1 keeps the factor, above 1 enlarges its
        distance from 1 in the sense of the change.

    Returns
    -------
    numpy.ndarray
        ``factor ** exponent``, with factors below zero set to zero first.

    Examples
    --------
    >>> apply_exponent([0.5, 1.0, 2.0], 2.0).tolist()
    [0.25, 1.0, 4.0]
    """
    values = np.clip(np.asarray(factor, dtype=float), 0.0, None)
    return values**exponent


def fit_exponent(
    base: np.ndarray | pd.Series,
    simulated: np.ndarray | pd.Series,
    factor: np.ndarray | pd.Series,
    weight: np.ndarray | pd.Series,
    upper: float = 6.0,
) -> float:
    """Exponent of the factor that best reproduces the simulated energy.

    Minimizes the weighted sum of squares of ``simulated - base * factor ** a``
    over ``a`` between 0 and ``upper`` (grid of 600 steps and one refinement).

    Parameters
    ----------
    base, simulated : array-like
        Annual energy of each dwelling with the base weather and with the moved one.
    factor : array-like
        Factor of the line of sensitivity of each dwelling for that movement.
    weight : array-like
        Weight of each row (dwellings it stands for), not negative.
    upper : float
        Largest exponent considered.

    Returns
    -------
    float
        The exponent.

    Raises
    ------
    ValueError
        If the inputs differ in length or have no row with positive weight and base.

    Examples
    --------
    >>> b = np.array([100.0, 200.0, 50.0])
    >>> f = np.array([0.8, 0.9, 0.7])
    >>> round(fit_exponent(b, b * f**2.0, f, np.ones(3)), 2)
    2.0
    """
    b, s, f, w = (np.asarray(x, dtype=float) for x in (base, simulated, factor, weight))
    if not (len(b) == len(s) == len(f) == len(w)):
        raise ValueError(
            "base, simulated, factor and weight must have the same length."
        )
    keep = (w > 0) & (b > 0) & np.isfinite(f) & (f > 0)
    if not keep.any():
        raise ValueError("no row with positive weight and base energy.")
    b, s, f, w = b[keep], s[keep], f[keep], w[keep]

    def loss(a: np.ndarray) -> np.ndarray:
        return np.array([(w * (s - b * f**x) ** 2).sum() for x in np.atleast_1d(a)])

    grid = np.linspace(0.0, upper, 601)
    best = grid[int(np.argmin(loss(grid)))]
    fine = np.linspace(max(0.0, best - 0.02), min(upper, best + 0.02), 401)
    return float(fine[int(np.argmin(loss(fine)))])


def weighted_total_error(
    table: pd.DataFrame, factor_column: str, weight_column: str = "weight"
) -> float:
    """Error of the weighted total change of the energy, as a share of the base total.

    The mean of a tract is the weighted total of its dwellings, so what matters for
    the tract is the change of that total and not the error of each dwelling (which
    mostly measures the spread between dwellings).

    Parameters
    ----------
    table : pandas.DataFrame
        One row per dwelling with ``base``, ``simulated``, the weight and the factor
        column.
    factor_column : str
        Column with the factor to test (``predicted_factor`` for the line, or the
        ``factor_fitted`` of :func:`leave_group_out_error`).
    weight_column : str
        Weight of each dwelling.

    Returns
    -------
    float
        ``abs(sum(w * base * factor) - sum(w * simulated)) / sum(w * base)`` over the
        dwellings with a positive base and a factor.

    Examples
    --------
    >>> t = pd.DataFrame({"base": [10.0, 10.0], "simulated": [5.0, 7.0],
    ...     "predicted_factor": [0.8, 0.8], "weight": [1.0, 1.0]})
    >>> round(weighted_total_error(t, "predicted_factor"), 3)
    0.2
    """
    keep = table[factor_column].notna() & (table["base"] > 0)
    rows = table[keep]
    w = rows[weight_column]
    predicted = (w * rows["base"] * rows[factor_column]).sum()
    simulated = (w * rows["simulated"]).sum()
    return float(abs(predicted - simulated) / (w * rows["base"]).sum())


def leave_group_out_error(
    table: pd.DataFrame,
    groups: pd.Series,
    two_exponents: bool,
) -> pd.DataFrame:
    """Out-of-sample error of the factor, leaving each group out in turn.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per dwelling and shift with ``base``, ``simulated``,
        ``predicted_factor``, ``weight`` and ``shift``; the index must match
        ``groups``.
    groups : pandas.Series
        Group of each row (the county of the dwelling).
    two_exponents : bool
        Fit one exponent for the negative shifts and another for the positive
        ones, instead of one for all.

    Returns
    -------
    pandas.DataFrame
        The rows of ``table`` with the columns ``factor_fitted`` (factor with the
        exponent fitted without the group of the row), ``error_current`` and
        ``error_fitted`` (absolute error of the factor against ``simulated / base``).

    Examples
    --------
    >>> t = pd.DataFrame({"base": [1.0] * 4, "simulated": [0.5] * 4,
    ...     "predicted_factor": [0.7] * 4, "weight": [1.0] * 4,
    ...     "shift": [-2.0] * 4})
    >>> out = leave_group_out_error(t, pd.Series(list("aabb")), False)
    >>> bool((out["error_fitted"] <= out["error_current"]).all())
    True
    """
    out = table.copy()
    out["factor_fitted"] = np.nan
    for group in groups.unique():
        test = groups == group
        train = table[~test]
        if two_exponents:
            for sign in (-1.0, 1.0):
                part = train[np.sign(train["shift"]) == sign]
                if part.empty:
                    continue
                a = fit_exponent(
                    part["base"],
                    part["simulated"],
                    part["predicted_factor"],
                    part["weight"],
                )
                rows = test & (np.sign(table["shift"]) == sign)
                out.loc[rows, "factor_fitted"] = apply_exponent(
                    table.loc[rows, "predicted_factor"], a
                )
        else:
            a = fit_exponent(
                train["base"],
                train["simulated"],
                train["predicted_factor"],
                train["weight"],
            )
            out.loc[test, "factor_fitted"] = apply_exponent(
                table.loc[test, "predicted_factor"], a
            )
    ratio = out["simulated"] / out["base"].where(out["base"] > 0)
    out["error_current"] = (ratio - out["predicted_factor"]).abs()
    out["error_fitted"] = (ratio - out["factor_fitted"]).abs()
    return out
