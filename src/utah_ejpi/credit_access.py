"""Probability that a household gets a home improvement loan.

The public records of the Home Mortgage Disclosure Act (HMDA, the register of
mortgage applications that lenders in the United States must publish) give, for
every application, the income of the applicant, the census tract of the property
and the decision of the lender. From the applications with a decision this module
builds the denial rate by class of income (the same for the whole state), a
correction by tract that is pulled toward zero when the tract has few applications
(a tract rate with 20 applications has a sampling error of about 10 points, more
than the real difference between tracts), and the draw of the approval of each
dwelling (``ffiec_hmda_ut_home_improvement``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "INCOME_BREAKS",
    "income_class",
    "decided_applications",
    "denial_by_income_class",
    "tract_denial_effect",
    "move_effect_to_2020_tracts",
    "denial_probability",
    "draw_approval",
]

#: Upper limits (dollars) of the classes of income, the last one has no limit.
INCOME_BREAKS: tuple[float, ...] = (40_000, 60_000, 80_000, 100_000, 150_000)

#: Actions of HMDA with a decision of the lender: loan originated, application
#: approved but not accepted by the applicant, and application denied.
_DECIDED = (1, 2, 3)
_DENIED = 3


def income_class(income: np.ndarray, breaks: tuple[float, ...] = INCOME_BREAKS):
    """Index of the class of income of each household (0 for the lowest).

    Parameters
    ----------
    income : array-like
        Annual income in dollars; missing values give -1.
    breaks : tuple of float, default INCOME_BREAKS
        Upper limits of the classes of income, in dollars.

    Returns
    -------
    numpy.ndarray
        Class of each income.

    Examples
    --------
    >>> income_class([30_000, 90_000, 500_000, float("nan")]).tolist()
    [0, 3, 5, -1]
    """
    income = np.asarray(income, dtype=float)
    out = np.searchsorted(np.asarray(breaks, dtype=float), income, side="left")
    return np.where(np.isfinite(income), out, -1)


def decided_applications(
    hmda: pd.DataFrame, breaks: tuple[float, ...] = INCOME_BREAKS
) -> pd.DataFrame:
    """Applications with a decision, with the income class and the tract.

    Parameters
    ----------
    hmda : pandas.DataFrame
        Records of HMDA with ``action_taken``, ``income`` (thousands of dollars) and
        ``census_tract`` (11 digits, possibly read as a number).
    breaks : tuple of float, default INCOME_BREAKS
        Upper limits of the classes of income, in dollars.

    Returns
    -------
    pandas.DataFrame
        Columns ``tract`` (text of 11 characters), ``income`` (dollars),
        ``income_class`` (0 is the lowest) and ``denied`` (bool). Applications
        without income or tract are dropped.

    Examples
    --------
    >>> raw = pd.DataFrame({
    ...     "action_taken": [1, 3, 4, 3],
    ...     "income": [30.0, 90.0, 50.0, None],
    ...     "census_tract": [49035100100.0] * 4,
    ... })
    >>> out = decided_applications(raw)
    >>> out[["income_class", "denied"]].values.tolist()
    [[0, False], [3, True]]
    """
    d = hmda[hmda["action_taken"].isin(_DECIDED)].copy()
    d["income"] = pd.to_numeric(d["income"], errors="coerce") * 1000.0
    tract = pd.to_numeric(d["census_tract"], errors="coerce")
    d = d[d["income"].notna() & tract.notna()]
    out = pd.DataFrame(
        {
            "tract": tract.loc[d.index].astype("int64").astype(str).str.zfill(11),
            "income": d["income"].to_numpy(),
            "income_class": income_class(d["income"].to_numpy(), breaks),
            "denied": (d["action_taken"] == _DENIED).to_numpy(),
        }
    )
    return out.reset_index(drop=True)


def denial_by_income_class(
    applications: pd.DataFrame, breaks: tuple[float, ...] = INCOME_BREAKS
) -> pd.DataFrame:
    """Denial rate of each class of income, with a 90 % interval.

    Parameters
    ----------
    applications : pandas.DataFrame
        Output of :func:`decided_applications`.
    breaks : tuple of float, default INCOME_BREAKS
        Upper limits of the classes of income, in dollars.

    Returns
    -------
    pandas.DataFrame
        One row per class: ``income_class``, ``income_from``, ``income_to`` (dollars,
        infinite for the last), ``applications``, ``denials``, ``rate`` and the
        limits ``lower`` and ``upper`` of the Wilson interval of 90 %.

    Examples
    --------
    >>> apps = pd.DataFrame({
    ...     "income_class": [0, 0, 0, 0, 1, 1, 1, 1],
    ...     "denied": [True, True, True, False, True, False, False, False],
    ... })
    >>> table = denial_by_income_class(apps, breaks=(50_000,))
    >>> table["rate"].tolist()
    [0.75, 0.25]
    """
    z = 1.6448536269514722
    edges = [0.0, *map(float, breaks), np.inf]
    rows = []
    for k in range(len(edges) - 1):
        part = applications[applications["income_class"] == k]
        n, x = len(part), int(part["denied"].sum())
        rate = x / n if n else np.nan
        if n:
            centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
            half = (
                z
                * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
                / (1 + z * z / n)
            )
            lower, upper = centre - half, centre + half
        else:
            lower = upper = np.nan
        rows.append(
            {
                "income_class": k,
                "income_from": edges[k],
                "income_to": edges[k + 1],
                "applications": n,
                "denials": x,
                "rate": rate,
                "lower": lower,
                "upper": upper,
            }
        )
    return pd.DataFrame(rows)


def _between_variance(rate: np.ndarray, variance: np.ndarray) -> float:
    """Variance between tracts (DerSimonian and Laird estimator of random effects).

    Each tract is weighted by the inverse of its sampling variance, so a tract with
    many applications counts more than one with few; the result is not below zero.
    """
    k = len(rate)
    if k < 2:
        return 0.0
    w = 1.0 / variance
    centre = np.sum(w * rate) / np.sum(w)
    q = float(np.sum(w * (rate - centre) ** 2))
    scale = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    return max((q - (k - 1)) / scale, 0.0)


def tract_denial_effect(
    applications: pd.DataFrame, class_rates: pd.DataFrame, min_applications: int = 5
) -> pd.DataFrame:
    """Difference of each tract from the state rate of its incomes, shrunk to zero.

    For each tract the denials observed are compared with the ones expected from the
    incomes of its applicants and the state rate of each class. The excess rate has a
    sampling variance ``v`` (binomial) and a real variance between tracts ``tau2``
    that is estimated from all the tracts with the estimator of random effects of
    DerSimonian and Laird (1986), which weights each tract by the inverse of ``v``
    (not below zero). The
    effect kept is the excess rate times ``tau2 / (tau2 + v)``: a tract with many
    applications keeps almost all of it and one with few is left near zero.

    Parameters
    ----------
    applications : pandas.DataFrame
        Output of :func:`decided_applications`.
    class_rates : pandas.DataFrame
        Output of :func:`denial_by_income_class`.
    min_applications : int, default 5
        Tracts with fewer applications get no effect (zero).

    Returns
    -------
    pandas.DataFrame
        One row per tract: ``tract``, ``applications``, ``denials``, ``expected``,
        ``excess_rate``, ``sampling_variance`` and ``effect``. The variance between
        tracts is in ``attrs["tau2"]``.

    References
    ----------
    DerSimonian and Laird (1986), ``dersimonian1986_meta_analysis``: estimator of
    the variance between units of a random-effects model.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> apps = pd.DataFrame({
    ...     "tract": np.repeat(["a", "b"], 200),
    ...     "income_class": 0,
    ...     "denied": rng.random(400) < 0.3,
    ... })
    >>> rates = denial_by_income_class(apps, breaks=())
    >>> out = tract_denial_effect(apps, rates)
    >>> out["applications"].tolist(), bool(abs(out["effect"]).max() < 0.1)
    ([200, 200], True)
    """
    rate = class_rates.set_index("income_class")["rate"]
    p = applications["income_class"].map(rate).to_numpy(dtype=float)
    frame = applications.assign(expected=p, variance=p * (1.0 - p))
    t = frame.groupby("tract").agg(
        applications=("denied", "size"),
        denials=("denied", "sum"),
        expected=("expected", "sum"),
        variance=("variance", "sum"),
    )
    t["excess_rate"] = (t["denials"] - t["expected"]) / t["applications"]
    t["sampling_variance"] = t["variance"] / t["applications"] ** 2
    kept = (t["applications"] >= min_applications) & (t["sampling_variance"] > 0)
    tau2 = _between_variance(
        t.loc[kept, "excess_rate"].to_numpy(),
        t.loc[kept, "sampling_variance"].to_numpy(),
    )
    weight = tau2 / (tau2 + t["sampling_variance"].where(t["sampling_variance"] > 0))
    t["effect"] = np.where(kept, t["excess_rate"] * weight.fillna(0.0), 0.0)
    out = t.drop(columns="variance").reset_index()
    out.attrs["tau2"] = tau2
    return out


def move_effect_to_2020_tracts(
    effect: pd.DataFrame, crosswalk: pd.DataFrame
) -> pd.DataFrame:
    """Move the effect of 2010 tracts to the 2020 tracts.

    Each 2020 tract takes the mean of the effects of the 2010 tracts that it overlaps,
    weighted by the occupied dwellings of the 2020 tract inside each of them.

    Parameters
    ----------
    effect : pandas.DataFrame
        Output of :func:`tract_denial_effect` for 2010 tracts (``tract``, ``effect``).
    crosswalk : pandas.DataFrame
        Output of ``geography.build_tract_crosswalk``: ``GEOID_TRACT_10``,
        ``GEOID_TRACT_20`` and ``occupied_units``.

    Returns
    -------
    pandas.DataFrame
        ``tract`` (2020) and ``effect``. A 2020 tract that overlaps no 2010 tract
        with an effect is not in the output.

    Examples
    --------
    >>> eff = pd.DataFrame({"tract": ["a", "b"], "effect": [0.1, 0.3]})
    >>> cross = pd.DataFrame({
    ...     "GEOID_TRACT_10": ["a", "b"], "GEOID_TRACT_20": ["x", "x"],
    ...     "occupied_units": [300.0, 100.0]})
    >>> move_effect_to_2020_tracts(eff, cross)["effect"].round(3).tolist()
    [0.15]
    """
    m = crosswalk.merge(effect, left_on="GEOID_TRACT_10", right_on="tract")
    m = m[m["occupied_units"] > 0]
    grouped = m.groupby("GEOID_TRACT_20")
    value = grouped.apply(
        lambda g: np.average(g["effect"], weights=g["occupied_units"]),
        include_groups=False,
    )
    return value.rename("effect").rename_axis("tract").reset_index()


def denial_probability(
    income: np.ndarray | pd.Series,
    tract: np.ndarray | pd.Series,
    class_rates: pd.DataFrame,
    effect: pd.DataFrame | None = None,
    clip: tuple[float, float] = (0.005, 0.995),
) -> np.ndarray:
    """Probability that the lender denies the loan of each household.

    The probability is the state rate of the class of income of the household plus the
    effect of its tract, kept between ``clip``.

    Parameters
    ----------
    income : array-like
        Annual income of each household in the dollars of the year of ``class_rates``;
        missing values give NaN.
    tract : array-like
        Tract of each household (the geography of ``effect``).
    class_rates : pandas.DataFrame
        Output of :func:`denial_by_income_class`.
    effect : pandas.DataFrame, optional
        Output of :func:`tract_denial_effect` or :func:`move_effect_to_2020_tracts`
        (``tract`` and ``effect``); without it only the class counts.
    clip : tuple of float, default (0.005, 0.995)
        Lowest and highest probability allowed.

    Returns
    -------
    numpy.ndarray
        Probability of denial; NaN where the income is missing.

    Examples
    --------
    >>> rates = pd.DataFrame({
    ...     "income_class": [0, 1], "income_from": [0.0, 50_000.0],
    ...     "income_to": [50_000.0, np.inf], "rate": [0.5, 0.2]})
    >>> eff = pd.DataFrame({"tract": ["a"], "effect": [0.05]})
    >>> p = denial_probability([30_000, 80_000, np.nan], ["a", "b", "a"], rates, eff)
    >>> p.tolist()
    [0.55, 0.2, nan]
    """
    income = np.asarray(income, dtype=float)
    breaks = tuple(class_rates["income_to"].to_numpy(dtype=float)[:-1])
    klass = income_class(income, breaks)
    rate = class_rates.set_index("income_class")["rate"]
    p = pd.Series(klass).map(rate).to_numpy(dtype=float)
    if effect is not None:
        shift = (
            pd.Series(np.asarray(tract, dtype=object))
            .map(effect.set_index("tract")["effect"])
            .fillna(0.0)
            .to_numpy()
        )
        p = p + shift
    return np.where(np.isfinite(income), np.clip(p, *clip), np.nan)


def draw_approval(probability_denied: np.ndarray, seed: int = 0) -> np.ndarray:
    """Draw whether each household gets the loan.

    Parameters
    ----------
    probability_denied : numpy.ndarray
        Probability of denial of each household (NaN allowed).
    seed : int, default 0
        Seed of the generator.

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` where the loan is approved. Households with a missing
        probability are not approved.

    Examples
    --------
    >>> draw_approval(np.array([0.0, 1.0, np.nan]), seed=1).tolist()
    [True, False, False]
    """
    p = np.asarray(probability_denied, dtype=float)
    draw = np.random.default_rng(seed).random(p.shape)
    return np.isfinite(p) & (draw >= np.nan_to_num(p, nan=1.0))
