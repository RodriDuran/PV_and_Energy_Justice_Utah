"""Probability of reported energy insecurity of a household, learned from RECS.

The 2020 Residential Energy Consumption Survey (RECS) asks households whether they
reduced or forwent basic necessities because of the energy bill, kept the home at an
unhealthy temperature, and so on. A logistic regression of those answers on
characteristics that the modeled dwellings also have (tenure, building type, size,
heating fuel, cooling, occupants, annual energy bill and, in a second version,
income) gives a probability for every modeled household. The result is a
statistical prediction, not a measurement in the state.

References
----------
eia_recs_2020_microdata : public-use microdata file and codebook of the survey.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

__all__ = [
    "INSECURITY_OUTCOMES",
    "RECS_INCOME_EDGES",
    "auc_interval",
    "cross_validated_scores",
    "design_matrix",
    "fit_logistic",
    "income_midpoint",
    "predict_logistic",
    "read_recs_insecurity",
    "resstock_predictors",
    "weighted_auc",
]

#: Lower limit of each of the 16 income classes of ``MONEYPY`` (codebook of the
#: 2020 survey); the last class is open ("$150,000 or more").
RECS_INCOME_EDGES = np.array(
    [
        0.0,
        5000.0,
        7500.0,
        10000.0,
        12500.0,
        15000.0,
        20000.0,
        25000.0,
        30000.0,
        35000.0,
        40000.0,
        50000.0,
        60000.0,
        75000.0,
        100000.0,
        150000.0,
    ]
)
#: Midpoint given to the open class (a convention: the codebook gives none).
OPEN_CLASS_MIDPOINT = 200000.0
_BUILDINGS = ["attached", "small_multi", "large_multi", "mobile"]
_FUELS = ["electric", "other"]
#: Outcome name: (column of the survey, codes that count as insecure).
INSECURITY_OUTCOMES = {
    "basic_any": ("SCALEB", (1, 2, 3)),
    "basic_frequent": ("SCALEB", (1, 2)),
    "unhealthy_any": ("SCALEG", (1, 2, 3)),
}
_REPLICATES = 60


def income_midpoint(income: np.ndarray | pd.Series) -> np.ndarray:
    """Midpoint of the income class of the survey that contains each income.

    Parameters
    ----------
    income : array-like
        Annual household income in dollars. Values at or below zero fall in the
        first class.

    Returns
    -------
    numpy.ndarray
        Midpoint of the class; the open last class gets ``OPEN_CLASS_MIDPOINT``.

    Examples
    --------
    >>> income_midpoint([3000, 52000, 400000]).tolist()
    [2500.0, 55000.0, 200000.0]
    """
    values = np.asarray(income, dtype=float)
    index = np.clip(np.searchsorted(RECS_INCOME_EDGES, values, side="right") - 1, 0, 15)
    upper = np.append(RECS_INCOME_EDGES[1:], np.nan)
    mid = (RECS_INCOME_EDGES + upper) / 2.0
    mid[-1] = OPEN_CLASS_MIDPOINT
    return mid[index]


def _income_class_to_midpoint(code: pd.Series) -> np.ndarray:
    upper = np.append(RECS_INCOME_EDGES[1:], np.nan)
    mid = (RECS_INCOME_EDGES + upper) / 2.0
    mid[-1] = OPEN_CLASS_MIDPOINT
    return mid[code.to_numpy().astype(int) - 1]


def read_recs_insecurity(path: str | os.PathLike) -> pd.DataFrame:
    """Read the households of the 2020 RECS with the predictors and the outcomes.

    Parameters
    ----------
    path : path-like
        ``recs2020_public_v7.csv`` of the U.S. Energy Information Administration.

    Returns
    -------
    pandas.DataFrame
        ``state``, ``weight`` (``NWEIGHT``), the predictors ``renter``,
        ``building`` (``detached``, ``attached``, ``small_multi``, ``large_multi``,
        ``mobile``), ``persons`` (top-coded at 6), ``sqft``, ``heat_fuel``
        (``gas``, ``electric``, ``other``), ``cooling`` (0 or 1), ``bill`` (total
        energy cost of 2020 in dollars, at least 50) and ``income`` (midpoint of
        the income class), and one 0-1 column for each key of
        :data:`INSECURITY_OUTCOMES`.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.

    Examples
    --------
    >>> read_recs_insecurity("recs2020_public_v7.csv")  # doctest: +SKIP
    """
    columns = [
        "state_postal",
        "NWEIGHT",
        "KOWNRENT",
        "TYPEHUQ",
        "NHSLDMEM",
        "TOTSQFT_EN",
        "FUELHEAT",
        "AIRCOND",
        "TOTALDOL",
        "MONEYPY",
        "SCALEB",
        "SCALEG",
    ]
    raw = pd.read_csv(path, usecols=columns)
    building = raw["TYPEHUQ"].map(
        {
            1: "mobile",
            2: "detached",
            3: "attached",
            4: "small_multi",
            5: "large_multi",
        }
    )
    fuel = np.select(
        [raw["FUELHEAT"] == 1, raw["FUELHEAT"] == 5], ["gas", "electric"], "other"
    )
    out = pd.DataFrame(
        {
            "state": raw["state_postal"],
            "weight": raw["NWEIGHT"],
            "renter": raw["KOWNRENT"].isin([2, 3]).astype(float),
            "building": building,
            "persons": raw["NHSLDMEM"].clip(upper=6).astype(float),
            "sqft": raw["TOTSQFT_EN"].astype(float),
            "heat_fuel": fuel,
            "cooling": (raw["AIRCOND"] == 1).astype(float),
            "bill": raw["TOTALDOL"].clip(lower=50.0),
            "income": _income_class_to_midpoint(raw["MONEYPY"]),
        }
    )
    for name, (column, codes) in INSECURITY_OUTCOMES.items():
        out[name] = raw[column].isin(codes).astype(float)
    return out


def resstock_predictors(path: str | os.PathLike) -> pd.DataFrame:
    """Tenure, building type, heating fuel and cooling of the ResStock dwellings.

    Parameters
    ----------
    path : path-like
        ``<state>_upgrade0.parquet`` of the annual results of ResStock.

    Returns
    -------
    pandas.DataFrame
        ``building_id``, ``renter``, ``building`` and ``heat_fuel`` with the same
        categories as :func:`read_recs_insecurity`, and ``cooling`` (any cooling
        system; evaporative coolers are not modeled by ResStock).

    Examples
    --------
    >>> resstock_predictors("UT_upgrade0.parquet")  # doctest: +SKIP
    """
    raw = pd.read_parquet(
        path,
        columns=[
            "bldg_id",
            "in.tenure",
            "in.geometry_building_type_acs",
            "in.heating_fuel",
            "in.hvac_cooling_type",
        ],
    )
    kinds = raw["in.geometry_building_type_acs"]
    building = np.select(
        [
            kinds == "Single-Family Detached",
            kinds == "Single-Family Attached",
            kinds == "Mobile Home",
            kinds.isin(["2 Unit", "3 or 4 Unit"]),
        ],
        ["detached", "attached", "mobile", "small_multi"],
        "large_multi",
    )
    fuel = np.select(
        [
            raw["in.heating_fuel"] == "Natural Gas",
            raw["in.heating_fuel"] == "Electricity",
        ],
        ["gas", "electric"],
        "other",
    )
    return pd.DataFrame(
        {
            "building_id": raw["bldg_id"],
            "renter": (raw["in.tenure"] == "Renter").astype(float),
            "building": building,
            "heat_fuel": fuel,
            "cooling": (raw["in.hvac_cooling_type"] != "None").astype(float),
        }
    )


def design_matrix(table: pd.DataFrame, with_income: bool) -> pd.DataFrame:
    """Matrix of predictors of the model of energy insecurity.

    Parameters
    ----------
    table : pandas.DataFrame
        Columns ``renter``, ``building``, ``persons``, ``sqft``, ``heat_fuel``,
        ``cooling``, ``bill`` and, with income, ``income``.
    with_income : bool
        Include the logarithm of the income (midpoint of its survey class).

    Returns
    -------
    pandas.DataFrame
        Intercept, dummies and logarithms; the reference classes are a detached
        house heated with natural gas.

    Examples
    --------
    >>> t = pd.DataFrame({"renter": [1.0], "building": ["mobile"], "persons": [2.0],
    ...     "sqft": [900.0], "heat_fuel": ["gas"], "cooling": [1.0], "bill": [1500.0]})
    >>> design_matrix(t, with_income=False).shape
    (1, 12)
    """
    x = pd.DataFrame(index=table.index)
    x["intercept"] = 1.0
    x["renter"] = table["renter"].astype(float)
    for kind in _BUILDINGS:
        x[f"building_{kind}"] = (table["building"] == kind).astype(float)
    for fuel in _FUELS:
        x[f"heat_{fuel}"] = (table["heat_fuel"] == fuel).astype(float)
    x["persons"] = table["persons"].astype(float)
    x["log_sqft"] = np.log(table["sqft"].astype(float))
    x["cooling"] = table["cooling"].astype(float)
    x["log_bill"] = np.log(table["bill"].clip(lower=50.0).astype(float))
    if with_income:
        x["log_income"] = np.log(income_midpoint(table["income"]))
    return x


def fit_logistic(
    x: pd.DataFrame,
    y: np.ndarray,
    weight: np.ndarray,
    ridge: float = 1e-3,
    iterations: int = 50,
) -> dict:
    """Weighted logistic regression by iteratively reweighted least squares.

    Parameters
    ----------
    x : pandas.DataFrame
        Predictors; the first column must be the intercept (constant 1).
    y : array-like
        0-1 outcome.
    weight : array-like
        Survey weights (rescaled internally to mean 1).
    ridge : float
        Small penalty on the slopes (not the intercept) for numerical stability.
    iterations : int
        Maximum number of Newton steps.

    Returns
    -------
    dict
        ``columns``, ``beta``, ``mean`` and ``scale`` (of the slopes, used to
        standardize) for :func:`predict_logistic`.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> x = pd.DataFrame({"intercept": 1.0, "a": rng.normal(size=500)})
    >>> y = (rng.random(500) < 1 / (1 + np.exp(-2 * x["a"]))).astype(float)
    >>> round(fit_logistic(x, y, np.ones(500))["beta"][1], 0)
    2.0
    """
    values = x.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    mean[0], scale[0] = 0.0, 1.0
    scale[scale == 0] = 1.0
    z = (values - mean) / scale
    w = np.asarray(weight, dtype=float)
    w = w / w.mean()
    y = np.asarray(y, dtype=float)
    beta = np.zeros(z.shape[1])
    penalty = np.eye(z.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ beta, -30, 30)))
        s = w * p * (1.0 - p)
        gradient = z.T @ (w * (y - p)) - penalty @ beta
        hessian = (z * s[:, None]).T @ z + penalty
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return {"columns": list(x.columns), "beta": beta, "mean": mean, "scale": scale}


def predict_logistic(model: dict, x: pd.DataFrame) -> np.ndarray:
    """Probability given by a model of :func:`fit_logistic`.

    Parameters
    ----------
    model : dict
        Result of :func:`fit_logistic`.
    x : pandas.DataFrame
        Predictors with the columns of the model.

    Returns
    -------
    numpy.ndarray
        Probability for every row.

    Examples
    --------
    >>> x = pd.DataFrame({"intercept": 1.0, "a": [0.0, 1.0, 2.0, 3.0]})
    >>> m = fit_logistic(x, np.array([0, 0, 1, 1]), np.ones(4))
    >>> bool(predict_logistic(m, x)[0] < predict_logistic(m, x)[3])
    True
    """
    z = (x[model["columns"]].to_numpy(dtype=float) - model["mean"]) / model["scale"]
    return 1.0 / (1.0 + np.exp(-np.clip(z @ model["beta"], -30, 30)))


def weighted_auc(y: np.ndarray, score: np.ndarray, weight: np.ndarray) -> float:
    """Weighted area under the ROC curve (ties count one half).

    Parameters
    ----------
    y : array-like
        0-1 outcome.
    score : array-like
        Predicted score.
    weight : array-like
        Weights.

    Returns
    -------
    float
        Probability that a random insecure household scores higher than a random
        secure one; ``nan`` if one of the groups is empty.

    Examples
    --------
    >>> y = np.array([0, 0, 1, 1])
    >>> weighted_auc(y, np.array([0.1, 0.4, 0.35, 0.8]), np.ones(4))
    0.75
    """
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    w = np.asarray(weight, dtype=float)
    _, group = np.unique(score, return_inverse=True)
    pos = np.bincount(group, weights=w * y)
    neg = np.bincount(group, weights=w * (1.0 - y))
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg)) / (pos.sum() * neg.sum()))


def cross_validated_scores(
    x: pd.DataFrame,
    y: np.ndarray,
    weight: np.ndarray,
    folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold predictions: each household is scored by a model that did not see it.

    Parameters
    ----------
    x, y, weight : see :func:`fit_logistic`
    folds : int
        Number of random folds.
    seed : int
        Seed of the random generator.

    Returns
    -------
    numpy.ndarray
        Predicted probability of every row.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> x = pd.DataFrame({"intercept": 1.0, "a": rng.normal(size=200)})
    >>> y = (x["a"] + rng.normal(size=200) > 0).astype(float).to_numpy()
    >>> weighted_auc(y, cross_validated_scores(x, y, np.ones(200)), np.ones(200)) > 0.7
    True
    """
    n = len(x)
    fold = np.random.default_rng(seed).permutation(n) % folds
    out = np.empty(n)
    y = np.asarray(y, dtype=float)
    w = np.asarray(weight, dtype=float)
    for k in range(folds):
        train, test = fold != k, fold == k
        model = fit_logistic(x[train], y[train], w[train])
        out[test] = predict_logistic(model, x[test])
    return out


def auc_interval(
    y: np.ndarray,
    score: np.ndarray,
    weight: np.ndarray,
    draws: int = 200,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Area under the curve with a 95 percent interval from resampling households.

    Parameters
    ----------
    y, score, weight : array-like
        Outcome, out-of-fold prediction and weights.
    draws, seed : int
        Number of resamples and seed of the random generator.

    Returns
    -------
    tuple of float
        Estimate, 2.5 and 97.5 percentiles.

    Examples
    --------
    >>> rng = np.random.default_rng(2)
    >>> s = rng.random(300)
    >>> y = (s + rng.normal(scale=0.3, size=300) > 0.5).astype(float)
    >>> est, low, high = auc_interval(y, s, np.ones(300), draws=50)
    >>> bool(low < est < high)
    True
    """
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    w = np.asarray(weight, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        values.append(weighted_auc(y[i], score[i], w[i]))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return weighted_auc(y, score, w), float(low), float(high)
