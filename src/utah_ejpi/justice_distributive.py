"""Energy load of the households: income calibration, burden and the load score.

The income of a modeled dwelling comes from ResStock, which smooths it within a
bin of income. The Census publishes, for each tract, how many households are in
each of 16 bins of income. :func:`calibrate_incomes` gives the dwellings of a
tract incomes whose distribution is the one of that table, keeping their order
in ResStock; the bill of each dwelling is not touched. :func:`energy_burden`
turns the bills and the incomes into the share of households over a burden
threshold. The calibration is a calibration, not a validation: the table and the
microdata come from the same survey.

The load of a household is a score of two components that add, cost and comfort
(:func:`cost_level`, :func:`comfort_level`, :func:`load_score`). A household is
counted when it is over the burden threshold today or its comfort is severe. The
value of a tract is the sum of the scores of the counted households over all the
households of the tract (:func:`tract_load`), the adjusted headcount of the
counting method of Alkire and Foster.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "INCOME_BIN_LIMITS",
    "bin_medians",
    "burden_probability",
    "calibrate_incomes",
    "coefficient_of_variation",
    "comfort_level",
    "cost_level",
    "energy_burden",
    "fuel_income_factors",
    "extra_spread_cv",
    "load_measures",
    "load_score",
    "map_income_by_quantile",
    "poverty_line",
    "price_factor",
    "residual_poverty",
    "resampled_ratios",
    "sample_bin_counts",
    "scale_relief",
    "thermal_underdemand",
    "tract_load",
    "weighted_median",
    "weighted_quantiles",
]

#: Lower limit in dollars of the 16 bins of the table of household income
#: (variables ``B19001_002`` to ``B19001_017``; labels checked in the 2018
#: metadata of the Census API, ``B19001``). The last bin is open.
INCOME_BIN_LIMITS = (
    0.0,
    10000.0,
    15000.0,
    20000.0,
    25000.0,
    30000.0,
    35000.0,
    40000.0,
    45000.0,
    50000.0,
    60000.0,
    75000.0,
    100000.0,
    125000.0,
    150000.0,
    200000.0,
)

_Z_90 = 1.645
_ERF = np.vectorize(math.erf, otypes=[float])


def price_factor(index: pd.DataFrame, year_from: int, year_to: int) -> float:
    """Ratio of a price index between two years, to move dollars from one to the other.

    Parameters
    ----------
    index : pandas.DataFrame
        Columns ``year`` and ``index_value`` (annual mean of the index).
    year_from, year_to : int
        Year of the dollars to move and year of the dollars wanted.

    Returns
    -------
    float
        ``index[year_to] / index[year_from]``.

    Raises
    ------
    ValueError
        If a year is not in the table.

    Examples
    --------
    >>> t = pd.DataFrame({"year": [2024, 2026], "index_value": [300.0, 330.0]})
    >>> round(price_factor(t, 2024, 2026), 3)
    1.1
    """
    values = index.set_index("year")["index_value"]
    for year in (year_from, year_to):
        if year not in values.index:
            raise ValueError(f"The price index has no value for {year}.")
    return float(values[year_to] / values[year_from])


def weighted_median(values: np.ndarray, weight: np.ndarray) -> float:
    """Weighted median (the lower one when the weight splits evenly).

    Examples
    --------
    >>> weighted_median(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0]))
    2.0
    """
    order = np.argsort(values, kind="stable")
    v, w = values[order], weight[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, 0.5 * cum[-1])])


def bin_medians(income: pd.Series, weight: pd.Series) -> tuple[np.ndarray, float]:
    """Weighted median income of each bin and share of households without income.

    Parameters
    ----------
    income : pandas.Series
        Household income in dollars of the year of the table, one value per
        household; zero and negative values are households without positive
        income.
    weight : pandas.Series
        Household weight.

    Returns
    -------
    medians : numpy.ndarray
        Weighted median (the lower one when the weight splits evenly) of the
        households with positive income in each of the 16 bins
        (:data:`INCOME_BIN_LIMITS`). An empty bin takes the middle of its limits
        (the last, open bin takes 1.5 times its lower limit).
    nonpositive_share : float
        Share of the households of the first bin (income under 10,000 dollars,
        zero and negative included) whose income is not positive.

    Examples
    --------
    >>> inc = pd.Series([-5.0, 0.0, 4000.0, 8000.0, 12000.0, 300000.0])
    >>> m, share = bin_medians(inc, pd.Series(1.0, index=inc.index))
    >>> round(float(m[0])), round(share, 2), round(float(m[1]))
    (4000, 0.5, 12000)
    """
    x = income.to_numpy(float)
    w = weight.to_numpy(float)
    limits = np.array(INCOME_BIN_LIMITS)
    upper = np.append(limits[1:], np.inf)
    out = np.empty(len(limits))
    for k, (lo, hi) in enumerate(zip(limits, upper, strict=True)):
        keep = (x > 0.0) & (x >= lo) & (x < hi)
        if keep.any():
            out[k] = weighted_median(x[keep], w[keep])
        else:
            out[k] = 1.5 * lo if np.isinf(hi) else 0.5 * (lo + hi)
    low = x < limits[1]
    share = float(w[low & (x <= 0.0)].sum() / w[low].sum()) if low.any() else 0.0
    return out, share


def sample_bin_counts(
    estimate: np.ndarray, moe: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw the bin counts of a tract within their margins of error.

    Each count is drawn from a normal distribution with the survey estimate as
    mean and ``moe / 1.645`` as standard deviation (the margins of the Census are
    at the 90 percent level), and truncated at zero.

    Parameters
    ----------
    estimate, moe : numpy.ndarray
        Counts and margins of error, one row per tract and one column per bin.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    numpy.ndarray
        Counts of the same shape.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> out = sample_bin_counts(np.array([[10.0, 20.0]]), np.zeros((1, 2)), rng)
    >>> out.tolist()
    [[10.0, 20.0]]
    """
    draw = rng.normal(estimate, np.asarray(moe, float) / _Z_90)
    return np.clip(draw, 0.0, None)


def _calibrate_tract(
    building: np.ndarray,
    income: np.ndarray,
    weight: np.ndarray,
    shares: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.lexsort((building, income))
    w = weight[order] / weight.sum()
    upper = np.cumsum(w)
    upper[-1] = 1.0
    category_edges = np.cumsum(shares)
    category_edges[-1] = 1.0
    points = np.unique(np.concatenate(([0.0], upper, category_edges)))
    mid = 0.5 * (points[:-1] + points[1:])
    length = np.diff(points)
    keep = length > 1e-12
    mid, length = mid[keep], length[keep]
    dwelling = np.minimum(np.searchsorted(upper, mid), len(w) - 1)
    category = np.minimum(np.searchsorted(category_edges, mid), len(values) - 1)
    fraction = length / w[dwelling]
    return order[dwelling], values[category], fraction


def fuel_income_factors(
    income: pd.Series,
    fuel: pd.Series,
    weight: pd.Series,
    survey_income: pd.Series,
    survey_fuel: pd.Series,
    survey_weight: pd.Series,
    fuels: tuple[str, ...] = ("propane", "wood"),
    reference: str = "natural_gas",
) -> pd.Series:
    """Factor of the ordering income that puts each fuel where the survey does.

    ResStock gives the income of a dwelling as the median of the survey households of
    its cell, which hardly depends on the heating fuel, while the households that
    heat with propane or wood have a lower income than those with gas. For each fuel
    of ``fuels`` the factor is the ratio of incomes (fuel over reference fuel) of the
    survey over the same ratio in ResStock, so that ordering the dwellings by the
    income times the factor puts them where the survey puts them. The factor does
    not change the calibrated incomes, only the order in which the incomes of the
    Census table are given to the dwellings of a tract.

    Parameters
    ----------
    income, fuel, weight : pandas.Series
        ResStock income, heating fuel (``"natural_gas"``, ``"propane"``, ``"wood"``,
        ...) and weight of each dwelling.
    survey_income, survey_fuel, survey_weight : pandas.Series
        Same for the households of the survey, with the fuel in the same classes.
    fuels : tuple of str
        Fuels that get a factor; the others keep one.
    reference : str
        Fuel against which the incomes are compared.

    Returns
    -------
    pandas.Series
        One factor per dwelling, with the index of ``income``.

    Raises
    ------
    ValueError
        If the reference fuel or a fuel of ``fuels`` is missing in either source.

    Examples
    --------
    >>> inc = pd.Series([10.0, 10.0, 10.0, 10.0])
    >>> fu = pd.Series(["natural_gas", "natural_gas", "propane", "propane"])
    >>> w = pd.Series(1.0, index=inc.index)
    >>> sinc = pd.Series([10.0, 10.0, 8.0, 8.0])
    >>> out = fuel_income_factors(inc, fu, w, sinc, fu, w, fuels=("propane",))
    >>> out.round(2).tolist()
    [1.0, 1.0, 0.8, 0.8]
    """

    def median_by_fuel(values: pd.Series, labels: pd.Series, w: pd.Series) -> dict:
        out = {}
        for name in {reference, *fuels}:
            keep = (labels == name).to_numpy() & values.notna().to_numpy()
            if not keep.any():
                raise ValueError(f"No household with fuel {name!r}.")
            out[name] = weighted_median(
                values.to_numpy(float)[keep], w.to_numpy(float)[keep]
            )
        return out

    own = median_by_fuel(income, fuel, weight)
    reference_survey = median_by_fuel(survey_income, survey_fuel, survey_weight)
    factor = pd.Series(1.0, index=income.index)
    for name in fuels:
        ratio = (reference_survey[name] / reference_survey[reference]) / (
            own[name] / own[reference]
        )
        factor[(fuel == name).to_numpy()] = ratio
    return factor


def calibrate_incomes(
    dwellings: pd.DataFrame,
    counts: pd.DataFrame,
    medians: np.ndarray,
    nonpositive_share: float | pd.Series,
) -> pd.DataFrame:
    """Give the dwellings of each tract the income distribution of the Census table.

    Within a tract the dwellings are ordered by their ResStock income (ties by
    building) and the cumulative share of households is cut at the cumulative
    shares of the 16 bins of the table. A dwelling that straddles a cut is split
    in two rows, each with the fraction of the dwelling that falls in its bin.
    The income of a row is the median of its bin; the households without positive
    income (``nonpositive_share`` of the first bin) are given the income 1, the
    value that ResStock uses, and the others of that bin the median of its
    positive incomes.

    Parameters
    ----------
    dwellings : pandas.DataFrame
        ``GEOID``, ``building_id``, ``weight`` and ``income`` (dollars of the
        year of the table), one row per dwelling and tract.
    counts : pandas.DataFrame
        Households in each of the 16 bins, indexed by ``GEOID``, in the order of
        :data:`INCOME_BIN_LIMITS`.
    medians : numpy.ndarray
        Median income of each bin (:func:`bin_medians`).
    nonpositive_share : float or pandas.Series
        Share of the first bin without positive income, one value or one per
        ``GEOID``.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``building_id``, ``fraction`` (share of the dwelling that
        falls in the row, summing to 1 per dwelling) and ``income``. Tracts with
        no households in the table or no dwellings are left out.

    Examples
    --------
    >>> d = pd.DataFrame(
    ...     {"GEOID": "a", "building_id": [1, 2], "weight": 1.0, "income": [1.0, 2.0]}
    ... )
    >>> c = pd.DataFrame([[1.0] + [0.0] * 14 + [1.0]], index=["a"])
    >>> out = calibrate_incomes(d, c, np.arange(16) * 1000.0 + 500.0, 0.0)
    >>> out["income"].round().tolist()
    [500.0, 15500.0]
    """
    medians = np.asarray(medians, float)
    pieces = []
    for geoid, g in dwellings.groupby("GEOID", sort=True):
        if geoid not in counts.index:
            continue
        row = counts.loc[geoid].to_numpy(float)
        if row.sum() <= 0.0:
            continue
        share = (
            float(nonpositive_share)
            if np.isscalar(nonpositive_share)
            else float(nonpositive_share.get(geoid, 0.0))
        )
        probs = row / row.sum()
        shares = np.concatenate(([probs[0] * share, probs[0] * (1 - share)], probs[1:]))
        values = np.concatenate(([1.0], medians))
        pos, income, fraction = _calibrate_tract(
            g["building_id"].to_numpy(),
            g["income"].to_numpy(float),
            g["weight"].to_numpy(float),
            shares,
            values,
        )
        pieces.append(
            pd.DataFrame(
                {
                    "GEOID": geoid,
                    "building_id": g["building_id"].to_numpy()[pos],
                    "fraction": fraction,
                    "income": income,
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def coefficient_of_variation(values: pd.Series, weight: pd.Series) -> float:
    """Weighted standard deviation over the weighted mean.

    Parameters
    ----------
    values, weight : pandas.Series
        Values and weights of the same length.

    Returns
    -------
    float
        Coefficient of variation.

    Examples
    --------
    >>> round(coefficient_of_variation(pd.Series([1.0, 3.0]), pd.Series([1.0, 1.0])), 3)
    0.5
    """
    x = values.to_numpy(float)
    w = weight.to_numpy(float)
    mean = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - mean) ** 2, weights=w)) / mean)


def extra_spread_cv(reference_cv: float, modeled_cv: float) -> float:
    """Coefficient of variation to add to a modeled bill to reach a reference one.

    The bill is multiplied by an independent factor of mean 1 and coefficient of
    variation ``c``; the coefficients combine as ``1 + cv_total**2 = (1 + cv_model**2)
    * (1 + c**2)``. A modeled coefficient above the reference gives zero.

    Parameters
    ----------
    reference_cv, modeled_cv : float
        Coefficients of variation of the reference bills and of the modeled bills
        in the same group of households.

    Returns
    -------
    float
        The coefficient ``c`` of the factor.

    Examples
    --------
    >>> round(extra_spread_cv(0.5, 0.3), 3)
    0.383
    """
    ratio = (1.0 + reference_cv**2) / (1.0 + modeled_cv**2)
    return float(np.sqrt(max(ratio - 1.0, 0.0)))


def burden_probability(
    bill: np.ndarray, income: np.ndarray, limit: float, spread_cv: float = 0.0
) -> np.ndarray:
    """Probability that the burden of a household is over ``limit``.

    Without spread the answer is 0 or 1. With ``spread_cv`` above zero the bill is
    multiplied by a lognormal factor of mean 1 and that coefficient of variation,
    so the probability is that of the bill times the factor exceeding ``limit``
    times the income. A household with no positive income (1 or less) is always
    over.

    Parameters
    ----------
    bill, income : numpy.ndarray
        Annual bill and income of each household, in dollars.
    limit : float
        Burden threshold as a fraction of the income.
    spread_cv : float
        Coefficient of variation of the factor on the bill.

    Returns
    -------
    numpy.ndarray
        Probabilities.

    Examples
    --------
    >>> b, i = np.array([100.0, 100.0]), np.array([1000.0, 1.0])
    >>> burden_probability(b, i, 0.06).tolist()
    [1.0, 1.0]
    """
    bill = np.asarray(bill, float)
    income = np.asarray(income, float)
    none = income <= 1.0
    if spread_cv <= 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (none | (bill / income > limit)).astype(float)
    var = np.log(1.0 + spread_cv**2)
    sd = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(limit * np.maximum(income, 1e-9) / bill) + var / 2.0) / sd
    prob = 0.5 * (1.0 - _ERF(z / np.sqrt(2.0)))
    prob = np.where(bill > 0.0, prob, 0.0)
    return np.where(none, 1.0, prob)


def energy_burden(
    rows: pd.DataFrame,
    thresholds: Sequence[float] = (0.06, 0.10),
    bill_factor: float = 1.0,
    spread_cv: float = 0.0,
) -> pd.DataFrame:
    """Share of the households of each tract over each burden threshold.

    The burden of a household is its annual energy bill over its income. A
    household with no positive income (income of 1 or less) counts as over every
    threshold. With ``spread_cv`` above zero each household counts with its
    probability of being over (:func:`burden_probability`).

    Parameters
    ----------
    rows : pandas.DataFrame
        ``GEOID``, ``bill`` (dollars per year), ``income`` and ``weight``
        (households), one row per dwelling and income.
    thresholds : sequence of float
        Burden limits as fractions of the income.
    bill_factor : float
        Factor applied to the bill, to bring it to another reference level.
    spread_cv : float
        Coefficient of variation of the extra spread of the bill (0 for none).

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``households`` and one column ``over_<percent>`` per
        threshold with the share of households.

    Examples
    --------
    >>> r = pd.DataFrame(
    ...     {"GEOID": "a", "bill": [100.0, 100.0], "income": [1000.0, 5000.0],
    ...      "weight": 1.0}
    ... )
    >>> energy_burden(r, thresholds=(0.06,)).loc[0, "over_6"]
    0.5
    """
    t = rows[["GEOID", "weight"]].copy()
    bill = rows["bill"].to_numpy(float) * bill_factor
    income = rows["income"].to_numpy(float)
    for limit in thresholds:
        over = burden_probability(bill, income, limit, spread_cv)
        t[f"over_{round(100 * limit)}"] = over * t["weight"].to_numpy(float)
    grouped = t.groupby("GEOID")
    out = grouped.sum()
    for limit in thresholds:
        name = f"over_{round(100 * limit)}"
        out[name] = out[name] / out["weight"]
    return out.rename(columns={"weight": "households"}).reset_index()


def poverty_line(size: np.ndarray | pd.Series) -> np.ndarray:
    """Official poverty threshold of 2018 for a household size.

    The threshold is the weighted average of the matrix of the U.S. Census Bureau
    for that number of persons (``census_2019_poverty_thresholds_2018``), without
    the distinction by children or age of the householder; households of nine or
    more persons take the last one.

    Parameters
    ----------
    size : array-like of int
        Number of persons of each household (at least 1).

    Returns
    -------
    numpy.ndarray
        Threshold in dollars per year.

    Examples
    --------
    >>> poverty_line(np.array([1, 4, 12])).tolist()
    [12784.0, 25701.0, 51393.0]
    """
    table = pd.read_csv(
        Path(__file__).parent / "data" / "poverty_thresholds_us_2018.csv"
    )
    top = int(table["size"].max())
    index = np.clip(np.asarray(size, float).astype(int), 1, top) - 1
    return table["weighted_average_threshold"].to_numpy(float)[index]


def residual_poverty(
    rows: pd.DataFrame,
    median_cost: float,
    bill_factor: float = 1.0,
    line_factor: float = 1.0,
) -> pd.DataFrame:
    """Households below the poverty line after paying the energy, by tract.

    The residual income of a household is its income minus its annual energy
    bill. A household is poor after energy when the residual is below the poverty
    line of its size (:func:`poverty_line`), and poor with a high cost when, in
    addition, its bill is above ``median_cost``. The depth is the mean shortfall
    ``(line - residual) / line`` of the households counted (it passes 1 when the
    residual is negative).

    Parameters
    ----------
    rows : pandas.DataFrame
        ``GEOID``, ``bill``, ``income``, ``size`` (persons) and ``weight``
        (households), one row per dwelling and income.
    median_cost : float
        Median annual bill of the households of the reference (already at the
        level of ``bill_factor``).
    bill_factor : float
        Factor applied to the bill.
    line_factor : float
        Factor applied to the poverty line, to bring the thresholds of 2018 to
        the dollars of the income (the Census Bureau updates them with the
        consumer price index; see :func:`price_factor`).

    Returns
    -------
    pandas.DataFrame
        ``GEOID``, ``households``, ``poor_before_energy`` and
        ``poor_before_energy_persons`` (share of households and of persons with
        income below the line), ``poor_residual``, ``poor_highcost`` (shares of
        households), ``depth_residual`` and ``depth_highcost``.

    Examples
    --------
    >>> r = pd.DataFrame({"GEOID": "a", "bill": [3000.0, 500.0],
    ...                   "income": [14000.0, 14000.0], "size": [1, 1],
    ...                   "weight": 1.0})
    >>> out = residual_poverty(r, median_cost=1000.0)
    >>> out.loc[0, ["poor_residual", "poor_highcost"]].tolist()
    [0.5, 0.5]
    """
    bill = rows["bill"].to_numpy(float) * bill_factor
    income = rows["income"].to_numpy(float)
    weight = rows["weight"].to_numpy(float)
    size = rows["size"].to_numpy(float)
    line = poverty_line(size) * line_factor
    residual = income - bill
    before = income < line
    poor = residual < line
    high = poor & (bill > median_cost)
    gap = (line - residual) / line
    t = pd.DataFrame(
        {
            "GEOID": rows["GEOID"].to_numpy(),
            "households": weight,
            "persons": weight * size,
            "before": weight * before,
            "before_persons": weight * size * before,
            "poor": weight * poor,
            "high": weight * high,
            "gap_poor": weight * poor * gap,
            "gap_high": weight * high * gap,
        }
    )
    g = t.groupby("GEOID").sum()
    out = pd.DataFrame(
        {
            "households": g["households"],
            "poor_before_energy": g["before"] / g["households"],
            "poor_before_energy_persons": g["before_persons"] / g["persons"],
            "poor_residual": g["poor"] / g["households"],
            "poor_highcost": g["high"] / g["households"],
            "depth_residual": g["gap_poor"] / g["poor"].where(g["poor"] > 0),
            "depth_highcost": g["gap_high"] / g["high"].where(g["high"] > 0),
        }
    )
    return out.reset_index()


def resampled_ratios(
    table: pd.DataFrame,
    specs: dict[str, tuple[str, str | None]],
    unit: str = "building_id",
    weight: str = "weight",
    draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Weighted ratios by tract with an interval from resampling the dwellings.

    For every tract the estimate of ``name`` is the weighted sum of its numerator
    column over the weighted sum of its denominator column (a share or a mean when
    the denominator is a 0-1 flag or absent). The interval is the 2.5 and 97.5
    percentiles of the same ratio over ``draws`` resamples of the dwellings of the
    tract, with replacement and keeping the weights of the rows of a dwelling
    together.

    Parameters
    ----------
    table : pandas.DataFrame
        ``GEOID``, ``unit``, ``weight`` and the columns of ``specs``; one row per
        dwelling and tract (several rows of a dwelling are allowed).
    specs : dict
        Name of the output and ``(numerator column, denominator column)``; the
        denominator may be ``None`` for the sum of the weights.
    unit, weight : str
        Columns that identify the sampled dwelling and its weight.
    draws, seed : int
        Number of resamples and seed of the random generator.

    Returns
    -------
    pandas.DataFrame
        ``GEOID`` and, for each name, ``name``, ``name_low`` and ``name_high``.

    Examples
    --------
    >>> t = pd.DataFrame({"GEOID": "a", "building_id": [1, 2, 3, 4],
    ...                   "weight": 1.0, "flag": [1.0, 0.0, 1.0, 0.0]})
    >>> out = resampled_ratios(t, {"share": ("flag", None)}, draws=50)
    >>> float(out.loc[0, "share"])
    0.5
    """
    rng = np.random.default_rng(seed)
    pieces = []
    for geoid, g in table.groupby("GEOID", sort=True):
        codes, units = pd.factorize(g[unit])
        n = len(units)
        w = g[weight].to_numpy(float)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
        row = {"GEOID": geoid}
        for name, (num_col, den_col) in specs.items():
            num = w * g[num_col].to_numpy(float)
            den = w * (g[den_col].to_numpy(float) if den_col else 1.0)
            num_u = np.bincount(codes, weights=num, minlength=n)
            den_u = np.bincount(codes, weights=den, minlength=n)
            total = den_u.sum()
            row[name] = float(num_u.sum() / total) if total > 0 else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                est = (counts @ num_u) / (counts @ den_u)
            row[f"{name}_low"], row[f"{name}_high"] = (
                (
                    float(np.nanpercentile(est, 2.5)),
                    float(np.nanpercentile(est, 97.5)),
                )
                if np.isfinite(est).any()
                else (np.nan, np.nan)
            )
        pieces.append(row)
    return pd.DataFrame(pieces)


def thermal_underdemand(
    current: pd.Series,
    normative: pd.Series,
    cutoffs: Sequence[float] = (0.5, 0.75, 0.9),
) -> pd.DataFrame:
    """Flag the dwellings that use less than a share of the normative energy.

    A dwelling demands less than it needs when its current energy is below a
    fraction of the energy that keeps it between 18 and 26 degrees Celsius while
    there is someone at home (the normative energy). A dwelling with no normative
    energy is not flagged.

    Parameters
    ----------
    current, normative : pandas.Series
        Annual useful energy of the dwelling, today and with the standard.
    cutoffs : sequence of float
        Fractions of the normative energy.

    Returns
    -------
    pandas.DataFrame
        ``ratio`` (current over normative, NaN with no normative energy) and one
        column ``below_<percent>`` per cutoff with 1.0 or 0.0.

    Examples
    --------
    >>> out = thermal_underdemand(pd.Series([40.0, 100.0]), pd.Series([100.0, 100.0]))
    >>> out["below_50"].tolist(), out["below_75"].tolist()
    ([1.0, 0.0], [1.0, 0.0])
    """
    cur = current.to_numpy(float)
    norm = normative.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(norm > 0.0, cur / norm, np.nan)
    out = pd.DataFrame({"ratio": ratio}, index=current.index)
    for cut in cutoffs:
        out[f"below_{round(100 * cut)}"] = (ratio < cut).astype(float)
    return out


def cost_level(over_now: np.ndarray, over_any_scenario: np.ndarray) -> np.ndarray:
    """Cost level of each household from its burden today and in the scenarios.

    Level 2 is a burden over the threshold today. Level 1 (at the limit) is a
    household that is not over today but is over in at least one scenario of climate
    and prices. Level 0 is a household that is never over.

    Parameters
    ----------
    over_now : numpy.ndarray
        Burden over the threshold today (0 or 1, or a boolean).
    over_any_scenario : numpy.ndarray
        Burden over the threshold in at least one scenario (0 or 1, or a boolean).

    Returns
    -------
    numpy.ndarray
        Integer levels 0, 1 or 2.

    Examples
    --------
    >>> cost_level(np.array([1, 0, 0]), np.array([1, 1, 0])).tolist()
    [2, 1, 0]
    """
    now = np.asarray(over_now, float) > 0.0
    ever = np.asarray(over_any_scenario, float) > 0.0
    return np.where(now, 2, np.where(ever, 1, 0)).astype(int)


def comfort_level(
    out_share: np.ndarray,
    current_heating: np.ndarray,
    normative_heating: np.ndarray,
    severe_hours: float = 0.20,
    moderate_hours: float = 0.03,
    underdemand: float = 0.5,
) -> np.ndarray:
    """Physical comfort level of each household, without any condition on income.

    Level 2 (severe) is a household that spends more than ``severe_hours`` of its
    occupied hours outside 18-26 degrees Celsius, or whose useful heating energy is
    below ``underdemand`` times the energy that the standard requires. Level 1
    (moderate) is a household over ``moderate_hours`` that is not severe. The
    moderate threshold of 3 percent is the annual tolerance of the European
    standard EN 16798-2 taken as a declared convention; it has no published
    validation. A household with no normative heating energy is not flagged by the
    under-demand rule.

    Parameters
    ----------
    out_share : numpy.ndarray
        Share of the occupied hours outside the range, cold and hot together.
    current_heating, normative_heating : numpy.ndarray
        Annual useful heating energy today and with the standard.
    severe_hours, moderate_hours, underdemand : float
        Thresholds described above.

    Returns
    -------
    numpy.ndarray
        Integer levels 0, 1 or 2.

    Examples
    --------
    >>> out = np.array([0.25, 0.05, 0.0, 0.0])
    >>> cur, norm = np.array([90.0, 90.0, 90.0, 20.0]), np.full(4, 100.0)
    >>> comfort_level(out, cur, norm).tolist()
    [2, 1, 0, 2]
    """
    out = np.asarray(out_share, float)
    flag = thermal_underdemand(
        pd.Series(np.asarray(current_heating, float)),
        pd.Series(np.asarray(normative_heating, float)),
        cutoffs=(underdemand,),
    )[f"below_{round(100 * underdemand)}"].to_numpy()
    severe = (out > severe_hours) | (flag > 0.0)
    moderate = out > moderate_hours
    return np.where(severe, 2, np.where(moderate, 1, 0)).astype(int)


def load_score(
    cost: np.ndarray,
    comfort: np.ndarray,
    cost_weight: float = 0.6,
    comfort_weight: float = 0.4,
    at_limit_fraction: float = 1.0 / 3.0,
    moderate_fraction: float = 0.5,
) -> pd.DataFrame:
    """Load score of each household and whether it is counted.

    The cost component is worth ``cost_weight`` at level 2 and ``at_limit_fraction``
    of it at level 1; the comfort component is worth ``comfort_weight`` at level 2
    and ``moderate_fraction`` of it at level 1. The score is the sum of the two, from
    0 to 1. A household is counted when its cost level or its comfort level is 2; the
    households at the limit or with moderate comfort only are not counted.

    Parameters
    ----------
    cost, comfort : numpy.ndarray
        Levels 0, 1 or 2 from :func:`cost_level` and :func:`comfort_level`.
    cost_weight, comfort_weight : float
        Weights of the two components; they must add up to 1.
    at_limit_fraction, moderate_fraction : float
        Share of the full weight given to level 1 of each component.

    Returns
    -------
    pandas.DataFrame
        ``cost_points``, ``comfort_points``, ``score`` and ``counted`` (1.0 or 0.0).

    Raises
    ------
    ValueError
        If the weights do not add up to 1 or a level is not 0, 1 or 2.

    Examples
    --------
    >>> out = load_score(np.array([2, 1, 0]), np.array([2, 2, 1]))
    >>> out["score"].round(2).tolist(), out["counted"].tolist()
    ([1.0, 0.6, 0.2], [1.0, 1.0, 0.0])
    """
    cost = np.asarray(cost)
    comfort = np.asarray(comfort)
    if not np.isclose(cost_weight + comfort_weight, 1.0):
        raise ValueError("cost_weight and comfort_weight must add up to 1")
    if not (np.isin(cost, (0, 1, 2)).all() and np.isin(comfort, (0, 1, 2)).all()):
        raise ValueError("levels must be 0, 1 or 2")
    cost_points = cost_weight * np.choose(cost, [0.0, at_limit_fraction, 1.0])
    comfort_points = comfort_weight * np.choose(comfort, [0.0, moderate_fraction, 1.0])
    return pd.DataFrame(
        {
            "cost_points": cost_points,
            "comfort_points": comfort_points,
            "score": cost_points + comfort_points,
            "counted": ((cost == 2) | (comfort == 2)).astype(float),
        }
    )


def _load_flags(table: pd.DataFrame, severe_score: float) -> pd.DataFrame:
    """Add the 0-1 columns of the measures of the load to a table of households."""
    t = table.copy()
    counted = t["counted"].to_numpy(float) > 0.0
    cost_full = t["cost"].to_numpy() == 2
    comfort_full = t["comfort"].to_numpy() == 2
    t["_value"] = t["score"].to_numpy(float) * counted
    t["_counted"] = counted.astype(float)
    t["_severe"] = (counted & (t["score"].to_numpy(float) >= severe_score - 1e-9)) * 1.0
    t["_only_cost"] = (cost_full & ~comfort_full) * 1.0
    t["_only_comfort"] = (comfort_full & ~cost_full) * 1.0
    t["_both"] = (cost_full & comfort_full) * 1.0
    t["_at_limit"] = ((t["cost"].to_numpy() == 1) & ~counted) * 1.0
    t["_moderate"] = ((t["comfort"].to_numpy() == 1) & ~counted) * 1.0
    t["_low_counted"] = t["_counted"] * t["low_income"].to_numpy(float)
    return t


def load_measures(
    table: pd.DataFrame, severe_score: float = 0.6, weight: str = "weight"
) -> pd.Series:
    """Measures of the load of one group of households, with no resampling.

    The same measures as :func:`tract_load`, for the households of ``table`` taken as a
    single group (a tract, or the state with the incomes of a tract).

    Parameters
    ----------
    table : pandas.DataFrame
        ``weight``, ``score``, ``counted``, ``cost``, ``comfort`` and ``low_income``.
    severe_score : float
        Score from which a counted household has a severe load.
    weight : str
        Column with the weight of each household.

    Returns
    -------
    pandas.Series
        ``load_value``, ``share_counted``, ``mean_score_counted``, ``severe_share``,
        ``only_cost``, ``only_comfort``, ``both``, ``at_limit_share``,
        ``moderate_share`` and ``low_income_counted``.

    Examples
    --------
    >>> cost, comfort = np.array([2, 0]), np.array([0, 0])
    >>> t = load_score(cost, comfort)
    >>> t["weight"], t["cost"], t["comfort"], t["low_income"] = 1.0, cost, comfort, 0.0
    >>> m = load_measures(t)
    >>> float(m["share_counted"]), round(float(m["load_value"]), 2)
    (0.5, 0.3)
    """
    t = _load_flags(table, severe_score)
    w = t[weight].to_numpy(float)
    total = w.sum()

    def ratio(num: str, den: str | None = None) -> float:
        top = float(w @ t[num].to_numpy(float))
        bottom = total if den is None else float(w @ t[den].to_numpy(float))
        return top / bottom if bottom > 0 else float("nan")

    return pd.Series(
        {
            "load_value": ratio("_value"),
            "share_counted": ratio("_counted"),
            "mean_score_counted": ratio("_value", "_counted"),
            "severe_share": ratio("_severe"),
            "only_cost": ratio("_only_cost"),
            "only_comfort": ratio("_only_comfort"),
            "both": ratio("_both"),
            "at_limit_share": ratio("_at_limit"),
            "moderate_share": ratio("_moderate"),
            "low_income_counted": ratio("_low_counted", "_counted"),
        }
    )


def weighted_quantiles(
    values: np.ndarray, weight: np.ndarray, probs: np.ndarray
) -> np.ndarray:
    """Weighted quantiles with linear interpolation between the cumulative midpoints.

    Parameters
    ----------
    values, weight : numpy.ndarray
        Values and their weights.
    probs : numpy.ndarray
        Probabilities between 0 and 1.

    Returns
    -------
    numpy.ndarray
        The value at each probability; the smallest and largest values outside the
        range of the midpoints.

    Examples
    --------
    >>> v, w = np.array([1.0, 2.0, 3.0]), np.ones(3)
    >>> weighted_quantiles(v, w, np.array([0.5])).tolist()
    [2.0]
    """
    v = np.asarray(values, float)
    w = np.asarray(weight, float)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    mid = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(np.asarray(probs, float), mid, v)


def map_income_by_quantile(
    native: np.ndarray,
    native_weight: np.ndarray,
    target: np.ndarray,
    target_weight: np.ndarray,
) -> np.ndarray:
    """Income of each household at the same quantile of another income distribution.

    Each household gets the income of ``target`` at its own weighted quantile of
    ``native`` (the quantile of a group of tied values is the middle of the group).
    Used to give the households of the state the income distribution of a tract while
    keeping their order.

    Parameters
    ----------
    native, native_weight : numpy.ndarray
        Income and weight of the households that are given a new income.
    target, target_weight : numpy.ndarray
        Income and weight of the distribution whose quantiles are used.

    Returns
    -------
    numpy.ndarray
        New income of each household of ``native``.

    Examples
    --------
    >>> map_income_by_quantile(np.array([1.0, 2.0, 3.0]), np.ones(3),
    ...                        np.array([10.0, 20.0, 30.0]), np.ones(3)).tolist()
    [10.0, 20.0, 30.0]
    """
    x = np.asarray(native, float)
    w = np.asarray(native_weight, float)
    unique, inverse = np.unique(x, return_inverse=True)
    group = np.bincount(inverse, weights=w)
    below = np.cumsum(group) - group
    quantile = ((below + 0.5 * group) / w.sum())[inverse]
    return weighted_quantiles(target, target_weight, quantile)


def tract_load(
    table: pd.DataFrame,
    severe_score: float = 0.6,
    min_buildings: int = 30,
    unit: str = "building_id",
    weight: str = "weight",
    draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Load of each tract: its value and the measures that go with it.

    The value of the tract is the sum of the scores of the counted households over
    all the households of the tract, which is the share of counted households times
    their mean score. Every measure comes with a 95 percent interval from resampling
    the dwellings of the tract (see :func:`resampled_ratios`); the interval covers the
    sampling of the modeled dwellings, not the error of the model.

    Parameters
    ----------
    table : pandas.DataFrame
        ``GEOID``, ``unit``, ``weight``, ``score``, ``counted``, ``cost``,
        ``comfort`` (levels 0 to 2) and ``low_income`` (0 or 1, for example an income
        below 1.5 times the poverty line of the household size).
    severe_score : float
        Score from which a counted household has a severe load.
    min_buildings : int
        Tracts with fewer modeled buildings are marked ``few_buildings``.
    unit, weight, draws, seed
        As in :func:`resampled_ratios`.

    Returns
    -------
    pandas.DataFrame
        ``GEOID``; ``buildings`` and ``few_buildings``; and, each with ``_low`` and
        ``_high``: ``load_value``, ``share_counted``, ``mean_score_counted``,
        ``severe_share``, ``only_cost``, ``only_comfort``, ``both``, ``at_limit_share``
        (not counted), ``moderate_share`` (not counted) and ``low_income_counted``
        (share of the counted households with low income).

    Examples
    --------
    >>> cost = np.array([2, 2, 0, 1, 2, 1, 0, 0, 0, 0])
    >>> comfort = np.array([2, 0, 2, 2, 1, 0, 1, 0, 0, 0])
    >>> t = load_score(cost, comfort)
    >>> t["GEOID"], t["building_id"], t["weight"] = "a", np.arange(10), 1.0
    >>> t["cost"], t["comfort"], t["low_income"] = cost, comfort, 0.0
    >>> out = tract_load(t, draws=20).iloc[0]
    >>> round(out["share_counted"], 2), round(out["mean_score_counted"], 2)
    (0.5, 0.68)
    >>> round(out["load_value"], 2), round(out["severe_share"], 2)
    (0.34, 0.4)
    """
    t = _load_flags(table, severe_score)
    specs = {
        "load_value": ("_value", None),
        "share_counted": ("_counted", None),
        "mean_score_counted": ("_value", "_counted"),
        "severe_share": ("_severe", None),
        "only_cost": ("_only_cost", None),
        "only_comfort": ("_only_comfort", None),
        "both": ("_both", None),
        "at_limit_share": ("_at_limit", None),
        "moderate_share": ("_moderate", None),
        "low_income_counted": ("_low_counted", "_counted"),
    }
    out = resampled_ratios(t, specs, unit=unit, weight=weight, draws=draws, seed=seed)
    buildings = t.groupby("GEOID")[unit].nunique().rename("buildings").reset_index()
    out = buildings.merge(out, on="GEOID")
    out.insert(2, "few_buildings", out["buildings"] < min_buildings)
    return out


def scale_relief(
    table: pd.DataFrame,
    relief: str = "relief",
    group: str = "variant",
    exclude: set[str] | None = None,
    tract: str = "GEOID",
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Bring the relief of the load of each tract to a common scale from 0 to 1.

    The relief (value of the tract before minus value after a scenario) is pooled over
    all the tracts, scenarios and years of the same group (for example the energy
    version) and each tract gets its rank in that pool. The scale is therefore common
    to the scenarios and has the same distribution as the other dimensions of the
    index, which are also ranked. A negative relief is set to zero and flagged.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per tract, scenario and year with the relief and the group column.
    relief : str
        Name of the relief column.
    group : str
        Name of the column whose values each get their own pool.
    exclude : set of str, optional
        Tracts left out of the pool (their scale is missing).
    tract : str
        Name of the tract column.
    tolerance : float
        A relief not above this value counts as no relief.

    Returns
    -------
    pandas.DataFrame
        The input rows plus ``relief_clipped`` (negative values set to zero),
        ``scale_rank`` (share of the pooled values strictly below the one of the
        row: zero for no relief, one for the highest), ``scale_p99`` (control: the
        clipped relief over the 99th percentile of the pool, at most one),
        ``worsened`` (the relief is negative) and ``no_relief`` (the clipped relief is
        not above ``tolerance``).

    Raises
    ------
    KeyError
        If a column is missing.
    ValueError
        If a pool has fewer than two valid rows.

    References
    ----------
    alkire2008_counting

    Examples
    --------
    >>> t = pd.DataFrame(
    ...     {"GEOID": list("abcd"), "variant": "x", "relief": [-0.1, 0.0, 0.1, 0.3]}
    ... )
    >>> out = scale_relief(t)
    >>> out["scale_rank"].round(2).tolist()
    [0.0, 0.0, 0.67, 1.0]
    >>> out["worsened"].tolist()
    [True, False, False, False]
    """
    for column in (relief, group, tract):
        if column not in table:
            raise KeyError(f"column {column!r} is missing.")
    out = table.copy()
    value = out[relief].to_numpy(float)
    out["relief_clipped"] = np.where(value < 0.0, 0.0, value)
    out["worsened"] = value < 0.0
    out["no_relief"] = out["relief_clipped"] <= tolerance
    out["scale_rank"] = np.nan
    out["scale_p99"] = np.nan
    valid = np.isfinite(value)
    if exclude:
        valid &= ~out[tract].isin(exclude).to_numpy()
    for _, index in out[valid].groupby(group).groups.items():
        pool = out.loc[index, "relief_clipped"].to_numpy(float)
        if len(pool) < 2:
            raise ValueError("each pool needs at least two tracts.")
        below = np.searchsorted(np.sort(pool), pool, side="left")
        out.loc[index, "scale_rank"] = below / (len(pool) - 1)
        top = float(np.quantile(pool, 0.99))
        out.loc[index, "scale_p99"] = (
            np.minimum(pool / top, 1.0) if top > 0 else np.zeros(len(pool))
        )
    out.loc[out["no_relief"] & valid, "scale_rank"] = 0.0
    return out
