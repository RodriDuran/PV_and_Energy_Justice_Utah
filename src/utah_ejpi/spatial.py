"""Spatial autocorrelation of a value by tract: Moran's I, global and local.

Moran's I says whether neighboring tracts have similar values (positive), opposite
values (negative) or no pattern. The global statistic is one number for the state;
the local one marks each tract as a cluster of high values (high-high), of low values
(low-low) or an outlier among neighbors of the opposite kind. It is a description of
the pattern, not a validation of the values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

__all__ = [
    "benjamini_hochberg",
    "global_morans_i",
    "knn_weights",
    "local_morans_i",
    "queen_weights",
]


def _row_standardize(rows: list[np.ndarray], n: int) -> sparse.csr_matrix:
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    indices = np.concatenate([np.asarray(r, int) for r in rows])
    data = np.concatenate([np.full(len(r), 1.0 / max(len(r), 1)) for r in rows])
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n))


def knn_weights(x: np.ndarray, y: np.ndarray, k: int = 6) -> sparse.csr_matrix:
    """Row-standardized weights of the ``k`` nearest tracts by distance of centroids.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates of the centroids (in meters, a projected system).
    k : int
        Number of neighbors of every tract.

    Returns
    -------
    scipy.sparse.csr_matrix
        Matrix with ``1 / k`` where the column is one of the ``k`` neighbors of the row.

    Raises
    ------
    ValueError
        If ``k`` is not between 1 and the number of tracts minus one.

    Examples
    --------
    >>> w = knn_weights(np.arange(5.0), np.zeros(5), k=2)
    >>> w.shape, float(w.sum(axis=1).min())
    ((5, 5), 1.0)
    """
    points = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    if not 1 <= k < len(points):
        raise ValueError("k must be between 1 and the number of tracts minus one.")
    _, nearest = cKDTree(points).query(points, k=k + 1)
    return _row_standardize([row[1:] for row in nearest], len(points))


def queen_weights(
    geometries: list, buffer: float = 0.0, fallback_k: int = 1
) -> sparse.csr_matrix:
    """Row-standardized weights of the tracts that touch each other (queen contiguity).

    Two tracts are neighbors when their polygons share a border or a corner. A tract
    with no neighbor (an island) takes its ``fallback_k`` nearest tracts by centroid,
    so that no row is empty.

    Parameters
    ----------
    geometries : list
        Polygons (``shapely`` geometries) in a projected system measured in meters.
    buffer : float
        Distance in meters by which every polygon is widened before looking for
        contact, to close the small gaps of generalized boundaries.
    fallback_k : int
        Neighbors given to an island.

    Returns
    -------
    scipy.sparse.csr_matrix
        Weights with ``1 / (number of neighbors)`` in each row.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> w = queen_weights([box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)])
    >>> w.toarray().round(2).tolist()
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    """
    from shapely import STRtree

    shapes = [g.buffer(buffer) if buffer else g for g in geometries]
    tree = STRtree(shapes)
    rows = []
    for i, shape in enumerate(shapes):
        found = tree.query(shape, predicate="intersects")
        rows.append(np.array([j for j in found if j != i], dtype=int))
    centroids = np.array([[g.centroid.x, g.centroid.y] for g in geometries])
    for i, row in enumerate(rows):
        if len(row) == 0:
            distance = np.hypot(*(centroids - centroids[i]).T)
            distance[i] = np.inf
            rows[i] = np.argsort(distance)[:fallback_k]
    return _row_standardize(rows, len(geometries))


def global_morans_i(
    values: np.ndarray,
    weights: sparse.csr_matrix,
    permutations: int = 999,
    seed: int = 0,
) -> dict[str, float]:
    """Global Moran's I with a permutation test.

    Parameters
    ----------
    values : numpy.ndarray
        Value of each tract (no missing values).
    weights : scipy.sparse.csr_matrix
        Row-standardized weights.
    permutations : int
        Number of random rearrangements of the values for the test.
    seed : int
        Seed of the random generator.

    Returns
    -------
    dict
        ``i`` (the statistic), ``expected`` (value without pattern, ``-1 / (n - 1)``),
        ``z`` (distance of the statistic to the mean of the permutations in standard
        deviations) and ``p`` (two-sided pseudo p-value).

    References
    ----------
    Moran (1950), ``moran1950_notes`` in ``references.bib``.

    Examples
    --------
    >>> x = np.array([0.0, 0, 0, 1, 1, 1])
    >>> w = knn_weights(np.arange(6.0), np.zeros(6), k=2)
    >>> round(global_morans_i(x, w, 99)["i"], 3)
    0.667
    """
    x = np.asarray(values, float)
    z = x - x.mean()
    denominator = float(z @ z)
    statistic = float(z @ (weights @ z)) / denominator
    rng = np.random.default_rng(seed)
    draws = np.empty(permutations)
    for k in range(permutations):
        p = rng.permutation(z)
        draws[k] = float(p @ (weights @ p)) / denominator
    expected = -1.0 / (len(x) - 1)
    extreme = np.sum(np.abs(draws - expected) >= abs(statistic - expected))
    return {
        "i": statistic,
        "expected": expected,
        "z": (statistic - draws.mean()) / draws.std(ddof=1),
        "p": float((extreme + 1) / (permutations + 1)),
    }


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Adjust p-values to control the false discovery rate (Benjamini-Hochberg).

    Examples
    --------
    >>> benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5])).round(3).tolist()
    [0.04, 0.053, 0.053, 0.5]
    """
    p = np.asarray(p, float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def local_morans_i(
    values: np.ndarray,
    weights: sparse.csr_matrix,
    permutations: int = 999,
    seed: int = 0,
) -> pd.DataFrame:
    """Local Moran's I of every tract, with a conditional permutation test.

    The value of the tract is kept and the values of its neighbors are replaced by
    values drawn from the other tracts, ``permutations`` times. The p-values are
    adjusted for the many tests with the Benjamini-Hochberg rule.

    Parameters
    ----------
    values : numpy.ndarray
        Value of each tract (no missing values).
    weights : scipy.sparse.csr_matrix
        Row-standardized weights.
    permutations : int
        Number of draws for each tract.
    seed : int
        Seed of the random generator.

    Returns
    -------
    pandas.DataFrame
        One row per tract: ``i`` (local statistic), ``quadrant`` (``"HH"`` high with
        high neighbors, ``"LL"``, ``"HL"`` high among low, ``"LH"``), ``p``,
        ``p_adjusted`` and ``significant`` (``p_adjusted`` under 0.05).

    References
    ----------
    Anselin (1995), ``anselin1995_lisa``; Benjamini and Hochberg (1995),
    ``benjamini1995_fdr``, both in ``references.bib``.

    Examples
    --------
    >>> x = np.array([0.0, 0, 0, 1, 1, 1])
    >>> w = knn_weights(np.arange(6.0), np.zeros(6), k=2)
    >>> local_morans_i(x, w, 99)["quadrant"].iloc[[0, 5]].tolist()
    ['LL', 'HH']
    """
    x = np.asarray(values, float)
    n = len(x)
    z = x - x.mean()
    m2 = float(z @ z) / n
    lag = weights @ z
    local = z / m2 * lag
    rng = np.random.default_rng(seed)
    p = np.empty(n)
    for i in range(n):
        row = weights.getrow(i)
        k = row.nnz
        others = np.delete(z, i)
        draw = rng.random((permutations, n - 1)).argpartition(k - 1, axis=1)[:, :k]
        simulated = z[i] / m2 * others[draw].mean(axis=1)
        extreme = np.sum(np.abs(simulated) >= abs(local[i]))
        p[i] = (extreme + 1) / (permutations + 1)
    quadrant = np.where(
        z > 0, np.where(lag > 0, "HH", "HL"), np.where(lag > 0, "LH", "LL")
    )
    adjusted = benjamini_hochberg(p)
    return pd.DataFrame(
        {
            "i": local,
            "quadrant": quadrant,
            "p": p,
            "p_adjusted": adjusted,
            "significant": adjusted < 0.05,
        }
    )
