"""Utility and tax jurisdiction that serve each census tract.

The households of a tract do not always buy energy from the same company or
live in the same city. This module assigns each tract to the service
territories (polygons of a utility layer) and to the tax jurisdictions (cities
and counties) it overlaps, with the share of the tract's households in each, so
the cost of the energy block can be calculated with the right tariff.

The shares are built from census blocks, the smallest unit with a household
count: each block is split among the territories it overlaps in proportion to
the overlapping area (a block that lies in two overlapping territories goes
half to each when the overlaps are equal) and the households of the block
(occupied housing units) weight the blocks inside the tract. The part of a
block that no territory covers is *unassigned* and goes to a fallback tariff
that the caller names. Nothing about a state is written in the functions: the
layers, the crosswalk of territory names to tariffs and the fallbacks are
arguments.

The territory layers are approximations (some are drawn with county shapes);
``compare_with_reference`` measures the assignment against the customers that
each utility reports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "apply_city_territory",
    "block_territory_shares",
    "compare_with_reference",
    "match_places_to_jurisdictions",
    "normalise_place_name",
    "read_block_places",
    "tract_assignment",
    "tract_group_shares",
]

_AREA_CRS = 5070
_PLACE_WORDS = r"\b(city|town|village|cdp|municipality|borough)\b"


def block_territory_shares(
    blocks,
    territories,
    block_id: str = "GEOID20",
    name_col: str = "NAME",
    crs: int = _AREA_CRS,
    rank: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Split each census block among the service territories that cover it.

    Parameters
    ----------
    blocks : geopandas.GeoDataFrame
        Block polygons with the column ``block_id``.
    territories : geopandas.GeoDataFrame
        Territory polygons with the column ``name_col``; several polygons may
        share a name and territories may overlap.
    block_id : str
        Column of ``blocks`` that identifies each block.
    name_col : str
        Column of ``territories`` with the name of the territory.
    crs : int
        Equal-area coordinate system used to measure areas.
    rank : mapping of str to int, optional
        Priority of each territory name (lower wins; names not listed have
        rank 0). Where territories of different rank overlap, the area goes to
        the lower rank and the territories of higher rank keep only what is
        left. Use it when a layer draws a utility as a background that contains
        the territories of smaller utilities. Territories of the same rank that
        overlap split the area in proportion to their overlapping areas.

    Returns
    -------
    pandas.DataFrame
        Columns ``block_id``, ``territory`` and ``share``. For each block the
        shares add to one; the uncovered part has ``territory`` missing.

    Raises
    ------
    ImportError
        If geopandas is not installed (``pip install utah-ejpi[geo]``).

    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> b = gpd.GeoDataFrame({"GEOID20": ["b1"]}, geometry=[box(0, 0, 2, 2)], crs=5070)
    >>> t = gpd.GeoDataFrame({"NAME": ["A"]}, geometry=[box(0, 0, 1, 2)], crs=5070)
    >>> block_territory_shares(b, t)["share"].round(2).tolist()
    [0.5, 0.5]
    """
    try:
        import geopandas as gpd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("geopandas is required: pip install utah-ejpi[geo]") from exc
    b = blocks[[block_id, "geometry"]].to_crs(crs).copy()
    t = territories[[name_col, "geometry"]].to_crs(crs).copy()
    b["geometry"] = b.geometry.buffer(0)
    t["geometry"] = t.geometry.buffer(0)
    if rank:
        t = _apply_rank(t, name_col, rank)
    b["_area"] = b.geometry.area
    pieces = gpd.overlay(b, t, how="intersection", keep_geom_type=False)
    pieces["geometry"] = pieces.geometry.map(_polygon_part)
    pieces = pieces[~pieces.geometry.is_empty]
    pieces["_a"] = pieces.geometry.area
    by_name = pieces.groupby([block_id, name_col], as_index=False)["_a"].sum()
    total = by_name.groupby(block_id)["_a"].transform("sum")
    union = t.dissolve()
    covered = gpd.overlay(
        b, union[["geometry"]], how="intersection", keep_geom_type=False
    )
    covered["geometry"] = covered.geometry.map(_polygon_part)
    covered = covered[~covered.geometry.is_empty]
    covered["_c"] = covered.geometry.area
    cover = covered.set_index(block_id)["_c"]
    area = b.set_index(block_id)["_area"]
    frac = (cover / area).clip(upper=1.0).reindex(area.index).fillna(0.0)
    by_name["share"] = by_name["_a"] / total * by_name[block_id].map(frac)
    out = by_name.rename(columns={block_id: "block_id", name_col: "territory"})[
        ["block_id", "territory", "share"]
    ]
    rest = pd.DataFrame(
        {"block_id": area.index, "territory": np.nan, "share": 1.0 - frac.to_numpy()}
    )
    rest = rest[rest["share"] > 1e-9]
    out = pd.concat([out, rest], ignore_index=True)
    return out[out["share"] > 1e-12].reset_index(drop=True)


def _polygon_part(geom):
    """Keep only the polygons of a geometry (overlays can return collections)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        parts = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        return unary_union(parts) if parts else Polygon()
    return Polygon()


def _apply_rank(t, name_col: str, rank: Mapping[str, int]):
    """Remove from each territory the area of the territories of lower rank."""
    t = t.copy()
    t["_rank"] = t[name_col].map(rank).fillna(0).astype(int)
    for r in sorted(t["_rank"].unique())[1:]:
        better = t.loc[t["_rank"] < r, "geometry"]
        if better.empty:
            continue
        cover = better.union_all()
        mask = t["_rank"] == r
        t.loc[mask, "geometry"] = t.loc[mask, "geometry"].difference(cover)
    t = t[~t.geometry.is_empty]
    return t.drop(columns="_rank")


def apply_city_territory(
    block_shares: pd.DataFrame,
    block_places: pd.DataFrame,
    city_territory: pd.DataFrame,
) -> pd.DataFrame:
    """Give the blocks of a city to the municipal utility of that city.

    A municipal utility serves its city; its polygon in a utility layer can be
    smaller than the city. For the cities listed, every block inside the city
    goes entirely to the utility, whatever the polygons say.

    Parameters
    ----------
    block_shares : pandas.DataFrame
        Output of ``block_territory_shares``.
    block_places : pandas.DataFrame
        Output of ``read_block_places``.
    city_territory : pandas.DataFrame
        Columns ``place_fips`` and ``territory``: the utility of each city.

    Returns
    -------
    pandas.DataFrame
        Same columns as ``block_shares``; the blocks of the listed cities have
        one row with share one.

    Examples
    --------
    >>> bs = pd.DataFrame({"block_id": ["b1", "b1", "b2"],
    ...                    "territory": ["bg", np.nan, "bg"],
    ...                    "share": [0.6, 0.4, 1.0]})
    >>> bp = pd.DataFrame({"block_id": ["b1", "b2"], "place_fips": ["10", ""]})
    >>> ct = pd.DataFrame({"place_fips": ["10"], "territory": ["city"]})
    >>> apply_city_territory(bs, bp, ct).values.tolist()
    [['b2', 'bg', 1.0], ['b1', 'city', 1.0]]
    """
    owner = block_places.merge(city_territory, on="place_fips")[
        ["block_id", "territory"]
    ]
    kept = block_shares[~block_shares["block_id"].isin(owner["block_id"])]
    owner = owner.assign(share=1.0)
    return pd.concat([kept, owner], ignore_index=True)


def read_block_places(path: str | Path) -> pd.DataFrame:
    """Read a census block assignment file of incorporated places.

    Parameters
    ----------
    path : path-like
        Pipe-separated file with the columns ``BLOCKID`` and ``PLACEFP``
        (``BlockAssign_ST<fips>_<state>_INCPLACE_CDP.txt``).

    Returns
    -------
    pandas.DataFrame
        Columns ``block_id`` and ``place_fips`` (empty string outside any
        place); one row per block.

    Raises
    ------
    ValueError
        If the file does not have the expected columns.

    References
    ----------
    U.S. Census Bureau, 2020 Census block assignment files.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> p = pathlib.Path(tempfile.mkdtemp()) / "baf.txt"
    >>> rows = ["BLOCKID|PLACEFP", "490011001001000|", "490011001001001|62230"]
    >>> _ = p.write_text(chr(10).join(rows))
    >>> read_block_places(p)["place_fips"].tolist()
    ['', '62230']
    """
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
    if not {"BLOCKID", "PLACEFP"} <= set(df.columns):
        raise ValueError("expected the columns BLOCKID and PLACEFP")
    return df.rename(columns={"BLOCKID": "block_id", "PLACEFP": "place_fips"})


def normalise_place_name(name: str) -> str:
    """Reduce a place name to the form used to match lists of places.

    Parameters
    ----------
    name : str
        Name such as ``"Provo city"`` or ``"St. George"``.

    Returns
    -------
    str
        Lower case, without the words city, town, village or CDP, without
        punctuation and with ``saint`` for ``st``.

    Examples
    --------
    >>> normalise_place_name("St. George city")
    'saint george'
    >>> normalise_place_name("Salt Lake City")
    'salt lake'
    """
    s = re.sub(_PLACE_WORDS, " ", str(name).lower())
    s = re.sub(r"\bst\b\.?", "saint", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_places_to_jurisdictions(
    places: pd.DataFrame,
    jurisdictions: pd.DataFrame,
    overrides: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Link each place to the tax jurisdiction with the same name and county.

    Parameters
    ----------
    places : pandas.DataFrame
        Columns ``place_fips``, ``name`` and ``county_fips``.
    jurisdictions : pandas.DataFrame
        Columns ``jurisdiction_id``, ``name`` and ``county_fips``.
    overrides : pandas.DataFrame, optional
        Reviewed links that win over the name match: columns ``place_fips``,
        ``county_fips`` and ``jurisdiction_id``.

    Returns
    -------
    pandas.DataFrame
        One row per place and county with ``jurisdiction_id`` (missing when no
        jurisdiction matches) and ``method`` (``"override"``, ``"name"`` or
        ``"none"``), so the unmatched places can be reviewed by hand.

    Examples
    --------
    >>> p = pd.DataFrame({"place_fips": ["62230"], "name": ["Provo city"],
    ...                   "county_fips": ["49049"]})
    >>> j = pd.DataFrame({"jurisdiction_id": ["25-090"], "name": ["Provo"],
    ...                   "county_fips": ["49049"]})
    >>> match_places_to_jurisdictions(p, j)["jurisdiction_id"].tolist()
    ['25-090']
    """
    p = places.copy()
    j = jurisdictions.copy()
    p["_key"] = p["name"].map(normalise_place_name)
    j["_key"] = j["name"].map(normalise_place_name)
    j = j.drop_duplicates(["_key", "county_fips"])
    out = p.merge(
        j[["_key", "county_fips", "jurisdiction_id"]],
        on=["_key", "county_fips"],
        how="left",
    )
    out["method"] = np.where(out["jurisdiction_id"].notna(), "name", "none")
    if overrides is not None and len(overrides):
        o = overrides.set_index(["place_fips", "county_fips"])["jurisdiction_id"]
        idx = pd.MultiIndex.from_frame(out[["place_fips", "county_fips"]])
        hit = idx.isin(o.index)
        out.loc[hit, "jurisdiction_id"] = o.reindex(idx[hit]).to_numpy()
        out.loc[hit, "method"] = "override"
    return out.drop(columns="_key").reset_index(drop=True)


def tract_assignment(
    block_shares: pd.DataFrame,
    units: pd.Series,
    territory_tariff: pd.DataFrame,
    block_jurisdiction: pd.Series,
    energy_type: str,
    fallback_tariff: str,
    fallback_jurisdiction: str,
    fallback_tier: str = "state_average",
) -> pd.DataFrame:
    """Assign each tract to tariffs and jurisdictions by household share.

    Parameters
    ----------
    block_shares : pandas.DataFrame
        Output of ``block_territory_shares``.
    units : pandas.Series
        Occupied housing units of each block, indexed by block identifier.
    territory_tariff : pandas.DataFrame
        Columns ``territory``, ``tariff_id`` and ``tier`` (one of the levels of
        the assignment table, for example ``"real_tariff"``).
    block_jurisdiction : pandas.Series
        Tax jurisdiction of each block, indexed by block identifier; blocks
        without a value use ``fallback_jurisdiction``.
    energy_type : str
        Energy type written in the table.
    fallback_tariff : str
        Tariff of the unassigned part and of territories that have no tariff in
        ``territory_tariff``.
    fallback_jurisdiction : str
        Jurisdiction of blocks outside any known place.
    fallback_tier : str
        Level written for the fallback rows.

    Returns
    -------
    pandas.DataFrame
        Table that satisfies the assignment contract: ``GEOID`` (the first 11
        characters of the block identifier), ``energy_type``, ``tariff_id``,
        ``jurisdiction_id``, ``share`` and ``tier``. Tracts without occupied
        housing units are left out.

    Examples
    --------
    >>> bs = pd.DataFrame({"block_id": ["49001000100001"] * 2,
    ...                    "territory": ["A", np.nan], "share": [0.75, 0.25]})
    >>> u = pd.Series({"49001000100001": 10})
    >>> tt = pd.DataFrame({"territory": ["A"], "tariff_id": ["ta"],
    ...                    "tier": ["real_tariff"]})
    >>> j = pd.Series({"49001000100001": "c1"})
    >>> out = tract_assignment(bs, u, tt, j, "electricity", "avg", "UT")
    >>> out[["tariff_id", "share"]].values.tolist()
    [['avg', 0.25], ['ta', 0.75]]
    """
    d = block_shares.merge(territory_tariff, on="territory", how="left")
    unmatched = d["tariff_id"].isna()
    d.loc[unmatched, "tariff_id"] = fallback_tariff
    d.loc[unmatched, "tier"] = fallback_tier
    d["jurisdiction_id"] = (
        d["block_id"].map(block_jurisdiction).fillna(fallback_jurisdiction)
    )
    d["households"] = d["share"] * d["block_id"].map(units).fillna(0.0)
    d["GEOID"] = d["block_id"].str[:11]
    g = d.groupby(["GEOID", "tariff_id", "jurisdiction_id", "tier"], as_index=False)[
        "households"
    ].sum()
    total = g.groupby("GEOID")["households"].transform("sum")
    g = g[total > 0].copy()
    g["share"] = g["households"] / total[total > 0]
    g["energy_type"] = energy_type
    cols = ["GEOID", "energy_type", "tariff_id", "jurisdiction_id", "share", "tier"]
    return (
        g[cols]
        .sort_values(["GEOID", "tariff_id", "jurisdiction_id"])
        .reset_index(drop=True)
    )


def compare_with_reference(
    assignment: pd.DataFrame,
    tract_households: pd.Series,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the households assigned to each tariff with a reference count.

    Parameters
    ----------
    assignment : pandas.DataFrame
        Output of ``tract_assignment`` for one energy type.
    tract_households : pandas.Series
        Households of each tract, indexed by ``GEOID``.
    reference : pandas.DataFrame
        Columns ``tariff_id`` and ``customers``: the residential customers that
        each utility reports.

    Returns
    -------
    pandas.DataFrame
        One row per tariff with ``assigned`` households, ``customers`` and
        ``relative_difference`` = (assigned - customers) / customers.

    Examples
    --------
    >>> a = pd.DataFrame({"GEOID": ["t1"], "tariff_id": ["x"], "share": [1.0]})
    >>> compare_with_reference(a, pd.Series({"t1": 90.0}),
    ...     pd.DataFrame({"tariff_id": ["x"], "customers": [100.0]}))[
    ...     "relative_difference"].round(2).tolist()
    [-0.1]
    """
    a = assignment.copy()
    a["assigned"] = a["share"] * a["GEOID"].map(tract_households)
    got = a.groupby("tariff_id", as_index=False)["assigned"].sum()
    out = reference.merge(got, on="tariff_id", how="outer")
    out["assigned"] = out["assigned"].fillna(0.0)
    out["relative_difference"] = (out["assigned"] - out["customers"]) / out["customers"]
    return out[["tariff_id", "assigned", "customers", "relative_difference"]]


def tract_group_shares(
    shares: pd.DataFrame,
    units: pd.Series,
    group_of: Mapping[str, str],
    default: str,
) -> pd.DataFrame:
    """Share of the households of each tract in each group of utilities.

    The households of a block are split among the utilities with the shares of
    ``shares``; the utilities are grouped (for example by the rebate program that
    reaches their customers) and the groups are added up by tract. Households of a
    block that no utility covers go to ``default``.

    Parameters
    ----------
    shares : pandas.DataFrame
        Output of ``block_territory_shares``: ``block_id``, ``territory`` and
        ``share``.
    units : pandas.Series
        Occupied housing units of each block, indexed by ``block_id``.
    group_of : mapping
        Group of each territory name; a territory that is not in it goes to
        ``default``.
    default : str
        Group of the territories that are not in ``group_of`` and of the households
        that no territory covers.

    Returns
    -------
    pandas.DataFrame
        Columns ``GEOID`` (the first 11 characters of the block), ``group`` and
        ``share``; the shares of a tract add up to 1. A tract without households has
        all its share in ``default``.

    Examples
    --------
    >>> s = pd.DataFrame({"block_id": ["49001000100001", "49001000100001"],
    ...     "territory": ["rmp", "city"], "share": [0.5, 0.25]})
    >>> out = tract_group_shares(s, pd.Series({"49001000100001": 100.0}),
    ...     {"rmp": "a", "city": "b"}, "a")
    >>> out.set_index("group")["share"].round(2).to_dict()
    {'a': 0.75, 'b': 0.25}
    """
    s = shares.copy()
    s["group"] = s["territory"].map(group_of).fillna(default)
    s["households"] = s["block_id"].map(units).fillna(0.0) * s["share"]
    s["GEOID"] = s["block_id"].str[:11]
    got = s.groupby(["GEOID", "group"])["households"].sum()
    total = units.groupby(units.index.str[:11]).sum()
    wide = got.unstack(fill_value=0.0).reindex(total.index, fill_value=0.0)
    if default not in wide.columns:
        wide[default] = 0.0
    wide[default] = wide[default] + (total - wide.sum(axis=1)).clip(lower=0.0)
    empty = wide.sum(axis=1) <= 0.0
    wide.loc[empty, default] = 1.0
    wide = wide.div(wide.sum(axis=1), axis=0)
    wide.index.name = "GEOID"
    out = wide.stack().rename("share").reset_index()
    out.columns = ["GEOID", "group", "share"]
    return out
