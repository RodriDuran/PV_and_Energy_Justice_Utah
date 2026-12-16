"""Tests of the tract master table helpers."""

import pandas as pd
import pytest

from utah_ejpi.geography import (
    build_tract_crosswalk,
    move_counts_to_2020_tracts,
    resstock_gisjoin_to_geoid,
)


def test_gisjoin_to_geoid():
    s = pd.Series(["G4900010100100", "G0100010020100"])
    assert resstock_gisjoin_to_geoid(s).tolist() == ["49001100100", "01001020100"]


def _split_tract():
    """One 2010 tract that splits in two 2020 tracts, 3 to 1 in dwellings."""
    housing = pd.DataFrame(
        {
            "GEOID_BLOCK": ["490010001000001", "490010002000001"],
            "H3_002N": [30, 10],
        }
    )
    rows = [("000100", "0001", 100.0), ("000200", "0001", 100.0)]
    rel = pd.DataFrame(
        {
            "STATE_2010": "49",
            "COUNTY_2010": "001",
            "TRACT_2010": "000100",
            "STATE_2020": "49",
            "COUNTY_2020": "001",
            "TRACT_2020": [r[0] for r in rows],
            "BLK_2020": [r[1] for r in rows],
            "AREALAND_INT": [r[2] for r in rows],
        }
    )
    rel.loc[1, "TRACT_2020"] = "000200"
    housing["GEOID_BLOCK"] = ["490010001000001", "490010002000001"]
    return housing, rel


def test_the_crosswalk_splits_a_tract_by_the_dwellings_of_its_parts():
    housing, rel = _split_tract()
    cross = build_tract_crosswalk(housing, rel, "49")
    assert cross["GEOID_TRACT_10"].unique().tolist() == ["49001000100"]
    assert cross["share"].tolist() == pytest.approx([0.75, 0.25])
    assert cross["share"].sum() == pytest.approx(1.0)


def test_moving_counts_keeps_the_total_and_combines_the_margins():
    housing, rel = _split_tract()
    cross = build_tract_crosswalk(housing, rel, "49")
    table = pd.DataFrame(
        {
            "GEOID": ["49001000100"],
            "variable": ["B1_001"],
            "estimate": ["200"],
            "moe": ["40"],
        }
    )
    out = move_counts_to_2020_tracts(table, cross)
    assert out["estimate"].sum() == pytest.approx(200.0)
    assert out["estimate"].tolist() == pytest.approx([150.0, 50.0])
    assert out["moe"].tolist() == pytest.approx([30.0, 10.0])


def test_the_crosswalk_fails_when_a_block_with_dwellings_is_missing():
    housing, rel = _split_tract()
    with pytest.raises(ValueError, match="not in the relationship file"):
        build_tract_crosswalk(housing, rel.iloc[:1], "49")
