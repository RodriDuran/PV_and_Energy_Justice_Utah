"""Tests of the assignment of tracts to territories and jurisdictions."""

import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from utah_ejpi.energy_cost import ASSIGNMENT_CONTRACT  # noqa: E402
from utah_ejpi.service_territory import (  # noqa: E402
    apply_city_territory,
    block_territory_shares,
    compare_with_reference,
    match_places_to_jurisdictions,
    normalise_place_name,
    read_block_places,
    tract_assignment,
    tract_group_shares,
)
from utah_ejpi.utils import validate_table  # noqa: E402


@pytest.fixture
def blocks():
    # Two tracts of two blocks each; every block is a 1 x 1 square.
    ids = ["490010001001000", "490010001001001", "490010002001000", "490010002001001"]
    geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1), box(3, 0, 4, 1)]
    return gpd.GeoDataFrame({"GEOID20": ids}, geometry=geoms, crs=5070)


@pytest.fixture
def territories():
    # A covers the first block and half of the second; B covers the second block
    # and the third (so A and B overlap on half of the second block); the fourth
    # block is covered by nobody.
    return gpd.GeoDataFrame(
        {"NAME": ["A", "B"]},
        geometry=[box(0, 0, 1.5, 1), box(1, 0, 3, 1)],
        crs=5070,
    )


def test_block_shares_split_overlaps_and_keep_the_uncovered_part(blocks, territories):
    s = block_territory_shares(blocks, territories)
    by_block = s.groupby("block_id")["share"].sum()
    np.testing.assert_allclose(by_block, 1.0)
    pick = lambda b, t: float(  # noqa: E731
        s[(s.block_id == b) & (s.territory.fillna("none") == t)]["share"].iloc[0]
    )
    assert pick("490010001001000", "A") == pytest.approx(1.0)
    # Second block: A covers 0.5 and B covers 1.0; the overlapping part counts
    # for both, so the block goes 1/3 to A and 2/3 to B.
    assert pick("490010001001001", "A") == pytest.approx(1 / 3)
    assert pick("490010001001001", "B") == pytest.approx(2 / 3)
    assert pick("490010002001001", "none") == pytest.approx(1.0)


def test_tract_assignment_weights_blocks_by_households(blocks, territories):
    s = block_territory_shares(blocks, territories)
    units = pd.Series(
        {
            "490010001001000": 30,
            "490010001001001": 10,
            "490010002001000": 5,
            "490010002001001": 5,
        }
    )
    tariffs = pd.DataFrame(
        {
            "territory": ["A", "B"],
            "tariff_id": ["tariff_a", "tariff_b"],
            "tier": ["real_tariff", "real_tariff"],
        }
    )
    city = pd.Series({"490010001001000": "c1", "490010001001001": "c1"})
    out = tract_assignment(s, units, tariffs, city, "electricity", "avg", "UT-STATE")
    validate_table(out, ASSIGNMENT_CONTRACT)
    first = out[out.GEOID == "49001000100"].set_index("tariff_id")["share"]
    assert first["tariff_a"] == pytest.approx((30 + 10 / 3) / 40)
    assert first["tariff_b"] == pytest.approx((10 * 2 / 3) / 40)
    second = out[out.GEOID == "49001000200"].set_index("tariff_id")
    assert second.loc["tariff_b", "share"] == pytest.approx(0.5)
    assert second.loc["avg", "share"] == pytest.approx(0.5)
    assert second.loc["avg", "tier"] == "state_average"
    assert set(second["jurisdiction_id"]) == {"UT-STATE"}


def test_tract_without_households_is_left_out(blocks, territories):
    s = block_territory_shares(blocks, territories)
    units = pd.Series(dict.fromkeys(blocks["GEOID20"], 0))
    tariffs = pd.DataFrame(
        {"territory": ["A"], "tariff_id": ["x"], "tier": ["real_tariff"]}
    )
    out = tract_assignment(s, units, tariffs, pd.Series(dtype=str), "gas", "avg", "UT")
    assert out.empty


def test_compare_with_reference_reports_each_tariff():
    a = pd.DataFrame(
        {"GEOID": ["t1", "t2"], "tariff_id": ["x", "y"], "share": [1.0, 1.0]}
    )
    ref = pd.DataFrame({"tariff_id": ["x", "y"], "customers": [100.0, 40.0]})
    out = compare_with_reference(a, pd.Series({"t1": 110.0, "t2": 30.0}), ref)
    assert out.set_index("tariff_id")["relative_difference"].round(3).to_dict() == {
        "x": 0.1,
        "y": -0.25,
    }


def test_place_names_are_normalised_and_matched_by_county():
    assert normalise_place_name("St. George city") == "saint george"
    assert normalise_place_name("Salt Lake City") == normalise_place_name("Salt Lake")
    places = pd.DataFrame(
        {
            "place_fips": ["62230", "99999", "11111"],
            "name": ["Provo city", "Springdale town", "Oddville"],
            "county_fips": ["49049", "49053", "49001"],
        }
    )
    jur = pd.DataFrame(
        {
            "jurisdiction_id": ["25-090", "27-100"],
            "name": ["Provo", "Springdale"],
            "county_fips": ["49049", "49053"],
        }
    )
    over = pd.DataFrame(
        {
            "place_fips": ["11111"],
            "county_fips": ["49001"],
            "jurisdiction_id": ["01-777"],
        }
    )
    out = match_places_to_jurisdictions(places, jur, over).set_index("place_fips")
    assert out.loc["62230", "jurisdiction_id"] == "25-090"
    assert out.loc["11111", "method"] == "override"
    unmatched = match_places_to_jurisdictions(places, jur)
    assert unmatched.set_index("place_fips").loc["11111", "method"] == "none"


def test_read_block_places_checks_the_columns(tmp_path):
    good = tmp_path / "baf.txt"
    good.write_text("BLOCKID|PLACEFP\n490010001001000|\n490010001001001|62230\n")
    assert read_block_places(good)["place_fips"].tolist() == ["", "62230"]
    bad = tmp_path / "bad.txt"
    bad.write_text("A|B\n1|2\n")
    with pytest.raises(ValueError, match="BLOCKID"):
        read_block_places(bad)


def test_rank_gives_the_area_to_the_nested_territory_first():
    block = gpd.GeoDataFrame({"GEOID20": ["b"]}, geometry=[box(0, 0, 2, 1)], crs=5070)
    terr = gpd.GeoDataFrame(
        {"NAME": ["background", "city"]},
        geometry=[box(-5, -5, 9, 9), box(0, 0, 1, 1)],
        crs=5070,
    )
    plain = block_territory_shares(block, terr).set_index("territory")["share"]
    assert plain["city"] == pytest.approx(1 / 3)
    ranked = block_territory_shares(
        block, terr, rank={"background": 1, "city": 0}
    ).set_index("territory")["share"]
    assert ranked["city"] == pytest.approx(0.5)
    assert ranked["background"] == pytest.approx(0.5)


def test_city_territory_replaces_the_polygon_shares_of_its_blocks():
    shares = pd.DataFrame(
        {
            "block_id": ["b1", "b1", "b2", "b3"],
            "territory": ["bg", np.nan, "bg", "coop"],
            "share": [0.6, 0.4, 1.0, 1.0],
        }
    )
    places = pd.DataFrame(
        {"block_id": ["b1", "b2", "b3"], "place_fips": ["10", "20", ""]}
    )
    city = pd.DataFrame({"place_fips": ["10"], "territory": ["city"]})
    out = apply_city_territory(shares, places, city)
    assert out[out.block_id == "b1"]["territory"].tolist() == ["city"]
    assert out[out.block_id == "b1"]["share"].tolist() == [1.0]
    assert set(out[out.block_id != "b1"]["territory"]) == {"bg", "coop"}


def test_a_territory_with_the_fallback_tariff_keeps_its_own_level():
    shares = pd.DataFrame(
        {
            "block_id": ["49001000100001"] * 2,
            "territory": ["A", np.nan],
            "share": [0.5, 0.5],
        }
    )
    tariffs = pd.DataFrame(
        {"territory": ["A"], "tariff_id": ["same"], "tier": ["real_tariff"]}
    )
    out = tract_assignment(
        shares,
        pd.Series({"49001000100001": 10}),
        tariffs,
        pd.Series(dtype=str),
        "natural_gas",
        "same",
        "UT",
    )
    assert set(out["tier"]) == {"real_tariff", "state_average"}
    assert out["share"].tolist() == [0.5, 0.5]


def test_tract_group_shares_add_up_and_send_the_rest_to_the_default():
    shares = pd.DataFrame(
        {
            "block_id": ["49001000100001", "49001000100001", "49001000100002"],
            "territory": ["rmp", "city", "city"],
            "share": [0.5, 0.25, 1.0],
        }
    )
    units = pd.Series(
        {"49001000100001": 100.0, "49001000100002": 100.0, "49002000100001": 0.0}
    )
    out = tract_group_shares(shares, units, {"rmp": "a", "city": "b"}, "a")
    by = out.set_index(["GEOID", "group"])["share"]
    assert by[("49001000100", "a")] == pytest.approx(0.375)
    assert by[("49001000100", "b")] == pytest.approx(0.625)
    assert out.groupby("GEOID")["share"].sum().round(6).eq(1.0).all()
    assert by[("49002000100", "a")] == pytest.approx(1.0)
