"""Utility and tax jurisdiction of each tract, for the cost of the energy.

Run from the project root: ``python analysis/11_tariff_assignment.py``. It needs
the raw data of ``01_download_data.py`` (block boundaries, block assignment,
place gazetteer, occupied housing units by block), the utility layers saved in
``data/raw/geography`` and the reference tables in ``data/reference/<state>``.

Section A. Share of the households of each block in each utility territory
(``block_territory_shares_ut.parquet``). Long: guarded by
``config.RUN_TERRITORY_SHARES``.

Section B. Tax jurisdiction of each block (``block_jurisdiction_ut.csv``).

Section C. Assignment of each tract to tariffs and tax jurisdictions for
electricity (with the tariffs of the validation year and with the current ones)
and for natural gas, and its comparison with the customers that each utility
reports to the EIA (``tract_assignment_*_ut.csv``,
``assignment_check_electricity_ut.csv``).

Section D. Share of the households of each tract in each group of electric
utilities by the rebate program that reaches their customers (column
``rebate_group`` of ``electric_territories.csv``: Rocky Mountain Power, partners of
the municipal program UAMPS, the utilities with a program of their own that was read,
and the others), for the rebates of the entry cost (``tract_rebate_groups_ut.csv``).

Section E. Share of the households of each tract that live in an area eligible for the
repair loans of the rural housing program of the Department of Agriculture (map of the
areas that are not eligible, ``config.DOWNLOAD_USDA_ELIGIBILITY``;
``tract_usda_eligible_ut.csv``).
"""

import logging

import pandas as pd

import config
from utah_ejpi import energy_cost as ec
from utah_ejpi import service_territory as st
from utah_ejpi.utils import validate_table

STATE = config.STATE.lower()
FIPS = config.STATE_FIPS
REF = config.TARIFF_REFERENCE
GEO = config.RAW / "geography"
SHARES = config.INTERIM / f"block_territory_shares_{STATE}.parquet"
JURISDICTION = config.INTERIM / f"block_jurisdiction_{STATE}.csv"
STATE_FALLBACK = f"{config.STATE}-STATE"
LAYERS = {
    "state": GEO / "ut_electric_service_areas" / "ut_electric_service_areas.geojson",
    "national": GEO
    / "hifld_national"
    / "electric"
    / "shp"
    / "Electric_Retail_Service_Territories.shp",
}


def _units() -> pd.Series:
    """Occupied housing units of each block."""
    h3 = pd.read_csv(
        config.RAW / "census_2020" / f"H3_dhc2020_block_{STATE}.csv",
        dtype={"GEOID_BLOCK": str},
    )
    return h3.set_index("GEOID_BLOCK")["H3_002N"]


def section_a_block_territory_shares() -> None:
    """Split each block among the electric utility territories and the cities."""
    import geopandas as gpd

    table = pd.read_csv(REF / "electric_territories.csv")
    state_layer = gpd.read_file(LAYERS["state"]).to_crs(4326)
    state_layer["territory"] = state_layer["PROVIDER"]
    national = gpd.read_file(LAYERS["national"], bbox=state_layer)
    national = national.to_crs(4326)
    national["territory"] = national["NAME"]
    wanted = table.loc[table["layer"] == "national", "territory"]
    pieces = [
        state_layer[state_layer["territory"].isin(table["territory"])],
        national[national["territory"].isin(wanted)],
    ]
    territories = pd.concat(
        [p[["territory", "geometry"]] for p in pieces], ignore_index=True
    )
    rank = table.set_index("territory")["rank"].to_dict()
    blocks = gpd.read_file(GEO / "tiger_2020_block" / f"tl_2020_{FIPS}_tabblock20.shp")
    shares = st.block_territory_shares(
        blocks, territories, name_col="territory", rank=rank
    )
    places = st.read_block_places(
        GEO
        / "block_assignment_2020"
        / f"BlockAssign_ST{FIPS}_{config.STATE}_INCPLACE_CDP.txt"
    )
    crosswalk = pd.read_csv(REF / "utility_city_crosswalk.csv", dtype=str)
    city = crosswalk.loc[crosswalk["rule"] == "city", ["place_fips", "territory"]]
    shares = st.apply_city_territory(shares, places, city)
    missing = sorted(set(table["territory"]) - set(shares["territory"].dropna()))
    if missing:
        logging.warning("territories without any block: %s", missing)
    shares.to_parquet(SHARES, index=False)
    logging.info("saved %s (%d rows)", SHARES.name, len(shares))


def section_b_block_jurisdiction() -> None:
    """Link each block to the tax jurisdiction of its place."""
    places_file = GEO / "gazetteer_2020" / f"2020_gaz_place_{FIPS}.txt"
    gaz = pd.read_csv(places_file, sep="\t", dtype=str)
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz["place_fips"] = gaz["GEOID"].str[2:]
    gaz["name"] = gaz["NAME"].str.strip()
    baf = st.read_block_places(
        GEO
        / "block_assignment_2020"
        / f"BlockAssign_ST{FIPS}_{config.STATE}_INCPLACE_CDP.txt"
    )
    baf["county_fips"] = baf["block_id"].str[:5]
    pairs = baf[baf["place_fips"] != ""][
        ["place_fips", "county_fips"]
    ].drop_duplicates()
    pairs = pairs.merge(gaz[["place_fips", "name"]], on="place_fips", how="left")
    jur = pd.read_csv(REF / "tax_jurisdictions.csv", dtype=str)
    match = st.match_places_to_jurisdictions(pairs, jur)
    out = baf.merge(
        match[["place_fips", "county_fips", "jurisdiction_id"]],
        on=["place_fips", "county_fips"],
        how="left",
    )
    out[["block_id", "place_fips", "jurisdiction_id"]].to_csv(JURISDICTION, index=False)
    units = _units()
    out["units"] = out["block_id"].map(units)
    in_place = out["place_fips"] != ""
    matched = out["jurisdiction_id"].notna()
    logging.info(
        "households in places: %d; in places with a tax jurisdiction: %d",
        out.loc[in_place, "units"].sum(),
        out.loc[matched, "units"].sum(),
    )
    unmatched = match[match["jurisdiction_id"].isna()]
    logging.info("places without a tax jurisdiction: %d", len(unmatched))


def _eia_average(year: int, path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sales = ec.read_eia861_residential_sales(path, config.STATE)
    tariffs = ec.eia_average_tariffs(
        sales,
        year,
        evidence_url="https://www.eia.gov/electricity/data/eia861/",
        state_id=f"eia{year}_state_{config.STATE}",
    )
    return sales, tariffs


def _territory_tariff(
    table: pd.DataFrame, column: str, year: int, sales
) -> pd.DataFrame:
    """Tariff and level of each territory: real tariff, EIA average or state."""
    known = set(sales["utility_id"])
    out = []
    for r in table.itertuples():
        real = getattr(r, column)
        if isinstance(real, str) and real:
            out.append((r.territory, real, "real_tariff"))
        elif pd.notna(r.eia_id) and int(r.eia_id) in known:
            out.append((r.territory, f"eia{year}_{int(r.eia_id)}", "eia_average"))
    return pd.DataFrame(out, columns=["territory", "tariff_id", "tier"])


def section_c_assignment() -> None:
    """Assign every tract to tariffs and jurisdictions and compare with the EIA."""
    shares = pd.read_parquet(SHARES)
    units = _units()
    juris = pd.read_csv(JURISDICTION, dtype=str, keep_default_na=False)
    block_j = juris.set_index("block_id")["jurisdiction_id"].replace("", pd.NA).dropna()
    table = pd.read_csv(REF / "electric_territories.csv")
    eia_raw = config.RAW / "eia861_latest" / "f8612025" / "Sales_Ult_Cust_2025.xlsx"
    eia_val = config.RAW / "eia861_2018" / "Sales_Ult_Cust_2018.xlsx"
    tract_hh = units.groupby(units.index.str[:11]).sum()
    tariffs_all = []
    for label, year, path, column in (
        ("validation", config.TARIFF_VALIDATION_YEAR, eia_val, "tariff_2018"),
        ("current", config.EIA_CURRENT_YEAR, eia_raw, "tariff_current"),
    ):
        sales, avg = _eia_average(year, path)
        tariffs_all.append(avg)
        fallback = f"eia{year}_state_{config.STATE}"
        tt = _territory_tariff(table, column, year, sales)
        out = st.tract_assignment(
            shares, units, tt, block_j, "electricity", fallback, STATE_FALLBACK
        )
        validate_table(out, ec.ASSIGNMENT_CONTRACT)
        out.to_csv(
            config.INTERIM / f"tract_assignment_electricity_{label}_{STATE}.csv",
            index=False,
        )
        # Households assigned to each territory against the customers that its
        # utility reports to the EIA.
        by_terr = shares.merge(
            pd.Series(units, name="units"), left_on="block_id", right_index=True
        )
        by_terr["hh"] = by_terr["share"] * by_terr["units"]
        got = by_terr.groupby("territory")["hh"].sum().rename("assigned")
        cmp = table.merge(got, left_on="territory", right_index=True, how="left")
        cmp = cmp.merge(
            sales[["utility_id", "customers"]],
            left_on="eia_id",
            right_on="utility_id",
            how="left",
        )
        cmp = cmp[cmp["customers"].notna()].copy()
        cmp["relative_difference"] = (cmp["assigned"] - cmp["customers"]) / cmp[
            "customers"
        ]
        cmp[
            ["territory", "eia_id", "assigned", "customers", "relative_difference"]
        ].to_csv(
            config.INTERIM / f"assignment_check_electricity_{label}_{STATE}.csv",
            index=False,
        )
        logging.info(
            "%s: tracts %d, households by level %s",
            label,
            out["GEOID"].nunique(),
            (
                out.assign(h=out["share"] * out["GEOID"].map(tract_hh))
                .groupby("tier")["h"]
                .sum()
                .round(0)
                .to_dict()
            ),
        )
    pd.concat(tariffs_all).to_csv(
        config.INTERIM / f"tariff_eia_average_{STATE}.csv", index=False
    )
    section_c_gas()


def section_d_rebate_groups() -> pd.DataFrame:
    """Share of the households of each tract in each group of electric utilities."""
    table = pd.read_csv(REF / "electric_territories.csv")
    out = st.tract_group_shares(
        pd.read_parquet(SHARES),
        _units(),
        table.set_index("territory")["rebate_group"].to_dict(),
        default="rmp",
    )
    out.to_csv(config.INTERIM / f"tract_rebate_groups_{STATE}.csv", index=False)
    units = _units()
    hh = out["GEOID"].map(units.groupby(units.index.str[:11]).sum())
    total = (out["share"] * hh).groupby(out["group"]).sum()
    logging.info(
        "households by group of electric utility: %s",
        (total / total.sum()).round(3).to_dict(),
    )
    return out


def section_e_rural_eligibility() -> pd.DataFrame:
    """Share of the households of each tract in an area eligible for the rural loan.

    A block is eligible when its representative point is outside the polygons of the
    areas that are not eligible; the households of the blocks are added by tract.
    """
    import geopandas as gpd

    path = config.RAW / "usda_eligibility" / "RD_SFH_MFH_IELGv2.shp"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found: set DOWNLOAD_USDA_ELIGIBILITY = True in config.py"
        )
    blocks = gpd.read_file(GEO / "tiger_2020_block" / f"tl_2020_{FIPS}_tabblock20.shp")
    layer = gpd.read_file(path).to_crs(blocks.crs)
    layer = layer[layer.intersects(blocks.union_all().envelope)]
    points = blocks[["GEOID20"]].copy()
    points["geometry"] = blocks.geometry.representative_point()
    inside = gpd.sjoin(
        gpd.GeoDataFrame(points, crs=blocks.crs),
        layer[["geometry"]],
        how="left",
        predicate="within",
    )
    not_eligible = set(inside.loc[inside["index_right"].notna(), "GEOID20"])
    units = _units()
    eligible = units.where(~units.index.isin(not_eligible), 0.0)
    tract = units.index.str[:11]
    out = (
        (
            eligible.groupby(tract).sum()
            / units.groupby(tract).sum().where(lambda s: s > 0)
        )
        .fillna(0.0)
        .rename("usda_eligible_share")
        .rename_axis("GEOID")
        .reset_index()
    )
    out.to_csv(config.INTERIM / f"tract_usda_eligible_{STATE}.csv", index=False)
    logging.info(
        "households in an area eligible for the rural loan: %.3f",
        float(eligible.sum() / units.sum()),
    )
    return out


def section_c_gas() -> None:
    """Assign each tract to the natural gas tariff."""
    import geopandas as gpd

    layer = gpd.read_file(
        GEO / "utah_gas_approx" / "utah_natural_gas_service_areas_approx.geojson"
    )
    layer["territory"] = layer["PROVIDER"]
    blocks = gpd.read_file(GEO / "tiger_2020_block" / f"tl_2020_{FIPS}_tabblock20.shp")
    shares = st.block_territory_shares(blocks, layer, name_col="territory")
    units = _units()
    juris = pd.read_csv(JURISDICTION, dtype=str, keep_default_na=False)
    block_j = juris.set_index("block_id")["jurisdiction_id"].replace("", pd.NA).dropna()
    gas = pd.read_csv(REF / "gas_territories.csv")
    fallback = gas.loc[gas["territory"] == "(fallback)", "tariff_id"].iloc[0]
    tt = gas[gas["territory"] != "(fallback)"][["territory", "tariff_id", "tier"]]
    out = st.tract_assignment(
        shares,
        units,
        tt,
        block_j,
        "natural_gas",
        fallback,
        STATE_FALLBACK,
        "state_average",
    )
    validate_table(out, ec.ASSIGNMENT_CONTRACT)
    out.to_csv(config.INTERIM / f"tract_assignment_gas_{STATE}.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    if config.RUN_TERRITORY_SHARES:
        section_a_block_territory_shares()
    elif not SHARES.exists():
        raise SystemExit(
            f"{SHARES.name} not found: set RUN_TERRITORY_SHARES = True in "
            "config.py (about 3 minutes) and run again"
        )
    section_b_block_jurisdiction()
    section_c_assignment()
    section_d_rebate_groups()
    section_e_rural_eligibility()
