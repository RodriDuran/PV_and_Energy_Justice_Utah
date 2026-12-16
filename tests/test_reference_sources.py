"""Every reference table that the code reads carries its source and evidence URL."""

from pathlib import Path

import pandas as pd
import pytest

from utah_ejpi import housing_stock as hs
from utah_ejpi import validation as val
from utah_ejpi.justice_distributive import poverty_line

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference" / "ut"
STATE_TABLES = [
    "electric_territories",
    "gas_territories",
    "tax_jurisdictions",
    "utility_city_crosswalk",
]


def _complete(table: pd.DataFrame, exempt: int = 0) -> bool:
    source = table["source"].fillna("").str.strip()
    url = table["evidence_url"].fillna("").str.strip()
    return bool(
        (source != "").all()
        and (url.str.startswith("https://") | (url == "")).all()
        and (url == "").sum() <= exempt
    )


def test_package_tables_carry_source_and_evidence_url():
    cells = hs.b25127_cells()
    classes = val.composition_classes()
    assert _complete(cells)
    assert _complete(classes)
    assert cells["evidence_url"].nunique() == 1
    assert set(classes["evidence_url"]) == {
        f"https://api.census.gov/data/2024/acs/acs5/groups/{g}.html"
        for g in ("B25117", "B25042", "B25009")
    }


def test_poverty_thresholds_table_has_its_source():
    from importlib import resources

    path = resources.files("utah_ejpi") / "data" / "poverty_thresholds_us_2018.csv"
    with resources.as_file(path) as file:
        table = pd.read_csv(file)
    assert _complete(table)
    assert poverty_line([1, 4, 12]).tolist() == [12784.0, 25701.0, 51393.0]


@pytest.mark.skipif(not REFERENCE.exists(), reason="state reference tables not present")
@pytest.mark.parametrize("name", STATE_TABLES)
def test_state_reference_tables_carry_source_and_evidence_url(name):
    table = pd.read_csv(REFERENCE / f"{name}.csv")
    assert _complete(table, exempt=1 if name == "gas_territories" else 0)
