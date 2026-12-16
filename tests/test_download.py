"""Offline tests of the download helpers."""

import pandas as pd
import pytest

from utah_ejpi import download as dl


def test_fips_accepts_numeric_codes():
    assert dl._fips("49") == "49"
    assert dl._fips("6") == "06"


def test_fips_rejects_unknown_state(monkeypatch):
    monkeypatch.setattr(dl, "_state_table", lambda: {"UT": "49"})
    with pytest.raises(ValueError):
        dl._fips("ZZ")


def test_acs_to_long_reshapes_and_blanks_sentinels():
    rows = [
        [
            "NAME",
            "B25001_001E",
            "B25001_001M",
            "B25001_001EA",
            "B25001_001MA",
            "state",
            "county",
            "tract",
        ],
        ["Tract 1", "100", "20", "", "", "49", "001", "000100"],
        ["Tract 2", "-666666666", "-555555555", "", "", "49", "001", "000200"],
    ]
    out = dl.acs_to_long(rows, "B25001")
    assert out[0] == ("49001000100", "Tract 1", "B25001_001", "100", "20")
    assert out[1][3:] == ("", "")


def test_download_file_skips_existing(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("x")
    assert dl.download_file("http://invalid.invalid/a", target) == target


def test_eia_state_totals_download_the_three_files_of_the_state(monkeypatch, tmp_path):
    seen = []

    def fake(url, path, overwrite=False):
        seen.append(url)
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    paths = dl.download_eia_state_totals(tmp_path, "ut")
    assert [p.name for p in paths] == [
        "use_res_UT.pdf",
        "n3010ut2A.htm",
        "sales_annual.xlsx",
    ]
    assert seen[0].endswith("/state/seds/sep_use/res/pdf/use_res_UT.pdf")
    assert seen[1].endswith("/dnav/ng/hist/n3010ut2A.htm")


def test_eia930_downloads_the_two_halves_of_the_year(monkeypatch, tmp_path):
    seen = []

    def fake(url, path, overwrite=False):
        seen.append((url, path))
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    paths = dl.download_eia930(tmp_path, 2018)
    assert [p.name for p in paths] == [
        "EIA930_BALANCE_2018_Jan_Jun.csv",
        "EIA930_BALANCE_2018_Jul_Dec.csv",
    ]
    assert seen[0][0].endswith("sixMonthFiles/EIA930_BALANCE_2018_Jan_Jun.csv")


def test_eia_monthly_download_the_three_files_of_the_state(monkeypatch, tmp_path):
    seen = []

    def fake(url, path, overwrite=False):
        seen.append(url)
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    paths = dl.download_eia_monthly(tmp_path, "ut")
    assert [p.name for p in paths] == [
        "n3010ut2m.htm",
        "sales_revenue.xlsx",
        "na1501_sut_8a.htm",
    ]
    assert seen[0].endswith("/dnav/ng/hist/n3010ut2m.htm")
    assert seen[1].endswith("/electricity/data/eia861m/xls/sales_revenue.xlsx")
    assert seen[2].endswith("/dnav/ng/hist/na1501_sut_8a.htm")


def _summary_folder(tmp_path):
    """Build a summary file with two tracts and one county row."""
    folder = tmp_path / "summary"
    folder.mkdir()
    rows = [
        ("050", "0000001", "", "", "Utah County"),
        ("140", "0000002", "49001100100", "14000US49001100100", "Tract 1"),
        ("140", "0000003", "49001100200", "14000US49001100200", "Tract 2"),
    ]
    lines = []
    for level, record, _, geoid, name in rows:
        cells = [""] * 50
        cells[2], cells[4], cells[48], cells[49] = level, record, geoid, name
        lines.append(",".join(cells))
    (folder / "g20185ut.csv").write_text("\n".join(lines), encoding="latin-1")
    # sequence 0059: table B19001 with 3 cells starting at position 7
    for kind, offset in (("e", 0), ("m", 100)):
        body = [
            [
                "ACSSF",
                "2018e5",
                "ut",
                "000",
                "0059",
                rec,
                *[str(offset + v) for v in vs],
            ]
            for rec, vs in (
                ("0000003", (30, 10, 20)),
                ("0000002", (60, 25, 35)),
                ("0000001", (900, 400, 500)),
            )
        ]
        text = "\n".join(",".join(row) for row in body)
        (folder / f"{kind}20185ut0059000.txt").write_text(text, encoding="latin-1")
    lookup = pd.DataFrame(
        {
            "Table ID": ["B19001"] * 5,
            "Sequence Number": ["0059"] * 5,
            "Line Number": [None, None, "1", "2", "3"],
            "Start Position": ["7", None, None, None, None],
            "Total Cells in Table": ["3 CELLS", None, None, None, None],
        }
    )
    return folder, lookup


def test_summary_file_tables_are_read_by_tract_in_the_long_format(tmp_path):
    folder, lookup = _summary_folder(tmp_path)
    out = dl.acs_summary_to_long(folder, lookup, "B19001", "UT", 2018)
    assert len(out) == 6
    assert out[0] == ("49001100100", "Tract 1", "B19001_001", "60", "160")
    assert out[3] == ("49001100200", "Tract 2", "B19001_001", "30", "130")
    assert [r[2] for r in out[:3]] == ["B19001_001", "B19001_002", "B19001_003"]
    assert {r[0] for r in out} == {"49001100100", "49001100200"}


def test_summary_file_errors(tmp_path):
    folder, lookup = _summary_folder(tmp_path)
    with pytest.raises(ValueError, match="not in the lookup"):
        dl.acs_summary_to_long(folder, lookup, "B99999", "UT", 2018)
    short = lookup.copy()
    short["Total Cells in Table"] = ["9 CELLS", None, None, None, None]
    with pytest.raises(ValueError, match="does not list 9 cells"):
        dl.acs_summary_to_long(folder, short, "B19001", "UT", 2018)
    (folder / "e20185ut0059000.txt").unlink()
    with pytest.raises(FileNotFoundError):
        dl.acs_summary_to_long(folder, lookup, "B19001", "UT", 2018)


def test_download_pums_extracts_the_housing_file(tmp_path, monkeypatch):
    import zipfile

    def fake_download(url, path, overwrite=False, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("psam_h49.csv", "PUMA\n03001\n")
        else:
            path.write_text("dictionary")
        return path

    monkeypatch.setattr(dl, "download_file", fake_download)
    monkeypatch.setattr(dl, "_fips", lambda state: "49")
    paths = dl.download_pums(tmp_path, "UT", 2018, "5-Year")
    assert [p.name for p in paths] == [
        "csv_hut.zip",
        "PUMS_Data_Dictionary_2014-2018.txt",
        "psam_h49.csv",
    ]
    assert paths[-1].read_text() == "PUMA\n03001\n"


def test_download_pums_extracts_the_person_file(tmp_path, monkeypatch):
    import zipfile

    def fake_download(url, path, overwrite=False, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("psam_p49.csv", "WAGP\n100\n")
        else:
            path.write_text("dictionary")
        return path

    monkeypatch.setattr(dl, "download_file", fake_download)
    monkeypatch.setattr(dl, "_fips", lambda state: "49")
    paths = dl.download_pums(tmp_path, "UT", 2018, "5-Year", record="person")
    assert paths[0].name == "csv_put.zip"
    assert paths[-1].name == "psam_p49.csv"


def test_download_pums_rejects_an_unknown_record(tmp_path):
    with pytest.raises(ValueError):
        dl.download_pums(tmp_path, "UT", 2018, "5-Year", record="family")


def test_download_pums_rejects_an_unknown_period(tmp_path):
    with pytest.raises(ValueError):
        dl.download_pums(tmp_path, "UT", 2018, "3-Year")


def test_eia861_sales_downloads_archive_first_and_keeps_only_the_sales_file(
    monkeypatch, tmp_path
):
    import io
    import zipfile

    seen = []

    def fake(url, path, overwrite=False):
        seen.append(url)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("Sales_Ult_Cust_2019.xlsx", b"sales")
            z.writestr("Other_2019.xlsx", b"other")
        path.write_bytes(buffer.getvalue())
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    paths = dl.download_eia861_sales(tmp_path, [2019])
    assert [p.name for p in paths] == ["Sales_Ult_Cust_2019.xlsx"]
    assert paths[0].read_bytes() == b"sales"
    assert seen[0].endswith("/electricity/data/eia861/archive/zip/f8612019.zip")
    assert not (tmp_path / "f8612019" / "Other_2019.xlsx").exists()


def test_eia861_sales_falls_back_to_the_current_folder(monkeypatch, tmp_path):
    import io
    import zipfile

    seen = []

    def fake(url, path, overwrite=False):
        seen.append(url)
        if "/archive/" in url:
            raise RuntimeError("not there")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("Sales_Ult_Cust_2025.xlsx", b"sales")
        path.write_bytes(buffer.getvalue())
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    dl.download_eia861_sales(tmp_path, [2025])
    assert seen[1].endswith("/electricity/data/eia861/zip/f8612025.zip")


def test_acs_table_based_keeps_only_the_tracts_of_the_state(monkeypatch, tmp_path):
    text = "\n".join(
        [
            "GEO_ID|B17024_E001|B17024_M001|B17024_E002|B17024_M002",
            "1400000US49001100100|100|10|40|-555555555",
            "1400000US49001100200|200|20|80|8",
            "1400000US56001000100|300|30|90|9",
            "0500000US49001|999|9|9|9",
        ]
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode=True):
            return iter(text.split("\n"))

    seen = []

    def fake_get(url, **kwargs):
        seen.append(url)
        return Response()

    monkeypatch.setattr(dl.requests, "get", fake_get)
    monkeypatch.setattr(dl, "_fips", lambda state: "49")
    paths = dl.download_acs_table_based(tmp_path, ["B17024"], "UT", 2024)
    assert paths[0].name == "B17024_tract_ut.csv"
    table = pd.read_csv(paths[0], dtype={"GEOID": str})
    assert sorted(table["GEOID"].unique()) == ["49001100100", "49001100200"]
    assert table.loc[table["variable"] == "B17024_001", "estimate"].tolist() == [
        100,
        200,
    ]
    assert pd.isna(table.loc[table["variable"] == "B17024_002", "moe"]).sum() == 1
    assert seen[0].endswith("/2024/table-based-SF/data/5YRData/acsdt5y2024-b17024.dat")


def test_tracking_the_sun_downloads_one_zip_to_the_folder(monkeypatch, tmp_path):
    calls = []

    def fake(url, path, overwrite=False, **kwargs):
        calls.append((url, path, overwrite, kwargs))
        return path

    monkeypatch.setattr(dl, "download_file", fake)
    out = dl.download_tracking_the_sun(tmp_path, overwrite=True)
    assert out == tmp_path / dl.TRACKING_THE_SUN_FILE
    assert calls[0][0] == dl.TRACKING_THE_SUN_URL
    assert calls[0][2] is True
