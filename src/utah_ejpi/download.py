"""Download of the raw data sources used by the study.

Every function writes under a destination directory given explicitly by the
caller, skips files that already exist (unless ``overwrite=True``) and returns
the list of local paths. Sources have national coverage; the ``state``
or ``states`` argument is always given by the caller, so the same call serves any
state.
"""

from __future__ import annotations

import csv
import io
import os
import re
import time
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

__all__ = [
    "ACS_YEAR",
    "acs_summary_to_long",
    "acs_to_long",
    "download_ac_prevalence",
    "download_acs",
    "download_acs_summary_file",
    "download_acs_table_based",
    "download_block_assignment",
    "download_block_geometry",
    "download_block_relationship",
    "download_decennial",
    "download_decennial_blocks",
    "download_eia930",
    "download_eia_monthly",
    "download_eia861_sales",
    "download_eia_state_totals",
    "download_file",
    "download_gazetteer_places",
    "download_geography",
    "download_lead",
    "download_prism",
    "download_pums",
    "download_recs",
    "download_resstock",
    "download_resstock_timeseries",
    "download_tracking_the_sun",
    "download_usda_eligibility",
]

ACS_YEAR = 2024
USER_AGENT = "utah-ejpi (research; python-requests)"

TRACKING_THE_SUN_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1oveEmHwabXYmASZ1_4UK16jIXJ4WyyLY&export=download&confirm=t"
)
TRACKING_THE_SUN_FILE = "LBNL_distributed_solar_dataset_public.zip"

USDA_ELIGIBILITY_FILE = "rdsfh_mfh_shapefile_01-24-2024.zip"
USDA_ELIGIBILITY_URL = (
    "https://inventory.data.gov/dataset/6a0a8e5a-cd69-4d7f-b5d9-881d6bea0e5a/"
    f"resource/b711e2fe-4082-4945-b396-45f1665120a3/download/{USDA_ELIGIBILITY_FILE}"
)

STATE_LIST = "https://www2.census.gov/geo/docs/reference/state.txt"
TIGER_TRACT = (
    "https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_{fips}_tract.zip"
)
CARTO_TRACT = (
    "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_{fips}_tract_500k.zip"
)
RELATIONSHIP_2010_2020 = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/"
    "tab20_tract20_tract10_natl.txt"
)
REL2020 = "https://www2.census.gov/geo/docs/maps-data/data/rel2020"
AIANNH_TRACT = f"{REL2020}/aiannh/tab20_aiannh20_tract20_natl.txt"
BLOCK_RELATIONSHIP = f"{REL2020}/t10t20/TAB2010_TAB2020_ST{{fips}}.zip"
BLOCK_ASSIGNMENT = (
    "https://www2.census.gov/geo/docs/maps-data/data/baf2020/"
    "BlockAssign_ST{fips}_{usps}.zip"
)
TIGER_BLOCKS = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_{fips}_tabblock20.zip"
GAZETTEER_PLACES = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/"
    "2020_gaz_place_{fips}.txt"
)
TRACT_PUMA_2020 = f"{REL2020}/2020_Census_Tract_to_2020_PUMA.txt"
ACS_SUMMARY_FILE = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/{year}/data/"
    "5_year_by_state/{name}_Tracts_Block_Groups_Only.zip"
)
ACS_SUMMARY_LOOKUP = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/{year}/"
    "documentation/user_tools/ACS_5yr_Seq_Table_Number_Lookup.csv"
)
ACS_API = "https://api.census.gov/data/{year}/acs/acs5"
DECENNIAL_API = "https://api.census.gov/data/2020/dec/dhc"

RESSTOCK_BASE = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/"
    "end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1"
)
RESSTOCK_DOCS = (
    "README_resstock_2025_1.pdf",
    "ResStockTechnicalReferenceGuide_2025_1.pdf",
    "data_dictionary.tsv",
    "enumeration_dictionary.tsv",
    "upgrades_lookup.json",
    "Column Name Crosswalk.csv",
)

RECS_BASE = "https://www.eia.gov/consumption/residential/data/2020"
EIA930_BASE = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
EIA930_HALVES = ("Jan_Jun", "Jul_Dec")
EIA_STATE_BASE = "https://www.eia.gov"
RECS_FILES = {
    "recs2020_public_v7.csv": f"{RECS_BASE}/csv/recs2020_public_v7.csv",
    "microdata-guide.pdf": f"{RECS_BASE}/pdf/microdata-guide.pdf",
    "RECS_2020_Codebook_for_Public_File_-_v7.xlsx": (
        f"{RECS_BASE}/xls/RECS%202020%20Codebook%20for%20Public%20File%20-%20v7.xlsx"
    ),
}

PUMS_BASE = "https://www2.census.gov/programs-surveys/acs"

PRISM_DAILY = "https://services.nacse.org/prism/data/get/us/{res}/{element}/{date}"

LEAD_BASE = "https://data.openei.org/files/6219"
LEAD_GENERAL = (
    "Data%20Dictionary%202022.xlsx",
    "LEAD%20Tool%20Census%20Tracts%20List%202022.xlsx",
)
LEAD_METHODOLOGY = (
    "https://www.energy.gov/sites/default/files/2024-12/lead-methodology_122024.pdf"
)

LACE_FILES = {
    "LACE_23_Tract.csv": (
        "https://www2.census.gov/programs-surveys/demo/datasets/lace/2023/"
        "LACE_23_Tract.csv"
    ),
    "2023-LACE-Quick-Guide.pdf": (
        "https://www2.census.gov/programs-surveys/demo/technical-documentation/"
        "lace/2023-LACE-Quick-Guide.pdf"
    ),
}
# Harvard Dataverse, doi:10.7910/DVN/7GLPD7 (Ahn and Uejio 2025, tract summary).
AHN_FILES = {"README_summary_tract.txt": 11905137, "summary_tract.zip": 13916327}
DATAVERSE_ACCESS = "https://dataverse.harvard.edu/api/access/datafile/{id}"


@lru_cache(maxsize=1)
def _state_table() -> dict[str, str]:
    """Map USPS codes to two-digit FIPS codes using the Census Bureau list."""
    resp = requests.get(STATE_LIST, timeout=60, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    rows = csv.reader(io.StringIO(resp.text), delimiter="|")
    next(rows)
    return {r[1]: r[0] for r in rows if len(r) >= 2}


def _fips(state: str) -> str:
    """Return the two-digit FIPS code of a state given as USPS code or FIPS."""
    if state.isdigit():
        return state.zfill(2)
    table = _state_table()
    try:
        return table[state.upper()]
    except KeyError as err:
        raise ValueError(f"Unknown state {state!r}.") from err


def download_file(
    url: str,
    dest: str | os.PathLike,
    overwrite: bool = False,
    retries: int = 3,
    timeout: int = 120,
) -> Path:
    """Download one file to ``dest`` (streamed, written atomically).

    Parameters
    ----------
    url : str
        Source address.
    dest : path-like
        Local file path; parent directories are created.
    overwrite : bool
        Download again even if ``dest`` exists.
    retries : int
        Attempts before raising.
    timeout : int
        Seconds without data before an attempt fails.

    Returns
    -------
    pathlib.Path
        The local file path.

    Raises
    ------
    RuntimeError
        If every attempt fails (the source may be unavailable or have moved).

    Examples
    --------
    >>> download_file("https://example.org/table.csv", "data/raw/table.csv")
    ...     # doctest: +SKIP
    """
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(
                url,
                stream=True,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            ) as resp:
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            part.replace(dest)
            return dest
        except requests.RequestException as err:
            last = err
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}: {last}")


def _download_many(items: Iterable[tuple[str, Path]], overwrite: bool) -> list[Path]:
    return [download_file(url, path, overwrite) for url, path in items]


def download_geography(
    dest: str | os.PathLike,
    states: Sequence[str],
    national: bool = True,
    overwrite: bool = False,
) -> list[Path]:
    """Download 2020 census-tract boundaries and the 2010-2020 relationship file.

    Parameters
    ----------
    dest : path-like
        Directory for the downloads.
    states : sequence of str
        States whose full (TIGER/Line) and cartographic boundary files are
        downloaded, as USPS code or FIPS code.
    national : bool
        Also download the national cartographic file, the official
        relationship file between 2010 and 2020 tracts, the file relating
        American Indian, Alaska Native and Native Hawaiian areas to tracts and
        the 2020 tract-to-PUMA file.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths of the zip and text files.

    Examples
    --------
    >>> download_geography("data/raw/geography", ["49"])  # doctest: +SKIP
    """
    dest = Path(dest)
    items = []
    for st in states:
        fips = _fips(st)
        items.append(
            (TIGER_TRACT.format(fips=fips), dest / f"tiger_2020_tract_{fips}.zip")
        )
        items.append(
            (
                CARTO_TRACT.format(fips=fips),
                dest / f"cartographic_2020_tract_{fips}.zip",
            )
        )
    if national:
        items.append(
            (CARTO_TRACT.format(fips="us"), dest / "cartographic_2020_tract_us.zip")
        )
        items.append(
            (
                RELATIONSHIP_2010_2020,
                dest / "relationship_2010_2020" / "tab20_tract20_tract10_natl.txt",
            )
        )
        items.append(
            (
                AIANNH_TRACT,
                dest
                / "relationship_aiannh_tract_2020"
                / "tab20_aiannh20_tract20_natl.txt",
            )
        )
        items.append(
            (
                TRACT_PUMA_2020,
                dest
                / "relationship_tract_puma_2020"
                / "2020_Census_Tract_to_2020_PUMA.txt",
            )
        )
    return _download_many(items, overwrite)


def _acs_group(table: str, state_fips: str, year: int, key: str | None) -> list:
    params = {
        "get": f"NAME,group({table})",
        "for": "tract:*",
        "in": f"state:{state_fips}",
    }
    if key:
        params["key"] = key
    resp = requests.get(
        ACS_API.format(year=year),
        params=params,
        timeout=300,
        headers={"User-Agent": USER_AGENT},
    )
    if resp.status_code != 200:
        raise RuntimeError(
            f"Census API returned {resp.status_code} for {table}, state "
            f"{state_fips}: {resp.text[:200]}"
        )
    return resp.json()


def _acs_clean(value: str | None) -> str:
    """Blank out missing values and the API's large negative sentinels."""
    if value is None or value == "":
        return ""
    try:
        return "" if float(value) <= -100000000 else value
    except ValueError:
        return ""


def acs_to_long(rows: list, table: str) -> list[tuple[str, str, str, str, str]]:
    """Reshape an API response to (GEOID, NAME, variable, estimate, moe) rows.

    Parameters
    ----------
    rows : list
        Response of the Census API for tracts: the first row holds the names of the
        columns (``NAME``, the estimates ``<table>_<n>E``, their margins
        ``<table>_<n>M``, ``state``, ``county`` and ``tract``).
    table : str
        Table whose estimates are kept (for example ``"B25127"``).

    Returns
    -------
    list of tuple
        One row per tract and variable: ``(GEOID, NAME, variable, estimate,
        moe)``; the API's large negative codes for missing values become empty
        strings.

    Examples
    --------
    >>> rows = [
    ...     ["NAME", "B25127_002E", "B25127_002M", "state", "county", "tract"],
    ...     ["Tract 1", "10", "3", "49", "035", "100100"],
    ... ]
    >>> acs_to_long(rows, "B25127")
    [('49035100100', 'Tract 1', 'B25127_002', '10', '3')]
    """
    head = rows[0]
    idx = {name: i for i, name in enumerate(head)}
    pattern = re.compile(rf"^{re.escape(table)}_\d+E$")
    est_vars = sorted(v for v in head if pattern.match(v))
    out = []
    for r in rows[1:]:
        geoid = r[idx["state"]] + r[idx["county"]] + r[idx["tract"]]
        for ev in est_vars:
            mv = ev[:-1] + "M"
            out.append(
                (
                    geoid,
                    r[idx["NAME"]],
                    ev[:-1],
                    _acs_clean(r[idx[ev]]),
                    _acs_clean(r[idx[mv]]),
                )
            )
    return out


def download_acs(
    dest: str | os.PathLike,
    tables: Sequence[str],
    states: Sequence[str],
    year: int = ACS_YEAR,
    api_key: str | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Download American Community Survey 5-year tables by census tract.

    One CSV per table is written in long format with columns ``GEOID``,
    ``NAME``, ``variable``, ``estimate`` and ``moe`` (margin of error).

    Parameters
    ----------
    dest : path-like
        Directory for the CSV files.
    tables : sequence of str
        Table identifiers, for example ``"B25127"``.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    year : int
        Last year of the 5-year period.
    api_key : str, optional
        Census API key; defaults to the ``CENSUS_API_KEY`` environment variable.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local CSV paths, named ``<table>_tract_<state>.csv`` (``us`` when
        several states are requested).

    Examples
    --------
    >>> download_acs("data/raw/acs", ["B25127"], ["49"], year=2024)  # doctest: +SKIP
    """
    key = api_key or os.environ.get("CENSUS_API_KEY")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "us" if len(states) > 1 else states[0].lower()
    paths = []
    for table in tables:
        path = dest / f"{table}_tract_{suffix}.csv"
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(["GEOID", "NAME", "variable", "estimate", "moe"])
        for st in states:
            rows = _acs_group(table, _fips(st), year, key)
            writer.writerows(acs_to_long(rows, table))
        path.write_text(buf.getvalue(), encoding="utf-8")
    return paths


def acs_summary_to_long(
    folder: str | os.PathLike,
    lookup: pd.DataFrame,
    table: str,
    state: str,
    year: int,
) -> list[tuple[str, str, str, str, str]]:
    """Read one table of the 5-year summary file of a state, by census tract.

    Parameters
    ----------
    folder : path-like
        Folder with the unzipped summary file of the state: the sequence files
        ``e<year>5<st><sequence>000.txt`` (estimates) and
        ``m<year>5<st><sequence>000.txt`` (margins of error) and the geography
        file ``g<year>5<st>.csv``.
    lookup : pandas.DataFrame
        Sequence and table number lookup of the survey, read as text.
    table : str
        Table identifier, for example ``"B19001"``.
    state : str
        State as USPS code.
    year : int
        Last year of the 5-year period.

    Returns
    -------
    list of tuple
        As :func:`acs_to_long`: ``(GEOID, NAME, variable, estimate, moe)`` with an
        11-character tract ``GEOID`` of the geography of that survey (tracts of
        2010 for the surveys up to 2019).

    Raises
    ------
    ValueError
        If the table is not in the lookup or its cells do not match the lookup.
    FileNotFoundError
        If a file of the summary file is missing.

    Examples
    --------
    >>> acs_summary_to_long("summary", lookup, "B19001", "UT", 2018)  # doctest: +SKIP
    """
    folder = Path(folder)
    st = state.lower()
    rows = lookup[lookup["Table ID"] == table]
    head = rows[rows["Start Position"].notna()]
    if head.empty:
        raise ValueError(f"Table {table} is not in the lookup")
    sequence = head["Sequence Number"].iloc[0]
    start = int(head["Start Position"].iloc[0])
    cells = int(str(head["Total Cells in Table"].iloc[0]).split()[0])
    lines = rows["Line Number"].dropna()
    lines = lines[lines.str.fullmatch(r"\d+")].astype(int)
    if sorted(lines) != list(range(1, cells + 1)):
        raise ValueError(f"The lookup of table {table} does not list {cells} cells")
    geography = pd.read_csv(
        folder / f"g{year}5{st}.csv",
        header=None,
        dtype=str,
        encoding="latin-1",
        usecols=[2, 4, 48, 49],
    )
    tracts = geography[geography[2] == "140"]
    key = tracts[4].tolist()
    geoid = tracts[48].str[-11:].tolist()
    name = tracts[49].tolist()
    values = {}
    for kind in ("e", "m"):
        path = folder / f"{kind}{year}5{st}{sequence}000.txt"
        data = pd.read_csv(path, header=None, dtype=str, encoding="latin-1")
        data = data.set_index(5)
        first = start - 2
        if data.shape[1] < first + cells:
            raise ValueError(f"{path.name} has fewer columns than table {table} needs")
        values[kind] = data.iloc[:, first : first + cells].reindex(key)
    out = []
    for i, (g, n) in enumerate(zip(geoid, name, strict=True)):
        for c in range(cells):
            out.append(
                (
                    g,
                    n,
                    f"{table}_{c + 1:03d}",
                    _acs_clean(values["e"].iloc[i, c]),
                    _acs_clean(values["m"].iloc[i, c]),
                )
            )
    return out


def download_acs_table_based(
    dest: str | os.PathLike,
    tables: Sequence[str],
    state: str,
    year: int,
    overwrite: bool = False,
) -> list[Path]:
    """Download 5-year tables by census tract from the table-based summary file.

    From the survey of 2023 the Census Bureau serves the summary file as one national
    file per table (about 240 MB each, every geography) that needs no API key. The
    file is read as a stream and only the tracts of the state are kept, in the same
    long format as :func:`download_acs` (``GEOID``, ``NAME``, ``variable``,
    ``estimate``, ``moe``).

    Parameters
    ----------
    dest : path-like
        Directory for the CSV files.
    tables : sequence of str
        Table identifiers, for example ``"B17024"``.
    state : str
        State as USPS code or FIPS code.
    year : int
        Last year of the 5-year period.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Local CSV paths, named ``<table>_tract_<st>.csv`` (``st`` the lowercase USPS
        code of the state).

    Raises
    ------
    RuntimeError
        If a download fails or the file has no tract of the state.

    Examples
    --------
    >>> download_acs_table_based("data/raw/acs/acs5_2024", ["B17024"], "UT", 2024)
    ...     # doctest: +SKIP
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    fips = _fips(state)
    if state.isdigit():
        code = {v: k for k, v in _state_table().items()}[fips].lower()
    else:
        code = state.lower()
    prefix = f"1400000US{fips}"
    out = []
    for table in tables:
        path = dest / f"{table}_tract_{code}.csv"
        out.append(path)
        if path.exists() and not overwrite:
            continue
        url = (
            "https://www2.census.gov/programs-surveys/acs/summary_file/"
            f"{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table.lower()}.dat"
        )
        rows: list[tuple[str, str, str, str]] = []
        try:
            with requests.get(
                url, stream=True, timeout=300, headers={"User-Agent": USER_AGENT}
            ) as resp:
                resp.raise_for_status()
                resp.encoding = "utf-8"
                lines = resp.iter_lines(decode_unicode=True)
                header = next(lines).split("|")
                for line in lines:
                    if not line.startswith(prefix):
                        continue
                    cells = line.split("|")
                    geoid = cells[0][len("1400000US") :]
                    for k in range(1, len(header) - 1, 2):
                        name = header[k]
                        if not name.startswith(table + "_E"):
                            continue
                        rows.append(
                            (
                                geoid,
                                f"{table}_{name[len(table) + 2 :]}",
                                _acs_clean(cells[k]),
                                _acs_clean(cells[k + 1]),
                            )
                        )
        except requests.RequestException as err:
            raise RuntimeError(f"Could not download {url}: {err}") from err
        if not rows:
            raise RuntimeError(f"No tract of state {fips} in {url}.")
        frame = pd.DataFrame(rows, columns=["GEOID", "variable", "estimate", "moe"])
        frame.insert(1, "NAME", "")
        frame.to_csv(path, index=False)
    return out


def download_acs_summary_file(
    dest: str | os.PathLike,
    tables: Sequence[str],
    state: str,
    year: int,
    overwrite: bool = False,
) -> list[Path]:
    """Download 5-year tables by census tract from the survey summary file.

    The Census Bureau serves the summary file of every state as a bulk download that
    needs no API key; the tables are written in the same long format as
    :func:`download_acs` (``GEOID``, ``NAME``, ``variable``, ``estimate``,
    ``moe``), with the tracts of the geography of that survey.

    Parameters
    ----------
    dest : path-like
        Directory for the CSV files; the bulk files are kept in
        ``dest/summary_file``.
    tables : sequence of str
        Table identifiers, for example ``"B19001"``.
    state : str
        State as USPS code.
    year : int
        Last year of the 5-year period.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Local CSV paths, named ``<table>_tract_<st>.csv``.

    Raises
    ------
    RuntimeError
        If a download fails (the source may be unavailable or have moved).
    ValueError
        If a table is not in the survey of that year.

    Examples
    --------
    >>> download_acs_summary_file("data/raw/acs/acs5_2018", ["B19001"], "UT", 2018)
    ...     # doctest: +SKIP
    """
    dest = Path(dest)
    bulk = dest / "summary_file"
    resp = requests.get(STATE_LIST, timeout=60, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    names = {
        r[1]: r[2]
        for r in csv.reader(io.StringIO(resp.text), delimiter="|")
        if len(r) >= 3
    }
    try:
        name = names[state.upper()].replace(" ", "_")
    except KeyError as err:
        raise ValueError(f"Unknown state {state!r}.") from err
    archive = download_file(
        ACS_SUMMARY_FILE.format(year=year, name=name),
        bulk / f"{name}_Tracts_Block_Groups_Only.zip",
        overwrite,
    )
    lookup_path = download_file(
        ACS_SUMMARY_LOOKUP.format(year=year),
        bulk / "ACS_5yr_Seq_Table_Number_Lookup.csv",
        overwrite,
    )
    folder = bulk / "unzipped"
    if overwrite or not folder.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(folder)
    lookup = pd.read_csv(lookup_path, dtype=str)
    paths = []
    for table in tables:
        path = dest / f"{table}_tract_{state.lower()}.csv"
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(["GEOID", "NAME", "variable", "estimate", "moe"])
        writer.writerows(acs_summary_to_long(folder, lookup, table, state, year))
        path.write_text(buf.getvalue(), encoding="utf-8")
    return paths


def download_decennial(
    dest: str | os.PathLike,
    states: Sequence[str],
    tables: Sequence[str] = ("P2", "H2"),
    api_key: str | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Download 2020 Census (DHC file) tables by tract.

    Tables ``P2`` and ``H2`` give population and housing units in urban and
    rural areas. Counts are exact tabulations, so there is no margin of error.
    One CSV per table is written in long format (``GEOID``, ``NAME``,
    ``variable``, ``estimate``).

    Parameters
    ----------
    dest : path-like
        Directory for the CSV files.
    tables : sequence of str
        Table identifiers of the 2020 DHC file.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    api_key : str, optional
        Census API key; defaults to the ``CENSUS_API_KEY`` environment variable.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local CSV paths, named ``<table>_dhc2020_tract_<state>.csv``.

    Examples
    --------
    >>> download_decennial("data/raw/census_2020", ["49"])  # doctest: +SKIP
    """
    key = api_key or os.environ.get("CENSUS_API_KEY")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "us" if len(states) > 1 else states[0].lower()
    paths = []
    for table in tables:
        path = dest / f"{table}_dhc2020_tract_{suffix}.csv"
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_NONNUMERIC)
        writer.writerow(["GEOID", "NAME", "variable", "estimate"])
        for st in states:
            params = {
                "get": f"NAME,group({table})",
                "for": "tract:*",
                "in": f"state:{_fips(st)}",
            }
            if key:
                params["key"] = key
            resp = requests.get(
                DECENNIAL_API,
                params=params,
                timeout=300,
                headers={"User-Agent": USER_AGENT},
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Census API returned {resp.status_code} for {table}: "
                    f"{resp.text[:200]}"
                )
            rows = resp.json()
            idx = {name: i for i, name in enumerate(rows[0])}
            pattern = re.compile(rf"^{re.escape(table)}_\d+N$")
            cols = sorted(v for v in idx if pattern.match(v))
            for r in rows[1:]:
                geoid = r[idx["state"]] + r[idx["county"]] + r[idx["tract"]]
                for c in cols:
                    writer.writerow([geoid, r[idx["NAME"]], c, r[idx[c]]])
        path.write_text(buf.getvalue(), encoding="utf-8")
    return paths


def _block_rows_to_table(rows: list[list[str]]) -> pd.DataFrame:
    """Turn one county response of the block API into a table of housing counts."""
    header = rows[0]
    idx = {name: i for i, name in enumerate(header)}
    records = [
        {
            # A block code is state (2) + county (3) + tract (6) + block (4).
            "GEOID_BLOCK": r[idx["state"]]
            + r[idx["county"]]
            + r[idx["tract"]]
            + r[idx["block"]],
            "H3_001N": int(r[idx["H3_001N"]]),
            "H3_002N": int(r[idx["H3_002N"]]),
            "H3_003N": int(r[idx["H3_003N"]]),
        }
        for r in rows[1:]
    ]
    return pd.DataFrame(
        records, columns=["GEOID_BLOCK", "H3_001N", "H3_002N", "H3_003N"]
    )


def download_decennial_blocks(
    dest: str | os.PathLike,
    states: Sequence[str],
    api_key: str | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Download 2020 Census housing-unit occupancy (table H3) by block.

    The counts are used to split each 2020 tract between the ResStock areas
    that overlap it, in proportion to its occupied dwellings (see
    :func:`utah_ejpi.geography.build_tract_puma_share`). The block API answers
    one county at a time, so the counties of each state are requested in turn.

    Parameters
    ----------
    dest : path-like
        Directory for the CSV files.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    api_key : str, optional
        Census API key; defaults to the ``CENSUS_API_KEY`` environment variable.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        One CSV per state, named ``H3_dhc2020_block_<state>.csv``, with the
        columns ``GEOID_BLOCK`` (15 characters), ``H3_001N`` (housing units),
        ``H3_002N`` (occupied) and ``H3_003N`` (vacant).

    Raises
    ------
    RuntimeError
        If the Census API does not answer with status 200.


    Examples
    --------
    >>> download_decennial_blocks("data/raw/census_2020", ["49"])  # doctest: +SKIP

    References
    ----------
    U.S. Census Bureau, 2020 Census Demographic and Housing Characteristics
    File, table H3 (occupancy status), https://api.census.gov/data/2020/dec/dhc.
    """
    key = api_key or os.environ.get("CENSUS_API_KEY")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for st in states:
        fips = _fips(st)
        path = dest / f"H3_dhc2020_block_{st.lower() if not st.isdigit() else fips}.csv"
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        auth = {"key": key} if key else {}
        headers = {"User-Agent": USER_AGENT}
        resp = requests.get(
            DECENNIAL_API,
            params={"get": "NAME", "for": "county:*", "in": f"state:{fips}", **auth},
            timeout=300,
            headers=headers,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Census API returned {resp.status_code} for the counties of "
                f"state {fips}: {resp.text[:200]}"
            )
        counties = [row[-1] for row in resp.json()[1:]]
        parts = []
        for county in counties:
            resp = requests.get(
                DECENNIAL_API,
                params={
                    "get": "H3_001N,H3_002N,H3_003N",
                    "for": "block:*",
                    "in": f"state:{fips} county:{county} tract:*",
                    **auth,
                },
                timeout=300,
                headers=headers,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Census API returned {resp.status_code} for blocks of "
                    f"county {fips}{county}: {resp.text[:200]}"
                )
            parts.append(_block_rows_to_table(resp.json()))
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)
    return paths


def download_block_relationship(
    dest: str | os.PathLike,
    states: Sequence[str],
    overwrite: bool = False,
) -> list[Path]:
    """Download the 2010-2020 census block relationship file of each state.

    The file lists every intersection between a 2020 block and a 2010 block
    with the land and water area of the intersection. It is keyed by the 2020
    state, so it also holds the few 2010 blocks of neighbouring states that
    overlap its border blocks.

    Parameters
    ----------
    dest : path-like
        Directory for the downloads; the files are stored in the subdirectory
        ``relationship_blocks_2010_2020``.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Paths of the extracted text files (pipe separated).


    Examples
    --------
    >>> download_block_relationship("data/raw/census_2020", ["49"])  # doctest: +SKIP

    References
    ----------
    U.S. Census Bureau, 2020 Census block relationship files,
    https://www.census.gov/geographies/reference-files/time-series/geo/relationship-files.2020.html.
    """
    folder = Path(dest) / "relationship_blocks_2010_2020"
    out = []
    for st in states:
        fips = _fips(st)
        archive = download_file(
            BLOCK_RELATIONSHIP.format(fips=fips),
            folder / f"TAB2010_TAB2020_ST{fips}.zip",
            overwrite,
        )
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                target = folder / name
                if overwrite or not target.exists():
                    zf.extract(name, folder)
                out.append(target)
    return out


def download_block_assignment(
    dest: str | os.PathLike,
    states: Sequence[str],
    overwrite: bool = False,
) -> list[Path]:
    """Download the 2020 block assignment files (block to place and others).

    Each state file lists, for every 2020 census block, the county, the
    incorporated place or census designated place, the county subdivision and
    other areas it belongs to. It is the official way to know the city of a
    block.

    Parameters
    ----------
    dest : path-like
        Directory for the downloads; the files are stored in the subdirectory
        ``block_assignment_2020``.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Paths of the extracted text files (pipe separated).

    Examples
    --------
    >>> download_block_assignment("data/raw/geography", ["49"])  # doctest: +SKIP

    References
    ----------
    U.S. Census Bureau, 2020 Census block assignment files,
    https://www.census.gov/geographies/reference-files/2020/geo/block-assignment-files.html.
    """
    states_by_fips = {v: k for k, v in _state_table().items()}
    folder = Path(dest) / "block_assignment_2020"
    out = []
    for st in states:
        fips = _fips(st)
        usps = states_by_fips[fips]
        archive = download_file(
            BLOCK_ASSIGNMENT.format(fips=fips, usps=usps),
            folder / f"BlockAssign_ST{fips}_{usps}.zip",
            overwrite,
        )
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                target = folder / name
                if overwrite or not target.exists():
                    zf.extract(name, folder)
                out.append(target)
    return out


def download_gazetteer_places(
    dest: str | os.PathLike,
    states: Sequence[str],
    overwrite: bool = False,
) -> list[Path]:
    """Download the 2020 Census gazetteer of places (names and codes).

    Parameters
    ----------
    dest : path-like
        Directory for the downloads; the files are stored in the subdirectory
        ``gazetteer_2020``.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Paths of the tab separated files with the code (``GEOID``), name and
        type of every incorporated place and census designated place.

    Examples
    --------
    >>> download_gazetteer_places("data/raw/geography", ["49"])  # doctest: +SKIP

    References
    ----------
    U.S. Census Bureau, 2020 Gazetteer files,
    https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html.
    """
    folder = Path(dest) / "gazetteer_2020"
    return [
        download_file(
            GAZETTEER_PLACES.format(fips=_fips(st)),
            folder / f"2020_gaz_place_{_fips(st)}.txt",
            overwrite,
        )
        for st in states
    ]


def download_block_geometry(
    dest: str | os.PathLike,
    states: Sequence[str],
    overwrite: bool = False,
) -> list[Path]:
    """Download the 2020 census block boundaries (TIGER/Line shapefile).

    Parameters
    ----------
    dest : path-like
        Directory for the downloads; the files are stored in the subdirectory
        ``tiger_2020_block``.
    states : sequence of str
        States to request, as USPS code or FIPS code.
    overwrite : bool
        Download again even if the files exist.

    Returns
    -------
    list of pathlib.Path
        Paths of the extracted shapefiles. Utah is a zip of about 170 MB.

    Examples
    --------
    >>> download_block_geometry("data/raw/geography", ["49"])  # doctest: +SKIP

    References
    ----------
    U.S. Census Bureau, TIGER/Line Shapefiles 2020, blocks,
    https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html.
    """
    folder = Path(dest) / "tiger_2020_block"
    out = []
    for st in states:
        fips = _fips(st)
        archive = download_file(
            TIGER_BLOCKS.format(fips=fips),
            folder / f"tl_2020_{fips}_tabblock20.zip",
            overwrite,
        )
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                target = folder / name
                if overwrite or not target.exists():
                    zf.extract(name, folder)
                if name.endswith(".shp"):
                    out.append(target)
    return out


def download_resstock(
    dest: str | os.PathLike,
    state: str,
    upgrades: Sequence[int] = (0,),
    weather: bool = True,
    timeseries_buildings: Sequence[str] = (),
    overwrite: bool = False,
) -> list[Path]:
    """Download ResStock 2025 release 1 (actual 2018 weather) files for a state.

    Always downloads the documentation, the tract-to-county/PUMA lookup table
    and the annual results of the requested upgrades. Series per dwelling are
    large (6-7 MB each) and are only downloaded for the file names given.

    Parameters
    ----------
    dest : path-like
        Directory for the release.
    state : str
        USPS state code.
    upgrades : sequence of int
        Upgrade packages whose annual results are downloaded (0 is baseline).
    weather : bool
        Download the weather file of every county of the state.
    timeseries_buildings : sequence of str
        File names such as ``"10007-0.parquet"`` of the baseline (upgrade 0)
        15-minute series to fetch.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths.

    Examples
    --------
    >>> download_resstock("data/raw/resstock", "UT")  # doctest: +SKIP
    """
    dest = Path(dest)
    st = state.upper()
    items = [
        (
            f"{RESSTOCK_BASE}/{name.replace(' ', '%20')}",
            dest / "docs" / name.replace(" ", "_"),
        )
        for name in RESSTOCK_DOCS
    ]
    items.append(
        (
            f"{RESSTOCK_BASE}/geographic_information/spatial_tract_lookup_table.csv",
            dest / "geo" / "spatial_tract_lookup_table.csv",
        )
    )
    annual = f"{RESSTOCK_BASE}/metadata_and_annual_results/by_state/full/parquet"
    for up in upgrades:
        items.append(
            (
                f"{annual}/state={st}/{st}_upgrade{up}.parquet",
                dest / f"metadata_annual_{st.lower()}" / f"{st}_upgrade{up}.parquet",
            )
        )
    for name in timeseries_buildings:
        items.append(
            (
                f"{RESSTOCK_BASE}/timeseries_individual_buildings/by_state/"
                f"upgrade=0/state={st}/{name}",
                dest / f"timeseries_{st.lower()}" / name,
            )
        )
    if weather:
        prefix = RESSTOCK_BASE.split(".amazonaws.com/", 1)[1]
        listing = requests.get(
            "https://oedi-data-lake.s3.amazonaws.com/",
            params={"list-type": "2", "prefix": f"{prefix}/weather/state={st}/"},
            timeout=60,
        )
        listing.raise_for_status()
        for key in re.findall(r"<Key>([^<]*_2018\.csv)</Key>", listing.text):
            fname = key.rsplit("/", 1)[1]
            items.append(
                (
                    f"{RESSTOCK_BASE}/weather/state={st}/{fname}",
                    dest / f"weather_{st.lower()}" / fname,
                )
            )
    return _download_many(items, overwrite)


def download_resstock_timeseries(
    dest: str | os.PathLike,
    building_ids: Iterable[int],
    state: str,
    upgrade: int = 0,
    workers: int = 8,
) -> list[Path]:
    """Download the 15-minute ResStock series of many dwellings in parallel.

    Files that already exist are skipped, so an interrupted run can be resumed.

    Parameters
    ----------
    dest : path-like
        Directory for the series.
    building_ids : iterable of int
        Dwelling identifiers (``bldg_id`` in the annual results).
    state : str
        USPS state code.
    upgrade : int
        Upgrade package (0 is the baseline).
    workers : int
        Simultaneous downloads.

    Returns
    -------
    list of pathlib.Path
        Local paths, named ``<bldg_id>-<upgrade>.parquet``.

    Examples
    --------
    >>> download_resstock_timeseries("data/raw/resstock_ts", [100, 200], "UT")
    ...     # doctest: +SKIP
    """
    dest = Path(dest)
    st = state.upper()

    def fetch(bid: int) -> Path:
        name = f"{bid}-{upgrade}.parquet"
        url = (
            f"{RESSTOCK_BASE}/timeseries_individual_buildings/by_state/"
            f"upgrade={upgrade}/state={st}/{name}"
        )
        return download_file(url, dest / name)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch, building_ids))


def download_recs(dest: str | os.PathLike, overwrite: bool = False) -> list[Path]:
    """Download the 2020 Residential Energy Consumption Survey public microdata.

    Parameters
    ----------
    dest : path-like
        Directory for the files (microdata CSV, microdata guide, codebook).
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths.

    Examples
    --------
    >>> download_recs("data/raw/recs_2020")  # doctest: +SKIP
    """
    dest = Path(dest)
    return _download_many(((u, dest / n) for n, u in RECS_FILES.items()), overwrite)


def download_pums(
    dest: str | os.PathLike,
    state: str,
    year: int = 2018,
    period: str = "5-Year",
    overwrite: bool = False,
    record: str = "housing",
) -> list[Path]:
    """Download the American Community Survey public microdata of a state.

    The Public Use Microdata Sample (PUMS) holds one record per household, with
    its income, the cost of electricity, gas and other fuels, and the
    characteristics of the dwelling, and one record per person, with the income by
    source. One kind of record is downloaded per call.

    Parameters
    ----------
    dest : path-like
        Directory for the files; use one directory for each year and period.
    state : str
        USPS state code.
    year : int
        Last year of the file.
    period : {"5-Year", "1-Year"}
        Survey period: five years ending in ``year``, or ``year`` alone.
    overwrite : bool
        Download again even if the files exist.
    record : {"housing", "person"}
        Kind of record: households (``psam_h``) or persons (``psam_p``).

    Returns
    -------
    list of pathlib.Path
        Local paths: the zip, the extracted ``psam_<h or p><state FIPS>.csv`` and
        the data dictionary.

    Raises
    ------
    ValueError
        If ``period`` is not ``"5-Year"`` or ``"1-Year"``, or ``record`` is not
        ``"housing"`` or ``"person"``.
    RuntimeError
        If a file cannot be downloaded, or the zip lacks the file of the records.

    Examples
    --------
    >>> download_pums("data/raw/pums_2018/5-Year", "UT")  # doctest: +SKIP
    """
    if period not in ("5-Year", "1-Year"):
        raise ValueError("period must be '5-Year' or '1-Year'.")
    if record not in ("housing", "person"):
        raise ValueError("record must be 'housing' or 'person'.")
    letter = "h" if record == "housing" else "p"
    dest = Path(dest)
    st = state.upper()
    zip_name = f"csv_{letter}{st.lower()}.zip"
    dictionary = (
        f"PUMS_Data_Dictionary_{year - 4}-{year}.txt"
        if period == "5-Year"
        else f"PUMS_Data_Dictionary_{year}.txt"
    )
    items = [
        (f"{PUMS_BASE}/data/pums/{year}/{period}/{zip_name}", dest / zip_name),
        (f"{PUMS_BASE}/tech_docs/pums/data_dict/{dictionary}", dest / dictionary),
    ]
    paths = _download_many(items, overwrite)
    member = f"psam_{letter}{_fips(st)}.csv"
    target = dest / member
    if overwrite or not target.exists():
        with zipfile.ZipFile(paths[0]) as zf:
            if member not in zf.namelist():
                raise RuntimeError(f"{member} not found in {paths[0]}.")
            target.write_bytes(zf.read(member))
    return [*paths, target]


def download_eia930(
    dest: str | os.PathLike, year: int = 2018, overwrite: bool = False
) -> list[Path]:
    """Download the hourly demand of the balancing authorities for one year.

    The U.S. Energy Information Administration publishes, for every electric
    balancing authority, the hourly demand, generation and interchange it receives
    from the operators (form EIA-930), in two files of six months for each year.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    year : int
        Calendar year.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths of the two files (about 75 MB together for the whole country).

    Examples
    --------
    >>> download_eia930("data/raw/eia930_2018", year=2018)  # doctest: +SKIP
    """
    dest = Path(dest)
    items = (
        (
            f"{EIA930_BASE}/EIA930_BALANCE_{year}_{half}.csv",
            dest / f"EIA930_BALANCE_{year}_{half}.csv",
        )
        for half in EIA930_HALVES
    )
    return _download_many(items, overwrite)


def download_eia_state_totals(
    dest: str | os.PathLike, state: str, overwrite: bool = False
) -> list[Path]:
    """Download the measured residential consumption of a state.

    Three official files of the U.S. Energy Information Administration: the
    residential energy consumption of the state by fuel (State Energy Data
    System, table of the residential sector), the annual residential natural gas
    consumption of the state, and the electricity sales to ultimate customers by
    state and sector. They are totals sold by the utilities for the whole state,
    so they check the level of modeled consumption, not its split by use or tract.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    state : str
        Two-letter postal code of the state.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths of the three files (under 1 MB together).


    Examples
    --------
    >>> download_eia_state_totals("data/raw/eia_state_totals", "UT")  # doctest: +SKIP

    References
    ----------
    eia_2025_seds_consumption, eia_ng_residential_consumption_ut,
    eia_state_electricity_sales.
    """
    dest = Path(dest)
    code = state.upper()
    items = (
        (
            f"{EIA_STATE_BASE}/state/seds/sep_use/res/pdf/use_res_{code}.pdf",
            dest / f"use_res_{code}.pdf",
        ),
        (
            f"{EIA_STATE_BASE}/dnav/ng/hist/n3010{code.lower()}2A.htm",
            dest / f"n3010{code.lower()}2A.htm",
        ),
        (
            f"{EIA_STATE_BASE}/electricity/data/state/sales_annual.xlsx",
            dest / "sales_annual.xlsx",
        ),
    )
    return _download_many(items, overwrite)


def download_eia_monthly(
    dest: str | os.PathLike, state: str, overwrite: bool = False
) -> list[Path]:
    """Download the measured residential consumption of a state by month.

    Three official files of the U.S. Energy Information Administration: the monthly
    residential natural gas consumption of the state (million cubic feet, as
    delivered to customers), the monthly electricity sales by state and sector
    (survey form EIA-861M) and the annual number of residential natural gas
    customers. They are totals sold by the utilities for the whole state, so they
    check the seasonal pattern of the modeled energy, not its split by use or
    tract.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    state : str
        Two-letter postal code of the state.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths of the three files (about 2.3 MB together).


    Examples
    --------
    >>> download_eia_monthly("data/raw/eia_state_totals", "UT")  # doctest: +SKIP

    References
    ----------
    eia_ng_residential_consumption_monthly, eia_861m_monthly_sales,
    eia_ng_residential_consumers.
    """
    dest = Path(dest)
    code = state.upper()
    items = (
        (
            f"{EIA_STATE_BASE}/dnav/ng/hist/n3010{code.lower()}2m.htm",
            dest / f"n3010{code.lower()}2m.htm",
        ),
        (
            f"{EIA_STATE_BASE}/electricity/data/eia861m/xls/sales_revenue.xlsx",
            dest / "sales_revenue.xlsx",
        ),
        (
            f"{EIA_STATE_BASE}/dnav/ng/hist/na1501_s{code.lower()}_8a.htm",
            dest / f"na1501_s{code.lower()}_8a.htm",
        ),
    )
    return _download_many(items, overwrite)


def download_eia861_sales(
    dest: str | os.PathLike, years: Sequence[int], overwrite: bool = False
) -> list[Path]:
    """Download the annual sales and customers by utility (survey form EIA-861).

    Each year is a zip with every table of the survey; only the file of sales to
    ultimate customers (``Sales_Ult_Cust_<year>.xlsx``: revenue, sales and customers
    by utility, state and sector) is kept, in ``dest/f861<year>/``. The files of the
    last years are in the current folder of the source and the older ones in its
    archive; both are tried.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    years : sequence of int
        Survey years.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths of the sales files, one per year (about 5 MB downloaded per
        year).

    Raises
    ------
    RuntimeError
        If a year cannot be downloaded from either folder, or its zip has no sales
        file.

    Examples
    --------
    >>> download_eia861_sales("data/raw/eia861_multi", [2019, 2020])  # doctest: +SKIP

    References
    ----------
    eia_861_annual_survey.
    """
    dest = Path(dest)
    out = []
    for year in years:
        folder = dest / f"f861{year}"
        existing = (
            sorted(folder.glob("Sales_Ult_Cust_*.xlsx")) if folder.exists() else []
        )
        if existing and not overwrite:
            out.append(existing[0])
            continue
        zip_path = dest / f"f861{year}.zip"
        last: Exception | None = None
        for base in (
            f"{EIA_STATE_BASE}/electricity/data/eia861/archive/zip",
            f"{EIA_STATE_BASE}/electricity/data/eia861/zip",
        ):
            try:
                download_file(f"{base}/f861{year}.zip", zip_path, overwrite)
                break
            except RuntimeError as err:
                last = err
        else:
            raise RuntimeError(f"Could not download the survey of {year}: {last}")
        with zipfile.ZipFile(zip_path) as archive:
            names = [
                n
                for n in archive.namelist()
                if Path(n).name.startswith("Sales_Ult_Cust_")
            ]
            if not names:
                raise RuntimeError(f"The zip of {year} has no sales file.")
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / Path(names[0]).name
            target.write_bytes(archive.read(names[0]))
        out.append(target)
    return out


def download_prism(
    dest: str | os.PathLike,
    year: int = 2018,
    element: str = "tmean",
    resolution: str = "4km",
    overwrite: bool = False,
) -> list[Path]:
    """Download PRISM daily gridded climate rasters for one year.

    PRISM (Oregon State University) interpolates station data to a national
    grid; each daily download is a zip with a GeoTIFF, unzipped in place.

    Parameters
    ----------
    dest : path-like
        Directory for the rasters.
    year : int
        Calendar year.
    element : str
        Climate element (``"tmean"`` is mean temperature).
    resolution : str
        ``"4km"`` or ``"800m"``.
    overwrite : bool
        Download again even if the raster exists.

    Returns
    -------
    list of pathlib.Path
        Paths of the GeoTIFF rasters.

    Examples
    --------
    >>> download_prism("data/raw/climate", year=2018)  # doctest: +SKIP
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y%m%d")
    tifs = []
    for d in days:
        tif = next(iter(dest.glob(f"*_{d}.tif")), None)
        if tif is not None and not overwrite:
            tifs.append(tif)
            continue
        zpath = download_file(
            PRISM_DAILY.format(res=resolution, element=element, date=d),
            dest / f"{d}.zip",
            overwrite=True,
        )
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(dest)
        zpath.unlink()
        tifs.extend(dest.glob(f"*_{d}.tif"))
    return tifs


def download_lead(
    dest: str | os.PathLike,
    states: Sequence[str],
    overwrite: bool = False,
) -> list[Path]:
    """Download the 2022 Low-Income Energy Affordability Data (LEAD).

    LEAD is a product of the U.S. Department of Energy with household energy
    spending by census tract.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    states : sequence of str
        USPS state codes (one zip per state).
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths (state zips, data dictionary, tract list, methodology).

    Examples
    --------
    >>> download_lead("data/raw/lead_2022", ["49"])  # doctest: +SKIP
    """
    dest = Path(dest)
    items = [(f"{LEAD_BASE}/{n}", dest / n.replace("%20", "_")) for n in LEAD_GENERAL]
    items.append((LEAD_METHODOLOGY, dest / "lead-methodology_122024.pdf"))
    for s in states:
        name = f"{s.upper()}-2022-LEAD-data.zip"
        items.append((f"{LEAD_BASE}/{name}", dest / name))
    return _download_many(items, overwrite)


def download_ac_prevalence(
    dest: str | os.PathLike, overwrite: bool = False
) -> list[Path]:
    """Download the two tract-level air-conditioning prevalence sources.

    The Census Bureau's Local Air Conditioning Estimates (2023, experimental)
    and the Ahn and Uejio (2025) modeled prevalence by type (Harvard Dataverse,
    doi:10.7910/DVN/7GLPD7), whose zip is unpacked.

    Parameters
    ----------
    dest : path-like
        Directory for the files.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    list of pathlib.Path
        Local paths.

    Examples
    --------
    >>> download_ac_prevalence("data/raw/ac_prevalence")  # doctest: +SKIP
    """
    dest = Path(dest)
    items = [(u, dest / "lace_2023" / n) for n, u in LACE_FILES.items()]
    items += [
        (DATAVERSE_ACCESS.format(id=i), dest / "ahn_uejio_2025_tract" / n)
        for n, i in AHN_FILES.items()
    ]
    paths = _download_many(items, overwrite)
    zpath = dest / "ahn_uejio_2025_tract" / "summary_tract.zip"
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            target = zpath.parent / name
            if name.endswith(".csv") and "__MACOSX" not in name and not target.exists():
                zf.extract(name, zpath.parent)
    return paths


def download_tracking_the_sun(dest: str | os.PathLike, overwrite: bool = False) -> Path:
    """Download the public project-level data of distributed solar (Berkeley Lab).

    The file (about 250 MB, a zip with one csv) holds, for roughly 5.3 million
    systems installed through 2025 in the United States, the installed price paid
    before incentives, the size, the state and zip code, the customer segment, the
    ownership and the installation date (data update of August 2026).

    Parameters
    ----------
    dest : path-like
        Directory for the file.
    overwrite : bool
        Download again even if the file exists.

    Returns
    -------
    pathlib.Path
        Local path of the zip.

    Raises
    ------
    RuntimeError
        If the file cannot be downloaded (the source may have moved to a new
        edition).

    Examples
    --------
    >>> download_tracking_the_sun("data/raw/tracking_the_sun")  # doctest: +SKIP

    References
    ----------
    lbnl_tracking_the_sun_2026.
    """
    return download_file(
        TRACKING_THE_SUN_URL,
        Path(dest) / TRACKING_THE_SUN_FILE,
        overwrite,
        timeout=300,
    )


def download_usda_eligibility(dest: str | os.PathLike, overwrite: bool = False) -> Path:
    """Download the map of eligibility of the USDA rural housing programs.

    The file (about 11 MB, public domain) is a national shapefile of the areas that are
    **not** eligible for the single family housing loans and grants of Rural
    Development, among them the section 504 repair loans (urban areas; every place
    outside the polygons is eligible). Edition of 24 January 2024.

    Parameters
    ----------
    dest : path-like
        Directory for the zip and the extracted shapefile.
    overwrite : bool
        Download and extract again even if the files exist.

    Returns
    -------
    pathlib.Path
        Local path of the shapefile (``RD_SFH_MFH_IELGv2.shp``).

    Raises
    ------
    RuntimeError
        If the file cannot be downloaded (the source may have moved to a new
        edition).

    Examples
    --------
    >>> download_usda_eligibility("data/raw/usda_eligibility")  # doctest: +SKIP

    References
    ----------
    usda_rd_property_eligibility.
    """
    folder = Path(dest)
    archive = download_file(
        USDA_ELIGIBILITY_URL, folder / USDA_ELIGIBILITY_FILE, overwrite, timeout=180
    )
    shapefile = folder / "RD_SFH_MFH_IELGv2.shp"
    if overwrite or not shapefile.exists():
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.namelist():
                if member.endswith("/"):
                    continue
                (folder / Path(member).name).write_bytes(zipped.read(member))
    return shapefile
