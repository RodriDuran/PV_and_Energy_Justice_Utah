"""Inventory and copy of the files to deposit in a repository such as Zenodo.

Run from the project root with ``config.RUN_DEPOSIT = True``: ``python
analysis/60_deposit.py``. It reads the tables and results that the analysis wrote and
writes, in ``config.DEPOSIT_DIR`` (inside ``data/``, which the Git repository ignores),
one folder per record of the deposit:

``record1_results``
    Every table and figure of ``data/results`` and the tables by tract of
    ``data/processed``.
``record2_households``
    The modeled households of each tract with their weight, income, bill and scores.
``record3_models``
    Not written here: ``archive_models.py`` writes the manifest and the zip of the
    simulation models of the dwellings.
``record4_intermediate``
    The files of ``data/processed`` that take the longest to recompute.
``record5_reference``
    The reference tables with their sources (tariffs, taxes, aid programs, prices,
    standards) and the catalog of variables.

Section A writes, for each record, ``files.csv`` (path, size and SHA-256 sum of every
file) and ``columns.csv`` (file, column and type of every table). Section B copies the
files of the records 1, 2 and 5 (and of the record 4 only with
``config.DEPOSIT_COPY_INTERMEDIATE``, about 4 GB) keeping their relative paths. The
description of each record is its ``README.md``, which is written by hand. Takes a few
minutes (the sums of the intermediate files dominate). Nothing is written outside
``config.DEPOSIT_DIR``.
"""

import hashlib
import logging
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import config

STATE = config.STATE.lower()
ROOT = config.ROOT
PACKAGE_DATA = ROOT / "src" / "utah_ejpi" / "data"
RECORDS = {
    "record1_results": (
        ("data/results/tables", "*.csv", False),
        ("data/results/figures", "*.png", False),
        ("data/processed", "tract_*.csv", False),
    ),
    "record2_households": (
        ("data/interim", f"aid_dwellings*_{STATE}.parquet", False),
        ("data/interim", f"load_households*_{STATE}.parquet", False),
    ),
    "record4_intermediate": (("data/processed", "*", True),),
    "record5_reference": (
        ("data/reference", "*.csv", True),
        ("src/utah_ejpi/data", "*.csv", False),
    ),
}
TABLE_SUFFIXES = (".csv", ".parquet")


def _files(spec: tuple[tuple[str, str, bool], ...]) -> list[Path]:
    """Files of a record: folder, pattern and whether to look inside subfolders."""
    found: list[Path] = []
    for folder, pattern, recursive in spec:
        base = ROOT / folder
        paths = base.rglob(pattern) if recursive else base.glob(pattern)
        found += [
            p
            for p in paths
            if p.is_file()
            and not any(part.startswith("_") for part in p.relative_to(base).parts)
        ]
    return sorted(found)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _columns(path: Path) -> list[tuple[str, str]]:
    """Names and types of the columns of a CSV or Parquet file (header only)."""
    if path.suffix == ".parquet":
        schema = pq.read_schema(path)
        return [(name, str(schema.field(name).type)) for name in schema.names]
    try:
        header = pd.read_csv(path, nrows=200, low_memory=False)
    except pd.errors.EmptyDataError:
        logging.warning("%s has no columns", path.name)
        return []
    return [(name, str(kind)) for name, kind in header.dtypes.items()]


def section_a_inventory(out: Path) -> None:
    """Write ``files.csv`` and ``columns.csv`` of every record."""
    for record, spec in RECORDS.items():
        files = _files(spec)
        rows, columns = [], []
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            rows.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
            if path.suffix in TABLE_SUFFIXES:
                columns += [
                    {"file": relative, "column": name, "type": kind}
                    for name, kind in _columns(path)
                ]
        folder = out / record
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / "files.csv", index=False)
        pd.DataFrame(columns).to_csv(folder / "columns.csv", index=False)
        logging.info(
            "%s: %d files, %.1f MB",
            record,
            len(rows),
            sum(r["bytes"] for r in rows) / 1e6,
        )


def section_b_copy(out: Path) -> None:
    """Copy the files of the records keeping their paths relative to the project."""
    records = ["record1_results", "record2_households", "record5_reference"]
    if config.DEPOSIT_COPY_INTERMEDIATE:
        records.append("record4_intermediate")
    for record in records:
        for path in _files(RECORDS[record]):
            target = out / record / "data" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        logging.info("copied %s", record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not config.RUN_DEPOSIT:
        raise SystemExit("set RUN_DEPOSIT = True in config.py to build the deposit")
    config.DEPOSIT_DIR.mkdir(parents=True, exist_ok=True)
    section_a_inventory(config.DEPOSIT_DIR)
    section_b_copy(config.DEPOSIT_DIR)
