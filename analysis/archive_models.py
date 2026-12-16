"""Manifest and archive of the model files of the dwellings, so that none is lost.

Run from the project root: ``python analysis/archive_models.py`` when the simulations of
``43_scenario_runs.py`` are finished. It lists every file of the folders that hold the
models and results of the simulations (the home files and the EnergyPlus models that
OpenStudio-HPXML wrote, the generated schedules, the setpoints of the normative
thermostat and the hourly series), with its size and SHA-256 sum, and writes the table
``manifest_<state>.csv`` and the versions of the tools ``tools_<state>.json`` in
``data/results/tables``. If ``config.MODELS_ARCHIVE_DIR`` is set, it also writes a zip
file there (the folder must be given explicitly and is never inside the home folder of
the user), and checks it against the manifest. The zip is the file to deposit in a
repository such as Zenodo. Nothing is written outside the folder that is given.
"""

import hashlib
import json
import logging
import time
import zipfile
from pathlib import Path

import pandas as pd

import config

STATE = config.STATE.lower()
TABLES = config.ROOT / "data" / "results" / "tables"
FOLDERS = (
    f"scenario_models_{STATE}",
    f"combined_full_{STATE}",
    f"combined_hourly_{STATE}",
    f"comfort_gap_resim_{STATE}",
)
SKIP_PARTS = {"work", "errors", "__pycache__"}


def tool_versions() -> dict[str, str]:
    """Versions of the tools that wrote the models, from the paths of the project."""
    return {
        "OpenStudio": config.OPENSTUDIO_DIR.parts[-2],
        "OpenStudio-HPXML": config.OS_HPXML_DIR.parts[-2],
        "EnergyPlus": "24.2",
        "ResStock": "2025 release 1, weather year 2018 (NREL, end-use load profiles)",
        "date": time.strftime("%Y-%m-%d"),
    }


def _files(limit: int | None = None) -> list[Path]:
    found = []
    for name in FOLDERS:
        base = config.INTERIM / name
        if not base.exists():
            logging.warning("%s does not exist", base)
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and not (set(path.parts) & SKIP_PARTS):
                found.append(path)
    return found[:limit]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(limit: int | None = None) -> pd.DataFrame:
    """List of files with size and SHA-256; written to ``manifest_<state>.csv``."""
    rows = []
    for i, path in enumerate(_files(limit)):
        rows.append(
            {
                "path": path.relative_to(config.INTERIM).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
        if i % 5000 == 0:
            logging.info("manifest: %d files", i)
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"manifest_{STATE}.csv", index=False)
    (TABLES / f"tools_{STATE}.json").write_text(
        json.dumps(tool_versions(), indent=2), encoding="utf-8"
    )
    logging.info("manifest: %d files, %.1f GB", len(table), table["bytes"].sum() / 1e9)
    return table


def write_archive(destination: Path, manifest: pd.DataFrame) -> Path:
    """Write the zip file of the manifest and check every member against it."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"models_{STATE}_{time.strftime('%Y%m%d')}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for row in manifest.itertuples():
            z.write(config.INTERIM / row.path, arcname=row.path)
        z.write(TABLES / f"manifest_{STATE}.csv", arcname="manifest.csv")
        z.write(TABLES / f"tools_{STATE}.json", arcname="tools.json")
    expected = dict(zip(manifest["path"], manifest["sha256"], strict=True))
    bad = 0
    with zipfile.ZipFile(target) as z:
        for info in z.infolist():
            if info.filename in expected:
                digest = hashlib.sha256()
                with z.open(info) as member:
                    for block in iter(lambda: member.read(1 << 20), b""):
                        digest.update(block)
                bad += digest.hexdigest() != expected[info.filename]
    logging.info(
        "archive %s: %.1f GB, %d members differ",
        target,
        target.stat().st_size / 1e9,
        bad,
    )
    if bad:
        raise RuntimeError(f"{bad} members of the archive differ from the manifest")
    return target


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    listed = write_manifest()
    if config.MODELS_ARCHIVE_DIR is not None:
        write_archive(Path(config.MODELS_ARCHIVE_DIR), listed)
    else:
        logging.info("config.MODELS_ARCHIVE_DIR is not set: no archive written")
