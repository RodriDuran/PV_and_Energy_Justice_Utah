"""Hourly fuel use of the four versions of every donor dwelling, simulated again.

Run from the project root: ``python analysis/40_combined_hourly.py``. It needs the home
files written by ``35_combined_full.py`` (``data/interim/combined_full_ut``), OpenStudio
and OpenStudio-HPXML (``config.OPENSTUDIO_DIR``, ``config.OS_HPXML_DIR``) and the flag
``config.RUN_COMBINED_HOURLY``. It takes several hours.

For each of the ``35_combined_full.py`` dwellings (both packages apply) the baseline
home, the heat pump, the envelope and the combined home are simulated with the same
generator of occupancy schedules and the hourly consumption of every fuel is kept
(``--hourly fuels`` of OpenStudio-HPXML: electricity, natural gas, propane, fuel oil,
wood cord and wood pellets, in kWh). The inputs are copied into a work folder for each
run because OpenStudio-HPXML writes the path of the schedules into the file that it
reads: a file that was run before fails on a second run. Writes one file per dwelling,
``data/interim/combined_hourly_<state>/bldg<id>.parquet``, with the columns
``version``, ``hour`` (0 to 8759) and one column per fuel. The hourly shape is used
as a change over the baseline home, like the annual results: the occupancy schedules
are generated, not those of ResStock.
"""

import logging
import re
import shutil
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utah_ejpi import hpxml_combine as hc

STATE = config.STATE.lower()
SOURCE = config.INTERIM / f"combined_full_{STATE}"
OUT = config.INTERIM / f"combined_hourly_{STATE}"
VERSIONS = ("base", "heat_pump", "envelope", "combined")
FUELS = {
    "Electricity": "electricity",
    "Natural Gas": "natural_gas",
    "Propane": "propane",
    "Fuel Oil": "fuel_oil",
    "Wood Cord": "wood_cord",
    "Wood Pellets": "wood_pellets",
}
KWH_PER_MBTU = 293.071
HOURS = 8760


def read_hourly(path: Path) -> pd.DataFrame:
    """Hourly consumption by fuel (kWh) from the timeseries file of OpenStudio-HPXML.

    The columns are named ``Fuel Use: <fuel>: Total``; the first row holds the unit of
    each column (kWh, kBtu or MBtu) and is used to convert to kWh. Fuels without a
    column are zero.
    """
    table = pd.read_csv(path)
    units = table.iloc[0]
    data = table.iloc[1:].reset_index(drop=True)
    to_kwh = {"kWh": 1.0, "kBtu": KWH_PER_MBTU / 1000.0, "MBtu": KWH_PER_MBTU}
    out = pd.DataFrame(index=np.arange(len(data)))
    for label, name in FUELS.items():
        column = f"Fuel Use: {label}: Total"
        if column in data.columns:
            out[name] = data[column].to_numpy(float) * to_kwh[units[column]]
        else:
            out[name] = 0.0
    return out


def simulate_hourly(task: tuple[int, str]) -> tuple[int, str, int]:
    """Simulate one version of one dwelling and keep its hourly fuel use."""
    building, name = task
    folder = SOURCE / f"bldg{building:07d}"
    target = OUT / f"bldg{building:07d}_{name}.parquet"
    if target.exists():
        return building, name, 0
    exe = config.OPENSTUDIO_DIR / "bin" / "openstudio.exe"
    script = config.OS_HPXML_DIR / "workflow" / "run_simulation.rb"
    work_root = OUT / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_root, prefix="run_") as work:
        work = Path(work)
        epw = folder / "weather.epw"
        text = (folder / f"{name}.xml").read_text(encoding="utf-8")
        clean = hc.prepare_for_simulation(text, epw.as_posix())
        # the schedules path added by an earlier run is dangling: drop it
        clean = re.sub(
            r"\s*<(\w+:)?SchedulesFilePath>[^<]*</(\w+:)?SchedulesFilePath>", "", clean
        )
        home = work / f"{name}.xml"
        home.write_text(clean, encoding="utf-8")
        done = subprocess.run(
            [
                str(exe),
                str(script),
                "-x",
                str(home),
                "-o",
                str(work / "out"),
                "--add-stochastic-schedules",
                "-s",
                "--hourly",
                "fuels",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        series = work / "out" / "run" / "results_timeseries.csv"
        if done.returncode != 0 or not series.exists():
            return building, name, done.returncode or -1
        hourly = read_hourly(series)
        if len(hourly) != HOURS:
            return building, name, -2
        hourly.astype("float32").to_parquet(target)
    return building, name, 0


def buildings() -> list[int]:
    """Donor dwellings with the four home files written by ``35_combined_full.py``."""
    found = []
    for folder in sorted(SOURCE.glob("bldg*")):
        if all((folder / f"{v}.xml").exists() for v in VERSIONS):
            found.append(int(folder.name.removeprefix("bldg")))
    return found


def section_a_simulate(limit: int | None = None) -> pd.DataFrame:
    """Simulate the four versions of every dwelling; report the failures."""
    OUT.mkdir(parents=True, exist_ok=True)
    ids = buildings()[:limit]
    tasks = [(b, v) for b in ids for v in VERSIONS]
    failures = []
    with Pool(config.COMBINED_WORKERS) as pool:
        for i, (b, v, code) in enumerate(pool.imap_unordered(simulate_hourly, tasks)):
            if code != 0:
                failures.append({"bldg_id": b, "version": v, "code": code})
            if i % 500 == 0:
                logging.info("hourly runs %d of %d", i, len(tasks))
    table = pd.DataFrame(failures, columns=["bldg_id", "version", "code"])
    table.to_csv(
        config.ROOT
        / "data"
        / "results"
        / "tables"
        / f"combined_hourly_failures_{STATE}.csv",
        index=False,
    )
    logging.info("hourly runs: %d tasks, %d failures", len(tasks), len(table))
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.RUN_COMBINED_HOURLY:
        section_a_simulate()
    shutil.rmtree(OUT / "work", ignore_errors=True)
