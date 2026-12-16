"""Annual energy of every donor dwelling with the heat pump and the envelope combined.

Run from the project root: ``python analysis/35_combined_full.py``. It needs what
``34_combined_pilot.py`` needs and takes a few hours (``config.RUN_COMBINED_FULL``).

Section A. The donor dwellings of ResStock in the state to which both the heat pump
package (4) and the envelope package (16) apply (every building type, with or without
occupants). For each one, the home files of the baseline, the heat pump and the
envelope packages and the weather file (``34_combined_pilot.py`` explains the format).

Section B (behind ``config.RUN_COMBINED_FULL``). The baseline is simulated with
OpenStudio-HPXML; the design heating load of the heat pump and of the envelope homes
comes from a pass without simulation; the combined home is built with the equipment
of the heat pump package scaled by the ratio of the two loads
(``utah_ejpi.hpxml_combine``) and simulated with the same schedules. To keep the disk
small only the annual results of each simulation are kept. The run resumes where it
stopped. Writes ``combined_full_energy_<state>.csv`` (annual energy by fuel of the
baseline and of the combined home, the scale of the capacities) and
``combined_full_failures_<state>.csv`` in ``data/results/tables``.
"""

import importlib
import logging
import shutil
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config

STATE = config.STATE.lower()
OUT = config.INTERIM / f"combined_full_{STATE}"
TABLES = config.ROOT / "data" / "results" / "tables"


def _pilot():
    return importlib.import_module("34_combined_pilot")


def eligible() -> pd.DataFrame:
    """Donor dwellings where both packages apply."""
    pilot = _pilot()
    base = pilot._metadata(0, ["bldg_id", "in.county"])
    ok = None
    for upgrade in (4, 16):
        flag = pilot._metadata(upgrade, ["bldg_id", "applicability"])
        flag = set(flag[flag["applicability"].astype(bool)]["bldg_id"])
        ok = flag if ok is None else ok & flag
    return base[base["bldg_id"].isin(ok)].sort_values("bldg_id")


def _prepare(task: tuple[int, str]) -> tuple[int, str]:
    building, county = task
    pilot = _pilot()
    folder = OUT / f"bldg{building:07d}"
    if (folder / "heat_pump.xml").exists():
        return building, "ok"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        xml, idf = {}, {}
        for name, upgrade in (("base", 0), ("heat_pump", 4), ("envelope", 16)):
            xml[name], idf[name] = pilot._download(upgrade, building)
        epw = folder / "weather.epw"
        epw.write_text(
            pilot._weather(idf["base"], county), encoding="utf-8", newline="\n"
        )
        for name, text in xml.items():
            (folder / f"{name}.xml").write_text(
                pilot.hc.prepare_for_simulation(text, epw.as_posix()), encoding="utf-8"
            )
        return building, "ok"
    except Exception as error:  # a failed download is reported, not fatal
        return building, f"error: {error}"


def _run(task: tuple[int, str, bool]) -> tuple[int, str, int]:
    """Run one home; keep only the annual results."""
    building, name, design_only = task
    folder = OUT / f"bldg{building:07d}"
    out = folder / f"out_{name}"
    if (out / "run" / "results_annual.csv").exists():
        return building, name, 0
    exe = config.OPENSTUDIO_DIR / "bin" / "openstudio.exe"
    script = config.OS_HPXML_DIR / "workflow" / "run_simulation.rb"
    command = [str(exe), str(script), "-x", str(folder / f"{name}.xml"), "-o", str(out)]
    if design_only:
        command += ["--skip-simulation", "-s"]
    else:
        command += ["--add-stochastic-schedules", "-s"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    keep = out / "run" / "results_annual.csv"
    if keep.exists():
        saved = keep.read_bytes()
        shutil.rmtree(out, ignore_errors=True)
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_bytes(saved)
    return building, name, done.returncode


def section_a_inputs() -> pd.DataFrame:
    """Write the home files of every eligible dwelling."""
    table = eligible()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(int(r.bldg_id), r._2) for r in table.itertuples()]
    failed = []
    with Pool(8) as pool:
        for i, (building, status) in enumerate(pool.imap_unordered(_prepare, tasks)):
            if status != "ok":
                failed.append((building, status))
            if i % 200 == 0:
                logging.info("prepared %d of %d", i, len(tasks))
    logging.info("inputs prepared; %d failed", len(failed))
    return table[~table["bldg_id"].isin([b for b, _ in failed])]


def section_b_simulate(table: pd.DataFrame) -> pd.DataFrame:
    """Simulate the baseline and the combined home of every dwelling."""
    pilot = _pilot()
    buildings = [int(b) for b in table["bldg_id"]]
    first = [(b, "base", False) for b in buildings]
    first += [(b, v, True) for b in buildings for v in ("heat_pump", "envelope")]
    codes = {}
    with Pool(config.COMBINED_WORKERS) as pool:
        for i, (b, name, code) in enumerate(pool.imap_unordered(_run, first)):
            codes[(b, name)] = code
            if i % 500 == 0:
                logging.info("first stage %d of %d", i, len(first))
        scales = {}
        for b in buildings:
            try:
                scales[b] = pilot._write_combined(b, folder_root=OUT)
            except (OSError, ValueError, IndexError):
                codes[(b, "combined")] = -1
        second = [(b, "combined", False) for b in scales]
        for i, (b, name, code) in enumerate(pool.imap_unordered(_run, second)):
            codes[(b, name)] = code
            if i % 500 == 0:
                logging.info("second stage %d of %d", i, len(second))
    rows, failures = [], []
    for b in buildings:
        for name in ("base", "combined"):
            path = OUT / f"bldg{b:07d}" / f"out_{name}" / "run" / "results_annual.csv"
            if path.exists():
                rows.append(
                    {
                        "bldg_id": b,
                        "version": name,
                        **pilot._annual(path),
                        "capacity_scale": scales.get(b, np.nan),
                    }
                )
            else:
                failures.append(
                    {"bldg_id": b, "version": name, "code": codes.get((b, name))}
                )
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / f"combined_full_energy_{STATE}.csv", index=False)
    pd.DataFrame(failures).to_csv(
        TABLES / f"combined_full_failures_{STATE}.csv", index=False
    )
    logging.info("simulated %d results, %d failures", len(result), len(failures))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    table = section_a_inputs()
    if config.RUN_COMBINED_FULL:
        section_b_simulate(table)
