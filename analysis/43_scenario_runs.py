"""Every version of every modeled dwelling, at the current and the normative thermostat.

Run from the project root: ``python analysis/43_scenario_runs.py``. It needs the home
files written by ``35_combined_full.py`` (``data/interim/combined_full_<state>``), the
published ResStock results and weather tables, the windows of the time use survey of
``06_resimulation.py``, OpenStudio and OpenStudio-HPXML (``config.OPENSTUDIO_DIR``,
``config.OS_HPXML_DIR``) and EnergyPlus 24.2 (``config.ENERGYPLUS_DIR``). The long
computations are behind ``config.RUN_SCENARIO_PILOT`` and ``config.RUN_SCENARIO_FULL``.

One tool for every version. For each dwelling the versions are the baseline, the heat
pump, the envelope and the heat pump with the envelope (``combined``); where only one
of the two ResStock packages applies, the baseline and that package. OpenStudio-HPXML
writes the EnergyPlus model of each home file without simulating it, with the same
generated schedules of occupancy for every version of a dwelling (the model is written
with the option ``--skip-simulation`` and translated from OpenStudio to EnergyPlus by
``translate_osm.rb``, the translation that OpenStudio-HPXML does before simulating; the
annual electricity and gas of a model translated this way equal those of a full run),
and EnergyPlus 24.2 runs it twice: once as it is (the current behavior) and once
with the normative thermostat of :mod:`utah_ejpi.comfort_gap`, with the same
preparation as the baseline of ``06_resimulation.py`` (windows of activity from the
time use survey, pre-conditioning, ideal cooling for the dwellings without a cooling
system). The own setpoints of the baseline are used for every version.

A vacant dwelling (no residents) has no generated schedules: nobody is at home, so the
normative thermostat requires nothing and both modes coincide.

Section A. List of dwellings and their group (both packages, only the envelope, only
the heat pump) and the home files of the dwellings with a single package. Writes
``data/interim/scenario_models_<state>/dwellings.csv``.

Section B (behind ``config.RUN_SCENARIO_FULL``; the pilot of
``config.SCENARIO_PILOT_SIZE`` dwellings is behind ``config.RUN_SCENARIO_PILOT``). For
each dwelling and version it writes ``series_<version>.parquet`` (8,760 hourly rows:
useful heating and cooling energy, indoor temperature, meters of heating, cooling and
fans and the whole-home meters of every fuel, for both modes), and keeps the model that
OpenStudio-HPXML wrote (``idf/<version>.idf.gz``), the generated schedules
(``in.schedules.csv.gz``) and the setpoints of the normative thermostat
(``setpoints_normative.csv.gz``), so that every run can be reproduced and published.
The run resumes where it stopped; failures are written to ``errors/``.

Section C (pilot). Checks of the tool against the ResStock models of
``06_resimulation.py``: rank correlation and median ratio of the useful energy of the
baseline at the normative thermostat, and of the heat pump against the published
package. The acceptance criterion was fixed before the first run: rank correlation of
at least 0.95 and median ratio between 0.85 and 1.15. Writes
``scenario_pilot_checks_<state>.csv`` in ``data/results/tables``.
"""

import gzip
import importlib
import logging
import os
import shutil
import subprocess
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
import resimulation_tools as tools
from utah_ejpi import comfort_gap as cg
from utah_ejpi import hpxml_combine as hc
from utah_ejpi import resimulation as rs

STATE = config.STATE.lower()
OUT = config.INTERIM / f"scenario_models_{STATE}"
COMBINED = config.INTERIM / f"combined_full_{STATE}"
RESIM = config.INTERIM / f"comfort_gap_resim_{STATE}"
TABLES = config.ROOT / "data" / "results" / "tables"
VERSIONS = ("base", "heat_pump", "envelope", "combined")
GROUP_VERSIONS = {
    "both": VERSIONS,
    "envelope_only": ("base", "envelope"),
    "heat_pump_only": ("base", "heat_pump"),
}
UPGRADE_OF = {"heat_pump": 4, "envelope": 16}
FACILITY = {
    "fac_electricity": "Electricity:Facility",
    "fac_natural_gas": "NaturalGas:Facility",
    "fac_propane": "Propane:Facility",
    "fac_fuel_oil": "FuelOilNo2:Facility",
    "fac_other_1": "OtherFuel1:Facility",
    "fac_other_2": "OtherFuel2:Facility",
}
J_TO_KWH = 1.0 / 3.6e6
MIN_RANK_CORRELATION = 0.95
RATIO_RANGE = (0.85, 1.15)


def _pilot():
    return importlib.import_module("34_combined_pilot")


def _windows() -> pd.DataFrame:
    path = importlib.import_module("06_resimulation").WINDOWS
    return pd.read_csv(path)


def dwelling_table() -> pd.DataFrame:
    """Dwellings with at least one package, with county, persons and group."""
    pilot = _pilot()
    base = pilot._metadata(
        0, ["bldg_id", "in.county", "in.occupants", "in.hvac_cooling_type"]
    )
    flags = {}
    for name, upgrade in UPGRADE_OF.items():
        table = pilot._metadata(upgrade, ["bldg_id", "applicability"])
        flags[name] = set(table[table["applicability"].astype(bool)]["bldg_id"])
    ids = base["bldg_id"]
    hp, env = ids.isin(flags["heat_pump"]), ids.isin(flags["envelope"])
    group = np.select(
        [hp & env, env & ~hp, hp & ~env],
        ["both", "envelope_only", "heat_pump_only"],
        default="none",
    )
    persons = (
        base["in.occupants"].astype(str).str.replace("+", "", regex=False).astype(int)
    )
    table = pd.DataFrame(
        {
            "bldg_id": ids.astype(int),
            "county": base["in.county"],
            "persons": persons.clip(1, 4).astype(int),
            "no_cooling": base["in.hvac_cooling_type"] == "None",
            "group": group,
        }
    )
    return table[table["group"] != "none"].sort_values("bldg_id").reset_index(drop=True)


def _folder(building: int) -> Path:
    return OUT / f"bldg{building:07d}"


def _epw(building: int, county: str) -> Path:
    """Weather file of the county; built once from the model of a dwelling of it."""
    cache = OUT / "weather" / f"{county}.epw"
    if cache.exists():
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    own = COMBINED / f"bldg{building:07d}" / "weather.epw"
    if own.exists():
        shutil.copyfile(own, cache)
    else:
        _, idf = _pilot()._download(0, building)
        cache.write_text(_pilot()._weather(idf, county), encoding="utf-8", newline="\n")
    return cache


def prepare_inputs(row: tuple) -> tuple[int, str]:
    """Home files of one dwelling in its folder (copied or downloaded)."""
    building, county, _persons, _no_cool, group = row
    folder = _folder(building)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        _epw(building, county)
        for version in GROUP_VERSIONS[group]:
            target = folder / f"{version}.xml"
            if target.exists():
                continue
            source = COMBINED / f"bldg{building:07d}" / f"{version}.xml"
            if source.exists():
                shutil.copyfile(source, target)
                continue
            xml, _ = _pilot()._download(UPGRADE_OF.get(version, 0), building)
            target.write_text(xml, encoding="utf-8")
        return building, "ok"
    except Exception as error:  # reported, not fatal
        return building, f"error: {error}"


def _generate(xml: Path, epw: Path, work: Path) -> tuple[str, Path]:
    """EnergyPlus model and schedules that OpenStudio-HPXML writes for a home file."""
    text = hc.prepare_for_simulation(xml.read_text(encoding="utf-8"), epw.as_posix())
    home = work / "home.xml"
    home.write_text(text, encoding="utf-8")
    exe = config.OPENSTUDIO_DIR / "bin" / "openstudio.exe"
    script = config.OS_HPXML_DIR / "workflow" / "run_simulation.rb"
    out = work / "gen"
    done = subprocess.run(
        [
            str(exe),
            str(script),
            "-x",
            str(home),
            "-o",
            str(out),
            "--add-stochastic-schedules",
            "-s",
            "--skip-simulation",
            "-d",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    osm, idf = out / "run" / "in.osm", out / "run" / "in.idf"
    if done.returncode != 0 or not osm.exists():
        raise RuntimeError(f"model not written: {done.stdout[-300:]}")
    translate = subprocess.run(
        [
            str(exe),
            str(Path(__file__).with_name("translate_osm.rb")),
            str(osm),
            str(idf),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if translate.returncode != 0 or not idf.exists():
        raise RuntimeError(f"model not translated: {translate.stdout[-300:]}")
    return idf.read_text(encoding="utf-8", errors="replace"), out / "run"


def _facility(frame: pd.DataFrame, tag: str) -> dict[str, np.ndarray]:
    out = {}
    for key, meter in FACILITY.items():
        column = f"{meter} [J](TimeStep)"
        values = frame[column] if column in frame else np.zeros(len(frame))
        out[f"{key}_{tag}"] = tools.hourly_sum(np.asarray(values) * J_TO_KWH)
    return out


def _gzip(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as handle, gzip.open(target, "wb", 6) as packed:
        shutil.copyfileobj(handle, packed)


def _run_version(version, xml, epw, work, own, persons, no_cool, windows, folder):
    """Both modes of one version; returns the hourly columns of the series."""
    vdir = work / version
    vdir.mkdir(parents=True, exist_ok=True)
    idf_text, run = _generate(xml, epw, vdir)
    occupied = (run / "in.schedules.csv").exists()
    if occupied:
        shutil.copyfile(run / "in.schedules.csv", vdir / "in.schedules.csv")
    _gzip(run / "in.idf", folder / "idf" / f"{version}.idf.gz")
    (vdir / "run.idf").write_text(
        rs.prepare_model(idf_text, extra_requests=rs.FACILITY_METER_REQUESTS),
        encoding="utf-8",
    )
    foundation = False
    if tools.run_energyplus(vdir / "run.idf", epw, vdir / "out_cur") != 0:
        log = vdir / "out_cur" / "eplusout.err"
        text = log.read_text(errors="replace") if log.exists() else ""
        if "Custom Block Material Name" not in text:
            raise RuntimeError(f"{version}: current run failed: {text[-400:]}")
        run_idf = vdir / "run.idf"
        run_idf.write_text(
            rs.fix_foundation_custom_blocks(run_idf.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
        if tools.run_energyplus(run_idf, epw, vdir / "out_cur") != 0:
            raise RuntimeError(f"{version}: current run failed after the repair")
        foundation = True
    current = tools.read_outputs(vdir / "out_cur")
    if own is None:
        own_h = current["HEATING SETPOINT:Schedule Value [](TimeStep)"].to_numpy(float)
        own_c = current["COOLING SETPOINT:Schedule Value [](TimeStep)"].to_numpy(float)
        if occupied:
            presence = pd.read_csv(vdir / "in.schedules.csv", usecols=["occupants"])[
                "occupants"
            ].to_numpy(float)
            _gzip(vdir / "in.schedules.csv", folder / "in.schedules.csv.gz")
        else:  # a vacant dwelling has no generated schedules and nobody at home
            presence = np.zeros(tools.STEPS)
        assert len(own_h) == tools.STEPS == len(presence)
        own = (own_h, own_c, presence)
    own_h, own_c, presence = own
    norm_idf, required, pre = tools.normative_files(
        vdir,
        "norm",
        own_h,
        own_c,
        presence,
        persons,
        config.PRECONDITIONING_HOURS,
        cg.DEFAULT_FLOOR_C,
        cg.DEFAULT_CEILING_C,
        no_cool,
        windows,
    )
    if tools.run_energyplus(norm_idf, epw, vdir / "out_norm") != 0:
        raise RuntimeError(f"{version}: normative run failed")
    norm = tools.read_outputs(vdir / "out_norm")
    if version == "base":
        _gzip(vdir / "setpoints_norm.csv", folder / "setpoints_normative.csv.gz")
    unserved = (
        "IDEAL AIR SYSTEM:Zone Ideal Loads Zone Sensible Cooling Energy [J](TimeStep)"
    )
    cols = {
        **tools.summarize_run(current, "cur"),
        **tools.summarize_run(norm, "norm"),
        **_facility(current, "cur"),
        **_facility(norm, "norm"),
        "cool_unserved_norm": tools.hourly_sum(norm[unserved] * tools.J_TO_KBTU)
        if unserved in norm
        else np.zeros(8760),
        "kiva_fix": np.full(8760, float(foundation)),
        "t_out": tools.hourly_sum(
            current["Environment:Site Outdoor Air Drybulb Temperature [C](TimeStep)"],
            "mean",
        ),
    }
    if version == "base":
        daylight = cg.daylight_saving_mask(
            2018, observes=config.OBSERVES_DAYLIGHT_SAVING
        )
        cols["required_std"] = tools.hourly_sum(
            cg.to_standard_time(required, daylight).astype(float), "mean"
        )
    return cols, own


def simulate_dwelling(row: tuple) -> tuple[int, str, float]:
    """All the versions of one dwelling; the series of each one is written to disk."""
    building, county, persons, no_cool, group = row
    folder = _folder(building)
    versions = GROUP_VERSIONS[group]
    if all((folder / f"series_{v}.parquet").exists() for v in versions):
        return building, "skip", 0.0
    start = time.time()
    work = OUT / "work" / f"b{building}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        epw = work / "weather.epw"
        shutil.copyfile(_epw(building, county), epw)
        windows = _windows()
        own = None
        for version in versions:
            target = folder / f"series_{version}.parquet"
            if target.exists() and own is not None:
                continue
            cols, own = _run_version(
                version,
                folder / f"{version}.xml",
                epw,
                work,
                own,
                persons,
                no_cool,
                windows,
                folder,
            )
            tools.write_parquet(pd.DataFrame(cols), target)
        shutil.rmtree(work, ignore_errors=True)
        return building, "ok", time.time() - start
    except Exception as error:
        (OUT / "errors").mkdir(parents=True, exist_ok=True)
        (OUT / "errors" / f"{building}.txt").write_text(traceback.format_exc())
        shutil.rmtree(work, ignore_errors=True)
        return building, f"error: {error}", time.time() - start


def section_a_inputs(table: pd.DataFrame) -> pd.DataFrame:
    """Home files of every dwelling; the list is written to ``dwellings.csv``."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(table.itertuples(index=False, name=None))
    failed = []
    with Pool(8) as pool:
        for i, (building, status) in enumerate(
            pool.imap_unordered(prepare_inputs, rows)
        ):
            if status != "ok":
                failed.append((building, status))
            if i % 200 == 0:
                logging.info("inputs %d of %d", i, len(rows))
    logging.info("inputs prepared; %d failed", len(failed))
    keep = table[~table["bldg_id"].isin([b for b, _ in failed])]
    keep.to_csv(OUT / "dwellings.csv", index=False)
    return keep


def section_b_simulate(table: pd.DataFrame) -> pd.DataFrame:
    """Simulate every dwelling and version; report the failures."""
    rows = list(table.itertuples(index=False, name=None))
    results = []
    with Pool(config.SCENARIO_WORKERS) as pool:
        for i, result in enumerate(pool.imap_unordered(simulate_dwelling, rows)):
            results.append(result)
            if i % 25 == 0:
                logging.info("dwellings %d of %d", i, len(rows))
    out = pd.DataFrame(results, columns=["bldg_id", "status", "seconds"])
    failures = out[~out["status"].isin(["ok", "skip"])]
    OUT.mkdir(parents=True, exist_ok=True)
    failures.to_csv(TABLES / f"scenario_runs_failures_{STATE}.csv", index=False)
    done = out[out["status"] == "ok"]["seconds"]
    logging.info(
        "dwellings: %d run, %d failed, mean %.0f s per dwelling",
        len(done),
        len(failures),
        done.mean() if len(done) else float("nan"),
    )
    return out


def pilot_sample(table: pd.DataFrame) -> pd.DataFrame:
    """Dwellings of the pilot: both packages and with the runs of the baseline."""
    donors = {int(p.stem) for p in (RESIM / "main").glob("*.parquet")}
    donors &= {int(p.stem) for p in (RESIM / "u4").glob("*.parquet")}
    pool = table[(table["group"] == "both") & table["bldg_id"].isin(donors)]
    return pool.sample(
        config.SCENARIO_PILOT_SIZE, random_state=config.COMBINED_PILOT_SEED
    ).sort_values("bldg_id")


def section_c_checks(sample: pd.DataFrame) -> pd.DataFrame:
    """Compare the useful energy of the baseline and the heat pump with ResStock."""
    from scipy.stats import spearmanr

    rows = []
    for b in sample["bldg_id"]:
        ours = pd.read_parquet(_folder(int(b)) / "series_base.parquet")
        theirs = pd.read_parquet(RESIM / "main" / f"{b}.parquet")
        pkg = RESIM / "u4" / f"{b}.parquet"
        hp = pd.read_parquet(_folder(int(b)) / "series_heat_pump.parquet")
        old_hp = pd.read_parquet(pkg)
        rows.append(
            {
                "bldg_id": int(b),
                "heat_norm_ours": ours["heat_norm"].sum(),
                "heat_norm_resstock": theirs["heat_norm"].sum(),
                "cool_norm_ours": ours["cool_norm"].sum(),
                "cool_norm_resstock": theirs["cool_norm"].sum(),
                "heat_cur_ours": ours["heat_cur"].sum(),
                "heat_cur_resstock": theirs["heat_base"].sum(),
                "hp_e_heat_norm_ours": hp["e_heat_norm"].sum(),
                "hp_e_heat_norm_resstock": old_hp["e_heat_norm4"].sum(),
                "hp_heat_norm_ours": hp["heat_norm"].sum(),
                "hp_heat_norm_resstock": old_hp["heat_norm4"].sum(),
            }
        )
    table = pd.DataFrame(rows)
    checks = []
    for name in (
        "heat_norm",
        "cool_norm",
        "heat_cur",
        "hp_e_heat_norm",
        "hp_heat_norm",
    ):
        a, b = table[f"{name}_ours"], table[f"{name}_resstock"]
        keep = (b > 0) & (a >= 0)
        rho = float(spearmanr(a[keep], b[keep]).statistic) if keep.sum() > 2 else np.nan
        ratio = float((a[keep] / b[keep]).median())
        checks.append(
            {
                "quantity": name,
                "dwellings": int(keep.sum()),
                "rank_correlation": rho,
                "median_ratio": ratio,
                "accepted": bool(
                    rho >= MIN_RANK_CORRELATION
                    and RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]
                ),
            }
        )
    out = pd.DataFrame(checks)
    table.to_csv(TABLES / f"scenario_pilot_dwellings_{STATE}.csv", index=False)
    out.to_csv(TABLES / f"scenario_pilot_checks_{STATE}.csv", index=False)
    logging.info("pilot checks:\n%s", out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    dwellings = dwelling_table()
    logging.info("dwellings by group:\n%s", dwellings["group"].value_counts())
    if config.RUN_SCENARIO_PILOT:
        sample = pilot_sample(dwellings)
        section_a_inputs(sample)
        section_b_simulate(sample)
        section_c_checks(sample)
    if config.RUN_SCENARIO_FULL:
        ready = section_a_inputs(dwellings)
        section_b_simulate(ready)
