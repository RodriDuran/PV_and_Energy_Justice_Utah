"""Pilot of the combined heat pump and envelope: simulate again four versions.

Run from the project root: ``python analysis/34_combined_pilot.py``. It needs the
ResStock tables of the state (``config.DOWNLOAD_RESSTOCK``), OpenStudio and
OpenStudio-HPXML (``config.OPENSTUDIO_DIR``, ``config.OS_HPXML_DIR``) and Internet
for the building models (about 100 KB each).

Section A. A sample of ``config.COMBINED_PILOT_SIZE`` single-family dwellings with
occupants to which both the heat pump package (4) and the envelope package (16) of
ResStock apply. For each one, four home files: the baseline (package 0), the heat
pump (4), the envelope (16) and, once the three are simulated, the combined
(envelope of 16, equipment of 4 with its capacities scaled to the design load of the
improved home: ``utah_ejpi.hpxml_combine``). Writes them in
``data/interim/combined_pilot_<state>``.

Section B (behind ``config.RUN_COMBINED_PILOT``). Simulates the four versions of each
dwelling with OpenStudio-HPXML under the same stochastic occupancy schedules (the
schedules of ResStock are not published, so the energy is compared as a change over the
baseline and not as a level) and writes the annual energy by fuel
(``combined_pilot_energy_<state>.csv`` in ``data/results/tables``).

Section C. Compares the change of the annual energy over the baseline of the heat pump
and of the envelope with the change published by ResStock for the same dwelling, and
gives the combined change against the sum of the two changes.
"""

import logging
import re
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd
import requests

import config
from utah_ejpi import hpxml_combine as hc
from utah_ejpi import resimulation as rs

STATE = config.STATE.lower()
RELEASE = config.RAW / "resstock" / "2025_amy2018_release_1"
OUT = config.INTERIM / f"combined_pilot_{STATE}"
TABLES = config.ROOT / "data" / "results" / "tables"
MODELS = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/"
    "end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/"
    "building_energy_models"
)
VERSIONS = ("base", "heat_pump", "envelope", "combined")
FUELS = (
    "Electricity",
    "Natural Gas",
    "Propane",
    "Fuel Oil",
    "Wood Cord",
    "Wood Pellets",
)
PUBLISHED = {
    "Electricity": "out.electricity.total.energy_consumption..kwh",
    "Natural Gas": "out.natural_gas.total.energy_consumption..kwh",
    "Propane": "out.propane.total.energy_consumption..kwh",
    "Fuel Oil": "out.fuel_oil.total.energy_consumption..kwh",
}
KWH_PER_MBTU = 293.071


def _metadata(upgrade: int, columns: list[str]) -> pd.DataFrame:
    path = (
        RELEASE
        / f"metadata_annual_{STATE}"
        / f"{config.STATE}_upgrade{upgrade}.parquet"
    )
    return pd.read_parquet(path, columns=columns)


def select_sample() -> pd.DataFrame:
    """Single-family dwellings with occupants where packages 4 and 16 both apply."""
    base = _metadata(
        0, ["bldg_id", "in.county", "in.occupants", "in.geometry_building_type_recs"]
    )
    base = base[
        (base["in.geometry_building_type_recs"] == "Single-Family Detached")
        & (base["in.occupants"].astype(str).str.extract(r"(\d+)")[0].astype(float) > 0)
    ]
    ok = None
    for upgrade in (4, 16):
        flag = _metadata(upgrade, ["bldg_id", "applicability"])
        flag = flag[flag["applicability"].astype(bool)]["bldg_id"]
        ok = set(flag) if ok is None else ok & set(flag)
    base = base[base["bldg_id"].isin(ok)]
    return base.sample(
        n=min(config.COMBINED_PILOT_SIZE, len(base)),
        random_state=config.COMBINED_PILOT_SEED,
    ).sort_values("bldg_id")


def _download(upgrade: int, building: int) -> tuple[str, str]:
    url = f"{MODELS}/upgrade={upgrade}/bldg{building:07d}-up{upgrade:02d}.zip"
    reply = requests.get(url, timeout=120)
    reply.raise_for_status()
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
        return archive.read("home.xml").decode("utf-8"), archive.read("in.idf").decode(
            "utf-8", errors="replace"
        )


def _weather(idf_text: str, county: str) -> str:
    """Weather file (EPW text) of the county, located as the model of the dwelling."""
    place = re.search(
        r"Site:Location,\s*([^,]*),[^\n]*\n\s*([-\d.]+),[^\n]*\n\s*([-\d.]+),"
        r"[^\n]*\n\s*([-\d.]+),[^\n]*\n\s*([-\d.]+),",
        idf_text,
    )
    table = pd.read_csv(RELEASE / f"weather_{STATE}" / f"{county}_2018.csv")
    return rs.build_weather_epw(
        table,
        place.group(1),
        float(place.group(2)),
        float(place.group(3)),
        float(place.group(4)),
        float(place.group(5)),
        state_code=config.STATE,
    )


def section_a_inputs() -> pd.DataFrame:
    """Write the four home files and the weather file of every dwelling."""
    sample = select_sample()
    OUT.mkdir(parents=True, exist_ok=True)
    for row in sample.itertuples():
        folder = OUT / f"bldg{row.bldg_id:07d}"
        if (folder / "combined.xml").exists():
            continue
        folder.mkdir(exist_ok=True)
        xml, idf = {}, {}
        for name, upgrade in (("base", 0), ("heat_pump", 4), ("envelope", 16)):
            xml[name], idf[name] = _download(upgrade, row.bldg_id)
        epw = folder / "weather.epw"
        epw.write_text(_weather(idf["base"], row._2), encoding="utf-8", newline="\n")
        for name, text in xml.items():
            (folder / f"{name}.xml").write_text(
                hc.prepare_for_simulation(text, epw.as_posix()), encoding="utf-8"
            )
    logging.info("pilot inputs written for %d dwellings", len(sample))
    return sample


def _simulate(task: tuple[int, str]) -> tuple[int, str, int]:
    building, name = task
    folder = OUT / f"bldg{building:07d}"
    out = folder / f"out_{name}"
    if (out / "run" / "results_annual.csv").exists():
        return building, name, 0
    exe = config.OPENSTUDIO_DIR / "bin" / "openstudio.exe"
    script = config.OS_HPXML_DIR / "workflow" / "run_simulation.rb"
    done = subprocess.run(
        [
            str(exe),
            str(script),
            "-x",
            str(folder / f"{name}.xml"),
            "-o",
            str(out),
            "--add-stochastic-schedules",
            "-s",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return building, name, done.returncode


def _annual(path) -> dict[str, float]:
    table = pd.read_csv(path, header=None, names=["name", "value"]).dropna()
    out = {}
    for fuel in FUELS:
        hit = table[table["name"] == f"Fuel Use: {fuel}: Total (MBtu)"]
        out[fuel] = float(hit["value"].iloc[0]) * KWH_PER_MBTU if len(hit) else 0.0
    return out


def _design_load(building: int, name: str, root=OUT) -> float:
    """Design heating load (Btu/h) of one simulated version of a dwelling."""
    path = root / f"bldg{building:07d}" / f"out_{name}" / "run" / "results_annual.csv"
    table = pd.read_csv(path, header=None, names=["name", "value"]).dropna()
    hit = table[table["name"] == "HVAC Design Load: Heating: Total (Btu/h)"]
    return float(hit["value"].iloc[0])


def _write_combined(building: int, folder_root=OUT) -> float:
    """Write the combined home; the equipment keeps the sizing rule of ResStock.

    The capacity of the heat pump in ResStock is in proportion to the design heating
    load of the home (capacity of 1.37 times the load in the dwelling studied), so the
    capacities of the package are multiplied by the design load of the home with the
    envelope over that of the home with the heat pump alone.
    """
    folder = folder_root / f"bldg{building:07d}"
    scale = _design_load(building, "envelope", folder_root) / _design_load(
        building, "heat_pump", folder_root
    )
    text = hc.combine_envelope_and_equipment(
        (folder / "envelope.xml").read_text(encoding="utf-8"),
        (folder / "heat_pump.xml").read_text(encoding="utf-8"),
        capacity_scale=scale,
    )
    (folder / "combined.xml").write_text(text, encoding="utf-8")
    return scale


def section_b_simulate(sample: pd.DataFrame) -> pd.DataFrame:
    """Simulate the four versions and collect the annual energy by fuel."""
    buildings = [int(b) for b in sample["bldg_id"]]
    tasks = [(b, v) for b in buildings for v in VERSIONS[:3]]
    with Pool(config.COMBINED_WORKERS) as pool:
        for building, name, code in pool.imap_unordered(_simulate, tasks):
            logging.info("bldg %s %s exit %s", building, name, code)
        scales = {b: _write_combined(b) for b in buildings}
        tasks_combined = [(b, "combined") for b in buildings]
        for building, name, code in pool.imap_unordered(_simulate, tasks_combined):
            logging.info("bldg %s %s exit %s", building, name, code)
    logging.info(
        "capacity scale of the combined equipment: mean %.2f, range %.2f to %.2f",
        np.mean(list(scales.values())),
        min(scales.values()),
        max(scales.values()),
    )
    rows = []
    for building in buildings:
        for name in VERSIONS:
            path = (
                OUT
                / f"bldg{building:07d}"
                / f"out_{name}"
                / "run"
                / "results_annual.csv"
            )
            if path.exists():
                rows.append({"bldg_id": building, "version": name, **_annual(path)})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"combined_pilot_energy_{STATE}.csv", index=False)
    return table


def section_c_compare(table: pd.DataFrame) -> pd.DataFrame:
    """Change over the baseline: this simulation against the one published."""
    table = table.copy()
    table["total"] = table[list(FUELS)].sum(axis=1)
    wide = table.pivot(index="bldg_id", columns="version", values="total")
    out = pd.DataFrame(
        {
            "heat_pump": wide["heat_pump"] / wide["base"] - 1,
            "envelope": wide["envelope"] / wide["base"] - 1,
            "combined": wide["combined"] / wide["base"] - 1,
        }
    )
    out["sum_of_changes"] = out["heat_pump"] + out["envelope"]
    published = {}
    for name, upgrade in (("base", 0), ("heat_pump", 4), ("envelope", 16)):
        frame = _metadata(upgrade, ["bldg_id", *PUBLISHED.values()]).set_index(
            "bldg_id"
        )
        published[name] = frame.sum(axis=1)
    out["published_heat_pump"] = (
        published["heat_pump"] / published["base"] - 1
    ).reindex(out.index)
    out["published_envelope"] = (published["envelope"] / published["base"] - 1).reindex(
        out.index
    )
    out.to_csv(TABLES / f"combined_pilot_comparison_{STATE}.csv")
    logging.info("change over the baseline, mean:\n%s", out.mean().round(3).to_string())
    logging.info(
        "rank correlation with the published change: heat pump %.2f, envelope %.2f",
        out["heat_pump"].corr(out["published_heat_pump"], method="spearman"),
        out["envelope"].corr(out["published_envelope"], method="spearman"),
    )
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pilot = section_a_inputs()
    if config.RUN_COMBINED_PILOT:
        energy = section_b_simulate(pilot)
        section_c_compare(energy)
