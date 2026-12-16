"""Sensitivity of the load and the relief to the inputs that are not verified.

Run from the project root with ``config.RUN_INPUT_SENSITIVITY = True``:

``python analysis/56_input_sensitivity.py --queue all --workdir <folder>``
    Builds an isolated copy of the project in ``<folder>`` (analysis scripts, reference
    tables, processed tables and a copy of the tables of results; the raw data and the
    large folders of ``data/interim`` are linked, not copied) and runs the runs of the
    queue one after the other, each one in its own process (the runs use many
    processes and a lot of memory, so two queues must not run at the same time). The
    results of the project are never written. A run that is done is skipped, so the
    queue can be started again. About 14 to 16 hours in all.
``python analysis/56_input_sensitivity.py --compare <folder>``
    Compares every run with the central tables of the project and writes
    ``input_sensitivity_<state>.csv`` and ``input_sensitivity_labels_<state>.csv`` in
    ``data/results/tables``.

Inputs changed one at a time (reading of the sources in ``docs/metodo.md``): the 2018
tariff of Rocky Mountain Power (all its charges in dollars, plus or minus 10 percent),
the state sales tax on energy (plus or minus one point), the formula of the HEAT
payment (its amounts, plus or minus 30 percent), the electric credit of low income
households (10.60 and 12.60 dollars a month instead of 12.20), the seasonal efficiency
of the air conditioner (plus or minus 10 percent) and the rebate of the gas company for
sealing ducts (100 and 450 dollars instead of 275, the two ends of its rule). Two joint
runs put every input at the end that lowers the burden and at the end that raises it.

Each run repeats the chain that the input touches: bills (``12_energy_cost.py``),
aid (``24_aid_scenarios.py``), load (``19_energy_load.py``), savings of the measures
(``44_scenario_savings.py``) and relief (``46_scenario_relief.py``); the rebate of the
ducts repeats the entry cost, balance and labels (``28``, ``29`` and ``32``). The
scenarios with panels are left out because the savings of the panels
(``45_scenario_pv.py``, about 5 hours) are not repeated. The first run, ``baseline``,
changes nothing: it must give the central tables, which checks the copy.

For each run the table gives, by quantity (load of the baseline year and relief of each
scenario, variant and year), the median and the largest absolute change of the tract
value, the median signed change, the rank correlation with the central value and the
share of the fifth of the tracts with the highest value that stays in that fifth.
"""

import argparse
import importlib
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utah_ejpi import energy_cost as ec
from utah_ejpi.sensitivity import change_summary

STATE = config.STATE.lower()
BILLS = ("costs", "aid", "load", "savings_2018", "relief_2018")
RUNS = {
    "baseline": {"stages": BILLS},
    "tariff_low": {"tariff": 0.9, "stages": BILLS},
    "tariff_high": {"tariff": 1.1, "stages": BILLS},
    "joint_low_burden": {
        "tariff": 0.9,
        "tax": -0.01,
        "heat": 1.3,
        "seer": 1.1,
        "aid": "observed_leaflet",
        "stages": ("costs", "aid", "load", "savings_all", "relief_all"),
    },
    "joint_high_burden": {
        "tariff": 1.1,
        "tax": 0.01,
        "heat": 0.7,
        "seer": 0.9,
        "aid": "observed_plan",
        "stages": ("costs", "aid", "load", "savings_all", "relief_all"),
    },
    "tax_low": {"tax": -0.01, "stages": BILLS},
    "tax_high": {"tax": 0.01, "stages": BILLS},
    "heat_low": {"heat": 0.7, "stages": ("aid", "load")},
    "heat_high": {"heat": 1.3, "stages": ("aid", "load")},
    "credit_low": {"aid": "observed_plan", "stages": ("load",)},
    "credit_high": {"aid": "observed_leaflet", "stages": ("load",)},
    "seer_low": {"seer": 0.9, "stages": ("savings_all", "relief_all")},
    "seer_high": {"seer": 1.1, "stages": ("savings_all", "relief_all")},
    "strict": {"rent": "strict", "stages": ("aid", "load")},
    "prices_2026": {"prices": True, "stages": (*BILLS, "labels")},
    "prices_2026_labels": {
        "prices": True,
        "only_2018": True,
        "stages": ("labels",),
    },
    "duct_central": {"duct": 275.0, "stages": ("labels",)},
    "duct_low": {"duct": 100.0, "stages": ("labels",)},
    "duct_high": {"duct": 450.0, "stages": ("labels",)},
}
# One queue, in this order: a run that does not repeat the bills reads the files that
# the runs before it left in the copy, so the runs that leave the bills alone come first
# (after the baseline: rebate of the ducts, efficiency of the air conditioner, electric
# credit, HEAT formula) and the runs that change the bills come last.
QUEUES = {
    "all": (
        "baseline",
        "duct_low",
        "duct_high",
        "seer_low",
        "seer_high",
        "credit_low",
        "credit_high",
        "heat_low",
        "heat_high",
        "joint_low_burden",
        "joint_high_burden",
        "tariff_low",
        "tariff_high",
        "tax_low",
        "tax_high",
    ),
    "ducts": ("duct_central", "duct_low", "duct_high"),
    "rest": (
        "baseline",
        "tariff_low",
        "tariff_high",
        "tax_low",
        "tax_high",
        "joint_low_burden",
        "joint_high_burden",
    ),
    "close": ("baseline", "strict", "prices_2026"),
}
REFERENCE_FILES = ("tariff_components.csv", "tax_components.csv", "aid_programs.csv")
OUTPUTS = {
    "load": ("data/processed", f"tract_load_{STATE}.csv"),
    "relief": ("data/results/tables", f"scenario_relief_{STATE}.csv"),
    "labels": ("data/results/tables", f"tract_labels_{STATE}_current.csv"),
}
NO_PANELS = ("envelope", "heat_pump", "dual_fuel", "combined")


def _link(link: Path, target: Path) -> None:
    """Create a directory junction (no administrator rights needed on Windows)."""
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


def build_copy(work: Path) -> None:
    """Copy what the chain writes and link what it only reads."""
    root = config.ROOT
    if (work / "ready").exists():
        return
    shutil.copytree(
        root / "analysis",
        work / "analysis",
        ignore=shutil.ignore_patterns("__pycache__"),
        dirs_exist_ok=True,
    )
    shutil.copytree(root / "data" / "reference", work / "data" / "reference")
    shutil.copytree(root / "data" / "reference", work / "data" / "reference_pristine")
    shutil.copytree(root / "data" / "processed", work / "data" / "processed")
    shutil.copytree(
        root / "data" / "results" / "tables", work / "data" / "results" / "tables"
    )
    interim = work / "data" / "interim"
    interim.mkdir(parents=True)
    for item in (root / "data" / "interim").iterdir():
        if item.is_dir():
            _link(interim / item.name, item)
        else:
            shutil.copy2(item, interim / item.name)
    _link(work / "data" / "raw", root / "data" / "raw")
    (work / "ready").write_text("ok")


def _overlaps_2018(table: pd.DataFrame) -> pd.Series:
    start, end = table["valid_from"].astype(str), table["valid_to"].astype(str)
    return (start <= "2018-12-31") & (table["valid_to"].isna() | (end >= "2018-01-01"))


def apply_inputs(work: Path, spec: dict) -> None:
    """Restore the reference tables and change the inputs of the run."""
    ref = work / "data" / "reference" / STATE
    pristine = work / "data" / "reference_pristine" / STATE
    for name in REFERENCE_FILES:
        shutil.copy2(pristine / name, ref / name)
    if "tariff" in spec:
        table = pd.read_csv(ref / "tariff_components.csv")
        rows = (
            (table["tariff_id"] == "rmp_sch1")
            & table["unit"].isin(["usd_per_kwh", "usd_per_month"])
            & _overlaps_2018(table)
        )
        table.loc[rows, "value"] *= spec["tariff"]
        table.to_csv(ref / "tariff_components.csv", index=False)
    if "tax" in spec:
        table = pd.read_csv(ref / "tax_components.csv")
        rows = (table["component_id"] == "state_sales_tax") & _overlaps_2018(table)
        table.loc[rows, "value"] = (table.loc[rows, "value"] + spec["tax"]).clip(
            lower=0
        )
        table.to_csv(ref / "tax_components.csv", index=False)
    if "heat" in spec:
        table = pd.read_csv(ref / "aid_programs.csv")
        rows = table["program_id"] == "heat_2018"
        columns = [
            "base_usd",
            "poverty_usd_per_point",
            "burden_usd_per_point",
            "target_group_usd",
            "propane_oil_usd",
        ]
        table.loc[rows, columns] *= spec["heat"]
        table.to_csv(ref / "aid_programs.csv", index=False)


def _mod(name: str):
    return importlib.import_module(name)


def _run_stage(stage: str, spec: dict) -> None:
    if stage == "costs":
        _mod("12_energy_cost").section_a_costs()
        _mod("12_energy_cost").section_f_scenario_bills(False)
    elif stage == "aid":
        m = _mod("24_aid_scenarios")
        m.section_b_aid(m.section_a_group_probability())
    elif stage == "load":
        _mod("19_energy_load").section_a_load()
    elif stage.startswith("savings"):
        years = (2018,) if stage.endswith("2018") else (2018, config.EXPECTED_YEAR)
        _mod("44_scenario_savings").section_a_savings(
            config.SCENARIO_SAVINGS_BUILDINGS, years=years
        )
    elif stage.startswith("relief"):
        years = (2018,) if stage.endswith("2018") else (2018, config.EXPECTED_YEAR)
        _mod("46_scenario_relief").section_a_relief(years)
    elif stage == "labels":
        from utah_ejpi import investment_cost as ic

        reader = ic.read_package_table

        def patched(name: str):
            table = reader(name)
            if name == "utility_rebates" and "duct" in spec:
                rows = (
                    (table["measure"] == "duct_sealing")
                    & (table["year"] == 2018)
                    & (table["provider"] == "gas_company")
                )
                table = table.copy()
                table.loc[rows, "flat_usd"] = spec["duct"]
            return table

        ic.read_package_table = patched
        config.SAVING_VARIANT = "current"
        _mod("29_entry_balance")._rebate_group_shares.cache_clear()
        _mod("28_entry_cost").section_a_gross_and_net()
        _mod("29_entry_balance").section_ab_balance()
        labels = _mod("32_tract_labels")
        if spec.get("only_2018"):
            labels.HP_YEARS = ((2018, False),)
            labels.PV_YEARS = ()
        labels.section_a_labels()
    else:
        raise ValueError(f"unknown stage {stage!r}")


def use_prices_of(date: str) -> None:
    """Bill the baseline year with the tariffs, taxes and prices in force on a date.

    The consumption, the solar generation and the service territories stay those of
    the baseline year; the tracts whose tariff of the baseline year does not exist on
    ``date`` take the assignment of the current period. Only for the run in the copy.
    """
    costs = _mod("12_energy_cost")
    base = costs.BASELINE_ASSIGNMENT
    name = f"{base}_prices"
    baseline = ec.read_assignment_table(
        config.INTERIM / f"tract_assignment_{base}_{STATE}.csv"
    )
    current = ec.read_assignment_table(
        config.INTERIM
        / f"tract_assignment_{costs.MODES['current']['assignment']}_{STATE}.csv"
    )
    table = ec.assignment_in_force(baseline, current, costs._tariffs(), date)
    table.to_csv(config.INTERIM / f"tract_assignment_{name}_{STATE}.csv", index=False)
    costs.MODES["validation"] = {
        **costs.MODES["validation"],
        "year": None,
        "tariff_date": date,
        "assignment": name,
    }
    logging.info(
        "prices of %s: %d tract and energy type pairs take the current assignment",
        date,
        table.attrs["replaced"],
    )


def worker(run: str, out: Path) -> None:
    """Run one run inside the isolated copy and save its tables."""
    spec = RUNS[run]
    work = config.ROOT
    apply_inputs(work, spec)
    if spec.get("prices"):
        use_prices_of(config.TARIFF_DATE)
    if "rent" in spec:
        config.HEAT_RENT_DEFINITION = spec["rent"]
    if "seer" in spec:
        config.AC_SEER = {y: v * spec["seer"] for y, v in config.AC_SEER.items()}
    if "aid" in spec:
        config.LOAD_AID_SCENARIO = spec["aid"]
    folder = out / run
    folder.mkdir(parents=True, exist_ok=True)
    minutes = {}
    for stage in spec["stages"]:
        start = time.time()
        _run_stage(stage, spec)
        minutes[stage] = round((time.time() - start) / 60, 1)
        logging.info("%s %s done in %.1f min", run, stage, minutes[stage])
    for key, (where, name) in OUTPUTS.items():
        source = work / where / name
        wanted = (
            key == "load"
            and "load" in spec["stages"]
            or key == "relief"
            and any(s.startswith("relief") for s in spec["stages"])
            or key == "labels"
            and "labels" in spec["stages"]
        )
        if wanted and source.exists():
            shutil.copy2(source, folder / name)
    (folder / "done.json").write_text(json.dumps({"minutes": minutes}))


def queue(name: str, work: Path) -> None:
    """Run the runs of a queue one after the other, each in its own process."""
    work.mkdir(parents=True, exist_ok=True)
    build_copy(work)
    out = work / "out"
    script = work / "analysis" / Path(__file__).name
    for run in QUEUES[name]:
        if (out / run / "done.json").exists():
            logging.info("skip %s (done)", run)
            continue
        start = time.time()
        result = subprocess.run(
            [sys.executable, str(script), "--worker", run, "--out", str(out)],
            cwd=work,
            check=False,
        )
        logging.info(
            "%s finished with code %d in %.1f min",
            run,
            result.returncode,
            (time.time() - start) / 60,
        )
        if result.returncode != 0 and run == "baseline":
            raise SystemExit("the baseline run failed: the copy is not valid")


def _compare_tables(
    reference: pd.DataFrame, other: pd.DataFrame, value: str, keys: list[str]
) -> list[dict]:
    rows = []
    for key, part in other.groupby(keys) if keys else [((), other)]:
        key = key if isinstance(key, tuple) else (key,)
        mask = np.ones(len(reference), bool)
        for column, item in zip(keys, key, strict=True):
            mask &= (reference[column] == item).to_numpy()
        base = reference[mask].set_index("GEOID")[value]
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                **change_summary(base, part.set_index("GEOID")[value]),
            }
        )
    return rows


def compare(work_dirs: list[Path]) -> None:
    """Compare every run with the central tables of the project."""
    tables = config.ROOT / "data" / "results" / "tables"
    load = pd.read_csv(
        config.ROOT / "data" / "processed" / f"tract_load_{STATE}.csv",
        dtype={"GEOID": str},
    )
    relief = pd.read_csv(tables / f"scenario_relief_{STATE}.csv", dtype={"GEOID": str})
    relief = relief[relief["scenario"].isin(NO_PANELS)]
    labels = pd.read_csv(
        tables / f"tract_labels_{STATE}_current.csv", dtype={"GEOID": str}
    )
    labels = labels[
        (labels["measure"] == "balance")
        & (labels["cost_level"] == "central")
        & (labels["technology"] == "envelope")
    ]
    result, label_rows = [], []
    for work in work_dirs:
        for folder in sorted((work / "out").glob("*")):
            if not (folder / "done.json").exists():
                continue
            run = folder.name
            path = folder / f"tract_load_{STATE}.csv"
            if path.exists():
                other = pd.read_csv(path, dtype={"GEOID": str})
                for row in _compare_tables(load, other, "load_value", []):
                    result.append({"run": run, "quantity": "load", **row})
            path = folder / f"scenario_relief_{STATE}.csv"
            if path.exists():
                other = pd.read_csv(path, dtype={"GEOID": str})
                other = other[other["scenario"].isin(NO_PANELS)]
                keys = ["scenario", "variant", "year"]
                for row in _compare_tables(relief, other, "relief", keys):
                    result.append({"run": run, "quantity": "relief", **row})
            path = folder / f"tract_labels_{STATE}_current.csv"
            if path.exists():
                other = pd.read_csv(path, dtype={"GEOID": str})
                other = other[
                    (other["measure"] == "balance")
                    & (other["cost_level"] == "central")
                    & (other["technology"] == "envelope")
                ]
                keys = ["year", "case"]
                for (year, case), part in other.groupby(keys):
                    base = labels[(labels["year"] == year) & (labels["case"] == case)]
                    joined = base[["GEOID", "label"]].merge(
                        part[["GEOID", "label"]], on="GEOID", suffixes=("_central", "")
                    )
                    changed = joined["label"] != joined["label_central"]
                    label_rows.append(
                        {
                            "run": run,
                            "year": year,
                            "case": case,
                            "tracts": len(joined),
                            "tracts_that_change_label": int(changed.sum()),
                            "benefit_central": int(
                                (joined["label_central"] == "benefit").sum()
                            ),
                            "benefit_run": int((joined["label"] == "benefit").sum()),
                        }
                    )
    pd.DataFrame(result).to_csv(tables / f"input_sensitivity_{STATE}.csv", index=False)
    pd.DataFrame(label_rows).to_csv(
        tables / f"input_sensitivity_labels_{STATE}.csv", index=False
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    np.seterr(all="ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", choices=sorted(QUEUES))
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--worker", choices=sorted(RUNS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.out)
    elif args.compare:
        compare(args.compare)
    elif args.queue:
        if not config.RUN_INPUT_SENSITIVITY:
            raise SystemExit("set config.RUN_INPUT_SENSITIVITY = True to run this")
        queue(args.queue, args.workdir)
    else:
        parser.error("give --queue, --compare or --worker")
