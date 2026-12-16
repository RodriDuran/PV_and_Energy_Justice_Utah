"""Station records of snow for the pixels of the photovoltaic chain.

Run from the project root: ``python analysis/23_snow_stations.py``. It needs the pixel
list of the chain (``config.PV_SITES``) and the daily station records of NOAA (see
``config.DOWNLOAD_GHCND``).

Section A. Stations of the state with snowfall and snow depth reported on at least
``config.SNOW_MIN_COMPLETENESS`` of the days of the snow months (January to April and
October to December) of every year of ``config.PV_YEARS``.

Section B. Station of each pixel: the one with the smallest distance in kilometers plus
the elevation difference in meters over ``config.SNOW_ELEVATION_PENALTY``. Writes the
pixel list with its station, ``data/interim/pv_sites_snow_<state>.csv``, in the format
of the chain (column ``ghcnd_station``), and
``data/interim/pv_site_station_<state>.csv`` with the distance and the elevation
difference.

Section C. Validation leaving each station out: it is predicted with the station that
the rule gives for it among the others. For the snow months of ``config.PV_YEARS``: the
ratio of the total snowfall, the correlation of the daily snow depth and the number of
days with snow on the ground. Writes
``data/results/tables/snow_station_validation_<state>.csv``.

The stations measure snow at one point, usually in a valley or a town, so a pixel in the
mountains takes a station that snows less; the elevation difference is reported. Valid
for Utah with the state as argument of the paths and files.
"""

import logging
import urllib.request

import numpy as np
import pandas as pd

import config

STATE = config.STATE.lower()
SNOW_MONTHS = [1, 2, 3, 4, 10, 11, 12]
URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
ACCESS = (
    "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/"
)


def download() -> None:
    """Download the inventory, the station list and the record of every candidate."""
    config.GHCND.mkdir(parents=True, exist_ok=True)
    (config.GHCND / "access").mkdir(exist_ok=True)
    for name in ("ghcnd-inventory.txt", "ghcnd-stations.txt"):
        urllib.request.urlretrieve(URL + name, config.GHCND / name)
    for station in _candidates():
        target = config.GHCND / "access" / f"{station}.csv"
        if not target.exists() or target.stat().st_size == 0:
            urllib.request.urlretrieve(ACCESS + f"{station}.csv", target)


def _stations() -> pd.DataFrame:
    return pd.read_fwf(
        config.GHCND / "ghcnd-stations.txt",
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (38, 40), (41, 71)],
        names=["id", "lat", "lon", "elev", "state", "name"],
        header=None,
    )


def _candidates() -> list[str]:
    inventory = pd.read_fwf(
        config.GHCND / "ghcnd-inventory.txt",
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)],
        names=["id", "lat", "lon", "element", "first", "last"],
        header=None,
    )
    stations = _stations()
    ours = stations[stations["state"] == config.STATE]["id"]
    years = config.PV_YEARS
    ok = inventory[
        inventory["id"].isin(ours)
        & inventory["element"].isin(["SNOW", "SNWD"])
        & (inventory["first"] <= min(years))
        & (inventory["last"] >= max(years))
    ]
    both = ok.groupby("id")["element"].nunique()
    return sorted(both[both == 2].index)


def _record(station: str) -> pd.DataFrame | None:
    path = config.GHCND / "access" / f"{station}.csv"
    try:
        d = pd.read_csv(path, usecols=["DATE", "SNOW", "SNWD"], parse_dates=["DATE"])
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    return d[d["DATE"].dt.year.isin(config.PV_YEARS)]


def section_a_stations() -> pd.DataFrame:
    """Stations with complete snow months in every year."""
    stations = _stations().set_index("id")
    rows = []
    for station in _candidates():
        d = _record(station)
        if d is None:
            rows.append({"id": station, "readable": False, "complete": False})
            continue
        d = d[d["DATE"].dt.month.isin(SNOW_MONTHS)]
        worst = 1.0
        for year, g in d.groupby(d["DATE"].dt.year):
            expected = sum(
                (pd.Period(f"{year}-{m:02d}").days_in_month) for m in SNOW_MONTHS
            )
            share = min(g["SNOW"].count(), g["SNWD"].count()) / expected
            worst = min(worst, share)
        full = d["DATE"].dt.year.nunique() == len(config.PV_YEARS) and worst >= (
            config.SNOW_MIN_COMPLETENESS
        )
        rows.append(
            {
                "id": station,
                "readable": True,
                "complete": bool(full),
                "worst_year_completeness": worst,
                "lat": stations.loc[station, "lat"],
                "lon": stations.loc[station, "lon"],
                "elev": stations.loc[station, "elev"],
                "name": stations.loc[station, "name"],
            }
        )
    table = pd.DataFrame(rows)
    good = table[table["complete"]]
    logging.info(
        "candidate stations %d, unreadable %d, complete in every year %d "
        "(elevation %.0f to %.0f m, median %.0f)",
        len(table),
        int((~table["readable"]).sum()),
        len(good),
        good["elev"].min(),
        good["elev"].max(),
        good["elev"].median(),
    )
    return good.reset_index(drop=True)


def _score(lat, lon, elev, stations: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance in km (flat approximation) and the combined score to every station."""
    dy = (stations["lat"].to_numpy() - lat) * 111.0
    dx = (stations["lon"].to_numpy() - lon) * 111.0 * np.cos(np.radians(lat))
    distance = np.hypot(dx, dy)
    gap = np.abs(stations["elev"].to_numpy() - elev)
    return distance, distance + gap / config.SNOW_ELEVATION_PENALTY


def section_b_assignment(stations: pd.DataFrame) -> pd.DataFrame:
    """Assign a station to every pixel and write the pixel list with it."""
    sites = pd.read_csv(config.PV_SITES)
    rows = []
    for _, s in sites.iterrows():
        distance, score = _score(s["lat"], s["lon"], s["elevation_m"], stations)
        i = int(np.argmin(score))
        rows.append(
            {
                "site_id": s["site_id"],
                "station": stations.loc[i, "id"],
                "distance_km": float(distance[i]),
                "elevation_difference_m": float(
                    stations.loc[i, "elev"] - s["elevation_m"]
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(config.INTERIM / f"pv_site_station_{STATE}.csv", index=False)
    sites["ghcnd_station"] = out["station"].to_numpy()
    sites.to_csv(config.INTERIM / f"pv_sites_snow_{STATE}.csv", index=False)
    logging.info(
        "pixels %d, stations used %d; distance km median %.1f p90 %.1f max %.1f; "
        "station minus pixel elevation m median %.0f p10 %.0f p90 %.0f",
        len(out),
        out["station"].nunique(),
        out["distance_km"].median(),
        out["distance_km"].quantile(0.9),
        out["distance_km"].max(),
        out["elevation_difference_m"].median(),
        out["elevation_difference_m"].quantile(0.1),
        out["elevation_difference_m"].quantile(0.9),
    )
    return out


def section_c_validation(stations: pd.DataFrame) -> pd.DataFrame:
    """Predict each station with the station that the rule gives among the others."""
    records = {}
    for station in stations["id"]:
        d = _record(station)
        d = d[d["DATE"].dt.month.isin(SNOW_MONTHS)].set_index("DATE")
        records[station] = d
    rows = []
    for i, s in stations.iterrows():
        others = stations.drop(index=i).reset_index(drop=True)
        distance, score = _score(s["lat"], s["lon"], s["elev"], others)
        j = int(np.argmin(score))
        a, b = records[s["id"]], records[others.loc[j, "id"]]
        both = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
        snow_a, snow_b = both["SNOW_a"].sum(), both["SNOW_b"].sum()
        depth = both[["SNWD_a", "SNWD_b"]].dropna()
        days_a = (depth["SNWD_a"] > 0).sum()
        days_b = (depth["SNWD_b"] > 0).sum()
        rows.append(
            {
                "station": s["id"],
                "elevation": s["elev"],
                "predictor": others.loc[j, "id"],
                "distance_km": float(distance[j]),
                "elevation_difference_m": float(others.loc[j, "elev"] - s["elev"]),
                "snowfall_ratio": snow_b / snow_a if snow_a > 0 else np.nan,
                "depth_correlation": float(depth["SNWD_a"].corr(depth["SNWD_b"])),
                "snow_days_ratio": days_b / days_a if days_a > 0 else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    tables = config.ROOT / "data" / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / f"snow_station_validation_{STATE}.csv", index=False)
    low = table["elevation"] < 1700
    for name, part in (
        ("all", table),
        ("below 1700 m", table[low]),
        ("above", table[~low]),
    ):
        logging.info(
            "leave one out, %s (%d): snowfall ratio median %.2f p10 %.2f p90 %.2f; "
            "depth correlation median %.2f; snow days ratio median %.2f",
            name,
            len(part),
            part["snowfall_ratio"].median(),
            part["snowfall_ratio"].quantile(0.1),
            part["snowfall_ratio"].quantile(0.9),
            part["depth_correlation"].median(),
            part["snow_days_ratio"].median(),
        )
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if config.DOWNLOAD_GHCND:
        download()
    good = section_a_stations()
    section_b_assignment(good)
    section_c_validation(good)
