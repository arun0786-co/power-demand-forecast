"""Daily all-India electricity demand and the weather in each grid region.

Demand: Grid-India (formerly POSOCO) daily power supply position reports, compiled into one
table by Robbie Andrew (https://robbieandrew.github.io/india/). Energy met is the day's
consumption served, in million units (MU, GWh); maximum demand is the day's peak, in MW.

Weather: Open-Meteo's historical archive (ERA5 reanalysis), daily, for cities in each
region. A region's temperature is the mean over its cities, and the national temperature is
the regions' average weighted by their share of energy.
"""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
POSOCO_URL = "https://robbieandrew.github.io/india/data/POSOCO_data.csv"
START, END = "2013-04-01", "2026-11-11"  # the file grows daily; the analysis stops here

CITIES = {
    "NR": {"Delhi": (28.61, 77.21), "Lucknow": (26.85, 80.95), "Jaipur": (26.91, 75.79)},
    "WR": {"Mumbai": (19.08, 72.88), "Ahmedabad": (23.02, 72.57), "Nagpur": (21.15, 79.09)},
    "SR": {"Chennai": (13.08, 80.27), "Bengaluru": (12.97, 77.59), "Hyderabad": (17.39, 78.49)},
    "ER": {"Kolkata": (22.57, 88.36), "Patna": (25.59, 85.14)},
    "NER": {"Guwahati": (26.14, 91.74)},
}
WEATHER = ("temperature_2m_max", "temperature_2m_mean", "precipitation_sum")


def _curl(url: str, path: Path, tries: int = 6) -> None:
    """Download with curl. Open-Meteo's free tier limits requests per minute and answers 429
    when it is exceeded; wait and try again rather than hammering it."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        r = subprocess.run(["curl", "-sSL", "--max-time", "180", "-o", str(path), "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout == "200":
            return
        path.unlink(missing_ok=True)
        if r.stdout != "429" or attempt == tries - 1:
            raise RuntimeError(f"download failed ({r.stdout or r.stderr.strip()}): {url}")
        time.sleep(30 * (attempt + 1))


def fetch(log=print) -> dict:
    """Download whatever is missing. Returns the demand file's hash for the record."""
    demand = DATA / "POSOCO_data.csv"
    if not demand.exists():
        _curl(POSOCO_URL, demand)
        log(f"downloaded {demand.name}")
    for region, cities in CITIES.items():
        for city, (lat, lon) in cities.items():
            f = DATA / "weather" / f"{city}.json"
            if not f.exists():
                _curl("https://archive-api.open-meteo.com/v1/archive?"
                      f"latitude={lat}&longitude={lon}&start_date={START}&end_date={END}"
                      f"&daily={','.join(WEATHER)}&timezone=Asia%2FKolkata", f)
                log(f"downloaded weather for {city}")
                time.sleep(10)  # stay well inside the free tier's per-minute limit
    return {"POSOCO_data.csv": hashlib.sha256(demand.read_bytes()).hexdigest()}


def demand() -> pd.DataFrame:
    raw = pd.read_csv(DATA / "POSOCO_data.csv")
    raw.index = pd.to_datetime(raw["yyyymmdd"].astype(int).astype(str), format="%Y%m%d")
    raw = raw.sort_index()
    out = pd.DataFrame({
        "energy": raw["India: EnergyMet"],
        "peak": raw["India: MaximumDemand"],
        **{f"energy_{r}": raw[f"{r}: EnergyMet"] for r in CITIES},
    })
    out = out.loc[START:END]
    # one row per calendar day; the compiler's missing days become NaN
    return out.reindex(pd.date_range(START, END, freq="D"))


def weather(shares: dict[str, float]) -> pd.DataFrame:
    regions = {}
    for region, cities in CITIES.items():
        frames = []
        for city in cities:
            d = json.loads((DATA / "weather" / f"{city}.json").read_text())["daily"]
            frames.append(pd.DataFrame({k: d[k] for k in WEATHER}, index=pd.to_datetime(d["time"])))
        regions[region] = sum(frames) / len(frames)
    out = sum(shares[r] * regions[r] for r in regions)
    out.columns = ["tmax", "tmean", "rain"]
    return out.reindex(pd.date_range(START, END, freq="D"))


def load() -> pd.DataFrame:
    """Demand and demand-weighted weather, one row per day."""
    d = demand()
    totals = d[[f"energy_{r}" for r in CITIES]].mean()
    shares = {r: float(totals[f"energy_{r}"] / totals.sum()) for r in CITIES}
    w = weather(shares)
    out = d[["energy", "peak"]].join(w)
    out.attrs["shares"] = shares
    return out


def gaps(series: pd.Series) -> int:
    return int(np.isnan(series.to_numpy(float)).sum())
