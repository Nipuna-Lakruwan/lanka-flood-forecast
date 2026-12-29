"""Turn hourly river levels into a table with one row per (station, hour).

Two rules keep the future out of the features:
1. The level "now" is the raw reading. Past levels are cleaned of one-hour glitches, and short gaps are filled
   by repeating the last known reading, never by drawing a line to the next one.
2. Each station's average, spread and typical change come only from hours before `norm_end`, so a model that is
   tested on later hours has not seen anything about them.

Targets:
- y6, y12, y24: change in level after h hours, divided by the station's typical 6-hour change.
- the flood table (`flood_rows`): does a river that is now below a published level reach it within 12 hours?
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from data import MAX_FILL_HOURS, RAW, remove_spikes

HORIZONS = (6, 12, 24)
LAGS = (1, 2, 3, 6, 12, 24)
WARN_HOURS = 12
LEVEL_COLUMNS = {"alert": "alert_level_m", "minor": "minor_flood_level_m", "major": "major_flood_level_m"}

FEATURES = [
    "level_z", *[f"d{lag}" for lag in LAGS], "max24_minus_now", "min24_minus_now", "to_minor_flood",
    "n_upstream", "up_d3_max", "up_d6_max", "up_z_max", "basin_d6_mean", "basin_z_mean",
    "national_rising_share", "hour_sin", "hour_cos",
]  # fmt: skip
# Day of the year is left out on purpose: with about one year of data a model could memorise dates.
RAIN_FEATURES = ["rain_3h", "rain_6h", "rain_12h", "rain_24h", "rain_national_max24"]
DISTANCE = ["to_level", "to_level_m", "log_to_level", "hours_1", "hours_3", "hours_6"]
FLOOD_FEATURES = [*DISTANCE, *[f for f in FEATURES if f != "to_minor_flood"]]


def upstream_map(stations: pd.DataFrame) -> dict[str, list[str]]:
    """Stations upstream on the same river, using the river's upstream-to-downstream location order."""
    known, ups = set(stations.index), {s: [] for s in stations.index}
    for river in json.loads((RAW / "rivers.json").read_text()):
        order = [n for n in river["location_names"] if n in known]
        for i, s in enumerate(order):
            ups[s] = order[:i]
    return ups


def norms(raw: pd.DataFrame, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Average, spread and typical 6-hour change of each station, from readings before `end` only."""
    past = remove_spikes(raw if end is None else raw[raw.index < end])
    return pd.DataFrame(
        {
            "mean": past.mean(),
            "std": past.std().clip(lower=0.01),
            "scale": past.diff(6).abs().median().clip(lower=0.01),
        }
    )


def build_table(raw: pd.DataFrame, stations: pd.DataFrame, norm: pd.DataFrame, rain: dict | None = None):
    names = [s for s in stations.index if s in raw.columns and norm["scale"].notna().get(s, False)]
    raw, stations, norm = raw[names], stations.loc[names], norm.loc[names]
    clean = remove_spikes(raw)
    now = raw.ffill(limit=MAX_FILL_HOURS)
    past = clean.ffill(limit=MAX_FILL_HOURS)
    scale = norm["scale"]
    z = (now - norm["mean"]) / norm["std"]
    d = {lag: (now - past.shift(lag)) / scale for lag in LAGS}
    before = past.shift(1).rolling(23, min_periods=11)
    high, low = np.maximum(before.max(), now), np.minimum(before.min(), now)
    rising = (d[3] > 2).mean(axis=1)
    local = raw.index.tz_convert("Asia/Colombo").hour
    ups = upstream_map(stations)
    frames = []
    for s in names:
        up = ups[s]
        peers = [o for o in names if o != s and stations.basin_name[o] == stations.basin_name[s]]
        f = pd.DataFrame({"level_z": z[s], **{f"d{lag}": d[lag][s] for lag in LAGS}}, index=raw.index)
        f["max24_minus_now"] = (high[s] - now[s]) / scale[s]
        f["min24_minus_now"] = (low[s] - now[s]) / scale[s]
        f["to_minor_flood"] = (stations.minor_flood_level_m[s] - now[s]) / scale[s]
        f["n_upstream"] = len(up)
        f["up_d3_max"] = d[3][up].max(axis=1) if up else np.nan
        f["up_d6_max"] = d[6][up].max(axis=1) if up else np.nan
        f["up_z_max"] = z[up].max(axis=1) if up else np.nan
        f["basin_d6_mean"] = d[6][peers].mean(axis=1) if peers else np.nan
        f["basin_z_mean"] = z[peers].mean(axis=1) if peers else np.nan
        f["national_rising_share"] = rising
        f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * local / 24), np.cos(2 * np.pi * local / 24)
        if rain is not None:
            f = f.join(rain[s])
        for h in HORIZONS:
            f[f"future{h}"] = clean[s].shift(-h)
            f[f"y{h}"] = (f[f"future{h}"] - now[s]) / scale[s]
        # Highest reading in the next 12 hours; needs at least 6 real readings to count.
        ahead = clean[s].shift(-WARN_HOURS).rolling(WARN_HOURS, min_periods=6).max()
        f["max_next12"] = ahead
        f["level"], f["scale"], f["station"] = now[s], scale[s], s
        f["observed"] = clean[s].notna()
        for k, col in LEVEL_COLUMNS.items():
            f[f"{k}_m"] = stations[col][s]
        frames.append(f)
    table = pd.concat(frames).rename_axis("time").reset_index()
    return table[table.level.notna()].reset_index(drop=True)


def flood_rows(table: pd.DataFrame, kinds=("alert", "minor", "major")) -> pd.DataFrame:
    """One row per (station, hour, published level) while the river is below that level."""
    out = []
    for k in kinds:
        t = table[table[f"{k}_m"].notna() & (table.level < table[f"{k}_m"])].copy()
        t["kind"], t["to_level_m"] = k, t[f"{k}_m"] - t.level
        t["to_level"] = t.to_level_m / t["scale"]
        t["log_to_level"] = np.log(t.to_level.clip(lower=0.01))
        # Hours until the river gets there if it keeps the speed of the last 1, 3 or 6 hours (100 = not rising).
        for lag in (1, 3, 6):
            t[f"hours_{lag}"] = (t.to_level / (t[f"d{lag}"] / lag).clip(lower=1e-3)).clip(upper=100)
        t["flood"] = np.where(t.max_next12.isna(), np.nan, t.max_next12 >= t[f"{k}_m"])
        out.append(t)
    return pd.concat(out, ignore_index=True)
