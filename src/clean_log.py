"""Write every cleaning step, with how many readings it touched, to results/cleaning.csv."""

import json

import pandas as pd

from data import MAX_FILL_HOURS, RAW, build, load_readings, remove_spikes
from study import RESULTS

raw, stations = build()
readings = load_readings()
clean = remove_spikes(raw)
filled = clean.ffill(limit=MAX_FILL_HOURS)
hours = readings.time.dt.floor("h")
published = pd.DataFrame(json.loads((RAW / "stations.json").read_text()))
zero = (published[["alert_level_m", "minor_flood_level_m", "major_flood_level_m"]] == 0).any(axis=1)
steps = [
    ("Load raw readings", len(readings), "Station name, time and water level from the Irrigation Department"),
    ("Check for repeated and empty readings", int(readings.duplicated(["station", "time"]).sum() + readings.isna().any(axis=1).sum()), "None found"),
    ("Put readings on an hourly grid", int(len(readings) - raw.notna().sum().sum()), "Extra readings within the same hour were averaged into one"),
    ("Remove one-hour glitches", int((raw.notna() & clean.isna()).sum().sum()), "Over 1 m away from both neighbours while the neighbours agree within 0.3 m"),
    ("Fill gaps of up to 3 hours", int((clean.isna() & filled.notna()).sum().sum()), "Repeat the last reading. Longer gaps stay empty, so no data is invented"),
    ("Treat a published level of 0 as unknown", int(zero.sum()), "Stations without a published flood level"),
    ("Leave out stations without readings", int(len(set(stations.index) - set(raw.columns))), "Listed by the department but never reported"),
    ("Keep negative levels", int((readings.water_level_m < 0).sum()), "Each gauge measures from its own zero mark, so a low river can read below 0"),
]  # fmt: skip
log = pd.DataFrame(steps, columns=["step", "count", "reason"])
RESULTS.mkdir(exist_ok=True)
log.to_csv(RESULTS / "cleaning.csv", index=False)
print(log.to_string())
print(raw.shape, f"{raw.isna().mean().mean():.1%} empty before filling, {filled.isna().mean().mean():.1%} after")
neg = readings[readings.water_level_m < 0].groupby("station").size().sort_values(ascending=False)
print(neg.head(8).to_dict(), set(stations.index) - set(raw.columns), list(published.name[zero]))
