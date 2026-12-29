"""Models and forecasts for the website.

    python src/live.py train      # fit the final models on all data, save them to models/ and docs/model.json
    python src/live.py forecast   # download the latest readings and write docs/forecast.json

docs/model.json holds the same models for the browser, where docs/engine.js runs them for "Check a river".
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import levels as river
from data import ROOT, build
from features import DISTANCE, FEATURES, FLOOD_FEATURES, HORIZONS, LEVEL_COLUMNS, build_table, flood_rows, norms
from study import RESULTS, STACK, best_settings, logit, make

MODELS, DOCS = ROOT / "models", ROOT / "docs"
HISTORY_HOURS = 72
TRAFFIC = ["up_d3_max", "up_d6_max", "up_z_max", "basin_d6_mean", "basin_z_mean", "national_rising_share"]


def lgb_tree(node: dict):
    """[feature, threshold, missing goes left, left, right] or a number for a leaf."""
    if "leaf_value" in node:
        return float(f"{node['leaf_value']:.7g}")
    kids = [lgb_tree(node["left_child"]), lgb_tree(node["right_child"])]
    # A feature that was never missing in training treats a missing value as 0.
    left = node["default_left"] if node["missing_type"] == "NaN" else node["threshold"] >= 0
    return [node["split_feature"], node["threshold"], int(left), *kids]


def lgb_trees(booster) -> list:
    return [lgb_tree(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]


def cat_trees(model, path) -> dict:
    model.save_model(str(path), format="json")
    d = json.loads(path.read_text())
    path.unlink()
    trees = [
        [[[s["float_feature_index"], s["border"]] for s in t["splits"] or []], [float(f"{v:.7g}") for v in t["leaf_values"]]]
        for t in d["oblivious_trees"]
    ]
    return {"trees": trees, "scale": d["scale_and_bias"][0], "bias": d["scale_and_bias"][1][0]}


def train() -> None:
    raw, stations = build(force_download="--no-download" not in sys.argv)
    norm = norms(raw)
    table = build_table(raw, stations, norm)
    table = table[table.observed]
    rows = flood_rows(table)
    rows = rows[rows.flood.notna() & (rows.time.dt.hour % 2 == 0)]
    MODELS.mkdir(exist_ok=True)
    flood = {m: make(m, best_settings(m)).fit(rows[FLOOD_FEATURES], rows.flood.astype(int)) for m in STACK}
    thin = table[table.time.dt.hour % 2 == 0]
    level = {f"{h}h": river.fit(river.lgb(river.best()), thin, h).booster_ for h in HORIZONS}
    high = river.lgb(river.best()).set_params(objective="quantile", alpha=0.9)
    level["12h_q90"] = river.fit(high, thin, 12).booster_
    for name, booster in level.items():
        booster.save_model(MODELS / f"level_{name}.txt")
    joblib.dump(flood, MODELS / "flood.joblib", compress=3)
    (MODELS / "norms.json").write_text(json.dumps({s: norm.loc[s].to_dict() for s in norm.index}, indent=1))
    stack = json.loads((RESULTS / "stack.json").read_text())
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "rows": len(rows), "data_from": str(raw.index.min()), "data_to": str(raw.index.max()),
    }  # fmt: skip
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

    fill, scaler, lr = [s for _, s in flood["logistic"].steps]
    # What "steady", "rising" and "rising fast" mean for nearby rivers: the middle, top 10% and top 1% of all hours.
    traffic = {k: table[TRAFFIC].quantile(q).round(4).to_dict() for k, q in (("steady", 0.5), ("rising", 0.9), ("fast", 0.99))}
    web = {
        "features": FEATURES, "flood_features": FLOOD_FEATURES, "distance": DISTANCE, "stack": stack, "traffic": traffic,
        "logistic": {"fill": fill.statistics_.tolist(), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                     "coef": lr.coef_[0].tolist(), "bias": float(lr.intercept_[0])},
        "lightgbm": lgb_trees(flood["lightgbm"].booster_), "catboost": cat_trees(flood["catboost"], MODELS / "tmp.json"),
        "level": {f"{h}h": lgb_trees(level[f"{h}h"]) for h in HORIZONS},
        "norms": {s: norm.loc[s].to_dict() for s in norm.index},
    }  # fmt: skip
    (DOCS / "model.json").write_text(json.dumps(web, separators=(",", ":")))
    print("saved models", meta)


def chances(flood: dict, stack: dict, rows: pd.DataFrame) -> np.ndarray:
    z = np.column_stack([logit(flood[m].predict_proba(rows[FLOOD_FEATURES])[:, 1]) for m in STACK])
    return 1 / (1 + np.exp(-(z @ np.array(stack["coef"]) + stack["bias"])))


def number(v, digits=2):
    return None if v is None or pd.isna(v) else round(float(v), digits)


def forecast() -> None:
    raw, stations = build(force_download="--no-download" not in sys.argv)
    norm = pd.DataFrame(json.loads((MODELS / "norms.json").read_text())).T
    recent = raw[raw.index >= raw.index.max() - pd.Timedelta(days=21)]
    table = build_table(recent, stations, norm)
    last = table[table.observed].sort_values("time").groupby("station").tail(1).reset_index(drop=True)
    boosters = {k: lgb.Booster(model_file=str(MODELS / f"level_{k}.txt")) for k in ("6h", "12h", "24h", "12h_q90")}
    ahead = {k: last.level + b.predict(last[FEATURES]) * last["scale"] for k, b in boosters.items()}
    stack = json.loads((RESULTS / "stack.json").read_text())
    rows = flood_rows(last)
    rows["chance"] = chances(joblib.load(MODELS / "flood.joblib"), stack, rows)
    chance = {(r.station, r.kind): float(r.chance) for r in rows.itertuples()}

    out = []
    for i, r in last.iterrows():
        info = stations.loc[r.station]
        limits = {k: number(info[c]) for k, c in LEVEL_COLUMNS.items()}
        reached = [k for k in ("major", "minor", "alert") if limits[k] is not None and r.level >= limits[k]]
        warned = [k for k in ("major", "minor", "alert") if chance.get((r.station, k), 0) >= stack["cutoff"]]
        out.append(
            {
                "station": r.station, "river": info.river_name, "basin": info.basin_name,
                "lat": float(info.lat), "lng": float(info.lng), "time": r.time.isoformat(),
                "hours_since_reading": round((raw.index.max() - r.time).total_seconds() / 3600, 1),
                "level_m": number(r.level), "status": reached[0] if reached else "normal",
                "forecast_m": {f"{h}h": number(ahead[f"{h}h"][i]) for h in HORIZONS},
                "possible_high_12h_m": number(ahead["12h_q90"][i]),
                "chance_12h": {k: number(chance.get((r.station, k)), 4) for k in LEVEL_COLUMNS},
                "warning_12h": warned[0] if warned else None, "thresholds_m": limits,
                "features": {f: None if pd.isna(r[f]) else float(r[f]) for f in FEATURES},
                "history": [[t.isoformat(), number(v)] for t, v in raw[r.station].iloc[-HISTORY_HOURS:].items()],
            }
        )  # fmt: skip
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "latest_reading": str(raw.index.max()),
        "model": json.loads((MODELS / "meta.json").read_text()),
        "cutoff": stack["cutoff"],
        "stations": sorted(out, key=lambda s: s["station"]),
    }
    (DOCS / "forecast.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote forecast for {len(out)} stations, {sum(bool(s['warning_12h']) for s in out)} with a 12h warning")


if __name__ == "__main__":
    {"train": train, "forecast": forecast}[sys.argv[1]]()
