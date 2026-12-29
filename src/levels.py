"""Forecast the river level itself, 6, 12 and 24 hours ahead.

    python src/levels.py tune     # search LightGBM settings on the three tuning blocks (12 hours ahead)
    python src/levels.py valid    # compare models on 15 Sep - 17 Nov 2026
    python src/levels.py test     # final test on 18 Nov - 29 Dec 2026, run once
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import FEATURES, HORIZONS, build_table, norms
from study import BLOCKS, BUFFER, RESULTS, TUNE_BLOCKS, load, ts

SEARCH = {
    "n_estimators": [200, 400, 800], "num_leaves": [15, 31, 63], "min_child_samples": [50, 200, 500],
    "reg_lambda": [1, 10], "colsample_bytree": [0.5, 0.8], "learning_rate": [0.03, 0.05],
}  # fmt: skip


def block(raw, stations, name, thin=2):
    start, end = ts(BLOCKS[name][0]), ts(BLOCKS[name][1])
    t = build_table(raw[raw.index < end], stations, norms(raw, start - BUFFER))
    t = t[t.observed]
    return t[(t.time < start - BUFFER) & (t.time.dt.hour % thin == 0)], t[t.time >= start]


def lgb(p: dict) -> LGBMRegressor:
    return LGBMRegressor(
        **p, objective="huber", alpha=1.5, subsample=0.8, subsample_freq=1, random_state=0, n_jobs=3, verbose=-1
    )


def fit(model, train, h):
    rows = train[train[f"y{h}"].notna()]
    return model.fit(rows[FEATURES], rows[f"y{h}"].clip(-60, 60))


def error_cm(level, test, h):
    ok = test[f"future{h}"].notna()
    return 100 * float((level - test[f"future{h}"])[ok].abs().mean())


def tune() -> None:
    raw, stations = load()
    data = {b: block(raw, stations, b, thin=3) for b in TUNE_BLOCKS}
    grid = [dict(zip(SEARCH, v)) for v in __import__("itertools").product(*SEARCH.values())]
    out = []
    for i in np.random.default_rng(3).permutation(len(grid))[:10]:
        mae = {}
        for b, (train, test) in data.items():
            pred = test.level + fit(lgb(grid[i]), train, 12).predict(test[FEATURES]) * test["scale"]
            mae[f"mae_{b}"] = error_cm(pred, test, 12)
        out.append({"settings": json.dumps(grid[i]), **mae, "mean_mae_cm": float(np.mean(list(mae.values())))})
        print(round(out[-1]["mean_mae_cm"], 2), grid[i], flush=True)
    pd.DataFrame(out).sort_values("mean_mae_cm").round(3).to_csv(RESULTS / "tuning_levels.csv", index=False)


def best() -> dict:
    return json.loads(pd.read_csv(RESULTS / "tuning_levels.csv").settings[0])


def evaluate(which: str) -> pd.DataFrame:
    raw, stations = load()
    train, test = block(raw, stations, which)
    out = []
    for h in HORIZONS:
        fill = SimpleImputer(strategy="median")
        models = {
            "Linear Regression": make_pipeline(fill, StandardScaler(), LinearRegression()),
            "Decision Tree": make_pipeline(fill, DecisionTreeRegressor(max_depth=8, min_samples_leaf=200, random_state=0)),
            "LightGBM": lgb(best()),
        }
        out.append({"hours": h, "model": "No change", "mae_cm": error_cm(test.level, test, h)})
        for name, m in models.items():
            pred = test.level + fit(m, train, h).predict(test[FEATURES]) * test["scale"]
            out.append({"hours": h, "model": name, "mae_cm": error_cm(pred, test, h)})
    r = pd.DataFrame(out)
    r.round(2).to_csv(RESULTS / f"levels_{which}.csv", index=False)
    print(r.pivot(index="model", columns="hours", values="mae_cm").round(1).to_string())
    return r


if __name__ == "__main__":
    tune() if sys.argv[1] == "tune" else evaluate(sys.argv[1])
