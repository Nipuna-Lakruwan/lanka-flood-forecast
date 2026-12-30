"""Tune, compare and test the flood warning models.

    python src/study.py tune <model>    # logistic, tree, lightgbm or catboost: search settings on three past blocks
    python src/study.py valid           # compare tuned models on 15 Sep - 17 Nov 2026
    python src/study.py test            # final test on 18 Nov - 29 Dec 2026, run once

Question: a river is below its alert, minor flood or major flood level now. Will it reach it within 12 hours?
Every block is predicted by models trained only on earlier hours, with a 48-hour gap in between.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data import PROCESSED, ROOT
from features import DISTANCE, FLOOD_FEATURES, WARN_HOURS, build_table, flood_rows, norms

RESULTS = ROOT / "results"
BUFFER = pd.Timedelta(hours=48)
BLOCKS = {
    "may": ("2026-05-01", "2026-06-15"),
    "june": ("2026-06-15", "2026-08-01"),
    "august": ("2026-08-01", "2026-09-15"),
    "valid": ("2026-09-15", "2026-11-18"),
    "test": ("2026-11-18", "2026-12-30"),
}
TUNE_BLOCKS = ("may", "june", "august")
NAMES = {"logistic": "Logistic Regression", "tree": "Decision Tree", "lightgbm": "LightGBM", "catboost": "CatBoost"}
SEARCH = {
    "logistic": {"C": [0.001, 0.01, 0.1, 1, 10]},
    "tree": {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [50, 200, 500]},
    "lightgbm": {
        "n_estimators": [150, 300, 600],
        "learning_rate": [0.02, 0.05],
        "num_leaves": [7, 15, 31],
        "min_child_samples": [50, 200, 500],
        "reg_lambda": [1, 10, 50],
        "colsample_bytree": [0.5, 0.8],
        "monotone": [True, False],
    },
    "catboost": {
        "iterations": [200, 400, 800],
        "learning_rate": [0.03, 0.06],
        "depth": [4, 6],
        "l2_leaf_reg": [3, 10, 30],
        "monotone": [True, False],
    },
}
TRIES = {"logistic": 5, "tree": 12, "lightgbm": 16, "catboost": 10}


def ts(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC")


def load():
    return pd.read_parquet(PROCESSED / "levels_hourly.parquet"), pd.read_parquet(PROCESSED / "stations.parquet")


def block(raw, stations, name: str, thin: int = 2):
    """Training rows (every second hour, because neighbouring hours are nearly the same) and test rows (all)."""
    start, end = ts(BLOCKS[name][0]), ts(BLOCKS[name][1])
    # Readings after the block are cut off, so nothing later can reach the features or the answers.
    table = build_table(raw[raw.index < end], stations, norms(raw, start - BUFFER))
    rows = flood_rows(table)
    rows = rows[rows.observed & rows.flood.notna()]
    train = rows[(rows.time < start - BUFFER) & (rows.time.dt.hour % thin == 0)]
    return train, rows[rows.time >= start].reset_index(drop=True)


def make(model: str, p: dict):
    p = dict(p)
    if model == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=p["C"], max_iter=1000)
        )
    if model == "tree":
        return make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(random_state=0, **p))
    # Common sense built in: all else equal, a river closer to the level (or getting there sooner) can never have a lower chance.
    mono = [-1 if f in DISTANCE else 0 for f in FLOOD_FEATURES] if p.pop("monotone") else None
    if model == "lightgbm":
        return LGBMClassifier(
            **p, monotone_constraints=mono, subsample=0.8, subsample_freq=1, random_state=0, n_jobs=3, verbose=-1
        )
    return CatBoostClassifier(
        **p, monotone_constraints=mono, random_seed=0, thread_count=3, verbose=0, allow_writing_files=False
    )


def fit_predict(model, p, train, test):
    m = make(model, p).fit(train[FLOOD_FEATURES], train.flood.astype(int))
    return m, m.predict_proba(test[FLOOD_FEATURES])[:, 1]


def settings(model: str) -> list[dict]:
    space = SEARCH[model]
    grid = [dict(zip(space, v)) for v in __import__("itertools").product(*space.values())]
    pick = np.random.default_rng(7).permutation(len(grid))[: TRIES[model]]
    return [grid[i] for i in pick]


def tune(model: str) -> None:
    raw, stations = load()
    data = {b: block(raw, stations, b) for b in TUNE_BLOCKS}
    out, best, keep = [], -1, None
    for p in settings(model):
        t, ap, preds = time.time(), {}, {}
        for b, (train, test) in data.items():
            preds[b] = fit_predict(model, p, train, test)[1]
            ap[f"ap_{b}"] = average_precision_score(test.flood.astype(int), preds[b])
        mean = float(np.mean(list(ap.values())))
        out.append({"settings": json.dumps(p), **ap, "mean_ap": mean, "seconds": time.time() - t})
        print(f"{mean:.4f} {p} {time.time() - t:.0f}s", flush=True)
        if mean > best:
            best, keep = mean, preds
    pd.DataFrame(out).sort_values("mean_ap", ascending=False).round(4).to_csv(RESULTS / f"tuning_{model}.csv", index=False)
    # Forward-in-time predictions of the best settings: the stack learns its weights from these.
    pd.concat([pd.DataFrame({"block": b, model: v}) for b, v in keep.items()]).to_parquet(PROCESSED / f"oof_{model}.parquet")


def best_settings(model: str) -> dict:
    return json.loads(pd.read_csv(RESULTS / f"tuning_{model}.csv").settings[0])


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


STACK = ("logistic", "lightgbm", "catboost")


def forward_predictions(raw, stations):
    parts = [pd.read_parquet(PROCESSED / f"oof_{m}.parquet").reset_index(drop=True) for m in NAMES]
    out = pd.concat([parts[0][["block"]]] + [p[[m]] for m, p in zip(NAMES, parts)], axis=1)
    rows = pd.concat([block(raw, stations, b)[1] for b in TUNE_BLOCKS], ignore_index=True)
    assert len(rows) == len(out)
    out["trend"] = trend(rows)
    return rows, out


def trend(rows: pd.DataFrame) -> np.ndarray:
    """Simple rule: carry on half of the last 3 hours' rise for 12 hours. How far past the level does that get?"""
    return (0.5 * rows.d3.fillna(0) * WARN_HOURS / 3 - rows.to_level).to_numpy()


def fit_stack(rows, oof) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=1000).fit(
        np.column_stack([logit(oof[m]) for m in STACK]), rows.flood.astype(int)
    )


def cutoff(y, p) -> float:
    """Warning cut-off with the best F2 score, which counts a missed flood as worse than a false alarm."""
    order = np.argsort(-p)
    hit = np.cumsum(np.asarray(y, int)[order])
    prec, rec = hit / np.arange(1, len(p) + 1), hit / hit[-1]
    f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)
    return float(p[order][int(np.argmax(f2))])


def events(rows: pd.DataFrame, warn: np.ndarray, kinds=("alert", "minor", "major")) -> dict:
    """An event is a river going from below to at or above a level (crossings within 12 hours of each other count
    once). It was warned if a warning was raised 1 to 12 hours before. A false alarm is a warning hour with no
    reading at or above the level in the next 12 hours."""
    r = rows.assign(warn=np.asarray(warn, bool), hour=(rows.time - ts("2025-01-01")) // pd.Timedelta(hours=1))
    r = r[r.kind.isin(kinds)]
    leads, total = [], 0
    for _, g in r.groupby(["station", "kind"], observed=True):
        warned, last = g.hour[g.warn].to_numpy(), -99
        for t in np.sort(g.hour[g.next_above].to_numpy()) + 1:
            if t - last > WARN_HOURS:
                total += 1
                early = warned[(warned >= t - WARN_HOURS) & (warned < t)]
                if len(early):
                    leads.append(t - early.min())
            last = t
    return {
        "crossings": total, "warned": len(leads), "false_alarm_hours": int((r.warn & (r.flood == 0)).sum()),
        "median_lead_hours": float(np.median(leads)) if leads else np.nan,
    }  # fmt: skip


def add_next(rows: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Is the first reading in the next 3 hours at or above the level?"""
    nxt = raw.shift(-1).bfill(limit=2).stack().rename("next_level")
    rows = rows.join(nxt, on=["time", "station"])
    level = rows.level + rows.to_level_m
    rows["next_above"] = rows.next_level >= level - 1e-9
    return rows


def score(y, p, warn) -> dict:
    y, warn = np.asarray(y, int), np.asarray(warn, bool)
    tp, fp, fn = (warn & (y == 1)).sum(), (warn & (y == 0)).sum(), (~warn & (y == 1)).sum()
    prob = p.min() >= 0 and p.max() <= 1
    return {
        "average_precision": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
        "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
        "accuracy": (warn == (y == 1)).mean(), "brier": brier_score_loss(y, p) if prob else np.nan,
    }  # fmt: skip


def evaluate(which: str):
    """Train on everything before the block, set cut-offs on the tuning blocks, score on the block."""
    raw, stations = load()
    rows, oof = forward_predictions(raw, stations)
    stack = fit_stack(rows, oof)
    oof["stack"] = stack.predict_proba(np.column_stack([logit(oof[m]) for m in STACK]))[:, 1]
    train, test = block(raw, stations, which)
    preds = pd.DataFrame({"trend": trend(test)})
    models = {}
    for m in NAMES:
        models[m], preds[m] = fit_predict(m, best_settings(m), train, test)
    preds["stack"] = stack.predict_proba(np.column_stack([logit(preds[m]) for m in STACK]))[:, 1]
    test = add_next(test, raw[raw.index < ts(BLOCKS[which][1])])
    names = {"trend": "Trend rule", **NAMES, "stack": "Stacked ensemble"}
    out = []
    for m, label in names.items():
        c = cutoff(rows.flood.astype(int), oof[m].to_numpy())
        warn = (preds[m] >= c).to_numpy()
        out.append({"model": label, "cutoff": c, **score(test.flood, preds[m].to_numpy(), warn), **events(test, warn)})
    result = pd.DataFrame(out)
    keep = ["time", "station", "kind", "level", "to_level_m", "flood", "next_above"]
    pd.concat([test[keep], preds], axis=1).to_parquet(PROCESSED / f"pred_{which}.parquet")
    # The final step and warning cut-off used by the live app. Both come from the tuning blocks only.
    weights = {"models": STACK, "coef": stack.coef_[0].tolist(), "bias": float(stack.intercept_[0]),
               "cutoff": float(result.cutoff.iloc[-1])}  # fmt: skip
    (RESULTS / "stack.json").write_text(json.dumps(weights, indent=1))
    result.round(4).to_csv(RESULTS / f"{which}.csv", index=False)
    print(f"{which}: {len(train):,} training rows, {len(test):,} test rows, {test.flood.mean():.2%} reach the level")
    print("stack weights", dict(zip(STACK, stack.coef_[0].round(3))), "intercept", round(float(stack.intercept_[0]), 3))
    print(result.round(3).to_string(index=False))
    return result, models, stack


def difference(which: str, a: str, b: str, draws: int = 1000) -> dict:
    """Gain in average precision of a over b. Whole days are redrawn, because hours in one flood go together."""
    p = pd.read_parquet(PROCESSED / f"pred_{which}.parquet")
    y, day = p.flood.astype(int).to_numpy(), p.time.dt.floor("D").astype("category").cat.codes.to_numpy()

    def scorer(name):
        order = np.argsort(-p[name].to_numpy(), kind="stable")
        hit, days, value = y[order], day[order], p[name].to_numpy()[order]
        # Rows with the same score count as one step. A tree gives many equal scores, so this matters.
        last = np.append(np.flatnonzero(np.diff(value)), len(value) - 1)

        def ap(times):  # times = how often each day was drawn
            w = times[days].astype(float)
            found, seen = np.cumsum(w * hit)[last], np.cumsum(w)[last]
            return float(np.sum(np.diff(found, prepend=0) * found / np.maximum(seen, 1)) / found[-1])

        return ap

    first, second, n = scorer(a), scorer(b), day.max() + 1
    rng = np.random.default_rng(0)
    draw = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    gains = [first(t) - second(t) for t in draw]
    return {
        "block": which, "model": a, "baseline": b, "gain": first(np.ones(n)) - second(np.ones(n)),
        "low": np.quantile(gains, 0.025), "high": np.quantile(gains, 0.975),
    }  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune(sys.argv[2])
    else:
        evaluate(sys.argv[1])
