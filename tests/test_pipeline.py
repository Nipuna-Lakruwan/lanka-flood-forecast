import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import study  # noqa: E402
from data import PROCESSED, remove_spikes  # noqa: E402
from features import FEATURES, FLOOD_FEATURES, build_table, flood_rows, norms  # noqa: E402

pytestmark = pytest.mark.skipif(not (PROCESSED / "levels_hourly.parquet").exists(), reason="run src/data.py first")
CUT = pd.Timestamp("2026-09-15", tz="UTC")


@pytest.fixture(scope="module")
def data():
    raw, stations = study.load()
    return raw[(raw.index >= "2026-08-20") & (raw.index < "2026-09-25")], stations


def test_no_feature_uses_the_future(data):
    raw, stations = data
    changed = raw.copy()
    noise = np.random.default_rng(0).normal(0, 3, raw.shape)
    changed[changed.index > CUT] += noise[raw.index > CUT]
    a, b = (build_table(r, stations, norms(r, CUT)) for r in (raw, changed))
    a, b = a[a.time <= CUT], b[b.time <= CUT]
    pd.testing.assert_frame_equal(a[["time", "station", "level", *FEATURES]], b[["time", "station", "level", *FEATURES]])


def test_answers_match_the_readings(data):
    raw, stations = data
    rows = flood_rows(build_table(raw, stations, norms(raw)))
    clean = remove_spikes(raw)
    for r in rows[rows.flood.notna()].sample(200, random_state=1).itertuples():
        ahead = clean[r.station][(clean.index > r.time) & (clean.index <= r.time + pd.Timedelta(hours=12))]
        assert (ahead.max() >= r.level + r.to_level_m - 1e-9) == bool(r.flood)
        assert r.to_level_m > 0


def test_blocks_do_not_overlap():
    raw, stations = study.load()
    for name in ("valid", "test"):
        train, test = study.block(raw, stations, name)
        assert train.time.max() < test.time.min() - pd.Timedelta(hours=47)
        # An answer looks 12 hours ahead, so the gap also keeps test readings out of the training answers.
        assert set(train.station) == set(test.station)


def test_glitch_filter_keeps_real_floods():
    hours = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    glitch = pd.DataFrame({"a": [5.3, 5.3, 2.0, 5.3, 5.3, 5.3, 5.3, 5.3]}, index=hours)
    flood = pd.DataFrame({"a": [1.0, 1.2, 2.5, 4.0, 5.5, 5.6, 5.2, 4.8]}, index=hours)
    assert remove_spikes(glitch).a.isna().sum() == 1
    assert remove_spikes(flood).a.isna().sum() == 0


def test_cutoff_and_scores():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9])
    assert study.cutoff(y, p) == 0.7
    s = study.score(y, p, p >= 0.7)
    assert s["average_precision"] == 1 and s["recall"] == 1 and s["precision"] == 1
    assert len(set(FLOOD_FEATURES)) == len(FLOOD_FEATURES)
