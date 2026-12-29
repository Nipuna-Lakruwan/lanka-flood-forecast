"""Save Python's answers for 400 past station-hours, for tests/check_web.mjs to compare with the browser engine."""
import json, sys  # noqa: E401
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from features import FEATURES, build_table, flood_rows  # noqa: E402
from live import MODELS, RESULTS, chances  # noqa: E402
from study import PROCESSED, load  # noqa: E402

raw, stations = load()
norm = pd.DataFrame(json.loads((MODELS / "norms.json").read_text())).T
table = build_table(raw, stations, norm)
rows = flood_rows(table)
rows = pd.concat([rows[rows.flood == 1].sample(200, random_state=0), rows.sample(200, random_state=1)])
rows["chance"] = chances(joblib.load(MODELS / "flood.joblib"), json.loads((RESULTS / "stack.json").read_text()), rows)
for h in ("6h", "12h", "24h"):
    rows[h] = rows.level + lgb.Booster(model_file=str(MODELS / f"level_{h}.txt")).predict(rows[FEATURES]) * rows["scale"]
keep = [*FEATURES, "level", "scale", "to_level_m", "chance", "6h", "12h", "24h"]
# json.dumps keeps every digit. Rounded values can fall on the other side of a tree's threshold.
cases = [{k: None if pd.isna(v) else float(v) for k, v in r.items()} for r in rows[keep].to_dict("records")]
(PROCESSED / "web_cases.json").write_text(json.dumps(cases))
