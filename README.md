# Lanka Flood Forecast 🌊🇱🇰

Will a Sri Lankan river reach its alert or flood level in the next 12 hours? This project answers that for 39 river stations, and forecasts the water level 6, 12 and 24 hours ahead.

**🗺️ Live app: https://nipuna-lakruwan.github.io/lanka-flood-forecast/** · **📓 [Notebook](Lanka_Flood_Forecast.ipynb)** · **🎬 [Demo video](demo/lanka_flood_demo.mp4)**

- **Live map**: the latest reading, forecast and flood chance of every station, refreshed by GitHub Actions.
- **Check a river**: enter the water levels yourself and get a prediction. The models run in your browser.

> **Research prototype, not an official warning service.** Always follow the Disaster Management Centre and the Irrigation Department.

## Data

River levels from the Sri Lanka Irrigation Department, collected by [Nuwan I. Senaratna](https://github.com/nuuuwan) in [nuuuwan/lk_irrigation](https://github.com/nuuuwan/lk_irrigation) (MIT). 356,173 readings from 39 stations in 19 river basins, 23 November 2025 to 29 December 2026, with the official alert, minor flood and major flood level of each station. Every cleaning step and its count is in [`results/cleaning.csv`](results/cleaning.csv).

## Method

One row is one station, one hour and one published level that the river is still below. The answer is yes if the river reaches that level within 12 hours. The models see how far away the level is, how fast this river, the stations upstream and the rest of the basin are rising, and how many rivers in the country are rising fast.

The final model is a stacked ensemble of Logistic Regression, LightGBM and CatBoost. A last Logistic Regression learns how much to trust each one.

| Weeks | Used for |
|---|---|
| 23 Nov 2025 to 14 Sep 2026 | Learning and tuning: three blocks, each predicted from earlier data only |
| 15 Sep to 17 Nov 2026 | Comparing models |
| 18 Nov to 29 Dec 2026 | Final test, used once. The choices were [written down](results/choice.md) and committed first |

There are 48 hours between training and test data. `tests/` changes the future readings and checks that no earlier feature moves.

## Results on the final test

102,060 station-hours, 0.63% of which reach the level within 12 hours. A random guess scores 0.006 in average precision.

| Model | Average precision | ROC-AUC | Precision | Recall | Crossings warned | False-alarm hours |
|---|---|---|---|---|---|---|
| Trend rule | 0.071 | 0.791 | 0.157 | 0.279 | 52 of 68 | 962 |
| Decision Tree (baseline) | 0.192 | 0.937 | 0.193 | 0.332 | 54 of 68 | 888 |
| Logistic Regression (baseline) | 0.199 | 0.933 | 0.171 | 0.385 | 52 of 68 | 1,198 |
| LightGBM | 0.255 | 0.947 | 0.166 | 0.449 | 55 of 68 | 1,448 |
| CatBoost | 0.272 | 0.939 | 0.144 | 0.523 | 58 of 68 | 1,989 |
| **Stacked ensemble (used in the app)** | **0.255** | **0.944** | **0.199** | **0.399** | **54 of 68** | **1,031** |

The stack beats Logistic Regression by 0.056 (95% range 0.033 to 0.077, redrawing whole days). It warned a median of 5 hours before the crossing. CatBoost alone scored higher on this test, but the stack had already been chosen, and the difference is within chance.

Average error of the level forecast, in cm:

| Model | 6 h | 12 h | 24 h |
|---|---|---|---|
| No change | 18.3 | 26.7 | 33.5 |
| Linear Regression (baseline) | 19.2 | 28.5 | 36.9 |
| Decision Tree (baseline) | 17.5 | 27.2 | 34.8 |
| **LightGBM** | **14.1** | **22.0** | **30.8** |

### Correction to earlier results

The first version of this project (November 2026) used each station's average over the whole year and filled gaps with the next reading, so a little of the future leaked into training. Both are fixed, and all numbers above are new.

## Limits

- One year of data, so each monsoon was seen about once.
- Most warnings are false alarms at the hour level: about 1 warning hour in 5 is followed by the level being reached.
- Rivers that rise within an hour or two give little time to warn.
- There is no rain forecast in the model. Adding one is the most useful next step.

## Run it

    uv sync
    uv run python src/data.py                 # download the readings
    uv run python src/clean_log.py            # cleaning steps and counts
    uv run python src/study.py tune lightgbm  # also: catboost, logistic, tree
    uv run python src/study.py valid          # compare models
    uv run python src/study.py test           # final test
    uv run python src/levels.py tune          # level forecast: also valid, test
    uv run python src/live.py train           # final models for the app
    uv run python src/live.py forecast        # forecast for the map
    uv run pytest
    uv run python tests/web_cases.py && node tests/check_web.mjs   # browser answers match Python

`src/data.py` downloads the newest readings, so later runs contain more weeks than the table above. The blocks have fixed dates.

## Credits

River data: Sri Lanka Irrigation Department, collected and published by [@nuuuwan](https://github.com/nuuuwan) (MIT). Map: Leaflet and OpenStreetMap contributors. Models: LightGBM, CatBoost, scikit-learn. This project: MIT.
