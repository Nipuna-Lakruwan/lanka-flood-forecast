# Choices made before the final test was opened (30 December 2026)

- Flood warning: stacked ensemble (Logistic Regression, LightGBM, CatBoost). On 15 Sep to 17 Nov 2026 its average
  precision was level with CatBoost (0.299 and 0.305, a difference within chance), with the best F1 score and about
  2,000 fewer false-alarm hours. Cut-off 0.087, chosen for the best F2 score on May to mid-September.
- Baseline to beat: Logistic Regression, with the same features and tuned the same way.
- Level forecast: LightGBM with the best settings in `tuning_levels.csv`.
- Main score: average precision. Test weeks: 18 November to 29 December 2026, used once.
- Looked at before the test: only how many level crossings the test weeks contain, to be sure the test means something.
