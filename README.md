# Zika Early Warning System — LightGBM Model

A machine learning pipeline that predicts weekly Zika virus case counts for 6 South American locations (A–F) using historical weather data and dengue fever reports. Built for the Kaggle competition:[Predict Zika Outbreak Cases](https://www.kaggle.com/competitions/predicting-the-next-outbreak/)

Model is evaluated using **Mean Absolute Error (MAE)**.

***

## How to Run

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm
```

### Folder Structure

```
project/
├── orig/
│   ├── train.csv
│   ├── test.csv
│   ├── dengue.csv
│   └── weather.csv
├── output/
└── lightGbm.ipynb
```

The submission file will be saved to `output/submission_final.csv` once you run the notebook.

### Running the Notebook

Open `lightGbm.ipynb` and run all cells from top to bottom. No extra configuration needed.

***

## Imports

- `pandas` and `numpy` for data loading and wrangling
- `matplotlib` and `seaborn` for plots and visualisations
- `scikit-learn` for label encoding and MAE scoring
- `lightgbm` for the gradient boosted regression model
- `pathlib.Path` for clean file path handling

***

## EDA — Thought Process

**Sanity checks first.** Confirmed all 4 files (train, test, dengue, weather) share the same 6 locations (A–F). Checked date ranges per location. Locations B and E have slightly longer training histories than the rest.

**Missing values.** Train, test, and dengue had no missing values at all. The weather file had 3 fully null columns (`precipitationprobabilitymin/max/mean`) which were dropped. Constant columns like `Sublocation`, `tweet`, and `modelversion` were also removed since they carry zero signal.

**Target distribution.** The `cases` column is heavily right-skewed with skewness ~6 and kurtosis ~47. About 42% of all rows are zero cases. Mean is ~5.4 but the max hits 164. This is a classic sparse count distribution, which pointed towards modelling in `log1p` space to stabilise the variance.

**Per-location breakdown.** Each location behaves quite differently. Location D has the highest average (~11 cases) and fewest zeros (~15%). Location F is the quietest (~1.1 mean) with 72% zeros. This made `location` as an explicit feature important.

**Leakage check.** Some columns in train like `casesest`, `casesestmin`, `casesestmax` were near-perfectly correlated with the target. These are estimation columns that would not be available at prediction time, so they were masked to `NaN` during feature engineering.

**Autoregressive signal.** Lag correlations were computed up to 8 weeks back. Lag-1 was the strongest (mean correlation ~0.8 across locations) with a gradual decay. This confirmed that past case counts are the strongest predictor of future counts.

**Zika vs Dengue.** Scatter plots were drawn on log scale for each location. The competition note was right — dengue correlation with zika was weak and inconsistent across locations. Dengue features were still included to let the model learn any weak location-specific patterns.

**Weather signal.** Temperature, humidity, precipitation, dewpoint, and sunshine duration all showed moderate correlations with case counts. This makes biological sense since mosquito activity tracks weather conditions closely.

***

## Feature Engineering

The competition description gave a key biological hint: eggs take about a week to become adult mosquitoes, then another 1–2 weeks for the virus to incubate inside the mosquito before it can infect a human. So a 3-week lag window was expected to matter most.

Features built for the model:

- Week of year encoded as sine and cosine (so week 52 and week 1 are seen as close together, not far apart)
- Year as a raw feature
- Location label-encoded so the model can learn per-location patterns
- Raw and `log1p` case counts at lags 1, 2, 3, 4, 6, and 8 weeks
- Rolling mean at 2, 4, and 8 weeks, rolling std and rolling max at 4 weeks
- Log-scale rolling mean at 4 weeks
- Weather features (temperature, humidity, precipitation, dewpoint, sunshine duration) at lags 0 through 5 weeks
- 3-week and 5-week rolling means for the key weather variables
- A mosquito comfort index: temperature multiplied by humidity divided by 100, capturing the combined heat and humidity effect
- A drought flag: 1 if total rainfall over the past 3 weeks was below 5mm, since dry spells cause people to store water in open containers that become mosquito breeding grounds
- Dengue case lags at 1, 2, and 3 weeks, 3-week rolling mean, and `log1p` of lag-1 dengue

Total features after engineering: **102 columns**.

***

## Model

LightGBM regressor trained in `log1p` space. Predictions are back-transformed with `expm1` before submission.

Key settings used:

- objective: regression
- metric: mae
- learning_rate: 0.02
- num_leaves: 63
- feature_fraction: 0.8
- bagging_fraction: 0.8, bagging_freq: 5
- min_child_samples: 20
- reg_alpha: 0.1, reg_lambda: 1.0

Training strategy:

- The last 52 weeks per location were held out as a validation set
- Early stopping was used during hyperparameter sweeping (patience of 150 rounds), which found the optimal number of rounds to be around 350
- The final model was retrained on the full data (train + validation combined) at 200 fixed rounds
- Predictions were made **recursively** — one week at a time per location, writing each predicted value back into the dataframe so the next week's lag features use the predicted value rather than NaN

***

## Model Performance

Validation MAE (log1p scale): ~0.155

Per-location validation MAE on the held-out last 52 weeks:

- A: 0.098
- B: 0.180
- C: 0.295
- D: 0.158
- E: 0.155
- F: 0.044

Baseline comparisons run during EDA:

- Lag-1 naive baseline MAE: ~1.74
- Rolling-4-week baseline MAE: ~1.74
- Predict-all-zeros baseline MAE: ~2.61

The model beats all baselines by a large margin.

Submission stats:

- Min predicted cases: 0
- Max predicted cases: 15
- Mean predicted cases: ~1.99
- Zero predictions: ~14.3% of rows

***

## Notes

- Predictions are currently rounded to integers in the submission file using `int(round(max(0, pred)))`. If the competition accepts floating point values, removing the `int(round(...))` wrapper may slightly improve your MAE score.
- The recursive prediction loop is location-aware and will not cross location boundaries when looking up prior rows.
- Weather data is aggregated from daily to weekly using each epidemiological week's 7-day window starting from `EWstartdate`.