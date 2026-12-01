
# mortality-prediction

Applies predictive analytics to an actuarial mortality study: individual life mortality from the **ILEC 2009-2018** data (a collection of NAIC **VM-51** files), modeled as **actual-to-expected (A/E) against the 2015 VBT**.

The pipeline reads the ILEC parquet, applies exclusions, derives rating fields and aggregates the records into model cells. It then fits interpretable GLMs and tree-based models on 2009-2016, scores them out of time on 2017-2018 and exports the cell-level predictions and coefficients.

## Scope

- Count basis: deaths vs 2015 VBT expected deaths (by policy).
- Amount basis: claim dollars vs 2015 VBT expected claims (by amount).
- Expected table: set in `static_params.EXPECTED_TABLE` (`2015VBT`, or `7580E`, `2001VBT`, `2008VBT`, `2008VBTLU`).
- Train / test split: calendar based, train `Observation_Year` <= 2016 and test 2017-2018. 2018 is a partial year in this file, so test results are also shown by year.

## Requirements

- Python 3.10+
- Jupyter (the pipeline is driven from a notebook)
- `pip install numpy pandas pyarrow scipy statsmodels patsy scikit-learn matplotlib`

## Repository layout

| File | Purpose |
|---|---|
| `model_run.ipynb` | Entry point. Sections: Data Preparation → Exploratory Analysis → Count Model → Amount Model → Export. Run top to bottom. |
| `static_params.py` | All configuration: file paths, expected table, columns to load, field mappings, bands, cell keys, export columns. |
| `helper_functions.py` | All logic: data prep, cells, split, EDA, model fitting, scoring and comparison plots, export. Also sets up logging (`config` at 14.5 GB, 42 rows x 29 columns), git-ignored. |
| `ilec_2009_2018.parquet` | Source data (4.15 GB, 42,448,000 rows x 29 columns), git-ignored. |
| `log/` | Timestamped run logs (`ilec_mortality_<timestamp>.log`), git-ignored. |
| `output/` | Exported CSVs and charts, git-ignored. |

## Input data

`static_params.ILEC_DATA_FILEPATH` points at `ilec_2009_2018.parquet` in this folder. Only the columns in `LOAD_COLS` are read, and text fields are loaded as categoricals to keep memory down.

Data preparation (`process_ilec_data`):

- **Cleaning:** leading spaces in text labels are stripped, and smoker status 'UNKNOWN' / 'Unknown' are merged.
- **Exclusions:** records with no exposure, and attained age over 100.
- **Derived fields:**
  - `uw_class` = smoker x preferred.
  - `plan_type` = plan, with Term split by level-term status.
  - Bands: attained age, duration, face, issue age, issue era and level term period.
- **Cells:** records are summed over the selected keys in `PIVOT_INDEX_COLS_SEL`, about 964k cells.

## Running it

1. Open `model_run.ipynb` in Jupyter from this folder (paths are relative).
2. Run all cells top to bottom:
   - **Data Preparation:** load the parquet, apply exclusions, build cells, then split into train and test.
   - **Exploratory Analysis:** A/E by segment (`explore_ae`), feature importance (`feature_importance`), feature selection, then VIF (`calc_vif`).
   - **Count Model:** fit each model, score it with `score_train_test()`, then compare with `compare_scores()`, lift and one-way charts, and permutation importance.
   - **Amount Model:** fit the Gamma severity and Tweedie models, then compare with `compare_amount_models()`.
   - **Export:** `export_results()` writes the predictions and coefficients to `output/`.

The tree-model tuning steps are the slowest, at several minutes each.

## Models

- **Count:** every count model predicts an A/E factor, so predicted deaths = factor x `Expected_Deaths`.
  - Poisson GLM, with a `log(Expected_Deaths)` offset.
  - Poisson GLM + interactions: face x attained age, class x duration and face x plan.
  - Negative Binomial GLM.
  - Random Forest and Gradient Boosting: Poisson loss on the cell A/E, weighted by expected deaths, which makes them comparable with the GLMs. Hyperparameters are tuned on 2016 only (`tune_tree_model`).

- **Amount:**
  - Two-part model: count model x Gamma severity GLM ($ per death).
  - Tweedie GLM, with a `log(Expected_Amount)` offset.

- **Metrics (train and test):** A/P, AIC (GLMs only), average log-likelihood per cell, Pearson dispersion, Poisson deviance per cell, Gini, and test A/P by segment with z-scores.

## Outputs

- `log/ilec_mortality_<YYYYMMDD>_<HHMMSS>.log`: full results for the run.
- `output/count_model_results.csv`: train and test cells (`Split` column) with `Pred_AE_<model>` and `Pred_Deaths_<model>` for each count model.
- `output/amount_model_results.csv`: cells with `Pred_Amount_<model>` for each amount model.
- `output/model_coefficients.csv`: every GLM's coefficients, multipliers, SEs, P-values and 95% CIs.
- `output/lift_chart_test.png`, `output/one_way_<field>_test.png`: lift and one-way charts on the test years.
