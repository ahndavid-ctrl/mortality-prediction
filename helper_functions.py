import logging
import os
import re
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import patsy
import pyarrow.parquet as pq
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from static_params import (
    AMOUNT_RESULT_FILENAME,
    AP_SEGMENT_COLS,
    ATT_AGE_BINS,
    ATT_AGE_LABELS,
    COEFFICIENTS_FILENAME,
    COHORT_COLS,
    COUNT_RESULT_FILENAME,
    DURATION_BINS,
    DURATION_LABELS,
    EXPECTED_TABLE,
    EXPORT_COLS,
    FACE_BAND_MAP,
    ISSUE_AGE_BINS,
    ISSUE_AGE_LABELS,
    ISSUE_ERA_BINS,
    ISSUE_ERA_LABELS,
    LOAD_COLS,
    LTP_LEVELS,
    LTP_MAP,
    OUTPUT_DIR,
    PIVOT_INDEX_COLS,
    PIVOT_VALUE_COLS,
    PLAN_LT_LEVELS,
    PLAN_LT_MAP,
    RENAME_COLS,
    SMOKER_MAP,
    SPLIT_YEAR_COL,
    STRING_COLS,
    UW_CLASS_LEVELS,
)

MODEL_FACTORS = "Gender + uw_class + plan_lt + att_age_band + duration_band + face_band + Age_Basis"

COUNT_RESPONSE = "Deaths"
COUNT_OFFSET_COL = "Expected_Deaths"
FORMULA_COUNT = f"{COUNT_RESPONSE} ~ {MODEL_FACTORS}"

AMOUNT_RESPONSE = "Claim_Amount"
AMOUNT_OFFSET_COL = "Expected_Amount"
FORMULA_AMOUNT = f"{AMOUNT_RESPONSE} ~ {MODEL_FACTORS}"

TREE_FEATURES = [f.strip() for f in MODEL_FACTORS.split("+")]

logger = logging
os.makedirs("log", exist_ok=True)
logger.basicConfig(
    filename=rf"log/ilec_mortality_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def log_print(msg=None, msg_type=None):
    """Log a message and print it."""

    if msg_type == "warning":
        logger.warning(msg)
    elif msg_type == "error":
        logger.error(msg)
    else:
        logger.info(msg)

    print(msg)


def _section(title):
    """Print and log a section header."""
    log_print("\n" + "=" * 80)
    log_print(title)
    log_print("=" * 80)


def _safe_ratio(num, den):
    """num / den, or NaN when den is 0."""
    return float(num / den) if den else float("nan")


def load_ilec_data(filepath, row_groups=None):
    """Read LOAD_COLS from the ILEC parquet with text columns as stripped categoricals (optionally only some row
    groups, for a quick test).
    """
    _section("Import data")
    pf = pq.ParquetFile(filepath, read_dictionary=STRING_COLS)
    table = pf.read(columns=LOAD_COLS) if row_groups is None else pf.read_row_groups(row_groups, columns=LOAD_COLS)
    df = table.to_pandas(self_destruct=True)
    del table

    for col in STRING_COLS:
        df[col] = _strip_categories(df[col])
    df = df.rename(columns=RENAME_COLS)

    log_print(f"records loaded: {len(df):,} | columns: {df.shape[1]} | expected basis: {EXPECTED_TABLE}"
              + ("" if row_groups is None else f" | row groups {list(row_groups)} of {pf.num_row_groups}"))
    return df


def _strip_categories(s):
    """Strip whitespace from categorical labels without converting the values to strings."""
    if not isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype("category")
    stripped = pd.Index([str(c).strip() for c in s.cat.categories])
    if stripped.is_unique:
        return s.cat.rename_categories(stripped)
    return _map_categorical(s, lambda c: str(c).strip(), sorted(set(stripped)))


def _map_categorical(s, mapper, categories, ordered=False):
    """Map each category label through mapper() to a new categorical (unmapped labels become NaN)."""
    lookup = pd.Categorical([mapper(c) for c in s.cat.categories], categories=categories).codes
    codes = s.cat.codes.to_numpy()
    new_codes = np.where(codes >= 0, lookup[np.maximum(codes, 0)], -1)
    return pd.Categorical.from_codes(new_codes, categories=categories, ordered=ordered)


def _combine_categorical(a, b, mapper, categories):
    """New categorical from two categoricals via mapper(label_a, label_b) (unmapped become NaN)."""
    cats_a, cats_b = a.cat.categories, b.cat.categories
    lookup = pd.Categorical([mapper(x, y) for x in cats_a for y in cats_b], categories=categories).codes
    ca, cb = a.cat.codes.to_numpy().astype(np.int32), b.cat.codes.to_numpy().astype(np.int32)
    combo = ca * len(cats_b) + cb
    new_codes = np.where((ca >= 0) & (cb >= 0), lookup[np.maximum(combo, 0)], -1)
    return pd.Categorical.from_codes(new_codes, categories=categories)


def summarize_data(df):
    """Log control totals and count A/E by year for the loaded extract."""
    _section("Raw data control totals")
    for col in ["Deaths", "Expected_Deaths", "Claim_Amount", "Expected_Amount", "Policies_Exposed", "Amount_Exposed"]:
        log_print(f"{col}: {df[col].sum():,.0f}")
    log_print(f"Count A/E ({EXPECTED_TABLE}):  {df['Deaths'].sum() / df['Expected_Deaths'].sum():.4f}")
    log_print(f"Amount A/E ({EXPECTED_TABLE}): {df['Claim_Amount'].sum() / df['Expected_Amount'].sum():.4f}")
    log_print("\nRecords / deaths / exposure by Observation_Year (check partial years):")
    by_year = df.groupby(SPLIT_YEAR_COL).agg(
        records=("Deaths", "size"),
        deaths=("Deaths", "sum"),
        policies_exposed=("Policies_Exposed", "sum"),
        expected_deaths=("Expected_Deaths", "sum"),
    )
    by_year["count_AE"] = by_year["deaths"] / by_year["expected_deaths"]
    log_print(by_year.to_string(formatters={"policies_exposed": "{:,.0f}".format, "expected_deaths": "{:,.0f}".format,
                                            "count_AE": "{:.4f}".format}))


def process_ilec_data(df, max_attained_age=100):
    """Drop records with no exposure or attained age above max_attained_age, and add the derived rating fields and
    bands.
    """
    _section("Process data")
    log_print(f"original records: {len(df):,} | deaths {df['Deaths'].sum():,.0f}")

    # exclusions (one filter, so the 42M-row frame is copied only once)
    no_exposure = (df["Policies_Exposed"] <= 0) | (df["Expected_Deaths"] <= 0)
    too_old = (df["Attained_Age"] > max_attained_age) & ~no_exposure
    log_print(f"excluded, no exposure: {int(no_exposure.sum()):,} records | deaths {df.loc[no_exposure, 'Deaths'].sum():,.0f}")
    log_print(f"excluded, attained age > {max_attained_age}: {int(too_old.sum()):,} records | "
              f"deaths {df.loc[too_old, 'Deaths'].sum():,.0f}")
    df = df[~(no_exposure | too_old)].reset_index(drop=True)
    log_print(f"records after exclusions: {len(df):,} | deaths {df['Deaths'].sum():,.0f}")

    # underwriting class = smoker x preferred
    smoker = _map_categorical(df["Smoker_Status"], lambda c: SMOKER_MAP.get(c), ["NS", "SM", "Unknown"])
    preferred = pd.Series(df["Preferred_Indicator"].astype("int8")).astype("category")
    df["uw_class"] = _combine_categorical(
        pd.Series(smoker), preferred,
        lambda s, p: "Unknown" if s == "Unknown" else f"{s} {'Pref' if int(p) == 1 else 'Std'}",
        UW_CLASS_LEVELS,
    )

    # plan x level-term status
    df["plan_lt"] = _combine_categorical(
        df["Insurance_Plan"], df["SOA_Post_level_Term_Indicator"],
        lambda plan, lt: PLAN_LT_MAP.get((plan, lt), plan if plan != "Term" else None),
        PLAN_LT_LEVELS,
    )

    # bands (ordered: the tree models use the order, the GLM treats them as categories)
    df["att_age_band"] = pd.cut(df["Attained_Age"], ATT_AGE_BINS, labels=ATT_AGE_LABELS)
    df["duration_band"] = pd.cut(df["Duration"], DURATION_BINS, labels=DURATION_LABELS)
    face_levels = sorted(set(FACE_BAND_MAP.values()))
    df["face_band"] = _map_categorical(df["Face_Amount_Band"], lambda c: FACE_BAND_MAP.get(c), face_levels, ordered=True)
    df["issue_age_band"] = pd.cut(df["Issue_Age"], ISSUE_AGE_BINS, labels=ISSUE_AGE_LABELS)
    df["issue_era"] = pd.cut(df["Issue_Year"], ISSUE_ERA_BINS, labels=ISSUE_ERA_LABELS)
    df["level_term_period"] = _map_categorical(df["SOA_Guaranteed_Level_Term_Period"], lambda c: LTP_MAP.get(c), LTP_LEVELS)

    for col in ["uw_class", "plan_lt", "att_age_band", "duration_band", "face_band", "issue_age_band", "issue_era",
                "level_term_period"]:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            log_print(f"{col}: {n_missing:,} records not mapped (dropped by the pivot)", "warning")

    log_print("\nDeaths / expected / count A/E by derived field:")
    for col in ["uw_class", "plan_lt"]:
        t = df.groupby(col, observed=True)[["Deaths", "Expected_Deaths"]].sum()
        t["count_AE"] = t["Deaths"] / t["Expected_Deaths"]
        log_print(t.to_string(formatters={"Deaths": "{:,.0f}".format, "Expected_Deaths": "{:,.0f}".format,
                                          "count_AE": "{:.4f}".format}))
    return df


def create_pivot_table(df, index_cols=PIVOT_INDEX_COLS):
    """Sum deaths, expected, claims and exposure into cells by index_cols, dropping cells with no expected deaths."""
    _section("Build model cells")
    cells = df.groupby(list(index_cols), observed=True)[PIVOT_VALUE_COLS].sum().reset_index()
    log_print(f"cells after pivot: {len(cells):,} | keys: {', '.join(index_cols)}")

    cells = cells[cells[COUNT_OFFSET_COL] > 0].reset_index(drop=True)
    log_print(f"cells after removing {COUNT_OFFSET_COL} = 0: {len(cells):,} | deaths {cells[COUNT_RESPONSE].sum():,.0f}")
    return cells


def ae_by_year(df):
    """Cells, deaths, exposure and count / amount A/E by Observation_Year."""
    t = df.groupby(SPLIT_YEAR_COL).agg(
        cells=(COUNT_RESPONSE, "size"),
        deaths=(COUNT_RESPONSE, "sum"),
        expected_deaths=(COUNT_OFFSET_COL, "sum"),
        policies_exposed=("Policies_Exposed", "sum"),
        claim_amount=(AMOUNT_RESPONSE, "sum"),
        expected_amount=(AMOUNT_OFFSET_COL, "sum"),
    )
    t["count_AE"] = t["deaths"] / t["expected_deaths"]
    t["amount_AE"] = t["claim_amount"] / t["expected_amount"]
    return t.drop(columns=["claim_amount", "expected_amount"]).reset_index()


def _split_summary(name, df):
    """One-row summary (years, cells, deaths, A/E) of a split."""
    return {
        "split": name,
        "years": f"{df[SPLIT_YEAR_COL].min()}-{df[SPLIT_YEAR_COL].max()}" if len(df) else "n/a",
        "cells": len(df),
        "deaths": df[COUNT_RESPONSE].sum(),
        "expected_deaths": df[COUNT_OFFSET_COL].sum(),
        "count_AE": _safe_ratio(df[COUNT_RESPONSE].sum(), df[COUNT_OFFSET_COL].sum()),
        "amount_AE": _safe_ratio(df[AMOUNT_RESPONSE].sum(), df[AMOUNT_OFFSET_COL].sum()),
    }


def split_train_test(df, train_end=2015):
    """Calendar split: Observation_Year <= train_end is train, later years are test."""
    _section(f"Train / test split (train: {SPLIT_YEAR_COL} <= {train_end})")
    log_print("Cells / deaths / exposure / A-E by Observation_Year:")
    log_print(ae_by_year(df).to_string(index=False, formatters={
        "expected_deaths": "{:,.0f}".format, "policies_exposed": "{:,.0f}".format,
        "count_AE": "{:.4f}".format, "amount_AE": "{:.4f}".format}))

    train_data = df[df[SPLIT_YEAR_COL] <= train_end].reset_index(drop=True)
    test_data = df[df[SPLIT_YEAR_COL] > train_end].reset_index(drop=True)

    log_print("\nSplit summary:")
    log_print(pd.DataFrame([_split_summary("train", train_data), _split_summary("test", test_data)]).to_string(index=False))
    return train_data, test_data


def explore_ae(df, segment_cols=None, alpha=0.05):
    """Log count and amount A/E by segment, with a Poisson CI on the count A/E (run on train data only)."""
    _section(f"Exploratory analysis: A/E vs {EXPECTED_TABLE} by segment")
    segment_cols = [c for c in (PIVOT_INDEX_COLS if segment_cols is None else segment_cols) if c in df.columns]
    z = float(norm.ppf(1 - alpha / 2))
    total_ae = df[COUNT_RESPONSE].sum() / df[COUNT_OFFSET_COL].sum()
    log_print(f"Overall: {len(df):,} cells | deaths {df[COUNT_RESPONSE].sum():,.0f} | expected "
              f"{df[COUNT_OFFSET_COL].sum():,.1f} | count A/E {total_ae:.4f} | amount A/E "
              f"{df[AMOUNT_RESPONSE].sum() / df[AMOUNT_OFFSET_COL].sum():.4f}")
    for col in segment_cols:
        t = df.groupby(col, observed=True).agg(
            cells=(COUNT_RESPONSE, "size"),
            deaths=(COUNT_RESPONSE, "sum"),
            expected_deaths=(COUNT_OFFSET_COL, "sum"),
            claim_amount=(AMOUNT_RESPONSE, "sum"),
            expected_amount=(AMOUNT_OFFSET_COL, "sum"),
        )
        t["count_AE"] = t["deaths"] / t["expected_deaths"]
        half = z * np.sqrt(t["deaths"]) / t["expected_deaths"]
        t["AE_ci_lower"], t["AE_ci_upper"] = t["count_AE"] - half, t["count_AE"] + half
        t["amount_AE"] = t["claim_amount"] / t["expected_amount"]
        t["vs_overall"] = np.where((t["AE_ci_lower"] > total_ae) | (t["AE_ci_upper"] < total_ae), "*", "")
        t = t.drop(columns=["claim_amount", "expected_amount"])
        log_print(f"\nA/E by {col} (* = count A/E CI excludes the overall {total_ae:.4f}):")
        log_print(t.to_string(formatters={
            "deaths": "{:,.0f}".format, "expected_deaths": "{:,.1f}".format,
            "count_AE": "{:.4f}".format, "AE_ci_lower": "{:.4f}".format, "AE_ci_upper": "{:.4f}".format,
            "amount_AE": "{:.4f}".format}))


def calc_vif(df, formula):
    """Log the variance inflation factor of each design column of the formula (multicollinearity check)."""
    _section("VIF (Variance Inflation Factor)")
    X = patsy.dmatrix(formula.split("~", 1)[1], data=df, return_type="dataframe")
    X = X.drop(columns=[c for c in X.columns if c == "Intercept"])
    keep = X.std().to_numpy() > 0
    corr = np.corrcoef(X.loc[:, keep].to_numpy(dtype=float), rowvar=False)
    vif = np.full(X.shape[1], np.inf)
    vif[keep] = np.diag(np.linalg.pinv(corr))

    vif_data = pd.DataFrame({"Factor": X.columns, "VIF": vif})
    vif_data = vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)

    n_high = int((vif_data["VIF"] > 5).sum())
    log_print(vif_data.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log_print(f"factors with VIF > 5: {n_high}", "warning" if n_high else None)
    return None


def _fit_glm(model, scale=None, start_params=None):
    """Fit a GLM by Newton-Raphson, falling back to IRLS (pinv) if it does not converge or gives non-finite SEs."""
    if start_params is None:
        start_params = np.zeros(len(model.exog_names))
        if "Intercept" in model.exog_names:
            offset = model.offset if getattr(model, "offset", None) is not None else np.zeros(len(model.endog))
            w = model.var_weights
            start_params[model.exog_names.index("Intercept")] = np.log(np.sum(w * model.endog) / np.sum(w * np.exp(offset)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(method="newton", start_params=start_params, maxiter=100, scale=scale, disp=0)
        if result.mle_retvals.get("converged") and np.all(np.isfinite(result.params)) and np.all(np.isfinite(result.bse)):
            return result
    except (np.linalg.LinAlgError, ValueError, OverflowError):
        pass
    log_print("Newton fit did not converge cleanly (e.g. aliased columns): refitting with IRLS (pinv)", "warning")
    return model.fit(scale=scale, wls_method="pinv")

def _formula_columns(formula, df):
    """Data columns used on the right-hand side of a formula."""
    rhs = formula.split("~", 1)[1]
    return [c for c in df.columns if re.search(rf"(?<![\w]){re.escape(c)}(?![\w])", rhs)]


def _collapse_cells(df, formula, offset_col):
    """Sum response and offset over the columns the formula does not use (exact for a Poisson GLM)."""
    response = formula.split("~", 1)[0].strip()
    keys = _formula_columns(formula, df)
    if not keys:
        return df[[response, offset_col]].sum().to_frame().T
    return df.groupby(keys, observed=True)[[response, offset_col]].sum().reset_index()


def fit_poisson_glm(df, formula, offset_col, collapse=True):
    """Fit a Poisson log-link GLM with a log(offset_col) offset, on collapsed cells by default (same coefficients, less
    memory).
    """
    _section(f"Fit Poisson: {formula}")
    data = _collapse_cells(df, formula, offset_col) if collapse else df
    if collapse:
        log_print(f"fit on {len(data):,} collapsed cells (from {len(df):,}; identical coefficients)")
    model = smf.glm(formula=formula, data=data, offset=np.log(data[offset_col]), family=sm.families.Poisson())
    result = _fit_glm(model)
    log_print(result.summary())
    return result


def fit_negative_binomial_glm(df, formula, offset_col, alpha_bounds=(1e-8, 10.0)):
    """Fit an NB2 count GLM with a log(offset_col) offset, alpha by profile likelihood, and log the test against
    Poisson.
    """
    _section(f"Fit Negative Binomial: {formula}")
    offset = np.log(df[offset_col])
    start_fit = _fit_glm(smf.glm(formula=formula, data=df, offset=offset, family=sm.families.NegativeBinomial()))

    def _fit(alpha):
        """NB GLM at a given alpha."""
        return _fit_glm(smf.glm(formula=formula, data=df, offset=offset, family=sm.families.NegativeBinomial(alpha=alpha)),
                        start_params=start_fit.params.to_numpy())

    cache = {}

    def _llf(log_alpha):
        """Negative log-likelihood of the NB GLM at exp(log_alpha)."""
        key = round(float(log_alpha), 10)
        if key not in cache:
            cache[key] = float(_fit(np.exp(key)).llf)
        return cache[key]

    lo, hi = np.log(alpha_bounds[0]), np.log(alpha_bounds[1])
    opt = minimize_scalar(lambda la: -_llf(la), bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    log_alpha_hat = float(opt.x) if -opt.fun > _llf(lo) else lo          # boundary: alpha -> 0 (Poisson)
    alpha_hat = float(np.exp(log_alpha_hat))
    llf_nb = _llf(log_alpha_hat)

    drop = float(chi2.ppf(0.95, 1)) / 2
    target = lambda la: _llf(la) - (llf_nb - drop)
    ci_lo = alpha_bounds[0] if target(lo) >= 0 else float(np.exp(brentq(target, lo, log_alpha_hat)))
    ci_hi = alpha_bounds[1] if target(hi) >= 0 else float(np.exp(brentq(target, log_alpha_hat, hi)))

    result = _fit(alpha_hat)
    result.nb_alpha, result.nb_alpha_ci, result.extra_params = alpha_hat, (ci_lo, ci_hi), 1
    log_print(result.summary())
    llf_pois = _llf(lo)
    k_pois = float(result.df_model) + 1
    aic_pois, aic_nb = 2 * k_pois - 2 * llf_pois, 2 * (k_pois + 1) - 2 * llf_nb
    lr = max(2 * (llf_nb - llf_pois), 0.0)
    p_lr = 0.5 * float(chi2.sf(lr, 1)) if lr > 1e-6 else 0.5
    includes_zero = ci_lo <= alpha_bounds[0] * 1.001
    log_print(f"\nNB2 alpha (extra-Poisson variation): {alpha_hat:.6f}  (95% profile CI "
              f"{'0' if includes_zero else f'{ci_lo:.4g}'} - {ci_hi:.4g}"
              f"{'; includes 0, i.e. consistent with Poisson' if includes_zero else ''})")
    log_print(f"Log-likelihood: Poisson {llf_pois:,.2f} | NB {llf_nb:,.2f}")
    log_print(f"AIC:            Poisson {aic_pois:,.1f} | NB {aic_nb:,.1f}  (lower is better; NB has 1 extra parameter)")
    log_print(f"LR test NB vs Poisson: LR = {lr:.3f}, p = {p_lr:.4f} (boundary-corrected)  -> "
              + ("NB fits significantly better: evidence of overdispersion." if p_lr < 0.05
                 else "no evidence NB is needed; Poisson is adequate."))
    return result


def coefficient_table(result):
    """Coefficients with multipliers exp(coef), standard errors, p-values and 95% CI multipliers."""
    ci = result.conf_int()
    return pd.DataFrame({
        "coef": result.params,
        "multiplier": np.exp(result.params),
        "se": result.bse,
        "p_value": result.pvalues,
        "multiplier_ci_lower": np.exp(ci[0]),
        "multiplier_ci_upper": np.exp(ci[1]),
    })


def _feature_term(df, feature):
    """Formula term for a field: linear if numeric, categorical otherwise."""
    if pd.api.types.is_numeric_dtype(df[feature]):
        return feature if re.fullmatch(r"\w+", feature) else f'Q("{feature}")'
    return f'C(Q("{feature}"))'


def _term_uses(term, feature):
    """True if a formula term uses this field."""
    return feature in [t.strip() for t in term.split(":")] or f'"{feature}"' in term or f"C({feature})" in term


def _poisson_llf(result, df, offset_col=COUNT_OFFSET_COL):
    """Poisson log-likelihood of a count model on df."""
    mu = predict_factor(result, df) * df[offset_col].to_numpy(dtype=float)
    return float(sm.families.Poisson().loglike(df[COUNT_RESPONSE].to_numpy(dtype=float), mu, scale=1.0))


def feature_importance(train_data, test_data=None, features=None, base_formula=FORMULA_COUNT,
                       offset_col=COUNT_OFFSET_COL):
    """Log, for each field, the train AIC and test log-likelihood gain from adding it to (or the cost of removing it
    from) the base Poisson model.
    """
    _section(f"Feature importance (Poisson GLM, A/E vs {EXPECTED_TABLE})")
    features = list(PIVOT_INDEX_COLS if features is None else features)
    response, rhs = [x.strip() for x in base_formula.split("~", 1)]
    base_terms = [t.strip() for t in rhs.split("+") if t.strip()]

    def _fit(formula):
        """NB GLM at a given alpha."""
        data = _collapse_cells(train_data, formula, offset_col)
        res = _fit_glm(smf.glm(formula, data=data, offset=np.log(data[offset_col]), family=sm.families.Poisson()))
        k = float(res.df_model) + 1
        return res, 2 * k - 2 * _poisson_llf(res, train_data, offset_col), k

    base, base_aic, base_k = _fit(base_formula)
    base_test_ll = _poisson_llf(base, test_data, offset_col) if test_data is not None else None
    log_print(f"Base model: {base_formula} | AIC {base_aic:,.1f} | {len(train_data):,} train cells")

    rows = []
    for f in features:
        if f not in train_data.columns:
            log_print(f"{f}: not in the data, skipped", "warning")
            continue
        row = {"feature": f, "in model": "", "AIC gain": float("nan"), "extra params": float("nan"),
               "test log-lik gain": float("nan")}
        try:
            in_model = any(_term_uses(t, f) for t in base_terms)
            if in_model:
                kept = [t for t in base_terms if not _term_uses(t, f)] or ["1"]
                (small, small_aic, small_k), (big, big_aic, big_k) = _fit(f"{response} ~ {' + '.join(kept)}"), (base, base_aic, base_k)
            else:
                (small, small_aic, small_k), (big, big_aic, big_k) = (base, base_aic, base_k), _fit(f"{base_formula} + {_feature_term(train_data, f)}")
            row["in model"] = "yes" if in_model else ""
            row["AIC gain"] = small_aic - big_aic
            row["extra params"] = big_k - small_k

            if test_data is not None:
                row["test log-lik gain"] = (base_test_ll - _poisson_llf(small, test_data, offset_col)) if in_model \
                    else (_poisson_llf(big, test_data, offset_col) - base_test_ll)
        except Exception as exc:        # one awkward field should not stop the ranking
            log_print(f"{f}: failed ({exc.__class__.__name__}: {str(exc)[:80]})", "warning")
        rows.append(row)

    table = pd.DataFrame(rows).set_index("feature").sort_values("AIC gain", ascending=False)
    shown = table.copy()
    for c in ["AIC gain", "test log-lik gain"]:
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else f"{v:,.1f}")
    shown["extra params"] = shown["extra params"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    log_print(shown.to_string())
    log_print("Positive = better. AIC gain > 10 is strong; a positive test log-lik gain means it also helps on the test years.")
    return None

class TreeCountModel:
    """Fitted sklearn tree ensemble that predicts the count mortality factor, used like the count GLMs."""

    def __init__(self, estimator, features, kind, params):
        self.estimator, self.features, self.kind, self.params = estimator, list(features), kind, dict(params)

    def predict_factor(self, df):
        """Predicted count mortality factor vs the expected table."""
        return self.estimator.predict(_tree_matrix(df, self.features))

    def __repr__(self):
        return f"TreeCountModel({self.kind}, features={self.features}, params={self.params})"


def _tree_matrix(df, features):
    """Feature matrix for the trees: categoricals as their category codes, numerics as is."""
    cols = []
    for f in features:
        s = df[f]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy().astype(float)
            codes[codes < 0] = np.nan
            cols.append(codes)
        else:
            cols.append(s.to_numpy(dtype=float))
    return np.column_stack(cols)


def _nominal_mask(df, features):
    """True for unordered categoricals, which get native categorical splits in gradient boosting."""
    return np.array([isinstance(df[f].dtype, pd.CategoricalDtype) and not df[f].cat.ordered for f in features])


def _tree_target(df, offset_col):
    """Tree target (cell A/E) and sample weights (expected deaths)."""
    w = df[offset_col].to_numpy(dtype=float)
    return df[COUNT_RESPONSE].to_numpy(dtype=float) / w, w


def fit_random_forest(df, features=None, offset_col=COUNT_OFFSET_COL, n_estimators=200, min_samples_leaf=25,
                      max_features=0.5, max_samples=0.5, criterion="poisson", seed=42, n_jobs=-1):
    """Random forest with a Poisson criterion on the cell A/E, weighted by expected deaths."""
    features = list(TREE_FEATURES if features is None else features)
    params = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features=max_features,
                  max_samples=max_samples, criterion=criterion)
    _section(f"Fit Random Forest (count A/E): {params}")
    y, w = _tree_target(df, offset_col)
    est = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
    est.fit(_tree_matrix(df, features), y, sample_weight=w)
    model = TreeCountModel(est, features, "RandomForest", params)
    _log_tree_fit(model, df, offset_col)
    return model


def fit_gradient_boosting(df, features=None, offset_col=COUNT_OFFSET_COL, learning_rate=0.1, max_iter=1500,
                          max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, seed=42):
    """Histogram gradient boosting with a Poisson loss on the cell A/E, weighted by expected deaths."""
    features = list(TREE_FEATURES if features is None else features)
    params = dict(learning_rate=learning_rate, max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
                  min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization)
    _section(f"Fit Gradient Boosting (Poisson loss, count A/E): {params}")
    est = _make_gbm(df, features, seed, **params)
    y, w = _tree_target(df, offset_col)
    est.fit(_tree_matrix(df, features), y, sample_weight=w)
    model = TreeCountModel(est, features, "GradientBoosting", params)
    _log_tree_fit(model, df, offset_col)
    return model


def _make_gbm(df, features, seed, **params):
    """Unfitted HistGradientBoostingRegressor with the Poisson loss and native categorical splits."""
    return HistGradientBoostingRegressor(loss="poisson", early_stopping=False, random_state=seed,
                                         categorical_features=_nominal_mask(df, features), **params)


def _log_tree_fit(model, df, offset_col):
    """Log the cells, features and train A/E of a fitted tree model."""
    mu = predict_factor(model, df) * df[offset_col].to_numpy()
    y = df[COUNT_RESPONSE].to_numpy()
    log_print(f"cells: {len(df):,} | features: {', '.join(model.features)}")
    log_print(f"train deaths: actual {y.sum():,.0f} | predicted {mu.sum():,.1f} | A/E {y.sum() / mu.sum():.4f}")


def tune_tree_model(kind, train_data, param_grid=None, valid_years=1, features=None, offset_col=COUNT_OFFSET_COL,
                    seed=42):
    """Pick tree hyper-parameters (and GBM rounds) by Poisson deviance on the last valid_years train year(s), never the
    test years.
    """
    features = list(TREE_FEATURES if features is None else features)
    kind = kind.lower()
    if kind not in ("rf", "gbm"):
        raise ValueError('kind must be "rf" or "gbm"')
    if param_grid is None:
        param_grid = ({"min_samples_leaf": [10, 25, 100], "max_features": [0.5, 1.0]} if kind == "rf"
                      else {"max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [50, 200]})
    last = int(train_data[SPLIT_YEAR_COL].max())
    fit_df = train_data[train_data[SPLIT_YEAR_COL] <= last - valid_years]
    val_df = train_data[train_data[SPLIT_YEAR_COL] > last - valid_years]
    _section(f"Tune {'Random Forest' if kind == 'rf' else 'Gradient Boosting'}: fit {SPLIT_YEAR_COL} "
             f"<= {last - valid_years}, validate {last - valid_years + 1}-{last}")

    X_fit, X_val = _tree_matrix(fit_df, features), _tree_matrix(val_df, features)
    y_fit, w_fit = _tree_target(fit_df, offset_col)
    e_val, d_val = val_df[offset_col].to_numpy(dtype=float), val_df[COUNT_RESPONSE].to_numpy(dtype=float)
    poisson = sm.families.Poisson()

    keys = list(param_grid)
    combos = [dict(zip(keys, vals)) for vals in np.array(np.meshgrid(*[param_grid[k] for k in keys]), dtype=object).T.reshape(-1, len(keys))]
    rows = []
    for params in combos:
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        if kind == "rf":
            est = RandomForestRegressor(n_estimators=100, max_samples=0.5, criterion="poisson", random_state=seed,
                                        n_jobs=-1, **params).fit(X_fit, y_fit, sample_weight=w_fit)
            mu = est.predict(X_val) * e_val
            best = dict(params)
        else:
            gbm_params = dict(dict(learning_rate=0.1, max_iter=2000, l2_regularization=1.0), **params)
            est = _make_gbm(fit_df, features, seed, **gbm_params).fit(X_fit, y_fit, sample_weight=w_fit)
            best_dev, n_best, mu = np.inf, 0, None
            for i, p in enumerate(est.staged_predict(X_val), start=1):     # validation deviance after each round
                dev = poisson.deviance(d_val, p * e_val)
                if dev < best_dev:
                    best_dev, n_best, mu = dev, i, p * e_val
            if n_best == gbm_params["max_iter"]:
                log_print(f"{params}: best round = max_iter ({n_best}); raise max_iter or learning_rate", "warning")
            best = dict(gbm_params, max_iter=n_best)
        rows.append({**best, "valid_deviance_per_cell": poisson.deviance(d_val, mu) / len(val_df),
                     "valid_AP": d_val.sum() / mu.sum(), "valid_auc": _auc(d_val, mu, e_val)})

    table = pd.DataFrame(rows).sort_values("valid_deviance_per_cell").reset_index(drop=True)
    log_print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in table.iloc[0].items()
            if k not in ("valid_deviance_per_cell", "valid_AP", "valid_auc")}
    int_keys = ("max_iter", "max_leaf_nodes", "min_samples_leaf", "n_estimators", "max_depth")
    best = {k: (int(v) if k in int_keys and isinstance(v, float) and v.is_integer() else v) for k, v in best.items()}
    log_print(f"Best parameters: {best}")
    return best


PREDICT_CHUNK = 200_000   # rows per GLM predict() call: bounds the memory of the design matrix on large cell sets


def _chunks(n, size=PREDICT_CHUNK):
    """Row slices of at most size rows."""
    return [slice(i, min(i + size, n)) for i in range(0, n, size)] or [slice(0, 0)]


def predict_factor(model, df):
    """Predicted count mortality factor vs the expected table."""
    if isinstance(model, TreeCountModel):
        return np.asarray(model.predict_factor(df), dtype=float)
    return np.concatenate([np.asarray(model.predict(df.iloc[s], offset=np.zeros(s.stop - s.start)), dtype=float)
                           for s in _chunks(len(df))])


def predict_deaths(model, df, offset_col=COUNT_OFFSET_COL):
    """Predicted deaths = mortality factor x expected deaths."""
    return predict_factor(model, df) * df[offset_col].to_numpy(dtype=float)


def _model_label(model):
    """Short label for a model, e.g. 'GLM Poisson' or 'RandomForest'."""
    if isinstance(model, TreeCountModel):
        return model.kind
    return f"GLM {model.model.family.__class__.__name__}"


def _n_params(model):
    """Number of fitted parameters (None for tree models)."""
    if isinstance(model, TreeCountModel):
        return None
    return float(model.df_model) + 1 + getattr(model, "extra_params", 0)


def _family(model):
    """The model's own likelihood family: NB for the NB GLM, Poisson otherwise."""
    if isinstance(model, TreeCountModel):
        return sm.families.Poisson()
    return model.model.family


def _design_matrix(model_result, df):
    """Design matrix of a formula-fitted statsmodels result on new data."""
    data = model_result.model.data
    spec = getattr(data, "design_info", None) or getattr(data, "model_spec", None)
    if spec is None:
        raise AttributeError("cannot rebuild the design matrix for this model")
    if hasattr(spec, "get_model_matrix"):                  # formulaic ModelSpec
        X = spec.get_model_matrix(df)
    else:                                                  # patsy DesignInfo
        X = patsy.dmatrix(spec, df, return_type="dataframe")
    if hasattr(X, "columns") and all(c in X.columns for c in model_result.params.index):
        X = X[list(model_result.params.index)]
    return np.asarray(X, dtype=float)


def _total_prediction_se(model, df, mu):
    """Standard error of total predicted deaths from parameter uncertainty (delta method; None for trees)."""
    if isinstance(model, TreeCountModel):
        return None
    try:
        beta = np.asarray(model.params, dtype=float)
        g, check = np.zeros(len(beta)), 0.0
        for s in _chunks(len(df)):                                    # g = X' mu, built in chunks
            X = _design_matrix(model, df.iloc[s])
            if X.shape[1] != len(beta):
                return None
            offset = np.log(df[COUNT_OFFSET_COL].to_numpy(dtype=float)[s])
            check += np.exp(X @ beta + offset).sum()
            g += X.T @ mu[s]
        if not np.isclose(check, mu.sum(), rtol=1e-6):                # guards against column order / coding mismatch
            return None
        cov = np.nan_to_num(np.asarray(model.cov_params(), dtype=float))  # aliased columns -> 0
        return float(np.sqrt(max(g @ cov @ g, 0.0)))
    except Exception:
        return None


def _auc(actual, predicted, exposure):
    """Exposure-weighted AUC (concordance) of predicted A/E: the probability that a random death (or claim dollar)
    sits in a cell with a higher predicted factor (predicted / expected) than a random unit of expected exposure,
    with ties counted as 1/2. 0.5 = no ranking power beyond the expected table, 1.0 = perfect ranking.
    Equals (1 + Gini) / 2 for the ordered Lorenz Gini used before; tied factors are pooled so ties score 1/2.
    """
    actual, predicted, exposure = (np.asarray(a, dtype=float) for a in (actual, predicted, exposure))
    factor = predicted / exposure
    uniq, inv = np.unique(factor, return_inverse=True)                # ascending factor; tied cells pooled
    w_exp = np.bincount(inv, weights=exposure, minlength=len(uniq))
    w_act = np.bincount(inv, weights=actual, minlength=len(uniq))
    x = np.r_[0.0, np.cumsum(w_exp) / w_exp.sum()]
    y = np.r_[0.0, np.cumsum(w_act) / w_act.sum()]
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))   # area under the ordered Lorenz curve
    return 1 - area


def ap_by_segment(df, model, segment_cols=None):
    """Actual / predicted deaths by segment, with a z-score per level (|z| > 2 flagged)."""
    segment_cols = [c for c in (AP_SEGMENT_COLS if segment_cols is None else segment_cols) if c in df.columns]
    work = df.copy()
    work["_mu"] = predict_deaths(model, df)
    family = _family(model)

    tables = {}
    for col in segment_cols:
        rows = []
        for level, g in work.groupby(col, observed=True):
            mu_g = g["_mu"].to_numpy()
            actual, predicted = g[COUNT_RESPONSE].sum(), mu_g.sum()
            se = _total_prediction_se(model, g, mu_g)
            var = float(np.sum(family.variance(mu_g))) + (se ** 2 if se is not None else 0.0)
            rows.append({
                col: level,
                "cells": len(g),
                "actual_deaths": actual,
                "predicted_deaths": predicted,
                "expected_deaths": g[COUNT_OFFSET_COL].sum(),
                "AP": _safe_ratio(actual, predicted),
                "z": (actual - predicted) / np.sqrt(var) if var > 0 else float("nan"),
            })
        table = pd.DataFrame(rows).set_index(col)
        table["flag"] = np.where(table["z"].abs() > 2, "*", "")
        tables[col] = table
    return tables


def score_train_test(model, train_data, test_data, alpha=0.05, segment_cols=None):
    """Score a count model on train and test (A/E, AIC, log-likelihood, dispersion, deviance, AUC) and return the
    metrics as a dict.
    """
    label = _model_label(model)
    k = _n_params(model)
    family = _family(model)
    z_crit = float(norm.ppf(1 - alpha / 2))

    metrics = {"model": label, "parameters": k}
    for split, data in {"train": train_data, "test": test_data}.items():
        _section(f"Score {label} on {split.upper()} ({'in-sample' if split == 'train' else 'out-of-time'})")
        mu = predict_deaths(model, data)
        y = data[COUNT_RESPONSE].to_numpy(dtype=float)
        e = data[COUNT_OFFSET_COL].to_numpy(dtype=float)
        n = len(data)
        df_resid = n - k if (split == "train" and k is not None) else n

        actual, predicted = y.sum(), mu.sum()
        se_total = _total_prediction_se(model, data, mu)
        log_likelihood = float(family.loglike(y, mu, scale=1.0))
        aic = 2 * k - 2 * log_likelihood if k is not None else float("nan")
        dispersion = float(np.sum((y - mu) ** 2 / family.variance(mu))) / df_resid
        poisson_deviance = float(sm.families.Poisson().deviance(y, mu))
        auc = _auc(y, mu, e)
        noise = float(np.sum(family.variance(mu)))
        z_gap = (actual - predicted) / np.sqrt((se_total or 0.0) ** 2 + noise)

        log_print(f"--- {split.upper()} ({SPLIT_YEAR_COL} {data[SPLIT_YEAR_COL].min()}-{data[SPLIT_YEAR_COL].max()}, {n:,} cells) ---")
        log_print(f"  1. A/E (E = model prediction):    {actual / predicted:.4f}")
        log_print(f"  2. AIC:                           {'n/a' if k is None else f'{aic:,.1f}'}")
        log_print(f"  3. Avg log-likelihood per cell:   {log_likelihood / n:.4f}")
        log_print(f"  4. Dispersion (Pearson):          {dispersion:.3f}")
        log_print(f"  5. Poisson deviance per cell:     {poisson_deviance / n:.4f}")
        log_print(f"  6. AUC (exposure-weighted):       {auc:.4f}")
        log_print("")

        result = {
            "cells": n,
            "actual_over_predicted": actual / predicted,
            "aic": aic,
            "avg_log_likelihood": log_likelihood / n,
            "dispersion": dispersion,
            "poisson_deviance_per_cell": poisson_deviance / n,
            "auc": auc,
            "log_likelihood": log_likelihood,
            "resid_df": df_resid,
            "gap_deaths": actual - predicted,
            "z_gap": z_gap,
            "actual_deaths": actual,
            "predicted_deaths": predicted,
            "predicted_ci_lower": predicted - z_crit * se_total if se_total is not None else float("nan"),
            "predicted_ci_upper": predicted + z_crit * se_total if se_total is not None else float("nan"),
            "expected_deaths": e.sum(),
            "actual_over_expected": actual / e.sum(),
        }
        metrics.update({f"{split}_{name}": value for name, value in result.items()})

    metrics["test_ap_by_segment"] = ap_by_segment(test_data, model, segment_cols)
    return metrics


def _pick_best(values, rule):
    """Name of the best model on a row under rule ('min', 'max', 'near1', 'absmin'), or 'tie'."""
    vals = {k: v for k, v in values.items() if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}
    if rule is None or len(vals) < 2:
        return ""
    key = {"min": lambda k: vals[k], "max": lambda k: -vals[k],
           "near1": lambda k: abs(vals[k] - 1), "absmin": lambda k: abs(vals[k])}[rule]
    ranked = sorted(vals, key=key)
    return "tie" if key(ranked[0]) == key(ranked[1]) else ranked[0]


def compare_scores(scores):
    """Log and return the score_train_test() results of several count models side by side, with the best model per row."""
    _section("Compare count model scores")
    names = list(scores)
    rows_spec = [   # (section, label, metrics key, number format, best rule)
        ("Model", "Type", "model", None, None),
        ("Model", "Parameters", "parameters", "{:.0f}", None),
        ("Train", "AIC", "train_aic", "{:,.1f}", "min"),
        ("Test", "A/E", "test_actual_over_predicted", "{:.4f}", "near1"),
        ("Test", "z (actual vs predicted)", "test_z_gap", "{:+.2f}", "absmin"),
        ("Test", "Avg log-likelihood per cell", "test_avg_log_likelihood", "{:.4f}", "max"),
        ("Test", "Poisson deviance per cell", "test_poisson_deviance_per_cell", "{:.4f}", "min"),
        ("Test", "AUC", "test_auc", "{:.4f}", "max"),
    ]

    rows, index = [], []
    for section, label, key, fmt, rule in rows_spec:
        raw, shown = {}, {}
        for n in names:
            v = scores[n].get(key)
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            raw[n] = v
            shown[n] = "" if v is None else (fmt.format(v) if fmt else str(v))
        index.append((section, label))
        rows.append({**shown, "best": _pick_best(raw, rule)})

    levels = []
    for n in names:
        for col, table in (scores[n].get("test_ap_by_segment") or {}).items():
            levels += [(col, lv) for lv in table.index if (col, lv) not in levels]
    for col, level in levels:
        raw, shown = {}, {}
        for n in names:
            table = (scores[n].get("test_ap_by_segment") or {}).get(col)
            if table is None or level not in table.index:
                raw[n], shown[n] = None, ""
                continue
            ap, z = float(table.at[level, "AP"]), float(table.at[level, "z"])
            raw[n], shown[n] = ap, f"{ap:.4f} ({z:+.2f}){' *' if abs(z) > 2 else ''}"
        index.append(("Test A/E by segment", f"{col} = {level}"))
        rows.append({**shown, "best": _pick_best(raw, "near1")})

    table = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["section", "metric"]))
    log_print(table.to_string())
    return table


def plot_one_way(models, df, feature, filepath=None):
    """A/E (count basis) by the levels of one feature: actual A/E (2015 VBT) and each model's predicted A/E,
    with policies exposed as bars. models = {label: fitted model or Pred_Deaths_* column name}."""
    t = df.groupby(feature, observed=True)[[COUNT_RESPONSE, COUNT_OFFSET_COL, "Policies_Exposed"]].sum()
    for name, model in models.items():
        t[name] = pd.Series(_model_prediction(model, df, "count"), index=df.index).groupby(df[feature], observed=True).sum()
    labels = [str(v) for v in t.index]
    x = np.arange(len(t))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax2 = ax.twinx()
    ax2.bar(x, t["Policies_Exposed"] / 1e6, color="lightgrey", alpha=0.6)
    ax2.set_ylabel("Exposure (million policy-years)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(x, t[COUNT_RESPONSE] / t[COUNT_OFFSET_COL], "ko-", lw=2, label="2015 VBT")
    for i, name in enumerate(models):
        ax.plot(x, t[name] / t[COUNT_OFFSET_COL], "o--", color=f"C{i}", label=name)
    ax.axhline(1.0, color="grey", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("A/E ratio")
    ax.set_title(f"A/E Count Basis by {feature}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if filepath:
        fig.savefig(filepath, dpi=120)
        log_print(f"One-way plot saved to: {filepath}")
    plt.show()


def permutation_importance(models, df, features=None, n_repeats=2, seed=42):
    """Rise in Poisson deviance per cell when each feature is shuffled, for each model."""
    _section(f"Permutation importance (rise in Poisson deviance per cell, {n_repeats} shuffles)")
    features = list(TREE_FEATURES if features is None else features)
    rng = np.random.default_rng(seed)
    y = df[COUNT_RESPONSE].to_numpy(dtype=float)
    poisson = sm.families.Poisson()
    out = {}
    for name, model in models.items():
        base = poisson.deviance(y, predict_deaths(model, df))
        gains = {}
        for f in features:
            rises = []
            for _ in range(n_repeats):
                shuffled = df.copy()
                shuffled[f] = df[f].to_numpy()[rng.permutation(len(df))]
                if isinstance(df[f].dtype, pd.CategoricalDtype):
                    shuffled[f] = pd.Categorical(shuffled[f], categories=df[f].cat.categories, ordered=df[f].cat.ordered)
                rises.append(poisson.deviance(y, predict_deaths(model, shuffled)) - base)
            gains[f] = float(np.mean(rises)) / base
        out[name] = pd.Series(gains)
    table = pd.DataFrame(out).sort_values(list(models)[0], ascending=False)
    log_print(table.to_string(float_format=lambda v: f"{v:.2%}"))
    return table

def _log_base_severity(df, fallback=None):
    """log(expected $ per expected death), with fallback where it cannot be computed."""
    with np.errstate(divide="ignore", invalid="ignore"):
        base = np.log(df[AMOUNT_OFFSET_COL].to_numpy(dtype=float) / df[COUNT_OFFSET_COL].to_numpy(dtype=float))
    if fallback is not None:
        base = np.where(np.isfinite(base), base, fallback)
    return base


def fit_severity_model_gamma(df, factors=MODEL_FACTORS, use_base_offset=True):
    """Gamma GLM on claim $ per death (weights = deaths), with the expected $ per death as offset by default; returns
    (data, result).
    """
    title = "with base-severity offset" if use_base_offset else "no offset"
    _section(f"PART 2: GAMMA CLAIM SEVERITY MODEL (log link, {title})")
    formula = f"Severity ~ {factors}"
    log_print(f"Formula: {formula}")

    keep = (df[COUNT_RESPONSE] > 0) & (df[AMOUNT_RESPONSE] > 0)
    n_no_amount = int(((df[COUNT_RESPONSE] > 0) & (df[AMOUNT_RESPONSE] <= 0)).sum())
    sev = df[keep].copy()
    sev["Severity"] = sev[AMOUNT_RESPONSE] / sev[COUNT_RESPONSE]
    weights = sev[COUNT_RESPONSE].astype(float)
    log_print(f"Cells in severity fit: {len(sev):,} | deaths: {weights.sum():,.0f}")
    log_print(f"Dropped: {n_no_amount:,} cells with deaths but $0 claim amount")

    offset = None
    if use_base_offset:
        sev["log_base_sev"] = _log_base_severity(sev)
        offset = sev["log_base_sev"]

    res = _fit_glm(smf.glm(formula, data=sev, family=sm.families.Gamma(link=sm.families.links.Log()),
                           var_weights=weights, offset=offset), scale="X2")
    res.severity_type = "gamma"
    res.use_base_offset = use_base_offset
    res.severity_factors = factors
    if use_base_offset:
        res.base_offset_fallback = float(np.average(sev["log_base_sev"], weights=weights))
    log_print(res.summary())

    phi = res.scale
    log_print(f"Dispersion (phi, Pearson): {phi:.4f}  ->  implied per-death CV: {np.sqrt(phi):.3f}")
    fitted = res.fittedvalues
    log_print(f"Dollar balance (actual / fitted, death-weighted): "
              f"{(weights * sev['Severity']).sum() / (weights * fitted).sum():.4f}")
    if use_base_offset:
        base_sev = np.exp(sev["log_base_sev"])
        log_print(f"Overall severity A/E vs base (death-weighted actual $ / base $): "
                  f"{(weights * sev['Severity']).sum() / (weights * base_sev).sum():.4f}")
    if factors.strip() == "1":
        lo, hi = np.exp(res.conf_int().loc["Intercept"])
        log_print(f"Intercept-only severity factor c = {np.exp(res.params['Intercept']):.4f} "
                  f"(95% CI: {lo:.4f} - {hi:.4f})" + ("  -> CI excludes 1" if (hi < 1 or lo > 1) else "  -> CI includes 1"))
    return sev, res


def _predict_severity(severity_result, df):
    """Predicted mean $ per death, rebuilding the base-severity offset from df."""
    if getattr(severity_result, "use_base_offset", False):
        offset = _log_base_severity(df, fallback=severity_result.base_offset_fallback)
        return np.asarray(severity_result.predict(df, offset=offset), dtype=float)
    return np.asarray(severity_result.predict(df), dtype=float)


def fit_tweedie_glm(df, formula=FORMULA_AMOUNT, offset_col=AMOUNT_OFFSET_COL, var_power=None, power_bounds=(1.05, 1.95)):
    """Tweedie GLM on claim $ with a log(offset_col) offset, estimating the power when var_power is None."""
    _section(f"Fit Tweedie GLM (amount basis): {formula}")
    data = df[df[offset_col] > 0]
    offset = np.log(data[offset_col])

    def _fit(p):
        """NB GLM at a given alpha."""
        model = smf.glm(formula, data=data, offset=offset, family=sm.families.Tweedie(var_power=p, link=sm.families.links.Log()))
        return model, _fit_glm(model, scale="X2")

    if var_power is None:
        model, first = _fit(1.5)
        try:
            var_power = float(model.estimate_tweedie_power(first.fittedvalues.to_numpy(), low=power_bounds[0], high=power_bounds[1]))
            log_print(f"Estimated Tweedie power p = {var_power:.3f} (first fit at p = 1.5)")
        except Exception as exc:
            var_power = 1.5
            log_print(f"Tweedie power estimate failed ({exc.__class__.__name__}); using p = 1.5", "warning")
    _, result = _fit(var_power)
    result.var_power = var_power
    log_print(result.summary())
    log_print(f"Train amount A/E: {data[AMOUNT_RESPONSE].sum() / result.fittedvalues.sum():.4f}")
    return result


def compare_severity_models(train_data, test_data, models):
    """Log and return severity A/E (actual claim $ / predicted claim $ on cells with deaths) and phi for Gamma models."""
    _section("Compare severity models (claim $ per death)")

    def _sev_ae(df, res):
        d = df[(df[COUNT_RESPONSE] > 0) & (df[AMOUNT_RESPONSE] > 0)]
        pred = d[COUNT_RESPONSE].to_numpy(dtype=float) * _predict_severity(res, d)
        return _safe_ratio(d[AMOUNT_RESPONSE].sum(), pred.sum())

    table = pd.DataFrame({
        name: {
            "Factors": "intercept only" if res.severity_factors.strip() == "1" else "all model factors",
            "Parameters": len(res.params),
            "Dispersion (phi)": round(float(res.scale), 4),
            "Train severity A/E": round(_sev_ae(train_data, res), 4),
            "Test severity A/E": round(_sev_ae(test_data, res), 4),
        }
        for name, res in models.items()
    })
    log_print(table.to_string())
    return table


def predict_amount(model, df):
    """Predicted claim $ for a two-part (count, severity) tuple, a Tweedie GLM, or a count model alone."""
    e_amt = df[AMOUNT_OFFSET_COL].to_numpy(dtype=float)
    if isinstance(model, tuple):
        count_model, severity_result = model
        return predict_deaths(count_model, df) * _predict_severity(severity_result, df)
    if not isinstance(model, TreeCountModel) and isinstance(model.model.family, sm.families.Tweedie):
        return np.asarray(model.predict(df, offset=np.zeros(len(df))), dtype=float) * e_amt
    return predict_factor(model, df) * e_amt


def compare_amount_models(train_data, test_data, models, segment_cols=None):
    """Log and return amount A/E (train, test, by segment) and test amount AUC for several amount models."""
    _section("Compare amount model scores (claim $)")
    segment_cols = [c for c in (([SPLIT_YEAR_COL] + COHORT_COLS + ["face_band"]) if segment_cols is None else segment_cols)
                     if c in test_data.columns]
    names = list(models)
    pred_tr = {n: predict_amount(m, train_data) for n, m in models.items()}
    pred_te = {n: predict_amount(m, test_data) for n, m in models.items()}
    a_tr = train_data[AMOUNT_RESPONSE].to_numpy(dtype=float)
    a_te = test_data[AMOUNT_RESPONSE].to_numpy(dtype=float)
    e_te = test_data[AMOUNT_OFFSET_COL].to_numpy(dtype=float)

    rows, index = [], []

    def _add(section, label, values, fmt, rule):
        index.append((section, label))
        rows.append({**{n: ("" if values[n] is None else fmt.format(values[n])) for n in names},
                     "best": _pick_best(values, rule)})

    _add("Train", "Amount A/E", {n: _safe_ratio(a_tr.sum(), pred_tr[n].sum()) for n in names}, "{:.4f}", "near1")
    _add("Test", "Amount A/E", {n: _safe_ratio(a_te.sum(), pred_te[n].sum()) for n in names}, "{:.4f}", "near1")
    _add("Test", "Amount AUC", {n: _auc(a_te, pred_te[n], e_te) for n in names}, "{:.4f}", "max")
    _add("Test", "Amount A/E (2015 VBT, for reference)", {n: _safe_ratio(a_te.sum(), e_te.sum()) for n in names}, "{:.4f}", None)
    for col in segment_cols:
        for level, idx in test_data.groupby(col, observed=True).indices.items():
            _add("Test A/E by segment", f"{col} = {level}",
                 {n: _safe_ratio(a_te[idx].sum(), pred_te[n][idx].sum()) for n in names}, "{:.4f}", "near1")

    table = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["section", "metric"]))
    log_print(table.to_string())
    return table

def _combine_train_test(train_df, test_df):
    """Stack train and test with a 'Split' column."""
    return pd.concat([train_df.assign(Split="TRAIN"), test_df.assign(Split="TEST")], ignore_index=True)


def _col_key(name):
    """Model name as a column-safe key."""
    return re.sub(r"\W+", "_", name).strip("_")


def export_results(train_df, test_df, count_models, amount_models=None, output_dir=OUTPUT_DIR):
    """Write cell-level count and amount predictions (train and test) and all GLM coefficients to output_dir."""
    _section("Export results")
    os.makedirs(output_dir, exist_ok=True)
    combined = _combine_train_test(train_df, test_df)
    log_print(f"Combined {len(train_df):,} train + {len(test_df):,} test cells = {len(combined):,} cells")

    count_out = combined[EXPORT_COLS].copy()
    for name, model in count_models.items():
        count_out[f"Pred_AE_{_col_key(name)}"] = predict_factor(model, combined)
        count_out[f"Pred_Deaths_{_col_key(name)}"] = count_out[f"Pred_AE_{_col_key(name)}"] * combined[COUNT_OFFSET_COL]
    path = os.path.join(output_dir, COUNT_RESULT_FILENAME)
    count_out.to_csv(path, index=False, float_format="%.10g")
    log_print("Count results stored at: " + path)

    coef_tables, seen = [], set()

    def _add_coefs(glm, label):
        if not isinstance(glm, TreeCountModel) and id(glm) not in seen:       # each fitted GLM once
            seen.add(id(glm))
            coef_tables.append(coefficient_table(glm).assign(model=label))

    for name, model in count_models.items():
        _add_coefs(model, name)

    if amount_models:
        amount_out = combined[EXPORT_COLS].copy()
        for name, model in amount_models.items():
            amount_out[f"Pred_Amount_{_col_key(name)}"] = predict_amount(model, combined)
            if isinstance(model, tuple):
                _add_coefs(model[1], f"{name} (severity)")
            elif isinstance(getattr(getattr(model, "model", None), "family", None), sm.families.Tweedie):
                _add_coefs(model, f"{name} (amount)")
        path = os.path.join(output_dir, AMOUNT_RESULT_FILENAME)
        amount_out.to_csv(path, index=False, float_format="%.10g")
        log_print("Amount results stored at: " + path)

    if coef_tables:
        coefs = pd.concat(coef_tables).rename_axis("term").reset_index()
        path = os.path.join(output_dir, COEFFICIENTS_FILENAME)
        coefs[["model", "term"] + [c for c in coefs.columns if c not in ("model", "term")]].to_csv(path, index=False)
        log_print("Coefficients stored at: " + path)
    return None


# ======================================================================================================================
# Assumption-review visuals: A/E (2015 VBT) next to A/E (model) = actual / model predicted
# ======================================================================================================================

FULL_CREDIBILITY_DEATHS = 1082   # limited-fluctuation full credibility: 90% chance actual deaths are within 5% of expected
MIN_CREDIBLE_DEATHS = 50         # fewer deaths than this: 95% CI is about +/-28% or wider, so the cell is greyed out

TRADITIONAL_LABEL = "A/E (2015 VBT)"

_INK, _INK2, _GRID, _BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_DIVERGING = LinearSegmentedColormap.from_list("ap_diverging", ["#0e3d7e", "#6aabf1", "#efefef", "#f08a8b", "#b3191a"])


def poisson_ci(deaths, denominator, alpha=0.05):
    """Exact (Garwood) Poisson confidence interval for deaths / denominator, treating the denominator (VBT expected
    or model predicted deaths) as fixed."""
    d = np.asarray(deaths, dtype=float)
    e = np.asarray(denominator, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.where(d > 0, chi2.ppf(alpha / 2, 2 * np.maximum(d, 1e-9)) / 2, 0.0) / e
        upper = chi2.ppf(1 - alpha / 2, 2 * d + 2) / 2 / e
    return lower, upper


def _ap_denominators(df, models=None, expected_col=COUNT_OFFSET_COL):
    """{label: denominator per cell}: 2015 VBT expected (A/E (2015 VBT)), then each model's prediction.
    A model is a fitted count model or the name of a prediction column already in df, e.g. 'Pred_Deaths_Poisson'
    in the exported count results or 'Pred_Amount_Poisson_x_Gamma' in the amount results, so the charts can be
    redrawn without refitting. expected_col = Expected_Deaths (count basis) or Expected_Amount (amount basis)."""
    out = {TRADITIONAL_LABEL: df[expected_col].to_numpy(dtype=float)}
    for name, model in (models or {}).items():
        basis = "amount" if expected_col == AMOUNT_OFFSET_COL else "count"
        out[f"A/E ({name})"] = _model_prediction(model, df, basis)
    return out


def _basis_cols(basis):
    """(actual column, expected column, unit word) for basis 'count' or 'amount'."""
    if basis == "count":
        return COUNT_RESPONSE, COUNT_OFFSET_COL, "deaths"
    if basis == "amount":
        return AMOUNT_RESPONSE, AMOUNT_OFFSET_COL, "claim $"
    raise ValueError(f"basis must be 'count' or 'amount', not {basis!r}")


def _year_span(df):
    """'2016-2018' style label of the observation years in df."""
    lo, hi = int(df[SPLIT_YEAR_COL].min()), int(df[SPLIT_YEAR_COL].max())
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _style_ax(ax, grid_axis="y"):
    """Recessive axes: no top / right spine, hairline grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BASE)
    ax.tick_params(colors=_INK2, labelsize=9)
    ax.grid(axis=grid_axis, color=_GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save_figure(fig, filepath, what):
    """Save (if a path is given), log and show a figure."""
    if filepath:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
        log_print(f"{what} saved to: {filepath}")
    plt.show()


def _model_prediction(model, df, basis):
    """A model's prediction per cell: a column name already in df, or a fitted model (count model on the count
    basis; count model, (count, severity) tuple or Tweedie GLM on the amount basis)."""
    if isinstance(model, str):
        return df[model].to_numpy(dtype=float)
    return predict_amount(model, df) if basis == "amount" else predict_deaths(model, df)


def plot_ap_boxplot(df, models=None, segment_col="uw_class", box_by=("att_age_band", "duration_band"),
                    min_deaths=MIN_CREDIBLE_DEATHS, alpha=0.05, ylim=None, filepath=None, basis="count"):
    """Figure 2: A/E by segment, A/E (2015 VBT) next to each model's A/E (actual / predicted).

    Per segment and method: a box of the A/E of the box_by sub-cells with at least min_deaths deaths, and a
    diamond with the exact Poisson CI for the segment's overall A/E (filled when the CI excludes 100%).
    Pass test-year data for an out-of-time comparison; ylim=(lo, hi) zooms in past extreme sub-cells. Returns the
    overall A/E table.

    basis="amount" compares claim dollars (actual / VBT expected amount, actual / model predicted amount; models are
    prediction columns such as 'Pred_Amount_Poisson_x_Gamma'). The 50-death filter still uses deaths. The Poisson
    CI applies to death counts only, so on the amount basis diamonds are drawn without CIs.
    """
    actual_col, expected_col, unit = _basis_cols(basis)
    show_ci = basis == "count"
    _section(f"Figure 2: A/E by {segment_col} ({basis} basis), 2015 VBT vs model")
    denoms = _ap_denominators(df, models, expected_col)
    box_by = [c for c in box_by if c in df.columns]
    num_cols = list(dict.fromkeys([actual_col, COUNT_RESPONSE]))
    work = df[[segment_col] + box_by + num_cols].copy()
    for k, (label, d) in enumerate(denoms.items()):
        work[f"_den{k}"] = d
    den_cols = [f"_den{k}" for k in range(len(denoms))]

    overall = work.groupby(segment_col, observed=True)[num_cols + den_cols].sum()
    sub = work.groupby([segment_col] + box_by, observed=True)[num_cols + den_cols].sum()
    sub = sub[sub[COUNT_RESPONSE] >= min_deaths]
    levels = list(overall.index)

    n = len(denoms)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(levels) * max(n, 2) / 2 + 3), 6))
    _style_ax(ax)
    rows = []
    for k, label in enumerate(denoms):
        color, den = _SERIES[k % len(_SERIES)], f"_den{k}"
        pos = np.arange(len(levels)) - 0.4 + width * (k + 0.5)
        box_data = []
        for level in levels:
            s = sub.xs(level, level=segment_col) if level in sub.index.get_level_values(0) else sub.iloc[0:0]
            box_data.append((s[actual_col] / s[den]).to_numpy())
        ax.boxplot(box_data, positions=pos, widths=width * 0.7, patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=to_rgba(color, 0.18), edgecolor=color, lw=1),
                   medianprops=dict(color=color, lw=1.5), whiskerprops=dict(color=color, lw=1),
                   capprops=dict(color=color, lw=1),
                   flierprops=dict(marker="o", ms=3, markerfacecolor=to_rgba(color, 0.5), markeredgecolor="none"))
        ap = overall[actual_col] / overall[den]
        if show_ci:
            lo, hi = poisson_ci(overall[COUNT_RESPONSE], overall[den], alpha)
            excludes = (lo > 1) | (hi < 1)
            ax.errorbar(pos, ap, yerr=[ap - lo, hi - ap], fmt="none", ecolor=_INK, elinewidth=1.5, capsize=4,
                        zorder=4)
        else:
            lo = hi = pd.Series(np.nan, index=ap.index)
            excludes = pd.Series(True, index=ap.index)
        ax.scatter(pos, ap, marker="D", s=55, zorder=5, edgecolors=_INK, linewidths=1.2,
                   facecolors=[color if e else "white" for e in excludes], label=label)
        for level, a, l, h, e in zip(levels, ap, lo, hi, excludes):
            rows.append({segment_col: level, "method": label, "deaths": overall.loc[level, COUNT_RESPONSE],
                         "actual": overall.loc[level, actual_col],
                         "denominator": overall.loc[level, den], "AP": a, "AP_lower": l, "AP_upper": h,
                         "CI_excludes_100": e if show_ci else np.nan,
                         "box_cells": int((sub.index.get_level_values(0) == level).sum())})

    ax.axhline(1.0, color=_INK2, lw=1, ls="--", zorder=1)
    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels([f"{lv}\n{overall.loc[lv, COUNT_RESPONSE]:,.0f} deaths" for lv in levels], fontsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel(f"A/E (actual / expected {unit})", color=_INK2, fontsize=9)
    ax.set_xlabel(segment_col, color=_INK2, fontsize=9)
    if ylim:
        ax.set_ylim(*ylim)

    handles = [Patch(facecolor=to_rgba(_SERIES[k % len(_SERIES)], 0.18), edgecolor=_SERIES[k % len(_SERIES)],
                     label=label) for k, label in enumerate(denoms)]
    if show_ci:
        handles += [Line2D([], [], marker="D", ls="none", markerfacecolor=_INK2, markeredgecolor=_INK,
                           label=f"Overall A/E, {1 - alpha:.0%} CI excludes 100%"),
                    Line2D([], [], marker="D", ls="none", markerfacecolor="white", markeredgecolor=_INK,
                           label=f"Overall A/E, {1 - alpha:.0%} CI includes 100%")]
    else:
        handles += [Line2D([], [], marker="D", ls="none", markerfacecolor=_INK2, markeredgecolor=_INK,
                           label="Overall A/E of the class")]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    box_note = " x ".join(box_by)
    diamond_note = (f"Diamonds: overall A/E with {1 - alpha:.0%} exact Poisson CI" if show_ci
                    else "Diamonds: overall A/E")
    fig.suptitle(f"Figure 2. A/E by {segment_col} ({unit}), {_year_span(df)}: 2015 VBT vs model\n"
                 f"Boxes: A/E of {box_note} cells with {min_deaths}+ deaths. {diamond_note}",
                 x=0.01, ha="left", fontsize=11, color=_INK)
    fig.tight_layout()
    _save_figure(fig, filepath, "Figure 2")

    table = pd.DataFrame(rows)
    log_print(table.to_string(index=False, formatters={
        "deaths": "{:,.0f}".format, "denominator": "{:,.1f}".format, "AP": "{:.4f}".format,
        "AP_lower": "{:.4f}".format, "AP_upper": "{:.4f}".format}))
    return table


def plot_ap_heatmap(df, models=None, row_col="att_age_band", col_col="duration_band", min_deaths=MIN_CREDIBLE_DEATHS,
                    full_credibility=FULL_CREDIBILITY_DEATHS, vmin=0.5, vmax=1.5, filepath=None, basis="count"):
    """Figure 3: A/E heatmap of row_col x col_col, one panel for A/E (2015 VBT) and one per model.

    Diverging colour centred on 100% (blue below, red above; clipped at vmin / vmax). Each cell prints the A/E and
    the deaths. Cells with fewer than min_deaths deaths are greyed out; cells below full_credibility deaths
    (limited-fluctuation standard, 1,082 by default) are hatched as only partly credible. Returns the cell table.

    basis="amount" colours claim-dollar A/E (models = prediction columns such as 'Pred_Amount_Poisson_x_Gamma');
    the printed count and the credibility greying / hatching still use deaths.
    """
    actual_col, expected_col, unit = _basis_cols(basis)
    _section(f"Figure 3: A/E by {row_col} x {col_col} ({basis} basis), 2015 VBT vs model")
    denoms = _ap_denominators(df, models, expected_col)
    num_cols = list(dict.fromkeys([actual_col, COUNT_RESPONSE]))
    work = df[[row_col, col_col] + num_cols].copy()
    for k, d in enumerate(denoms.values()):
        work[f"_den{k}"] = d
    cells = work.groupby([row_col, col_col], observed=True).sum()
    deaths = cells[COUNT_RESPONSE].unstack(col_col)
    rows_lab, cols_lab = list(deaths.index), list(deaths.columns)
    d = deaths.to_numpy(dtype=float)

    n = len(denoms)
    norm_ = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    cmap = _DIVERGING.copy()
    cmap.set_bad("#d9d9d9")
    fig, axes = plt.subplots(1, n, figsize=(0.62 * len(cols_lab) * n + 2.5, 0.5 * len(rows_lab) + 2.6),
                             squeeze=False)
    axes = axes[0]
    out = {}
    for k, (ax, label) in enumerate(zip(axes, denoms)):
        ratio = (cells[actual_col] / cells[f"_den{k}"]).unstack(col_col).reindex(index=rows_lab, columns=cols_lab)
        r = ratio.to_numpy(dtype=float)
        shown = np.ma.masked_where(~np.isfinite(r) | ~(d >= min_deaths), r)
        im = ax.imshow(shown, cmap=cmap, norm=norm_, aspect="auto")
        for i in range(len(rows_lab)):
            for j in range(len(cols_lab)):
                if not np.isfinite(d[i, j]):
                    continue
                low = d[i, j] < min_deaths
                if not low and d[i, j] < full_credibility:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////",
                                           edgecolor=to_rgba(_INK, 0.35), lw=0))
                strong = (not low) and np.isfinite(r[i, j]) and abs(norm_(r[i, j]) - 0.5) > 0.32
                txt = "n/a" if not np.isfinite(r[i, j]) else f"{r[i, j]:.0%}"
                ax.text(j, i, f"{txt}\n{d[i, j]:,.0f}", ha="center", va="center", fontsize=6.5, linespacing=1.1,
                        color=("white" if strong else (_INK2 if low else _INK)),
                        fontweight=("normal" if low else "bold"))
        ax.set_xticks(range(len(cols_lab)))
        ax.set_xticklabels([str(c) for c in cols_lab], fontsize=8, rotation=45, ha="right")
        ax.set_yticks(range(len(rows_lab)))
        ax.set_yticklabels([str(c) for c in rows_lab] if k == 0 else [], fontsize=8)
        ax.set_xlabel(col_col, color=_INK2, fontsize=9)
        if k == 0:
            ax.set_ylabel(row_col, color=_INK2, fontsize=9)
        ax.set_title(label, fontsize=10, color=_INK, loc="left")
        ax.tick_params(length=0, colors=_INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cols_lab)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows_lab)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        out[label] = r.ravel()

    cbar = fig.colorbar(im, ax=list(axes), fraction=0.025 if n > 1 else 0.05, pad=0.02, extend="both")
    cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=8, colors=_INK2)
    cbar.outline.set_visible(False)
    legend = [Patch(facecolor="#d9d9d9", label=f"Fewer than {min_deaths:,} deaths: greyed out, not credible"),
              Patch(facecolor="white", edgecolor=to_rgba(_INK, 0.5), hatch="////",
                    label=f"{min_deaths:,} to {full_credibility - 1:,} deaths: partly credible "
                          f"(full credibility = {full_credibility:,} deaths)")]
    fig.legend(handles=legend, loc="lower left", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.01, -0.06))
    fig.suptitle(f"Figure 3. A/E by {row_col} x {col_col} ({unit}), {_year_span(df)}: 2015 VBT vs model. "
                 f"Cell: A/E and actual deaths", x=0.01, ha="left", fontsize=11, color=_INK)
    _save_figure(fig, filepath, "Figure 3")

    idx = pd.MultiIndex.from_product([rows_lab, cols_lab], names=[row_col, col_col])
    table = pd.DataFrame({"deaths": d.ravel(), **out}, index=idx)
    table = table.dropna(subset=["deaths"])
    log_print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    return table
