"""
NB13 v3 — Extended conformal prediction with four methods:
  1. split_conformal_voting   (VotingRegressor + split conformal)
  2. group_aware_voting       (VotingRegressor + state-stratified conformal)
  3. cqr_lgbm                 (LightGBM + conformalized quantile regression)
  4. split_conformal_gb_cfg1  (GradientBoosting cfg_1 + split conformal)

All methods evaluated across 3 protocols:
  - random_split (10 seeds)
  - groupkfold (5 folds)
  - spatial_holdout (leave-one-state-out, states >= 30 samples)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
    xgb_estimator = XGBRegressor(
        n_estimators=450, learning_rate=0.05, max_depth=5,
        subsample=0.9, colsample_bytree=0.9,
        objective="reg:squarederror", random_state=42, n_jobs=24,
    )
except ImportError:
    xgb_estimator = ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1)

from lightgbm import LGBMRegressor

# ══════════════════════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════════════════════
NOTEBOOK_ROOT = Path(__file__).resolve().parent   # 13_uncertainty_conformal_no_scripts (project layout as in the other scripts)
OUTPUT_ROOT = NOTEBOOK_ROOT / "outputs" / "summary"
TABLE_ROOT = OUTPUT_ROOT / "tables"
REPORT_ROOT = OUTPUT_ROOT / "reports"
TABLE_ROOT.mkdir(parents=True, exist_ok=True)
REPORT_ROOT.mkdir(parents=True, exist_ok=True)

DATA_PATH = NOTEBOOK_ROOT.parents[4] / "03_data_processed" / "geothermal_canonical_v2_0_0.csv"   # <PROJECT_ROOT>/PhD_Research_Operating_System/...

# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA_PATH)
print(f"Loaded: {df.shape[0]} rows, states: {sorted(df['State'].unique())}")

TARGET = "Temperature(C)"
GROUP_COL = "State"
X_raw = df.drop(columns=[TARGET]).copy()
y_all = df[TARGET].copy()
groups_all = df[GROUP_COL].astype(str).copy()

numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X_raw.columns if c not in numeric_cols]

# ══════════════════════════════════════════════════════════════════════════════
# Preprocessing (shared across all methods)
# ══════════════════════════════════════════════════════════════════════════════
num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
cat_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer(
    [("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)],
    remainder="drop",
)

# ══════════════════════════════════════════════════════════════════════════════
# Model definitions
# ══════════════════════════════════════════════════════════════════════════════
voting_reg = VotingRegressor([
    ("gbm", GradientBoostingRegressor(
        random_state=42, n_estimators=350, learning_rate=0.05, max_depth=3)),
    ("xgb", xgb_estimator),
    ("et", ExtraTreesRegressor(n_estimators=600, max_depth=20, min_samples_leaf=1, random_state=42, n_jobs=-1)),
])
voting_pipe = Pipeline([("prep", preprocess), ("reg", voting_reg)])

gb_cfg1 = GradientBoostingRegressor(
    n_estimators=350, learning_rate=0.05, max_depth=3, random_state=42
)
gb_cfg1_pipe = Pipeline([("prep", preprocess), ("reg", gb_cfg1)])

LGBM_PARAMS = dict(
    n_estimators=350, learning_rate=0.05, max_depth=3,
    random_state=42, n_jobs=4, verbose=-1,
)

alpha = 0.10

# ══════════════════════════════════════════════════════════════════════════════
# Core functions (unchanged from v2)
# ══════════════════════════════════════════════════════════════════════════════

def conformal_interval(y_cal, y_cal_pred, y_test_pred, alpha=0.10):
    """Standard split conformal: constant-width interval."""
    resid = np.abs(np.asarray(y_cal) - np.asarray(y_cal_pred))
    n = resid.shape[0]
    q_idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    q_idx = min(max(q_idx, 0), n - 1)
    q = np.sort(resid)[q_idx]
    lower = np.asarray(y_test_pred) - q
    upper = np.asarray(y_test_pred) + q
    return lower, upper, q


def group_aware_interval(y_cal, y_cal_pred, y_test_pred,
                         cal_groups, test_groups, alpha=0.10,
                         min_group_size=15):
    """State-stratified conformal: per-state quantile with global fallback."""
    resid = np.abs(np.asarray(y_cal) - np.asarray(y_cal_pred))
    cal_groups = np.asarray(cal_groups)
    test_groups = np.asarray(test_groups)

    # Global fallback quantile
    n_global = len(resid)
    q_global_idx = min(max(int(np.ceil((n_global + 1) * (1 - alpha))) - 1, 0),
                       n_global - 1)
    q_global = np.sort(resid)[q_global_idx]

    # Per-state quantiles
    state_quantiles = {}
    for state in np.unique(cal_groups):
        mask = cal_groups == state
        n_s = int(mask.sum())
        if n_s >= min_group_size:
            resid_s = np.sort(resid[mask])
            q_idx = min(max(int(np.ceil((n_s + 1) * (1 - alpha))) - 1, 0),
                        n_s - 1)
            state_quantiles[state] = resid_s[q_idx]
        # else: will use global fallback via .get()

    q_vec = np.array([state_quantiles.get(g, q_global) for g in test_groups])
    lower = np.asarray(y_test_pred) - q_vec
    upper = np.asarray(y_test_pred) + q_vec
    return lower, upper


def cqr_interval(y_cal, lower_cal_pred, upper_cal_pred,
                 lower_test_pred, upper_test_pred, alpha=0.10):
    """CQR: adaptive intervals via conformalized quantile regression."""
    y_cal = np.asarray(y_cal)
    lower_cal_pred = np.asarray(lower_cal_pred)
    upper_cal_pred = np.asarray(upper_cal_pred)

    # Handle quantile crossing
    lo_cal = np.minimum(lower_cal_pred, upper_cal_pred)
    hi_cal = np.maximum(lower_cal_pred, upper_cal_pred)

    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(scores)
    q_idx = min(max(int(np.ceil((n + 1) * (1 - alpha))) - 1, 0), n - 1)
    Q = np.sort(scores)[q_idx]

    lo_test = np.minimum(np.asarray(lower_test_pred), np.asarray(upper_test_pred))
    hi_test = np.maximum(np.asarray(lower_test_pred), np.asarray(upper_test_pred))

    lower = lo_test - Q
    upper = hi_test + Q
    return lower, upper


def metrics_with_uncertainty(y_true, y_pred, lower, upper, alpha=0.10):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    inside = ((y_true >= lower) & (y_true <= upper)).astype(float)
    picp = float(np.mean(inside))
    mpiw = float(np.mean(upper - lower))
    nominal = float(1 - alpha)
    ace = float(abs(picp - nominal))
    return rmse, r2, picp, mpiw, ace, nominal


# ══════════════════════════════════════════════════════════════════════════════
# Method runners — each returns list[dict] of per-split rows
# ══════════════════════════════════════════════════════════════════════════════

def run_split_conformal(method_name, base_pipe):
    """Run standard split conformal across all 3 protocols."""
    rows = []

    # ── Random split (10 seeds) ──────────────────────────────────────────────
    print(f"  [{method_name}] Random split (10 seeds)...")
    for seed in range(10):
        idx = np.arange(len(X_raw))
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed)
        tr_sub, cal_sub = train_test_split(tr_idx, test_size=0.2, random_state=seed)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])
        lower, upper, _ = conformal_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred, alpha=alpha)
        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "random_split",
                     "split_id": seed, "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    seed {seed}: RMSE={rmse:.2f}, PICP={picp:.3f}, MPIW={mpiw:.2f}")

    # ── GroupKFold (5 folds) ─────────────────────────────────────────────────
    print(f"  [{method_name}] GroupKFold (5 folds)...")
    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, te_idx) in enumerate(
            gkf.split(X_raw, y_all, groups=groups_all), start=1):
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=100 + fold_idx)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])
        lower, upper, _ = conformal_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred, alpha=alpha)
        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "groupkfold",
                     "split_id": fold_idx, "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    fold {fold_idx}: RMSE={rmse:.2f}, PICP={picp:.3f}, MPIW={mpiw:.2f}")

    # ── Spatial holdout ──────────────────────────────────────────────────────
    print(f"  [{method_name}] Spatial holdout...")
    group_counts = groups_all.value_counts()
    eligible_groups = group_counts[group_counts >= 30].index.tolist()
    for g in eligible_groups:
        te_mask = groups_all == g
        tr_idx = np.where(~te_mask.values)[0]
        te_idx = np.where(te_mask.values)[0]
        if len(te_idx) < 30 or len(tr_idx) < 100:
            continue
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=7)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])
        lower, upper, _ = conformal_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred, alpha=alpha)
        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "spatial_holdout",
                     "split_id": str(g), "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    state={g} (n={len(te_idx)}): RMSE={rmse:.2f}, PICP={picp:.3f}")

    return rows


def run_group_aware(method_name, base_pipe):
    """Run group-aware (state-stratified) conformal across all 3 protocols."""
    rows = []

    # ── Random split (10 seeds) ──────────────────────────────────────────────
    print(f"  [{method_name}] Random split (10 seeds)...")
    for seed in range(10):
        idx = np.arange(len(X_raw))
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed)
        tr_sub, cal_sub = train_test_split(tr_idx, test_size=0.2, random_state=seed)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])

        lower, upper = group_aware_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred,
            cal_groups=groups_all.iloc[cal_sub].values,
            test_groups=groups_all.iloc[te_idx].values,
            alpha=alpha, min_group_size=15)

        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "random_split",
                     "split_id": seed, "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    seed {seed}: RMSE={rmse:.2f}, PICP={picp:.3f}, MPIW={mpiw:.2f}")

    # ── GroupKFold (5 folds) ─────────────────────────────────────────────────
    print(f"  [{method_name}] GroupKFold (5 folds)...")
    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, te_idx) in enumerate(
            gkf.split(X_raw, y_all, groups=groups_all), start=1):
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=100 + fold_idx)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])

        lower, upper = group_aware_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred,
            cal_groups=groups_all.iloc[cal_sub].values,
            test_groups=groups_all.iloc[te_idx].values,
            alpha=alpha, min_group_size=15)

        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "groupkfold",
                     "split_id": fold_idx, "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    fold {fold_idx}: RMSE={rmse:.2f}, PICP={picp:.3f}, MPIW={mpiw:.2f}")

    # ── Spatial holdout ──────────────────────────────────────────────────────
    print(f"  [{method_name}] Spatial holdout...")
    group_counts = groups_all.value_counts()
    eligible_groups = group_counts[group_counts >= 30].index.tolist()
    for g in eligible_groups:
        te_mask = groups_all == g
        tr_idx = np.where(~te_mask.values)[0]
        te_idx = np.where(te_mask.values)[0]
        if len(te_idx) < 30 or len(tr_idx) < 100:
            continue
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=7)

        pipe = clone(base_pipe)
        pipe.fit(X_raw.iloc[tr_sub], y_all.iloc[tr_sub])
        cal_pred = pipe.predict(X_raw.iloc[cal_sub])
        te_pred = pipe.predict(X_raw.iloc[te_idx])

        lower, upper = group_aware_interval(
            y_all.iloc[cal_sub], cal_pred, te_pred,
            cal_groups=groups_all.iloc[cal_sub].values,
            test_groups=groups_all.iloc[te_idx].values,
            alpha=alpha, min_group_size=15)

        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_all.iloc[te_idx].values, te_pred, lower, upper, alpha=alpha)
        rows.append({"method": method_name, "protocol": "spatial_holdout",
                     "split_id": str(g), "rmse": rmse, "r2": r2, "picp": picp,
                     "mpiw": mpiw, "ace": ace, "nominal": nominal})
        print(f"    state={g} (n={len(te_idx)}): RMSE={rmse:.2f}, PICP={picp:.3f}")

    return rows


def run_cqr(method_name):
    """Run CQR (LightGBM quantile) across all 3 protocols."""
    rows = []

    def _fit_and_predict_cqr(X_tr, y_tr, X_cal, y_cal, X_te, y_te_vals,
                             protocol, split_id):
        # Point model
        point_pipe = Pipeline([
            ("prep", clone(preprocess)),
            ("reg", LGBMRegressor(**LGBM_PARAMS)),
        ])
        point_pipe.fit(X_tr, y_tr)
        te_pred = point_pipe.predict(X_te)

        # Quantile models
        lo_pipe = Pipeline([
            ("prep", clone(preprocess)),
            ("reg", LGBMRegressor(objective="quantile",
                                  alpha=alpha / 2, **LGBM_PARAMS)),
        ])
        hi_pipe = Pipeline([
            ("prep", clone(preprocess)),
            ("reg", LGBMRegressor(objective="quantile",
                                  alpha=1 - alpha / 2, **LGBM_PARAMS)),
        ])
        lo_pipe.fit(X_tr, y_tr)
        hi_pipe.fit(X_tr, y_tr)

        # CQR intervals
        lower, upper = cqr_interval(
            y_cal,
            lo_pipe.predict(X_cal), hi_pipe.predict(X_cal),
            lo_pipe.predict(X_te), hi_pipe.predict(X_te),
            alpha=alpha,
        )

        rmse, r2, picp, mpiw, ace, nominal = metrics_with_uncertainty(
            y_te_vals, te_pred, lower, upper, alpha=alpha)
        return {"method": method_name, "protocol": protocol,
                "split_id": split_id, "rmse": rmse, "r2": r2, "picp": picp,
                "mpiw": mpiw, "ace": ace, "nominal": nominal}

    # ── Random split (10 seeds) ──────────────────────────────────────────────
    print(f"  [{method_name}] Random split (10 seeds)...")
    for seed in range(10):
        idx = np.arange(len(X_raw))
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed)
        tr_sub, cal_sub = train_test_split(tr_idx, test_size=0.2, random_state=seed)
        row = _fit_and_predict_cqr(
            X_raw.iloc[tr_sub], y_all.iloc[tr_sub],
            X_raw.iloc[cal_sub], y_all.iloc[cal_sub],
            X_raw.iloc[te_idx], y_all.iloc[te_idx].values,
            "random_split", seed)
        rows.append(row)
        print(f"    seed {seed}: RMSE={row['rmse']:.2f}, PICP={row['picp']:.3f}, MPIW={row['mpiw']:.2f}")

    # ── GroupKFold (5 folds) ─────────────────────────────────────────────────
    print(f"  [{method_name}] GroupKFold (5 folds)...")
    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, te_idx) in enumerate(
            gkf.split(X_raw, y_all, groups=groups_all), start=1):
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=100 + fold_idx)
        row = _fit_and_predict_cqr(
            X_raw.iloc[tr_sub], y_all.iloc[tr_sub],
            X_raw.iloc[cal_sub], y_all.iloc[cal_sub],
            X_raw.iloc[te_idx], y_all.iloc[te_idx].values,
            "groupkfold", fold_idx)
        rows.append(row)
        print(f"    fold {fold_idx}: RMSE={row['rmse']:.2f}, PICP={row['picp']:.3f}, MPIW={row['mpiw']:.2f}")

    # ── Spatial holdout ──────────────────────────────────────────────────────
    print(f"  [{method_name}] Spatial holdout...")
    group_counts = groups_all.value_counts()
    eligible_groups = group_counts[group_counts >= 30].index.tolist()
    for g in eligible_groups:
        te_mask = groups_all == g
        tr_idx = np.where(~te_mask.values)[0]
        te_idx = np.where(te_mask.values)[0]
        if len(te_idx) < 30 or len(tr_idx) < 100:
            continue
        tr_sub, cal_sub = train_test_split(
            tr_idx, test_size=0.2, random_state=7)
        row = _fit_and_predict_cqr(
            X_raw.iloc[tr_sub], y_all.iloc[tr_sub],
            X_raw.iloc[cal_sub], y_all.iloc[cal_sub],
            X_raw.iloc[te_idx], y_all.iloc[te_idx].values,
            "spatial_holdout", str(g))
        rows.append(row)
        print(f"    state={g} (n={len(te_idx)}): RMSE={row['rmse']:.2f}, PICP={row['picp']:.3f}")

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("NB13 v3 -- Extended Conformal Prediction")
print("=" * 70)

all_rows = []

# -- Method 1: split_conformal_voting -----------------------------------------
print("\n>> Method 1/4: split_conformal_voting")
all_rows.extend(run_split_conformal("split_conformal_voting", voting_pipe))

# -- Method 2: group_aware_voting ---------------------------------------------
print("\n>> Method 2/4: group_aware_voting")
all_rows.extend(run_group_aware("group_aware_voting", voting_pipe))

# -- Method 3: cqr_lgbm -------------------------------------------------------
print("\n>> Method 3/4: cqr_lgbm")
all_rows.extend(run_cqr("cqr_lgbm"))

# -- Method 4: split_conformal_gb_cfg1 ----------------------------------------
print("\n>> Method 4/4: split_conformal_gb_cfg1")
all_rows.extend(run_split_conformal("split_conformal_gb_cfg1", gb_cfg1_pipe))

# ══════════════════════════════════════════════════════════════════════════════
# Save all runs
# ══════════════════════════════════════════════════════════════════════════════
runs_df = pd.DataFrame(all_rows)
runs_df.to_csv(TABLE_ROOT / "all_runs_uncertainty_conformal.csv", index=False)
print(f"\nSaved all_runs ({len(runs_df)} rows)")

# ══════════════════════════════════════════════════════════════════════════════
# Protocol summary (grouped by method + protocol)
# ══════════════════════════════════════════════════════════════════════════════
summary = (
    runs_df
    .groupby(["method", "protocol"], as_index=False)
    [["rmse", "r2", "picp", "mpiw", "ace", "nominal"]]
    .mean()
    .sort_values(["method", "protocol"])
    .reset_index(drop=True)
)
summary.to_csv(TABLE_ROOT / "protocol_summary_uncertainty_conformal.csv",
               index=False)
summary.to_csv(TABLE_ROOT / "method_protocol_summary_uncertainty_conformal.csv",
               index=False)
print("\nProtocol summary:")
print(summary.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# State-conditional coverage (random seed 0, all methods)
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing state-conditional coverage (random seed 0)...")
tr90, te90 = train_test_split(np.arange(len(X_raw)), test_size=0.2, random_state=0)
tr90_sub, cal90 = train_test_split(tr90, test_size=0.2, random_state=100)
te_g = groups_all.iloc[te90].values

state_rows = []

# --- split_conformal_voting ---
pipe_sc = clone(voting_pipe)
pipe_sc.fit(X_raw.iloc[tr90_sub], y_all.iloc[tr90_sub])
cal_pred_sc = pipe_sc.predict(X_raw.iloc[cal90])
te_pred_sc = pipe_sc.predict(X_raw.iloc[te90])
lo_sc, hi_sc, _ = conformal_interval(y_all.iloc[cal90], cal_pred_sc, te_pred_sc, alpha=0.10)
for state in np.unique(te_g):
    mask = te_g == state
    n = int(mask.sum())
    y_s = y_all.iloc[te90].values[mask]
    state_rows.append({
        "method": "split_conformal_voting", "state": state, "n": n,
        "picp": float(np.mean((y_s >= lo_sc[mask]) & (y_s <= hi_sc[mask]))),
        "mpiw": float(np.mean(hi_sc[mask] - lo_sc[mask])),
        "rmse": float(np.sqrt(mean_squared_error(y_s, te_pred_sc[mask]))),
    })

# --- group_aware_voting ---
lo_ga, hi_ga = group_aware_interval(
    y_all.iloc[cal90], cal_pred_sc, te_pred_sc,
    cal_groups=groups_all.iloc[cal90].values,
    test_groups=te_g, alpha=0.10, min_group_size=15)
for state in np.unique(te_g):
    mask = te_g == state
    n = int(mask.sum())
    y_s = y_all.iloc[te90].values[mask]
    state_rows.append({
        "method": "group_aware_voting", "state": state, "n": n,
        "picp": float(np.mean((y_s >= lo_ga[mask]) & (y_s <= hi_ga[mask]))),
        "mpiw": float(np.mean(hi_ga[mask] - lo_ga[mask])),
        "rmse": float(np.sqrt(mean_squared_error(y_s, te_pred_sc[mask]))),
    })

# --- cqr_lgbm ---
cqr_point = Pipeline([("prep", clone(preprocess)),
                       ("reg", LGBMRegressor(**LGBM_PARAMS))])
cqr_lo = Pipeline([("prep", clone(preprocess)),
                    ("reg", LGBMRegressor(objective="quantile",
                                          alpha=alpha / 2, **LGBM_PARAMS))])
cqr_hi = Pipeline([("prep", clone(preprocess)),
                    ("reg", LGBMRegressor(objective="quantile",
                                          alpha=1 - alpha / 2, **LGBM_PARAMS))])
cqr_point.fit(X_raw.iloc[tr90_sub], y_all.iloc[tr90_sub])
cqr_lo.fit(X_raw.iloc[tr90_sub], y_all.iloc[tr90_sub])
cqr_hi.fit(X_raw.iloc[tr90_sub], y_all.iloc[tr90_sub])
te_pred_cqr = cqr_point.predict(X_raw.iloc[te90])
lo_cqr, hi_cqr = cqr_interval(
    y_all.iloc[cal90],
    cqr_lo.predict(X_raw.iloc[cal90]), cqr_hi.predict(X_raw.iloc[cal90]),
    cqr_lo.predict(X_raw.iloc[te90]), cqr_hi.predict(X_raw.iloc[te90]),
    alpha=0.10)
for state in np.unique(te_g):
    mask = te_g == state
    n = int(mask.sum())
    y_s = y_all.iloc[te90].values[mask]
    state_rows.append({
        "method": "cqr_lgbm", "state": state, "n": n,
        "picp": float(np.mean((y_s >= lo_cqr[mask]) & (y_s <= hi_cqr[mask]))),
        "mpiw": float(np.mean(hi_cqr[mask] - lo_cqr[mask])),
        "rmse": float(np.sqrt(mean_squared_error(y_s, te_pred_cqr[mask]))),
    })

# --- split_conformal_gb_cfg1 ---
pipe_gb = clone(gb_cfg1_pipe)
pipe_gb.fit(X_raw.iloc[tr90_sub], y_all.iloc[tr90_sub])
cal_pred_gb = pipe_gb.predict(X_raw.iloc[cal90])
te_pred_gb = pipe_gb.predict(X_raw.iloc[te90])
lo_gb, hi_gb, _ = conformal_interval(y_all.iloc[cal90], cal_pred_gb, te_pred_gb, alpha=0.10)
for state in np.unique(te_g):
    mask = te_g == state
    n = int(mask.sum())
    y_s = y_all.iloc[te90].values[mask]
    state_rows.append({
        "method": "split_conformal_gb_cfg1", "state": state, "n": n,
        "picp": float(np.mean((y_s >= lo_gb[mask]) & (y_s <= hi_gb[mask]))),
        "mpiw": float(np.mean(hi_gb[mask] - lo_gb[mask])),
        "rmse": float(np.sqrt(mean_squared_error(y_s, te_pred_gb[mask]))),
    })

state_df = pd.DataFrame(state_rows).sort_values(["method", "state"]).reset_index(drop=True)
state_df.to_csv(TABLE_ROOT / "state_conditional_uncertainty_conformal.csv", index=False)
print("Per-state coverage saved.")

# ══════════════════════════════════════════════════════════════════════════════
# Reliability-adjusted ranking
# ══════════════════════════════════════════════════════════════════════════════
rank_df = summary[["method", "protocol", "rmse", "picp", "mpiw", "ace"]].copy()
rank_df["rmse_rank"] = rank_df["rmse"].rank()
rank_df["picp_rank"] = (rank_df["picp"] - 0.9).abs().rank()
rank_df["mpiw_rank"] = rank_df["mpiw"].rank()
rank_df["pt_accuracy_score"] = 1 - (rank_df["rmse_rank"] - 1) / (len(rank_df) - 1)
rank_df["coverage_score"] = 1 - (rank_df["picp_rank"] - 1) / (len(rank_df) - 1)
rank_df["sharpness_score"] = 1 - (rank_df["mpiw_rank"] - 1) / (len(rank_df) - 1)
rank_df["composite_score"] = (
    0.5 * rank_df["pt_accuracy_score"]
    + 0.3 * rank_df["coverage_score"]
    + 0.2 * rank_df["sharpness_score"]
)
rank_df = rank_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
rank_df.to_csv(TABLE_ROOT / "reliability_adjusted_ranking_uncertainty.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# Report
# ══════════════════════════════════════════════════════════════════════════════
lines = [
    "# Notebook 13 Uncertainty Summary (v3 — extended methods)",
    "",
    f"Dataset: geothermal_canonical_v2_0_0.csv ({df.shape[0]} rows, "
    f"{df['State'].nunique()} states)",
    "",
    "## Protocol × Method Summary",
    "",
]
for _, r in summary.iterrows():
    lines.append(
        f"- {r['method']} | {r['protocol']}: RMSE={r['rmse']:.4f}, "
        f"R2={r['r2']:.4f}, PICP={r['picp']:.4f}, MPIW={r['mpiw']:.4f}, "
        f"ACE={r['ace']:.4f}, nominal={r['nominal']:.2f}"
    )
(REPORT_ROOT / "uncertainty_interpretation_notes.md").write_text(
    "\n".join(lines), encoding="utf-8")

print("\n" + "=" * 70)
print(f"All outputs saved to: {TABLE_ROOT}")
print(f"Total rows: {len(runs_df)}")
print("=" * 70)
