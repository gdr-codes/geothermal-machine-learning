"""NB19 module M4: uncertainty-quantification baselines + error bars.

Answers two questions about Paper 6:
  (a) "no GP / bootstrap / deep-ensemble / plain quantile-regression comparison"
  (b) "no error bars or significance tests on PICP/ACE"

Part A  bootstrap CIs and paired tests on the EXISTING NB13 per-split results
        (no re-run needed - NB13 already stores per-split rows).
Part B  five non-conformal UQ baselines run under the same three protocols at
        the same 90% nominal level, using the NB09/NB13 design matrix.

Outputs to 06_results/nb19/.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
NBROOT = (ROOT / "github_org_bootstrap" / "phd-geothermal-ml" / "manual_bootstrap"
          / "step_by_step_notebooks")
DATA = ROOT / "03_data_processed" / "geothermal_canonical_v2_0_0.csv"
OUT = ROOT / "06_results" / "nb19"
OUT.mkdir(parents=True, exist_ok=True)

NOMINAL = 0.90
Z = 1.6448536269514722          # one-sided 95% normal quantile -> 90% two-sided
TARGET, GROUP = "Temperature(C)", "State"
MIN_STATE_N, SEEDS = 30, list(range(10))
RNG = np.random.default_rng(42)
N_BOOT = 20000

# ============================================================ Part A: error bars
nb13 = pd.read_csv(NBROOT / "13_uncertainty_conformal_no_scripts/outputs/summary/tables"
                            "/all_runs_uncertainty_conformal.csv")

rows = []
for (method, proto), blk in nb13.groupby(["method", "protocol"]):
    for metric in ["picp", "ace", "mpiw", "rmse"]:
        v = blk[metric].dropna().to_numpy()
        if len(v) < 2:
            continue
        boot = RNG.choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(method=method, protocol=proto, metric=metric, n_splits=len(v),
                         mean=float(v.mean()), sd=float(v.std(ddof=1)),
                         ci95_low=float(lo), ci95_high=float(hi)))
m4a = pd.DataFrame(rows)
m4a.to_csv(OUT / "m4a_nb13_metric_confidence_intervals.csv", index=False)

print("=== M4a: PICP with bootstrap 95% CI (nominal 0.90) ===")
p = m4a[m4a.metric == "picp"].copy()
p["covers_nominal"] = (p.ci95_low <= NOMINAL) & (p.ci95_high >= NOMINAL)
print(p[["method", "protocol", "n_splits", "mean", "ci95_low", "ci95_high", "covers_nominal"]]
      .to_string(index=False, float_format=lambda v: f"{v:7.3f}"))

# paired test: does CQR really beat split conformal on ACE under spatial holdout?
pair_rows = []
for proto in nb13.protocol.unique():
    w = nb13[nb13.protocol == proto].pivot_table(index="split_id", columns="method", values="ace")
    if "cqr_lgbm" in w and "split_conformal_voting" in w:
        d = w[["cqr_lgbm", "split_conformal_voting"]].dropna()
        if len(d) >= 3:
            diff = d["cqr_lgbm"].to_numpy() - d["split_conformal_voting"].to_numpy()
            boot = RNG.choice(diff, size=(N_BOOT, len(diff)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            st, pv = wilcoxon(d["cqr_lgbm"], d["split_conformal_voting"])
            pair_rows.append(dict(protocol=proto, comparison="CQR vs split conformal (ACE)",
                                  n_splits=len(d), mean_diff=float(diff.mean()),
                                  ci95_low=float(lo), ci95_high=float(hi),
                                  wilcoxon_p=float(pv),
                                  significant=bool(lo > 0 or hi < 0)))
m4a_pair = pd.DataFrame(pair_rows)
m4a_pair.to_csv(OUT / "m4a_cqr_vs_split_conformal_tests.csv", index=False)
print("\n=== M4a: is CQR's coverage advantage significant? (negative diff = CQR better) ===")
print(m4a_pair.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))

# ============================================================ Part B: baselines
df = pd.read_csv(DATA)
X_raw = df.drop(columns=[TARGET, GROUP])
y_all = df[TARGET]
groups = df[GROUP]
cat_cols = X_raw.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
num_cols = [c for c in X_raw.columns if c not in cat_cols]


def prepare(tr_raw, te_raw):
    tr = pd.get_dummies(tr_raw, columns=cat_cols, drop_first=False)
    te = pd.get_dummies(te_raw, columns=cat_cols, drop_first=False)
    te = te.reindex(columns=tr.columns, fill_value=0)
    imp = SimpleImputer(strategy="median")
    tr[num_cols] = imp.fit_transform(tr[num_cols])
    te[num_cols] = imp.transform(te[num_cols])
    return tr.astype(float), te.astype(float)


def voting_base():
    return VotingRegressor([
        ("gb", GradientBoostingRegressor(n_estimators=450, learning_rate=0.05, random_state=42)),
        ("xgb", XGBRegressor(n_estimators=550, learning_rate=0.04, max_depth=6, subsample=0.9,
                             colsample_bytree=0.9, random_state=42, n_jobs=-1)),
        ("et", ExtraTreesRegressor(n_estimators=500, n_jobs=-1, random_state=42)),
    ])


# ---- the five non-conformal baselines: each returns (point, lo, hi)
def uq_quantile_regression(Xtr, ytr, Xte):
    """Plain GBM quantile regression at 5%/95% - NO conformal calibration."""
    lo_m = GradientBoostingRegressor(loss="quantile", alpha=0.05, n_estimators=300,
                                     learning_rate=0.05, random_state=42).fit(Xtr, ytr)
    hi_m = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=300,
                                     learning_rate=0.05, random_state=42).fit(Xtr, ytr)
    mid = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                    random_state=42).fit(Xtr, ytr)
    lo, hi = lo_m.predict(Xte), hi_m.predict(Xte)
    return mid.predict(Xte), np.minimum(lo, hi), np.maximum(lo, hi)


def uq_rf_variance(Xtr, ytr, Xte):
    """Random Forest tree-spread interval: pred +/- z * std(tree predictions)."""
    rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42).fit(Xtr, ytr)
    per_tree = np.stack([t.predict(Xte) for t in rf.estimators_])
    mu, sd = per_tree.mean(axis=0), per_tree.std(axis=0)
    return mu, mu - Z * sd, mu + Z * sd


def uq_bootstrap_ensemble(Xtr, ytr, Xte, n_rep=25):
    """Bootstrap ensemble of gradient boosters, percentile interval."""
    n = len(Xtr)
    preds = []
    for r in range(n_rep):
        idx = np.random.default_rng(1000 + r).integers(0, n, n)
        m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                      random_state=r).fit(Xtr.iloc[idx], ytr.iloc[idx])
        preds.append(m.predict(Xte))
    P = np.stack(preds)
    return P.mean(axis=0), np.percentile(P, 5, axis=0), np.percentile(P, 95, axis=0)


def uq_deep_ensemble(Xtr, ytr, Xte, n_members=5):
    """Small MLP ensemble, mean +/- z * ensemble std (standardized inputs)."""
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    preds = []
    for m in range(n_members):
        net = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=600, random_state=m,
                           early_stopping=True, n_iter_no_change=20)
        net.fit(Xtr_s, ytr)
        preds.append(net.predict(Xte_s))
    P = np.stack(preds)
    mu, sd = P.mean(axis=0), P.std(axis=0)
    return mu, mu - Z * sd, mu + Z * sd


def uq_gaussian_process(Xtr, ytr, Xte):
    """GP regression with RBF + white noise; analytic predictive interval."""
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    ym = ytr.mean()
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.sqrt(Xtr_s.shape[1])) + WhiteKernel(1.0)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-6,
                                  n_restarts_optimizer=0, random_state=42)
    gp.fit(Xtr_s, ytr - ym)
    mu, sd = gp.predict(Xte_s, return_std=True)
    mu = mu + ym
    return mu, mu - Z * sd, mu + Z * sd


BASELINES = {
    "quantile_regression_gb": uq_quantile_regression,
    "rf_variance": uq_rf_variance,
    "bootstrap_ensemble_gb": uq_bootstrap_ensemble,
    "deep_ensemble_mlp": uq_deep_ensemble,
    "gaussian_process": uq_gaussian_process,
}


def uq_metrics(y_true, mid, lo, hi):
    y_true = np.asarray(y_true, float)
    inside = (y_true >= lo) & (y_true <= hi)
    picp = float(inside.mean())
    return dict(rmse=float(np.sqrt(mean_squared_error(y_true, mid))),
                r2=float(r2_score(y_true, mid)),
                picp=picp, mpiw=float(np.mean(hi - lo)),
                ace=float(abs(picp - NOMINAL)), nominal=NOMINAL)


splits = []
for seed in SEEDS:
    tr_r, te_r, ytr, yte = train_test_split(X_raw, y_all, test_size=0.2, random_state=seed)
    splits.append(("random_split", str(seed), tr_r, te_r, ytr, yte))
gkf = GroupKFold(n_splits=5)
for fold, (tr_i, te_i) in enumerate(gkf.split(X_raw, y_all, groups), start=1):
    splits.append(("groupkfold", f"fold_{fold}", X_raw.iloc[tr_i], X_raw.iloc[te_i],
                   y_all.iloc[tr_i], y_all.iloc[te_i]))
counts = groups.value_counts()
for st in counts[counts >= MIN_STATE_N].index:
    te_i = groups.index[groups == st]
    tr_i = groups.index[groups != st]
    splits.append(("spatial_holdout", str(st), X_raw.loc[tr_i], X_raw.loc[te_i],
                   y_all.loc[tr_i], y_all.loc[te_i]))

print(f"\n=== M4b: running {len(BASELINES)} UQ baselines over {len(splits)} splits ===")
rows = []
for proto, sid, tr_r, te_r, ytr, yte in splits:
    Xtr, Xte = prepare(tr_r, te_r)
    for bname, fn in BASELINES.items():
        try:
            mid, lo, hi = fn(Xtr, ytr, Xte)
            rows.append(dict(method=bname, protocol=proto, split_id=sid,
                             **uq_metrics(yte, mid, lo, hi)))
        except Exception as exc:                      # keep going, record the failure
            rows.append(dict(method=bname, protocol=proto, split_id=sid,
                             rmse=np.nan, r2=np.nan, picp=np.nan, mpiw=np.nan,
                             ace=np.nan, nominal=NOMINAL, error=str(exc)[:120]))
    print(f"  {proto:16s} {sid:12s} done", flush=True)

m4b = pd.DataFrame(rows)
m4b.to_csv(OUT / "m4b_uq_baseline_raw_runs.csv", index=False)

summ = (m4b.groupby(["method", "protocol"])[["rmse", "r2", "picp", "mpiw", "ace"]]
        .mean().reset_index())
# bootstrap CIs for the new baselines too
ci_rows = []
for (method, proto), blk in m4b.groupby(["method", "protocol"]):
    for metric in ["picp", "ace", "mpiw"]:
        v = blk[metric].dropna().to_numpy()
        if len(v) < 2:
            continue
        boot = RNG.choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ci_rows.append(dict(method=method, protocol=proto, metric=metric, n_splits=len(v),
                            mean=float(v.mean()), ci95_low=float(lo), ci95_high=float(hi)))
pd.DataFrame(ci_rows).to_csv(OUT / "m4b_uq_baseline_confidence_intervals.csv", index=False)

# combined leaderboard: NB13 conformal methods + new baselines
nb13_summ = (nb13.groupby(["method", "protocol"])[["rmse", "r2", "picp", "mpiw", "ace"]]
             .mean().reset_index())
nb13_summ["family"] = "conformal (NB13)"
summ["family"] = "non-conformal baseline (NB19)"
combined = pd.concat([nb13_summ, summ], ignore_index=True)
combined.to_csv(OUT / "m4_uq_combined_leaderboard.csv", index=False)

print("\n=== M4: combined UQ leaderboard (90% nominal coverage) ===")
for proto in ["random_split", "groupkfold", "spatial_holdout"]:
    blk = combined[combined.protocol == proto].sort_values("ace")
    print(f"\n--- {proto} ---")
    print(blk[["method", "family", "picp", "ace", "mpiw", "rmse"]]
          .to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

print(f"\nwrote outputs to {OUT}")
