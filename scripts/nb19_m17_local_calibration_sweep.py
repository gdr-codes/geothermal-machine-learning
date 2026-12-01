r"""M17 — does acquiring k local calibration samples actually fix spatial under-coverage?

WHY THIS EXISTS
Paper 6 makes exactly one operational recommendation, and makes it twice:

  Section 3.2  "For deployment in geologically unfamiliar regions, acquiring 30-50 local
                calibration samples and recomputing state-specific conformal quantiles is
                ..."
  Section 4.2  "This finding directly motivates the acquisition of 30-50 local calibration
                samples when deploying to a new geographic region."

Nothing in the paper tests it. Section 2.7's sensitivity analysis sweeps the calibration
SEED ("repeated across ten calibration-split seeds"), not the local sample COUNT, and Section
4.5's "states with fewer than 30 calibration samples should fall back to global quantiles" is
a different number from a different argument. So the single most quotable sentence in the
paper rests on nothing measured.

WHAT THIS MEASURES
For each held-out state, train on every other state (NB13's spatial-holdout construction),
then give the conformal calibration k labelled samples drawn from the held-out state itself
and recompute a STATE-SPECIFIC quantile. Sweep k and watch PICP and MPIW.

  k = 0   is the paper's current spatial-holdout behaviour: the global quantile, computed from
          a 20% calibration split of the TRAINING states, with no local data at all.
  k > 0   is the recommendation: a quantile from the k local residuals only.

THE CONFOUND, AND HOW IT IS HANDLED
Only Nevada (1874) and California (543) can spare 100 samples and still leave a usable test
set. Wyoming has 96, Oregon 51, Idaho 45, Alaska 35. Averaging over "whatever states survive
at this k" would compare different state sets at different k and the curve would be an
artefact of composition. Instead, for each state and seed a FIXED test set is reserved first
- everything outside the largest k that state can support - so every k for that state is
scored on identical rows. States therefore have different k ranges, and per-state curves are
the primary result. Any pooled mean is reported only over states present at that k, with the
state count carried alongside.

SOURCES
  pipeline + splits : run_nb13_v3.py   (the REAL producer of NB13's outputs)
  canonical data    : 03_data_processed/geothermal_canonical_v2_0_0.csv
  k=0 target        : all_runs_uncertainty_conformal.csv, protocol=spatial_holdout,
                      method=split_conformal_voting  -> PICP 0.770, MPIW 47.77

Output: 06_results/nb19/m17_local_calibration_sweep.csv
        06_results/nb19/m17_local_calibration_sweep_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
    XGB = XGBRegressor(n_estimators=450, learning_rate=0.05, max_depth=5,
                       subsample=0.9, colsample_bytree=0.9,
                       objective="reg:squarederror", random_state=42, n_jobs=24)
except ImportError:                                     # pragma: no cover
    XGB = ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "PhD_Research_Operating_System/03_data_processed/geothermal_canonical_v2_0_0.csv"
OUTD = ROOT / "PhD_Research_Operating_System/06_results/nb19"

TARGET, GROUP = "Temperature(C)", "State"
ALPHA, MIN_STATE_N = 0.10, 30
K_GRID = [0, 10, 20, 30, 50, 75, 100]
MIN_TEST = 25            # a state must retain this many rows to be scored at all
N_SEEDS = 20

# NB13 spatial holdout, split conformal + VotingRegressor, as published in Table 3.
_r = pd.read_csv(Path(__file__).resolve().parents[1] / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks/13_uncertainty_conformal_no_scripts/outputs/summary/tables/all_runs_uncertainty_conformal.csv')
_r = _r[(_r.method == 'split_conformal_voting') & (_r.protocol == 'spatial_holdout')]
# Control: the k=0 arm is compared with NB13's spatial-holdout split-conformal row.
PUB_K0_PICP, PUB_K0_MPIW, TOL_PICP, TOL_MPIW = float(_r.picp.mean()), float(_r.mpiw.mean()), 0.02, 1.0


def conformal_q(resid, alpha=ALPHA):
    """NB13's split-conformal quantile index rule, reproduced exactly."""
    n = resid.shape[0]
    q_idx = min(max(int(np.ceil((n + 1) * (1 - alpha))) - 1, 0), n - 1)
    return float(np.sort(resid)[q_idx])


def build_pipe(num_cols, cat_cols):
    prep = ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
         ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)],
        remainder="drop")
    reg = VotingRegressor([
        ("gbm", GradientBoostingRegressor(random_state=42, n_estimators=350,
                                          learning_rate=0.05, max_depth=3)),
        ("xgb", XGB),
        ("et", ExtraTreesRegressor(n_estimators=600, max_depth=20, min_samples_leaf=1, random_state=42, n_jobs=-1)),
    ])
    return Pipeline([("prep", prep), ("reg", reg)])


def main():
    df = pd.read_csv(DATA)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    groups = df[GROUP].astype(str)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    pipe = build_pipe(num_cols, cat_cols)

    counts = groups.value_counts()
    states = counts[counts >= MIN_STATE_N].index.tolist()
    rows = []

    for st in states:
        te_all = np.where((groups == st).values)[0]
        tr_all = np.where((groups != st).values)[0]
        n_s = len(te_all)
        k_max = min(max(K_GRID), n_s - MIN_TEST)
        ks = [k for k in K_GRID if k <= k_max]

        # run_nb13_v3.py holds out a 20% calibration split and fits on the REMAINDER. Fitting
        # on tr_all and then calibrating on a subset of it makes the calibration residuals
        # in-sample: the first version of this script did that and produced q_global = 4.03
        # for Nevada against a published MPIW of 47.77 (q ~ 23.9). One fit per state; the
        # training data depends on neither k nor seed.
        tr_sub, cal_glob = train_test_split(tr_all, test_size=0.2, random_state=7)
        model = clone(pipe).fit(X.iloc[tr_sub], y.iloc[tr_sub])

        # k = 0 baseline: the GLOBAL quantile from that held-out calibration split.
        q_global = conformal_q(np.abs(y.iloc[cal_glob].to_numpy()
                                      - model.predict(X.iloc[cal_glob])))

        resid_global = np.abs(y.iloc[cal_glob].to_numpy() - model.predict(X.iloc[cal_glob]))
        pred_s = model.predict(X.iloc[te_all])
        y_s = y.iloc[te_all].to_numpy()
        resid_s = np.abs(y_s - pred_s)

        print(f"  {st:12} n={n_s:5}  k_max={k_max:4}  ks={ks}  q_global={q_global:.2f}")

        for seed in range(N_SEEDS):
            order = np.random.default_rng(1000 + seed).permutation(n_s)
            pool, test_idx = order[:k_max], order[k_max:]   # test set FIXED across all k
            yt, pt = y_s[test_idx], pred_s[test_idx]
            for k in ks:
                # LOCAL-ONLY: a state-specific quantile from the k local residuals, which is
                # what "recomputing state-specific conformal quantiles" describes.
                q_loc = q_global if k == 0 else conformal_q(resid_s[pool[:k]])
                # POOLED: the k local residuals ADDED to the global calibration set. This is
                # what a practitioner would more likely do, and it is the arm that decides
                # whether the width blow-up at small k is intrinsic or an artefact of
                # estimating a 90% quantile from 10 points.
                q_pool = (q_global if k == 0
                          else conformal_q(np.concatenate([resid_global, resid_s[pool[:k]]])))
                # at k=0 both arms ARE the global quantile; emit it once, not twice
                arms = ((("global", q_global),) if k == 0
                        else (("local", q_loc), ("pooled", q_pool)))
                for src, q in arms:
                    cov = float(np.mean((yt >= pt - q) & (yt <= pt + q)))
                    rows.append(dict(state=st, n_state=n_s, k=k, seed=seed,
                                     n_test=len(test_idx), picp=cov, mpiw=2.0 * q,
                                     quantile=q,
                                     source="global" if k == 0 else src))

    d = pd.DataFrame(rows)
    OUTD.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUTD / "m17_local_calibration_sweep.csv", index=False)

    per_state = (d.groupby(["state", "n_state", "k", "source"])[["picp", "mpiw", "n_test"]]
                   .mean().reset_index())
    per_state.to_csv(OUTD / "m17_local_calibration_sweep_summary.csv", index=False)

    def arm(src):
        """k=0 is shared by both arms, so graft it onto whichever arm is being shown."""
        a = per_state[per_state.source.isin([src, "global"])]
        return a

    # ---- validation: k=0 must reproduce the published spatial-holdout row --------------
    # Equal weight per state, the convention NB13 pools with. Note this is scored on each
    # state's reserved test subset, not the full state, so it is close but not identical.
    k0 = per_state[per_state.k == 0]
    print(f"\nVALIDATION - k=0 against NB13 spatial holdout ({PUB_K0_PICP:.3f} PICP / {PUB_K0_MPIW:.2f} MPIW)")  # 2026-11-30: was a literal
    print(f"   PICP {k0.picp.mean():.4f}   MPIW {k0.mpiw.mean():.2f}   "
          f"(states={len(k0)}, scored on reserved test subsets)")
    if abs(k0.picp.mean() - PUB_K0_PICP) > TOL_PICP or abs(k0.mpiw.mean() - PUB_K0_MPIW) > TOL_MPIW:
        print("   k=0 does NOT reproduce the published row - the sweep is not anchored.")
        return 1

    for src in ("local", "pooled"):
        a = arm(src)
        print(f"\n=== {src.upper()} calibration ===")
        print("PICP by k")
        print(a.pivot_table(index="state", columns="k", values="picp").round(3).to_string())
        print("MPIW by k")
        print(a.pivot_table(index="state", columns="k", values="mpiw").round(1).to_string())
        print("clears BOTH gates (PICP>=0.88, MPIW<=60):")
        for k in K_GRID:
            s = a[a.k == k]
            if len(s):
                ok = s[(s.picp >= 0.88) & (s.mpiw <= 60.0)].state.tolist()
                print(f"   k={k:4}  states={len(s)}  pooledPICP={s.picp.mean():.3f}  "
                      f"pooledMPIW={s.mpiw.mean():6.1f}  clears={len(ok)}/{len(s)} "
                      f"{sorted(ok)}")
    print("\n*** state composition CHANGES with k - read the per-state tables, not the mean ***")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
