r"""M18c — weighted conformal with the configuration chosen WITHOUT the held-out state.

M18b swept five density-ratio estimators against four clipping rules and found that a
random-forest estimator reaches ACE 0.064 under spatial holdout — tied with the Gaussian
process (0.063), the best calibration in the study, at MPIW 76 against the GP's 124.5.

That number is not reportable. The estimator and the clipping were selected by looking at
spatial-holdout outcomes, which is tuning on the test set: a real deployment has no labels
from the region it is about to predict, so it could not have made that choice.

This runs the selection properly. For each held-out state s:

  INNER   for each remaining state t, fit on (all states except s and t), calibrate on a 20%
          split of that training set, and score every configuration by weighted-conformal ACE
          on t. t is a stand-in for "a region we have not seen".
  SELECT  take the configuration with the lowest mean inner ACE. State s is never touched.
  OUTER   apply that one configuration to s using the model fit on (all except s).

The reported number is the mean over outer states. Whether the same configuration wins for
every outer state is itself worth knowing: if it does not, the method needs a selection step
in deployment and that is a cost the paper has to state.

Output: 06_results/nb19/m18c_weighted_conformal_nested.csv
        06_results/nb19/m18c_inner_selection.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier,
                              VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
TARGET, GROUP, ALPHA, MIN_N = "Temperature(C)", "State", 0.10, 30

CLIPS = {"5/95": (5, 95), "1/99": (1, 99), "0.5/99.5": (0.5, 99.5)}
ESTIMATORS = {
    "logreg_C1": lambda: LogisticRegression(max_iter=2000, C=1.0),
    "gbdt":      lambda: GradientBoostingClassifier(random_state=42, n_estimators=150),
    "rf":        lambda: RandomForestClassifier(random_state=42, n_estimators=300,
                                                n_jobs=-1, min_samples_leaf=5),
}
CONFIGS = [(e, c) for e in ESTIMATORS for c in CLIPS]


def split_q(r, alpha=ALPHA):
    n = r.shape[0]
    return float(np.sort(r)[min(max(int(np.ceil((n + 1) * (1 - alpha))) - 1, 0), n - 1)])


def weighted_q(resid, w_cal, w_test, alpha=ALPHA):
    o = np.argsort(resid)
    r, w = resid[o], w_cal[o]
    cum = np.cumsum(w) / (w.sum() + w_test)
    hit = np.searchsorted(cum, 1.0 - alpha, side="left")
    return float(r[-1] if hit >= len(r) else r[hit])


def reg_pipe(num_cols, cat_cols):
    prep = ColumnTransformer(
        [("num", Pipeline([("i", SimpleImputer(strategy="median"))]), num_cols),
         ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                           ("o", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)],
        remainder="drop")
    return Pipeline([("prep", prep), ("reg", VotingRegressor([
        ("gbm", GradientBoostingRegressor(random_state=42, n_estimators=350,
                                          learning_rate=0.05, max_depth=3)),
        ("xgb", XGB),
        ("et", ExtraTreesRegressor(n_estimators=600, max_depth=20, min_samples_leaf=1, random_state=42, n_jobs=-1))]))])


def dom_pipe(est, cnum, ccat):
    return Pipeline([
        ("prep", ColumnTransformer(
            [("num", Pipeline([("i", SimpleImputer(strategy="median")),
                               ("s", StandardScaler())]), cnum),
             ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                               ("o", OneHotEncoder(handle_unknown="ignore"))]), ccat)],
            remainder="drop")),
        ("clf", ESTIMATORS[est]())])


def score(X, y, cal, tgt, resid, pred, y_t, est, clipname, cnum, ccat):
    dom = dom_pipe(est, cnum, ccat)
    dom.fit(pd.concat([X.iloc[cal], X.iloc[tgt]]),
            np.r_[np.zeros(len(cal)), np.ones(len(tgt))])

    def ratio(ix):
        p = np.clip(dom.predict_proba(X.iloc[ix])[:, 1], 1e-6, 1 - 1e-6)
        return p / (1.0 - p)

    wc, wt = ratio(cal), ratio(tgt)
    lo, hi = np.percentile(wc, CLIPS[clipname])
    wc, wt = np.clip(wc, lo, hi), np.clip(wt, lo, hi)
    qs = np.array([weighted_q(resid, wc, t) for t in wt])
    picp = float(np.mean((y_t >= pred - qs) & (y_t <= pred + qs)))
    return picp, float(np.mean(2 * qs)), abs(picp - (1 - ALPHA))


def main():
    df = pd.read_csv(DATA)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    g = df[GROUP].astype(str)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    cnum = [c for c in num_cols if c != GROUP]
    ccat = [c for c in cat_cols if c != GROUP]
    states = g.value_counts()[lambda s: s >= MIN_N].index.tolist()

    inner_rows, outer_rows = [], []
    for s in states:
        others = [t for t in states if t != s]
        # ---- INNER: pick a configuration without ever touching state s ----------------
        tally = {cfg: [] for cfg in CONFIGS}
        for t in others:
            tr = np.where((~g.isin([s, t])).values)[0]
            tg = np.where((g == t).values)[0]
            tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
            m = clone(reg_pipe(num_cols, cat_cols)).fit(X.iloc[tr_sub], y.iloc[tr_sub])
            resid = np.abs(y.iloc[cal].to_numpy() - m.predict(X.iloc[cal]))
            pred, y_t = m.predict(X.iloc[tg]), y.iloc[tg].to_numpy()
            for cfg in CONFIGS:
                p, w, a = score(X, y, cal, tg, resid, pred, y_t, cfg[0], cfg[1], cnum, ccat)
                tally[cfg].append(a)
                inner_rows.append(dict(outer=s, inner=t, estimator=cfg[0], clip=cfg[1],
                                       picp=p, mpiw=w, ace=a))
            print(f"    inner {s:11} <- {t:11} done")
        best = min(CONFIGS, key=lambda c: float(np.mean(tally[c])))

        # ---- OUTER: apply the selected configuration to s -----------------------------
        tr = np.where((g != s).values)[0]
        tg = np.where((g == s).values)[0]
        tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
        m = clone(reg_pipe(num_cols, cat_cols)).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        resid = np.abs(y.iloc[cal].to_numpy() - m.predict(X.iloc[cal]))
        pred, y_t = m.predict(X.iloc[tg]), y.iloc[tg].to_numpy()
        q0 = split_q(resid)
        p_sp = float(np.mean((y_t >= pred - q0) & (y_t <= pred + q0)))
        p_w, m_w, a_w = score(X, y, cal, tg, resid, pred, y_t, best[0], best[1], cnum, ccat)
        outer_rows.append(dict(state=s, selected_estimator=best[0], selected_clip=best[1],
                               inner_ace=float(np.mean(tally[best])),
                               picp_split=p_sp, mpiw_split=2 * q0,
                               picp_weighted=p_w, mpiw_weighted=m_w,
                               rmse=float(np.sqrt(np.mean((y_t - pred) ** 2)))))
        print(f"  {s:12} selected {best[0]}/{best[1]}  -> split {p_sp:.3f}/{2*q0:.1f}  "
              f"weighted {p_w:.3f}/{m_w:.1f}")

    OUTD.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inner_rows).to_csv(OUTD / "m18c_inner_selection.csv", index=False)
    d = pd.DataFrame(outer_rows)
    d.to_csv(OUTD / "m18c_weighted_conformal_nested.csv", index=False)

    ace_s = float(np.mean(np.abs(d.picp_split - 0.9)))
    ace_w = float(np.mean(np.abs(d.picp_weighted - 0.9)))
    print("\n" + "=" * 78)
    print("selected configuration per outer state:")
    for _, r in d.iterrows():
        print(f"   {r.state:12} {r.selected_estimator}/{r.selected_clip}")
    print(f"\nsplit conformal    PICP {d.picp_split.mean():.4f}  MPIW {d.mpiw_split.mean():6.2f}"
          f"  ACE {ace_s:.3f}")
    print(f"weighted (nested)  PICP {d.picp_weighted.mean():.4f}  "
          f"MPIW {d.mpiw_weighted.mean():6.2f}  ACE {ace_w:.3f}")
    _r = pd.read_csv(Path(__file__).resolve().parents[1] / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks/13_uncertainty_conformal_no_scripts/outputs/summary/tables/all_runs_uncertainty_conformal.csv')
    _r = _r[(_r.method == 'split_conformal_voting') & (_r.protocol == 'spatial_holdout')]
    _p, _a = float(_r.picp.mean()), float(_r.ace.mean())
    print(f"\nVALIDATION split arm vs NB13 {_p:.3f}/{_a:.3f}: "
          f"{'MATCH' if abs(d.picp_split.mean()-_p)<0.02 and abs(ace_s-_a)<0.01 else 'MISMATCH'}")
    print(f"clears both gates (PICP>=0.88, MPIW<=60): "
          f"{bool(d.picp_weighted.mean() >= 0.88 and d.mpiw_weighted.mean() <= 60)}")
    print(f"\nM18b's TUNED-ON-TEST best was ACE 0.064 / MPIW 76.0. Honest nested value above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
