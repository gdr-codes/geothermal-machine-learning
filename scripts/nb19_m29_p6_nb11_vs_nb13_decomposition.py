r"""M29 — why NB13's spatial VotingRegressor differs from NB11's (2026-11-13).

Paper 6 Table 2 prints NB11 Voting (spatial 28.60 degC, R2 -7.63) beside NB13 Voting (29.19, -25.50) and section 3.5
says they "align". They are not the same model. Three differences, each read from the code:
  1. XGBoost: NB11 800 / 0.03 / depth 7 / subsample 0.85 / colsample 0.85 (n_jobs=-1 = 24 on this machine);
              NB13 400 / 0.05 / depth 5 / 0.9 / 0.9 (n_jobs=4).  GB 350/0.05/3 and ET 400 are identical.
  2. State:   NB11 drops it; NB13 keeps it one-hot (handle_unknown='ignore', so the held-out state is all zeros).
  3. Rows:    NB11 trains on every other state; NB13 carves 20% of them off for conformal calibration (seed 7).

ARMS (spatial holdout, the six states with >= 30 samples):
  A_nb13       NB13 exactly (its own pipeline object, executed from run_nb13_v3.py)
  B_noState    A without the State column
  C_fullTrain  A trained on all other states (no calibration carve-out)
  D_xgb11      A with NB11's XGBoost settings
  E_nb11       NB11 exactly (no State, NB11 XGBoost, all other states)

CONTROLS (hard; nothing written on failure): A = all_runs_uncertainty_conformal.csv split_conformal_voting
spatial RMSE per state; E = NB11 all_model_protocol_runs.csv voting spatial RMSE per state. E also validates the
NB11 XGBoost settings used in D.

Conventions: per-state RMSE and R2 (R2 against the held-out state's own mean, sklearn r2_score); equal-weight
means over states, with and without Wyoming (96 samples, SD 1.52 degC: its R2 dominates any equal-weight mean).

Output: 06_results/nb19/m29_nb11_vs_nb13_decomposition.csv, m29_nb11_vs_nb13_summary.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from nb19_p6_common import NB11_RUNS, OUT, assert_close, load_nb13, published_nb13, spatial_states  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
XGB11 = dict(n_estimators=450, learning_rate=0.05, max_depth=5, subsample=0.9, colsample_bytree=0.9,
             n_jobs=24)                      # NB11 cell 6 (n_jobs=-1 on this 24-core machine; public repo pins 24)


ET11 = dict(n_estimators=600, max_depth=20, min_samples_leaf=1)


def main():
    ns = load_nb13()
    X_all, y, g = ns["X_raw"], ns["y_all"], ns["groups_all"]
    num = X_all.select_dtypes(include=[np.number]).columns.tolist()
    reg13 = ns["voting_pipe"].named_steps["reg"]

    def nostate_pipe(reg):
        prep = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num)],
                                 remainder="drop")
        return Pipeline([("prep", prep), ("reg", clone(reg))])

    def with_xgb11(pipe):
        p = clone(pipe)
        p.named_steps["reg"].estimators[1][1].set_params(**XGB11)
        p.named_steps["reg"].estimators[2][1].set_params(**ET11)  # 2026-11-30: NB11 ET is now cfg_2
        return p

    full13 = clone(ns["voting_pipe"])
    arms = {"A_nb13": (full13, True), "B_noState": (nostate_pipe(reg13), True),
            "C_fullTrain": (clone(full13), False), "D_xgb11": (with_xgb11(full13), True),
            "E_nb11": (with_xgb11(nostate_pipe(reg13)), False)}
    rows = []
    for arm, (pipe, carve) in arms.items():
        for st in spatial_states(g):
            tr = np.where((g != st).values)[0]
            te = np.where((g == st).values)[0]
            if carve:
                tr, _ = train_test_split(tr, test_size=0.2, random_state=7)
            p = clone(pipe).fit(X_all.iloc[tr], y.iloc[tr]).predict(X_all.iloc[te])
            yt = y.iloc[te]
            rows.append(dict(arm=arm, state=st, n_test=len(te), n_train=len(tr),
                             rmse=float(np.sqrt(mean_squared_error(yt, p))), r2=float(r2_score(yt, p)),
                             sd_true=float(yt.std(ddof=0))))
            print(f"  {arm:11} {st:11} RMSE {rows[-1]['rmse']:.4f}", flush=True)
    d = pd.DataFrame(rows)

    pub13 = published_nb13()
    a = d[d.arm == "A_nb13"].set_index("state").loc[pub13.index]
    assert_close("A_nb13 = NB13 RMSE", a.rmse, pub13.rmse)
    assert_close("A_nb13 = NB13 R2", a.r2, pub13.r2)
    n11 = pd.read_csv(NB11_RUNS)
    n11 = n11[(n11.model_name == "voting") & (n11.protocol == "spatial_holdout")].set_index("holdout_group")
    e = d[d.arm == "E_nb11"].set_index("state").loc[n11.index]
    assert_close("E_nb11 = NB11 RMSE", e.rmse, n11.rmse)
    assert_close("E_nb11 = NB11 R2", e.r2, n11.r2)

    summ = (d.groupby("arm").agg(rmse_eqstate=("rmse", "mean"), r2_eqstate=("r2", "mean")).reset_index()
              .merge(d[d.state != "Wyoming"].groupby("arm").r2.mean().rename("r2_eqstate_without_wyoming")
                     .reset_index(), on="arm")
              .merge(d[d.state == "Wyoming"].set_index("arm")[["rmse", "r2"]]
                     .rename(columns={"rmse": "wyoming_rmse", "r2": "wyoming_r2"}).reset_index(), on="arm"))
    print(d.pivot(index="state", columns="arm", values="rmse").round(2).to_string())
    print(summ.round(3).to_string(index=False))
    d.to_csv(OUT / "m29_nb11_vs_nb13_decomposition.csv", index=False)
    summ.to_csv(OUT / "m29_nb11_vs_nb13_summary.csv", index=False)
    print("written: m29_nb11_vs_nb13_decomposition.csv, m29_nb11_vs_nb13_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
