r"""M28 — Paper 6 §4.5 calibration-seed sensitivity, on the SAME model as Table 4 (2026-11-13).

WHY: the published range (Idaho 0.222-0.622, Wyoming 0.552-0.990, Nevada 0.513-0.716) came from
nb19_p6_table4_repro.py, which fits a DIFFERENT VotingRegressor (GB 450, XGBoost 550/0.04/6, ET 500, State dropped)
from NB13's (GB 350, XGBoost 400/0.05/5 at n_jobs=4, ET 400, State one-hot). At the same calibration seed (7)
Idaho is 0.222 there and 0.711 in Table 4.

WHAT: NB13's spatial-holdout split conformal, leave-one-state-out, with the calibration split's random_state
swept over 0..9 (NB13 itself uses 7). The model is refit each time because the proper training set changes
with the split, exactly as in NB13.

CONTROL (hard): seed 7 must reproduce all_runs_uncertainty_conformal.csv (split_conformal_voting,
spatial_holdout) for every state - RMSE, PICP and MPIW - or nothing is written.

Convention: per-state values; the summary gives mean/SD/min/max over the 10 seeds per state, and the
equal-weight-per-state mean PICP per seed. XGBoost inside the ensemble runs at n_jobs=4 as in NB13
(XGBoost results depend on thread count).

Output: 06_results/nb19/m28_calibration_seed_sweep_raw.csv, m28_calibration_seed_sweep_summary.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from nb19_p6_common import OUT, assert_close, load_nb13, published_nb13, spatial_states  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEEDS = list(range(10))


def main():
    ns = load_nb13()
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    rows = []
    for st in spatial_states(g):
        te = np.where((g == st).values)[0]
        tr = np.where((g != st).values)[0]
        for seed in SEEDS:
            tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=seed)
            m = clone(ns["voting_pipe"]).fit(X.iloc[tr_sub], y.iloc[tr_sub])
            pte = m.predict(X.iloc[te])
            lo, hi, q = ns["conformal_interval"](y.iloc[cal], m.predict(X.iloc[cal]), pte, alpha=a)
            yt = y.iloc[te].to_numpy()
            rows.append(dict(state=st, cal_seed=seed, n_test=len(te), n_cal=len(cal),
                             rmse=float(np.sqrt(mean_squared_error(yt, pte))),
                             picp=float(np.mean((yt >= lo) & (yt <= hi))), mpiw=float(np.mean(hi - lo))))
            print(f"  {st:11} seed {seed}: PICP {rows[-1]['picp']:.3f}", flush=True)
    d = pd.DataFrame(rows)

    pub = published_nb13()
    s7 = d[d.cal_seed == 7].set_index("state").loc[pub.index]
    for col in ("rmse", "picp", "mpiw"):
        assert_close(f"seed 7 = Table 4 {col}", s7[col], pub[col])

    summ = (d.groupby(["state", "n_test", "n_cal"]).picp.agg(["mean", "std", "min", "max"])
              .add_prefix("picp_").reset_index())
    summ = summ.merge(d.groupby("state")[["rmse", "mpiw"]].mean().add_suffix("_mean").reset_index(), on="state")
    summ["table4_seed7_picp"] = summ.state.map(pub.picp)
    eq = d.groupby("cal_seed").picp.mean()
    print(summ.round(3).to_string(index=False))
    print(f"\nequal-weight mean PICP over seeds: {eq.min():.3f}-{eq.max():.3f} (seed 7: {eq[7]:.4f})")
    d.to_csv(OUT / "m28_calibration_seed_sweep_raw.csv", index=False)
    summ.to_csv(OUT / "m28_calibration_seed_sweep_summary.csv", index=False)
    print("written: m28_calibration_seed_sweep_raw.csv, m28_calibration_seed_sweep_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
