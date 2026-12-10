r"""M32 — Paper 6: how much do the spatial-holdout split-conformal results depend on XGBoost's thread count? (2026-11-13)

NB13's VotingRegressor contains XGBoost at n_jobs = 24 (run_nb13_v3.py; 4 before 2026-11-30). XGBoost results depend on the number of threads
(nb19_m27 for Papers 1-4, which were run at 24). This re-runs NB13's spatial-holdout split conformal with the
XGBoost member at 1, 4, 8 and 24 threads; everything else is NB13's own pipeline (executed from run_nb13_v3.py).

CONTROL (hard): n_jobs = 24 reproduces all_runs_uncertainty_conformal.csv (split_conformal_voting, spatial_holdout) per state.

Output: 06_results/nb19/m32_thread_runs.csv, m32_thread_summary.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from nb19_p6_common import OUT, assert_close, load_nb13, published_nb13, spatial_states  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
THREADS = [1, 4, 8, 24]


def main():
    ns = load_nb13()
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    rows = []
    for nj in THREADS:
        pipe = clone(ns["voting_pipe"])
        pipe.named_steps["reg"].estimators[1][1].set_params(n_jobs=nj)
        for st in spatial_states(g):
            te = np.where((g == st).values)[0]
            tr = np.where((g != st).values)[0]
            tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
            m = clone(pipe).fit(X.iloc[tr_sub], y.iloc[tr_sub])
            pte = m.predict(X.iloc[te])
            lo, hi, _ = ns["conformal_interval"](y.iloc[cal], m.predict(X.iloc[cal]), pte, alpha=a)
            yt = y.iloc[te].to_numpy()
            rows.append(dict(n_jobs=nj, state=st, n=len(te), rmse=float(np.sqrt(mean_squared_error(yt, pte))),
                             r2=float(r2_score(yt, pte)), picp=float(np.mean((yt >= lo) & (yt <= hi))),
                             mpiw=float(np.mean(hi - lo))))
            print(f"  threads {nj:2}  {st:11} PICP {rows[-1]['picp']:.4f}", flush=True)
    d = pd.DataFrame(rows)
    pub = published_nb13()
    c = d[d.n_jobs == 24].set_index("state").loc[pub.index]  # 2026-11-30: NB13 now runs XGBoost at 24 threads (was 4)
    for col in ("rmse", "picp", "mpiw"):
        assert_close(f"n_jobs=24 = NB13 {col}", c[col], pub[col])
    d["picp_x_n"] = d.picp * d.n
    summ = d.groupby("n_jobs").agg(rmse_eqstate=("rmse", "mean"), r2_eqstate=("r2", "mean"), picp_eqstate=("picp", "mean"),
                                   mpiw_eqstate=("mpiw", "mean"), picp_xn=("picp_x_n", "sum"), n=("n", "sum")).reset_index()
    summ["picp_persample"] = summ.picp_xn / summ.n
    summ = summ.drop(columns=["picp_xn", "n"])
    print(summ.round(4).to_string(index=False))
    print("range over thread settings:", {k: (round(summ[k].min(), 4), round(summ[k].max(), 4)) for k in summ.columns[1:]})
    d.drop(columns="picp_x_n").to_csv(OUT / "m32_thread_runs.csv", index=False)
    summ.to_csv(OUT / "m32_thread_summary.csv", index=False)
    print("written: m32_thread_runs.csv, m32_thread_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
