r"""M33 — Paper 6 section 3.3: how far does the spatial-holdout model under-predict each temperature band? (2026-11-13)

WHY: section 3.3 says the hot bands lie "45.3 and 123.2 degC above the mean" and concludes "the cause is bias rather than
calibration". Those two numbers are band means minus the overall mean temperature (119.4 degC, all 2,684 samples) -
distances, not model bias (cross-check session, 2026-11-13). The direct evidence is the mean residual (observed - predicted)
of the held-out predictions in each band, which this computes.

WHAT: NB13's spatial-holdout split conformal (VotingRegressor, calibration seed 7; definitions executed from run_nb13_v3.py),
held-out predictions of all six states pooled (per sample, as every band figure in Paper 6), grouped by measured temperature:
90-150, 150-200, >=200 degC. Reports n, mean residual, median residual, the split-conformal half-width per state, and the
share of samples whose residual exceeds their half-width (= missed above the interval).

CONTROL (hard): per-state RMSE, PICP and MPIW = all_runs_uncertainty_conformal.csv (split_conformal_voting, spatial_holdout).

Output: 06_results/nb19/m33_band_bias.csv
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
BANDS = [(90, 150, "90-150"), (150, 200, "150-200"), (200, np.inf, ">=200")]


def main():
    ns = load_nb13()
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    rows, per_state = [], []
    for st in spatial_states(g):
        te = np.where((g == st).values)[0]
        tr = np.where((g != st).values)[0]
        tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
        m = clone(ns["voting_pipe"]).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        pte = m.predict(X.iloc[te])
        lo, hi, q = ns["conformal_interval"](y.iloc[cal], m.predict(X.iloc[cal]), pte, alpha=a)
        yt = y.iloc[te].to_numpy()
        per_state.append(dict(state=st, rmse=float(np.sqrt(mean_squared_error(yt, pte))),
                              picp=float(np.mean((yt >= lo) & (yt <= hi))), mpiw=float(np.mean(hi - lo))))
        rows.append(pd.DataFrame(dict(state=st, y=yt, pred=pte, resid=yt - pte, half_width=q)))
        print(f"  {st:11} done", flush=True)
    ps = pd.DataFrame(per_state).set_index("state")
    pub = published_nb13()
    for col in ("rmse", "picp", "mpiw"):
        assert_close(f"NB13 {col}", ps.loc[pub.index, col], pub[col])
    d = pd.concat(rows, ignore_index=True)
    d["band"] = pd.cut(d.y, [b[0] for b in BANDS] + [BANDS[-1][1]], labels=[b[2] for b in BANDS], right=False)
    d["missed_above"] = d.resid > d.half_width
    out = (d.groupby("band", observed=True)
             .agg(n=("y", "size"), mean_measured=("y", "mean"), mean_predicted=("pred", "mean"),
                  mean_residual=("resid", "mean"), median_residual=("resid", "median"),
                  mean_half_width=("half_width", "mean"), share_missed_above=("missed_above", "mean"))
             .reset_index())
    out.loc[len(out)] = dict(band="all", n=len(d), mean_measured=d.y.mean(), mean_predicted=d.pred.mean(),
                             mean_residual=d.resid.mean(), median_residual=d.resid.median(),
                             mean_half_width=d.half_width.mean(), share_missed_above=d.missed_above.mean())
    print(out.round(2).to_string(index=False))
    out.to_csv(OUT / "m33_band_bias.csv", index=False)
    print("written: m33_band_bias.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
