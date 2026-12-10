r"""M30 — Paper 6 coverage by temperature band and interval score, computed on the SAME runs as Table 6 (2026-11-13).

WHY: nb19_m19 (source of Paper 6 sections 3.3 and 3.6) re-implemented three of its four methods, so its numbers sit
beside Table 6 rows they do not come from:
  weighted conformal  m19: rf density ratio, 1/99 clip for every state   Table 6 (m18c): nested choice per state
                      (Oregon 5/95, Idaho 0.5/99.5)                       -> PICP 0.913 vs 0.887
  CQR                 m19: preprocessing fit on train + cal + TEST        Table 6 (NB13): fit on training rows only
                                                                          -> 0.858 vs 0.850
  Gaussian process    m19: RBF + white, 80% of training rows, scaler fit  Table 6 (m4b): ConstantKernel*RBF + white,
                      on train + test                                     all training rows, State dropped -> 0.962 vs 0.924
Only split conformal was the same run. m19 is kept unchanged (history); this script supersedes its two outputs.

HOW: each method's intervals are produced by its own producer's code, never retyped:
  split conformal + CQR  definitions executed from run_nb13_v3.py (nb19_p6_common.load_nb13); calibration seed 7
  weighted conformal     nb19_m18c_weighted_conformal_nested (imported) with the configuration it selected per state
  Gaussian process       nb19_m4_run.py's prepare() and uq_gaussian_process(), executed from its source (its Part A
                         is not run)
CONTROLS (hard, nothing written on failure): per state, split conformal and CQR = NB13 all_runs (RMSE, PICP, MPIW);
weighted = m18c (picp_weighted, mpiw_weighted); GP = m4b raw runs (RMSE, PICP, MPIW).

CONVENTIONS: band coverage pools test rows across the six held-out states (per sample: "of the predictions in this
temperature range, what fraction is covered"); interval score reported both per state (equal weight) and pooled per
sample. Bands are named by temperature only (90-150, 150-200, >=200 degC); what each threshold means is the paper's
text, not a column label.

Output: 06_results/nb19/m30_coverage_by_temperature.csv, m30_interval_scores.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import nb19_m18c_weighted_conformal_nested as M18C  # noqa: E402
from nb19_p6_common import OUT, assert_close, load_nb13, published_nb13, spatial_states  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BANDS = [(90, 150, "90-150"), (150, 200, "150-200"), (200, np.inf, ">=200")]


def interval_score(y, lo, hi, alpha):
    """Winkler / interval score (Gneiting and Raftery 2007), degC; identical to nb19_m19."""
    return (hi - lo) + (2.0 / alpha) * np.clip(lo - y, 0, None) + (2.0 / alpha) * np.clip(y - hi, 0, None)


def load_m4_gp():
    src = (HERE / "nb19_m4_run.py").read_text(encoding="utf-8")
    head = src[:src.index("# ============================================================ Part A")]
    partb = src[src.index("# ============================================================ Part B"):src.index("BASELINES = {")]
    ns = {"__name__": "m4_defs", "__file__": str(HERE / "nb19_m4_run.py")}
    exec(compile(head + partb, "nb19_m4_run.py", "exec"), ns)
    return ns


def main():
    ns = load_nb13()
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    m4 = load_m4_gp()
    sel = pd.read_csv(OUT / "m18c_weighted_conformal_nested.csv").set_index("state")
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    cnum = [c for c in num if c != "State"]
    ccat = [c for c in cat if c != "State"]

    frames, per_state = [], []
    for st in spatial_states(g):
        te = np.where((g == st).values)[0]
        tr = np.where((g != st).values)[0]
        tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
        yt = y.iloc[te].to_numpy()
        bank = {}

        # split conformal (VotingRegressor) - NB13
        vot = clone(ns["voting_pipe"]).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        pte, pcal = vot.predict(X.iloc[te]), vot.predict(X.iloc[cal])
        lo, hi, _ = ns["conformal_interval"](y.iloc[cal], pcal, pte, alpha=a)
        bank["split_conformal_voting"] = (pte, lo, hi)

        # weighted conformal - m18c's selected configuration for this state, same model and calibration set
        resid = np.abs(y.iloc[cal].to_numpy() - pcal)
        est, clip = sel.loc[st, "selected_estimator"], sel.loc[st, "selected_clip"]
        dom = M18C.dom_pipe(est, cnum, ccat)
        dom.fit(pd.concat([X.iloc[cal], X.iloc[te]]), np.r_[np.zeros(len(cal)), np.ones(len(te))])
        ratio = lambda ix: (lambda p: p / (1.0 - p))(np.clip(dom.predict_proba(X.iloc[ix])[:, 1], 1e-6, 1 - 1e-6))
        wc, wt = ratio(cal), ratio(te)
        l_, h_ = np.percentile(wc, M18C.CLIPS[clip])
        wc, wt = np.clip(wc, l_, h_), np.clip(wt, l_, h_)
        qs = np.array([M18C.weighted_q(resid, wc, t) for t in wt])
        bank["weighted_conformal_voting"] = (pte, pte - qs, pte + qs)

        # CQR (LightGBM) - NB13 run_cqr, spatial branch
        from lightgbm import LGBMRegressor
        mk = lambda **kw: Pipeline([("prep", clone(ns["preprocess"])), ("reg", LGBMRegressor(**kw, **ns["LGBM_PARAMS"]))])
        point = mk().fit(X.iloc[tr_sub], y.iloc[tr_sub])
        qlo = mk(objective="quantile", alpha=a / 2).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        qhi = mk(objective="quantile", alpha=1 - a / 2).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        clo, chi = ns["cqr_interval"](y.iloc[cal], qlo.predict(X.iloc[cal]), qhi.predict(X.iloc[cal]),
                                      qlo.predict(X.iloc[te]), qhi.predict(X.iloc[te]), alpha=a)
        bank["cqr_lgbm"] = (point.predict(X.iloc[te]), clo, chi)

        # Gaussian process - m4b (State dropped, all other states, its own prepare())
        Xm = m4["X_raw"]
        Xtr_p, Xte_p = m4["prepare"](Xm.iloc[tr], Xm.iloc[te])
        mu, glo, ghi = m4["uq_gaussian_process"](Xtr_p, y.iloc[tr], Xte_p)
        bank["gaussian_process"] = (mu, glo, ghi)

        for meth, (mid, lo_, hi_) in bank.items():
            cov = (yt >= lo_) & (yt <= hi_)
            per_state.append(dict(method=meth, state=st, n=len(te), rmse=float(np.sqrt(mean_squared_error(yt, mid))),
                                  picp=float(cov.mean()), mpiw=float(np.mean(hi_ - lo_))))
            frames.append(pd.DataFrame(dict(method=meth, state=st, y=yt, covered=cov.astype(int), width=hi_ - lo_,
                                            iscore=interval_score(yt, lo_, hi_, a))))
        print(f"  {st:11} done", flush=True)

    ps = pd.DataFrame(per_state)
    P = lambda m: ps[ps.method == m].set_index("state")
    for meth in ("split_conformal_voting", "cqr_lgbm"):
        pub = published_nb13(meth)
        for col in ("rmse", "picp", "mpiw"):
            assert_close(f"{meth} = NB13 {col}", P(meth).loc[pub.index, col], pub[col])
    assert_close("weighted = m18c picp", P("weighted_conformal_voting").loc[sel.index, "picp"], sel.picp_weighted)
    assert_close("weighted = m18c mpiw", P("weighted_conformal_voting").loc[sel.index, "mpiw"], sel.mpiw_weighted)
    m4b = pd.read_csv(OUT / "m4b_uq_baseline_raw_runs.csv")
    m4b = m4b[(m4b.method == "gaussian_process") & (m4b.protocol == "spatial_holdout")].set_index("split_id")
    for col in ("rmse", "picp", "mpiw"):
        assert_close(f"GP = m4b {col}", P("gaussian_process").loc[m4b.index, col], m4b[col], tol=1e-6)

    d = pd.concat(frames, ignore_index=True)
    d["band"] = pd.cut(d.y, [b[0] for b in BANDS] + [BANDS[-1][1]], labels=[b[2] for b in BANDS], right=False)
    band = (d.groupby(["method", "band"], observed=True)
              .agg(n=("y", "size"), n_covered=("covered", "sum"), picp=("covered", "mean"), mpiw=("width", "mean"))
              .reset_index())
    eq = ps.groupby("method")[["picp", "mpiw", "rmse"]].mean().add_suffix("_eqstate")
    pooled_cov = d.groupby("method").covered.mean().rename("picp_persample")
    isc = (d.groupby(["method", "state"]).iscore.mean().groupby("method").mean().rename("interval_score_eqstate")
           .to_frame().join(d.groupby("method").iscore.mean().rename("interval_score_persample"))
           .join(eq).join(pooled_cov).sort_values("interval_score_eqstate").reset_index())
    print(band.round(3).to_string(index=False))
    print(isc.round(3).to_string(index=False))
    band.to_csv(OUT / "m30_coverage_by_temperature.csv", index=False)
    isc.to_csv(OUT / "m30_interval_scores.csv", index=False)
    ps.to_csv(OUT / "m30_per_state.csv", index=False)
    print("written: m30_coverage_by_temperature.csv, m30_interval_scores.csv, m30_per_state.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
