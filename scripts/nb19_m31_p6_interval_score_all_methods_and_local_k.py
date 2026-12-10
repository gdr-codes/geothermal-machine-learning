r"""M31 — Paper 6: interval score for ALL nine Table 6 methods, and for group-aware calibration with k local samples
(2026-11-13).

PART 1 (C8). nb19_m30 scored four methods (split, weighted, CQR, GP). To let the interval score replace the composite
ranking, score every Table 6 row on the spatial-holdout runs it reports:
  NB13 (definitions executed from run_nb13_v3.py): split conformal (Voting), group-aware conformal (Voting),
      CQR (LightGBM), split conformal (GB cfg_1)                                   calibration seed 7
  nb19_m18c: weighted conformal, the configuration it selected per state           same model and calibration set
  nb19_m4 (functions executed from its source; Part A not run): quantile regression (GBM), random-forest spread,
      bootstrap ensemble (GBM), Gaussian process                                    trained on all other states
CONTROLS (hard): per state, the four NB13 methods = all_runs (RMSE, PICP, MPIW); weighted = m18c; the four m4 baselines
= m4b raw runs (RMSE, PICP, MPIW). The four methods also in m30 must equal m30's interval scores.

PART 2. Group-aware calibration given k labelled samples from the held-out state = nb19_m17's design,
re-run with NB13's own model: per state, 20 random draws; each state's test set reserved first and identical for every k;
arms: global quantile (k = 0), local-only quantile from the k samples (replacement), global + k (pooling). New here: the
interval score of each arm on the SAME reserved rows, so the comparison is paired. CONTROL (hard): PICP and MPIW per
state, k, draw and arm = m17_local_calibration_sweep.csv.

Conventions: interval score (Gneiting and Raftery 2007) in degC, alpha = 0.10; per state (equal weight) and pooled per
sample. XGBoost runs at n_jobs = 4 as in NB13 (results depend on thread count).

Output: 06_results/nb19/m31_interval_scores_all_methods.csv, m31_bands_all_methods.csv, m31_per_state_all_methods.csv,
        m31_local_k_interval_score_raw.csv, m31_local_k_interval_score_summary.csv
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
import nb19_m17_local_calibration_sweep as M17  # noqa: E402
from nb19_m30_p6_bands_interval_score_aligned import BANDS, interval_score  # noqa: E402
from nb19_p6_common import OUT, assert_close, load_nb13, published_nb13, spatial_states  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
M4_METHODS = ("quantile_regression_gb", "rf_variance", "bootstrap_ensemble_gb", "gaussian_process")


def load_m4():
    src = (HERE / "nb19_m4_run.py").read_text(encoding="utf-8")
    head = src[:src.index("# ============================================================ Part A")]
    partb = src[src.index("# ============================================================ Part B"):src.index("splits = []")]
    ns = {"__name__": "m4_defs", "__file__": str(HERE / "nb19_m4_run.py")}
    exec(compile(head + partb, "nb19_m4_run.py", "exec"), ns)
    for m in M4_METHODS:
        assert m in ns["BASELINES"], m
    return ns


def part1(ns, m4):
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    sel = pd.read_csv(OUT / "m18c_weighted_conformal_nested.csv").set_index("state")
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    cnum, ccat = [c for c in num if c != "State"], [c for c in cat if c != "State"]
    frames, per_state = [], []
    for st in spatial_states(g):
        te = np.where((g == st).values)[0]
        tr = np.where((g != st).values)[0]
        tr_sub, cal = train_test_split(tr, test_size=0.2, random_state=7)
        yt = y.iloc[te].to_numpy()
        bank = {}
        for name, pipe in (("split_conformal_voting", ns["voting_pipe"]), ("split_conformal_gb_cfg1", ns["gb_cfg1_pipe"])):
            m = clone(pipe).fit(X.iloc[tr_sub], y.iloc[tr_sub])
            pte, pcal = m.predict(X.iloc[te]), m.predict(X.iloc[cal])
            lo, hi, _ = ns["conformal_interval"](y.iloc[cal], pcal, pte, alpha=a)
            bank[name] = (pte, lo, hi)
            if name == "split_conformal_voting":
                glo, ghi = ns["group_aware_interval"](y.iloc[cal], pcal, pte, cal_groups=g.iloc[cal].values,
                                                      test_groups=g.iloc[te].values, alpha=a, min_group_size=15)
                bank["group_aware_voting"] = (pte, glo, ghi)
                resid = np.abs(y.iloc[cal].to_numpy() - pcal)
                dom = M18C.dom_pipe(sel.loc[st, "selected_estimator"], cnum, ccat)
                dom.fit(pd.concat([X.iloc[cal], X.iloc[te]]), np.r_[np.zeros(len(cal)), np.ones(len(te))])
                ratio = lambda ix: (lambda p: p / (1.0 - p))(np.clip(dom.predict_proba(X.iloc[ix])[:, 1], 1e-6, 1 - 1e-6))
                wc, wt = ratio(cal), ratio(te)
                l_, h_ = np.percentile(wc, M18C.CLIPS[sel.loc[st, "selected_clip"]])
                wc, wt = np.clip(wc, l_, h_), np.clip(wt, l_, h_)
                qs = np.array([M18C.weighted_q(resid, wc, t) for t in wt])
                bank["weighted_conformal_voting"] = (pte, pte - qs, pte + qs)
        from lightgbm import LGBMRegressor
        mk = lambda **kw: Pipeline([("prep", clone(ns["preprocess"])), ("reg", LGBMRegressor(**kw, **ns["LGBM_PARAMS"]))])
        point = mk().fit(X.iloc[tr_sub], y.iloc[tr_sub])
        qlo = mk(objective="quantile", alpha=a / 2).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        qhi = mk(objective="quantile", alpha=1 - a / 2).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        clo, chi = ns["cqr_interval"](y.iloc[cal], qlo.predict(X.iloc[cal]), qhi.predict(X.iloc[cal]),
                                      qlo.predict(X.iloc[te]), qhi.predict(X.iloc[te]), alpha=a)
        bank["cqr_lgbm"] = (point.predict(X.iloc[te]), clo, chi)
        Xm = m4["X_raw"]
        Xtr_p, Xte_p = m4["prepare"](Xm.iloc[tr], Xm.iloc[te])
        for meth in M4_METHODS:
            bank[meth] = m4["BASELINES"][meth](Xtr_p, y.iloc[tr], Xte_p)
        for meth, (mid, lo_, hi_) in bank.items():
            cov = (yt >= lo_) & (yt <= hi_)
            per_state.append(dict(method=meth, state=st, n=len(te), rmse=float(np.sqrt(mean_squared_error(yt, mid))),
                                  picp=float(cov.mean()), mpiw=float(np.mean(hi_ - lo_))))
            frames.append(pd.DataFrame(dict(method=meth, state=st, y=yt, covered=cov.astype(int), width=hi_ - lo_,
                                            iscore=interval_score(yt, lo_, hi_, a))))
        print(f"  part 1  {st:11} done", flush=True)

    ps = pd.DataFrame(per_state)
    P = lambda m: ps[ps.method == m].set_index("state")
    for meth in ("split_conformal_voting", "group_aware_voting", "cqr_lgbm", "split_conformal_gb_cfg1"):
        pub = published_nb13(meth)
        for col in ("rmse", "picp", "mpiw"):
            assert_close(f"{meth} = NB13 {col}", P(meth).loc[pub.index, col], pub[col])
    assert_close("weighted = m18c picp", P("weighted_conformal_voting").loc[sel.index, "picp"], sel.picp_weighted)
    assert_close("weighted = m18c mpiw", P("weighted_conformal_voting").loc[sel.index, "mpiw"], sel.mpiw_weighted)
    m4b = pd.read_csv(OUT / "m4b_uq_baseline_raw_runs.csv")
    for meth in M4_METHODS:
        pub = m4b[(m4b.method == meth) & (m4b.protocol == "spatial_holdout")].set_index("split_id")
        for col in ("rmse", "picp", "mpiw"):
            assert_close(f"{meth} = m4b {col}", P(meth).loc[pub.index, col], pub[col], tol=1e-6)

    d = pd.concat(frames, ignore_index=True)
    d["band"] = pd.cut(d.y, [b[0] for b in BANDS] + [BANDS[-1][1]], labels=[b[2] for b in BANDS], right=False)
    band = (d.groupby(["method", "band"], observed=True)
              .agg(n=("y", "size"), n_covered=("covered", "sum"), picp=("covered", "mean"), mpiw=("width", "mean"))
              .reset_index())
    isc = (d.groupby(["method", "state"]).iscore.mean().groupby("method").mean().rename("interval_score_eqstate")
           .to_frame().join(d.groupby("method").iscore.mean().rename("interval_score_persample"))
           .join(ps.groupby("method")[["picp", "mpiw", "rmse"]].mean().add_suffix("_eqstate"))
           .join(d.groupby("method").covered.mean().rename("picp_persample"))
           .sort_values("interval_score_eqstate").reset_index())
    m30 = pd.read_csv(OUT / "m30_interval_scores.csv").set_index("method")
    i = isc.set_index("method").loc[m30.index]
    assert_close("m31 = m30 interval score (eq-state)", i.interval_score_eqstate, m30.interval_score_eqstate, tol=1e-6)
    assert_close("m31 = m30 interval score (per sample)", i.interval_score_persample, m30.interval_score_persample, tol=1e-6)
    print(isc.round(3).to_string(index=False))
    print(band.round(3).to_string(index=False))
    return isc, band, ps


def part2(ns):
    X, y, g, a = ns["X_raw"], ns["y_all"], ns["groups_all"], ns["alpha"]
    rows = []
    for st in spatial_states(g):
        te_all = np.where((g == st).values)[0]
        tr_all = np.where((g != st).values)[0]
        n_s = len(te_all)
        k_max = min(max(M17.K_GRID), n_s - M17.MIN_TEST)
        ks = [k for k in M17.K_GRID if k <= k_max]
        tr_sub, cal_glob = train_test_split(tr_all, test_size=0.2, random_state=7)
        model = clone(ns["voting_pipe"]).fit(X.iloc[tr_sub], y.iloc[tr_sub])
        resid_global = np.abs(y.iloc[cal_glob].to_numpy() - model.predict(X.iloc[cal_glob]))
        q_global = M17.conformal_q(resid_global)
        pred_s = model.predict(X.iloc[te_all]); y_s = y.iloc[te_all].to_numpy(); resid_s = np.abs(y_s - pred_s)
        for seed in range(M17.N_SEEDS):
            order = np.random.default_rng(1000 + seed).permutation(n_s)
            pool, test_idx = order[:k_max], order[k_max:]
            yt, pt = y_s[test_idx], pred_s[test_idx]
            for k in ks:
                arms = ((("global", q_global),) if k == 0 else
                        (("local", M17.conformal_q(resid_s[pool[:k]])),
                         ("pooled", M17.conformal_q(np.concatenate([resid_global, resid_s[pool[:k]]])))))
                for src, q in arms:
                    rows.append(dict(state=st, k=k, seed=seed, source=src, n_test=len(test_idx),
                                     picp=float(np.mean((yt >= pt - q) & (yt <= pt + q))), mpiw=2.0 * q,
                                     iscore=float(np.mean(interval_score(yt, pt - q, pt + q, a))),
                                     iscore_global_same_rows=float(np.mean(interval_score(yt, pt - q_global, pt + q_global, a)))))
        print(f"  part 2  {st:11} done", flush=True)
    d = pd.DataFrame(rows)
    pub = pd.read_csv(OUT / "m17_local_calibration_sweep.csv")
    key = ["state", "k", "seed", "source"]
    mm = d.merge(pub, on=key, suffixes=("", "_m17"), how="outer", indicator=True)
    assert (mm["_merge"] == "both").all(), mm["_merge"].value_counts()
    assert_close("local-k PICP = m17", mm.picp, mm.picp_m17)
    assert_close("local-k MPIW = m17", mm.mpiw, mm.mpiw_m17)
    d["iscore_minus_global"] = d.iscore - d.iscore_global_same_rows
    summ = (d.groupby(["state", "k", "source"])
              .agg(n_test=("n_test", "first"), picp=("picp", "mean"), mpiw=("mpiw", "mean"), iscore=("iscore", "mean"),
                   iscore_global_same_rows=("iscore_global_same_rows", "mean"),
                   iscore_minus_global=("iscore_minus_global", "mean"),
                   share_draws_better_than_global=("iscore_minus_global", lambda v: float(np.mean(v < 0))))
              .reset_index())
    print(summ.round(3).to_string(index=False))
    return d, summ


def main():
    ns = load_nb13()
    assert "group_aware_interval" in ns
    m4 = load_m4()
    isc, band, ps = part1(ns, m4)
    d, summ = part2(ns)
    isc.to_csv(OUT / "m31_interval_scores_all_methods.csv", index=False)
    band.to_csv(OUT / "m31_bands_all_methods.csv", index=False)
    ps.to_csv(OUT / "m31_per_state_all_methods.csv", index=False)
    d.to_csv(OUT / "m31_local_k_interval_score_raw.csv", index=False)
    summ.to_csv(OUT / "m31_local_k_interval_score_summary.csv", index=False)
    print("written: m31_interval_scores_all_methods.csv, m31_bands_all_methods.csv, m31_per_state_all_methods.csv, "
          "m31_local_k_interval_score_raw.csv, m31_local_k_interval_score_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
