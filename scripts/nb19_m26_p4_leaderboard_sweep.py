# -*- coding: utf-8 -*-
"""nb19 M26 - Paper 4 leaderboard + protocol-weight sweep, recomputed after the 2026-11-11 NB11 stacking re-run.

Seven candidates (2026-11-30: + CatBoost+Combined-all from nb19_m23), six built from the notebooks' own run tables exactly as nb19_m3b_rank_audit.py / nb19_m16 do:
  CatBoost (NB09), Voting + combined-all (NB12), Voting (NB11), GB cfg_1 (NB10), Voting + physical-only (NB12), Stacking (NB11).
Rank rule: dense rank of mean RMSE per protocol; weighted rank 0.2/0.4/0.4. Sweep: all 231 weightings on a 0.05 grid.
TIES ARE LISTED, NEVER BROKEN (nb19_m3b/m16 broke them by candidate listing order).
Three scores: rank; relative RMSE (RMSE / best per protocol); min-max ((RMSE - best)/(worst - best) per protocol).
Thread sensitivity: the four XGBoost-containing candidates' protocol means at 12/8/4/1 threads are taken from
nb19_m27 (m27_thread_summary.csv; 24 = published) and the sweep is repeated per thread setting.

CONTROL (stops on failure; runs only where the pre-correction backups exist): the NB11/NB12 run files saved before the
2026-11-30 correction of the ensemble members reproduce the six-candidate outputs published before that date.
Outputs (06_results/nb19/): m26_leaderboard.csv, m26_sweep_{rank,relative,minmax}.csv, m26_sweep_summary.csv,
m26_thread_sweep.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent; ROS = HERE.parent; OUT = ROS / '06_results' / 'nb19'
NB = ROS / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks'
P = ['random_split', 'groupkfold', 'spatial_holdout']
CAT, VCOMB, VOTE, GB, VPHYS, STACK = ('CatBoost (NB09)', 'Voting+Combined-all (NB12)', 'Voting (NB11)', 'GB cfg_1+Combined-all (NB10)',
                                      'Voting+Physical-only (NB12)', 'Stacking (NB11)')
# 2026-11-30: a SEVENTH candidate, CatBoost on the combined
# 32-feature set, from nb19_m23's runs (Paper 3 Table 4). Control: m23's CatBoost on the 20 measured features must equal NB09's
# CatBoost row exactly, so the two CatBoost rows are the same model on different inputs. The published six-candidate control
# below is unchanged.
CATC = 'CatBoost+Combined-all (m23)'

def runs(outputs_dir):
    r = pd.concat([pd.read_csv(p) for p in Path(outputs_dir).glob('*/tables/all_protocol_runs.csv')], ignore_index=True)
    return r.drop_duplicates(subset=['protocol', 'model_name', 'seed', 'holdout_group'])
t09 = runs(NB / '09_tree_family_benchmark_no_scripts/outputs').groupby(['model_name', 'protocol'])['rmse'].mean().unstack()
g10 = pd.read_csv(NB / '10_tree_family_final_recommendation_no_scripts/outputs/gradient_boosting/tables/config_protocol_summary.csv')
g10 = g10[g10.config_id == 'cfg_1'].set_index('protocol')['rmse']

def build_base(nb11_outputs, nb12_runs_csv):
    t11 = runs(nb11_outputs).groupby(['model_name', 'protocol'])['rmse'].mean().unstack()
    n12 = pd.read_csv(nb12_runs_csv)
    t12 = n12[n12.model_name == 'voting'].groupby(['feature_family', 'protocol'])['rmse'].mean().unstack()
    return pd.DataFrame({n: {p: float(s[p]) for p in P} for n, s in {
        CAT: t09.loc['catboost'], VCOMB: t12.loc['combined_all'], VOTE: t11.loc['voting'], GB: g10,
        VPHYS: t12.loc['physical_only'], STACK: t11.loc['stacking']}.items()}).T[P]

BASE6 = build_base(NB / '11_other_ensemble_no_scripts/outputs',
                   NB / '12_ablation_feature_families_no_scripts/outputs/summary/tables/all_runs_feature_family_ablation.csv')
_m23 = pd.read_csv(OUT / 'm23_runs.csv'); _cb = _m23[_m23.model_name == 'catboost'].groupby(['feature_family', 'protocol'])['rmse'].mean().unstack()
assert np.allclose(_cb.loc['physical_plus_ions', P].values, BASE6.loc[CAT, P].values, atol=1e-9, rtol=0), 'm23 CatBoost (20 features) != NB09 CatBoost'
BASE = pd.concat([BASE6, pd.DataFrame([_cb.loc['combined_all', P].values], index=[CATC], columns=P)])
GRID = [w / 20 for w in range(21)]
W = [(wr, wg, round(1 - wr - wg, 10)) for wr in GRID for wg in GRID if round(1 - wr - wg, 10) >= -1e-9]
assert len(W) == 231

def sweep(score):
    out = []
    for wr, wg, ws in W:
        s = score[P[0]] * wr + score[P[1]] * wg + score[P[2]] * ws
        b = s.min(); tied = sorted(s.index[np.isclose(s, b, atol=1e-12)])
        out.append(dict(w_random=wr, w_groupkfold=wg, w_spatial=ws, champion=tied[0] if len(tied) == 1 else 'TIE: ' + ' = '.join(tied),
                        n_tied=len(tied), margin=float(np.sort(s.values)[1] - b)))
    return pd.DataFrame(out)
SCORES = {'rank': lambda t: t.rank(method='dense'), 'relative': lambda t: t / t.min(), 'minmax': lambda t: (t - t.min()) / (t.max() - t.min())}
def nominal(S): return S[np.isclose(S.w_random, 0.2) & np.isclose(S.w_groupkfold, 0.4)].iloc[0]
def summary(tbl, label):
    rows, sweeps = [], {}
    for name, f in SCORES.items():
        S = sweep(f(tbl)); sweeps[name] = S
        sole = S[S.n_tied == 1]; cb = sole[sole.champion == CAT]; cbt = S[(S.n_tied > 1) & S.champion.str.contains('CatBoost', regex=False)]
        nom = nominal(S)
        rows.append(dict(setting=label, score=name, catboost_sole_n=len(cb), catboost_sole_pct=round(100 * len(cb) / 231, 1),
                         catboost_sole_w_random_max=cb.w_random.max() if len(cb) else np.nan, ties_n=int((S.n_tied > 1).sum()),
                         catboost_ties_n=len(cbt), catboost_ties_w_random=';'.join(f'{x:.2f}' for x in sorted(set(cbt.w_random))),
                         lowest_w_random_other_sole_win=sole[sole.champion != CAT].w_random.min(),
                         votingphys_sole_pct=round(100 * (sole.champion == VPHYS).sum() / 231, 1), voting_sole_pct=round(100 * (sole.champion == VOTE).sum() / 231, 1),
                         vcomb_sole_pct=round(100 * (sole.champion == VCOMB).sum() / 231, 1),
                         nominal_champion=nom.champion, nominal_margin=round(nom.margin, 4)))
        if CATC in tbl.index:   # seven-candidate table only (the published six-candidate control keeps its columns)
            rows[-1].update(catc_sole_n=int((sole.champion == CATC).sum()), catc_sole_pct=round(100 * (sole.champion == CATC).sum() / 231, 1),
                            catc_sole_w_random_max=sole[sole.champion == CATC].w_random.max() if (sole.champion == CATC).any() else np.nan,
                            stacking_sole_pct=round(100 * (sole.champion == STACK).sum() / 231, 1),
                            lowest_w_random_non_catc_sole_win=sole[sole.champion != CATC].w_random.min(),
                            catc_ties_n=int(((S.n_tied > 1) & S.champion.str.contains(CATC, regex=False)).sum()))
    return pd.DataFrame(rows), sweeps

# ---------------- CONTROL (chain of custody) ----------------
# The NB11/NB12 run files saved before the 2026-11-30 correction of the ensemble members must reproduce this script's outputs
# as published before that date (six candidates: leaderboard weighted ranks + relative scores, and every column of the
# sweep summary). Those backups are not part of the public repository, so the control runs only where they exist.
ROOT = ROS.parent
SNAP = ROOT / '_master_snapshots/nb19_outputs_before_member_fix_20261130'
_B11 = ROOT / '_notebook_backups/NB11_before_member_fix_20261130/outputs'
_B12 = ROOT / '_notebook_backups/NB12_before_member_fix_20261130/outputs/summary/tables/all_runs_feature_family_ablation.csv'
if not (SNAP.exists() and _B11.exists() and _B12.exists()):
    print('CONTROL skipped: the pre-correction backups are not present (they are not part of the public repository)')
else:
    OLD = build_base(_B11, _B12)
    rk0 = OLD.rank(method='dense'); rel0 = OLD / OLD.min()
    lb0 = pd.DataFrame({'weighted_rank': (0.2 * rk0[P[0]] + 0.4 * rk0[P[1]] + 0.4 * rk0[P[2]]).round(4),
                        'relative_score_nominal': (0.2 * rel0[P[0]] + 0.4 * rel0[P[1]] + 0.4 * rel0[P[2]]).round(4)})
    pub_lb = pd.read_csv(SNAP / 'm26_leaderboard.csv').set_index('candidate')[['weighted_rank', 'relative_score_nominal']]
    c0, _ = summary(OLD, 'published_threads')
    pub_sw = pd.read_csv(SNAP / 'm26_sweep_summary.csv')
    ok_lb = bool(np.allclose(lb0.loc[pub_lb.index].values, pub_lb.values, atol=1e-9))
    import io
    c0_rt = pd.read_csv(io.StringIO(c0.to_csv(index=False)))  # same CSV round trip the published file went through ('' -> NaN)
    try:
        pd.testing.assert_frame_equal(c0_rt, pub_sw, check_dtype=False, atol=1e-9); ok_sw = True
    except AssertionError as e:
        print(e); ok_sw = False
    print('CONTROL (pre-fix run files -> published m26 outputs): leaderboard', 'PASS' if ok_lb else 'FAIL', '| sweep summary', 'PASS' if ok_sw else 'FAIL')
    assert ok_lb and ok_sw, 'control failed - the pre-fix run files do not reproduce the published m26 outputs'

# ---------------- CURRENT ----------------
rk = BASE.rank(method='dense'); lb = BASE.copy()
for p in P: lb[f'rank_{p}'] = rk[p]
lb['weighted_rank'] = (0.2 * rk[P[0]] + 0.4 * rk[P[1]] + 0.4 * rk[P[2]]).round(4)
rel = BASE / BASE.min(); lb['relative_score_nominal'] = (0.2 * rel[P[0]] + 0.4 * rel[P[1]] + 0.4 * rel[P[2]]).round(4)
lb.index.name = 'candidate'; lb.to_csv(OUT / 'm26_leaderboard.csv'); print(lb.round(4).to_string())
cur, sw = summary(BASE, 'published_threads')
for k, S in sw.items(): S.to_csv(OUT / f'm26_sweep_{k}.csv', index=False)
# (the six-candidate check "margin = 1 - 2*w_random in CatBoost's sole region" no longer applies: with seven candidates the
#  champion is CatBoost+Combined-all; its margins are written to m26_sweep_rank.csv and reported, not asserted.)
S = sw['rank']; m = S[(S.n_tied == 1) & (S.champion == CATC)]
print(f'CatBoost+Combined-all sole region (rank): {len(m)} of 231 weightings; margin range {m.margin.min():.3f}-{m.margin.max():.3f}')

# ---------------- thread sensitivity (nb19_m27) ----------------
TH = OUT / 'm27_thread_summary.csv'
th_rows = [cur]
if TH.exists():
    ts = pd.read_csv(TH).set_index(['candidate', 'protocol'])
    for col in ['12', '8', '4', '1']:
        t = BASE.copy()
        for cand in (VOTE, STACK, VCOMB, VPHYS):
            for p in P: t.loc[cand, p] = ts.loc[(cand, p), col]
        assert all(abs(ts.loc[(cand, p), '24'] - BASE.loc[cand, p]) < 1e-9 for cand in (VOTE, STACK, VCOMB, VPHYS) for p in P), 'm27 24-thread column != notebook means'
        th_rows.append(summary(t, f'threads_{col}')[0])
else:
    print('WARNING: m27_thread_summary.csv not found - thread rows skipped')
allrows = pd.concat(th_rows, ignore_index=True)
allrows.to_csv(OUT / 'm26_thread_sweep.csv', index=False)
cur.to_csv(OUT / 'm26_sweep_summary.csv', index=False)
pd.set_option('display.width', 250); print(allrows.to_string())
