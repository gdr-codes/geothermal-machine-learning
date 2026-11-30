# -*- coding: utf-8 -*-
"""nb19 M25 - Paper 3 derived quantities. Every value is
recomputed from producer outputs, never typed: NB12's run table (model_name == voting), nb19 M23 (leave-one-family-out +
CatBoost, with per-sample spatial predictions), the canonical dataset and NB12's own ratio code (cell 2, executed).
CONTROLS (stop on failure): the 12 published NB12 Voting means; the 4 published family ranks; the 3 published Wilcoxon p;
M23's Voting per-state RMSEs equal NB12's for the four NB12 families (pooled values therefore come from identical models).
Outputs (06_results/nb19): m25_family_summary.csv, m25_spatial_per_state.csv, m25_random_tests.csv, m25_missingness.csv,
m25_family_ranks.csv."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
ROS = Path(__file__).resolve().parents[1]; OUT = ROS / '06_results/nb19'
NBDIR = ROS / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks/12_ablation_feature_families_no_scripts'
runs = pd.read_csv(NBDIR / 'outputs/summary/tables/all_runs_feature_family_ablation.csv')
v = runs[runs.model_name == 'voting']
m23 = pd.read_csv(OUT / 'm23_runs.csv'); preds = pd.read_csv(OUT / 'm23_spatial_predictions.csv')
FAM = ['physical_only', 'combined_all', 'chemical_only', 'ratios_only']
def control(label, ok):
    print(f"  CONTROL {'OK ' if ok else 'FAIL'} {label}")
    if not ok: sys.exit(f'control failed: {label}')

W = {'random_split': 0.2, 'groupkfold': 0.4, 'spatial_holdout': 0.4}


def check_published(vv):
    """The values Paper 3 printed before 2026-11-30, when the ensemble members were corrected. Runs on the BACKED-UP pre-fix
    NB12 run file only - proves this code still reproduces them (chain of custody)."""
    mm = vv.groupby(['feature_family', 'protocol']).rmse.mean()
    pub = dict(zip([(f, p) for p in ['random_split', 'groupkfold', 'spatial_holdout'] for f in FAM],
                   [18.26, 18.67, 24.52, 27.46, 36.58, 31.95, 36.58, 36.10, 30.74, 28.35, 31.20, 34.16]))
    control('[pre-fix file] 12 published NB12 Voting means', all(abs(mm[k] - w) < 0.006 for k, w in pub.items()))
    r = vv[vv.protocol == 'random_split'].pivot(index='seed', columns='feature_family', values='rmse')
    for a, b, want in [('combined_all', 'physical_only', 0.084), ('physical_only', 'chemical_only', 0.002), ('chemical_only', 'ratios_only', 0.002)]:
        control(f'[pre-fix file] Wilcoxon {a} vs {b} = {want}', abs(stats.wilcoxon(r[a], r[b]).pvalue - want) < 0.0006)
    ro = {f: sum(w * pd.Series({g: round(mm[(g, p)], 2) for g in FAM}).rank(method='average')[f] for p, w in W.items()) for f in FAM}
    control('[pre-fix file] published ranks 2.4 / 1.2 / 3.2 / 3.2 under the rounded rule', [round(ro[f], 6) for f in FAM] == [2.4, 1.2, 3.2, 3.2])
    rs_ = {f: sum(w * pd.Series({g: mm[(g, p)] for g in FAM}).rank(method='dense')[f] for p, w in W.items()) for f in FAM}
    control('[pre-fix file] standard rule 2.2 / 1.2 / 3.4 / 3.2', [round(rs_[f], 6) for f in FAM] == [2.2, 1.2, 3.4, 3.2])


_OLD = ROS.parent / '_notebook_backups/NB12_before_member_fix_20261130/outputs/summary/tables/all_runs_feature_family_ablation.csv'
if _OLD.exists():  # chain-of-custody control; the pre-fix backup is not part of the public repository
    old = pd.read_csv(_OLD); check_published(old[old.model_name == 'voting'])

mean = v.groupby(['feature_family', 'protocol']).rmse.mean()

# per-state (NB12) and M23 identity for the four NB12 families
sp = v[v.protocol == 'spatial_holdout'][['feature_family', 'holdout_group', 'n_test', 'rmse', 'r2']]
m23sp = m23[(m23.model_name == 'voting') & (m23.protocol == 'spatial_holdout')]
j = sp.merge(m23sp, left_on=['feature_family', 'holdout_group'], right_on=['feature_family', 'holdout_group'], suffixes=('', '_m23'))
control('M23 Voting per-state RMSE == NB12 (24 rows)', len(j) == 24 and (j.rmse - j.rmse_m23).abs().max() < 1e-9)
sp.to_csv(OUT / 'm25_spatial_per_state.csv', index=False)

# family summary: equal weight (mean of runs) and pooled per sample, both models, all arms
rows = []
for (arm, model), g in m23.groupby(['feature_family', 'model_name']):
    pr = preds[(preds.feature_family == arm) & (preds.model_name == model)]
    s = g[g.protocol == 'spatial_holdout']
    rows.append(dict(feature_set=arm, model=model,
                     random=g[g.protocol == 'random_split'].rmse.mean(), groupkfold=g[g.protocol == 'groupkfold'].rmse.mean(),
                     spatial_equal_weight=s.rmse.mean(), spatial_pooled_per_sample=float(np.sqrt(np.mean((pr.y - pr.pred) ** 2))),
                     n_pooled=len(pr), spatial_r2_equal_weight=s.r2.mean(),
                     spatial_r2_without_wyoming=s[s.holdout_group != 'Wyoming'].r2.mean(),
                     spatial_r2_wyoming=float(s[s.holdout_group == 'Wyoming'].r2.iloc[0])))
S = pd.DataFrame(rows); S.to_csv(OUT / 'm25_family_summary.csv', index=False)
chk = S.set_index(['feature_set', 'model'])
control('M23 Voting equal-weight means == NB12 (four families, three protocols)',
        all(abs(chk.loc[(f, 'voting'), c] - mean[(f, p)]) < 1e-9 for f in FAM for c, p in
            [('random', 'random_split'), ('groupkfold', 'groupkfold'), ('spatial_equal_weight', 'spatial_holdout')]))
print(S.round(3).to_string(index=False))

# random-split tests on 10 seeds (Wilcoxon as published + Nadeau-Bengio corrected resampled t)
rs = v[v.protocol == 'random_split'].pivot(index='seed', columns='feature_family', values='rmse')
ntr, nte = int(v[v.protocol == 'random_split'].n_train.iloc[0]), int(v[v.protocol == 'random_split'].n_test.iloc[0])
tr = []
for a, b in [('combined_all', 'physical_only'), ('physical_only', 'chemical_only'), ('chemical_only', 'ratios_only')]:
    d = rs[a] - rs[b]; pw = stats.wilcoxon(rs[a], rs[b]).pvalue  # published-value check moved to check_published (pre-fix file)
    J = len(d); t = d.mean() / np.sqrt((1 / J + nte / ntr) * d.var(ddof=1))
    tr.append(dict(a=a, b=b, mean_diff=d.mean(), seeds_b_lower=int((d > 0).sum()), seeds_a_lower=int((d < 0).sum()),
                   wilcoxon_p=pw, nadeau_bengio_t=t, nadeau_bengio_p=2 * stats.t.sf(abs(t), J - 1), n_train=ntr, n_test=nte))
pd.DataFrame(tr).to_csv(OUT / 'm25_random_tests.csv', index=False); print(pd.DataFrame(tr).round(4).to_string(index=False))

# family ranks. STANDARD rule: dense rank of UNROUNDED mean RMSE per protocol, weights
# 0.2/0.4/0.4 - the rule nb19_m20 uses for Papers 1 and 2. CONTROL: the previously published 2.4/1.2/3.2/3.2 reproduce only with
# RMSE rounded to 0.01 and ties averaged (physical 36.5767 vs ions 36.5799 under GroupKFold); kept as a second column.
rk_old = {f: sum(w * pd.Series({g: round(mean[(g, p)], 2) for g in FAM}).rank(method='average')[f] for p, w in W.items()) for f in FAM}
rk = {f: sum(w * pd.Series({g: mean[(g, p)] for g in FAM}).rank(method='dense')[f] for p, w in W.items()) for f in FAM}
control('combined_all still ranks first under the standard rule', min(rk, key=rk.get) == 'combined_all')
print('family ranks, standard rule:', {f: round(rk[f], 4) for f in FAM}, '| rounded rule:', {f: round(rk_old[f], 4) for f in FAM})
pd.DataFrame([dict(feature_family=f, weighted_rank=rk[f], weighted_rank_rounded_ties_published=rk_old[f]) for f in FAM]).to_csv(OUT / 'm25_family_ranks.csv', index=False)

# missingness: NB12 cell 2 executed as written (ratios), then percent missing per feature
nb = json.load(open(NBDIR / '12_ablation_feature_families.ipynb', encoding='utf-8'))
ns = {}; cwd = os.getcwd(); os.chdir(NBDIR)
exec('\n'.join(l for l in ''.join(nb['cells'][1]['source']).split('\n') if not l.lstrip().startswith('%')), ns)
exec(''.join(nb['cells'][2]['source']), ns); os.chdir(cwd)
df, fmap = ns['df'], ns['feature_map']
fam_of = {c: f for f in ['physical_only', 'chemical_only', 'ratios_only'] for c in fmap[f]}
M = pd.DataFrame([dict(feature=c, family=fam_of[c], pct_missing=100 * df[c].isna().mean(), n=len(df)) for c in fmap['combined_all']])
control('32 features, 2,684 rows, depth 83.5%', len(M) == 32 and len(df) == 2684 and round(M.set_index('feature').pct_missing['Depth(ft)'], 1) == 83.5)
M.to_csv(OUT / 'm25_missingness.csv', index=False); print(M.round(1).to_string(index=False))
print('written m25_family_summary / m25_spatial_per_state / m25_random_tests / m25_family_ranks / m25_missingness')
