# -*- coding: utf-8 -*-
"""nb19 M23 - leave-one-family-out feature sets (Physical+Ions, Physical+Ratios, Ions+Ratios) and a CatBoost repeat of
the feature-family ablation, so that the contribution of each family and the model-dependence of the order can be checked.

NOTHING IS RETYPED: NB12's cells 1-2 are executed as written (data, ratios, feature_map, seeds) and the function
definitions of cell 3 (prepare_design_matrix, model_factory) are lifted with ast. The loops below mirror cell 3
line for line (same splits, GroupKFold on X_raw/groups_all, spatial holdout on states with n >= 30).
CatBoost's constructor is read from nb19_m5_m6_run.py (the settings that reproduce NB09's CatBoost).

CONTROLS (script stops if a hard control fails):
  HARD  Voting combined_all and ratios_only: every one of 21 runs equals NB12's stored row (|diff| < 1e-6).
  SOFT  CatBoost physical_plus_ions (= NB09's 20 features) vs NB09 CatBoost 20.00 / 30.81 / 27.52.
  SOFT  Voting physical_plus_ions vs NB11 Voting 18.49 / 32.68 / 28.60 (same three base learners).
Outputs: results/runs.csv (every run), results/spatial_predictions.csv (per sample, for pooled RMSE), results/summary.csv."""
import ast, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent; OUT = HERE.parent / '06_results' / 'nb19'; OUT.mkdir(exist_ok=True)
ROS = Path(__file__).resolve().parents[1]
NBDIR = ROS / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks/12_ablation_feature_families_no_scripts'
nb = json.load(open(NBDIR / '12_ablation_feature_families.ipynb', encoding='utf-8'))
src = lambda i: ''.join(nb['cells'][i]['source'])
os.chdir(NBDIR)  # cell 2 locates the project root from the working directory
ns = {}
exec('\n'.join(l for l in src(1).split('\n') if not l.lstrip().startswith('%')), ns)
exec(src(2), ns)
os.chdir(HERE)  # back to the script folder: nothing may be written into NB12's folder (CatBoost writes catboost_info)
tree = ast.parse(src(3))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]), 'nb12_cell3_defs', 'exec'), ns)
m5 = (ROS / '04_experiments/nb19_m5_m6_run.py').read_text(encoding='utf-8')
CB_CALL = re.search(r'CatBoostRegressor\(iterations=700[^)]*\)', m5.replace('\n', ' ')).group(0)
CB_CALL = re.sub(r'\s+', ' ', CB_CALL)
from catboost import CatBoostRegressor
ns['CatBoostRegressor'] = CatBoostRegressor
print('CatBoost constructor copied from m5:', CB_CALL)

df, fmap, TARGET, GROUP_COL = ns['df'], ns['feature_map'], ns['TARGET'], ns['GROUP_COL']
seeds = ns['run_seeds']
prep = ns['prepare_design_matrix']
order = fmap['combined_all']
phys, chem, rat = fmap['physical_only'], fmap['chemical_only'], fmap['ratios_only']
pick = lambda s: [c for c in order if c in s]
ARMS = dict(fmap)
ARMS['physical_plus_ions'] = pick(set(phys) | set(chem))
ARMS['physical_plus_ratios'] = pick(set(phys) | set(rat))
ARMS['ions_plus_ratios'] = pick(set(chem) | set(rat))
print({k: len(v) for k, v in ARMS.items()})
VOTING_ARMS = list(ARMS)  # all seven arms (the four NB12 families are the hard control)

def models(arm):
    out = {'catboost': eval(CB_CALL, ns).set_params(allow_writing_files=False)}  # logging only; predictions unaffected
    if arm in VOTING_ARMS: out['voting'] = ns['model_factory']()['voting']
    return out

y_all = df[TARGET]; groups_all = df[GROUP_COL]
vc = groups_all.value_counts(); eligible = vc[vc >= 30].index.tolist()
rows, preds = [], []
def rec(arm, name, proto, seed, grp, ntr, yte, p):
    rows.append(dict(feature_family=arm, model_name=name, protocol=proto, seed=seed, holdout_group=grp, n_features=len(ARMS[arm]),
                     n_train=ntr, n_test=len(yte), rmse=float(np.sqrt(np.mean((np.asarray(yte) - p) ** 2))),
                     r2=float(1 - np.sum((np.asarray(yte) - p) ** 2) / np.sum((np.asarray(yte) - np.mean(yte)) ** 2))))
t0 = time.time()
for arm, cols in ARMS.items():
    X_raw = df[cols].copy()
    for seed in seeds:
        a, b, ytr, yte = ns['train_test_split'](X_raw, y_all, test_size=0.2, random_state=seed)
        A, Bm = prep(a, b)
        for name, m in models(arm).items(): rec(arm, name, 'random_split', seed, 'NA', len(A), yte, m.fit(A, ytr).predict(Bm))
    for k, (tr, te) in enumerate(ns['GroupKFold'](n_splits=5).split(X_raw, y_all, groups_all), start=1):
        A, Bm = prep(X_raw.iloc[tr], X_raw.iloc[te])
        for name, m in models(arm).items(): rec(arm, name, 'groupkfold', 42, f'fold_{k}', len(A), y_all.iloc[te], m.fit(A, y_all.iloc[tr]).predict(Bm))
    for g in eligible:
        te = groups_all[groups_all == g].index; tr = groups_all[groups_all != g].index
        A, Bm = prep(X_raw.loc[tr], X_raw.loc[te])
        for name, m in models(arm).items():
            p = m.fit(A, y_all.loc[tr]).predict(Bm); rec(arm, name, 'spatial_holdout', 42, str(g), len(A), y_all.loc[te], p)
            preds.append(pd.DataFrame(dict(feature_family=arm, model_name=name, state=g, row=te, y=y_all.loc[te].values, pred=p)))
    print(f'  {arm:22s} done  ({time.time() - t0:.0f} s)', flush=True)
    if arm == 'combined_all':  # hard control as early as possible
        pass
R = pd.DataFrame(rows); R.to_csv(OUT / 'm23_runs.csv', index=False)
pd.concat(preds).to_csv(OUT / 'm23_spatial_predictions.csv', index=False)

print('\nHARD CONTROL - Voting runs vs NB12 stored rows')
pub = pd.read_csv(NBDIR / 'outputs/summary/tables/all_runs_feature_family_ablation.csv')
key = ['feature_family', 'model_name', 'protocol', 'holdout_group', 'seed']
pub['holdout_group'] = pub['holdout_group'].fillna('NA').astype(str)
mine = R[(R.model_name == 'voting') & R.feature_family.isin(['physical_only', 'chemical_only', 'combined_all', 'ratios_only'])].copy()
mine['holdout_group'] = mine['holdout_group'].astype(str)
j = mine.merge(pub[key + ['rmse']], on=key, suffixes=('', '_nb12'))
d = (j.rmse - j.rmse_nb12).abs()
print(f'  matched {len(j)} of {len(mine)} runs; max |diff| = {d.max():.2e}')
if len(j) != 84 or d.max() > 1e-6: sys.exit('HARD CONTROL FAILED - new arms are not trustworthy')

S = R.groupby(['feature_family', 'model_name', 'protocol']).rmse.mean().unstack()
P = pd.concat(preds); pooled = P.assign(se=(P.y - P.pred) ** 2).groupby(['feature_family', 'model_name']).se.mean().pow(0.5)
S['spatial_pooled_per_sample'] = pooled
S = S[['random_split', 'groupkfold', 'spatial_holdout', 'spatial_pooled_per_sample']].round(2)
S.to_csv(OUT / 'm23_summary.csv')
print('\nSOFT CONTROLS')
print('  CatBoost physical_plus_ions:', S.loc[('physical_plus_ions', 'catboost')].tolist()[:3], 'vs NB09 CatBoost [20.00, 30.81, 27.52]')
print('  Voting physical_plus_ions  :', S.loc[('physical_plus_ions', 'voting')].tolist()[:3], 'vs NB11 Voting [18.49, 32.68, 28.60]')
print('\nSUMMARY (RMSE degC; random/GKF/spatial = equal weight per seed/fold/state; last column pooled per sample, n = 2644)')
print(S.to_string())
per_state = R[R.protocol == 'spatial_holdout'].pivot_table(index=['feature_family', 'model_name'], columns='holdout_group', values='rmse').round(2)
per_state.to_csv(OUT / 'm23_spatial_per_state.csv'); print(per_state.to_string())
