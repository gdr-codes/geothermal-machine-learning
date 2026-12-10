# -*- coding: utf-8 -*-
"""nb19 M27 - XGBoost thread-count sensitivity of the Paper 4 leaderboard candidates (2026-11-12).
Question: Paper 4's leaderboard has four candidates that contain XGBoost (NB11 Voting, NB11 Stacking, NB12 Voting +
combined-all, NB12 Voting + physical-only). XGBoost's results depend on its CPU thread count. How much do these
four candidates' protocol means move across thread counts 24 (= published: all 24 cores of the original machine), 12, 8, 4, 1?

Notes: (1) NB11 Stacking under random split is fitted WITHOUT groups (ordinary KFold OOF), as NB11 has
done since the 2026-11-11 fix; (2) the two NB12 Voting variants are added, using NB12's own cells executed as written (the
nb19_m23 method). Only the base XGBoost's n_jobs varies; everything else is the notebooks' code and folds.

HARD CONTROLS (script stops): at 24 threads every run equals the published row (|diff| < 1e-6):
  NB11 voting + stacking vs 11_other_ensemble .../all_model_protocol_runs.csv (21 + 21 runs);
  NB12 voting combined_all + physical_only vs 12_ablation .../all_runs_feature_family_ablation.csv (21 + 21 runs).
Outputs: 06_results/nb19/m27_thread_runs.csv, m27_thread_summary.csv (protocol mean per candidate x thread count)."""
import ast, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, GroupKFold, KFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import VotingRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent; ROS = HERE.parent; OUT = ROS / '06_results' / 'nb19'
NBS = ROS / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks'
THREADS = [24, 12, 8, 4, 1]
rows = []
t0 = time.time()

# ---------------- NB11 (data, preprocessing and folds as NB09/NB11: State dropped, median impute) ----------------
df = pd.read_csv(ROS / '03_data_processed' / 'geothermal_canonical_v2_0_0.csv')
TARGET, GROUP = 'Temperature(C)', 'State'
X_raw = df[[c for c in df.columns if c not in (TARGET, GROUP)]].copy()
y_all, groups_all = df[TARGET].copy(), df[GROUP].copy()
assert X_raw.shape[1] == 20, X_raw.shape
num_cols = list(X_raw.columns)
def prep11(tr, te):
    tr, te = tr.copy(), te.copy(); imp = SimpleImputer(strategy='median')
    tr[num_cols] = imp.fit_transform(tr[num_cols]); te[num_cols] = imp.transform(te[num_cols]); return tr, te
folds = [('random_split', 'NA', s, *train_test_split(X_raw.index, test_size=0.2, random_state=s)) for s in range(10)]
folds += [('groupkfold', f'fold_{k}', 42, X_raw.index[tr], X_raw.index[te])
          for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X_raw, y_all, groups_all), start=1)]
vc = groups_all.value_counts()
folds += [('spatial_holdout', str(g), 42, groups_all.index[groups_all != g], groups_all.index[groups_all == g]) for g in vc[vc >= 30].index]

class ManualGroupStackingRegressor:  # NB11 cell 3
    def __init__(self, estimators, meta_learner=None, n_splits=5):
        self.estimators, self.meta_learner, self.n_splits = estimators, meta_learner or Ridge(alpha=1.0), n_splits
    def fit(self, X, y, groups=None):
        cv = GroupKFold(n_splits=self.n_splits) if groups is not None else KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        kw = {'groups': groups} if groups is not None else {}
        mX = np.zeros((len(y), len(self.estimators)))
        for i, (_, est) in enumerate(self.estimators): mX[:, i] = cross_val_predict(clone(est), X, y, cv=cv, **kw)
        self.meta_learner_ = clone(self.meta_learner).fit(mX, y)
        self.fitted_ = [(n, clone(e).fit(X, y)) for n, e in self.estimators]; return self
    def predict(self, X): return self.meta_learner_.predict(np.column_stack([e.predict(X) for _, e in self.fitted_]))

def base(nt):  # NB11 model_factory() base estimators; only XGBoost's n_jobs varies
    return [('gbm', GradientBoostingRegressor(n_estimators=350, learning_rate=0.05, max_depth=3, random_state=42)),
            ('xgb', XGBRegressor(n_estimators=450, learning_rate=0.05, max_depth=5, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=nt)),
            ('et', ExtraTreesRegressor(n_estimators=600, max_depth=20, min_samples_leaf=1, n_jobs=-1, random_state=42))]
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
prepped = [(p, u, s, *prep11(X_raw.loc[tr], X_raw.loc[te]), y_all.loc[tr], y_all.loc[te]) for p, u, s, tr, te in folds]
for nt in THREADS:
    for p, u, s, A, B, ytr, yte in prepped:
        v = VotingRegressor(estimators=base(nt)).fit(A, ytr)
        rows.append(dict(candidate='Voting (NB11)', threads=nt, protocol=p, holdout_group=u, seed=s, rmse=rmse(yte, v.predict(B))))
        st = ManualGroupStackingRegressor(estimators=base(nt))
        st.fit(A, ytr) if p == 'random_split' else st.fit(A, ytr, groups=groups_all.loc[A.index].values)  # NB11 since 2026-11-11
        rows.append(dict(candidate='Stacking (NB11)', threads=nt, protocol=p, holdout_group=u, seed=s, rmse=rmse(yte, st.predict(B))))
    print(f'NB11 threads {nt} done ({time.time() - t0:.0f} s)', flush=True)
    if nt == 24:  # hard control as early as possible
        pub = pd.read_csv(NBS / '11_other_ensemble_no_scripts/outputs/summary/tables/all_model_protocol_runs.csv')
        pub['holdout_group'] = pub['holdout_group'].fillna('NA').astype(str)
        R = pd.DataFrame([r for r in rows if r['threads'] == 24]); R['model_name'] = R.candidate.map({'Voting (NB11)': 'voting', 'Stacking (NB11)': 'stacking'})
        m = R.merge(pub, on=['model_name', 'protocol', 'holdout_group', 'seed'], suffixes=('', '_pub'))
        d = (m.rmse - m.rmse_pub).abs()
        print(f'  CONTROL NB11: {len(m)} runs matched, max |diff| {d.max():.2e}', flush=True)
        assert len(m) == 42 and d.max() < 1e-6, 'NB11 control FAILED - stop'

# ---------------- NB12 Voting variants (NB12 cells executed as written; nb19_m23 method) ----------------
NB12 = NBS / '12_ablation_feature_families_no_scripts'
nb = json.load(open(NB12 / '12_ablation_feature_families.ipynb', encoding='utf-8'))
src = lambda i: ''.join(nb['cells'][i]['source'])
ns = {}; cwd = os.getcwd(); os.chdir(NB12)
exec('\n'.join(l for l in src(1).split('\n') if not l.lstrip().startswith('%')), ns); exec(src(2), ns)
os.chdir(cwd)
tree = ast.parse(src(3))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]), 'nb12_cell3_defs', 'exec'), ns)
d12, fmap, T12, G12, seeds, prep12 = ns['df'], ns['feature_map'], ns['TARGET'], ns['GROUP_COL'], ns['run_seeds'], ns['prepare_design_matrix']
y12, g12 = d12[T12], d12[G12]; vc12 = g12.value_counts(); elig = vc12[vc12 >= 30].index.tolist()
def voting12(nt):
    v = ns['model_factory']()['voting']; v.set_params(xgb__n_jobs=nt); return v
CAND12 = {'combined_all': 'Voting+Combined-all (NB12)', 'physical_only': 'Voting+Physical-only (NB12)'}
pre12 = []
for fam in CAND12:
    Xr = d12[fmap[fam]].copy()
    for s in seeds:
        a, b, ytr, yte = ns['train_test_split'](Xr, y12, test_size=0.2, random_state=s); A, B = prep12(a, b); pre12.append((fam, 'random_split', 'NA', s, A, B, ytr, yte))
    for k, (tr, te) in enumerate(ns['GroupKFold'](n_splits=5).split(Xr, y12, g12), start=1):
        A, B = prep12(Xr.iloc[tr], Xr.iloc[te]); pre12.append((fam, 'groupkfold', f'fold_{k}', 42, A, B, y12.iloc[tr], y12.iloc[te]))
    for g in elig:
        te = g12[g12 == g].index; tr = g12[g12 != g].index
        A, B = prep12(Xr.loc[tr], Xr.loc[te]); pre12.append((fam, 'spatial_holdout', str(g), 42, A, B, y12.loc[tr], y12.loc[te]))
for nt in THREADS:
    for fam, p, u, s, A, B, ytr, yte in pre12:
        rows.append(dict(candidate=CAND12[fam], threads=nt, protocol=p, holdout_group=u, seed=s, rmse=rmse(yte, voting12(nt).fit(A, ytr).predict(B))))
    print(f'NB12 threads {nt} done ({time.time() - t0:.0f} s)', flush=True)
    if nt == 24:
        pub = pd.read_csv(NB12 / 'outputs/summary/tables/all_runs_feature_family_ablation.csv')
        pub = pub[(pub.model_name == 'voting') & pub.feature_family.isin(CAND12)].copy()
        pub['holdout_group'] = pub['holdout_group'].fillna('NA').astype(str); pub['candidate'] = pub.feature_family.map(CAND12)
        R = pd.DataFrame([r for r in rows if r['threads'] == 24 and r['candidate'] in CAND12.values()])
        m = R.merge(pub, on=['candidate', 'protocol', 'holdout_group', 'seed'], suffixes=('', '_pub'))
        d = (m.rmse - m.rmse_pub).abs()
        print(f'  CONTROL NB12: {len(m)} runs matched, max |diff| {d.max():.2e}', flush=True)
        assert len(m) == 42 and d.max() < 1e-6, 'NB12 control FAILED - stop'

runs = pd.DataFrame(rows); runs.to_csv(OUT / 'm27_thread_runs.csv', index=False)
summ = runs.groupby(['candidate', 'protocol', 'threads'])['rmse'].mean().unstack('threads')[THREADS]
summ['max_minus_min'] = summ.max(axis=1) - summ.min(axis=1)
summ.to_csv(OUT / 'm27_thread_summary.csv')
pd.set_option('display.width', 200); print(summ.round(4).to_string()); print(f'total {time.time() - t0:.0f} s')
