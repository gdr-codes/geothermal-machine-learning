"""nb19 m22 - would tuning CatBoost like NB10 tuned GB/XGBoost/Extra Trees change its result?
Self-contained: NB10's outer folds are rebuilt here verbatim from NB10 cell 2 (same grid, folds, seeds and
selection rules).

Control  cfg_0 = NB09 settings with NB09's seed convention (42 everywhere) must reproduce the published CatBoost row
         (random 20.00, GroupKFold 30.81, spatial 27.52) - the run STOPS otherwise.
Grid     cfg_0..cfg_3 (cfg_0 = NB09 fixed settings), NB10 seed convention (random split: seed = split seed; grouped: 42).
A        NB10 rule on the reported folds: dense rank per protocol, weights 0.2/0.4/0.4 (selection-biased).
B        Nested: per outer fold the config is chosen on outer-train only (GroupKFold(4) inner for grouped protocols,
         KFold(5) for random), then scored on the untouched outer fold.
Outputs (06_results/nb19): m22_catboost_config_summary.csv (A), m22_catboost_nested.csv (B, per protocol),
         m22_catboost_all_scores.csv (every fit).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '03_data_processed' / 'geothermal_canonical_v2_0_0.csv'
OUT = ROOT / '06_results' / 'nb19'
NB09_SUMMARY = (ROOT / 'github_org_bootstrap' / 'phd-geothermal-ml' / 'manual_bootstrap' / 'step_by_step_notebooks'
                / '09_tree_family_benchmark_no_scripts' / 'outputs' / 'summary' / 'tables' / 'all_model_protocol_summary.csv')
W = {'random_split': 0.2, 'groupkfold': 0.4, 'spatial_holdout': 0.4}
GRID = {
    'cfg_0': dict(iterations=700, learning_rate=0.04, depth=6),                 # NB09 fixed settings
    'cfg_1': dict(iterations=500, learning_rate=0.05, depth=5),
    'cfg_2': dict(iterations=900, learning_rate=0.03, depth=7),
    'cfg_3': dict(iterations=1100, learning_rate=0.03, depth=8, l2_leaf_reg=5),
}

df = pd.read_csv(DATA)
if len(df) != 2684: sys.exit(f'FAIL: expected the pinned 2,684-row canonical v2, got {len(df)}')
X_raw = df[[c for c in df.columns if c not in ('Temperature(C)', 'State')]].copy()
y_all, groups_all = df['Temperature(C)'].copy(), df['State'].copy()

# ---- NB10's outer folds, exactly (verbatim from NB10 cell 2) ----
outer = []
for seed in range(10):
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=seed)
    outer.append(('random_split', f'seed_{seed}', seed, tr, te))
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X_raw, y_all, groups_all), start=1):
    outer.append(('groupkfold', f'fold_{k}', 42, tr, te))
vc = groups_all.value_counts()
for g in vc[vc >= 30].index:
    outer.append(('spatial_holdout', str(g), 42, np.where(groups_all.values != g)[0], np.where(groups_all.values == g)[0]))


def rmse(a, b): return float(np.sqrt(mean_squared_error(a, b)))


def fit_score(cfg, seed, Xtr, ytr, Xte, yte):
    imp = SimpleImputer(strategy='median')
    m = CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False, **GRID[cfg])
    m.fit(imp.fit_transform(Xtr), ytr)
    return rmse(yte, m.predict(imp.transform(Xte)))


def inner_mean(cfg, seed, protocol, Xtr, ytr, gtr):
    cv = KFold(5, shuffle=True, random_state=seed) if protocol == 'random_split' else GroupKFold(4)
    split = cv.split(Xtr, ytr) if protocol == 'random_split' else cv.split(Xtr, ytr, gtr)
    return np.mean([fit_score(cfg, seed, Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], ytr.iloc[b]) for a, b in split])


def main():
    rows = []
    for protocol, unit, seed, tr, te in outer:
        Xtr, Xte, ytr, yte = X_raw.iloc[tr], X_raw.iloc[te], y_all.iloc[tr], y_all.iloc[te]
        gtr = groups_all.iloc[tr]
        rows.append(dict(kind='control', protocol=protocol, unit=unit, config_id='cfg_0', rmse=fit_score('cfg_0', 42, Xtr, ytr, Xte, yte)))
        for cfg in GRID:
            rows.append(dict(kind='outer', protocol=protocol, unit=unit, config_id=cfg, rmse=fit_score(cfg, seed, Xtr, ytr, Xte, yte)))
            rows.append(dict(kind='inner', protocol=protocol, unit=unit, config_id=cfg, rmse=inner_mean(cfg, seed, protocol, Xtr, ytr, gtr)))
        print(protocol, unit, 'done', flush=True)
    runs = pd.DataFrame(rows)

    pub = pd.read_csv(NB09_SUMMARY).query("model_name == 'catboost'").set_index('protocol')['rmse']
    ctl = runs[runs.kind == 'control'].groupby('protocol')['rmse'].mean()
    if (ctl - pub[ctl.index]).abs().max() > 1e-6:
        sys.exit(f'FAIL control: {ctl.to_dict()} vs published {pub.to_dict()}')

    O = runs[runs.kind == 'outer']
    summ = O.groupby(['config_id', 'protocol'])['rmse'].mean().unstack('protocol')[list(W)]
    summ['weighted_rank'] = sum(summ[list(W)].rank(method='dense')[p] * w for p, w in W.items())
    I = runs[runs.kind == 'inner']
    pick = I.loc[I.groupby(['protocol', 'unit'])['rmse'].idxmin(), ['protocol', 'unit', 'config_id']]
    nested = pick.merge(O, on=['protocol', 'unit', 'config_id'])
    nsum = nested.groupby('protocol')['rmse'].mean().rename('nested_rmse').to_frame()
    nsum['published_untuned_rmse'] = pub[nsum.index]
    nsum['best_single_config_rmse'] = summ[list(W)].min()[nsum.index]
    nsum['nested_minus_untuned'] = nsum.nested_rmse - nsum.published_untuned_rmse
    nsum['best_single_minus_untuned'] = nsum.best_single_config_rmse - nsum.published_untuned_rmse
    nsum['picks'] = nested.groupby('protocol')['config_id'].apply(lambda s: ','.join(s))
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / 'm22_catboost_all_scores.csv', index=False)
    summ.to_csv(OUT / 'm22_catboost_config_summary.csv')
    nsum.reset_index().to_csv(OUT / 'm22_catboost_nested.csv', index=False)
    print('control passed: NB09 CatBoost reproduced to 1e-6 under all three protocols')
    print(summ.round(3).to_string()); print(nsum.round(3).to_string())


if __name__ == '__main__':
    main()
