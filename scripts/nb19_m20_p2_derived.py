"""nb19 m20 - two DERIVED quantities quoted in Paper 2, computed from the published producer run files
(no model is fitted). Added 2026-11-11 so that both are bound in PROVENANCE.json.

1. Protocol-weighted ranks. NB10 (cell 2) defines the rule: within each protocol rank the candidates by
   mean RMSE (dense ranks, 1 = best), then weighted rank = 0.2 x random + 0.4 x GroupKFold + 0.4 x spatial.
   NB09 and NB11 save only an UNWEIGHTED average rank (overall_model_ranking.csv: CatBoost 2.33), so the
   published 1.8 / 1.00 / 2.0 exist only by applying NB10's rule to their run files. Pools: the seven
   NB09 tree models, the four NB11 ensembles, all eleven, and NB10's nine tuned configurations
   (control: must reproduce NB10's own config_weighted_ranking.csv).
2. R^2 of each held-out state's spatial-holdout predictions against the TRAINING-set mean (the baseline
   a deployed model could know), next to the standard r2_score, which uses the held-out state's own
   mean. Exact from the run file's RMSE: SSE = n * RMSE^2; R2_train = 1 - SSE / sum((y - mean_train)^2).
   Control: the same formula with the state's own mean must reproduce the run file's r2 column.

3. Spatial-holdout RMSE pooled per sample for Voting and Stacking (control: equal-weight mean = published 28.34 / 30.59).

Outputs: 06_results/nb19/m20_weighted_ranks.csv, m20_r2_training_mean.csv, m20_pooled_spatial.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks'
OUT = ROOT / '06_results' / 'nb19'
R09 = NB / '09_tree_family_benchmark_no_scripts/outputs/summary/tables/all_model_protocol_runs.csv'
R10 = NB / '10_tree_family_final_recommendation_no_scripts/outputs/summary/tables/all_top3_runs.csv'
R11 = NB / '11_other_ensemble_no_scripts/outputs/summary/tables/all_model_protocol_runs.csv'
W10 = NB / '10_tree_family_final_recommendation_no_scripts/outputs/summary/tables/config_weighted_ranking.csv'
DATA = ROOT / '03_data_processed' / 'geothermal_canonical_v2_0_0.csv'
WEIGHTS = {'random_split': 0.2, 'groupkfold': 0.4, 'spatial_holdout': 0.4}


def ranks(runs, key):
    m = runs.groupby([key, 'protocol']).rmse.mean().reset_index()
    m['rank'] = m.groupby('protocol').rmse.rank(method='dense')
    w = m.pivot(index=key, columns='protocol', values='rank')
    w['weighted_rank'] = sum(WEIGHTS[p] * w[p] for p in WEIGHTS)
    return w.reset_index().rename(columns={key: 'model', 'random_split': 'random_rank',
                                           'groupkfold': 'groupkfold_rank', 'spatial_holdout': 'spatial_rank'})


def main():
    r09, r10, r11 = pd.read_csv(R09), pd.read_csv(R10), pd.read_csv(R11)
    r10 = r10.assign(model_name=r10.model_name + ' ' + r10.config_id)
    parts = [ranks(r09, 'model_name').assign(pool='tree7'), ranks(r11, 'model_name').assign(pool='ens4'),
             ranks(pd.concat([r09, r11]), 'model_name').assign(pool='full11'),
             ranks(r10, 'model_name').assign(pool='nb10_nine')]
    wr = pd.concat(parts, ignore_index=True)
    wr['weighted_rank'] = wr.weighted_rank.round(2)

    # controls
    ctl = pd.read_csv(W10)
    mine = wr[wr.pool == 'nb10_nine'].set_index('model').weighted_rank
    for r in ctl.itertuples():
        if abs(mine[f'{r.model_name} {r.config_id}'] - r.weighted_rank) > 1e-9:
            sys.exit(f'FAIL control: NB10 {r.model_name} {r.config_id} {r.weighted_rank} vs {mine[r.model_name + " " + r.config_id]}')
    pick = lambda pool, m: float(wr[(wr.pool == pool) & (wr.model == m)].weighted_rank.iloc[0])
    # Controls = the values the paper prints. Since 2026-11-11 NB11's random-split Stacking uses ordinary KFold out-of-fold
    # predictions; since 2026-11-30 the NB11 members are NB10's current winners (XGBoost cfg_1, ExtraTrees cfg_2).
    for pool, m, pub in [('tree7', 'catboost', 1.8), ('ens4', 'voting', 1.2), ('ens4', 'stacking', 1.8), ('full11', 'catboost', 2.2), ('full11', 'voting', 2.4)]:
        if abs(pick(pool, m) - pub) > 1e-9:
            sys.exit(f'FAIL control: {pool} {m} = {pick(pool, m)}, published {pub}')

    df = pd.read_csv(DATA)
    rows = []
    for src, model, cfg, runs in [('NB10', 'gradient_boosting', 'cfg_1', pd.read_csv(R10)), ('NB09', 'catboost', None, r09), ('NB11', 'voting', None, r11)]:
        t = runs[(runs.model_name == model) & (runs.protocol == 'spatial_holdout')]
        if cfg: t = t[t.config_id == cfg]
        for r in t.itertuples():
            y = df.loc[df.State == r.holdout_group, 'Temperature(C)']
            mean_train = df.loc[df.State != r.holdout_group, 'Temperature(C)'].mean()
            if len(y) != r.n_test: sys.exit(f'FAIL: n mismatch {r.holdout_group}')
            sse = r.n_test * r.rmse ** 2
            r2_own = 1 - sse / ((y - y.mean()) ** 2).sum()
            if abs(r2_own - r.r2) > 1e-6: sys.exit(f'FAIL control: r2 own-mean {r2_own} vs run file {r.r2} ({model} {r.holdout_group})')
            rows.append(dict(source=src, model=model + (f' {cfg}' if cfg else ''), state=r.holdout_group, n=r.n_test,
                             rmse=r.rmse, r2_state_mean=r.r2, r2_training_mean=1 - sse / ((y - mean_train) ** 2).sum(),
                             state_temp_mean=y.mean(), state_temp_sd=y.std(), training_temp_mean=mean_train))
    r2 = pd.DataFrame(rows)

    # 3. spatial-holdout RMSE POOLED PER SAMPLE (each held-out sample weighted equally) next to the
    #    published equal-weight-per-state mean; exact from per-state RMSE and n: sqrt(sum n*rmse^2 / sum n)
    pooled = []
    for model in ['voting', 'stacking']:
        t = r11[(r11.model_name == model) & (r11.protocol == 'spatial_holdout')]
        pooled.append(dict(model=model, n=int(t.n_test.sum()), equal_weight_per_state=t.rmse.mean(),
                           pooled_per_sample=float(np.sqrt((t.n_test * t.rmse ** 2).sum() / t.n_test.sum()))))
    pooled = pd.DataFrame(pooled)
    for m, eq in [('voting', 28.34), ('stacking', 30.59)]:  # since 2026-11-30 (28.60 / 31.21 with the earlier members)
        if round(float(pooled.set_index('model').loc[m, 'equal_weight_per_state']), 2) != eq:
            sys.exit(f'FAIL control: {m} equal-weight spatial RMSE != published {eq}')

    OUT.mkdir(parents=True, exist_ok=True)
    wr.to_csv(OUT / 'm20_weighted_ranks.csv', index=False)
    r2.to_csv(OUT / 'm20_r2_training_mean.csv', index=False)
    pooled.to_csv(OUT / 'm20_pooled_spatial.csv', index=False)
    print(pooled.round(3).to_string(index=False))
    print('controls passed: NB10 nine-config ranks reproduced; 1.8 / 1.20 / 1.80 / 2.2 / 2.4 reproduced; r2 own-mean reproduced for every state')
    print(wr[wr.pool.isin(['tree7', 'ens4', 'full11'])].sort_values(['pool', 'weighted_rank']).to_string(index=False))
    print(r2[['model', 'state', 'n', 'rmse', 'r2_state_mean', 'r2_training_mean']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
