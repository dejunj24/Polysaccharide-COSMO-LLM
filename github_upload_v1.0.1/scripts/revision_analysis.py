"""Additional analyses for the manuscript revision (v1.0.1): SI Table S4, main Table 5, and the numbers in Sections 3.3-3.6.

  item 1  masked residual chi vs total masked ln gamma / unmasked residual chi  (SI Table S4)
  item 4  number of distinct predicted chi values and exact match with training-set chi  (Section 3.3)
  item 5  permutation test of rows predicted wrongly by XGBoost + Qwen2.5-7B + Qwen2.5-32B  (Section 3.4)
  item 6  residual correlation and simple averaging of XGBoost and Qwen models, LLM training time  (Section 3.6, Table 5)

Reads only the frozen outputs in data/, results/llm/ and results/xgboost/. No model is retrained.

usage (from repo root):  python scripts/revision_analysis.py [--out_dir results/revision_v4]
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data_dir', default='data')
ap.add_argument('--llm_dir', default='results/llm')
ap.add_argument('--xgb_dir', default='results/xgboost')
ap.add_argument('--out_dir', default='results/revision_v4')
args = ap.parse_args()
OUT = args.out_dir
os.makedirs(OUT, exist_ok=True)
KEY = ['polymer_id', 'solvent', 'T_C']
SEEDS = [42, 123, 999]
MODELS = ['tinyllama', 'qwen7b', 'qwen32b']
rng = np.random.default_rng(0)

ds = pd.read_csv(os.path.join(args.data_dir, 'main_dataset_2100.csv'))
ds['T_C'] = ds['T_C'].astype(int)
ds = ds.rename(columns={'solvent_id': 'solvent'}) if 'solvent_id' in ds.columns else ds


def load(split):
    x = pd.read_csv(os.path.join(args.xgb_dir, f'xgb_rows_{split}.csv'))
    x['T_C'] = x['T_C'].astype(int)
    x['y'] = x['label'].astype(int)
    for mk in MODELS:
        p = pd.concat([pd.read_csv(os.path.join(args.llm_dir, mk, 'seed42', split, f'pred_fold{k}.csv'))
                       for k in range(1, 6)])
        p['T_C'] = p['T_C'].astype(int)
        p = p[KEY + ['smiles_cls', 'smiles_chi', 'smiles_raw']].rename(
            columns={'smiles_cls': f'{mk}_cls', 'smiles_chi': f'{mk}_chi', 'smiles_raw': f'{mk}_raw'})
        x = x.merge(p, on=KEY, how='left', validate='1:1')
        x[f'{mk}_wrong'] = ((x[f'{mk}_cls'] == 'incompatible').astype(int) != x.y).astype(int)
    x['pmean'] = x[[f'clf_prob_s{s}' for s in SEEDS]].mean(axis=1)
    x['rmean'] = x[[f'reg_chi_s{s}' for s in SEEDS]].mean(axis=1)
    x['xgb_wrong'] = ((x.pmean >= 0.5).astype(int) != x.y).astype(int)
    return x


X = {s: load(s) for s in ('polymer', 'solvent')}

# ---------------------------------------------------------------- item 1
# residual chi (label) vs total masked ln gamma (residual + combinatorial)
d = ds.copy()
lab_res = d.chi >= 0.5
rows = []
for name, col in (('total masked ln gamma (residual + combinatorial)', 'lng_tot_masked'),
                  ('residual chi without end-cap masking', 'chi_res_unmasked')):
    v = d[col]
    lab = v >= 0.5
    rows.append(dict(
        comparison=name, n=len(d),
        pearson_r=stats.pearsonr(d.chi, v)[0], spearman_rho=stats.spearmanr(d.chi, v)[0],
        mean_diff=float((v - d.chi).mean()), sd_diff=float((v - d.chi).std()),
        incompat_frac_residual=float(lab_res.mean()), incompat_frac_other=float(lab.mean()),
        label_agreement=float((lab == lab_res).mean()), n_flips=int((lab != lab_res).sum()),
        flips_incompat_to_compat=int((lab_res & ~lab).sum()), flips_compat_to_incompat=int((~lab_res & lab).sum())))
s1 = pd.DataFrame(rows)
s1.to_csv(os.path.join(OUT, 'item1_chi_vs_total.csv'), index=False)

d['flip'] = (d.lng_tot_masked >= 0.5) != lab_res
by_cls = d.groupby('solvent_class').agg(n=('chi', 'size'), comb_mean=('lng_comb', 'mean'),
                                        incompat_residual=('chi', lambda s: (s >= 0.5).mean()),
                                        incompat_total=('lng_tot_masked', lambda s: (s >= 0.5).mean()),
                                        flips=('flip', 'sum')).reset_index()
by_cls.to_csv(os.path.join(OUT, 'item1_by_solvent_class.csv'), index=False)
by_solv = d.groupby('solvent').agg(n=('chi', 'size'), comb_mean=('lng_comb', 'mean'),
                                   incompat_residual=('chi', lambda s: (s >= 0.5).mean()),
                                   incompat_total=('lng_tot_masked', lambda s: (s >= 0.5).mean()),
                                   flips=('flip', 'sum')).reset_index().sort_values('comb_mean')
by_solv.to_csv(os.path.join(OUT, 'item1_by_solvent.csv'), index=False)
water_pw = d[(d.solvent == 'water') & d.polymer_id.isin(['P03', 'P30', 'P33'])][
    ['polymer_id', 'T_C', 'chi', 'lng_comb', 'lng_tot_masked']]
water_pw.to_csv(os.path.join(OUT, 'item1_water_P03_P30_P33.csv'), index=False)

# ---------------------------------------------------------------- item 4
# how often a predicted chi equals a chi value that appeared in that fold's training answers
ans = [json.loads(l) for l in open(os.path.join(args.data_dir, 'main_smiles.jsonl'))]
A = pd.DataFrame(ans)
A['T_C'] = A['T_C'].astype(int)
A['ans_chi'] = A.answer.str.extract(r'chi\s*=\s*(-?\d+\.?\d*)')[0].astype(float).round(3)

rows4 = []
for split, fcol in (('polymer', 'fold_polymer'), ('solvent', 'fold_solvent')):
    x = X[split].merge(A[KEY + [fcol, 'ans_chi']], on=KEY, how='left', validate='1:1')
    for k in range(1, 6):
        train_vals = set(A.loc[A[fcol] != k, 'ans_chi'].round(3))
        m = x[fcol] == k
        x.loc[m, 'n_train_vals'] = len(train_vals)
        for mk in MODELS + ['xgb']:
            pred = (x.loc[m, f'{mk}_chi'] if mk != 'xgb' else x.loc[m, 'rmean']).round(3)
            x.loc[m, f'{mk}_hit'] = pred.isin(train_vals).values
        # same-partner match: same polymer & T (solvent split) or same solvent & T (polymer split)
        tr = A[A[fcol] != k]
        grp = ['polymer_id', 'T_C'] if split == 'solvent' else ['solvent', 'T_C']
        partner = tr.groupby(grp).ans_chi.apply(set)
        for mk in MODELS:
            pv = x.loc[m, f'{mk}_chi'].round(3)
            keys = list(zip(*[x.loc[m, g] for g in grp]))
            x.loc[m, f'{mk}_partnerhit'] = [p in partner.get(kk, set()) for p, kk in zip(pv, keys)]
    for mk in MODELS + ['xgb']:
        pred = x[f'{mk}_chi'] if mk != 'xgb' else x['rmean']
        r = dict(split=split, model=mk, n=len(x), exact_train_match=float(x[f'{mk}_hit'].mean()),
                 n_distinct_pred=int(pred.round(3).nunique()), n_distinct_true=int(x.chi.round(3).nunique()))
        if mk != 'xgb':
            r['match_same_partner'] = float(x[f'{mk}_partnerhit'].mean())
            hit = x[f'{mk}_hit'].astype(bool)
            r['mae_when_match'] = float((pred[hit] - x.chi[hit]).abs().mean()) if hit.any() else np.nan
            r['mae_when_new'] = float((pred[~hit] - x.chi[~hit]).abs().mean()) if (~hit).any() else np.nan
        rows4.append(r)
    # chance level: a uniform draw on the 3-decimal grid over the training range
    lo, hi = A.ans_chi.min(), A.ans_chi.max()
    rows4.append(dict(split=split, model='chance (uniform 3-dp grid)', n=len(x),
                      exact_train_match=float(A.ans_chi.nunique() / ((hi - lo) * 1000 + 1))))
t4 = pd.DataFrame(rows4)
t4.to_csv(os.path.join(OUT, 'item4_exact_match.csv'), index=False)

# ---------------------------------------------------------------- item 5
# are shared errors more frequent than expected by chance?
rows5 = []
NPERM = 10000
for split, gcol in (('solvent', 'solvent'), ('polymer', 'polymer_id')):
    x = X[split]
    W = x[['xgb_wrong', 'qwen7b_wrong', 'qwen32b_wrong']].values.astype(bool)
    obs = int(W.all(axis=1).sum())
    p = W.mean(axis=0)
    exp_indep = len(x) * p.prod()
    # null A: shuffle each model's errors over all rows (keeps overall error rates)
    nullA = np.empty(NPERM)
    for i in range(NPERM):
        nullA[i] = (W[:, 0] & rng.permutation(W[:, 1]) & rng.permutation(W[:, 2])).sum()
    # null B: shuffle within each group (keeps per-solvent / per-polymer error rates)
    groups = [np.where(x[gcol].values == g)[0] for g in x[gcol].unique()]
    nullB = np.empty(NPERM)
    for i in range(NPERM):
        tot = 0
        for idx in groups:
            a = W[idx, 0]; b = rng.permutation(W[idx, 1]); c = rng.permutation(W[idx, 2])
            tot += (a & b & c).sum()
        nullB[i] = tot
    rows5.append(dict(split=split, observed_all3_wrong=obs, err_rate_xgb=p[0], err_rate_qwen7b=p[1],
                      err_rate_qwen32b=p[2], expected_independent=exp_indep,
                      nullA_mean=nullA.mean(), nullA_p95=np.percentile(nullA, 95),
                      nullA_p=(1 + (nullA >= obs).sum()) / (NPERM + 1), ratio_obs_to_nullA=obs / nullA.mean(),
                      nullB_mean=nullB.mean(), nullB_p95=np.percentile(nullB, 95),
                      nullB_p=(1 + (nullB >= obs).sum()) / (NPERM + 1), ratio_obs_to_nullB=obs / nullB.mean()))
    # pairwise phi coefficients of error indicators
    for a, b in (('xgb', 'qwen7b'), ('xgb', 'qwen32b'), ('qwen7b', 'qwen32b')):
        rows5.append(dict(split=split, pair=f'{a}-{b}',
                          phi_error=stats.pearsonr(x[f'{a}_wrong'], x[f'{b}_wrong'])[0]))
t5 = pd.DataFrame(rows5)
t5.to_csv(os.path.join(OUT, 'item5_shared_errors.csv'), index=False)

# ---------------------------------------------------------------- item 6a
rows6 = []
for split, gcol in (('polymer', 'polymer_id'), ('solvent', 'solvent')):
    x = X[split]
    rx = x.rmean - x.chi
    for mk in ('qwen7b', 'qwen32b'):
        rl = x[f'{mk}_chi'] - x.chi
        avg = (x.rmean + x[f'{mk}_chi']) / 2
        # cluster bootstrap CI for MAE(avg) - MAE(best single)
        g = x.groupby(gcol); ng = g.size().values; G = len(ng)
        ae_avg = g.apply(lambda d: (((d.rmean + d[f'{mk}_chi']) / 2) - d.chi).abs().sum()).values
        ae_x = g.apply(lambda d: (d.rmean - d.chi).abs().sum()).values
        ae_l = g.apply(lambda d: (d[f'{mk}_chi'] - d.chi).abs().sum()).values
        best = 'xgb' if ae_x.sum() < ae_l.sum() else mk
        ae_b = ae_x if best == 'xgb' else ae_l
        idx = rng.integers(0, G, (2000, G)); den = ng[idx].sum(1)
        diff = ae_avg[idx].sum(1) / den - ae_b[idx].sum(1) / den
        rows6.append(dict(split=split, llm=mk,
                          resid_pearson=stats.pearsonr(rx, rl)[0], resid_spearman=stats.spearmanr(rx, rl)[0],
                          mae_xgb=float(rx.abs().mean()), mae_llm=float(rl.abs().mean()),
                          mae_average=float((avg - x.chi).abs().mean()), best_single=best,
                          mae_avg_minus_best=float(ae_avg.sum() / ng.sum() - ae_b.sum() / ng.sum()),
                          ci_lo=float(np.percentile(diff, 2.5)), ci_hi=float(np.percentile(diff, 97.5))))
t6 = pd.DataFrame(rows6)
t6.to_csv(os.path.join(OUT, 'item6_residual_correlation.csv'), index=False)

# ---------------------------------------------------------------- item 6b: logged LLM training time
rows = []
for mk in MODELS:
    for split in ('polymer', 'solvent'):
        for k in range(1, 6):
            f = os.path.join(args.llm_dir, mk, 'seed42', split, f'trainlog_fold{k}.json')
            if not os.path.exists(f):
                continue
            last = [e for e in json.load(open(f)) if 'train_runtime' in e]
            rows.append(dict(model=mk, split=split, fold=k, train_runtime_s=last[-1]['train_runtime'] if last else np.nan))
tt = pd.DataFrame(rows)
tt.to_csv(os.path.join(OUT, 'item6_llm_train_runtime.csv'), index=False)

print('wrote', sorted(os.listdir(OUT)))
