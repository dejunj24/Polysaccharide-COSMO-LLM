import argparse, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score

KEY = ['polymer_id', 'solvent', 'T_C']
SEEDS = [42, 123, 999]
MODELS = ['tinyllama', 'qwen7b', 'qwen32b']
TWINS = ['P01', 'P02', 'P25', 'P36']
EXTRAP = ['P09', 'P33', 'P39']


def show(title, df):
    print(f'\n== {title} ==')
    print(df.round(3).to_string(index=False))


def cm(y, p, score=None):
    r = dict(acc=float((y == p).mean()), f1=f1_score(y, p, zero_division=0),
             mcc=matthews_corrcoef(y, p))
    r['auc'] = roc_auc_score(y, score) if score is not None and len(set(y)) > 1 else np.nan
    return r


def load(split, xgb_dir, llm_dir):
    x = pd.read_csv(os.path.join(xgb_dir, f'xgb_rows_{split}.csv'))
    x['T_C'] = x['T_C'].astype(int)
    x['y'] = x['label'].astype(int)
    print(f'[{split}] label vs chi>=0.5 mismatches:', int(((x.chi >= 0.5).astype(int) != x.y).sum()))
    for mk in MODELS:
        p = pd.concat(
            [pd.read_csv(os.path.join(llm_dir, mk, 'seed42', split, f'pred_fold{k}.csv')) for k in range(1, 6)]
        )
        p['T_C'] = p['T_C'].astype(int)
        p = p[KEY + ['true_cls', 'smiles_cls', 'smiles_chi', 'names_cls', 'names_chi']]
        p = p.rename(columns={c: f'{mk}_{c}' for c in p.columns if c not in KEY})
        x = x.merge(p, on=KEY, how='left', validate='1:1')
        for pt in ('smiles', 'names'):
            assert x[f'{mk}_{pt}_cls'].isin(['compatible', 'incompatible']).all(), (mk, pt, 'malformed')
            assert x[f'{mk}_{pt}_chi'].notna().all(), (mk, pt, 'chi NaN')
        mis = int(((x[f'{mk}_true_cls'] == 'incompatible').astype(int) != x.y).sum())
        if mis:
            print(f'  WARNING {mk}: true_cls disagrees with label on {mis} rows')
    # per-row derived columns
    for s in SEEDS:
        x[f'xc_{s}'] = ((x[f'clf_prob_s{s}'] >= 0.5).astype(int) == x.y).astype(float)
        x[f'xr_{s}'] = ((x[f'reg_chi_s{s}'] >= 0.5).astype(int) == x.y).astype(float)
        x[f'xa_{s}'] = (x[f'reg_chi_s{s}'] - x.chi).abs()
    x['xgb_clf_corr'] = x[[f'xc_{s}' for s in SEEDS]].mean(axis=1)
    x['xgb_reg_corr'] = x[[f'xr_{s}' for s in SEEDS]].mean(axis=1)
    x['xgb_reg_ae'] = x[[f'xa_{s}' for s in SEEDS]].mean(axis=1)
    x['pmean'] = x[[f'clf_prob_s{s}' for s in SEEDS]].mean(axis=1)
    x['rmean'] = x[[f'reg_chi_s{s}' for s in SEEDS]].mean(axis=1)
    x['ens_corr'] = ((x.pmean >= 0.5).astype(int) == x.y).astype(float)
    x['ens_ae'] = (x.rmean - x.chi).abs()
    for mk in MODELS:
        for pt in ('smiles', 'names'):
            x[f'{mk}_{pt}_corr'] = ((x[f'{mk}_{pt}_cls'] == 'incompatible').astype(int) == x.y).astype(float)
            x[f'{mk}_{pt}_ae'] = (x[f'{mk}_{pt}_chi'] - x.chi).abs()
    return x


def fold_sd(corr, fold):
    return pd.Series(np.asarray(corr)).groupby(np.asarray(fold)).mean().std()


# ---------------- Table 1: pooled benchmark ----------------
def table1(x, split):
    y = x.y.values
    rows = [dict(split=split, model='majority-class', acc=max(y.mean(), 1 - y.mean()))]
    ms = []
    for s in SEEDS:
        d = cm(y, (x[f'clf_prob_s{s}'] >= 0.5).astype(int).values, x[f'clf_prob_s{s}'].values)
        d['acc_fold_sd'] = fold_sd(x[f'xc_{s}'], x.fold)
        ms.append(d)
    rows.append(dict(split=split, model='XGB clf (3-seed mean)', **pd.DataFrame(ms).mean().to_dict()))
    ms = []
    for s in SEEDS:
        r = x[f'reg_chi_s{s}'].values
        d = cm(y, (r >= 0.5).astype(int), r)
        d['mae'] = mean_absolute_error(x.chi, r)
        d['r2'] = r2_score(x.chi, r)
        d['acc_fold_sd'] = fold_sd(x[f'xr_{s}'], x.fold)
        ms.append(d)
    rows.append(dict(split=split, model='XGB reg>=0.5 (3-seed mean)', **pd.DataFrame(ms).mean().to_dict()))
    for mk in MODELS:
        for pt in ('smiles', 'names'):
            p = (x[f'{mk}_{pt}_cls'] == 'incompatible').astype(int).values
            ch = x[f'{mk}_{pt}_chi'].values
            d = cm(y, p, ch)
            d['mae'] = mean_absolute_error(x.chi, ch)
            d['r2'] = r2_score(x.chi, ch)
            d['acc_fold_sd'] = fold_sd(x[f'{mk}_{pt}_corr'], x.fold)
            rows.append(dict(split=split, model=f'{mk} QLoRA {pt}', **d))
    return pd.DataFrame(rows)


# ---------------- zero-shot (v2 for qwen32b smiles) ----------------
def zeroshot_table(llm_dir):
    rows = []
    for mk in MODELS:
        for pt in ('smiles', 'names'):
            f = os.path.join(llm_dir, mk, f'zeroshot_{pt}.csv')
            tag = 'v1'
            v2_path = os.path.join(llm_dir, 'qwen32b', 'zeroshot_smiles_v2.csv')
            if mk == 'qwen32b' and pt == 'smiles' and os.path.exists(v2_path):
                f = v2_path
                tag = 'v2(256tok)'
            d = pd.read_csv(f)
            ok = d.pred_cls.isin(['compatible', 'incompatible'])
            r = dict(model=mk, prompt=pt, file=tag, n=len(d), well_formed=ok.mean())
            v = d[ok]
            if len(v) > 50:
                y = (v.true_cls == 'incompatible').astype(int).values
                p = (v.pred_cls == 'incompatible').astype(int).values
                r.update(cm(y, p))
                r['n_ok'] = len(v)
                r['majority_on_ok'] = max(y.mean(), 1 - y.mean())
                w = v[v.pred_chi.notna()]
                r['mae'] = mean_absolute_error(w.true_chi, w.pred_chi)
                r['r2'] = r2_score(w.true_chi, w.pred_chi)
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------- cutoff sensitivity ----------------
def cutoff_table(x, split):
    rows = []
    for cut in (0.4, 0.5, 0.6):
        yc = (x.chi >= cut).astype(int).values
        maj = max(yc.mean(), 1 - yc.mean())
        xa = np.mean([((x[f'reg_chi_s{s}'] >= cut).astype(int).values == yc).mean() for s in SEEDS])
        rows.append(dict(split=split, cut=cut, model='XGB reg (3-seed mean)', acc=xa, majority_acc=maj))
        for mk in MODELS:
            p = (x[f'{mk}_smiles_chi'] >= cut).astype(int).values
            rows.append(dict(split=split, cut=cut, model=f'{mk} smiles', acc=(p == yc).mean(),
                             mcc=matthews_corrcoef(yc, p), majority_acc=maj))
    return pd.DataFrame(rows)


# ---------------- per-group ----------------
COLS = ['xgb_clf_corr', 'xgb_reg_ae'] + [f'{mk}_smiles_{k}' for mk in MODELS for k in ('corr', 'ae')]


def group_table(x, gcol):
    g = x.groupby(gcol)
    t = g[COLS].mean()
    t.insert(0, 'incompat_frac', g['y'].mean())
    t.insert(0, 'n', g.size())
    t = t.rename(columns={'xgb_clf_corr': 'acc_xgb', 'xgb_reg_ae': 'mae_xgb',
                          **{f'{mk}_smiles_corr': f'acc_{mk}' for mk in MODELS},
                          **{f'{mk}_smiles_ae': f'mae_{mk}' for mk in MODELS}})
    return t.reset_index()


def segment_table(x):
    seg = np.where(x.polymer_id.isin(EXTRAP), 'extrapolative (P09,P33,P39)', 'interpolative (12, incl twins)')
    out = []
    for name, m in [('all', np.ones(len(x), bool)),
                    ('interpolative (12, incl twins)', seg == 'interpolative (12, incl twins)'),
                    ('twin set (P01,P02,P25,P36)', x.polymer_id.isin(TWINS).values),
                    ('extrapolative (P09,P33,P39)', seg == 'extrapolative (P09,P33,P39)')]:
        d = x[m]
        r = dict(segment=name, n=len(d), acc_xgb=d.xgb_clf_corr.mean(), mae_xgb=d.xgb_reg_ae.mean())
        for mk in MODELS:
            r[f'acc_{mk}'] = d[f'{mk}_smiles_corr'].mean()
            r[f'mae_{mk}'] = d[f'{mk}_smiles_ae'].mean()
        out.append(r)
    return pd.DataFrame(out)


def class_table(x, data_dir):
    ds = pd.read_csv(os.path.join(data_dir, 'main_dataset_2100.csv'))
    col = next((c for c in ('solvent_id', 'solvent_name') if set(x.solvent) <= set(ds[c])), None)
    if col is None:
        print('  (solvent class mapping not found, skipping class table)')
        return None
    m = ds.drop_duplicates(col).set_index(col)['solvent_class']
    x = x.assign(solvent_class=x.solvent.map(m))
    t = group_table(x, 'solvent_class')
    t['n_solvents'] = x.groupby('solvent_class').solvent.nunique().values
    return t


# ---------------- overlap + cluster bootstrap ----------------
def overlap(x, split):
    xw = x.ens_corr == 0
    rows = []
    for mk in ('qwen7b', 'qwen32b'):
        lw = x[f'{mk}_smiles_corr'] == 0
        rows.append(dict(split=split, llm=mk, both_wrong=int((xw & lw).sum()),
                         only_llm_wrong=int((lw & ~xw).sum()),
                         only_xgb_wrong=int((xw & ~lw).sum()),
                         neither=int((~xw & ~lw).sum())))
    allw = xw & (x.qwen7b_smiles_corr == 0) & (x.qwen32b_smiles_corr == 0)
    return pd.DataFrame(rows), x[allw][KEY + ['chi', 'pmean', 'rmean', 'qwen7b_smiles_chi', 'qwen32b_smiles_chi']]


def boot(x, gcol, n=2000, seed=0):
    g = x.groupby(gcol)
    ng = g.size().values
    G = len(ng)
    xa, xe = g['ens_corr'].sum().values, g['ens_ae'].sum().values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (n, G))
    den = ng[idx].sum(1)
    rows = []
    for mk in ('qwen7b', 'qwen32b'):
        la, le = g[f'{mk}_smiles_corr'].sum().values, g[f'{mk}_smiles_ae'].sum().values
        for nm, a, b in (('acc diff (LLM - XGB ens)', la, xa), ('MAE diff (LLM - XGB ens)', le, xe)):
            d = a[idx].sum(1) / den - b[idx].sum(1) / den
            pt = a.sum() / ng.sum() - b.sum() / ng.sum()
            rows.append(dict(llm=mk, metric=nm, point=pt, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows)


def run_analysis(data_dir='data', llm_dir='results/llm', xgb_dir='results/xgboost',
                 out_dir='results/xgboost/analysis', verbose=True):
    """Run full LLM vs XGBoost pooled, per-group, overlap, bootstrap, and zero-shot analyses."""
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for split, gcol in (('solvent', 'solvent'), ('polymer', 'polymer_id')):
        x = load(split, xgb_dir, llm_dir)
        res[split] = x
        t1 = table1(x, split)
        if verbose:
            show(f'Table 1 ({split} split, pooled OOF)', t1)
        t1.to_csv(os.path.join(out_dir, f'table1_{split}.csv'), index=False)

        ct = cutoff_table(x, split)
        if verbose:
            show(f'Cutoff sensitivity ({split})', ct)
        ct.to_csv(os.path.join(out_dir, f'cutoff_{split}.csv'), index=False)

        gt = group_table(x, gcol)
        gt.to_csv(os.path.join(out_dir, f'per_group_{split}.csv'), index=False)
        if verbose:
            show(f'Per-{gcol} (sorted by XGB acc)', gt.sort_values('acc_xgb'))

        if split == 'polymer':
            st = segment_table(x)
            if verbose:
                show('Segments (polymer split)', st)
            st.to_csv(os.path.join(out_dir, 'segments_polymer.csv'), index=False)
        else:
            cl = class_table(x, data_dir)
            if cl is not None:
                if verbose:
                    show('Per solvent class', cl)
                cl.to_csv(os.path.join(out_dir, 'per_class_solvent.csv'), index=False)

        ov, allw = overlap(x, split)
        if verbose:
            show(f'Error overlap vs XGB ensemble ({split})', ov)
        ov.to_csv(os.path.join(out_dir, f'overlap_{split}.csv'), index=False)
        allw.to_csv(os.path.join(out_dir, f'rows_wrong_by_all_{split}.csv'), index=False)
        if verbose:
            print(f'rows wrong by XGB + Qwen7B + Qwen32B: {len(allw)}; top groups:\n',
                  allw[gcol].value_counts().head(8).to_string())

        bt = boot(x, gcol)
        if verbose:
            show(f'Cluster bootstrap over {gcol}s (2000 reps, 95% CI)', bt)
        bt.to_csv(os.path.join(out_dir, f'bootstrap_{split}.csv'), index=False)

    zs = zeroshot_table(llm_dir)
    if verbose:
        show('Zero-shot (metrics on well-formed rows only)', zs)
    zs.to_csv(os.path.join(out_dir, 'zeroshot.csv'), index=False)

    chk = [('solvent', 'XGB clf acc', res['solvent'][[f'xc_{s}' for s in SEEDS]].mean().mean(), 0.840),
           ('polymer', 'XGB clf acc', res['polymer'][[f'xc_{s}' for s in SEEDS]].mean().mean(), 0.918),
           ('solvent', 'qwen32b acc', res['solvent'].qwen32b_smiles_corr.mean(), 0.810),
           ('polymer', 'qwen32b acc', res['polymer'].qwen32b_smiles_corr.mean(), 0.914)]
    print('\n== Reproduction check ==')
    for sp, nm, got, exp in chk:
        status = 'OK' if abs(got - exp) < 0.002 else 'MISMATCH'
        print(f'{sp:8s} {nm:12s} got {got:.3f} expected {exp:.3f} {status}')
        assert status == 'OK', f'Reproduction check failed for {sp} {nm}: {got} vs {exp}'
    print('\nSaved analysis CSVs to', out_dir)
    return res


def main():
    ap = argparse.ArgumentParser(description='Analyze fine-tuned LLM vs XGBoost OOF predictions.')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--llm_dir', default='results/llm')
    ap.add_argument('--xgb_dir', default='results/xgboost')
    ap.add_argument('--out_dir', default='results/xgboost/analysis')
    args = ap.parse_args()
    run_analysis(args.data_dir, args.llm_dir, args.xgb_dir, args.out_dir)


if __name__ == '__main__':
    main()
