import argparse, os, numpy as np, pandas as pd

EXTRAP = ['P09', 'P33', 'P39']


def _save(df, name, caption, out_dir, write_latex=False, note='', verbose=True):
    df.to_csv(os.path.join(out_dir, f'{name}.csv'), index=False)
    if write_latex:
        tex = df.to_latex(index=False, float_format='%.3f', na_rep='--', escape=True)
        with open(os.path.join(out_dir, f'{name}.tex'), 'w') as f:
            f.write(f'% {caption}\n% {note}\n' + tex)
    if verbose:
        print(f'\n== {name}: {caption} ==')
        print(df.round(3).to_string(index=False))
        if note:
            print('NOTE:', note)


def build_tables(data_dir='data', analysis_dir='results/xgboost/analysis',
                 llm_dir='results/llm', out_dir='tables', write_latex=False, verbose=True):
    """Build all manuscript CSV tables (and optional LaTeX tables) from dataset and analysis outputs."""
    os.makedirs(out_dir, exist_ok=True)
    ds = pd.read_csv(os.path.join(data_dir, 'main_dataset_2100.csv'))
    ds['inc'] = (ds.chi >= 0.5).astype(int)

    # ---- Table 1a: polymers ----
    g = ds.groupby('polymer_id')
    t = g.agg(name=('polymer_name', 'first'), cls=('polymer_class', 'first'), n_confs=('n_confs', 'first')).reset_index()
    for T in (25, 50, 75, 100):
        t[f'inc_{T}C'] = (ds[ds.T_C == T].groupby('polymer_id').inc.mean() * 100).reindex(t.polymer_id).values
    t['inc_all'] = (g.inc.mean() * 100).reindex(t.polymer_id).values
    _save(t, 'table1a_polymers', 'Polymers: class, conformers, % incompatible (chi>=0.5) per temperature',
          out_dir, write_latex, verbose=verbose)

    # ---- Table 1b: solvents ----
    scol = 'solvent_name'
    g = ds.groupby(scol)
    t = g.agg(cls=('solvent_class', 'first')).reset_index()
    t['inc_all'] = (g.inc.mean() * 100).reindex(t[scol]).values
    t = t.sort_values('inc_all', ascending=False)
    _save(t, 'table1b_solvents', 'Solvents: class and % incompatible over 15 polymers x 4 T',
          out_dir, write_latex, verbose=verbose)

    # ---- Table 2: main benchmark ----
    rows = []
    for split in ('polymer', 'solvent'):
        t1 = pd.read_csv(os.path.join(analysis_dir, f'table1_{split}.csv'))
        bt = pd.read_csv(os.path.join(analysis_dir, f'bootstrap_{split}.csv'))
        for _, r in t1.iterrows():
            rows.append(dict(split=split, model=r['model'], acc=r['acc'], acc_fold_sd=r['acc_fold_sd'],
                             f1=r['f1'], mcc=r['mcc'], auc=r['auc'], mae=r['mae'], r2=r['r2']))
        for _, r in bt.iterrows():
            rows.append(dict(split=split, model=f"BOOTSTRAP {r['llm']}: {r['metric']}", acc=r['point'],
                             acc_fold_sd=np.nan, f1=r['ci_lo'], mcc=r['ci_hi']))
    T2 = pd.DataFrame(rows)
    _save(T2, 'table2_main', 'Pooled OOF benchmark (LLM seed 42; XGBoost 3-seed mean)',
          out_dir, write_latex,
          note='Bootstrap rows: acc column = point estimate, f1 column = CI low, mcc column = CI high (95%, cluster bootstrap).',
          verbose=verbose)

    zs = pd.read_csv(os.path.join(analysis_dir, 'zeroshot.csv'))
    assert len(zs) == 6, f'Expected 6 zero-shot rows, got {len(zs)}'
    _save(zs, 'table2b_zeroshot', 'Zero-shot references (metrics on well-formed rows only)',
          out_dir, write_latex,
          note='TinyLlama SMILES zero-shot is 10.9% well-formed; compare each row to its majority_on_ok, not 0.674. Qwen-32B SMILES uses the 256-token rerun (v2).',
          verbose=verbose)

    # ---- Table 3: per polymer + segments + solvent + class ----
    pg = pd.read_csv(os.path.join(analysis_dir, 'per_group_polymer.csv'))
    pg['extrapolative'] = pg.polymer_id.isin(EXTRAP)
    assert len(pg) == 15 and not pg.isna().any().any(), 'table3a_per_polymer has missing cells'
    _save(pg, 'table3a_per_polymer', 'Per-polymer accuracy and MAE (leave-polymer-out)',
          out_dir, write_latex, verbose=verbose)

    seg = pd.read_csv(os.path.join(analysis_dir, 'segments_polymer.csv'))
    assert len(seg) == 4 and not seg.isna().any().any(), 'table3b_segments has missing cells'
    _save(seg, 'table3b_segments', 'Interpolative vs twin vs extrapolative polymers',
          out_dir, write_latex, verbose=verbose)

    _save(pd.read_csv(os.path.join(analysis_dir, 'per_group_solvent.csv')).sort_values('acc_xgb'),
          'table3c_per_solvent', 'Per-solvent accuracy and MAE (leave-solvent-out)',
          out_dir, write_latex, verbose=verbose)
    _save(pd.read_csv(os.path.join(analysis_dir, 'per_class_solvent.csv')),
          'table3d_per_class', 'Per-solvent-class accuracy and MAE',
          out_dir, write_latex, verbose=verbose)

    # ---- Table 4: names + cutoffs ----
    nm = pd.read_csv(os.path.join(llm_dir, 'summary', 'table_name_drop.csv'))
    _save(nm, 'table4a_names', 'SMILES vs Name prompts on the same held-out rows (SMILES-trained adapters)',
          out_dir, write_latex,
          note='This measures prompt-format transfer, not performance of name-trained models.',
          verbose=verbose)
    ct = pd.concat([pd.read_csv(os.path.join(analysis_dir, f'cutoff_{s}.csv')) for s in ('polymer', 'solvent')])
    _save(ct, 'table4b_cutoff', 'Cutoff sensitivity (0.4/0.5/0.6) with matching majority accuracy',
          out_dir, write_latex, verbose=verbose)
    print('\nSaved tables to', out_dir, sorted(os.listdir(out_dir)))


def main():
    ap = argparse.ArgumentParser(description='Generate manuscript CSV (and optional LaTeX) tables.')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--analysis_dir', default='results/xgboost/analysis')
    ap.add_argument('--llm_dir', default='results/llm')
    ap.add_argument('--out_dir', default='tables')
    ap.add_argument('--latex', action='store_true', help='Also emit .tex tables alongside .csv files')
    args = ap.parse_args()
    build_tables(args.data_dir, args.analysis_dir, args.llm_dir, args.out_dir, write_latex=args.latex)


if __name__ == '__main__':
    main()
