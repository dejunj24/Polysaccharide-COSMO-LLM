import argparse, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import r2_score, mean_absolute_error

KEY = ['polymer_id', 'solvent', 'T_C']
SEEDS = [42, 123, 999]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def load(split, xgb_dir, llm_dir):
    x = pd.read_csv(os.path.join(xgb_dir, f'xgb_rows_{split}.csv'))
    x['T_C'] = x['T_C'].astype(int)
    x['xgb'] = x[[f'reg_chi_s{s}' for s in SEEDS]].mean(axis=1)
    p = pd.concat([pd.read_csv(os.path.join(llm_dir, 'qwen32b', 'seed42', split, f'pred_fold{k}.csv')) for k in range(1, 6)])
    p['T_C'] = p['T_C'].astype(int)
    x = x.merge(p[KEY + ['smiles_chi']], on=KEY, validate='1:1')
    return x.rename(columns={'smiles_chi': 'q32'})


def main():
    ap = argparse.ArgumentParser(description='Plot manuscript Figures 2-4.')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--llm_dir', default='results/llm')
    ap.add_argument('--xgb_dir', default='results/xgboost')
    ap.add_argument('--analysis_dir', default='results/xgboost/analysis')
    ap.add_argument('--out_dir', default='figures')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Figure 4: parity ----
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    for r, split in enumerate(('polymer', 'solvent')):
        x = load(split, args.xgb_dir, args.llm_dir)
        lo, hi = np.percentile(x.chi, 0.5) - 0.5, np.percentile(x.chi, 99.5) + 0.5
        for c, (col, name) in enumerate((('xgb', 'XGBoost (3-seed mean)'), ('q32', 'Qwen2.5-32B QLoRA'))):
            a = ax[r, c]
            nclip = int(((x[col] < lo) | (x[col] > hi) | (x.chi < lo) | (x.chi > hi)).sum())
            a.scatter(x.chi, x[col].clip(lo, hi), s=5, alpha=0.35, c=np.where(x.chi >= 0.5, 'tab:red', 'tab:blue'))
            a.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
            a.axhline(0.5, c='grey', lw=0.5); a.axvline(0.5, c='grey', lw=0.5)
            a.set_xlim(lo, hi); a.set_ylim(lo, hi)
            a.set_title(f'{name}\nLeave-{split}-out: R²={r2_score(x.chi, x[col]):.2f}, MAE={mean_absolute_error(x.chi, x[col]):.2f}', fontsize=9)
            a.text(0.97, 0.03, f'{nclip} pts outside axis range', transform=a.transAxes, ha='right', fontsize=7, color='grey')
            a.set_xlabel('COSMO-RS χ'); a.set_ylabel('Predicted χ')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'fig4_parity.png'), dpi=300)
    plt.close(fig)

    # ---- Figure 3: scaling accuracy bars (XGBoost classifier) ----
    t = {s: pd.read_csv(os.path.join(args.analysis_dir, f'table1_{s}.csv')) for s in ('polymer', 'solvent')}
    names = [('XGB clf (3-seed mean)', 'XGBoost\n(clf)'), ('tinyllama QLoRA smiles', 'TinyLlama\n1.1B'),
             ('qwen7b QLoRA smiles', 'Qwen\n7B'), ('qwen32b QLoRA smiles', 'Qwen\n32B')]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for a, split in zip(ax, ('polymer', 'solvent')):
        d = t[split].set_index('model')
        vals = [d.loc[m, 'acc'] for m, _ in names]; sds = [d.loc[m, 'acc_fold_sd'] for m, _ in names]
        a.bar(range(4), vals, yerr=sds, capsize=3, color=['#888', '#9ecae1', '#4292c6', '#08519c'])
        a.axhline(d.loc['majority-class', 'acc'], c='r', ls='--', lw=1, label='majority class')
        a.set_xticks(range(4)); a.set_xticklabels([n for _, n in names])
        a.set_title(f'Leave-{split}-out (error bars: SD over 5 folds)', fontsize=9); a.set_ylim(0.5, 1.0)
        for i, v in enumerate(vals): a.text(i, 0.52, f'{v:.3f}', ha='center', fontsize=8, color='white')
    ax[0].set_ylabel('Pooled OOF accuracy'); ax[0].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'fig3_accuracy.png'), dpi=300)
    plt.close(fig)

    # ---- Figure 2: heatmap (rows grouped by polymer class) ----
    ds = pd.read_csv(os.path.join(args.data_dir, 'main_dataset_2100.csv'))
    scol = 'solvent_name' if 'solvent_name' in ds else 'solvent_id'
    groups = [['P01', 'P02', 'P03', 'P04', 'P06', 'P08', 'P09'], ['P13', 'P17'],
              ['P25', 'P36', 'P26'], ['P30', 'P33'], ['P39']]
    rows = [p for g in groups for p in g]
    assert sorted(rows) == sorted(ds.polymer_id.unique()), 'polymer list mismatch'
    order = ds.groupby(scol).chi.mean().sort_values().index
    lo, hi = min(-1.0, np.percentile(ds.chi, 2)), max(2.0, np.percentile(ds.chi, 98))
    norm = TwoSlopeNorm(vmin=lo, vcenter=0.5, vmax=hi)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for a, T in zip(ax, (25, 100)):
        m = ds[ds.T_C == T].pivot_table(index='polymer_id', columns=scol, values='chi').reindex(index=rows, columns=order)
        im = a.imshow(m.values, cmap='RdBu_r', norm=norm, aspect='auto')
        a.set_xticks(range(len(m.columns))); a.set_xticklabels(m.columns, rotation=90, fontsize=7)
        a.set_yticks(range(len(m.index))); a.set_yticklabels(m.index, fontsize=8); a.set_title(f'{T} °C')
        k = 0
        for g in groups[:-1]:
            k += len(g); a.axhline(k - 0.5, color='k', lw=0.8)
    fig.colorbar(im, ax=ax, label='χ (0.5 = cutoff)', shrink=0.8)
    fig.savefig(os.path.join(args.out_dir, 'fig2_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved:', sorted(os.listdir(args.out_dir)))


if __name__ == '__main__':
    main()
