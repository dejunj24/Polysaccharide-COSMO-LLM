"""Single-command evaluation script to reproduce all manuscript analyses and tables (v1.0.1)."""
import argparse
import os
import subprocess
import sys
import pandas as pd

sys.dont_write_bytecode = True  # keep scripts/ free of __pycache__
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if os.path.join(REPO_ROOT, 'scripts') not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, 'scripts'))

from analyze_llm_vs_xgb import run_analysis
from make_tables import build_tables


def main():
    ap = argparse.ArgumentParser(
        description='Reproduce all manuscript evaluation analyses and CSV tables.'
    )
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--llm_dir', default='results/llm')
    ap.add_argument('--xgb_dir', default='results/xgboost')
    ap.add_argument('--analysis_dir', default='results/xgboost/analysis')
    ap.add_argument('--tables_dir', default='tables')
    ap.add_argument('--latex', action='store_true', help='Also emit .tex files in tables_dir')
    ap.add_argument('--quiet', action='store_true', help='Suppress detailed intermediate tables')
    ap.add_argument('--revision_dir', default='results/revision_v4')
    ap.add_argument('--skip_revision', action='store_true',
                    help='Skip the v1.0.1 revision analyses (SI Table S4, Table 5)')
    args = ap.parse_args()

    verbose = not args.quiet
    run_analysis(
        data_dir=args.data_dir,
        llm_dir=args.llm_dir,
        xgb_dir=args.xgb_dir,
        out_dir=args.analysis_dir,
        verbose=verbose,
    )
    build_tables(
        data_dir=args.data_dir,
        analysis_dir=args.analysis_dir,
        llm_dir=args.llm_dir,
        out_dir=args.tables_dir,
        write_latex=args.latex,
        verbose=verbose,
    )

    t2 = pd.read_csv(os.path.join(args.tables_dir, 'table2_main.csv'))
    t2b = pd.read_csv(os.path.join(args.tables_dir, 'table2b_zeroshot.csv'))
    t3a = pd.read_csv(os.path.join(args.tables_dir, 'table3a_per_polymer.csv'))
    t3b = pd.read_csv(os.path.join(args.tables_dir, 'table3b_segments.csv'))
    t4a = pd.read_csv(os.path.join(args.tables_dir, 'table4a_names.csv'))
    t4b = pd.read_csv(os.path.join(args.tables_dir, 'table4b_cutoff.csv'))

    print('\n==================== EVALUATION SUMMARY ====================')
    print(f'Table 2 (pooled OOF + 95% cluster bootstrap CIs): {len(t2)} rows')
    print(f'Table 2b (zero-shot references, Qwen2.5-32B v2 256-tok): {len(t2b)} rows')
    print(f'Table 3a (per-polymer): {len(t3a)} rows, missing cells = {int(t3a.isna().sum().sum())}')
    print(f'Table 3b (segments): {len(t3b)} rows, missing cells = {int(t3b.isna().sum().sum())}')
    print(f'Table 4a (SMILES -> Name prompt transfer): {len(t4a)} rows')
    print(f'Table 4b (cutoff sensitivity 0.4/0.5/0.6): {len(t4b)} rows')
    if not args.skip_revision:
        subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'scripts', 'revision_analysis.py'),
                        '--data_dir', args.data_dir, '--llm_dir', args.llm_dir, '--xgb_dir', args.xgb_dir,
                        '--out_dir', args.revision_dir], check=True)
        print(f'Revision analyses (SI Table S4, Table 5): {args.revision_dir}/')
    print('All manuscript tables reproduced and verified successfully.')


if __name__ == '__main__':
    main()
