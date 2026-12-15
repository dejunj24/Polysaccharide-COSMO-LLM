"""Extra parity plot (not in the paper; numbers in SI Table S4): masked residual chi vs total masked ln gamma and vs unmasked residual chi.
usage (from repo root): python scripts/plot_figure_s1.py [data/main_dataset_2100.csv] [figures/figS1_chi_vs_total.png]"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/main_dataset_2100.csv')
out = sys.argv[2] if len(sys.argv) > 2 else 'figures/figS1_chi_vs_total.png'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
cls = ['protic', 'polar_aprotic', 'ether_ester', 'halogenated', 'aromatic', 'apolar']
lab = {'protic': 'Protic', 'polar_aprotic': 'Polar aprotic', 'ether_ester': 'Ether / Ester',
       'halogenated': 'Halogenated', 'aromatic': 'Aromatic', 'apolar': 'Apolar'}
col = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
for a, ycol, yl, t in ((ax[0], 'lng_tot_masked', 'Total masked ln γ (residual + combinatorial)', 'A'),
                       (ax[1], 'chi_res_unmasked', 'Residual χ without end-cap masking', 'B')):
    for c, k in zip(cls, col):
        s = d[d.solvent_class == c]
        a.scatter(s.chi, s[ycol], s=6, c=k, alpha=0.6, lw=0, label=lab[c])
    lo, hi = -6.2, 4.7
    a.plot([lo, hi], [lo, hi], 'k-', lw=0.6)
    a.axvline(0.5, ls=':', c='gray', lw=0.8); a.axhline(0.5, ls=':', c='gray', lw=0.8)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_xlabel('Masked residual χ (label used in this work)'); a.set_ylabel(yl)
    a.text(0.03, 0.95, t, transform=a.transAxes, fontweight='bold', va='top')
ax[0].legend(frameon=False, fontsize=7, loc='lower right', markerscale=2)
fig.tight_layout(); fig.savefig(out, dpi=300)
