import argparse, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ap = argparse.ArgumentParser(description='Plot Figure 1 workflow schematic.')
ap.add_argument('--out_dir', default='figures')
ap.add_argument('--pdf', action='store_true', help='Also save fig1_workflow.pdf')
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

fig, ax = plt.subplots(figsize=(14, 8.2))
ax.set_xlim(0, 14); ax.set_ylim(0, 8.2); ax.axis('off')
QC = '#dbe9f6'; DC = '#e8e8e8'; ML = '#fde9d0'; EV = '#e3f1df'

def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.12',
                                fc=color, ec='#333', lw=1.2))
    ax.text(x + w / 2, y + h - 0.18, title, ha='center', va='top', fontsize=10.5, fontweight='bold')
    ax.text(x + w / 2, y + h - 0.58, body, ha='center', va='top', fontsize=8.6, linespacing=1.35)

def arrow(p, q):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=1.5, color='#333'))

# row 1 (y 6.0-7.7)
y1, h1, w1 = 6.0, 1.7, 3.05
xs = [0.25, 3.8, 7.35, 10.9]
box(xs[0], y1, w1, h1, '1. Molecules',
    '15 polysaccharide repeat units\n(capped dimers, RDKit)\n35 solvents\nSMILES + 3D geometry gates', QC)
box(xs[1], y1, w1, h1, '2. Conformers',
    'RDKit ETKDG + CREST (GFN-FF)\nGFN2/ALPB re-optimization\nde-duplication + geometry gate\n10-20 conformers per polymer', QC)
box(xs[2], y1, w1, h1, '3. DFT COSMO files',
    'ORCA 6.1.1 single points\nBP86/def2-TZVPD + CPCM\n.orcacosmo per conformer\nand per solvent', QC)
box(xs[3], y1, w1, h1, '4. COSMO-RS (open)',
    'openCOSMO-RS, end caps masked\nBoltzmann-weighted conformers\nchi = ln(gamma_res), x = 1e-6\n25 / 50 / 75 / 100 C', QC)
for i in range(3):
    arrow((xs[i] + w1 + 0.03, y1 + h1 / 2), (xs[i + 1] - 0.03, y1 + h1 / 2))

# row 2: dataset (y 3.9-5.4)
box(2.7, 3.9, 8.6, 1.5, '5. Dataset: 2,100 rows (15 polymers x 35 solvents x 4 T)',
    'label: compatible if chi < 0.5, otherwise incompatible  (685 / 2,100 incompatible)\n'
    'views: SMILES prompts  |  common-name prompts  |  chiral Morgan + RDKit features\n'
    'folds: 5-fold leave-polymer-out and 5-fold leave-solvent-out (no group leakage)', DC)
ax.plot([12.425, 12.425], [y1 - 0.03, 4.65], color='#333', lw=1.5, solid_capstyle='butt')
ax.plot([12.425, 11.6], [4.65, 4.65], color='#333', lw=1.5, solid_capstyle='butt')
arrow((11.6, 4.65), (11.33, 4.65))

# row 3: models (y 2.0-3.4)
box(0.9, 2.0, 5.2, 1.4, '6a. Classical baseline',
    'XGBoost on chiral Morgan fingerprints\n+ RDKit descriptors (classifier and regressor)\n3 seeds (42, 123, 999), CPU', ML)
box(7.9, 2.0, 5.2, 1.4, '6b. Fine-tuned LLMs (QLoRA, 4-bit)',
    'TinyLlama-1.1B | Qwen2.5-7B | Qwen2.5-32B\nr = 16, alpha = 32, trained on SMILES, seed 42\ntested on SMILES + name prompts (Colab A100)', ML)
arrow((4.9, 3.87), (3.5, 3.43))
arrow((9.1, 3.87), (10.5, 3.43))

# row 4: evaluation (y 0.55-1.65)
box(2.7, 0.55, 8.6, 1.1, '7. Evaluation (pooled out-of-fold)',
    'Acc, F1, MCC, AUC (class)  |  MAE, R2 (chi)  |  per-polymer / per-solvent errors\n'
    'cluster bootstrap CIs  |  SMILES-to-name prompt transfer  |  cutoff sensitivity 0.4 / 0.5 / 0.6', EV)
arrow((3.5, 1.97), (4.9, 1.68))
arrow((10.5, 1.97), (9.1, 1.68))

ax.text(0.25, 7.95, 'Quantum chemistry / COSMO-RS (desktop CPU, open-source)', fontsize=9, style='italic', color='#1f4e79')
ax.text(0.25, 5.0, 'Machine learning\n(CPU / Colab GPU)', fontsize=9, style='italic', color='#9c5a00', va='center')
ax.text(7.0, 0.12, 'Labels are COSMO-RS predictions for amorphous polymer; no experimental validation.',
        ha='center', va='bottom', fontsize=8, color='#555')

fig.savefig(os.path.join(args.out_dir, 'fig1_workflow.png'), dpi=300, bbox_inches='tight')
if args.pdf:
    fig.savefig(os.path.join(args.out_dir, 'fig1_workflow.pdf'), bbox_inches='tight')
plt.close(fig)
print('saved:', sorted(os.listdir(args.out_dir)))
