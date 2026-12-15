# Polysaccharide-COSMO-LLM: Open-Source LLMs as COSMO-RS Surrogates for Polysaccharide-Solvent Compatibility

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25228194-blue)](https://doi.org/10.5281/zenodo.25228194)

![Workflow](figures/fig1_workflow.png)

## Overview

This repository provides the benchmark dataset, code, and reproducible evaluation pipeline for studying fine-tuned open-source LLMs as COSMO-RS surrogates for polysaccharide–solvent compatibility.

We evaluate whether 4-bit QLoRA fine-tuned open-source large language models (`TinyLlama-1.1B`, `Qwen2.5-7B`, and `Qwen2.5-32B`) can serve as surrogates for quantum-chemistry-derived COSMO-RS Flory–Huggins interaction parameters ($\chi$) across **15 capped polysaccharide dimers × 35 solvents × 4 temperatures (2,100 rows)** under strict **5-fold leave-polymer-out** and **5-fold leave-solvent-out** cross-validation, benchmarked against a 3-seed **XGBoost** baseline trained on chiral Morgan fingerprints and RDKit descriptors.

### Key Findings
- **Leave-Polymer-Out Generalization:** `Qwen2.5-32B` (QLoRA, SMILES prompts) scales cleanly from 1.1B → 7B → 32B and statistically ties the 3-seed XGBoost baseline (Acc `0.914` vs `0.918`, 95% cluster bootstrap diff `-0.005 [-0.033, +0.023]`; MAE `0.291` vs `0.266`, diff `+0.027 [-0.025, +0.092]`).
- **Leave-Solvent-Out Generalization:** No LLM outperforms XGBoost in classification accuracy (`0.810–0.824` vs `0.840`), though `Qwen2.5-32B` achieves a statistically significant reduction in continuous $\chi$ error (MAE `0.420` vs `0.514`, 95% cluster bootstrap diff `-0.092 [-0.169, -0.014]`).
- **Discrete $\chi$ Prediction & Prompt Transfer:** `Qwen2.5-32B` predicts $\chi$ in a limited set of levels (245–268 distinct values vs. 1,470 true values), but it does not simply copy the $\chi$ of a neighbouring training solvent (exact match with training values 46–55% vs. 44–49% for the continuous XGBoost ensemble). Testing SMILES-trained adapters on common-name prompts yields an accuracy drop of `0.016–0.103`.
- **Shared Failure Modes:** In leave-solvent-out, 220 rows are wrong for XGBoost, Qwen2.5-7B and Qwen2.5-32B at the same time, 2.8× more than expected even when each solvent keeps its own error rate (permutation test, p < 0.001). The $\chi$ residuals of XGBoost and the Qwen models are strongly correlated (Pearson R = 0.84–0.89), and averaging the two does not beat the better single model.
- **Quantum-Chemical Ground Truth:** Reference $\chi$ values are `openCOSMO-RS` (`openCOSMO-RS24a`) predictions at infinite dilution ($x_s = 10^{-6}$) for amorphous capped polysaccharide dimers using Boltzmann-weighted GFN2-xTB/ORCA (`BP86/def2-TZVPD + CPCM`) conformers with end-caps masked; no experimental solubility measurements are included.

---

## Dataset Summary

| Property | Value |
|---|---|
| **Total rows** | **2,100** (15 polymers × 35 solvents × 4 temperatures) |
| **Polymers** | 15 capped polysaccharide dimers (`native` [7], `ether` [2], `ester` [3], `hydroxyalkyl_acid` [2], `aromatic` [1]) |
| **Solvents** | 35 organic/aqueous solvents (`protic` [10], `polar_aprotic` [9], `ether_ester` [5], `halogenated` [5], `aromatic` [3], `apolar` [3]) |
| **Temperatures** | 25, 50, 75, 100 °C (298.15, 323.15, 348.15, 373.15 K) |
| **Binary label** | `compatible` ($\chi < 0.5$: 1,415 rows, 67.4%) vs `incompatible` ($\chi \ge 0.5$: 685 rows, 32.6%) |
| **CV Splits** | 5-fold group CV: `fold_polymer` (3 polymers/fold, 420 rows) & `fold_solvent` (7 solvents/fold, 420 rows) |
| **Tabular Features** | 2,067 features (`T_C` + 9 RDKit descriptors & 1,024-bit chiral Morgan FP per species) |

---

## Repository Structure

```text
Polysaccharide-COSMO-LLM/
├── evaluate.py                   # Single-command reproduction of all analysis & tables
├── requirements.txt              # Pinned CPU dependencies (+ commented RDKit/GPU extras)
├── LICENSE                       # CC BY 4.0
├── README.md
├── data/
│   ├── main_dataset_2100.csv     # Master 2,100-row COSMO-RS dataset with CV folds
│   ├── main_features.csv         # 2,067-feature matrix for XGBoost
│   ├── main_smiles.jsonl         # SMILES-formatted prompts & target completions
│   ├── main_names.jsonl          # Common-name prompts for format-transfer evaluation
│   ├── master_smiles_frozen.csv  # Frozen 15-polymer SMILES reference (+ .sha256)
│   ├── build_solvents_main.csv   # Solvent SMILES & GFN2 energies
│   └── chi_prod/                 # Per-polymer openCOSMO-RS output CSVs (15 files)
├── CHANGELOG.md
├── results/
│   ├── llm/                      # Zero-shot & 5-fold OOF LLM predictions + summary/
│   ├── xgboost/                  # 3-seed XGBoost OOF predictions, table_xgboost.csv, analysis/
│   └── revision_v4/              # v1.0.1 revision analyses (SI Table S4, main Table 5; see below)
├── tables/                       # Frozen manuscript CSV tables (Tables 1a–4b)
├── figures/                      # Publication figures (fig1_workflow.png .. fig4_parity.png; figS1_chi_vs_total.png is an extra plot)
├── scripts/
│   ├── cosmo_pipeline/           # Conformer generation, CREST/ORCA, openCOSMO-RS & dataset assembly
│   ├── run_main_xgboost.py       # 5-fold 3-seed XGBoost classifier & regressor baseline
│   ├── analyze_llm_vs_xgb.py     # Pooled OOF metrics, overlap & 2,000-rep cluster bootstrap
│   ├── make_tables.py            # Manuscript CSV/LaTeX table generator
│   ├── plot_figures.py           # Generates fig2_heatmap.png, fig3_accuracy.png, fig4_parity.png
│   ├── make_fig1_v2.py           # Generates fig1_workflow.png
│   ├── revision_analysis.py      # v1.0.1: chi definitions, discrete outputs, shared-error permutation test, residual correlation
│   ├── plot_figure_s1.py         # v1.0.1: extra parity plot of the χ definitions (not in the paper)
│   └── time_xgboost.py           # v1.0.1: XGBoost timing for the cost table (Table 5)
├── llm/
│   ├── run_llm.py                # Standalone CLI for zero-shot & QLoRA fine-tuning
│   └── 20261106Poly.ipynb        # Reference Colab notebook
└── envs/
    ├── chi-build.yml             # Conda spec for RDKit/xTB geometry & feature prep
    └── chi-cosmo.yml             # Conda spec for openCOSMO-RS calculations
```

---

## Installation & Quickstart

### 1. CPU Evaluation & Figure Reproduction

```bash
git clone https://github.com/dejunj24/Polysaccharide-COSMO-LLM.git
cd Polysaccharide-COSMO-LLM
pip install -r requirements.txt

# Reproduce all analysis CSVs (results/xgboost/analysis/) and manuscript tables (tables/)
python evaluate.py

# Regenerate Figures 1–4 in figures/
python scripts/make_fig1_v2.py
python scripts/plot_figures.py
```

### 2. Re-run XGBoost Baseline (CPU, ~45 s with 8 threads)

```bash
# Writes to runs/xgboost/ so the frozen results/xgboost/ files stay untouched
python scripts/run_main_xgboost.py --out_dir runs/xgboost

# Or regenerate the frozen files in place (reproduces them bit-for-bit)
python scripts/run_main_xgboost.py --overwrite
```

### 3. Re-run LLM Zero-Shot & QLoRA Fine-Tuning (GPU)

> **Hardware Note:** Fine-tuning `Qwen2.5-32B` in 4-bit QLoRA (`r = 16, alpha = 32, bf16`) requires an **NVIDIA A100 80 GB VRAM** GPU (e.g., Colab A100-SXM4-80GB). `TinyLlama-1.1B` and `Qwen2.5-7B` can run on smaller GPUs with reduced micro-batch sizes.

```bash
# Install GPU extras (see commented section in requirements.txt).
# Use a fresh --out_dir: finished folds already present in results/llm/ are skipped.
python llm/run_llm.py --model qwen32b --split polymer --fold 1 --seed 42 --out_dir runs/llm

# Zero-shot evaluation only (256 max new tokens)
python llm/run_llm.py --model qwen32b --zeroshot_only --max_new_tokens 256 --out_dir runs/llm
```

`llm/20261106Poly.ipynb` is the original Colab notebook, kept for reference only; `llm/run_llm.py` is the supported entry point.

### 4. Quantum Chemistry / COSMO-RS Environment (Optional)

Conda environment definitions used for conformer gating and `openCOSMO-RS` (`openCOSMO-RS24a`) calculations are provided in [`envs/chi-build.yml`](envs/chi-build.yml) and [`envs/chi-cosmo.yml`](envs/chi-cosmo.yml):

```bash
conda env create -f envs/chi-build.yml
conda env create -f envs/chi-cosmo.yml
```

The scripts in `scripts/cosmo_pipeline/` are run from the repository root. They also need external `xtb`, `crest`, and ORCA 6.1.1 binaries (`ORCA_DIR` must point to the ORCA install). Their large intermediate outputs (`polymers/`, `orca_runs/`, `sens_orca_*/`, `scratch/`) are git-ignored and not distributed.

---

### 5. Additional Analyses for the Manuscript Revision (v1.0.1, CPU)

```bash
python scripts/revision_analysis.py      # writes results/revision_v4/*.csv (Table S4, Table 5 and Sections 3.3–3.6), ~1 min
python scripts/plot_figure_s1.py         # writes figures/figS1_chi_vs_total.png
python scripts/time_xgboost.py --n_jobs 4   # optional: times the 30 XGBoost fits (47 s on 4 cores)
```

`python evaluate.py` also runs `revision_analysis.py` at the end (use `--skip_revision` to skip it).

| Output (`results/revision_v4/`) | Content | SI |
|---|---|---|
| `item1_chi_vs_total.csv`, `item1_by_solvent_class.csv`, `item1_by_solvent.csv`, `item1_water_P03_P30_P33.csv` | Masked residual $\chi$ vs. total masked ln γ (incl. combinatorial term) and vs. unmasked residual $\chi$; changed labels | Table S4 |
| `item4_exact_match.csv` | Distinct predicted $\chi$ values and exact match with training-set $\chi$ | Section 3.3 (text) |
| `item5_shared_errors.csv` | Permutation test (10,000 reps) of rows wrong for all three models; pairwise φ | Section 3.4 (text) |
| `item6_residual_correlation.csv` | Residual correlation XGBoost vs. Qwen; MAE of a simple average (cluster bootstrap CI) | Section 3.6 (text) |
| `item6_llm_train_runtime.csv` | QLoRA training time per fold from the trainer logs | Table 5 |

### 6. Fine-Tuned LoRA Adapters

The 10 `Qwen2.5-32B` QLoRA adapters (5 folds × 2 splits, seed 42; `adapter_model.safetensors`, 268.6 MB each, about 2.7 GB in total) are too large for GitHub and are not included in this repository or the Zenodo record. They are available from the corresponding author on reasonable request. Load one with `peft`:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-32B-Instruct", device_map="auto",
                                            quantization_config=BitsAndBytesConfig(load_in_4bit=True))
model = PeftModel.from_pretrained(base, "qwen32b/seed42/solvent/adapter_fold1")
```

The `TinyLlama-1.1B` and `Qwen2.5-7B` adapters were not kept; they can be retrained with `llm/run_llm.py` (about 5 and 6 min per fold on an A100).

---

## Main Results (Table 2: Pooled Out-of-Fold Benchmark)

*Majority-class baseline accuracy = `0.674` (1,415 / 2,100 compatible). LLM runs use seed 42; XGBoost values are 3-seed means (`42, 123, 999`).*

| Split | Model | Acc (SD) | F1 | MCC | AUC | MAE ($\chi$) | $R^2$ ($\chi$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Leave-Polymer-Out** | XGBoost Classifier | **0.918** (0.027) | 0.871 | 0.811 | 0.960 | — | — |
| | XGBoost Regressor ($\ge 0.5$) | **0.918** (0.029) | **0.873** | **0.812** | **0.969** | **0.266** | **0.812** |
| | TinyLlama-1.1B (SMILES) | 0.847 (0.047) | 0.752 | 0.644 | 0.906 | 0.427 | 0.606 |
| | Qwen2.5-7B (SMILES) | 0.888 (0.035) | 0.836 | 0.752 | 0.954 | 0.340 | 0.711 |
| | Qwen2.5-32B (SMILES) | 0.914 (0.036) | 0.868 | 0.804 | 0.967 | 0.291 | 0.786 |
| | Qwen2.5-32B (Name prompt) | 0.864 (0.044) | 0.802 | 0.701 | 0.934 | 0.447 | 0.554 |
| **Leave-Solvent-Out** | XGBoost Classifier | **0.840** (0.082) | 0.721 | **0.624** | **0.859** | — | — |
| | XGBoost Regressor ($\ge 0.5$) | 0.810 (0.075) | 0.681 | 0.554 | 0.849 | 0.514 | 0.472 |
| | TinyLlama-1.1B (SMILES) | 0.683 (0.096) | 0.439 | 0.231 | 0.640 | 0.702 | 0.064 |
| | Qwen2.5-7B (SMILES) | 0.824 (0.102) | **0.728** | 0.598 | 0.824 | 0.511 | 0.437 |
| | Qwen2.5-32B (SMILES) | 0.810 (0.069) | 0.699 | 0.560 | 0.835 | **0.420** | **0.603** |
| | Qwen2.5-32B (Name prompt) | 0.763 (0.120) | 0.649 | 0.471 | 0.781 | 0.582 | 0.331 |

### Parity Plot Preview (Figure 4)

![Parity Plot](figures/fig4_parity.png)

---

## Authors

Dejun Jiang, Youngjin Choi *(corresponding author)*, et al. *(full author list to be updated upon manuscript submission)*

## License

This project is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) License — see [LICENSE](LICENSE) for details.

## Citation

If you use this benchmark dataset or code, please cite the archived repository (current version v1.0.1; see [CHANGELOG.md](CHANGELOG.md)):

```bibtex
@software{jiang_2026_polysaccharide_cosmo_llm,
  author    = {Jiang, Dejun and Choi, Youngjin},
  title     = {{Polysaccharide-COSMO-LLM}: Open-Source LLMs as COSMO-RS Surrogates for Polysaccharide-Solvent Compatibility},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.1},
  doi       = {10.5281/zenodo.25228194},
  url       = {https://doi.org/10.5281/zenodo.25228194}
}
```

*An accompanying manuscript is currently in preparation; full article citation details will be added here upon publication.*
