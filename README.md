# Combining Hierarchical Sampling and Instance Hardness for Cold-Start Active Learning

Official implementation and experimental benchmark for investigating **Instance Hardness (IH)** measures as query selection criteria in pool-based active learning (PAL), featuring **HierKDN** (`hier_kdn_sampling`), a hybrid strategy integrating Hierarchical Sampling (`Hier`, [Dasgupta & Hsu, 2008](https://icml.cc/Conferences/2008/papers/324.pdf)) with the $k$-Disagreeing Neighbors (`kDN`, [Smith et al., 2014](https://doi.org/10.1007/s10994-013-5422-z)) hardness measure.

This repository extends the preliminary conference study **"Hardness Sampling: Exploring Instance Hardness in Pool-based Active Learning"** ([Nogueira et al., BRACIS 2025](https://doi.org/10.1007/978-3-032-15984-7_1)) to 90 tabular classification datasets (43 binary and 47 multiclass), 29 query strategies, multiple query batch sizes, and both cold-start and larger-initial-pool regimes.

---

## Repository Structure

```text
Hardness_Sampling/
├── README.md                           # Project overview, strategy taxonomy, and execution guide
├── requirements.txt                    # Pinned Python dependencies
├── datasets/
│   ├── datasets.txt                    # List of the 90 benchmark datasets
│   ├── arff/                           # Original ARFF datasets (Pereira-Santos et al., 2019)
│   └── csv/                            # Preprocessed CSV datasets (one-hot encoded + standardized)
├── experiments/
│   ├── config.py                       # Hyperparameters, budgets, strategy registry, and taxonomy
│   ├── active_learning_experiment.py   # Stratified 5-fold Pool-Based Active Learning (PAL) engine
│   ├── run_experiments.py              # Multiprocessing experiment runner with checkpoint/resume
│   ├── main.py                         # Legacy experiment entry point (BRACIS 2025)
│   └── strategies/
│       ├── hier_kdn.py                 # Proposed HierKDN strategy
│       ├── hierarchical.py             # Adaptive cluster-tree Hierarchical Sampling (Hier)
│       ├── max_herding.py              # MaxHerding generalized kernel coverage (MH)
│       ├── mcm.py                      # Marginal Cluster Margin (MCM)
│       ├── kdn_adj.py                  # Label-agnostic Adjusted k-Disagreeing Neighbors (kDN_adj)
│       ├── information_density.py      # Information Density (ID) and Training Utility (TU)
│       ├── expected_error.py           # Expected Error Reduction (EER)
│       ├── hardness.py                 # 19 proxy-label PyHard Instance Hardness query strategies
│       └── random.py                   # Uniform Random Sampling baseline (Rnd)
├── scripts/
│   ├── tabelas_artigo.py               # Reproduces Tables 5 and 6 (Friedman + Wilcoxon-Holm)
│   ├── plot_ranking_curves.py          # Plots mean Cohen's kappa rank trajectories across budgets
│   ├── plot_friedman_cd.py             # Runs Friedman-Nemenyi tests and plots CD diagrams
│   ├── preprocessing.py                # Converts raw ARFF datasets into standardized CSVs
│   ├── gen_data_table.py               # Exports LaTeX dataset summary tables
│   └── reexecucao/                     # C/C++/Python accelerators (two-step EER, Gower N2I/U, ID/TU)
├── figures/
│   ├── ranking_curves/                 # Mean ranking curve figures (.png)
│   └── friedman_cd/                    # Critical Difference diagrams (.png)
├── results_svc/                        # Fold-level SVC evaluation CSVs across L0, batch sizes, and n2i_seeds
├── results/                            # Legacy results from the preliminary BRACIS 2025 study
└── notebooks/                          # Exploratory notebooks from the preliminary BRACIS 2025 study
```

---

## Installation

Python **3.8+** is recommended:

```bash
git clone https://github.com/FredericoKrett/Hardness_Sampling.git
cd Hardness_Sampling

python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Evaluated Query Strategies (29 Methods)

| Acronym | Strategy / Measure | Category | Function (`experiments/strategies/`) | Key Hyperparameters |
| :--- | :--- | :--- | :--- | :--- |
| **`HierKDN`** | Hierarchical Sampling with $k\mathrm{DN}$ *(Proposed)* | Hybrid (Exploration + IH) | `hier_kdn_sampling` (`hier_kdn.py`) | Ward linkage, Euclidean, $\beta=2.0$; `kDN`: $k=10$, Gower |
| **`Rnd`** | Random Sampling | Passive Baseline | `random_sampling` (`random.py`) | Uniform without replacement |
| **`MS`** | Margin Sampling (Lewis & Gale, 1994) | AL (Uncertainty) | `margin_sampling` (`modAL`) | Top-2 posterior margin |
| **`ID`**, **`TU`** | Information Density & Training Utility | AL (Density-Uncertainty) | `density_weighted_sampling`, `training_utility_sampling` | $\text{sim}(x,u) = (1 + \|x-u\|_2)^{-1}$ |
| **`MCM`** | Marginal Cluster Margin (Xu et al., 2003) | AL (Batch Uncertainty) | `mcm_sampling` (`mcm.py`) | $S = \min(|\mathcal{U}|, 5B)$, $k$-means ($k=B$), Euclidean |
| **`EER`** | Expected Error Reduction (Roy & McCallum, 2001) | AL (Decision-Theoretic) | `expected_error_reduction` (`expected_error.py`) | Posterior Shannon entropy |
| **`MH`** | MaxHerding (Bae et al., 2024) | AL (Kernel Coverage) | `max_herding_sampling` (`max_herding.py`) | RBF kernel, $\gamma = 1 / (m \cdot \sigma^2_{\mathcal{L}\cup\mathcal{U}})$ |
| **`Hier`** | Hierarchical Sampling (Dasgupta & Hsu, 2008) | AL (Cluster Exploration) | `hierarchical_sampling` (`hierarchical.py`) | Ward linkage, Euclidean, $\beta=2.0$ |
| **`kDN`** | $k$-Disagreeing Neighbors (Smith et al., 2014) | IH (Neighborhood) | `k_disagreeing_neighbors_sampling` (`hardness.py`) | $k = 10$, Gower distance |
| **`kDN_adj`** | Adjusted $k$-Disagreeing Neighbors (Ueda et al., 2024) | IH (Neighborhood) | `kdn_adj` (`kdn_adj.py`) | $k = 5$ in $\mathcal{L}$ (true labels), Euclidean |
| **`N1I`**, **`N2I`**, **`LSR`**, **`LSCI`**, **`U`**, **`H`** | Neighborhood Complexity Measures (Arruda et al., 2020) | IH (Neighborhood) | `borderline_points_sampling`, `intra_extra_ratio_sampling`, `ls_radius_sampling`, `local_set_cardinality_sampling`, `usefulness_sampling`, `harmfulness_sampling` | Gower distance |
| **`CL`**, **`CLD`** | Class Likelihood & Difference (Smith et al., 2014) | IH (Likelihood) | `class_likelihood_sampling`, `class_likeliood_diff_sampling` | `GaussianNB` (uniform priors) + 3-fold sigmoid calibration |
| **`F1I`–`F4I`** | Feature Overlap Measures (Arruda et al., 2020) | IH (Feature-Based) | `f1_sampling` .. `f4_sampling` (`hardness.py`) | Pairwise class-overlap intervals & midpoint proximity |
| **`DS`**, **`TD_u`** | Disjunct Size & Unpruned Tree Depth (Smith et al., 2014) | IH (Tree-Based) | `disjunct_size_sampling`, `tree_depth_unpruned_sampling` | Gini CART, `min_samples_split=2`, `ccp_alpha=0.0` |
| **`DCP`**, **`TD_p`** | Disjunct Class % & Pruned Tree Depth (Smith et al., 2014) | IH (Tree-Based) | `disjunct_class_percentage_sampling`, `tree_depth_pruned_sampling` | Gini CART, 5-fold `GridSearchCV` on `ccp_alpha` $\in [0.001, 0.1]$ |
| **`CB`**, **`MV`** | Class Balance & Minority/Majority Value (Smith et al., 2014) | IH (Class Balance) | `class_balance_sampling`, `minority_value_sampling` | Empirical proxy class distribution |

---

## Reproducing Paper Tables, Running Experiments & Generating Figures

All commands run directly from the repository root.

### 1. Reproduce Paper Statistical Tables (Tables 5 & 6)

```bash
# Mean AULC ranks, Friedman p-values, and Wilcoxon-Holm significance vs. HierKDN (29 strategies)
python scripts/tabelas_artigo.py

# Cold-start N2I random-fallback sensitivity check with alternative seeds (Section 5.1)
python scripts/tabelas_artigo.py --semente 1
python scripts/tabelas_artigo.py --semente 2
```

### 2. Run or Resume Active Learning Experiments

`experiments/run_experiments.py` automatically validates existing CSV files in `results_svc/`, skips completed runs, and repairs any interrupted files:

```bash
# Run or resume across initial labeled sizes (L0 = 5, 100, 500, 1000) and batch sizes
python experiments/run_experiments.py --initial-sizes 5 100 500 1000 --batches 1 10 25 --workers 8

# Run specific strategies only (e.g., HierKDN and MaxHerding in cold start)
python experiments/run_experiments.py --methods hier_kdn_sampling max_herding_sampling --initial-sizes 5 --batches 1 10 25 --workers 8
```

Each configuration writes `results_svc/.../<dataset>_1x5_SVC_<strategy>.csv` with columns:
`time, dataset, classifier, method, run, fold, query, kappa`.

### 3. Plot Mean Ranking Curves & Friedman–Nemenyi CD Diagrams

```bash
# Per-iteration mean Cohen's kappa ranking curves -> figures/ranking_curves/
python scripts/plot_ranking_curves.py --initial-sizes 5 100 500 1000 --batches 1 10 25

# Friedman-Nemenyi Critical Difference diagrams -> figures/friedman_cd/
python scripts/plot_friedman_cd.py --initial-sizes 5 100 500 1000 --batches 1 10 25 --by-dataset
python scripts/plot_friedman_cd.py --initial-sizes 5 100 500 1000 --batches 1 10 25
```
