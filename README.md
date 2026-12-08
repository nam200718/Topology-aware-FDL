# FedHEP: Efficient Hierarchical Ensemble Personalization in Federated Learning

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Conference: AAMAS 2027](https://img.shields.io/badge/AAMAS-2027-purple.svg)](https://aamas2027.org)

> **Official Supplementary Code & Experimental Artifact Repository** accompanying the paper:  
> *"FedHEP: Efficient Hierarchical Ensemble Personalization in Federated Learning"*   
> **Latest Benchmark Release (`FedHEP v5`)**: Canonical data in [`results/v5_development/tables/fedhep_v5_master.json`](results/v5_development/tables/fedhep_v5_master.json), technical report in [`results/FEDHEP_V5_IMPROVEMENT_REPORT.md`](results/FEDHEP_V5_IMPROVEMENT_REPORT.md) and [`results/FedHEP_v5_Experimental_Report.docx`](results/FedHEP_v5_Experimental_Report.docx).  
> **LaTeX Manuscript & Legacy Baseline DB**: Located in [`paper/`](paper/) (compiles to 9-page [`paper/main.pdf`](paper/main.pdf)); original audit database preserved at [`outputs/master_experimental_data.json`](outputs/master_experimental_data.json).

---

## Table of Contents
- [Abstract](#abstract)
- [Key Innovations & Architecture](#key-innovations--architecture)
- [FedHEP v5 Benchmarks & Empirical Results](#fedhep-v5-benchmarks--empirical-results)
  - [1. CIFAR-100 Personalization (FedHEP v5 vs. Baselines)](#1-cifar-100-personalization-fedhep-v5-vs-baselines)
  - [2. Multi-Regime Personalization on FEMNIST (FedHEP v4 Suite)](#2-multi-regime-personalization-on-femnist-fedhep-v4-suite)
  - [3. Multi-Attack Byzantine Robustness Matrix (FedHEP v4 Suite)](#3-multi-attack-byzantine-robustness-matrix-fedhep-v4-suite)
  - [4. 50-Client Scalability with Partial Participation (FedHEP v4 Suite)](#4-50-client-scalability-with-partial-participation-fedhep-v4-suite)
  - [5. Edge Runtime Profiling: ResNet-9 & MobileNetV3-Small](#5-edge-runtime-profiling-resnet-9--mobilenetv3-small)
  - [6. Component Ablation Study (FedHEP v4 Suite)](#6-component-ablation-study-fedhep-v4-suite)
- [Mathematical Formulation](#mathematical-formulation)
- [Modular Defense Architecture & v5 Screening CLI](#modular-defense-architecture--v5-screening-cli)
- [Repository Structure](#repository-structure)
- [Installation & Quick Start](#installation--quick-start)
- [Reproducing Experiments](#reproducing-experiments)
- [Citation](#citation)
- [License](#license)

---

## Abstract

Federated Learning (FL) on resource-constrained edge devices faces a fundamental trilemma: **mitigating client drift under non-IID data**, **enabling personalization without dual-model memory overhead**, and **defending against Byzantine poisoning without penalizing honest specialized clients**. 

We introduce **FedHEP** (*Federated Hierarchical Ensemble Personalization*), a single-backbone framework coordinating three representation tiers:
1. **Global Consensus**: Synchronized feature extractor $\Phi_\theta$ and Root head $W_r$.
2. **Collaborative Peer Clusters**: Specialized Parent heads $W_{p,k}$ dynamically shared across non-IID label affinity cohorts $\{\mathcal{C}_k\}$.
3. **Private Local Heads**: Strictly on-device Local head $W_l$ with zero telemetry leakage.

Key technical mechanisms in **FedHEP v5** include:
* **Balanced Softmax on the Root Head (`hep_root_loss_mode="balanced_softmax"`)**: Adjusts `fc2_root` training logits by local log class counts (`z + log n_c`) so absent classes suffer zero negative gradient drag and `fc2_root` deltas yield cleaner cluster signals, while dropping the offset at inference for an unbiased global classifier.
* **Backbone-Detached Local Head (`hep_detach_local_backbone=True`)**: Blocks gradient flow from the private `fc2_local` head into the shared backbone during collaborative epochs, preventing client-private shortcuts from conflicting when backbones are averaged.
* **Privacy-Preserving Random Projection Sketches**: Projects local head updates into a 256-dimensional metric space via Johnson-Lindenstrauss lemma ($\mathbf{s}_i \in \mathbb{R}^{256}$), enabling server-side spherical $k$-means clustering without raw parameter exposure.
* **Subspace-Constrained Cosine Filtering (SCCF)**: Restricts Byzantine filtering strictly to active label coordinate subspaces $\mathcal{S}_i$, paired with adaptive $Q_1$ norm-bounding, Temporal Trust Tracking (TTT), and the modular 5-callback `DefenseHook` interface.

On **CIFAR-100** ($C=100, N=15, R=25$, ResNet-9, strict `fp32`, Matched Open-Set, 3 seeds), **FedHEP v5** reaches **`50.11 ± 0.36%`** mean open-set accuracy (**+5.63 pp** over submitted paper `FedHEP`, **+0.36 pp** over `FedHEP v4` with `11/15` cell wins) and **`41.11 ± 0.12%`** bottom-10% tail fairness (**+6.22 pp** over submitted paper `FedHEP`) with **zero extra upload overhead** and **36.5% lower peak VRAM / 3.1x faster batch latency** than Ditto (`138.77 MB / 4.08 ms` vs. `218.58 MB / 12.70 ms` on A100).

---

## Key Innovations & Architecture

<p align="center">
  <img src="paper/figures/fedhep_hierarchy_figure.png" width="100%" alt="FedHEP System Architecture & Tripartite Hierarchy">
</p>
<p align="center">
  <em>Overview of the FedHEP tripartite framework coordinating global consensus, peer affinity clustering, and private local edge heads under Byzantine-resilient subspace filtering.</em>
</p>

---

## FedHEP v5 Benchmarks & Empirical Results

All metrics below are strictly verified from saved JSON artifacts on disk using Matched Open-Set evaluation unless explicitly labeled Closed-Set. **Subsection 1** reports the latest **FedHEP v5** benchmarks stored in [`results/v5_development/tables/fedhep_v5_master.json`](results/v5_development/tables/fedhep_v5_master.json); **Subsections 2–6** report the audited multi-track suite from [`results/v4_paper_suite/tables/PAPER_V4_RESULTS.md`](results/v4_paper_suite/tables/PAPER_V4_RESULTS.md) (evaluated on **FedHEP v4**, prior to the `v5` head/loss upgrades).

### 1. CIFAR-100 Personalization (FedHEP v5 vs. Baselines)
Evaluated on **CIFAR-100** ($C=100, N=15, R=25, E=3$, ResNet-9, strict `fp32`) across five Dirichlet skew regimes $\alpha \in \{\infty, 1.0, 0.5, 0.1, 0.05\}$.

#### Multi-Seed Head-to-Head (`FedHEP v5` vs. `FedHEP v4` & Submitted Paper, 3 seeds: 42, 123, 7)
| Method | IID ($\alpha=\infty$) | Mild ($\alpha=1.0$) | Mod ($\alpha=0.5$) | Sev ($\alpha=0.1$) | Ext ($\alpha=0.05$) | Mean Open Acc | Mean B10 Fairness | Global Acc | Time / Run |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Submitted Paper FedHEP** *(seed 42)* | 30.97% | 37.73% | 40.23% | 53.47% | 60.00% | 44.48% | 34.89% | — | — |
| **FedHEP v4** *(3 seeds)* | 38.24% | 42.63% | 46.32% | 58.56% | 62.98% | 49.75 ± 0.13% | 40.84 ± 0.21% | 37.09% | 209.2s |
| **FedHEP v5 (`Bal + DetachL`)** *(3 seeds)* | 38.36% | 42.21% | **47.12%** | 58.79% | 64.09% | 50.11 ± 0.36% | **41.11 ± 0.12%** | 37.51% | **209.0s** |
| **FedHEP v5 (`Calibrated`)** *(3 seeds)* | **38.79%** | 42.52% | 46.08% | **59.03%** | **64.36%** | **50.16 ± 0.69%** | 41.07 ± 0.40% | **37.76%** | 214.2s |

* **`FedHEP v5 (Bal + DetachL)`** achieves **`50.11 ± 0.36%`** Open-Set accuracy (`50.23 ± 0.38%` Closed-Set), beating `FedHEP v4` by **+0.36 pp** across **`11/15`** regime-seed cells and winning **`3/3` seeds** on Bottom-10% tail fairness (`41.11 ± 0.12%`) at identical wall-clock runtime (**209.0s** vs. 209.2s) and **0 extra upload bytes**.
* Compared against the submitted paper's `FedHEP` baseline (seed 42: `44.48%` Open-Set / `44.47%` Closed-Set), `FedHEP v5` gains **+5.63 pp** Mean Open-Set Accuracy and **+6.22 pp** Bottom-10% Tail Fairness.

#### External Baseline Comparison (`s42` Matched Open-Set Anchors)
| Method | IID ($\alpha=\infty$) | Mild ($\alpha=1.0$) | Mod ($\alpha=0.5$) | Sev ($\alpha=0.1$) | Ext ($\alpha=0.05$) | Mean Open Acc | Mean B10 Fairness | Time / Run |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **FedBABU** | **40.70%** | **45.90%** | **47.60%** | 57.97% | 61.80% | **50.79%** | 40.31% | 207.9s |
| **FedHEP v5 (`Calibrated`)** *(3-seed mean)* | 38.79% | 42.52% | 46.08% | **59.03%** | **64.36%** | 50.16 ± 0.69% | 41.07 ± 0.40% | 214.2s |
| **FedHEP v5 (`Bal + DetachL`)** *(3-seed mean)* | 38.36% | 42.21% | 47.12% | 58.79% | 64.09% | 50.11 ± 0.36% | **41.11 ± 0.12%** | 209.0s |
| **FedAvg-FT** | 35.63% | 40.73% | 43.33% | 56.67% | 62.47% | 47.77% | 38.93% | 238.1s |
| **FedRoD** | 33.00% | 40.70% | 44.67% | 56.13% | 60.73% | 47.05% | 37.74% | **198.5s** |
| **Ditto** | 30.67% | 37.50% | 42.10% | 56.87% | 60.60% | 45.55% | 36.37% | 507.8s |
| **FedRS** | 40.27% | 39.43% | 38.90% | 31.37% | 29.23% | 35.84% | 27.69% | 194.1s |
| **FedAvg** | 38.13% | 36.87% | 37.03% | 31.37% | 28.77% | 34.43% | 25.38% | 260.1s |
| **FedRep** | 14.40% | 23.03% | 29.53% | 48.57% | 56.47% | 34.40% | 25.74% | 207.1s |
| **IFCA** | 28.20% | 28.27% | 31.27% | 34.27% | 37.63% | 31.93% | 22.05% | 383.0s |

*Note: While `FedBABU` edges out overall mean accuracy via IID/Mild (`50.79%`), its shared global classifier collapses to **`1.03%`** Global Acc (near random guess) and trails `FedHEP v5` on Bottom-10% fairness (`40.31%` vs. `41.11%`) and Extreme non-IID personalization (`61.80%` vs. `64.09%`/`64.36%`). Meanwhile, `FedHEP v5` preserves a functional **`37.51%`–`37.76%`** Global Acc and runs **2.4x faster per run** than Ditto (`209.0s` vs. `507.8s`).*

<p align="center">
  <img src="results/v5_development/plots/cifar100_v5_vs_baselines_minimal.png" width="49%" alt="FedHEP v5 vs Baselines Across Non-IID Regimes">
  <img src="results/v5_development/plots/cifar100_v5_pareto_minimal.png" width="49%" alt="FedHEP v5 Pareto Frontier: Accuracy vs Tail Fairness & Runtime">
</p>

---

### 2. Multi-Regime Personalization on FEMNIST (FedHEP v4 Suite)
Audited FEMNIST benchmark ($C=62, N=15$, 3 seeds, Matched Open-Set `Acc ± std / B10`) from the **FedHEP v4** pre-v5 evaluation suite:

| Method | IID ($\alpha=\infty$) | Mild ($\alpha=1.0$) | Mod ($\alpha=0.5$) | Sev ($\alpha=0.1$) | Ext ($\alpha=0.05$) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **FedAvg** | 84.16 ± 0.08 / 80.25 | 84.50 ± 0.24 / 78.11 | 84.00 ± 0.36 / 75.20 | 81.86 ± 1.34 / 61.75 | 78.42 ± 1.91 / 45.31 |
| **FedProx** | 84.59 ± 0.21 / 80.58 | 84.61 ± 0.04 / 77.53 | 83.94 ± 0.40 / 75.29 | 82.01 ± 1.63 / 61.47 | 78.12 ± 2.06 / 45.59 |
| **Multi-Krum** | 81.68 ± 0.08 / 76.75 | 80.06 ± 0.27 / 73.32 | 77.90 ± 1.69 / 65.11 | 58.52 ± 6.03 / 29.89 | 44.47 ± 8.28 / 6.91 |
| **SCAFFOLD** | 84.89 ± 0.04 / 80.50 | 84.96 ± 0.14 / 78.13 | 84.52 ± 0.64 / 76.57 | 80.38 ± 1.34 / 57.23 | 78.00 ± 1.92 / 49.80 |
| **FedRep** | 81.43 ± 0.42 / 76.92 | 85.55 ± 0.40 / 79.51 | 87.25 ± 0.85 / 78.63 | 93.49 ± 0.76 / 85.37 | 94.40 ± 0.43 / 82.60 |
| **Ditto** | 83.12 ± 0.41 / 78.33 | **86.81 ± 0.51** / 79.40 | **88.59 ± 1.23 / 81.39** | **94.60 ± 0.97 / 88.02** | **94.97 ± 0.80 / 82.96** |
| **FedHEP v4** | **85.07 ± 0.03 / 80.67** | 86.26 ± 0.15 / **79.56** | 87.39 ± 0.34 / 79.62 | 93.33 ± 1.02 / 85.18 | 93.38 ± 0.89 / 82.11 |

---

### 3. Multi-Attack Byzantine Robustness Matrix (FedHEP v4 Suite)
Evaluated on CIFAR-100 ($\alpha=0.5$, 3 seeds, Matched Open-Set) across attacker fractions $q \in [0.0, 0.4]$ against `Ditto` (`Defended FedHEP v4` pre-v5 defense suite):

| Attack Type | Method | $q = 0.0$ | $q = 0.1$ | $q = 0.2$ | $q = 0.3$ | $q = 0.4$ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Label Flipping** | Ditto | 44.21% | 43.84% | 42.36% | **40.75%** | **36.98%** |
| | **Defended FedHEP v4** | **46.99%** | **45.39%** | **43.06%** | 34.40% | 26.95% |
| **Sign Flipping** | Ditto | 44.21% | 41.05% | 37.59% | 21.35% | **9.21%** |
| | **Defended FedHEP v4** | **46.99%** | **43.00%** | **38.28%** | **24.83%** | 6.59% |
| **Gradient Ascent** | Ditto | 44.21% | 28.89% | 14.68% | 2.56% | 1.88% |
| | **Defended FedHEP v4** | **46.99%** | **42.89%** | **34.59%** | **14.72%** | **3.09%** |
| **Gaussian Noise** | Ditto | 44.21% | 25.53% | 15.19% | 10.40% | 7.85% |
| | **Defended FedHEP v4** | **46.99%** | **47.09%** | **44.89%** | **42.33%** | **29.74%** |

---

### 4. 50-Client Scalability with Partial Participation (FedHEP v4 Suite)
Evaluated at 50 edge clients on CIFAR-100 ($C_p = 0.20, R=40$ communication rounds, 3 seeds, Matched Open-Set; `FedHEP v4` Closed-Set shown in parentheses):

| Regime | FedAvg | FedRep | Ditto | FedHEP v4 (Open-Set) | FedHEP v4 (Closed-Set) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Moderate ($\alpha=0.5$)** — Mean Acc | 31.23% | 24.42% | 30.59% | **41.48%** | 42.51% |
| *-- Bottom-10% Tail Fairness* | 14.64% | 9.06% | 11.40% | **23.00%** | 23.14% |
| **Severe ($\alpha=0.1$)** — Mean Acc | 16.44% | 40.55% | 36.28% | **47.24%** | 50.81% |
| *-- Bottom-10% Tail Fairness* | 3.99% | 17.19% | 15.04% | **18.65%** | 24.95% |

---

### 5. Edge Runtime Profiling: ResNet-9 & MobileNetV3-Small
Hardware profile measured on `NVIDIA A100-SXM4-40GB` ($B=32$, strict `fp32`; `FedHEP v5` preserves the exact `ResNet-9` parameter count and memory footprint of `FedHEP v4`):

| Model Backbone | Method | Peak VRAM | Batch Latency ($B=32$) | Upload / Round |
|:---|:---|:---:|:---:|:---:|
| **ResNet-9** | Ditto (Dual Model) | 218.58 MB | 12.70 ms | **6.37 MB** |
| | **FedHEP v4 / v5** | **138.77 MB** | **4.08 ms** | 6.47 MB |
| **MobileNetV3-Small** | Ditto (Dual Model) | 56.72 MB | 58.73 ms | **6.18 MB** |
| | **FedHEP v4** | **29.30 MB** | **16.04 ms** | 6.57 MB |

*On **MobileNetV3-Small** (CIFAR-100, `FedHEP v4` suite, Matched Open-Set), `FedHEP v4` reaches **`37.50%`** (`26.48%` B10) under Extreme skew ($\alpha=0.05$) vs. Ditto's **`34.53%`** (`22.61%` B10), and **`18.13%`** under Moderate skew ($\alpha=0.5$) vs. Ditto's **`13.02%`**.*

---

### 6. Component Ablation Study (FedHEP v4 Suite)
Ablations on CIFAR-100 (ResNet-9, 3 seeds, Matched Open-Set) verifying each architectural pillar prior to `v5` head upgrades:

| Configuration | IID ($\alpha=\infty$) | Mild ($\alpha=1.0$) | Mod ($\alpha=0.5$) | Sev ($\alpha=0.1$) | Ext ($\alpha=0.05$) | Bottom 10% (Ext) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **FedHEP v4** | 38.13% | 42.59% | **46.99%** | **58.62%** | 62.76% | 49.32% |
| *w/o ACLM* | 38.65% | 42.33% | 46.10% | 57.71% | 62.83% | 49.56% |
| *w/o Parent Head* | 38.36% | 41.49% | 44.88% | 57.30% | 62.84% | 50.49% |
| *$K=1$ Coalition* | 38.08% | 42.50% | 46.11% | 58.36% | **63.02%** | **50.55%** |
| *$K=3$ Oracle* | **38.81%** | **43.07%** | 46.27% | 58.45% | 63.01% | 49.76% |

---

## Mathematical Formulation

### 1. Normalized Label Skew Metric
$$
r_{\text{skew},i} = \frac{\exp\big(H(p_i)\big) - 1}{C - 1} \in [0, 1]
$$
where $H(p_i) = -\sum_{c=1}^C p_{i,c} \ln p_{i,c}$ is the Shannon entropy of client $i$'s empirical class distribution.

### 2. Anchored Binomial Loss Weighting
$$
\begin{aligned}
q_{r,i} &= a_i + (1 - a_i) r_{\text{skew},i}^2 \\
q_{p,i} &= 2 r_{\text{skew},i} (1 - r_{\text{skew},i}) \\
q_{l,i} &= (1 - r_{\text{skew},i})^2 \\
\lambda_{k,i} &= \frac{q_{k,i}}{q_{r,i} + q_{p,i} + q_{l,i}}, \quad \forall k \in \{r, p, l\}
\end{aligned}
$$

### 3. Active-Class Logit Masking (ACLM)
For client $i$ with observed class subset $\mathcal{Y}_i \subseteq \{1, \dots, C\}$:
$$
\tilde{z}_{p,i}[c] = \begin{cases} z_{p,i}[c], & \text{if } c \in \mathcal{Y}_i \\ -\infty, & \text{if } c \notin \mathcal{Y}_i \end{cases}
$$
Masking out unseen logits prevents backpropagating cross-entropy penalty onto unobserved classes.

### 4. Privacy Random Projection Sketching
$$
\mathbf{s}_i = \frac{1}{\sqrt{m}} \mathbf{R} \Delta W_{p,i} \in \mathbb{R}^{256}
$$
where $\mathbf{R}_{jk} \sim \mathcal{N}(0, 1)$ projects $D$-dimensional Parent updates down to $m = 256$ dimensions. By Johnson-Lindenstrauss lemma, metric cluster geometry is preserved while reconstruction is severely underdetermined.

### 5. Subspace-Constrained Cosine Filtering (SCCF)
$$
\cos_{\mathcal{S}_i}(\Delta \theta_i, \mathbf{v}) = \frac{\langle P_{\mathcal{S}_i} \Delta \theta_i, P_{\mathcal{S}_i} \mathbf{v} \rangle}{\|P_{\mathcal{S}_i} \Delta \theta_i\|_2 \, \|P_{\mathcal{S}_i} \mathbf{v}\|_2}
$$
Filters client updates exclusively within their active coordinate subspace $\mathcal{S}_i$, preventing false rejection of specialized non-IID clients.

---

## Modular Defense Architecture & v5 Screening CLI

### 1. Modular `DefenseHook` Interface (`src/core/defense_hooks.py`, `src/defense/hooks.py`)
`HierarchicalEnsembleEngine` delegates Byzantine filtering and robust aggregation through a 5-callback `DefenseHook` (`pre_filter_client_update`, `filter_clustering_signals`, `aggregate_cluster`, `aggregate_global`, `get_round_metrics`) backed by `RoundContext` and `ParameterSlices` (`compute_model_parameter_slices` partitions `model_to_vector` spans across `backbone`, `root_head`, `parent_head`, `local_head`, `buffers`, and `primary_classifier`). `UnifiedDefendedEngine` wraps `MultiTierDefenseHook` without duplicating `run_round()`. See [`src/defense/README_HOOKS.md`](src/defense/README_HOOKS.md) for the hook contract.

### 2. Multi-GPU Screening & Visualization CLI
```bash
# Run FedHEP v5 screening across single or dual GPUs (e.g., 2x T4 / L4 / A100)
python scripts/run_v5_ablation_screen.py \
  --dataset cifar100 \
  --seeds 42,123,7 \
  --methods topo_v4,topo_v51_bal_dl,topo_v51_bal_dl_cal \
  --gpus auto \
  --workers-per-gpu 1

# Generate 300-DPI PNG + vector PDF analysis charts from any completed --out-root
python -m src.experiments.v5_visualizer \
  --out-root results/v5_development \
  --dataset cifar100 \
  --seeds 42,123,7
```

---

## Repository Structure

```
Topology-aware-FDL/
|-- paper/                      # Camera-ready LaTeX paper suite (AAMAS 2027)
|   |-- main.tex                # Root manuscript file (compiles to 9 pages)
|   |-- main.pdf                # Compiled manuscript PDF
|   |-- Makefile                # Automated LaTeX build pipeline
|   |-- aamas.cls               # Official ACM / AAMAS document class
|   |-- references.bib          # Bibliography database
|   |-- sections/               # Individual section modules
|   |   |-- abstract.tex
|   |   |-- introduction.tex
|   |   |-- related_work.tex
|   |   |-- methodology.tex
|   |   |-- experiments.tex
|   |   \-- conclusion.tex
|   |-- figures/                # Publication plots & LaTeX table inputs
|   |   |-- architecture.pdf    # Figure 1: FedHEP system architecture
|   |   |-- fedhep_hierarchy_figure.tex # Standalone TikZ hierarchical diagram
|   |   |-- fig_sccf_geometry.tex       # Figure 2: SCCF subspace geometry
|   |   |-- graph_*.png         # Figures 4-7: Personalization, Byzantine & scaling plots
|   |   \-- table*.tex          # Tables 0-6: Benchmark LaTeX tables
|   \-- PDF_img/                # Vector PDF assets for standalone TikZ diagrams
|-- configs/                    # YAML experiment configurations
|   |-- comparison.yaml         # Main 5-regime benchmark matrix
|   |-- shard_cifar100_5regimes.yaml
|   |-- benchmarks/             # High-cardinality & scaling configs
|   |-- ablations/              # Component ablation suites
|   \-- byzantine/              # Adversarial robustness suites
|-- results/                    # Organized experimental results & reports
|   |-- README.md               # Index of v5 and v4 experimental artifacts
|   |-- FEDHEP_V5_IMPROVEMENT_REPORT.md # FedHEP v5 analysis & benchmark report
|   |-- FedHEP_v5_Experimental_Report.docx # DOCX summary report with plots
|   |-- v5_development/         # Canonical FedHEP v5 runs, baseline anchors, tables & plots
|   |   |-- tables/fedhep_v5_master.json # Canonical v5 benchmark database
|   |   \-- plots/              # Minimal comparison & Pareto PNG/PDF figures
|   |-- v4_paper_suite/         # Audited FedHEP v4 multi-track benchmark suite
|   \-- legacy_outputs/         # Earlier manuscript section artifacts & tables
|-- outputs/                    # Legacy paper audit master JSON/CSV
|   |-- master_experimental_data.json # Legacy manuscript audit database
|   \-- master_experimental_data.csv  # Legacy tabular summary
|-- src/                        # Core Python package
|   |-- core/                   # FL training engines, updaters & loss formulations
|   |   |-- model.py            # ResNet-9, MultiHeadResNet9, MobileNetV3
|   |   |-- updater.py          # Local updater with Balanced Softmax / ACLM & detached local head
|   |   |-- hierarchical_ensemble_engine.py # FedHEP 3-tier controller
|   |   |-- defense_hooks.py    # DefenseHook & ParameterSlices plugin contract
|   |   |-- unified_defended_engine.py # Thin MultiTierDefenseHook wrapper
|   |   |-- centralized_engine.py           # Star baseline engine (FedAvg, Ditto, FedRep)
|   |   \-- aggregator.py       # Consensus & robust aggregators
|   |-- defense/                # SCCF filtering, norm bounding, MultiTierDefenseHook & README_HOOKS.md
|   |-- baselines/              # FL baselines (FedAvg, FedProx, SCAFFOLD, Ditto, FedRep, etc.)
|   |-- data/                   # Data loaders & Dirichlet non-IID partitioners
|   |-- topologies/             # Dynamic topology & clustering graphs
|   \-- experiments/            # Experiment runners, metric loggers & v5_visualizer.py
|-- scripts/                    # Reproduction & analysis automation
|   |-- run_v5_ablation_screen.py # Multi-GPU FedHEP v5 lever & multi-seed runner
|   |-- build_v5_report_docx.py # FedHEP v5 DOCX report generator
|   |-- run_aamas_suite.py      # Unified CLI orchestrator (Jobs 1-5 & finalize)
|   |-- run_scale_50clients.py  # 50-client scalability sweep
|   |-- run_mobilenet_benchmark.py # MobileNetV3 edge benchmark
|   |-- profile_hardware_efficiency.py # Peak VRAM & batch latency profiler
|   |-- run_cifar100_ablation.py# Component ablation sweeps
|   |-- run_clustering_privacy_sweep.py # JL random projection privacy sweep
|   |-- generate_all_tables.py  # Automated LaTeX table generator
|   \-- full_audit_test.py      # Automated manuscript vs data verification
|-- tests/                      # Pytest unit tests
|-- setup_env.sh                # Linux / macOS environment setup
|-- setup_gpu.ps1               # Windows GPU / DirectML setup
|-- pyproject.toml              # Build & dependency configuration
\-- README.md
```

---

## Installation & Quick Start

### 1. Prerequisites
* **Operating System**: Linux (Ubuntu 20.04/22.04+ recommended), macOS, or Windows 10/11
* **Python**: `3.10`, `3.11`, or `3.12+`
* **Hardware Acceleration**: NVIDIA GPU (CUDA 11.8 / 12.x), AMD GPU (ROCm or DirectML), Apple Silicon (MPS), or Multi-core CPU fallback

---

### 2. Environment Setup

#### Option A: Automated Linux / macOS Virtualenv
```bash
# Clone the repository (or unpack the supplementary archive):
# git clone <anonymous-repo-url>
cd Topology-aware-FDL

# Sets up virtualenv, installs PyTorch with GPU auto-detection & dependencies
bash setup_env.sh
source .venv/bin/activate
```

#### Option B: Standard Python Virtual Environment (Cross-Platform)
```bash
cd Topology-aware-FDL

python -m venv .venv

# Activate environment:
# - On Linux / macOS:
source .venv/bin/activate
# - On Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

#### Option C: Ultra-Fast Setup with `uv`
```bash
uv venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

#### Option D: Windows AMD GPU (DirectML Acceleration)
```powershell
powershell -ExecutionPolicy Bypass -File setup_gpu.ps1
```

---

### 3. Dataset Setup & Pre-caching

FedHEP automatically downloads and caches required benchmarks on first execution. Alternatively, pre-download datasets using the utility script:

```bash
# Pre-download and unpack CIFAR-10 and CIFAR-100 datasets into data/
python scripts/download_cifar.py
```

* **CIFAR-10 / CIFAR-100**: Extracted under `data/cifar-10-batches-py/` and `data/cifar-100-python/`.
* **FEMNIST**: Generated on-the-fly via LEAF partitioner emulation or synthetic Dirichlet class grouping under `src/data/dataset.py`.

---

### 4. Verification Test Suite

Run pytest to ensure all module implementations, loss functions, aggregators, and defensive filters pass verification:
```bash
pytest tests/ -q
```
*All unit tests should pass with 0 errors.*

---

### 5. Fast Smoke Test (< 60 Seconds)

To verify the training engine, gradient routing, and evaluation hooks end-to-end before launching long runs:
```bash
python scripts/run_aamas_suite.py --smoke-test
# or equivalently:
python main.py --config configs/test_1round.yaml
```

---

## Reproducing Experiments

### A. Unified Orchestrator (AAMAS 2027 Full Suite)

Execute the complete experimental pipeline end-to-end:
```bash
# Run all benchmark jobs sequentially (Jobs 1 through 5, followed by finalize)
python scripts/run_aamas_suite.py --job all

# Alternatively, execute via bash pipeline:
bash scripts/run_master_pipeline.sh
```

---

### B. Individual Paper Experiments

#### 1. Main 5-Regime Personalization Benchmark (Tables 1 & 2)
Evaluates FedAvg, FedProx, SCAFFOLD, FedRep, Ditto, and FedHEP across 5 Dirichlet skew regimes ($\alpha \in \{\infty, 1.0, 0.5, 0.1, 0.05\}$) with ResNet-9 across 3 random seeds:
```bash
python scripts/run_aamas_suite.py --job 1
# or run directly via configuration:
python main.py --config configs/shard_cifar100_5regimes.yaml
```

#### 2. Multi-Attack Byzantine Robustness Matrix (Table 3)
Evaluates robustness under Label Flipping, Sign Flipping, Gradient Ascent, and Gaussian Noise across attacker fractions $q \in [0.0, 0.40]$:
```bash
python scripts/run_aamas_suite.py --job 2
# or directly via YAML:
python main.py --config configs/byzantine_matrix.yaml
```

#### 3. 50-Client Scalability with Partial Participation (Table 4)
Simulates a fleet of 50 edge devices under severe statistical skew with 20% partial client participation per round ($C_p = 0.20$):
```bash
python scripts/run_scale_50clients.py
```

#### 4. Real-World Edge Runtime Profiling (Table 5)
Profiles on-device peak memory footprint (VRAM MB), forward/backward batch latency (ms), and per-round communication payload on ResNet-9 and MobileNetV3-Small:
```bash
# Run MobileNetV3 accuracy benchmark:
python scripts/run_mobilenet_benchmark.py

# Profile peak VRAM and execution latency:
python scripts/profile_hardware_efficiency.py
```

#### 5. Component Ablation Studies (Table 6)
Quantifies individual contributions of Active-Class Logit Masking (ACLM), Collaborative Parent Head, and Coalition Bounds ($K=1$ Grand Coalition vs. $K=3$ Oracle):
```bash
python scripts/run_cifar100_ablation.py
```

#### 6. Extended Analysis Sweeps
* **Cluster Count ($K$) Sensitivity & Bipartite Certification**:
  ```bash
  python scripts/run_cluster_k_sensitivity.py
  ```
* **Representation Drift Analysis via Linear CKA**:
  ```bash
  python scripts/run_drift_analysis.py
  ```
* **Johnson-Lindenstrauss Random Projection Privacy & DP Sweep**:
  ```bash
  python scripts/run_clustering_privacy_sweep.py
  ```
* **Calibration & Distillation Ablation**:
  ```bash
  python scripts/run_calibration_distillation_ablation.py
  ```
* **Compute-Fairness Local Epoch Budget ($E=5$ vs $E=10$)**:
  ```bash
  python scripts/run_epoch_budget_ablation.py
  ```

---

### C. Processing Logs, Compiling Tables & Paper Verification

#### 1. Compile Camera-Ready LaTeX Tables
Extracts metrics from `outputs/` and auto-generates LaTeX tables into `outputs/tables/`:
```bash
python scripts/generate_all_tables.py
```

#### 2. Generate Manuscript Plots
Renders publication-grade vector PDF and high-res PNG plots adhering to standard formatting:
```bash
python scripts/plot_manuscript_figures.py
```

#### 3. Automated Data Audit vs. Manuscript
Verifies that every single numerical value, mean accuracy, tail fairness, and degradation rate in the paper tables strictly matches the ground-truth master experimental database:
```bash
python scripts/full_audit_test.py
```

#### 4. Build the Camera-Ready PDF Paper
Compile the complete 9-page manuscript in `paper/`:
```bash
cd paper
latexmk -pdf main.tex
# Output produced: paper/main.pdf (strictly 9 pages)
cd ..
```

#### 5. Package Anonymous Supplementary Archive (< 25 MB)
Per double-blind submission guidelines (size ceiling <= 25 MB), package all code, documentation, and audited experimental outputs while automatically excluding raw datasets (`data/`), `.git/`, and verifying zero identity leaks:
```bash
python scripts/package_submission.py
# Produces: fedhep_supplementary_material.zip (~4.99 MB, strictly under 25 MB)
```

---

## Citation

If you find this work, codebase, or pre-computed benchmark artifacts useful in your research, please cite:

```bibtex
@inproceedings{anonymous2027fedhep,
  title     = {FedHEP: Efficient Hierarchical Ensemble Personalization in Federated Learning},
  author    = {Anonymous Author(s)},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027},
  address   = {Hanoi, Vietnam}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
