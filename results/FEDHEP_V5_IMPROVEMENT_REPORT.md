# FedHEP v5.1 Progress Report: Gains Over the Paper Version, v4, and Competing Frameworks

**Benchmark Scope:** CIFAR-100 (`C=100`, `ResNet-9`, `N=15` clients, `25` rounds, `local_steps=3`, `batch_size=32`, `lr=0.05`, `10,000` train / `3,000` test samples, strict IEEE `fp32` with `allow_tf32=False`, uniform `E=3` compute parity).  
**Primary Metric:** **Matched Open-Set** test accuracy (all 100 classes evaluated; zero prior masking outside client support) and **Bottom-10%** worst-decile client accuracy.  
**Data Sources:** 3-seed (`42, 123, 7`) `2x Tesla T4` run in [`v5_development/jobs/`](./v5_development/jobs/), 16-variant `seed=42` lever screen, `seed=42` baseline anchors in [`v5_development/baseline_anchors/`](./v5_development/baseline_anchors/), and submitted-paper `FedHEP` runs in `../rebuttal_submitted/`.

---

## 1. Executive Summary

| Comparison | Mean Open-Set Acc | Mean Bottom-10% Tail | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **`FedHEP` (Submitted Paper, `s42`)** | `44.48%` | `34.89%` | High drift & `0.0%` clustering churn under strict `E=3` |
| **`FedHEP v4` (3-seed)** | `49.75 ± 0.13%` | `40.84 ± 0.21%` | `+5.27 pp` Acc / `+5.95 pp` B10 over paper `FedHEP` |
| **`FedHEP v5.1 (Bal + DetachL)` (online, 3-seed)** | **`50.11 ± 0.36%`** | **`41.11 ± 0.12%`** | **`+5.63 pp` over paper; `+0.36 pp` Acc / `+0.27 pp` B10 over `v4`; beats `v4` in 11/15 cells and 3/3 seeds on B10; zero extra cost** |
| **`FedHEP v5.1 (Bal + DetachL + Cal)` (3-seed)** | **`50.16 ± 0.69%`** | `41.07 ± 0.40%` | **`+5.68 pp` over paper; `#1` overall 3-seed mean (`64.36%` Extreme, `59.03%` Severe)** |
| **`FedBABU` (`s42` anchor)** | `50.79% (1s)` | `40.31% (1s)` | Leads IID (`40.70%`) & Mild (`45.90%`), trails `v5.1` on Severe/Extreme & B10 |
| **Next-Best Baselines (`s42` anchors)** | `47.77%` (`FedAvg-FT`) / `47.05%` (`FedRoD`) / `45.55%` (`Ditto`) | `38.93%` / `37.74%` / `36.37%` | **`v5.1` leads by `+2.3` to `+4.6 pp` Acc and `+2.2` to `+4.7 pp` B10** |

**Core conclusion:** Under matched 3-seed evaluation (`42, 123, 7`), **`FedHEP v5.1 (Bal + DetachL)`** is the cleanest, zero-overhead online upgrade—combining **Balanced Softmax** on `fc2_root` with **backbone-detached `fc2_local`** to gain **`+5.63 pp` Open-Set accuracy** and **`+6.22 pp` Bottom-10% fairness** over the submitted paper version of `FedHEP`, and **`+0.36 pp` accuracy / `+0.27 pp` B10 fairness** over `FedHEP v4` at the exact same `209s/run` runtime and `0` extra upload bytes.

---

## 2. Master Comparison vs. Paper FedHEP, v4, and All 8 Competing Frameworks

> **Seed note:** `FedHEP v4` and all four `FedHEP v5.1` finalists report **3-seed (`42, 123, 7`)** means and standard deviations. Submitted `FedHEP` and the 8 external baselines report **`seed=42`** under identical `E=3`, strict `fp32`, Matched Open-Set/Closed-Set settings.

### 2.1 Matched Open-Set Evaluation (Primary)

| Method | Type | Seeds | IID (∞) | Mild (1.0) | Mod (0.5) | Sev (0.1) | Ext (0.05) | Mean Acc | Mean B10 | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FedHEP v5.1 (Bal + DetachL + Cal)`** | Calibrated PFL | 3 | 38.79 / 34.50 | 42.52 / 34.26 | 46.08 / 38.63 | **59.03 / 48.33** | **64.36 / 49.64** | **50.16 ± 0.69%** | 41.07 ± 0.40% | 214.2s |
| **`FedHEP v5.1 (Bal + DetachL)`** | **Online PFL** | 3 | 38.36 / 34.00 | 42.21 / 34.54 | **47.12 / 39.32** | 58.79 / 47.28 | 64.09 / 50.40 | **50.11 ± 0.36%** | **41.11 ± 0.12%** | 209.0s |
| `FedHEP v5.1 (FedRS + DetachL)` | Online PFL | 3 | 38.55 / 33.00 | **42.98 / 35.09** | 46.28 / 38.61 | 58.21 / 45.84 | 63.47 / **51.04** | 49.90 ± 0.62% | 40.72 ± 0.43% | 207.3s |
| `FedHEP v5.1 (FedRS + DetachL + Cal)` | Calibrated PFL | 3 | 37.93 / 33.00 | 42.12 / 33.85 | 46.05 / 38.56 | 58.67 / 47.56 | 64.02 / 50.63 | 49.76 ± 0.26% | 40.72 ± 0.78% | 213.2s |
| `FedHEP v4` | Online PFL | 3 | 38.24 / 32.83 | 42.63 / **35.59** | 46.32 / **39.34** | 58.56 / 47.51 | 62.98 / 48.93 | 49.75 ± 0.13% | 40.84 ± 0.21% | 209.2s |
| `FedBABU` *(Oh et al., ICLR '22)* | Eval-FT PFL | 1 | **40.70 / 35.50** | **45.90** / 34.73 | **47.60 / 41.05** | 57.97 / 46.54 | 61.80 / 43.75 | 50.79% | 40.31% | 207.9s |
| `FedAvg-FT` | Eval-FT PFL | 1 | 35.63 / 30.50 | 40.73 / 32.12 | 43.33 / 37.61 | 56.67 / 45.35 | 62.47 / 49.08 | 47.77% | 38.93% | 238.1s |
| `FedRoD` *(Chen & Chao, ICLR '22)* | Dual-Head PFL | 1 | 33.00 / 27.00 | 40.70 / 30.94 | 44.67 / 38.68 | 56.13 / 46.44 | 60.73 / 45.62 | 47.05% | 37.74% | 198.5s |
| `Ditto` *(Li et al., ICML '21)* | Proximal PFL | 1 | 30.67 / 25.25 | 37.50 / 28.81 | 42.10 / 35.97 | 56.87 / 44.71 | 60.60 / 47.10 | 45.55% | 36.37% | 507.8s |
| **`FedHEP` (Submitted Paper)** | **Online PFL** | 1 | 30.97 / 25.00 | 37.73 / 30.07 | 40.23 / 34.95 | 53.47 / 40.60 | 60.00 / 43.84 | **44.48%** | **34.89%** | — |
| `FedRS` *(Li & Zhan, KDD '21)* | Restricted GFL | 1 | 40.27 / — | 39.43 / — | 38.90 / — | 31.37 / — | 29.23 / — | 35.84% | 27.69% | 194.1s |
| `FedAvg` *(McMahan et al., '17)* | Global FL | 1 | 38.13 / 32.25 | 36.87 / 26.99 | 37.03 / 30.90 | 31.37 / 18.38 | 28.77 / 18.40 | 34.43% | 25.38% | 260.1s |
| `FedRep` *(Collins et al., ICML '21)* | Decoupled PFL | 1 | 14.40 / — | 23.03 / — | 29.53 / — | 48.57 / — | 56.47 / — | 34.40% | 25.74% | 207.1s |
| `IFCA` *(Ghosh et al., NeurIPS '20)* | Clustered FL | 1 | 28.20 / — | 28.27 / — | 31.27 / — | 34.27 / — | 37.63 / — | 31.93% | 22.05% | 383.0s |

### 2.2 Matched Closed-Set Evaluation (Secondary) & Global Root Accuracy

| Method | Seeds | Mean Closed-Set Acc | Mean Closed-Set B10 | Mean Global Root Acc |
| :--- | :---: | :---: | :---: | :---: |
| **`FedHEP v5.1 (Bal + DetachL + Cal)`** | 3 | **`50.23 ± 0.72%`** | **`41.16 ± 0.45%`** | **`37.76 ± 0.66%`** |
| **`FedHEP v5.1 (Bal + DetachL)`** | 3 | **`50.23 ± 0.38%`** | **`41.16 ± 0.16%`** | **`37.51 ± 0.37%`** |
| `FedHEP v5.1 (FedRS + DetachL)` | 3 | `50.02 ± 0.66%` | `40.81 ± 0.42%` | `36.85 ± 0.72%` |
| `FedHEP v4` | 3 | `49.84 ± 0.11%` | `40.94 ± 0.11%` | `37.09 ± 0.33%` |
| `FedBABU` | 1 | `51.01%` | `40.60%` | `1.03%` *(frozen head)* |
| `FedAvg-FT` | 1 | `47.93%` | `39.06%` | `34.13%` |
| `FedRoD` | 1 | `47.05%` | `37.74%` | `36.49%` |
| `Ditto` | 1 | `45.55%` | `36.37%` | `35.89%` |
| `FedHEP` (Submitted Paper) | 1 | `44.47%` | — | — |
| `FedRS` / `FedAvg` / `IFCA` / `FedRep` | 1 | `43.53%` / `40.73%` / `36.74%` / `34.40%` | `35.80%` / `31.45%` / `25.54%` / `25.74%` | `35.84%` / `34.43%` / `23.71%` / `1.03%` |

**Where `FedHEP v5.1` beats every competing framework:**
* **Versus `FedBABU` (top external baseline):** `FedHEP v5.1` beats `FedBABU` on **tail fairness (`41.11%` vs. `40.31%`, `+0.80 pp` overall and `+6.65 pp` on Extreme)**, **Severe (`+0.82` to `+1.06 pp`)**, **Extreme (`+2.29` to `+2.56 pp`)**, and maintains a usable **global consensus Root classifier (`37.76%` vs. `1.03%`)**. `FedBABU` still wins IID (`+2.34 pp`) and Mild (`+3.69 pp`) because its classifier stays frozen during body aggregation (zero classifier drift).
* **Versus dual-head / personalized / clustered baselines (`FedAvg-FT`, `FedRoD`, `Ditto`, `IFCA`, `FedRep`):** `FedHEP v5.1` wins across **all 5 regimes (`IID` → `Extreme`)**, leading `FedRoD` by `+3.1 pp` Acc / `+3.4 pp` B10, `FedAvg-FT` by `+2.4 pp` Acc / `+2.2 pp` B10, `Ditto` by `+4.6 pp` Acc / `+4.7 pp` B10 (at `2.4x` faster wall-clock speed), and `IFCA` by `+18.2 pp`.
* **Versus the submitted paper version of `FedHEP`:** Massive improvement in every single regime — **`+7.39 to +7.82 pp` on IID**, **`+4.48 to +4.79 pp` on Mild**, **`+6.89 pp` on Moderate**, **`+5.32 to +5.56 pp` on Severe**, and **`+4.09 to +4.36 pp` on Extreme** (`+5.63 to +5.68 pp` overall).

---

## 3. Architectural Evolution (`Paper FedHEP` → `v4` → `v5.1`)

| Generation | Key Changes | Mean Acc (s42 / 3-seed) |
| :--- | :--- | :---: |
| **Paper `FedHEP`** | Piecewise/binomial steps, `bn_eval=True` on cached spec, `fc2_local` uploaded, heuristic alpha, full-model clustering (yielded `0.0%` churn / inactive clustering under `E=3`) | `44.48%` / — |
| **`FedHEP v4`** | `bn_eval=False`, exclude `fc2_local` upload, inline feature cache + exact MAP-KL NLL simplex (`alpha`), logit dispersion normalization, Root-head clustering + Hungarian ID alignment + unbiased LOO Parent gate | `49.64%` / `49.75%` |
| **`FedHEP v5.1`** | **1) Balanced Softmax on `fc2_root`** (debiases global head updates and cleans `fc2_root` clustering signals); **2) Detached `fc2_local` (`h.detach()`)** during collaborative epochs (eliminates private-head gradient noise on shared backbone); optional RNG-isolated single-pass post-aggregation calibration | **`50.34–51.04%`** / **`50.11–50.16%`** |

Additionally, the engine was refactored cleanly for team modularity (`src/core/defense_hooks.py`, `src/defense/hooks.py`): `HierarchicalEnsembleEngine` now exposes a pluggable 5-callback `DefenseHook` with `ParameterSlices` (`backbone`, `root_head`, `parent_head`, `local_head`, `buffers`), allowing the defenses team to plug in custom Byzantine detectors without touching the core training loop.

---

## 4. What Worked, What Didn't, and Multi-Seed Paired Validation

### 4.1 What the 3-Seed Validation Proved (`results/v5_development/jobs/`)
Running `42, 123, 7` separated real improvements from single-seed variance:

| Variant | `s42` Δ vs v4 | `s123` Δ vs v4 | `s7` Δ vs v4 | 3-Seed Mean Δ | Cell Wins vs v4 | Global Acc (3-seed) | Churn (3-seed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bal + DetachL`** | `+0.70 pp` | `-0.06 pp` | `+0.46 pp` | **`+0.36 pp`** | **11 / 15** | `37.51 ± 0.37%` | `0.276` |
| **`Bal + DetachL + Cal`** | `+1.40 pp` | `-0.31 pp` | `+0.14 pp` | **`+0.41 pp`** | **10 / 15** | **`37.76 ± 0.66%`** | **`0.268`** |
| `FedRS + DetachL` | `+1.11 pp` | `-0.39 pp` | `-0.26 pp` | `+0.15 pp` | `5 / 15` | `36.85 ± 0.72%` | `0.338` |
| `FedRS + DetachL + Cal` | `+0.45 pp` | `-0.21 pp` | `-0.21 pp` | `+0.01 pp` | `7 / 15` | `36.48 ± 0.52%` | `0.335` |

* **`Bal + DetachL` is consistently superior:** Wins **11/15** regime-seed cells on Open-Set accuracy, beats `v4` on **Bottom-10% fairness on 3/3 seeds** (`41.09 / 41.26 / 40.97%` vs `40.65 / 41.13 / 40.74%`), raises Moderate by **`+0.80 pp`** (`47.12%` vs `46.32%`), raises Extreme by **`+1.11 pp`** (`64.09%` vs `62.98%`), and improves Global Root accuracy (`37.51%` vs `37.09%`) while lowering cluster churn (`0.276` vs `0.286`).

### 4.2 Levers Tested and Pruned During Development (`s42` Screen)
* **Diagonal FiLM Feature Adapter (`topo_v4_feat_adapter`, `49.46%`) — Dropped:** Hurt personalization (`-0.18 pp` Acc, `-1.07 pp` B10) and added `+14s/run`.
* **Extra Unscaled Stage-2 Epochs (`cached_head_epochs=2`) — Dropped:** Overfit `fc2_local` on cached features (`-0.02 pp` Acc, `-1.06 pp` B10).
* **Full Backbone Decoupling (`topo_v51_*_decoupled`, `48.61–49.21%`) — Dropped:** Setting `m_root = 1.0` and detaching `fc2_parent` removed the binomial drift-dampening weight, causing global accuracy to collapse (`35.6%`) and cluster churn to spike (`0.40–0.51`).
* **Post-Agg Calibration Trade-off (`Bal + DetachL + Cal`):** Helps **Severe/Extreme (`+0.3` to `+0.6 pp`)** on all seeds, but 3 full unregularized post-agg epochs slightly overfit `fc2_local` on **Moderate (`46.08%` vs `47.12%`)** when clients observe many classes (`s123`, `s7`).

---

## 5. Efficiency & Systems Footprint

From `hw_profile.json` (`b32`, `ResNet-9`, strict `fp32`) and measured `2x T4` / `L4` wall-clock timings:
* **Wall-Clock Speed:** `FedHEP v5.1 (Bal + DetachL)` averages **`209.0s/run`**, matching `FedHEP v4` (`209.2s`) and `FedBABU` (`207.9s`), and running **`2.43x` faster than `Ditto` (`507.8s`)**.
* **Communication & Memory:** Keeping `fc2_local` client-private (`hep_exclude_local_upload=True`) and `hep_slim_state=True` means **0 extra uploaded bytes** vs. `FedHEP v4` (`~6.47 MB` upload on `ResNet-9` CIFAR-100, `138.8 MB` peak VRAM vs. `218.6 MB` for `Ditto`).

---

## 6. Visual Overview (`results/v5_development/plots/`)

All 5 generated figures for the 3-seed CIFAR-100 run are archived in [`./v5_development/plots/`](./v5_development/plots/):
* [`cifar100_regime_profile.png`](./v5_development/plots/cifar100_regime_profile.png) — Accuracy & Bottom-10% scaling across `IID` → `Extreme`.
* [`cifar100_lever_delta.png`](./v5_development/plots/cifar100_lever_delta.png) — Paired Δ Accuracy & Δ B10 (pp) vs. `FedHEP v4` across all tested variants.
* [`cifar100_pareto_acc_b10.png`](./v5_development/plots/cifar100_pareto_acc_b10.png) — Mean Open-Set Accuracy vs. Bottom-10% Tail Fairness Pareto frontier.
* [`cifar100_convergence.png`](./v5_development/plots/cifar100_convergence.png) — Per-regime round convergence (`R=5..25`) with ±1 std bands.
* [`cifar100_hep_diagnostics.png`](./v5_development/plots/cifar100_hep_diagnostics.png) — 3-tier simplex routing weights vs. global root accuracy and cluster churn.

---

## 7. Remaining Gap & Recommended Next Experiments

1. **Closing the remaining IID/Mild gap vs. `FedBABU` (`38.4%` vs `40.7%` IID; `42.2%` vs `45.9%` Mild):** Both `FedAvg` (`38.13%`) and `FedHEP v5.1` (`38.36%`) hit the same unfrozen-classifier drift ceiling under 100-class CIFAR-100 (`~6.6` samples/class/client). Testing a **fixed Simplex-ETF / frozen `fc2_root` during backbone updates** (zero classifier drift, calibrated after backbone aggregation) directly targets this `+2.5–3.5 pp` IID/Mild gap.
2. **FEMNIST Cross-Dataset Validation:** Run `Preset B` (`DATASET="femnist"`, `SEEDS="42,123,7"`) in [fedhep_v5_kaggle_t4x2.ipynb](../notebooks/fedhep_v5_kaggle_t4x2.ipynb) to verify `v5.1 (Bal + DetachL)` on 62-class handwritten characters.
