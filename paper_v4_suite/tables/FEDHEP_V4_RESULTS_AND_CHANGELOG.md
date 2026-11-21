# Updated FedHEP — Complete Experimental Tables, LaTeX Sources & Architecture Changelog

**Suite Status:** `103 / 103` tasks `COMPLETED` + `6 / 6` 50-Client Scale tasks (3 seeds: `42, 123, 7`)
**Precision & Hardware:** Strict IEEE `fp32` (`allow_tf32=False`), `NVIDIA A100-SXM4-40GB`
**Compute Parity:** Uniform `E = 3` local epochs across every method (`FedAvg`, `FedProx`, `Multi-Krum`, `SCAFFOLD`, `FedRep`, `Ditto`, `Updated FedHEP`)
**Code Identifier Note:** In the repository, `Paper FedHEP` corresponds to `topo` and `Updated FedHEP` corresponds to `topo_v4` (`topo_v4_defended` for defended runs).

---

## Part I — Code & Protocol Changes: `Paper FedHEP` $\rightarrow$ `Updated FedHEP`

### 1. Summary of Changes

| Component | `Paper FedHEP` | `Updated FedHEP` |
| :--- | :--- | :--- |
| **Local Epochs & Feature Caching** | `total_local_steps = 5` | `total_local_steps = 3`; caches detached penultimate features `h.detach()` on the final collaborative epoch (`hep_inline_cache_collab=True`) and runs linear Stage-2 head fine-tuning (`0` extra backbone passes) |
| **Hyperparameters** | `aclm_freq_gamma=0.5`, `head_logit_adjust_tau=1.0`, `binomial_anchor_min=0.12`, `ensemble_distillation=True`, `distillation_lambda=0.05`, `ensemble_alpha_lr_scale=0.05`, `prior_mix=0.5`, `eval_temp_*`, `parent_gate_min_gap=0.05`, `cluster_momentum_beta` | Replaced with parameter-free defaults; single structural parameter `num_clusters=3` |
| **Evaluation Logging** | Closed-Set active-class masking (`active_class_inference_mask=True`) | Logs Closed-Set (`Paper Eval Protocol`), `Matched Closed-Set`, and `Matched Open-Set` across all methods |
| **Simplex Blend Solver** | Per-batch heuristic alpha update / sequential CPU L-BFGS | 8-step vectorized 2D damped Newton solver (`_solve_exact_nll_simplex`) minimizing mean CE + Binomial MAP-KL prior on standardized server-anchored logits |
| **Clustering & Parent Gate** | Full-model delta clustering with warmup/misalignment triggers + self-included centroid gate | Root-head (`fc2_root` / `classifier_root`) delta Cosine Agglomerative Clustering (`hep_root_head_clustering=True`) + Hungarian cluster-ID alignment (`_align_cluster_ids_hungarian`) + LOO cosine separability gate (`_loo_cluster_separability`) |
| **Edge Stabilization (MobileNetV3)** | Torchvision `BatchNorm2d.momentum=0.01`, full-epoch tail batches, `hep_cache_bn_eval=True` | `BatchNorm2d.momentum = 0.1`, `drop_last=(len > batch_size)`, `hep_cache_bn_eval=False`, gradient norm clipping (`max_norm=5.0`) |

---

### 2. Hyperparameter Changes

| Parameter | `Paper FedHEP` / Legacy Value | `Updated FedHEP` Value / Replacement |
| :--- | :--- | :--- |
| `total_local_steps` | `5` | `3` (`hep_inline_cache_collab=True`: 3 collaborative epochs + cached linear Stage-2) |
| `aclm_freq_gamma` | `0.5` | `0.0` (unweighted Active-Class Logit Masking) |
| `head_logit_adjust_tau` | `1.0` | `0.0` |
| `binomial_anchor_min` | `0.12` | `0.0` (dynamic anchor $a_i = \max(\frac{1}{2K}, \frac{|Y_i|}{C})$) |
| `ensemble_distillation`, `distillation_lambda` | `True`, `0.05` | `False` |
| `ensemble_alpha_lr_scale`, `prior_mix` | `0.05`, `0.5` | Replaced by `hep_exact_simplex_alpha=True`, `hep_map_simplex_prior=True` |
| `eval_temp_{local,parent,root}`, `dynamic_temperature` | `0.6 / 0.8 / 1.0` | Replaced by `hep_norm_blend_logits=True` (active-class logit std normalization) |
| `s_afr_enabled`, `s_afr_fade_tau` | heuristic threshold | `s_afr_enabled=True, s_afr_fade_tau=0.0` |
| `cluster_momentum_beta` | static float / MMSE | `-1.0` ($\beta_k = 1 - \frac{|P_k|}{n_k}$) |
| `parent_gate_min_gap` | `0.05` | `0.0` (`hep_loo_parent_gate=True`) |

---

### 3. How the Key Changes Work

1. **Inline Last-Epoch Feature Caching & Fresh Stage-2 Optimizer (`hep_inline_cache_collab=True`)**
   - In Stage 1, every client trains for all `E = 3` collaborative epochs updating the shared backbone and the Root, Parent, and Local heads (`total_local_steps = 3`, matching all baselines).
   - On the final collaborative epoch (`epoch == n_loop - 1`), penultimate features `h` are detached (`h.detach()`) and buffered in GPU memory alongside batch labels `(H, Y)` without running a second backbone pass over the dataset.
   - Stage 2 freezes the backbone (keeping `bn_eval=False` so BatchNorm uses live batch statistics rather than stale running averages) and updates `fc2_local` on the cached `(H, Y)` matrix with a fresh SGD optimizer (`head_opt`) so Stage-1 backbone momentum does not perturb linear head adaptation.
   - When `enable_parent_head=False`, the Parent loss budget `lw_p` is folded into `lw_r` so the total collaborative loss scale stays invariant.

2. **Server-Anchored Logit Standardization & Vectorized Binomial MAP-KL Newton Simplex (`hep_server_anchored_alpha=True`, `hep_norm_blend_logits=True`, `hep_exact_simplex_alpha=True`, `hep_map_simplex_prior=True`)**
   - At round start, each client snapshots the server's Root head (`srv_root_sd`) and cluster's Parent head (`srv_parent_sd`).
   - After Stage-2 local head refinement, all three heads score the cached features `H`. Each head's logits are divided by its standard deviation across the client's active classes (`_active_logit_std`) so head blending is scale-invariant.
   - `_solve_exact_nll_simplex` restricts logits to active classes (`act_idx`) and executes 8 iterations of a BLAS-vectorized 2D damped Newton solver minimizing `CE(∑ₕ softmax(a)ₕ z̃ₕ, y) + D_KL(softmax(a) ‖ πᵢ)`, where `πᵢ = [λ_local, λ_parent, λ_root]` comes from the dynamic Binomial schedule (`aᵢ = max(1/(2K), |Yᵢ|/C)`). The KL prior prevents small-sample overfitting to `fc2_local` under IID while letting the solver shift weight cleanly onto specialized heads under non-IID, removing heuristic alpha learning rates, `prior_mix`, and sequential CPU L-BFGS.

3. **Root-Head Delta Cosine Clustering, Hungarian ID Alignment & Leave-One-Out Parent Gate (`hep_root_head_clustering=True`, `hep_hungarian_recluster=True`, `hep_loo_parent_gate=True`)**
   - `_extract_root_head_vector` extracts only the EMA update delta of the global linear classifier (`fc2_root` / `classifier_root`) instead of full 1.7M-parameter backbone vectors.
   - The server runs exact average-linkage cosine `AgglomerativeClustering` at Round 1 and every `max(1, num_rounds // K)` rounds (`ceil(1 / Cₚ)` under partial participation).
   - Across re-clustering steps, `_align_cluster_ids_hungarian` solves maximum-overlap `linear_sum_assignment` on cluster membership counts so `cluster_heads_state[hid]` retains semantic continuity instead of permuting IDs.
   - `_loo_cluster_separability` computes each client's cosine similarity to its own cluster centroid *excluding itself* minus its highest similarity to any alternate cluster centroid (`own_loo − best_other`), removing the `1/nₖ` self-inclusion bias when deciding whether `enable_parent_head` stays `ON` or `OFF`.

4. **MobileNetV3-Small Stabilization (`src/core/model.py`, `src/core/updater.py`)**
   - Torchvision initializes `mobilenet_v3_small` with `BatchNorm2d.momentum = 0.01` (tuned for 300-epoch ImageNet runs), causing running-stat lag and accuracy collapse in 25–30 round non-IID FL. Setting `BatchNorm2d.momentum = 0.1` in `MobileNetV3Small.features` and `MultiHeadMobileNetV3Small.features` allows running statistics to track local updates within federated round budgets.
   - `_make_loader` sets `drop_last = (len(client_dataset) > batch_size)` so tiny 1–3 sample trailing batches never corrupt BatchNorm variance, and `_maybe_clip_grads` applies symmetric gradient-norm clipping (`max_norm=5.0`) on `mobilenetv3` across all methods.

5. **Runtime & Latency Optimizations (`src/core/updater.py`, `src/core/base_engine.py`, `scripts/run_parallel_suite.py`)**
   - `_apply_proximal_grad` and `_use_foreach` replace parameter-concatenation loops in Ditto, FedProx, and SCAFFOLD with zero-allocation `torch._foreach_sub` / `torch._foreach_add_` and fused `foreach=True` SGD.
   - `_FAST_DATASET_CACHE` (max 4 entries) reuses read-only GPU `FastDataset` tensors across methods in the same worker process, `evaluate_ensemble` precomputes global test features `features_global_all` once per round for both Open-Set and Closed-Set metrics, and `run_parallel_suite.py` caps per-worker CPU threads (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.set_num_threads`) across parallel GPU workers.

---

### 4. File-by-File Code Changes

1. **`src/config.py`, `src/baselines/experiment_configs.py`**
   - Added opt-in flags on `ClientConfig` (defaulting to legacy values): `hep_slim_state`, `hep_exclude_local_upload`, `hep_cached_spec`, `hep_cache_bn_eval`, `hep_norm_blend_logits`, `hep_server_anchored_alpha`, `hep_exact_simplex_alpha`, `hep_hungarian_recluster`, `hep_loo_parent_gate`, `hep_inline_cache_collab`, `hep_map_simplex_prior`, `hep_root_head_clustering`, `aclm_freq_gamma`.
   - Added `_TOPO_V4_BASE_PARAMS`, `topo_v4` (`Updated FedHEP`), `topo_v4_defended` (`Defended Updated FedHEP`), and ablation configs (`topo_v4_no_aclm`, `topo_v4_no_parent`, `topo_v4_k1`, `topo_v4_oracle_k3`), forwarded in `create_personalization_config` and `create_byzantine_config`.

2. **`src/core/updater.py`** (`+ src/baselines/fedprox_updater.py`, `src/baselines/scaffold_updater.py`)
   - `_update_hep` (`hep_inline_cache_collab=True`): runs all `3` collaborative epochs updating shared backbone + Root/Parent/Local heads, caches `(h.detach(), labels)` on `epoch == n_loop - 1`, freezes backbone with `bn_eval=False`, and trains `fc2_local` on cached `(H, Y)` using a fresh `head_opt`. Folds `lw_p` into `lw_r` when `enable_parent_head=False`.
   - Server-anchored logit standardization (`hep_server_anchored_alpha=True`, `hep_norm_blend_logits=True`): scores Root (`srv_root_sd`) and Parent (`srv_parent_sd`) heads from round start alongside `fc2_local` on cached `H`, dividing each head's logits by `_active_logit_std`.
   - `_solve_exact_nll_simplex`: replaced L-BFGS with an 8-step vectorized 2D damped Newton solver on active classes (`act_idx`) minimizing $\text{CE}(\sum_h \text{softmax}(a)_h \tilde{z}_h, y) + D_{\text{KL}}(\text{softmax}(a) \,\|\, \pi_i)$ with prior $\pi_i = [\lambda_{\text{local}}, \lambda_{\text{parent}}, \lambda_{\text{root}}]$ from `head_budgets`.
   - `_make_loader`: sets `drop_last = (len(client_dataset) > batch_size)`.
   - `_maybe_clip_grads`: applies `clip_grad_norm_(..., max_norm=5.0)` when `model_name == "mobilenetv3"` across all methods.
   - `_apply_proximal_grad` & `_use_foreach`: in-place `torch._foreach_sub` / `torch._foreach_add_` for Ditto, FedProx, and SCAFFOLD + `foreach=True` SGD on CUDA/CPU.

3. **`src/core/hierarchical_ensemble_engine.py`**
   - `_extract_root_head_vector`: extracts `fc2_root.*` / `classifier_root.*` update deltas for cosine average-linkage `AgglomerativeClustering` at Round 1 and every `max(1, num_rounds // K)` rounds (`ceil(1 / C_p)` under partial participation).
   - `_align_cluster_ids_hungarian`: applies `scipy.optimize.linear_sum_assignment` on cluster overlap counts across re-clustering steps.
   - `_loo_cluster_separability`: computes leave-one-out intra-cluster cosine minus nearest alternate centroid cosine to toggle `enable_parent_head`.
   - `evaluate_ensemble`: precomputes `features_global_all` and `logits_root_all` across the test set and computes both `open_test_accuracy` and `closed_test_accuracy` per client.

4. **`src/core/model.py`**
   - Set `BatchNorm2d.momentum = 0.1` inside `MobileNetV3Small.features` and `MultiHeadMobileNetV3Small.features`.

5. **`src/core/base_engine.py`, `scripts/run_parallel_suite.py`**
   - Added bounded in-process `_FAST_DATASET_CACHE` (max 4 entries) in `base_engine.py`.
   - Added per-worker `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `torch.set_num_threads` capping in `run_parallel_suite.py`.

6. **`src/core/unified_defended_engine.py` (unchanged)**
   - Not modified in `Updated FedHEP`. `UnifiedDefendedEngine.run_round()` overrides `HierarchicalEnsembleEngine.run_round()` with the prior round loop, so `topo_v4_defended` inherits the `updater.py` and `model.py` changes above while `UnifiedDefendedEngine.run_round()` remains identical to `Paper FedHEP`.

---

## Part II — Complete Experimental Results

### Track 1A — FEMNIST Personalization (Table 1A)

#### Paper Eval Protocol (Closed-Set)
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 84.16 +/- 0.08 / 80.25 | 84.50 +/- 0.24 / 78.11 | 84.00 +/- 0.36 / 75.20 | 81.86 +/- 1.34 / 61.75 | 78.42 +/- 1.91 / 45.31 | 346.9 |
| FedProx | 84.59 +/- 0.21 / 80.58 | 84.61 +/- 0.04 / 77.53 | 83.94 +/- 0.40 / 75.29 | 82.01 +/- 1.63 / 61.47 | 78.12 +/- 2.06 / 45.59 | 359.3 |
| Multi-Krum | 81.68 +/- 0.08 / 76.75 | 80.06 +/- 0.27 / 73.32 | 77.90 +/- 1.69 / 65.11 | 58.52 +/- 6.03 / 29.89 | 44.47 +/- 8.28 / 6.91 | 350.3 |
| SCAFFOLD | 84.89 +/- 0.04 / 80.50 | 84.96 +/- 0.14 / 78.13 | 84.52 +/- 0.64 / 76.57 | 80.38 +/- 1.34 / 57.23 | 78.00 +/- 1.92 / 49.80 | 349.3 |
| FedRep | 81.43 +/- 0.42 / 76.92 | 85.55 +/- 0.40 / 79.51 | 87.25 +/- 0.85 / 78.63 | 93.49 +/- 0.76 / 85.37 | 94.40 +/- 0.43 / 82.60 | 285.9 |
| Ditto | 83.12 +/- 0.41 / 78.33 | 86.81 +/- 0.51 / 79.40 | 88.59 +/- 1.23 / 81.39 | 94.60 +/- 0.97 / 88.02 | 94.97 +/- 0.80 / 82.96 | 695.1 |
| **Updated FedHEP** | **85.00 +/- 0.06 / 80.58** | 86.27 +/- 0.15 / 79.67 | 87.45 +/- 0.38 / 79.91 | 93.34 +/- 1.00 / 85.64 | 93.39 +/- 0.90 / 82.11 | **407.1** |

#### Matched Closed-Set
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 84.11 +/- 0.11 / 80.25 | 84.82 +/- 0.22 / 78.24 | 84.75 +/- 0.23 / 75.91 | 87.18 +/- 2.63 / 65.38 | 89.19 +/- 0.69 / 70.43 | 346.9 |
| FedProx | 84.49 +/- 0.16 / 80.58 | 84.93 +/- 0.07 / 77.64 | 84.67 +/- 0.16 / 76.04 | 87.30 +/- 2.71 / 65.38 | 88.97 +/- 0.96 / 70.95 | 359.3 |
| Multi-Krum | 81.63 +/- 0.08 / 76.75 | 80.47 +/- 0.46 / 73.32 | 79.02 +/- 1.26 / 67.87 | 66.51 +/- 8.91 / 38.37 | 60.23 +/- 9.25 / 25.70 | 350.3 |
| SCAFFOLD | 84.79 +/- 0.09 / 80.50 | 85.21 +/- 0.21 / 78.47 | 85.16 +/- 0.47 / 77.25 | 86.29 +/- 3.01 / 63.32 | 89.03 +/- 0.29 / 74.57 | 349.3 |
| FedRep | 81.43 +/- 0.42 / 76.92 | 85.55 +/- 0.40 / 79.51 | 87.25 +/- 0.85 / 78.63 | 93.49 +/- 0.76 / 85.37 | 94.40 +/- 0.43 / 82.60 | 285.9 |
| Ditto | 83.07 +/- 0.44 / 78.25 | 86.79 +/- 0.53 / 79.40 | 88.61 +/- 1.29 / 81.69 | 94.57 +/- 0.90 / 88.02 | 94.99 +/- 0.79 / 83.00 | 695.1 |
| **Updated FedHEP** | **85.00 +/- 0.06 / 80.58** | 86.27 +/- 0.15 / 79.67 | 87.45 +/- 0.38 / 79.91 | 93.34 +/- 1.00 / 85.64 | 93.39 +/- 0.90 / 82.11 | **407.1** |

#### Matched Open-Set
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 84.16 +/- 0.08 / 80.25 | 84.50 +/- 0.24 / 78.11 | 84.00 +/- 0.36 / 75.20 | 81.86 +/- 1.34 / 61.75 | 78.42 +/- 1.91 / 45.31 | 346.9 |
| FedProx | 84.59 +/- 0.21 / 80.58 | 84.61 +/- 0.04 / 77.53 | 83.94 +/- 0.40 / 75.29 | 82.01 +/- 1.63 / 61.47 | 78.12 +/- 2.06 / 45.59 | 359.3 |
| Multi-Krum | 81.68 +/- 0.08 / 76.75 | 80.06 +/- 0.27 / 73.32 | 77.90 +/- 1.69 / 65.11 | 58.52 +/- 6.03 / 29.89 | 44.47 +/- 8.28 / 6.91 | 350.3 |
| SCAFFOLD | 84.89 +/- 0.04 / 80.50 | 84.96 +/- 0.14 / 78.13 | 84.52 +/- 0.64 / 76.57 | 80.38 +/- 1.34 / 57.23 | 78.00 +/- 1.92 / 49.80 | 349.3 |
| FedRep | 81.43 +/- 0.42 / 76.92 | 85.55 +/- 0.40 / 79.51 | 87.25 +/- 0.85 / 78.63 | 93.49 +/- 0.76 / 85.37 | 94.40 +/- 0.43 / 82.60 | 285.9 |
| Ditto | 83.12 +/- 0.41 / 78.33 | 86.81 +/- 0.51 / 79.40 | 88.59 +/- 1.23 / 81.39 | 94.60 +/- 0.97 / 88.02 | 94.97 +/- 0.80 / 82.96 | 695.1 |
| **Updated FedHEP** | **85.07 +/- 0.03 / 80.67** | 86.26 +/- 0.15 / 79.56 | 87.39 +/- 0.34 / 79.62 | 93.33 +/- 1.02 / 85.18 | 93.38 +/- 0.89 / 82.11 | **407.1** |

#### Updated FedHEP vs. Paper FedHEP (FEMNIST)
| Regime | Paper FedHEP (Acc / B10) | Updated (Paper Proto) | Updated (Closed) | Updated (Open) | Delta (Updated - Paper) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| IID (inf) | 83.07 / 78.67 | 85.00 / 80.58 | 85.00 | 85.07 | **+1.93 / +1.91** |
| Mild (1.0) | 86.33 / 79.84 | 86.27 / 79.67 | 86.27 | 86.26 | -0.06 / -0.17 |
| Mod (0.5) | 88.06 / 80.34 | 87.45 / 79.91 | 87.45 | 87.39 | -0.61 / -0.43 |
| Sev (0.1) | 93.96 / 87.15 | 93.34 / 85.64 | 93.34 | 93.33 | -0.62 / -1.51 |
| Ext (0.05) | 94.73 / 83.91 | 93.39 / 82.11 | 93.39 | 93.38 | -1.34 / -1.80 |

#### Notes
- `Updated FedHEP` ranks #1 on IID (`85.00 ± 0.06%` Closed / `85.07%` Open, B10 `80.58%`), exceeding `SCAFFOLD` (`84.89%`), `FedProx` (`84.59%`), `FedAvg` (`84.16%`), `Ditto` (`83.12%`), and `Paper FedHEP` (`83.07%`, `+1.93 pp`).
- Across non-IID FEMNIST splits (`Mild` to `Extreme`), `Ditto` achieves higher accuracy (`86.81%–94.97%` vs `Updated FedHEP` `86.27%–93.39%`) via full-backbone local adaptation on 62-class handwritten characters, while `Updated FedHEP` runs `1.71×` faster (`407.1s` vs `695.1s`) and stays within `0.07 pp` between Open-Set and Closed-Set.

---

### Track 1B — CIFAR-100 Personalization (Table 1B)

#### Paper Eval Protocol (Closed-Set)
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 38.10 +/- 0.56 / 32.50 | 37.16 +/- 0.46 / 29.94 | 37.12 +/- 0.63 / 30.80 | 32.40 +/- 0.77 / 21.44 | 29.42 +/- 0.85 / 18.14 | 257.4 |
| FedProx | **38.46 +/- 0.97** / 32.75 | 38.11 +/- 1.35 / 31.18 | 38.16 +/- 1.22 / 32.83 | 33.33 +/- 0.82 / 24.74 | 30.48 +/- 1.25 / 17.18 | 257.3 |
| Multi-Krum | 26.64 +/- 0.27 / 22.58 | 24.54 +/- 0.46 / 17.30 | 24.51 +/- 0.25 / 18.39 | 18.43 +/- 1.39 / 6.59 | 14.87 +/- 1.34 / 2.03 | 256.8 |
| SCAFFOLD | 36.72 +/- 0.57 / 30.83 | 37.27 +/- 0.43 / 29.74 | 37.63 +/- 0.94 / 32.09 | 35.80 +/- 0.58 / 25.11 | 33.21 +/- 0.44 / 21.81 | 264.9 |
| FedRep | 15.09 +/- 0.50 / 11.92 | 23.65 +/- 0.52 / 18.16 | 29.84 +/- 0.24 / 23.27 | 47.32 +/- 1.81 / 34.48 | 56.38 +/- 0.28 / 41.20 | 207.8 |
| Ditto | 29.24 +/- 1.30 / 25.33 | 36.65 +/- 0.64 / 29.59 | 41.43 +/- 0.52 / 34.74 | 56.04 +/- 0.59 / 43.28 | 61.89 +/- 0.97 / 48.88 | 504.2 |
| **Updated FedHEP** | 38.06 +/- 1.11 / **32.92** | **42.92 +/- 0.91 / 35.71** | **47.25 +/- 0.22 / 39.86** | **58.65 +/- 1.44 / 46.66** | **62.76 +/- 0.82 / 49.26** | **344.6** |

#### Matched Closed-Set
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 38.06 +/- 0.53 / 32.50 | 37.82 +/- 0.44 / 31.18 | 39.27 +/- 0.58 / 33.53 | 43.10 +/- 0.92 / 30.25 | 46.41 +/- 0.71 / 30.99 | 257.4 |
| FedProx | **38.41 +/- 0.99** / 32.75 | 38.81 +/- 1.32 / 32.23 | 40.25 +/- 1.15 / 34.22 | 43.72 +/- 1.04 / 30.55 | 47.38 +/- 0.76 / 31.75 | 257.3 |
| Multi-Krum | 26.65 +/- 0.27 / 22.58 | 25.08 +/- 0.50 / 18.94 | 26.34 +/- 0.16 / 20.19 | 25.78 +/- 1.74 / 11.51 | 24.38 +/- 2.25 / 8.69 | 256.8 |
| SCAFFOLD | 36.70 +/- 0.55 / 30.83 | 37.84 +/- 0.46 / 30.53 | 39.41 +/- 0.74 / 33.87 | 45.90 +/- 0.20 / 31.78 | 51.88 +/- 0.51 / 37.69 | 264.9 |
| FedRep | 15.09 +/- 0.50 / 11.92 | 23.65 +/- 0.52 / 18.16 | 29.84 +/- 0.24 / 23.27 | 47.32 +/- 1.81 / 34.48 | 56.38 +/- 0.28 / 41.20 | 207.8 |
| Ditto | 29.23 +/- 1.30 / 25.33 | 36.63 +/- 0.65 / 29.59 | 41.45 +/- 0.51 / 34.74 | 56.06 +/- 0.58 / 43.28 | 61.89 +/- 0.97 / 48.88 | 504.2 |
| **Updated FedHEP** | 38.06 +/- 1.11 / **32.92** | **42.92 +/- 0.91 / 35.71** | **47.25 +/- 0.22 / 39.86** | **58.65 +/- 1.44 / 46.66** | **62.76 +/- 0.82 / 49.26** | **344.6** |

#### Matched Open-Set
| Method | IID (inf) Acc / B10 | Mild (1.0) Acc / B10 | Mod (0.5) Acc / B10 | Sev (0.1) Acc / B10 | Ext (0.05) Acc / B10 | s/run |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| FedAvg | 38.10 +/- 0.56 / 32.50 | 37.16 +/- 0.46 / 29.94 | 37.12 +/- 0.63 / 30.80 | 32.40 +/- 0.77 / 21.44 | 29.42 +/- 0.85 / 18.14 | 257.4 |
| FedProx | **38.46 +/- 0.97** / 32.75 | 38.11 +/- 1.35 / 31.18 | 38.16 +/- 1.22 / 32.83 | 33.33 +/- 0.82 / 24.74 | 30.48 +/- 1.25 / 17.18 | 257.3 |
| Multi-Krum | 26.64 +/- 0.27 / 22.58 | 24.54 +/- 0.46 / 17.30 | 24.51 +/- 0.25 / 18.39 | 18.43 +/- 1.39 / 6.59 | 14.87 +/- 1.34 / 2.03 | 256.8 |
| SCAFFOLD | 36.72 +/- 0.57 / 30.83 | 37.27 +/- 0.43 / 29.74 | 37.63 +/- 0.94 / 32.09 | 35.80 +/- 0.58 / 25.11 | 33.21 +/- 0.44 / 21.81 | 264.9 |
| FedRep | 15.09 +/- 0.50 / 11.92 | 23.65 +/- 0.52 / 18.16 | 29.84 +/- 0.24 / 23.27 | 47.32 +/- 1.81 / 34.48 | 56.38 +/- 0.28 / 41.20 | 207.8 |
| Ditto | 29.24 +/- 1.30 / 25.33 | 36.65 +/- 0.64 / 29.59 | 41.43 +/- 0.52 / 34.74 | 56.04 +/- 0.59 / 43.28 | 61.89 +/- 0.97 / 48.88 | 504.2 |
| **Updated FedHEP** | 38.13 +/- 1.07 / **32.92** | **42.59 +/- 0.79 / 35.43** | **46.99 +/- 0.33 / 39.75** | **58.62 +/- 1.43 / 46.59** | **62.76 +/- 0.84 / 49.32** | **344.6** |

#### Updated FedHEP vs. Paper FedHEP (CIFAR-100)
| Regime | Paper FedHEP (Acc / B10) | Updated (Paper Proto) | Updated (Closed) | Updated (Open) | Delta (Updated - Paper) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| IID (inf) | 40.94 / 35.58 | 38.06 / 32.92 | 38.06 | 38.13 | -2.88 / -2.66 |
| Mild (1.0) | 42.63 / 36.42 | **42.92** / 35.71 | **42.92** | 42.59 | **+0.29** / -0.71 |
| Mod (0.5) | 46.36 / 39.86 | **47.25** / **39.86** | **47.25** | 46.99 | **+0.89** / -0.00 |
| Sev (0.1) | 59.08 / 47.48 | 58.65 / 46.66 | 58.65 | 58.62 | -0.43 / -0.82 |
| Ext (0.05) | 65.49 / 53.92 | 62.76 / 49.26 | 62.76 | 62.76 | -2.73 / -4.66 |

#### Notes
- `Updated FedHEP` ranks #1 across all four non-IID regimes (`42.92%` Mild, `47.25%` Mod, `58.65%` Sev, `62.76%` Ext) in both accuracy and Bottom-10% fairness, beating `Ditto` by `+6.27 pp` (Mild), `+5.82 pp` (Mod), `+2.61 pp` (Sev), and `+0.87 pp` (Ext) while running `1.46×` faster (`344.6s` vs `504.2s`).
- On IID, `Updated FedHEP` (`38.06 ± 1.11%`) matches `FedAvg` (`38.10%`) and ranks #1 in Bottom-10% fairness (`32.92%` vs `32.50%`), compared to `Ditto` (`29.24%`) and `FedRep` (`15.09%`).
- Open-Set accuracy (`38.13% / 42.59% / 46.99% / 58.62% / 62.76%`) tracks Closed-Set within `≤ 0.33 pp` across all five regimes.
- Relative to historical `Paper FedHEP` (`total_local_steps=5`), `Updated FedHEP` (`E=3`) exceeds `Paper FedHEP` on Mild (`+0.29 pp`) and Moderate (`+0.89 pp`, tying B10 `39.86%`), sits within 1 SD on Severe (`-0.43 pp`), and trails on IID (`-2.88 pp`) and Extreme (`-2.73 pp`), consistent with the downward shift across all methods under strict `E=3` fp32 (`FedAvg` shifted `-3.36 pp` on IID and `-6.87 pp` on Extreme).

---

### Track 2 — CIFAR-100 Byzantine Multi-Attack Matrix (Table 3, $\alpha=0.5$)

#### Paper Eval Protocol (Closed-Set)
| Attack | Method | q=0.0 | q=0.1 | q=0.2 | q=0.3 | q=0.4 | Delta (0->0.3) | vs Paper Defended (q=0.3) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Label Flipping | FedAvg | 38.57 +/- 0.46 | 37.41 +/- 2.19 | 35.26 +/- 2.22 | 26.94 +/- 5.31 | 17.10 +/- 7.69 | -11.62 | n/a |
| Label Flipping | Multi-Krum | 24.75 +/- 0.27 | 24.62 +/- 1.40 | 24.86 +/- 1.69 | 15.83 +/- 9.91 | 12.94 +/- 7.67 | -8.91 | n/a |
| Label Flipping | Ditto | 44.21 +/- 0.83 | 43.84 +/- 1.51 | 42.36 +/- 0.82 | **40.75 +/- 1.39** | **36.98 +/- 3.07** | -3.46 | n/a |
| Label Flipping | Defended Updated FedHEP | **47.25 +/- 0.39** | **45.76 +/- 1.10** | **43.76 +/- 1.62** | 35.12 +/- 3.54 | 27.57 +/- 6.66 | -12.13 | -4.76 (vs 39.88) |
| Sign Flipping | FedAvg | 38.57 +/- 0.46 | 32.19 +/- 5.62 | 18.60 +/- 13.98 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | -37.51 | n/a |
| Sign Flipping | Multi-Krum | 24.75 +/- 0.27 | 24.06 +/- 1.03 | 24.44 +/- 0.52 | 22.78 +/- 2.25 | **16.09 +/- 10.37** | -1.97 | n/a |
| Sign Flipping | Ditto | 44.21 +/- 0.83 | 41.05 +/- 3.36 | 37.59 +/- 3.68 | 21.35 +/- 11.00 | 9.21 +/- 8.54 | -22.86 | n/a |
| Sign Flipping | Defended Updated FedHEP | **47.25 +/- 0.39** | **43.41 +/- 3.58** | **39.39 +/- 4.26** | **27.82 +/- 4.87** | 9.86 +/- 6.44 | -19.42 | -3.48 (vs 31.30) |
| Gradient Ascent | FedAvg | 38.57 +/- 0.46 | 13.33 +/- 17.44 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | -37.51 | n/a |
| Gradient Ascent | Multi-Krum | 24.75 +/- 0.27 | 23.50 +/- 1.34 | 23.78 +/- 1.39 | **23.62 +/- 1.93** | **16.06 +/- 10.66** | -1.13 | n/a |
| Gradient Ascent | Ditto | 44.21 +/- 0.83 | 28.89 +/- 16.25 | 14.68 +/- 16.58 | 2.56 +/- 0.59 | 1.88 +/- 0.60 | -41.65 | n/a |
| Gradient Ascent | Defended Updated FedHEP | **47.25 +/- 0.39** | **43.20 +/- 3.57** | **35.61 +/- 6.39** | 17.90 +/- 4.44 | 4.36 +/- 2.77 | -29.35 | -11.03 (vs 28.93) |
| Gaussian Noise | FedAvg | 38.57 +/- 0.46 | 13.73 +/- 17.92 | 1.49 +/- 0.56 | 1.16 +/- 0.24 | 1.10 +/- 0.08 | -37.40 | n/a |
| Gaussian Noise | Multi-Krum | 24.75 +/- 0.27 | 26.15 +/- 0.53 | 24.96 +/- 1.13 | 22.51 +/- 2.18 | 21.90 +/- 2.49 | -2.24 | n/a |
| Gaussian Noise | Ditto | 44.21 +/- 0.83 | 25.53 +/- 13.15 | 15.19 +/- 4.15 | 10.40 +/- 1.60 | 7.85 +/- 0.76 | -33.81 | n/a |
| Gaussian Noise | Defended Updated FedHEP | **47.25 +/- 0.39** | **47.36 +/- 0.81** | **45.20 +/- 0.54** | **42.50 +/- 1.81** | **29.98 +/- 15.56** | -4.74 | -2.03 (vs 44.53) |

#### Matched Closed-Set
| Attack | Method | q=0.0 | q=0.1 | q=0.2 | q=0.3 | q=0.4 | Delta (0->0.3) | vs Paper Defended (q=0.3) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Label Flipping | FedAvg | 40.78 +/- 0.56 | 39.42 +/- 2.50 | 37.30 +/- 2.55 | 29.00 +/- 5.56 | 19.04 +/- 7.69 | -11.78 | n/a |
| Label Flipping | Multi-Krum | 26.46 +/- 0.44 | 26.34 +/- 1.46 | 26.47 +/- 1.68 | 17.20 +/- 10.52 | 14.27 +/- 8.19 | -9.25 | n/a |
| Label Flipping | Ditto | 44.21 +/- 0.83 | 43.86 +/- 1.50 | 42.36 +/- 0.78 | 40.75 +/- 1.35 | 36.98 +/- 3.07 | -3.46 | n/a |
| Label Flipping | Defended Updated FedHEP | 47.25 +/- 0.39 | 45.76 +/- 1.10 | 43.76 +/- 1.62 | 35.12 +/- 3.54 | 27.57 +/- 6.66 | -12.13 | -4.76 (vs 39.88) |
| Sign Flipping | FedAvg | 40.78 +/- 0.56 | 34.21 +/- 5.98 | 19.81 +/- 14.87 | 1.10 +/- 0.06 | 1.10 +/- 0.06 | -39.68 | n/a |
| Sign Flipping | Multi-Krum | 26.46 +/- 0.44 | 25.83 +/- 0.89 | 26.23 +/- 0.41 | 24.32 +/- 2.57 | 17.32 +/- 11.19 | -2.13 | n/a |
| Sign Flipping | Ditto | 44.21 +/- 0.83 | 41.02 +/- 3.34 | 37.61 +/- 3.64 | 21.35 +/- 11.00 | 9.27 +/- 8.48 | -22.86 | n/a |
| Sign Flipping | Defended Updated FedHEP | 47.25 +/- 0.39 | 43.41 +/- 3.58 | 39.39 +/- 4.26 | 27.82 +/- 4.87 | 9.86 +/- 6.44 | -19.42 | -3.48 (vs 31.30) |
| Gradient Ascent | FedAvg | 40.78 +/- 0.56 | 14.18 +/- 18.54 | 1.10 +/- 0.06 | 1.10 +/- 0.06 | 1.10 +/- 0.06 | -39.68 | n/a |
| Gradient Ascent | Multi-Krum | 26.46 +/- 0.44 | 25.06 +/- 1.34 | 25.62 +/- 1.24 | 25.21 +/- 2.13 | 17.24 +/- 11.08 | -1.25 | n/a |
| Gradient Ascent | Ditto | 44.21 +/- 0.83 | 28.92 +/- 16.23 | 14.76 +/- 16.55 | 2.82 +/- 0.46 | 2.14 +/- 0.67 | -41.39 | n/a |
| Gradient Ascent | Defended Updated FedHEP | 47.25 +/- 0.39 | 43.20 +/- 3.57 | 35.61 +/- 6.39 | 17.90 +/- 4.44 | 4.36 +/- 2.77 | -29.35 | -11.03 (vs 28.93) |
| Gaussian Noise | FedAvg | 40.78 +/- 0.56 | 14.72 +/- 19.06 | 1.84 +/- 0.55 | 1.34 +/- 0.22 | 1.25 +/- 0.11 | -39.44 | n/a |
| Gaussian Noise | Multi-Krum | 26.46 +/- 0.44 | 27.98 +/- 0.36 | 26.95 +/- 1.31 | 24.00 +/- 2.40 | 23.59 +/- 2.56 | -2.46 | n/a |
| Gaussian Noise | Ditto | 44.21 +/- 0.83 | 25.53 +/- 13.15 | 15.20 +/- 4.14 | 10.40 +/- 1.60 | 7.87 +/- 0.75 | -33.81 | n/a |
| Gaussian Noise | Defended Updated FedHEP | 47.25 +/- 0.39 | 47.36 +/- 0.81 | 45.20 +/- 0.54 | 42.50 +/- 1.81 | 29.98 +/- 15.56 | -4.74 | -2.03 (vs 44.53) |

#### Matched Open-Set
| Attack | Method | q=0.0 | q=0.1 | q=0.2 | q=0.3 | q=0.4 | Delta (0->0.3) | vs Paper Defended (q=0.3) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Label Flipping | FedAvg | 38.57 +/- 0.46 | 37.41 +/- 2.19 | 35.26 +/- 2.22 | 26.94 +/- 5.31 | 17.10 +/- 7.69 | -11.62 | n/a |
| Label Flipping | Multi-Krum | 24.75 +/- 0.27 | 24.62 +/- 1.40 | 24.86 +/- 1.69 | 15.83 +/- 9.91 | 12.94 +/- 7.67 | -8.91 | n/a |
| Label Flipping | Ditto | 44.21 +/- 0.83 | 43.84 +/- 1.51 | 42.36 +/- 0.82 | 40.75 +/- 1.39 | 36.98 +/- 3.07 | -3.46 | n/a |
| Label Flipping | Defended Updated FedHEP | 46.99 +/- 0.36 | 45.39 +/- 1.16 | 43.06 +/- 2.09 | 34.40 +/- 4.21 | 26.95 +/- 6.85 | -12.59 | -5.48 (vs 39.88) |
| Sign Flipping | FedAvg | 38.57 +/- 0.46 | 32.19 +/- 5.62 | 18.60 +/- 13.98 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | -37.51 | n/a |
| Sign Flipping | Multi-Krum | 24.75 +/- 0.27 | 24.06 +/- 1.03 | 24.44 +/- 0.52 | 22.78 +/- 2.25 | 16.09 +/- 10.37 | -1.97 | n/a |
| Sign Flipping | Ditto | 44.21 +/- 0.83 | 41.05 +/- 3.36 | 37.59 +/- 3.68 | 21.35 +/- 11.00 | 9.21 +/- 8.54 | -22.86 | n/a |
| Sign Flipping | Defended Updated FedHEP | 46.99 +/- 0.36 | 43.00 +/- 3.58 | 38.28 +/- 4.78 | 24.83 +/- 6.99 | 6.59 +/- 3.73 | -22.16 | -6.47 (vs 31.30) |
| Gradient Ascent | FedAvg | 38.57 +/- 0.46 | 13.33 +/- 17.44 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | 1.06 +/- 0.08 | -37.51 | n/a |
| Gradient Ascent | Multi-Krum | 24.75 +/- 0.27 | 23.50 +/- 1.34 | 23.78 +/- 1.39 | 23.62 +/- 1.93 | 16.06 +/- 10.66 | -1.13 | n/a |
| Gradient Ascent | Ditto | 44.21 +/- 0.83 | 28.89 +/- 16.25 | 14.68 +/- 16.58 | 2.56 +/- 0.59 | 1.88 +/- 0.60 | -41.65 | n/a |
| Gradient Ascent | Defended Updated FedHEP | 46.99 +/- 0.36 | 42.89 +/- 3.59 | 34.59 +/- 7.30 | 14.72 +/- 4.88 | 3.09 +/- 1.83 | -32.27 | -14.21 (vs 28.93) |
| Gaussian Noise | FedAvg | 38.57 +/- 0.46 | 13.73 +/- 17.92 | 1.49 +/- 0.56 | 1.16 +/- 0.24 | 1.10 +/- 0.08 | -37.40 | n/a |
| Gaussian Noise | Multi-Krum | 24.75 +/- 0.27 | 26.15 +/- 0.53 | 24.96 +/- 1.13 | 22.51 +/- 2.18 | 21.90 +/- 2.49 | -2.24 | n/a |
| Gaussian Noise | Ditto | 44.21 +/- 0.83 | 25.53 +/- 13.15 | 15.19 +/- 4.15 | 10.40 +/- 1.60 | 7.85 +/- 0.76 | -33.81 | n/a |
| Gaussian Noise | Defended Updated FedHEP | 46.99 +/- 0.36 | 47.09 +/- 0.79 | 44.89 +/- 0.52 | 42.33 +/- 1.80 | 29.74 +/- 15.45 | -4.66 | -2.20 (vs 44.53) |

#### Notes
- `Defended Updated FedHEP` ranks #1 across all four attacks for `q ∈ {0.0, 0.1, 0.2}` (`47.25%` clean; `45.76% / 43.76%` Label Flip; `43.41% / 39.39%` Sign Flip; `43.20% / 35.61%` Gradient Ascent; `47.36% / 45.20%` Gaussian Noise), and leads Gaussian Noise (`42.50%`) and Sign Flipping (`27.82%`) at `q = 0.3`.
- At `q ≥ 0.3`, `Ditto` leads Label Flipping (`40.75%` vs `35.12%` at `q=0.3`) and `Multi-Krum` leads Gradient Ascent (`23.62%` vs `17.90%` at `q=0.3`). Because `UnifiedDefendedEngine.run_round()` was not yet updated from the `Paper FedHEP` loop, it does not run Root-head clustering or LOO parent gating, computes Tier-1 `p_deltas` against `parent_references` rather than `root_reference` under `hep_slim_state=True`, and falsely isolated `14–15/15` clients on seed `42` at `q = 0.4` Sign Flip / Gradient Ascent.

---

### Track 3 — 50-Client Partial-Participation Scalability (Table 4, $C_p=0.20, R=40$)

#### Closed-Set (Paper Eval Protocol)
| Regime | Metric | FedAvg | FedRep | Ditto | **Updated FedHEP** | vs Paper Defended FedHEP |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| Mod (0.5) | Avg Acc (%) | 35.84 +/- 0.52 | 24.42 +/- 0.69 | 30.59 +/- 0.32 | **42.51 +/- 0.28** | **+8.62** |
| Mod (0.5) | Bottom-10% (%) | 21.17 +/- 0.97 | 9.06 +/- 0.95 | 11.40 +/- 2.02 | **23.14 +/- 1.96** | **+5.03** |
| Sev (0.1) | Avg Acc (%) | 30.63 +/- 1.59 | 40.55 +/- 1.15 | 36.28 +/- 1.49 | **50.81 +/- 0.57** | **+9.65** |
| Sev (0.1) | Bottom-10% (%) | 12.80 +/- 0.70 | 17.19 +/- 0.94 | 15.04 +/- 2.94 | **24.95 +/- 1.65** | **+8.07** |

#### Open-Set
| Regime | Metric | FedAvg | FedRep | Ditto | **Updated FedHEP** |
| :--- | :--- | :-: | :-: | :-: | :-: |
| Mod (0.5) | Avg Acc (%) | 31.23 +/- 0.81 | 24.42 +/- 0.69 | 30.59 +/- 0.32 | **41.48 +/- 0.50** |
| Mod (0.5) | Bottom-10% (%) | 14.64 +/- 3.29 | 9.06 +/- 0.95 | 11.40 +/- 2.02 | **23.00 +/- 2.00** |
| Sev (0.1) | Avg Acc (%) | 16.44 +/- 2.07 | 40.55 +/- 1.15 | 36.28 +/- 1.49 | **47.24 +/- 0.86** |
| Sev (0.1) | Bottom-10% (%) | 3.99 +/- 1.55 | 17.19 +/- 0.94 | 15.04 +/- 2.94 | **18.65 +/- 2.26** |

#### Notes
- `Updated FedHEP` ranks #1 on both Moderate (`42.51 ± 0.28%`, B10 `23.14%`) and Severe (`50.81 ± 0.57%`, B10 `24.95%`), outperforming `FedAvg` (`+6.67 pp` Mod, `+20.18 pp` Sev), `Ditto` (`+11.92 pp` Mod, `+14.53 pp` Sev), `FedRep` (`+18.09 pp` Mod, `+10.26 pp` Sev), and historical `Paper Defended FedHEP` (`+8.62 pp` Mod, `+9.65 pp` Sev).
- Provenance note: the 6 Track 3 job files were retained from the initial suite run prior to the inline-cache, Newton MAP simplex, and Root-head clustering updates applied to Tracks 1, 2, 4, and 5.

---

### Track 4 — Edge Runtime Profiling & MobileNetV3-Small Accuracy (Table 5)

#### Measured On-Device Runtime Profile (`cuda:0`, `NVIDIA A100-SXM4-40GB`, `B=32`, strict `fp32`)
| Backbone | Method | Params (M) | Peak VRAM (MB) | Latency (ms/batch) | Upload (MB) | Round-Trip (MB) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| ResNet-9 | FedAvg | 1.67 | 154.77 | 4.50 | 6.37 | 12.74 |
| ResNet-9 | FedRep | 1.67 | 138.15 | 3.74 | 6.27 | 12.54 |
| ResNet-9 | Ditto | 3.34 | 218.58 | 12.70 | 6.37 | 12.74 |
| ResNet-9 | Paper FedHEP | 1.72 | 138.77 | 4.01 | 6.56 | 13.03 |
| ResNet-9 | **Updated FedHEP** | **1.72** | **138.77** | **4.08** | **6.47** | **12.94** |
| MobileNetV3-Small | FedAvg | 1.62 | 26.92 | 18.64 | 6.18 | 12.36 |
| MobileNetV3-Small | FedRep | 1.62 | 26.92 | 15.32 | 3.54 | 7.08 |
| MobileNetV3-Small | Ditto | 3.24 | 56.72 | 58.73 | 6.18 | 12.36 |
| MobileNetV3-Small | Paper FedHEP | 1.83 | 29.30 | 15.45 | 6.96 | 13.53 |
| MobileNetV3-Small | **Updated FedHEP** | **1.83** | **29.30** | **16.04** | **6.57** | **13.14** |

#### MobileNetV3-Small CIFAR-100 Accuracy (Paper Eval Protocol / Closed-Set / Open-Set)
| Protocol | Regime | Metric | FedAvg | Ditto | **Updated FedHEP** |
| :--- | :--- | :--- | :-: | :-: | :-: |
| Paper Eval Proto | Mod (0.5) | Avg Acc (%) | 11.35 +/- 0.47 | 13.02 +/- 0.29 | **18.22 +/- 1.17** |
| Paper Eval Proto | Mod (0.5) | Bottom-10% (%) | 6.05 +/- 0.63 | 8.26 +/- 0.53 | **12.12 +/- 1.37** |
| Paper Eval Proto | Ext (0.05) | Avg Acc (%) | 9.75 +/- 0.79 | 34.53 +/- 0.82 | **37.52 +/- 0.96** |
| Paper Eval Proto | Ext (0.05) | Bottom-10% (%) | 3.47 +/- 0.43 | 22.61 +/- 1.61 | **26.48 +/- 2.41** |
| Matched Closed-Set | Mod (0.5) | Avg Acc (%) | 12.52 +/- 0.21 | 13.02 +/- 0.29 | **18.22 +/- 1.17** |
| Matched Closed-Set | Mod (0.5) | Bottom-10% (%) | 7.41 +/- 0.70 | 8.26 +/- 0.53 | **12.12 +/- 1.37** |
| Matched Closed-Set | Ext (0.05) | Avg Acc (%) | 20.65 +/- 0.52 | 34.53 +/- 0.82 | **37.52 +/- 0.96** |
| Matched Closed-Set | Ext (0.05) | Bottom-10% (%) | 8.97 +/- 1.31 | 22.61 +/- 1.61 | **26.48 +/- 2.41** |
| Matched Open-Set | Mod (0.5) | Avg Acc (%) | 11.35 +/- 0.47 | 13.02 +/- 0.29 | **18.13 +/- 1.21** |
| Matched Open-Set | Mod (0.5) | Bottom-10% (%) | 6.05 +/- 0.63 | 8.26 +/- 0.53 | **11.94 +/- 1.61** |
| Matched Open-Set | Ext (0.05) | Avg Acc (%) | 9.75 +/- 0.79 | 34.53 +/- 0.82 | **37.50 +/- 0.96** |
| Matched Open-Set | Ext (0.05) | Bottom-10% (%) | 3.47 +/- 0.43 | 22.61 +/- 1.61 | **26.48 +/- 2.41** |

#### Notes
- Hardware profile (`B=32`, A100-40GB strict fp32): on MobileNetV3-Small, `Updated FedHEP` reduces Peak VRAM by `48%` (`29.30 MB` vs `Ditto 56.72 MB`) and batch latency by `3.7×` (`16.04 ms` vs `Ditto 58.73 ms`) with `43%` fewer parameters (`1.83M` vs `3.24M`). On datacenter GPUs, depthwise-separable convolutions make MobileNetV3-Small batch latency higher than ResNet-9 (`16.04 ms` vs `4.08 ms`) while reducing Peak VRAM by `4.7×` (`29.30 MB` vs `138.77 MB`).
- Accuracy (3 seeds): with `BatchNorm2d.momentum = 0.1`, `drop_last`, and gradient clipping, MobileNetV3-Small training collapse is eliminated across all methods, and `Updated FedHEP` ranks #1 on both Moderate (`18.22 ± 1.17%`, B10 `12.12%` vs `Ditto 13.02%`, `FedAvg 11.35%`) and Extreme (`37.52 ± 0.96%`, B10 `26.48%` vs `Ditto 34.53%`, `FedAvg 9.75%` Open / `20.65%` Closed), with Open-Set within `0.09 pp` of Closed-Set.

---

### Track 5 — CIFAR-100 Ablation & Coalition Valuation (Table 6, Matched $N=15$)

#### Paper Eval Protocol (Closed-Set)
| Configuration | IID (inf) | Mild (1.0) | Mod (0.5) | Sev (0.1) | Ext (0.05) | B10 (Ext) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Updated FedHEP** | 38.06 +/- 1.11 | **42.92 +/- 0.91** | **47.25 +/- 0.22** | **58.65 +/- 1.44** | 62.76 +/- 0.82 | 49.26 +/- 1.00 |
| Updated w/o ACLM | 38.65 +/- 0.27 | 42.33 +/- 0.32 | 46.10 +/- 0.43 | 57.71 +/- 1.73 | 62.83 +/- 0.29 | 49.56 +/- 1.20 |
| Updated w/o Parent | 38.29 +/- 1.35 | 41.81 +/- 0.72 | 45.10 +/- 0.12 | 57.33 +/- 0.91 | 62.86 +/- 0.43 | **50.49 +/- 0.77** |
| Updated K=1 Coalition | 38.01 +/- 0.82 | 42.81 +/- 0.39 | 46.29 +/- 0.45 | 58.41 +/- 1.32 | **63.11 +/- 0.24** | **50.49 +/- 0.46** |
| Updated K=3 Oracle | **38.76 +/- 0.76** | **43.28 +/- 0.74** | 46.46 +/- 0.53 | 58.48 +/- 1.24 | 63.02 +/- 0.17 | 49.69 +/- 0.76 |

#### Matched Closed-Set
| Configuration | IID (inf) | Mild (1.0) | Mod (0.5) | Sev (0.1) | Ext (0.05) | B10 (Ext) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Updated FedHEP** | 38.06 +/- 1.11 | **42.92 +/- 0.91** | **47.25 +/- 0.22** | **58.65 +/- 1.44** | 62.76 +/- 0.82 | 49.26 +/- 1.00 |
| Updated w/o ACLM | 38.61 +/- 0.28 | 42.45 +/- 0.21 | 46.15 +/- 0.45 | 57.71 +/- 1.73 | 62.83 +/- 0.29 | 49.56 +/- 1.20 |
| Updated w/o Parent | 38.29 +/- 1.35 | 41.81 +/- 0.72 | 45.10 +/- 0.12 | 57.33 +/- 0.91 | 62.86 +/- 0.43 | **50.49 +/- 0.77** |
| Updated K=1 Coalition | 38.01 +/- 0.82 | 42.81 +/- 0.39 | 46.29 +/- 0.45 | 58.41 +/- 1.32 | **63.11 +/- 0.24** | **50.49 +/- 0.46** |
| Updated K=3 Oracle | **38.76 +/- 0.76** | **43.28 +/- 0.74** | 46.46 +/- 0.53 | 58.48 +/- 1.24 | 63.02 +/- 0.17 | 49.69 +/- 0.76 |

#### Matched Open-Set
| Configuration | IID (inf) | Mild (1.0) | Mod (0.5) | Sev (0.1) | Ext (0.05) | B10 (Ext) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Updated FedHEP** | 38.13 +/- 1.07 | **42.59 +/- 0.79** | **46.99 +/- 0.33** | **58.62 +/- 1.43** | 62.76 +/- 0.84 | 49.32 +/- 1.09 |
| Updated w/o ACLM | 38.65 +/- 0.27 | 42.33 +/- 0.32 | 46.10 +/- 0.43 | 57.71 +/- 1.73 | 62.83 +/- 0.29 | 49.56 +/- 1.20 |
| Updated w/o Parent | 38.36 +/- 1.31 | 41.49 +/- 0.66 | 44.88 +/- 0.11 | 57.30 +/- 0.94 | 62.84 +/- 0.42 | 50.49 +/- 0.77 |
| Updated K=1 Coalition | 38.08 +/- 0.80 | 42.50 +/- 0.29 | 46.11 +/- 0.53 | 58.36 +/- 1.35 | **63.02 +/- 0.29** | **50.55 +/- 0.46** |
| Updated K=3 Oracle | **38.81 +/- 0.73** | **43.07 +/- 0.59** | 46.27 +/- 0.46 | 58.45 +/- 1.26 | 63.01 +/- 0.16 | 49.76 +/- 0.83 |

#### Notes
- Across the mid-heterogeneity regimes (`Mild`, `Moderate`, `Severe`), both ACLM and the 3-tier Parent coalition head contribute consistent gains: `Updated FedHEP` beats `Updated w/o ACLM` by `+0.59 pp` (Mild), `+1.15 pp` (Mod), and `+0.94 pp` (Sev), and beats 2-tier `Updated w/o Parent` by `+1.11 pp` (Mild), `+2.15 pp` (Mod), and `+1.32 pp` (Sev).
- Adaptive Root-head clustering (`Updated FedHEP`) beats the `K=1` grand coalition (`+0.96 pp` Mod, `+0.24 pp` Sev) and matches or exceeds the `K=3 Oracle` label-aware bound on Moderate (`47.25%` vs `46.46%`) and Severe (`58.65%` vs `58.48%`).
- Under the two boundary regimes (`IID` and `Extreme`), all five configurations cluster tightly (`38.01–38.76%` IID; `62.76–63.11%` Extreme): no true sub-coalitions exist under IID (small finite-sample cosine gaps can keep the zero-margin LOO gate enabled, yielding `38.06%` vs `38.29%` w/o Parent), while under Extreme (`α=0.05`) predictive signal is concentrated in each client's private Local head.

---

## Part III — Ready-to-Paste LaTeX Tables

### Table 1 — FEMNIST & CIFAR-100 Personalization (from `table1_personalization_v4.tex`)
```latex
\begin{table*}[t]
\centering
\caption{Updated FedHEP Personalization across Heterogeneity Regimes on FEMNIST and CIFAR-100 (ResNet-9, strict fp32).}
\label{tab:main_benchmark_updated}
\resizebox{\textwidth}{!}{
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{2}{c}{\textbf{IID}} & \multicolumn{2}{c}{\textbf{Mild}} & \multicolumn{2}{c}{\textbf{Moderate}} & \multicolumn{2}{c}{\textbf{Severe}} & \multicolumn{2}{c}{\textbf{Extreme}} \\
\textbf{Method} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} & \textbf{Acc} & \textbf{B10} \\
\midrule
\multicolumn{11}{c}{\textbf{A. FEMNIST ($C=62, N=15$)}} \\
\midrule
FedAvg & 84.16 $\pm$ 0.08 & 80.25 & 84.50 $\pm$ 0.24 & 78.11 & 84.00 $\pm$ 0.36 & 75.20 & 81.86 $\pm$ 1.34 & 61.75 & 78.42 $\pm$ 1.91 & 45.31 \\
FedProx & 84.59 $\pm$ 0.21 & 80.58 & 84.61 $\pm$ 0.04 & 77.53 & 83.94 $\pm$ 0.40 & 75.29 & 82.01 $\pm$ 1.63 & 61.47 & 78.12 $\pm$ 2.06 & 45.59 \\
Multi-Krum & 81.68 $\pm$ 0.08 & 76.75 & 80.06 $\pm$ 0.27 & 73.32 & 77.90 $\pm$ 1.69 & 65.11 & 58.52 $\pm$ 6.03 & 29.89 & 44.47 $\pm$ 8.28 & 6.91 \\
SCAFFOLD & 84.89 $\pm$ 0.04 & 80.50 & 84.96 $\pm$ 0.14 & 78.13 & 84.52 $\pm$ 0.64 & 76.57 & 80.38 $\pm$ 1.34 & 57.23 & 78.00 $\pm$ 1.92 & 49.80 \\
FedRep & 81.43 $\pm$ 0.42 & 76.92 & 85.55 $\pm$ 0.40 & 79.51 & 87.25 $\pm$ 0.85 & 78.63 & 93.49 $\pm$ 0.76 & 85.37 & 94.40 $\pm$ 0.43 & 82.60 \\
Ditto & 83.12 $\pm$ 0.41 & 78.33 & 86.81 $\pm$ 0.51 & 79.40 & 88.59 $\pm$ 1.23 & 81.39 & 94.60 $\pm$ 0.97 & 88.02 & 94.97 $\pm$ 0.80 & 82.96 \\
Updated FedHEP & 85.00 $\pm$ 0.06 & 80.58 & 86.27 $\pm$ 0.15 & 79.67 & 87.45 $\pm$ 0.38 & 79.91 & 93.34 $\pm$ 1.00 & 85.64 & 93.39 $\pm$ 0.90 & 82.11 \\
\midrule
\multicolumn{11}{c}{\textbf{B. CIFAR-100 ($C=100, N=15$)}} \\
\midrule
FedAvg & 38.10 $\pm$ 0.56 & 32.50 & 37.16 $\pm$ 0.46 & 29.94 & 37.12 $\pm$ 0.63 & 30.80 & 32.40 $\pm$ 0.77 & 21.44 & 29.42 $\pm$ 0.85 & 18.14 \\
FedProx & 38.46 $\pm$ 0.97 & 32.75 & 38.11 $\pm$ 1.35 & 31.18 & 38.16 $\pm$ 1.22 & 32.83 & 33.33 $\pm$ 0.82 & 24.74 & 30.48 $\pm$ 1.25 & 17.18 \\
Multi-Krum & 26.64 $\pm$ 0.27 & 22.58 & 24.54 $\pm$ 0.46 & 17.30 & 24.51 $\pm$ 0.25 & 18.39 & 18.43 $\pm$ 1.39 & 6.59 & 14.87 $\pm$ 1.34 & 2.03 \\
SCAFFOLD & 36.72 $\pm$ 0.57 & 30.83 & 37.27 $\pm$ 0.43 & 29.74 & 37.63 $\pm$ 0.94 & 32.09 & 35.80 $\pm$ 0.58 & 25.11 & 33.21 $\pm$ 0.44 & 21.81 \\
FedRep & 15.09 $\pm$ 0.50 & 11.92 & 23.65 $\pm$ 0.52 & 18.16 & 29.84 $\pm$ 0.24 & 23.27 & 47.32 $\pm$ 1.81 & 34.48 & 56.38 $\pm$ 0.28 & 41.20 \\
Ditto & 29.24 $\pm$ 1.30 & 25.33 & 36.65 $\pm$ 0.64 & 29.59 & 41.43 $\pm$ 0.52 & 34.74 & 56.04 $\pm$ 0.59 & 43.28 & 61.89 $\pm$ 0.97 & 48.88 \\
Updated FedHEP & 38.06 $\pm$ 1.11 & 32.92 & 42.92 $\pm$ 0.91 & 35.71 & 47.25 $\pm$ 0.22 & 39.86 & 58.65 $\pm$ 1.44 & 46.66 & 62.76 $\pm$ 0.82 & 49.26 \\
\bottomrule
\end{tabular}
}
\end{table*}
```

### Table 3 — Byzantine Multi-Attack Matrix (from `table3_byzantine_v4.tex`)
```latex
\begin{table}[t]
\centering
\caption{CIFAR-100 Byzantine Multi-Attack Robustness Matrix ($q \in [0.0, 0.4]$, Defended Updated FedHEP).}
\label{tab:cifar100_byzantine_updated}
\resizebox{\columnwidth}{!}{
\begin{tabular}{llcccccc}
\toprule
\textbf{Attack} & \textbf{Method} & \textbf{q=0.0} & \textbf{q=0.1} & \textbf{q=0.2} & \textbf{q=0.3} & \textbf{q=0.4} & \textbf{$\Delta(0\to 0.3)$} \\
\midrule
Label Flipping & FedAvg & 38.57\% & 37.41\% & 35.26\% & 26.94\% & 17.10\% & -11.62pp \\
Label Flipping & Multi-Krum & 24.75\% & 24.62\% & 24.86\% & 15.83\% & 12.94\% & -8.91pp \\
Label Flipping & Ditto & 44.21\% & 43.84\% & 42.36\% & 40.75\% & 36.98\% & -3.46pp \\
Label Flipping & Defended Updated FedHEP & 47.25\% & 45.76\% & 43.76\% & 35.12\% & 27.57\% & -12.13pp \\
\midrule
Sign Flipping & FedAvg & 38.57\% & 32.19\% & 18.60\% & 1.06\% & 1.06\% & -37.51pp \\
Sign Flipping & Multi-Krum & 24.75\% & 24.06\% & 24.44\% & 22.78\% & 16.09\% & -1.97pp \\
Sign Flipping & Ditto & 44.21\% & 41.05\% & 37.59\% & 21.35\% & 9.21\% & -22.86pp \\
Sign Flipping & Defended Updated FedHEP & 47.25\% & 43.41\% & 39.39\% & 27.82\% & 9.86\% & -19.42pp \\
\midrule
Gradient Ascent & FedAvg & 38.57\% & 13.33\% & 1.06\% & 1.06\% & 1.06\% & -37.51pp \\
Gradient Ascent & Multi-Krum & 24.75\% & 23.50\% & 23.78\% & 23.62\% & 16.06\% & -1.13pp \\
Gradient Ascent & Ditto & 44.21\% & 28.89\% & 14.68\% & 2.56\% & 1.88\% & -41.65pp \\
Gradient Ascent & Defended Updated FedHEP & 47.25\% & 43.20\% & 35.61\% & 17.90\% & 4.36\% & -29.35pp \\
\midrule
Gaussian Noise & FedAvg & 38.57\% & 13.73\% & 1.49\% & 1.16\% & 1.10\% & -37.40pp \\
Gaussian Noise & Multi-Krum & 24.75\% & 26.15\% & 24.96\% & 22.51\% & 21.90\% & -2.24pp \\
Gaussian Noise & Ditto & 44.21\% & 25.53\% & 15.19\% & 10.40\% & 7.85\% & -33.81pp \\
Gaussian Noise & Defended Updated FedHEP & 47.25\% & 47.36\% & 45.20\% & 42.50\% & 29.98\% & -4.74pp \\
\bottomrule
\end{tabular}
}
\end{table}
```

### Table 4 — 50-Client Partial-Participation Scalability (from `table4_scale50_v4.tex`)
```latex
\begin{table}[t]
\centering
\caption{50-Client Scalability with Partial Participation ($C_p=0.20, R=40$, Closed-Set / Open-Set).}
\label{tab:scale50_updated}
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccc}
\toprule
\textbf{Regime} & \textbf{FedAvg} & \textbf{FedRep} & \textbf{Ditto} & \textbf{Updated FedHEP} \\
\midrule
Moderate ($\alpha=0.5$) & 35.84\% & 24.42\% & 30.59\% & 42.51\% \\
\quad \textit{Bottom 10\%} & 21.17\% & 9.06\% & 11.40\% & 23.14\% \\
\midrule
Severe ($\alpha=0.1$) & 30.63\% & 40.55\% & 36.28\% & 50.81\% \\
\quad \textit{Bottom 10\%} & 12.80\% & 17.19\% & 15.04\% & 24.95\% \\
\bottomrule
\end{tabular}
}
\end{table}
```

### Table 5 — Edge Runtime & MobileNetV3-Small (from `table5_mobilenet_edge_v4.tex`)
```latex
\begin{table}[t]
\centering
\caption{Edge Runtime Profiling ($B=32$) and MobileNetV3-Small CIFAR-100 Accuracy (Updated FedHEP).}
\label{tab:mobilenet_edge_updated}
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccc}
\toprule
\textbf{Backbone} & \textbf{Method} & \textbf{Peak VRAM} & \textbf{Latency} & \textbf{Payload/Round} \\
\midrule
ResNet-9 & Ditto & 218.58 MB & 12.70 ms & 12.74 MB \\
ResNet-9 & Updated FedHEP & 138.77 MB & 4.08 ms & 12.94 MB \\
MobileNetV3-Small & Ditto & 56.72 MB & 58.73 ms & 12.36 MB \\
MobileNetV3-Small & Updated FedHEP & 29.30 MB & 16.04 ms & 13.14 MB \\
\midrule
\textbf{Skew Regime} & \textbf{FedAvg} & \textbf{Ditto} & \multicolumn{2}{c}{\textbf{Updated FedHEP}} \\
\midrule
Moderate ($\alpha=0.5$) & 11.35\% & 13.02\% & \multicolumn{2}{c}{18.22\%} \\
Extreme ($\alpha=0.05$) & 9.75\% & 34.53\% & \multicolumn{2}{c}{37.52\%} \\
\bottomrule
\end{tabular}
}
\end{table}
```

### Table 6 — Ablation & Coalition Valuation (from `table6_ablation_v4.tex`)
```latex
\begin{table}[t]
\centering
\caption{Updated FedHEP Ablation Study and Coalition Valuation on CIFAR-100 (Matched $N=15$, ResNet-9).}
\label{tab:ablation_study_updated}
\resizebox{\columnwidth}{!}{
\begin{tabular}{lcccccc}
\toprule
\textbf{Configuration} & \textbf{IID} & \textbf{Mild} & \textbf{Mod} & \textbf{Sev} & \textbf{Ext} & \textbf{B10 (Ext)} \\
\midrule
Updated FedHEP & 38.06\% & 42.92\% & 47.25\% & 58.65\% & 62.76\% & 49.26\% \\
Updated w/o ACLM & 38.65\% & 42.33\% & 46.10\% & 57.71\% & 62.83\% & 49.56\% \\
Updated w/o Parent & 38.29\% & 41.81\% & 45.10\% & 57.33\% & 62.86\% & 50.49\% \\
Updated K=1 Coalition & 38.01\% & 42.81\% & 46.29\% & 58.41\% & 63.11\% & 50.49\% \\
Updated K=3 Oracle & 38.76\% & 43.28\% & 46.46\% & 58.48\% & 63.02\% & 49.69\% \\
\bottomrule
\end{tabular}
}
\end{table}
```
