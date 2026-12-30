# AttNN · Implementation plan for the MNIST pilot (`oreh/attnn/`)

Written: 2026-12-17. Planned by an Opus agent at high effort; Claude checked it before it was handed to the coder. This plan comes from reading the code only; nothing has been run.

## Facts from the code that shape the design

**Attack semantics in the existing code** (`src/core/updater.py::_apply_byzantine_attack`, L185-210):

- `sign_flip` = `ref - 1.5*delta`.
- `gradient_ascent` = `ref - 5.0*delta`. This is a rescaled sign flip, not real gradient ascent.
- `random_noise` = `ref + 2.0*randn`.
- `label_flip` maps `y -> 9 - y` (`_flip_labels`, L321).

**Import convention.** `fedhep_plus` is imported as a top-level package, with `oreh/` added to `sys.path`. That way `oreh/__init__.py` never runs; it would pull in the legacy chain `oreh.engine` → `src.core.unified_defended_engine`. `attnn` follows the same convention. **Never write `import oreh.attnn`.**

## 0. What is reused

| What | From | Notes |
|---|---|---|
| `craft(payload, H, n_total, n_attackers, ipm_eps=0.5)`, `alie`, `ipm`, `minmax`, `minsum` | `oreh/fedhep_plus/attacks.py` | `H` must be float32 `[n_h, D]` on the device. Returns a single `[D]` vector. |
| `SimpleCNN(in_channels=1, num_classes=10)` | `src/core/model.py` | No BatchNorm, D = 80,202 (conv1 416, conv2 12,832, fc1 65,664, fc2 1,290). |
| Label-flip rule `9 - y`; sign-flip factor 1.5 | `src/core/updater.py` | Same semantics as the existing code. |
| `probabilities(F)` (optional formula baseline) | `oreh/fedhep_plus/detector.py` | |
| Subprocess shards, deadline, restore-from-input | `oreh/build_fedhep_plus_notebook.py` LAUNCH cell; `oreh/fedhep_plus/runner.py` | Moved into `attnn/launch.py`. |

## 1. File layout (`oreh/attnn/`)

Every CLI module starts with the `sys.path` bootstrap from `fedhep_plus/runner.py`: `OREH = Path(__file__).resolve().parents[1]; ROOT = OREH.parent`, and both go on `sys.path`. Run modules as `python -m attnn.<mod>` with `cwd = ROOT/oreh` or `PYTHONPATH = ROOT + os.pathsep + ROOT/oreh`. Do not use Python 3.12-only syntax.

### `__init__.py`
Docstring only.

### `config.py` (the single source of truth)
- `ATTACKS = ("honest","alie","ipm","minmax","minsum","sign_flip","random_noise","label_flip","gradient_ascent")`, with `ATTACK_ID` derived from it.
- `COLLUDING = ("alie","ipm","minmax","minsum")`.
- `PARTITIONS = {"iid": None, "dir0.5": 0.5, "dir0.1": 0.1}`.
- `n_attackers(q, n)`:
  - returns 0 if `q == 0`;
  - otherwise `k = int(math.floor(q*n + 0.5 + 1e-9))`, then `max(1, min(k, n-2))`.
  - Always store both `k` and `q_eff = k/n`.
- `GenConfig` fields:
  - Rounds and local training: `rounds=20`, `samples_per_client=(1000,1500)`, `local_epochs=1`, `batch=32`, `lr=0.05`, `momentum=0.0`.
  - Gradient ascent: `ga_mode="train"|"scaled"`, `ga_ce_cap=20.0`, `grad_clip=10.0`.
  - Noise and jitter: `noise_mode="matched"|"src"`, `noise_scale=(0.5,2.0)`, `jitter_rho=(0.05,0.5)` (log-uniform).
  - Attack settings: `ipm_eps=0.5`.
  - Client counts and attack rates: `n_train=(10,20)`, `n_test=(10,15,20)`, `q_train=(0,.1,.2,.3,.4)`, `q_stress=(0.5,)`, `virtual_per_aq=2`.
  - Seeds: train `0-5`, val `100,101`, test `200,201,202`.
  - Also the plain-run spec for each split, `eval_test_size=2000`, `collapse_acc=0.2`, `collapse_patience=2`.
- `TrainConfig` fields:
  - Model: `d=32`, `heads=4`, `ffn=64`, `layers=2`, `dropout=0.1`.
  - Batching: `batch_rounds=64`, `steps_per_epoch=500`, `max_epochs=40`, `patience=6`.
  - Optimiser: `lr=1e-3`, `wd=1e-4`, `warmup=200`, `clip=1.0`.
  - Loss and data mix: `lambda_type=0.5`, `plain_mix=0.3`, `seed=0`.
- `EvalConfig` fields: `fprs=(0.01,0.05)`, `ece_bins=15`, `belief_fpr=0.05`.
- Profiles `smoke()`, `pilot()`, `full()`, plus `to_json()` and `from_json()`.
- `stable_seed(*parts)` = `zlib.crc32(json.dumps(parts).encode())`. Never use `hash()`.

### `data.py`
- `load_mnist(root, device, download=True)`: read `.data` and `.targets` directly, normalise with `(x/255 - 0.1307)/0.3081`, and keep everything on the device.
- `partition(labels, n, alpha, size_range, rng)`:
  - each client draws a size `m_i ~ U{1000..1500}` and class proportions `p_i ~ Dir(alpha·1)` (uniform proportions if `alpha=None`);
  - samples are drawn from per-class pools without replacement;
  - if a class runs out, its leftover demand is spread over the other classes according to `p_i`;
  - assert every client has at least `batch` samples.

### `fl.py`
- `make_model()` returns `SimpleCNN(1,10)`.
- `layer_slices(model)` gives `(name, start, end)` for each module prefix, following `parameters_to_vector` order (parameters only, not `state_dict`).
- `get_flat(model)` and `set_flat(model, w)`.
- `local_update(model, w, X, y, *, mode in {honest,label_flip,gradient_ascent}, cfg, rng)` returns a delta:
  - 1 epoch;
  - shuffle with `rng.permutation`;
  - `drop_last = m > batch`;
  - a fresh SGD optimiser on every call.
  - `label_flip`: `y = 9 - y`.
  - `gradient_ascent`: `loss = -(CE(reduction="none").clamp(max=ga_ce_cap)).mean()`, plus `clip_grad_norm_(grad_clip)`.
- `evaluate(model, w, Xte, yte, bs=2000)`.

### `attacks.py`
- `jitter(v, H, k, rho, gen)` = `v + rho * H.std(0, unbiased=False) * randn(k, D)`.
- `malicious_rows(attack, *, HON, LF, GA, att_idx, n, rho, noise_scale, cfg, gen) -> [k, D]`, by attack type:
  - **colluding:** `craft(a, HON[honest_idx], n, k, ipm_eps)`, then `jitter`;
  - **`sign_flip`:** `-1.5*HON[att]`;
  - **`label_flip`:** `LF[att]`;
  - **`gradient_ascent`:** `GA[att]`, or `-5*HON[att]` when `ga_mode` is `"scaled"`;
  - **`random_noise`:** in `"matched"` mode, `noise_scale * median_norm(H) / sqrt(D) * randn`; in `"src"` mode, `2.0*randn`.
- `submitted_stack(HON, mal_rows, att_idx)` returns a clone with the attacker rows overwritten.

### `features.py`
- `FEATURE_NAMES` (16 names) and `FEATURE_VERSION = 1`.
- `round_features(U[n,D], layers, g_prev) -> [n,16]`.
- `median0` is the true median: the mean of the two middle values when n is even. **Do not** use `torch.median`, which returns the lower median.

### `generate.py` (CLI)
- `build_jobs(cfg)`.
- `run_oracle(job, cfg, device)`.
- `run_plain(job, cfg, device)`.
- `code_version()` hashes only `data/fl/attacks/features/generate/config.py` and `fedhep_plus/attacks.py`, with CRLF normalised to LF.
- `shard_path` produces `{kind}__{split}__n{n}__{part}__s{seed}[__{attack}__q{q}]__{hash10}.npz`.
- Writes are atomic.
- CLI: `--config --jobs --out --device --shard i/k --deadline`.

### `dataset.py`
- `load_rounds(dirs, splits)` returns `Rounds`, holding:
  - `X[M,Nmax,F]`;
  - `pad[M,Nmax]` (True = pad);
  - `y[M,Nmax]`;
  - `typ[M,Nmax]` (−100 at pad positions);
  - `meta` DataFrame;
  - `episodes`.
- `sampler_weights(meta, plain_mix)`, `pi_from_weights`, and `Standardizer` (clamped to ±8).

### `model.py`
- `AttNN(n_features=16, d=32, heads=4, ffn=64, layers=2, dropout=0.1, n_types=9)`; `forward(x, pad)` returns `(z[B,N], type_logits[B,N,9])`.
- `DeepSet` with the same interface; `build_model` and `count_params`.

### Other modules
- `train.py` (CLI): writes `ckpt_{model}.pt`, containing `state_dict`, the standardiser, `pi_train`, `FEATURE_NAMES`, `ATTACKS`, the config, the training history and the best val metrics.
- `baselines.py` (CLI): `fit_best_feature`, `fit_logreg`, `bae_z = -beta*cos_med`, and optionally `formula_p`.
- `belief.py`:
  - `accumulate(z, pi_train)`: `l_t = l_{t-1} + z_t - logit(clip(pi))`;
  - `rounds_to_detect(l, tau)`;
  - `calibrate_tau`.
- `metrics.py`: `auroc` (returns NaN when only one class is present), `tpr_at_fpr`, `threshold_at_fpr`, `ece`, `confusion`.
- `evaluate.py` (CLI) and `plots.py` (matplotlib, Agg backend).
- `launch.py`: `launch_shards` and `restore_from_inputs`.
- `selfcheck.py`: fast CPU checks.

## 2. Features (F = 16, all on the flattened update)

**Notation**
- `U[n,D]` is the stack of submitted deltas, attackers included.
- `m = median0(U)`, taken per coordinate.
- `r_i = ||u_i||`, and `r~ = median0(r)`.
- `eps = 1e-12`.
- `cos(a,b) = a·b / max(||a||·||b||, eps)`.
- `robust_z(x, floor) = clip((x - med(x)) / max(1.4826·MAD(x), floor), ±10)`.

| # | name | formula | why |
|---|---|---|---|
| 0 | `cos_med` | cos(u_i, m) | sign_flip, ipm, ga, noise; also the BAE baseline |
| 1 | `cos_med_rz` | robust_z(f0, 0.02) | removes the round's overall level (non-IID, round index) |
| 2 | `cos_prev` | cos(u_i, g_prev); 0 if t=0 | a second centre that the attackers cannot move |
| 3 | `log_norm_ratio` | clip(log(r_i/r~), ±10) | scaling, ga, noise |
| 4 | `norm_rz` | robust_z(r, 0.05·r~ + eps) | |
| 5 | `dist_med` | clip(‖u_i − m‖/r~, 0, 50) | |
| 6 | `frac_pos` | mean(u_i > 0) | sign statistics (SignGuard; ALIE) |
| 7 | `frac_pos_c` | f6 − median0(f6) | |
| 8 | `frac_zero` | mean(u_i == 0) | noise has no exact zeros |
| 9 | `sign_agree` | mean over m_k ≠ 0 of 1[sign u_ik = sign m_k]; 0.5 if no such k | |
| 10 | `max_cos_other` | max over j≠i of cos(u_i, u_j); 0 if n<2 | colluders |
| 11 | `mean_cos_other` | mean over j≠i of cos(u_i, u_j); 0 if n<2 | |
| 12 | `layer_cos_mean` | mean over l of cos(u_i^l, m^l) | per-layer view (AAA) |
| 13 | `layer_cos_min` | min over l of cos(u_i^l, m^l) | |
| 14 | `layer_lognorm_maxdev` | max over l of abs(clip(log(‖u_i^l‖/median_j‖u_j^l‖), ±10)) | |
| 15 | `head_cos` | cos(u_i^last, m^last) | label_flip shows up in the classifier layer |

**Edge cases**
- Zero-norm updates: clamp with eps. Cosines then become 0 and log ratios are clipped at −10.
- MAD = 0: use the floor value.
- The pairwise cosine matrix gets `-inf` on its diagonal before taking the max.
- Assert that `U` is finite.
- Turn TF32 off and store everything as float32.
- Features are fixed by `FEATURE_VERSION`. Changing a feature means regenerating the data.

## 3. Data generation

### Oracle trajectory (one per (split, n, partition, seed))

Seeds come from `stable_seed`:
- partition: `("part", n, partition, seed)`;
- model init: `("init", n, seed)`;
- attacker sets: `("att", n, seed, attack, q, v)`. The partition is deliberately left out, so the attacker set does not depend on it.

Steps:

1. Load MNIST once and cache it. Partition the data, and record client sizes and label histograms in the metadata.
2. Draw the virtual runs in advance:
   - one per (8 attacks × q in `q_train\{0}`), repeated `virtual_per_aq` times;
   - one run with q=0;
   - in the test split only, the `q_stress` runs as well.

   This gives V = 65 for train/val and 81 for test. Each virtual run stores:
   - `k = n_attackers(q, n)`;
   - `att_idx` (fixed for the whole run);
   - `rho ~ logU`;
   - `noise_scale ~ U`;
   - its own `torch.Generator(device)`.
3. For each round t:
   1. For every client i, starting from the same `w_t`: `HON[i]`, `LF[i]`, and `GA[i]` (`GA` is skipped when `ga_mode == "scaled"`). Each gets its own rng, seeded with `("sgd", traj, t, i, mode)`.
   2. For every virtual run v:
      - build `U = submitted_stack(...)`;
      - `features[v,t] = round_features(U, layers, g_prev)`;
      - store the `is_mal` and `type` labels.

      Colluding attackers use `H` = the honest rows of *that* virtual run.
   3. Oracle update: `g` = the sample-weighted mean of **all n** `HON` rows (the clean trajectory). Then `w_{t+1} = w_t + g`, `g_prev = g`, and `acc[t+1]` is evaluated on 2,000 test images.
4. Save:
   - `features[V,R,n,F]` f32, `is_mal[V,R,n]` u1, `type[V,R,n]` i1;
   - `attack_id[V]`, `q[V]`, `k[V]`, `att_mask[V,n]`, `rho[V]`, `noise_scale[V]`;
   - `acc[R+1]`, `R_eff[V]`;
   - `meta` as a JSON string.

### Plain FedAvg run (one per (split, n, partition, seed, attack, q); no q=0)

Each round:
- Honest clients train normally.
- Attackers depend on the attack:
  - `label_flip` / `gradient_ascent`: train with the corresponding mode;
  - `sign_flip`: train honestly, then multiply by −1.5;
  - colluding attacks: crafted from the honest clients' `H`, then jittered;
  - `random_noise`: no training.
- Features are computed from `U`. Then `w_{t+1} = w_t +` the sample-weighted mean of all n rows of `U`, and `g_prev` is set to that update.

Truncation:
- if the weights become non-finite, stop and drop that round;
- if `acc < collapse_acc` for `collapse_patience` consecutive rounds, stop but keep those rounds.

### Sizes for the full profile

| split | oracle | virtual rounds | plain |
|---|---|---|---|
| train | n{10,20} × 3 part × 6 seeds = 36 | 46,800 rounds | 96 runs |
| val | 12 | 15,600 | 48 |
| test | n{10,15,20} × 3 × 3 = 27 | 43,740 | 144 |

The plain-run share is set by the sampling weight `plain_mix = 0.3`, not by its row count. Total disk use is under 200 MB.

**Compute estimate (T4, unmeasured):** about 1.3 h on T4×2 for the full profile, and about 45 min for the pilot. If generation turns out slow, `torch.func.vmap` over clients is an option, but only after measuring.

## 4. Model, training, baselines, evaluation

### AttNN

Layers, in order:
1. `LayerNorm(F)`;
2. `Linear(F,32)`;
3. `TransformerEncoder(TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)`;
4. `LayerNorm(32)`;
5. two heads: `head_bin` (1 output) and `head_type` (9 outputs).

There is **no positional encoding**. `src_key_padding_mask = pad` uses True = pad. Total parameters ≈ 18.3k.

### DeepSet

`phi` MLP (F→32→32), then a masked mean, then `rho` MLP over `[h_i, pooled]` (64→32), then the same two heads.

### Training

**Sampler**
- P(plain) = 0.3.
- Within each kind, q is uniform over {0, .1, .2, .3, .4}.
- When q > 0, the attack is uniform over the 8 types.
- Batches of 64 rounds, each padded to the batch's largest n.
- `pi_train` is the sampler-weighted fraction of malicious tokens.

**Loss and optimiser**
- `L = masked_mean(BCEWithLogits) + 0.5·CE(type, weight=w_c ∝ 1/freq, clip [0.1,10], ignore_index=-100)`.
- **No `pos_weight`.**
- AdamW (lr 1e-3, weight decay 1e-4), 200 warmup steps, gradient clipping at 1.0.

**Schedule**
- Epochs of 500 steps, at most 40 epochs.
- Early stopping on val AUROC, patience 6.
- Keep the best weights as a `.clone()` copy, and write checkpoints atomically.

### Baselines (fit on train, selected and calibrated on val)

1. Best single feature, with a sign.
2. Logistic regression, choosing C from {0.01, 0.1, 1, 10} on val, trained on up to 300k sampled tokens.
3. BAE closed form: `z = -beta·cos_med`, accumulated without a prevalence term.
4. DeepSet ablation.
5. (optional) the formula from `fedhep_plus.detector`.

### Evaluation (`eval/`)

**Score table**
- `scores.csv.gz`: one row per (method, episode, t, client).

**Discrimination metrics**
- Pooled AUROC, and the mean of per-round AUROC.
- TPR at FPR 1% and 5%, computed two ways: (a) inside each group, and (b) with a single threshold set on val honest clients.
- Grouped by: attack, q, partition, n, kind, and rho-bin.
- n=15 and q=0.5 are reported in their own rows.

**Error and calibration tables**
- `fpr_q0.csv`.
- `type_confusion_attnn.csv`.
- `calibration.csv` (ECE, plus reliability data).
- `feature_auroc.csv`: AUROC of each single feature, by attack × q.

**Belief**
- τ per method is set so that at most 5% of val honest clients exceed it at the final round.
- Report the belief curves, rounds-to-detect (detected by round 5, 10 and R), and the honest false-alarm rate by round.

**Plots**
- ROC curve per attack.
- AUROC heatmap (attack × q).
- TPR@1% bar chart.
- Belief curves.
- Type confusion matrix.
- AttNN vs DeepSet vs LR.
- FPR at q=0.
- Accuracy curves for the oracle and plain runs.

## 5. Notebook `oreh/attnn_mnist_pilot.ipynb` (no `%%writefile`; commit with `git add -f`)

1. Markdown: purpose and stages.
2. Config:
   - `STAGE = "smoke"|"pilot"|"full"`;
   - `REPO_URL`, `REPO_REF`, `MNIST_DIR`, `TIME_BUDGET_H = 11`;
   - `RUN_GEN/RUN_TRAIN/RUN_EVAL`;
   - `MODELS = ["attnn","deepset"]`.
3. Bootstrap:
   - find the checkout, or clone it;
   - `WORK = /kaggle/working/attnn_pilot`;
   - add `ROOT` and `ROOT/oreh` to `sys.path` and `PYTHONPATH`.
4. Setup: write `cfg.json`, pick devices, set the deadline. Run `selfcheck` when `STAGE` is smoke.
5. Generate: restore from inputs, then `build_jobs` → `jobs.json` → `launch_shards("attnn.generate")`.
6. Train: `attnn` and `deepset` in parallel on 2 GPUs, then `baselines`.
7. Evaluate: tables and PNGs shown inline.
8. Zip.

**SMOKE profile (CPU, a few minutes)**
- n_train {4,6}, n_test {5}, R = 3, samples (128,192).
- Partitions {iid, dir0.1}; all 8 attacks; q {0, 0.25, 0.5}; `virtual_per_aq = 1`.
- One seed per split. Plain runs: alie and label_flip × q 0.25.
- Training: 2 epochs × 20 steps, batch 8.

## 6. What the reviewer should check

1. **Transformer mask.** `src_key_padding_mask` must be bool with True = pad, `batch_first=True`, `enable_nested_tensor=False`, and no round may be fully padded. Selfcheck should test permutation equivariance and that padding does not change the outputs.
2. **Masked loss.** Divide by the number of real tokens. Type labels at pad positions are −100, and padded features are 0 *after* standardising.
3. **Attacker count.** Compute it with `floor(q·n + 0.5)`, never `round()`. Cap it at n−2, and use at least 1 when q > 0. Store `k` and `q_eff`.
4. **Leakage.**
   - Split by trajectory.
   - Seed ranges must not overlap between splits.
   - The standardiser and LR are fit on train only.
   - Thresholds, τ, C and early stopping come from val.
   - n=15 and q=0.5 appear only in test.
5. **`pi_train`.** Use the sampler-weighted value, set no `pos_weight`, and run belief on the logit, not on sigmoid.
6. **Atomic writes.** `np.savez` silently appends `.npz`. Write to `*.tmp` through a file handle, then `os.replace`, and clean up stale `.tmp` files at startup.
7. **Seeds.** No `hash()`. CUDA `randn` needs `torch.Generator(device=dev)`. Use one rng per (traj, t, client, mode).
8. **Medians.** Use `median0` throughout. (`fedhep_plus.attacks` uses the lower median; keep that consistent.)
9. **Device and dtype.** float32 everywhere, TF32 off, labels stored as int8.
10. **Flattening.** Use `parameters_to_vector`, not `state_dict`.
11. **Gradient ascent.** Requires the CE cap and grad clipping. Plain runs must check `isfinite`.
12. **Oracle mean.** The mean is over *all n* honest updates, not honest minus the attackers.
13. **Jitter.** Applied only to colluding attacks, drawn per attacker, with `rho` logged.
14. **Early stopping.** Copy the best `state_dict` with `.clone()`.
15. **`torch.load`.** Store plain types, or load with `weights_only=False`.
16. **AUROC on one-class groups.** Return NaN, do not raise.
17. **Paths and subprocesses.** Use `pathlib`, `as_posix()` in metadata, `os.pathsep`, `[sys.executable,"-u","-m",...]`, and no DataLoader workers.
18. **Imports.** Never `import oreh.attnn`. MNIST is downloaded to `WORK/data`, because `/kaggle/input` is read-only.
19. **Plain-run truncation.** Variable `R_eff` must not be read past the end in belief or rounds-to-detect.
20. **Class order.** Import `ATTACKS` from `config.py` everywhere.

## Default choices made (can be changed)

- `random_noise` defaults to `"matched"`, because `src`'s σ = 2.0 is so large that the norm alone catches it. `"src"` stays available as a knob.
- `gradient_ascent` is real ascent with a CE cap, not `−5×delta`, which would be almost the same as sign_flip.
- The plain-run share is a 0.3 sampling weight, not 30% of the rows.
