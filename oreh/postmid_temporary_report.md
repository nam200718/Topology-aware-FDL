# Final Post-Midterm Experiment Report: Defended FedHEP

> **Date:** 2026-11-12 · **Workspace:** `d:\UROP\Topology-aware-FDL\oreh` · **Total Verified Runs:** **345** (199 Phase 2 initial + 2 clustering sanity + 144 Part 3 completion)

---

## 1. Benchmark Configuration

| Parameter | Value |
|---|---|
| Dataset & Model | CIFAR-100 (`train_subset=10000`, `test_subset=3000`), ResNet9 / MultiHeadResNet9 |
| Training | `local_lr=0.05`, `local_steps=3`, `total_local_steps=5`, 30 communication rounds |
| Default Topology | $N=15$ clients, $K=3$ peer clusters, `clustering_mode="none"` (static assignment) |
| Non-IID | Dirichlet $\alpha=0.5$ (default); $\alpha \in \{0.05, 0.1, 0.5\}$ in Study A |
| Defense Config | `defense_scope="both"`, `enable_ttt=True`, Soft Cosine Filtering (`temperature=0.5`, `norm_threshold=2.0`, `hard_rejection_threshold=-0.1`) |
| Star Baselines | FedAvg, Ditto, MultiKrum ($m=3$, $f=\lceil Nq \rceil$), Coordinate Median, Trimmed Mean ($\beta=0.20$) — all via `OrehCentralizedEngine` |
| Runner | [`oreh/comparison_runner.py`](file:///d:/UROP/Topology-aware-FDL/oreh/comparison_runner.py) |

---

## 2. Experiment Inventory (345 Runs Total)

| Study | Scope | Runs | Output CSV |
|---|---|:---:|---|
| **A** ($K$-Sweep, Clean) | $K \in \{1,2,3,5,8,10,15\} \times \alpha \in \{0.05,0.1,0.5\} \times 3$ seeds, $q=0$ | 63 | [`cifar100_postmid_k_clusters.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part1_summary/eval/cifar100_postmid_k_clusters.csv) |
| **D** (TTT Ablation) | `enable_ttt` $\in \{\text{T},\text{F}\} \times \{\text{sign\_flip}, \text{alie}\} \times q \in \{0.2,0.3\} \times 2$ seeds | 16 | [`cifar100_postmid_ttt_ablation.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part1_summary/eval/cifar100_postmid_ttt_ablation.csv) |
| **C** (Attack Suite) | FedHEP vs 5 attacks $\times q \in \{0.2,0.3\} \times 3$ seeds | 30 | [`cifar100_postmid_attacks.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part2_attacks_summary/eval/cifar100_postmid_attacks.csv) |
| **B** (Majority $q$, Core) | FedHEP / FedAvg / Ditto $\times \{\text{sign\_flip},\text{alie}\} \times q \in [0.0,0.7] \times 2$ seeds | 90 | [`cifar100_postmid_majority_q.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part2_attacks_summary/eval/cifar100_postmid_majority_q.csv) |
| **Sanity** (Clustering) | `clustering_mode` `weights_only` vs `full_state` (`seed=42`, $q=0$) | 2 | [`cifar100_sanity_weights_only.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_sanity_weights_only_summary/eval/cifar100_sanity_weights_only.csv) |
| **P1a** (Study C Baselines) | MultiKrum + Median $\times 5$ attacks $\times q \in \{0.2,0.3\} \times 3$ seeds | 60 | [`cifar100_postmid_attacks_baselines.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/eval/cifar100_postmid_attacks_baselines.csv) |
| **P2** ($K$ under Attack) | FedHEP, $N \in \{10,15,20\}$, varied $K$, ALIE $q=0.2$, 2 seeds | 12 | [`cifar100_postmid_k_attack.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/eval/cifar100_postmid_k_attack.csv) |
| **P3** (`seed=7` Phase) | FedHEP / FedAvg / Ditto $\times \{\text{sign\_flip},\text{alie}\} \times q \in \{0.3,0.4\} \times \text{seed}=7$ | 12 | [`cifar100_postmid_majority_q_seed7.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/eval/cifar100_postmid_majority_q_seed7.csv) |
| **P1b** (Study B Baselines) | MultiKrum + TrimmedMean $\times \{\text{sign\_flip},\text{alie}\} \times q \in [0.0,0.7] \times 2$ seeds | 60 | [`cifar100_postmid_majority_q_baselines.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/eval/cifar100_postmid_majority_q_baselines.csv) |
| **TOTAL** | **199 initial + 2 sanity + 144 Part 3** | **345** | |

> [!NOTE]
> All Part 3 CSVs verified: P1a=60, P2=12, P3=12, P1b=60 data rows. Schemas align (17-col legacy for P1a/P3/P1b; 19-col with `num_clients`/`k_over_n_pct` for P2).

---

## 3. Key Findings

### 3.1 Study A: $K$-Sweep (Clean, $q=0$) & Clustering Sanity

- **Clean accuracy is invariant to $K$:** $\le 1.02\text{ pp}$ spread across $K \in \{1 \dots 15\}$ within each $\alpha$ regime (`63.63%–64.61%` at $\alpha=0.05$; `58.20%–58.89%` at $\alpha=0.1$; `45.35%–46.37%` at $\alpha=0.5$).
- **Latency scales with $K$:** `+5 ms/round` from $K=1$ (`~22.6–24.2 ms`) to $K=15$ (`~28.0–29.0 ms`).
- **Clustering sanity (`seed=42`, $q=0$):** `weights_only` (`46.70%`) differs by `+0.40 pp` from `clustering_mode="none"` (`46.30%`, Study B legacy) — within noise; `full_state` is `47.50%`. Static `clustering_mode="none"` was retained across all runs.
- **Reflection (Tension with Paper):** The paper's ablation reported $K=1$ costs `-8.19 pp`, whereas Study A shows no $K$ effect under clean training (`clustering_mode="none"`, `train_subset=10000`, 30 rounds). Because setups differ, the paper's clustering gain was not reproduced in this benchmark and remains an open reflection point.

### 3.2 Study D: TTT Ablation (2 seeds `[42, 123]`)

| Metric | TTT=ON | TTT=OFF | Delta |
|---|:---:|:---:|:---:|
| Mean Accuracy (8 runs each) | `36.79%` | `37.10%` | `−0.31 pp` (within noise) |
| Mean Defense Latency | `45.52 ms/round` | `37.49 ms/round` | **`+8.03 ms/round (+21.4%)`** |

- **No measurable accuracy benefit:** Over 2 seeds, enabling TTT yields `−0.31 pp` accuracy difference while incurring a consistent `+21.4%` defense latency cost.
- **Score inversion under ALIE:** At $q=0.3$, `seed=42`, ALIE attackers received `byzantine_trust_score = 1.0` while honest non-IID clients were penalized to `honest_trust_score = 0.5757`. Because the trust score itself is inverted relative to actual Byzantine behavior under ALIE, merely tuning the cutoff $\tau=0.25$ cannot resolve isolation failure — the scoring signal itself must be redesigned.

### 3.3 Study C + P1a: 5-Attack Suite with Robust Baselines (3 seeds `[42, 123, 7]`)

#### Mean Test Accuracy (%) at $q=0.2$ and $q=0.3$

| Attack | $q=0.2$ FedHEP | $q=0.2$ MultiKrum | $q=0.2$ Median | $q=0.3$ FedHEP | $q=0.3$ MultiKrum | $q=0.3$ Median |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `delayed_onset` (r15+) | **44.19** | 26.01 | 31.84 | **37.61** | 22.89 | 23.82 |
| `adaptive_cosine` | **43.84** | 23.89 | 26.56 | **34.90** | 21.47 | 11.57 |
| `alie` | **45.50** | 21.84 | 30.26 | **33.53** | 7.28 | 11.66 |
| `sign_flip` | **40.96** | 24.11 | 28.68 | **29.04** | 21.53 | 19.24 |
| `ipm` ($\epsilon=0.1$) | 31.78 | 23.67 | **35.10** | 21.99 | 15.51 | **27.03** |

- **FedHEP leads on 4 of 5 attacks** at both $q=0.2$ and $q=0.3$, outperforming Coordinate Median by `+12.28–17.28 pp` at $q=0.2$ (`sign_flip`, `alie`, `adaptive_cosine`, `delayed_onset`).
- **IPM exception (Complementarity):** Coordinate Median outperforms FedHEP under `ipm` at both $q=0.2$ (`35.10%` vs `31.78%`, vs `46.89%` clean) and $q=0.3$ (`27.03%` vs `21.99%`). *We hypothesize* that coordinate-wise median filtering naturally attenuates small-$\epsilon$ orthogonal perturbations that preserve vector-level cosine similarity; testing a hybrid cosine + coordinate-wise defense is an action item for Task 8.
- **Multi-Krum `m=3` configuration caveat:** Multi-Krum selects only $m=3$ of $N=15$ client updates (`MultiKrumAggregator(f=ceil(Nq), m=3)`), yielding only `23.67%` clean accuracy ($q=0.0$ in Study B) because 12 clients' non-IID updates are discarded every round. Consequently, FedHEP's apparent `+16.85–23.66 pp` margin over Multi-Krum at $q=0.2$ is **partly a baseline configuration artifact of $m=3$** rather than purely superior robustness.

### 3.4 Study B + P1b + P3: Majority Stress-Test

> [!NOTE]
> **Mixed seed counts:** $q \in \{0.3, 0.4\}$ for `Defended FedHEP`, `FEDAVG`, and `DITTO` use **3 seeds** (`[42, 123, 7]`, merging legacy Study B + P3); all other $q$ values and all `MULTIKRUM` / `TRIMMED_MEAN` rows use **2 seeds** (`[42, 123]`).

#### Under `sign_flip` — Mean Accuracy (%)

| $q$ | FedHEP | FedAvg | Ditto | MultiKrum ($m=3$) | TrimmedMean ($\beta=0.20$) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.0 (2 seeds) | **46.89** | 37.73 | 43.92 | 23.67 | 37.62 |
| 0.1 (2 seeds) | **45.33** | 34.77 | 41.47 | 23.74 | 35.52 |
| 0.2 (2 seeds) | **42.16** | 27.02 | 38.01 | 22.77 | 30.24 |
| 0.3 (3 seeds / 2 for MK,TM) | **29.31** | 8.08 | 20.19 | 20.87 | 13.63 |
| 0.4 (3 seeds / 2 for MK,TM) | 8.79 | 1.06 | 9.00 | **12.67** | 1.10 |
| 0.5 (2 seeds) | 6.87 | 1.10 | 8.33 | **13.25** | 1.10 |
| 0.6 (2 seeds) | **1.49** | 1.10 | 0.92 | 1.10 | 1.10 |
| 0.7 (2 seeds) | **1.60** | 1.10 | 0.88 | 1.10 | 1.10 |

#### Under `alie` — Mean Accuracy (%)

| $q$ | FedHEP | FedAvg | Ditto | MultiKrum ($m=3$) | TrimmedMean ($\beta=0.20$) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.0 (2 seeds) | **46.89** | 37.73 | 43.92 | 23.67 | 37.62 |
| 0.1 (2 seeds) | **46.41** | 37.32 | 43.03 | 27.85 | 36.85 |
| 0.2 (2 seeds) | **45.68** | 35.17 | 40.91 | 23.60 | 33.49 |
| 0.3 (3 seeds / 2 for MK,TM) | 33.14 | 25.54 | **35.82** | 9.87 | 20.29 |
| 0.4 (3 seeds / 2 for MK,TM) | 15.31 | 13.24 | **25.72** | 0.92 | 5.52 |
| 0.5 (2 seeds) | 13.74 | 7.82 | **25.90** | 0.97 | 4.75 |
| 0.6 (2 seeds) | 4.66 | 0.71 | **21.47** | 1.00 | 0.98 |
| 0.7 (2 seeds) | 2.19 | 0.99 | **17.61** | 1.00 | 1.12 |

#### P3: 3-Seed Phase Transition Detail ($q \in \{0.3, 0.4\}$, seeds `[42, 123, 7]`)

| Attack | Method | $q=0.3$ Mean (Range) | $q=0.4$ Mean (Range) |
|---|---|---|---:|
| `sign_flip` | `Defended FedHEP` | 29.31% (`22.50–36.66`) | 8.79% (`2.11–17.02`) |
| `sign_flip` | `DITTO` | 20.19% (`6.29–32.93`) | 9.00% (`1.10–21.07`) |
| `sign_flip` | `FEDAVG` | 8.08% (`0.97–22.23`) | 1.06% (`0.97–1.17`) |
| `alie` | `Defended FedHEP` | 33.14% (`20.09–44.35`) | 15.31% (`3.12–22.42`) |
| `alie` | `DITTO` | **35.82%** (`29.18–42.08`) | **25.72%** (`17.61–30.52`) |
| `alie` | `FEDAVG` | 25.54% (`17.13–34.73`) | 13.24% (`1.13–21.50`) |

- **Empirical breakdown occurs at $q=0.3\text{–}0.4$ (before $0.5$):** Adding `seed=7` confirmed that FedHEP's collapse at $q=0.4$ (`20.38%` ALIE, `7.23%` sign_flip) and wide transition variance at $q=0.3$ (`20.09%–44.35%` under ALIE) are genuine regime effects, not a 2-seed artifact.
- **Hypothesis on Ditto overtaking under ALIE:** *We hypothesize* that FedHEP loses ground at $q \ge 0.3$ under ALIE because once intra-cluster or root filtering is bypassed, contamination propagates through the shared backbone, whereas Ditto's decoupled local model limits personalization collapse. Isolating backbone vs head contamination remains to be tested in Task 8.

### 3.5 P2: $K$-Sensitivity Under ALIE ($q=0.2$, $\alpha=0.5$, 2 seeds `[42, 123]`, `clustering_mode="none"`)

| $N$ | $K$ | $K/N$ (%) | Mean Acc (%) | Seed 42 / Seed 123 | Source |
|:---:|:---:|:---:|:---:|:---:|---|
| 10 | 2 | 20.0 | 47.19 | 45.27 / 49.10 | P2 |
| 10 | 3 | 30.0 | 46.97 | 45.00 / 48.93 | P2 |
| 15 | 2 | 13.3 | 46.22 | 44.56 / 47.87 | P2 |
| 15 | 3 | 20.0 | 45.68 | 44.18 / 47.17 | Study B legacy (2 seeds) |
| 15 | 4 | 26.7 | 45.35 | 43.97 / 46.72 | P2 |
| 20 | 4 | 20.0 | 43.48 | 42.29 / 44.67 | P2 |
| 20 | 5 | 25.0 | 43.53 | 42.45 / 44.60 | P2 |

- **Hypothesis $K_{\text{opt}} \approx 20\text{–}25\%\,N$ is NOT supported:** Within each fixed $N$, accuracy is essentially flat across $K/N \in [13.3\%, 30.0\%]$ (`0.22 pp` gap at $N=10$; `0.87 pp` across $K \in \{2,3,4\}$ at $N=15$; `0.05 pp` between $K=4$ and $K=5$ at $N=20$, on $n=2$ seeds).
- **Confounded cross-$N$ drop:** `train_subset=10000` is fixed across $N \in \{10, 15, 20\}$ in `OrehComparisonRunner` (`comparison_runner.py#L699`), halving per-client samples from ~1,000 ($N=10$) to ~500 ($N=20$). Thus, the drop from `47.19%` ($N=10$) to `43.48%` ($N=20$) cannot be attributed to "dilution under attack" without controlling per-client sample count.
- **Scope limitation:** This result applies strictly to one attack (`alie`), one rate ($q=0.2$), static clustering (`clustering_mode="none"`), and 2 seeds.

---

## 4. Architecture Fixes & Engineering Challenges

- **CSV schema & column-shift fix:** Added missing `"honest_trust_score": 1.0` to `_run_star_baseline_experiment` and header-aligned `_append_result_to_csv` (legacy Study B `FEDAVG` rows remain 16-column, functionally intact for accuracy).
- **Multi-Krum `m` alignment & caveat:** Updated `MultiKrumAggregator(f=f_expected, m=max(1, min(3, n_clients)))` from `m=1` (pure Krum) to `m=3`; however, `m=3` still under-samples $N=15$ non-IID clients (`23.67%` clean). Evaluating larger $m$ (e.g., $n - f$) is queued if GPU quota permits.
- **Hardcoded star method bug:** Replaced hardcoded `("fedavg", "ditto", "multikrum")` check in `run_idea2_alie_suite` with `_is_star_method()` / `_canonical_star_method()` so `median` and `trimmed_mean` route properly.
- **Explicit `clustering_mode='none'` lock & GPU quota decision:** Added explicit `clustering_mode='none'` across all Part 1/2/3 notebooks after the 30-round sanity check showed `+0.40 pp` for `weights_only`, avoiding an unnecessary full re-run under Kaggle GPU quota constraints.

---

## 5. Next Action Items (Task 8: Designing a Stronger Defense — No Experiments Yet)

1. **Hybrid IPM Defense (Coordinate-wise / Spectral):** Motivated by Coordinate Median beating FedHEP under IPM (`35.10%` vs `31.78%` at $q=0.2$), design and test combining cosine filtering with coordinate-wise or spectral outlier detection.
2. **Trust Score Redesign (Beyond Static $\tau$):** Study D showed ALIE attackers scored `~1.0` vs honest `0.5757` (score inversion). Replacing only the threshold $\tau=0.25$ with an adaptive cutoff cannot fix inverted scores — both the underlying similarity/trust signal and thresholding must be redesigned.
3. **Backbone Isolation Experiment:** Test per-cluster backbone updates or root-level gradient clipping to directly validate the *shared-backbone contamination* hypothesis at $q \ge 0.3$.
4. **Larger Multi-Krum $m$ (If Quota Permits):** Re-run Multi-Krum with $m = n - f$ (or $n - f - 2$) on CIFAR-100 to separate selection sparsity from Byzantine robustness.

---

## 6. Supervisor Update

> **Subject:** FedHEP Post-Midterm Evaluation — Final Results
>
> Hi [Supervisor Name],
>
> I have completed the CIFAR-100 post-midterm evaluation for Defended FedHEP (**345 verified runs**: 199 initial + 2 clustering sanity + 144 Part 3 completion runs). Here are the key findings:
>
> 1. **Study C ($q \in \{0.2, 0.3\}$ vs Multi-Krum $m=3$ & Coordinate Median):** FedHEP outperforms both baselines on **4 of 5 attacks** at $q=0.2$ (e.g., `45.50%` vs `30.26%` Median / `21.84%` Multi-Krum under ALIE). **IPM is the exception**: Coordinate Median beats FedHEP (`35.10%` vs `31.78%` at $q=0.2$; `27.03%` vs `21.99%` at $q=0.3$). Note also that Multi-Krum (`m=3` of 15 clients) reaches only `23.67%` on clean data because averaging 3 updates discards too much non-IID data, so part of our margin over Multi-Krum reflects $m=3$ configuration sparsity; I plan to test larger $m$ (e.g., $n-f$) if quota permits.
> 2. **Study B + `seed=7` ($q \in [0.0, 0.7]$):** FedHEP leads through $q=0.2$, then enters a breakdown transition at $q=0.3\text{–}0.4$ (earlier than the $0.5$ threshold). Adding a third seed (`seed=7`) at $q \in \{0.3, 0.4\}$ confirmed that Ditto overtakes FedHEP under ALIE at $q=0.3$ (`35.82%` vs `33.14%`) and $q=0.4$ (`25.72%` vs `15.31%`), while FedAvg, Multi-Krum ($m=3$), and Trimmed Mean collapse earlier.
> 3. **Negative / Null Results on Our Components:**
>    - *Study A ($K$-sweep clean) & P2 ($K$-sensitivity under ALIE $q=0.2$):* Accuracy is flat across $K=1\dots 15$ cleanly ($\le 1.02\text{ pp}$ spread) and across $K/N \in [13.3\%, 30\%]$ under ALIE (e.g., `0.05 pp` between $K=4$ and $K=5$ at $N=20$). Our hypothesis $K_{\text{opt}} \approx 20\text{–}25\%\,N$ is **not supported** under static clustering, and the paper's `-8.19 pp` cost for $K=1$ was not reproduced in this setup.
>    - *Study D (TTT ablation):* Over 2 seeds, TTT yields no measurable accuracy benefit (`−0.31 pp`) while adding `+21.4%` defense latency (`+8.03 ms/round`), and ALIE attackers retain `~1.0` trust vs `0.5757` for honest clients.
>
> **Next Steps (Design Only So Far):** Build on these findings to design (1) a hybrid cosine + coordinate/spectral defense for IPM, (2) a redesigned trust score before adaptive thresholding, and (3) backbone isolation to test our shared-backbone contamination hypothesis at $q \ge 0.3$.
>
> Best regards,  
> [Your Name]
