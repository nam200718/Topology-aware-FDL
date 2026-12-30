# UROP2010 Midterm Report: Content & Structure

> **Target Document:** VinUniversity UROP2010 Midterm Report (6-page limit)  
> **Repository:** [`Topology-aware-FDL/oreh`](file:///d:/UROP/Topology-aware-FDL/oreh)  
> **Source Empirical Data:** 395 total verified runs across two phases:  
> 1. Initial Midterm Pilot Suite: 50 runs ([`oreh_eval/`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_eval))  
> 2. Post-Midterm Comprehensive Stress-Testing: 345 runs ([`postmid_temporary_report.md`](file:///d:/UROP/Topology-aware-FDL/oreh/postmid_temporary_report.md))

---

## [Metadata Header]

- **Research Project Title:** Defended FedHEP: Robust Hierarchical Personalized Federated Learning under Heterogeneous and Byzantine Environments
- **College / Program:** College of Engineering and Computer Science (CECS) / Computer Science
- **Student Role:** Defensive Mechanism Design, Implementation, and Empirical Evaluation

---

## Section I: Project Overview (20 points)

Federated Learning (FL) enables distributed clients to collaboratively train machine learning models without centralizing raw private data. However, real-world deployment faces two intertwined bottlenecks: (1) **statistical heterogeneity** (non-IID data distributions), which degrades convergence, and (2) **Byzantine vulnerability**, where malicious actors transmit poisoned gradient updates. Existing robust aggregations primarily target centralized (star) topologies. Hierarchical peer architectures, such as Federated Hierarchical Ensemble Personalization (FedHEP), offer a promising alternative by balancing localized representation learning with scalable global coordination.

This project focuses on architecting, implementing, and stress-testing a multi-tier defense layer tailored for FedHEP. My work centers on three core defensive components:
1. **Scaled Cosine Consensus Filtering (SCCF):** Multi-tier filtering applied across intra-cluster peer updates and inter-cluster global coordination.
2. **Adaptive Q1 Subspace Norm-Bounding:** Outlier suppression that bounds update magnitudes while preserving legitimate non-IID variance.
3. **Temporal Trust Tracking (TTT):** Exponential moving-average scoring to isolate persistent adversaries over communication rounds.

**Project Trajectory & Status:** In the first phase, we packaged this defensive framework into a manuscript submitted to the 24th International Conference on Autonomous Agents and Multiagent Systems (**AAMAS 2025**). Following submission, our work transitioned into a systematic empirical evaluation spanning **395 experimental runs on CIFAR-100**:
1. *Initial Midterm Exploratory Suite (50 runs):* Evaluated multi-tier defense scopes under targeted hierarchical attacks (Idea 1), conducted a preliminary ALIE attack suite across baselines (Idea 2), and piloted cluster sensitivity sweeps (Idea 3).
2. *Comprehensive Post-Midterm Stress-Testing (345 runs):* Built directly upon the exploratory findings by scaling to multi-seed sweeps ($K \in \{1\dots 15\}$), expanding majority-attacker stress tests ($q \in [0.0, 0.7]$), profiling evasion vectors (IPM, Adaptive Cosine), and benchmarking centralized robust baselines (Multi-Krum, Coordinate Median, Trimmed Mean).

**Broader Impact:** This research secures decentralized multi-agent platforms and collaborative edge networks. By challenging idealized assumptions through rigorous adversarial stress-testing, this project provides actionable architectural guidelines for resilient, topology-aware federated learning.

---

## Section II: Progress Update (50 points)

> **Overview of Research Trajectory:** Our roadmap spans two major phases: (Phase 1) Defense architecture implementation, AAMAS 2025 submission, and the Initial Midterm Exploratory Suite (Task 1: 50 runs), and (Phase 2) Comprehensive empirical stress-testing on CIFAR-100 across varying topologies, adversarial vectors, and robust baselines (Tasks 2–4: 345 runs), culminating in a data-driven defense redesign roadmap (Task 5). In total, this report synthesizes **395 verified experimental runs**.

### Task 1: Defense Implementation, AAMAS 2025 Submission, and Initial Midterm Exploratory Suite
- **Objectives & Methodology:** Implement the multi-tier defense architecture (SCCF, adaptive Q1 norm-bounding, TTT) in PyTorch, submit our findings to AAMAS 2025, and execute the **Initial Midterm Exploratory Suite (50 runs on CIFAR-100)** to probe foundational mechanics:
  1. *Idea 1 (Defense Scope Evaluation, 24 runs):* Evaluating `defense_scope` $\in \{\text{global}, \text{cluster}, \text{both}, \text{none}\}$ under targeted tier attacks (`root_only`, `parent_only`, `all`) with ALIE and Sign-Flip ($q=0.20$, seed 42).
  2. *Idea 2 (Preliminary ALIE Pilot, 16 runs):* Profiling stealthy ALIE evasion across FedAvg, Ditto, Multi-Krum, and FedHEP ($q \in [0.1, 0.4]$, seed 42).
  3. *Idea 3 (Preliminary $K$-Sweep, 10 runs):* Initial exploration of peer cluster count $K \in \{1, 2, 3, 5, 8\}$ across moderate ($\alpha=0.5$) and extreme ($\alpha=0.05$) skews.
- **Accomplishments & Deliverables:**
  - Implemented the defensive pipeline (SCCF, Q1 norm-bounding, TTT) and integrated it into the hierarchical engine ([`oreh/engine.py`](file:///d:/UROP/Topology-aware-FDL/oreh/engine.py)) and benchmark runner ([`oreh/comparison_runner.py`](file:///d:/UROP/Topology-aware-FDL/oreh/comparison_runner.py)).
  - Rewrote ~80% of the manuscript text, formalized defense algorithms into pseudocode, generated all vector figures/tables, and successfully submitted to AAMAS 2025 (Table 3 reported `[INSERT_PAPER_TABLE3_ACC]` under baseline attacks, with an ablation drop of $-8.19\text{ pp}$ when peer clustering was collapsed $K=1$).
  - Produced the foundational exploratory datasets in [`oreh_eval/`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_eval): [`cifar100_idea1_scope.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_eval/cifar100_idea1_scope.csv), [`cifar100_idea2_alie.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_eval/cifar100_idea2_alie.csv), and [`cifar100_idea3_k_clusters.csv`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_eval/cifar100_idea3_k_clusters.csv).
- **Key Exploratory Insights (Foundations for Phase 2):**
  - *Idea 1 Proved `both` Scopes are Mandatory:* Under Sign-Flip targeting all tiers, `defense_scope="both"` achieved 37.63% test accuracy, significantly outperforming `cluster`-only (20.94%) and `none` (25.57%). This established `both` as the locked standard for all subsequent studies. Under ALIE, however, accuracy remained flat (~42%) across all scopes, revealing ALIE's stealth against cosine filtering.
  - *Idea 2 Identified the $q=0.3$ Transition:* FedHEP led at $q \le 0.2$ (42.34% vs Ditto 36.96% at $q=0.2$), but collapsed to 19.08% at $q=0.3$ where Ditto overtook it (28.68%). This pilot directly motivated expanding into Study B.
  - *Idea 3 Signaled $K$-Invariance:* Clean accuracy varied by only ~1.4 pp across $K \in \{1..8\}$ for both $\alpha=0.5$ (43.63%–45.10%) and $\alpha=0.05$ (62.13%–63.27%), motivating the larger 63-run Study A.
- **Challenges & Solutions:** Vectorized pairwise cosine computations (`stacked @ stacked.T`) and refactored experiment dispatch pipelines to prevent runtime bottlenecks during multi-seed sweeps.
- **Significance & Reflection:** Established the baseline framework, proved the necessity of bi-level filtering, and uncovered the empirical phase boundaries that shaped our entire post-midterm research plan.

### Task 2: Post-Submission Topology Audit: Cluster Invariance and $K_{\text{opt}}$ Hypothesis Testing
- **Objectives & Methodology:** Audit the paper’s clustering claims across non-IID skews via: (1) **Study A (63 runs):** Clean ($q=0$) sweep across $K \in \{1, 2, 3, 5, 8, 10, 15\}$, $\alpha \in \{0.05, 0.1, 0.5\}$, 3 seeds; (2) **Clustering Sanity (2 runs):** Static (`none`) vs dynamic (`weights_only`) clustering; and (3) **Study P2 (12 runs):** Testing the hypothesis $K_{\text{opt}} \approx 20\text{–}25\%\,N$ under ALIE ($q=0.2$) for $N \in \{10, 15, 20\}$.
- **Key Findings & Outcomes:**
  - *Clean Accuracy Invariant to $K$:* Spread was $\le 1.02\text{ pp}$ across $K=1\dots 15$ for all $\alpha$ regimes, while latency scaled linearly by $+5\text{ ms/round}$ ($K=1$ at $\sim 23\text{ ms}$ vs $K=15$ at $\sim 29\text{ ms}$).
  - *Clustering Mode Parity:* Dynamic re-clustering (`weights_only` at 46.70%) yielded a negligible $+0.40\text{ pp}$ difference over static assignment (46.30%), justifying static clustering to conserve GPU quota.
  - *Refutation of $K_{\text{opt}}$ Hypothesis:* Accuracy was essentially flat across $K/N \in [13.3\%, 30.0\%]$ for fixed $N$ (e.g., $K=4$ vs $5$ at $N=20$ differed by only $0.05\text{ pp}$).
  - *Confounding Factor Identified:* Accuracy dropped from 47.19% ($N=10$) to 43.48% ($N=20$), but this was confounded by `train_subset=10000` remaining fixed, halving local client data from 1,000 to 500 samples.
- **Tension with Paper & Reflection:** The paper's $-8.19\text{ pp}$ penalty for $K=1$ was not reproduced under this benchmark. Rather than forcing data alignment, I documented this as a vital negative result, demonstrating scientific objectivity.

### Task 3: Adversarial Vulnerability Profiling: TTT Ablation and the Robust Baseline Suite
- **Objectives & Methodology:** Profile defense vulnerabilities against stealthy attacks: (1) **Study D (16 runs):** TTT ablation (ON vs OFF) under Sign-Flip and ALIE ($q \in \{0.2, 0.3\}$); (2) **Study C + P1a (90 runs):** Stress-testing FedHEP against 5 attack types (Sign-Flip, ALIE, IPM $\epsilon=0.1$, Adaptive Cosine, Delayed Onset) alongside centralized baselines: Multi-Krum ($m=3$) and Coordinate Median across 3 seeds.
- **Key Findings & Outcomes:**
  - *TTT Mechanism Failure (Negative Result):* TTT=ON averaged 36.79% vs 37.10% for TTT=OFF ($-0.31\text{ pp}$, no measurable benefit), while imposing a $+21.4\%$ defense latency overhead ($+8.03\text{ ms/round}$). Under ALIE ($q=0.3$, seed 42), attackers achieved trust scores of 1.0 while honest non-IID clients dropped to 0.5757. Because the metric inverted, static thresholding ($\tau=0.25$) failed completely.
  - *FedHEP Superiority on 4 of 5 Attacks:* At $q=0.2$, FedHEP led on 4/5 attacks (e.g., ALIE: 45.50% vs Median 30.26% and Multi-Krum 21.84%; Delayed Onset: 44.19% vs 31.84% and 26.01%).
  - *IPM Blindspot & Complementarity:* Coordinate Median outperformed FedHEP under IPM at both $q=0.2$ (35.10% vs 31.78%) and $q=0.3$ (27.03% vs 21.99%). Coordinate-wise filtering naturally attenuates orthogonal energy injections, exposing a blindspot in vector-level cosine filtering.
  - *Multi-Krum Baseline Caveat:* Multi-Krum ($m=3$) averaged only 3 of 15 clients, yielding only 23.67% clean accuracy. Our apparent $+16.85\text{–}23.66\text{ pp}$ lead over Multi-Krum at $q=0.2$ (across the 4 winning attacks) is partly an artifact of $m=3$ selection sparsity rather than purely defensive superiority.
- **Challenges & Solutions:** Resolved a hardcoded baseline dispatch bug in [`comparison_runner.py`](file:///d:/UROP/Topology-aware-FDL/oreh/comparison_runner.py) by creating a canonical router (`_STAR_METHOD_CANONICAL`) verified via pre-flight 1-round unit checks.

### Task 4: Majority-Attacker Stress Testing and Empirical Phase Transitions
- **Objectives & Methodology:** Evaluate majority Byzantine limits ($q \ge 0.5$): (1) **Study B (90 runs):** FedHEP, FedAvg, and Ditto under Sign-Flip and ALIE across $q \in [0.0, 0.7]$ (2 seeds); (2) **P1b (60 runs):** Adding Multi-Krum ($m=3$) and Trimmed Mean ($\beta=0.20$); (3) **P3 (12 runs):** Adding a third seed (seed 7) at $q \in \{0.3, 0.4\}$.
- **Key Findings & Outcomes:**
  - *Early Empirical Breakdown ($q=0.3\text{–}0.4$):* System collapse occurs well below the theoretical 0.5 limit.
  - *Ditto Overtakes FedHEP under ALIE:* While FedHEP dominates at $q \le 0.2$ (45.68% vs Ditto 40.91% at $q=0.2$), Ditto overtakes FedHEP at $q=0.3$ (35.82% vs 33.14%) and dominates at $q=0.4$ (25.72% vs 15.31%) and $q=0.5$ (25.90% vs 13.74%).
  - *Phase Transition Stability:* Seed 7 confirmed high variance for FedHEP at $q=0.3$ under ALIE (20.09%–44.35%), whereas Ditto remained stable across all 3 seeds.
  - *Working Hypothesis:* We hypothesize that FedHEP's degradation at $q \ge 0.3$ stems from corrupted cluster consensus leaking into the shared multi-head representation backbone, whereas Ditto's decoupled local optimization limits personalization collapse.
- **Challenges & Solutions:** Corrected a critical CSV formatting bug where a missing `honest_trust_score` field in centralized baseline dictionaries shifted numerical columns upon appending.

### Task 5: Data-Driven Defense Redesign Proposal (In Progress — Post-Midterm Roadmap)
- **Objectives & Proposed Innovations (Design Only):** Translate empirical diagnostic lessons into concrete architectural solutions:
  1. *Hybrid Cosine-Coordinate Defense for IPM:* Combine directional cosine filtering with coordinate-wise median clipping or spectral anomaly detection to counteract small-$\epsilon$ orthogonal perturbations.
  2. *Trust Metric Signal Redesign:* Because ALIE causes trust score inversion (attackers scoring 1.0 vs honest 0.5757), we will redesign the underlying trust metric using historical subspace projections and gradient variance consistency, rather than merely adjusting threshold $\tau$.
  3. *Backbone Isolation Mechanism:* Test per-cluster backbone updates or root-level gradient clipping to experimentally validate the shared-backbone contamination hypothesis at $q \ge 0.3$.
  4. *Baseline Re-evaluation:* Benchmark Multi-Krum with adaptive parameterization $m = n - f$ to decouple baseline robustness from selection sparsity.

---

## Section III: Self-Evaluation (30 points)

### What are your main strengths?
Throughout this project, my primary strengths have been **scientific integrity**, **systems-level debugging**, and **end-to-end research execution**:
1. **Intellectual Honesty & Critical Thinking:** Rather than selectively reporting favorable numbers, I actively audited our submitted paper and conducted unbiased stress tests. When experimental evidence contradicted initial hypotheses—namely: (1) observing that clean accuracy is invariant to cluster count $K$, contrasting with the paper's $-8.19\text{ pp}$ claim; (2) refuting the $K_{\text{opt}} \approx 20\text{–}25\%\,N$ hypothesis; (3) reporting that TTT imposed a 21.4% latency penalty with negative accuracy benefit; and (4) disclosing that Multi-Krum's performance was partly an artifact of $m=3$—I embraced these negative and null results, analyzed their root causes, and used them to formulate stronger research directions.
2. **Robust Systems Engineering:** Executing 345 deep-learning simulation runs on CIFAR-100 under strict Kaggle GPU quotas required resilient infrastructure. I engineered `OrehComparisonRunner` with atomic disk-append routines, state serialization for resume-on-timeout capabilities, and modular baseline integration (FedAvg, Ditto, Multi-Krum, Coordinate Median, Trimmed Mean).
3. **Deep Diagnostic Problem-Solving:** I caught subtle discrepancies before they compromised experimental validity, including resolving a CSV schema column shift caused by an omitted trust field, correcting a Multi-Krum parameterization mismatch ($m=1$ pure Krum corrected to true Multi-Krum $m=3$), and standardizing baseline routing.

### What are your main areas of improvement?
I have identified three key areas for growth, supported by concrete actionable strategies:
1. **Preventing Experimental Mismatches via Pre-Flight Audits:**
   - *Weakness:* Certain code adjustments—such as omitting explicit `clustering_mode='none'` parameters in early notebook cells or realizing late that Multi-Krum's $m=3$ setting severely degraded clean accuracy—were caught only after running simulations. While these did not cause crashes, resolving them consumed valuable GPU quota and required operational workarounds.
   - *Growth Strategy:* I will establish a mandatory pre-flight verification protocol, writing automated assertions that validate hyperparameter alignment, baseline parity against published standards, and schema invariance before launching overnight compute jobs.
2. **Rigorous Variable Control in Experimental Design:**
   - *Weakness:* In Study P2, when testing $K$-sensitivity across $N \in \{10, 15, 20\}$, holding `train_subset=10000` constant inadvertently halved per-client samples from 1,000 to 500, confounding topological scaling with data scarcity. Similarly, using fixed $m=3$ for Multi-Krum introduced selection sparsity.
   - *Growth Strategy:* I will incorporate formal variable-isolation checks into experimental designs, ensuring that scaling parameters isolate independent variables (e.g., maintaining constant samples per client when scaling $N$, and setting $m = n - f$).
3. **Expanding Statistical Power at Phase Boundaries:**
   - *Weakness:* Relying on 2 seeds in initial majority-stress runs proved vulnerable to high variance at the $q \in \{0.3, 0.4\}$ transition (FedHEP ranging from 20.09% to 44.35% under ALIE). Although adding seed 7 confirmed Ditto's advantage, evaluating only 3 seeds limits confidence intervals.
   - *Growth Strategy:* I will allocate compute strategically—using fewer seeds for verified invariant regimes (e.g., clean $K$-sweeps) and reserving quota to run at least 5 to 10 random seeds at critical phase transitions.

---

## Appendix: Summary Tables & Publication Figures (For Reference & Supplementary Reading)

### Visual Figures & Placement Guide (For Word Document)

> **Page-Budget Recommendation (6-Page Limit):**  
> - **Main Body (Section II):** Insert **Figure 3** (Study C Attacks vs Baselines) under Task 3 and **Figure 4** (Study B Full Majority Breakdown) under Task 4. These two figures illustrate the primary positive contribution (FedHEP leading on 4/5 attacks) and primary critical discovery (empirical breakdown at $q=0.3\text{–}0.4$).  
> - **Appendix:** Place **Figure 1** (Study A $K$-invariance), **Figure 2** (TTT ablation negative result), and **Figure 5** ($K$-sensitivity under attack) in the Appendix alongside the tables.

| Figure ID & File Link | Caption for Word Document | Target Section |
|:---|:---|:---:|
| **Figure 1:** [`postmid_a_k_cluster_multiseed_curve.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part1_summary/figures/postmid_a_k_cluster_multiseed_curve.png) | *Figure 1: Clean test accuracy (%) of FedHEP across peer cluster counts $K \in \{1 \dots 15\}$ under Dirichlet $\alpha \in \{0.05, 0.1, 0.5\}$. Accuracy varies by $\le 1.02\text{ pp}$, demonstrating empirical topological invariance.* | Appendix / Task 2 |
| **Figure 2:** [`postmid_d_ttt_ablation.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part1_summary/figures/postmid_d_ttt_ablation.png) | *Figure 2: Temporal Trust Tracking (TTT) layer ablation (TTT=ON vs TTT=OFF) under ALIE and Sign-Flip ($q \in \{0.2, 0.3\}$). TTT yields no measurable accuracy benefit ($-0.31\text{ pp}$) while adding $+21.4\%$ defense latency.* | Appendix / Task 3 |
| **Figure 3:** [`part3_study_c_with_baselines.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/figures/part3_study_c_with_baselines.png) | *Figure 3: Adversarial stress test comparing Defended FedHEP against Coordinate Median and Multi-Krum ($m=3$) across 5 attack vectors at $q=0.2$ and $q=0.3$. FedHEP leads on 4 of 5 attacks; Coordinate Median leads under IPM.* | **Main Body: Task 3** |
| **Figure 4:** [`part3_study_b_full_comparison.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/figures/part3_study_b_full_comparison.png) | *Figure 4: Complete majority-attacker breakdown curves ($q \in [0.0, 0.7]$) across 5 methods under Sign-Flip and ALIE. Consensus breaks empirically at $q=0.3\text{–}0.4$, where Ditto overtakes FedHEP under ALIE.* | **Main Body: Task 4** |
| **Figure 5:** [`part3_k_attack_sensitivity.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part3_completion_summary/figures/part3_k_attack_sensitivity.png) | *Figure 5: Evaluation of $K$-sensitivity under ALIE attack ($q=0.2$, $\alpha=0.5$) across $N \in \{10, 15, 20\}$. Accuracy is flat across $K/N \in [13.3\%, 30.0\%]$, refuting the $K_{\text{opt}} \approx 20\text{–}25\%\,N$ hypothesis under static clustering.* | Appendix / Task 2 |
| **Figure 6:** [`postmid_a_fairness_vs_k.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_part1_summary/figures/postmid_a_fairness_vs_k.png) | *Figure 6: Bottom-10% client fairness accuracy (%) across peer cluster counts $K \in \{1 \dots 15\}$ under varying non-IID skews.* | Appendix / Task 2 |
| **Figure 7:** [`idea1_scope_vs_target.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_figures/idea1_scope_vs_target.png) | *Figure 7: Exploratory Idea 1 — Defense Scope Resilience under ALIE and Sign-Flip across attack target tiers. Proves that `defense_scope="both"` is essential against multi-tier attacks.* | Appendix / Task 1 |
| **Figure 8:** [`idea2_alie_robustness_curve.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_figures/idea2_alie_robustness_curve.png) | *Figure 8: Exploratory Idea 2 — Preliminary ALIE robustness curve across FedAvg, Ditto, Multi-Krum, and FedHEP, uncovering the initial $q=0.3$ transition.* | Appendix / Task 1 |
| **Figure 9:** [`idea3_cluster_count_curve.png`](file:///d:/UROP/Topology-aware-FDL/oreh/output/oreh_figures/idea3_cluster_count_curve.png) | *Figure 9: Exploratory Idea 3 — Preliminary cluster count sensitivity across $K \in \{1..8\}$ under moderate ($\alpha=0.5$) and extreme ($\alpha=0.05$) skews.* | Appendix / Task 1 |

---

### Table A1: Verified Empirical Experiment Inventory (395 Runs Total)
| Block / Study | Scope & Configuration | Runs | Output CSV File |
|:---|:---|:---:|:---|
| **Idea 1 (Midterm Pilot)** | Defense Scope Matrix (global/cluster/both/none $\times$ root/parent/all $\times$ {alie, sign_flip}, seed 42) | 24 | `oreh_eval/cifar100_idea1_scope.csv` |
| **Idea 2 (Midterm Pilot)** | Preliminary ALIE Suite (FedAvg, Ditto, Multi-Krum, FedHEP $\times q \in [0.1, 0.4]$, seed 42) | 16 | `oreh_eval/cifar100_idea2_alie.csv` |
| **Idea 3 (Midterm Pilot)** | Preliminary $K$-Sweep ($K \in \{1, 2, 3, 5, 8\} \times \alpha \in \{0.5, 0.05\}$, seed 42) | 10 | `oreh_eval/cifar100_idea3_k_clusters.csv` |
| **Study A (Post-Midterm)** | Clean $K$-sweep ($K \in \{1\dots 15\}$, $\alpha \in \{0.05, 0.1, 0.5\}$, 3 seeds, $q=0$) | 63 | `oreh_part1_summary/eval/cifar100_postmid_k_clusters.csv` |
| **Study D (Post-Midterm)** | TTT ablation (ON vs OFF $\times$ {sign_flip, alie} $\times q \in \{0.2, 0.3\}$, 2 seeds) | 16 | `oreh_part1_summary/eval/cifar100_postmid_ttt_ablation.csv` |
| **Study C (Post-Midterm)** | FedHEP vs 5 attacks $\times q \in \{0.2, 0.3\} \times 3$ seeds | 30 | `oreh_part2_attacks_summary/eval/cifar100_postmid_attacks.csv` |
| **Study B (Post-Midterm)** | FedHEP / FedAvg / Ditto $\times$ {sign_flip, alie} $\times q \in [0.0, 0.7]$, 2 seeds | 90 | `oreh_part2_attacks_summary/eval/cifar100_postmid_majority_q.csv` |
| **Sanity (Post-Midterm)** | `clustering_mode` comparison (`none` vs `weights_only`, $q=0$, seed 42) | 2 | `oreh_sanity_weights_only_summary/eval/cifar100_sanity_weights_only.csv` |
| **P1a (Completion)** | Study C baselines (Multi-Krum + Median $\times 5$ attacks $\times q \in \{0.2, 0.3\}$, 3 seeds) | 60 | `oreh_part3_completion_summary/eval/cifar100_postmid_attacks_baselines.csv` |
| **P2 (Completion)** | $K$-sensitivity under ALIE ($q=0.2$, $N \in \{10, 15, 20\}$, varied $K$, 2 seeds) | 12 | `oreh_part3_completion_summary/eval/cifar100_postmid_k_attack.csv` |
| **P3 (Completion)** | Seed 7 phase transition (FedHEP / FedAvg / Ditto $\times q \in \{0.3, 0.4\}$) | 12 | `oreh_part3_completion_summary/eval/cifar100_postmid_majority_q_seed7.csv` |
| **P1b (Completion)** | Study B baselines (Multi-Krum + Trimmed Mean $\times q \in [0.0, 0.7]$, 2 seeds) | 60 | `oreh_part3_completion_summary/eval/cifar100_postmid_majority_q_baselines.csv` |
| **Grand Total** | **Phase 1 Pilot (50 runs) + Phase 2 Audit & Completion (345 runs)** | **395** | |

### Table A2: Study C Robust Baselines — Mean Test Accuracy (%) Across 3 Seeds
| Attack Vector | $q=0.2$ FedHEP | $q=0.2$ Multi-Krum ($m=3$) | $q=0.2$ Median | $q=0.3$ FedHEP | $q=0.3$ Multi-Krum ($m=3$) | $q=0.3$ Median |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `delayed_onset` | **44.19** | 26.01 | 31.84 | **37.61** | 22.89 | 23.82 |
| `adaptive_cosine` | **43.84** | 23.89 | 26.56 | **34.90** | 21.47 | 11.57 |
| `alie` | **45.50** | 21.84 | 30.26 | **33.53** | 7.28 | 11.66 |
| `sign_flip` | **40.96** | 24.11 | 28.68 | **29.04** | 21.53 | 19.24 |
| `ipm` ($\epsilon=0.1$) | 31.78 | 23.67 | **35.10** | 21.99 | 15.51 | **27.03** |

### Table A3: Study B Full Majority-Attacker Comparison — Mean Accuracy (%) under ALIE
*Note: $q \in \{0.3, 0.4\}$ for FedHEP, FedAvg, Ditto use 3 seeds; all other cells use 2 seeds.*
| $q$ | Defended FedHEP | FEDAVG | DITTO | MULTIKRUM ($m=3$) | TRIMMED_MEAN ($\beta=0.20$) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.0** | **46.89** | 37.73 | 43.92 | 23.67 | 37.62 |
| **0.1** | **46.41** | 37.32 | 43.03 | 27.85 | 36.85 |
| **0.2** | **45.68** | 35.17 | 40.91 | 23.60 | 33.49 |
| **0.3** | 33.14 | 25.54 | **35.82** | 9.87 | 20.29 |
| **0.4** | 15.31 | 13.24 | **25.72** | 0.92 | 5.52 |
| **0.5** | 13.74 | 7.82 | **25.90** | 0.97 | 4.75 |
| **0.6** | 4.66 | 0.71 | **21.47** | 1.00 | 0.98 |
| **0.7** | 2.19 | 0.99 | **17.61** | 1.00 | 1.12 |

### Table A4: Study P2 $K$-Sensitivity under ALIE ($q=0.2$, $\alpha=0.5$, 2 seeds)
| $N$ | $K$ | $K/N$ (%) | Mean Acc (%) | Seed 42 / Seed 123 | Source |
|:---:|:---:|:---:|:---:|:---:|:---|
| 10 | 2 | 20.0 | 47.19 | 45.27 / 49.10 | Study P2 |
| 10 | 3 | 30.0 | 46.97 | 45.00 / 48.93 | Study P2 |
| 15 | 2 | 13.3 | 46.22 | 44.56 / 47.87 | Study P2 |
| 15 | 3 | 20.0 | 45.68 | 44.18 / 47.17 | Study B legacy (2 seeds) |
| 15 | 4 | 26.7 | 45.35 | 43.97 / 46.72 | Study P2 |
| 20 | 4 | 20.0 | 43.48 | 42.29 / 44.67 | Study P2 |
| 20 | 5 | 25.0 | 43.53 | 42.45 / 44.60 | Study P2 |
