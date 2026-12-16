# Grandparent tier and non-IID accuracy: multi-level hierarchical / clustered / personalized FL

**Access labels.** [FULL] = the paper's text/tables were read (PDF text or HTML). [PART] = full text opened, only the method/results sections cited here were read. [ABS] = abstract, poster page or search excerpt only. The title and first author of 17 key papers were checked with `verify_reference` (Crossref/arXiv) and all came back "verified"; exceptions are marked. "Level" counts global and private tiers as levels, so FedHEP today has 3 levels (Root, Parent, Local), and adding a Grandparent makes 4.

## 1. Which papers use 3+ levels of model/knowledge hierarchy?

### Takeaway
Several do. FeMAM (CIFAR-100, ResNet-9, 50 clients, up to 5 levels) is by far the closest to the question. Most others, including HiLoRA, PerMFL, GroupPerFL and Lyu et al., stop at global + one cluster tier + client, which is what FedHEP already has.

### Cited Findings

**True 4+ level models (two or more intermediate tiers)**

- **FeMAM**: S. Chen, G. Long, T. Zhou, J. Ma, J. Jiang, C. Zhang, "Personalized Additive Modeling for Multi-level Federated Learning" (v1 title begins "Multi-Level Additive Modeling for"), arXiv 2405.16472, v1 2024, v2 June 2026 [FULL]
  - *What a level owns:* Level 1 is one global model (FedAvg); Levels 2-4 are K=5 cluster models each (K-means); Level 5 is one private model per client. The prediction is the sum of the outputs of the models on the client's path. In the experiments each is a separate model. **But the paper explicitly proposes the single-backbone variant:** different levels "can train only lightweight task-specific heads while sharing a common feature extractor". It says it does "not rely on this design here" and gives no results for it. — [arXiv PDF v2, Table 2, Secs. 3-5](https://arxiv.org/pdf/2405.16472)
  - *How built:* levels are learned sequentially, boosting-style. Earlier levels are frozen and each new level fits the residual. Clusters at each level are formed independently, so they are **not required to be nested**: it is an additive multi-level model, not a strict tree. A client accepts a level only if it lowers its validation error. — [arXiv PDF v2, Secs. 3.5-3.6](https://arxiv.org/pdf/2405.16472)
  - *Setup:* 50 clients, ResNet-9, CIFAR-100 and Tiny ImageNet, up to 700 rounds (400 for Level 1, about 50 per later level), 4 runs. — [arXiv PDF v2](https://arxiv.org/pdf/2405.16472)
  - *Headline, CIFAR-100 accuracy (%):*

    | Partition | FeMAM | Best two-level additive/clustered (FedCAM) | Ditto | FedAvg+ | Best baseline |
    |---|---|---|---|---|---|
    | Cluster-wise (30,5) | 53.72 ± 0.29 | 53.29 ± 0.69 | 45.16 | 46.67 | 53.29 (FedCAM) |
    | Client-wise Dirichlet 0.1 | 61.96 ± 0.48 | 37.47 ± 0.18 | 56.06 | 53.57 | 60.10 (PM-MoE) |
    | Multi-level [3,6,11] | 61.86 ± 0.32 | 51.53 ± 0.24 | 51.73 | 49.73 | 59.44 (PM-MoE) |

    — [arXiv PDF v2, Table 1](https://arxiv.org/pdf/2405.16472)
- **DemLearn**: M. N. H. Nguyen, S. R. Pandey, T. N. Dang, E.-N. Huh, N. H. Tran, W. Saad, C. S. Hong, "Self-organizing Democratized Learning: Towards Large-scale Distributed Learning Systems", arXiv 2007.03278 (2020); IEEE TNNLS per [PubMed listing](https://pubmed.ncbi.nlm.nih.gov/35536803/) [PART]
  - Every group at every level owns a generalized model, pulled toward both its members and its upper group by proximal terms. The tree comes from agglomerative clustering (average linkage) on client parameters and is rebuilt periodically. Only the top K levels are kept, because many low-level models for tiny groups are "inefficient". Experiments use K = 4 generalized levels, 50 clients, MNIST, Fashion-MNIST, FE-MNIST and CIFAR-10. — [arXiv PDF v2](https://arxiv.org/pdf/2007.03278v2)
  - On CIFAR-10 it accepts a slight loss in client-own-distribution accuracy and global accuracy in exchange for better accuracy on all clients' collective data (79.09% own-data, 57% collective). **So the extra levels bought generalization, not personalized accuracy.** — [arXiv PDF v2, Sec. IV-B](https://arxiv.org/pdf/2007.03278v2)
- **SOFA-FL**: Y. Ni, X. Wang, H. Zhang, "SOFA-FL: Self-Organizing Hierarchical Federated Learning with Adaptive Clustered Data Sharing", arXiv 2512.08267 (2025, preprint) [PART]
  - Each higher node is the aggregate of its children; the tree is built by threshold-based multi-merge clustering, then reshaped by grafting, pruning, merging and splitting; regularization toward the parent, plus raw-data sharing. Evidence is weak: MNIST only, 20 clients, Dirichlet 1, no depth ablation; it shares data, which changes the privacy model. — [arXiv HTML](https://arxiv.org/html/2512.08267)
- **FedTreeLoRA**: J. Bian, L. Wang, L. Zhang, J. Xu, arXiv 2603.13282 (2026); listed as an [ICML 2026 poster](https://icml.cc/virtual/2026/poster/62499) [FULL main text, plus the Appendix C tables cited]
  - Different meaning of "tree": one agglomerative merge tree over clients, and **each network layer is aggregated at a different cut of it** (shallow layers shared by all, deep layers by smaller groups). Number of clusters per layer is chosen by Silhouette and must not decrease with depth. A client uses one adapter per layer, mixed with an average of outside clients by a learned scalar. — [arXiv HTML](https://arxiv.org/html/2603.13282)
  - 20 clients, RoBERTa-Large, GLUE, Dirichlet 0.5: 92.36% vs 91.19% for flat clustering (FedLEASE). LLaMA-2-7B, 8 clients: ROUGE-1 63.19 vs 61.71. — [arXiv HTML, Tables 1-2](https://arxiv.org/html/2603.13282)

**Three-level models (global + one group tier + client), equal in depth to today's FedHEP**

- **HiLoRA**: Z. Peng, N. Zou, J. Zeng, G. Li, K. Chen, B. Li, T. Wang, arXiv 2603.02785 (2026), [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/38943) [FULL]
  - Root, cluster and leaf LoRA adapters summed on a frozen pretrained ViT-Base. Trained in order root, cluster, leaf, freezing each, with penalties that push lower tiers to be orthogonal to upper ones. Clusters: spectral clustering on LoRA subspaces, K from the eigengap. 100 clients (CIFAR-100), 90 (DomainNet). — [arXiv PDF](https://arxiv.org/pdf/2603.02785)
  - CIFAR-100 superclass-Dirichlet mean accuracy: root 0.663, + cluster 0.889, + leaf 0.934. DomainNet: 0.815, 0.864, 0.877. Best baselines 0.912 and 0.860. — [arXiv PDF, Table 3](https://arxiv.org/pdf/2603.02785)
- **GroupPerFL**: Z. Liu, Y. Hui, F. Peng, "Group Personalized Federated Learning", arXiv 2210.01863 (2022) [PART]
  - Global training, then group fine-tuning, then local fine-tuning, with known groups; read as a Bayesian hierarchy. Versus global + personal only, perplexity falls 2-12% on all five wiki topics and by about 5-20% on most of seven video categories, with no gain on two (podcast 110.6 vs 110.4; football 207.2 vs 207.5). — [arXiv PDF, Tables 3 and 6](https://arxiv.org/pdf/2210.01863)
  - The authors say group knowledge is "particularly helpful" when clients have little data, and less so on wiki, where each client has more. — [arXiv PDF](https://arxiv.org/pdf/2210.01863)
- **PerMFL**: S. Banerjee, A. Dadras, A. Yurtsever, M. Bhuyan, "Personalized Multi-tier Federated Learning", arXiv 2407.14251 (2024) [PART]
  - Global, team and device models tied by squared-distance penalties; teams are given, not learned. 350 devices on CIFAR-100 but with a linear model only: 66.95%; the two-level AL2GD was higher, per the authors' text. The personalized model hardly changed between worst-case and average-case team formation for CNNs. — [arXiv PDF, Tables 2-3, App. D.8](https://arxiv.org/pdf/2407.14251v1)
- **Lyu, Hanzely, Kolar**: "Personalized Federated Learning with Multiple Known Clusters", arXiv 2204.13619 (2022) [PART]: global, cluster and client weights tied by regularization; mainly theory (Section 3). — [arXiv PDF](https://arxiv.org/pdf/2204.13619)
- **MuPFL**: R. Zhang, Y. Chen, C. Wu, F. Wang, B. Li, "Multi-level Personalized Federated Learning on Heterogeneous and Long-Tailed Data", arXiv 2405.06413; IEEE TMC 2024 [PART]: here "multi-level" means three *modules* (local dropout, cluster-wise aggregation, global-knowledge classifier tuning), not a deeper tree. CIFAR-100 with 19 clients, Dirichlet 0.5, imbalance 10: 48.97% full vs 38.33-43.56% with one module. Adaptive cluster count beat every fixed count from 2 to 6 (40.55 vs 38.84-40.26 at imbalance 100). — [arXiv PDF, Tables 5-6](https://arxiv.org/pdf/2405.06413)
- **CFLHKD**: S. Ahmad, M. Kanatbekova, I. Brandić, A. Aral, "Clustered Federated Learning with Hierarchical Knowledge Distillation", arXiv 2512.10443 (2025) [PART]: edge cluster models plus a cloud model, linked by distillation. CIFAR-10, 100 clients: 82.3% vs IFCA 80.5%; without bi-level aggregation 77.8%. *The text and tables disagree in several places, so treat numbers as weak.* — [arXiv HTML](https://arxiv.org/html/2512.10443v1)
- **Fed-BAC**: S. Bashir, T. Dagiuklas, M. Iqbal, arXiv 2605.11815 (2026, preprint) [PART]: cloud/edge/client network, but only **two** additive models (global + cluster). CIFAR-10, 100 clients, Dirichlet 0.5: 73.71% vs HierFAVG 57.53% and double-width HierFAVG 65.02%. This directly shows that the gain comes from owning cluster parameters, not from a tree of averaging or from size alone. — [arXiv HTML](https://arxiv.org/html/2605.11815)
- **FedCAM / CAM**: J. Ma, T. Zhou, G. Long, J. Jiang, C. Zhang, "Structured Federated Learning through Clustered Additive Modeling", NeurIPS 2023 [ABS; not run through verify_reference]: global + cluster outputs summed, each fitting the other's residual. The parent idea of FeMAM. — [NeurIPS page](https://neurips.cc/virtual/2023/poster/72950)

### Inferences
- The pattern across positive results is *sum of outputs, upper levels frozen, next level fits the residual* (FeMAM, HiLoRA, CAM). FedHEP instead gives each head its own full cross-entropy and takes a weighted average. Under that scheme a new head mostly re-learns what Root and Parent already know.
- No paper above combines shared backbone + small per-tier heads + ≤20 clients + ≥4 tiers. FeMAM's gain also includes extra full models (about 4.7 stored per client on heterogeneous data), capacity that a head does not add.

### Gaps
- Two papers on personalized multi-level FL were found by title only: PerMl-Fed ([doi:10.1007/s10586-024-04289-7](https://doi.org/10.1007/s10586-024-04289-7), page not readable) and PFL-LLMGR ([doi:10.1109/tce.2026.3749446](https://doi.org/10.1109/tce.2026.3749446), not opened). Their tiers are unknown.
- FedMLP ([arXiv 2312.09881](https://arxiv.org/abs/2312.09881)) [ABS] uses "multi-level prototypes", but the levels are class/semantic, not client tiers. No client-tier prototype tree was found.

## 2. Ablation evidence on depth and clients per node

### Takeaway
The only clean depth sweep found (FeMAM) shows large gains from levels 1 to 2, small ones from 2 to 5, and almost nothing after. The *second* intermediate tier, which is what a Grandparent is, is worth roughly one point in the favourable case and is rejected by clients when the data have only one cluster level. The nearest evidence at 10-20 clients (FedTreeLoRA, language tasks) also shows about +1 point of a client tree over flat clustering, rising as data per client shrink.

### Cited Findings
- **Depth sweep** (Tiny ImageNet, client-wise Dirichlet 0.1, first level FedAvg, last level local): accuracy rises with L and "gains diminish beyond L = 5". Read by eye from the plot, so approximate: L=1 ≈ 25, L=2 ≈ 55, L=3 ≈ 58, L=4 ≈ 59, L=5 ≈ 60.5, L=10 ≈ 62. No numeric table is given. — [arXiv PDF v2, Fig. 6](https://arxiv.org/pdf/2405.16472)
- **Level removal** (v1 only; CIFAR-100, multi-level [3,6,11]). Full five levels 61.86. — [ar5iv v1, Table 2](https://ar5iv.labs.arxiv.org/html/2405.16472)

  | Kept | Accuracy | Change printed |
  |---|---|---|
  | Global + 3 cluster levels + personal | 61.86 | 0 |
  | Global + **1** cluster level + personal (≈ FedHEP today) | 60.04 | −0.82 |
  | Global + personal | 59.59 | −2.27 |
  | Global + 3 cluster levels | 59.76 | −2.10 |
  | 3 cluster levels + personal | 49.99 | −11.87 |

  **Error in the source:** 61.86 − 60.04 = 1.82, not 0.82, so one of the two printed numbers is a typo. Going from one to three cluster levels was therefore worth 0.8 or 1.8 points, on data *built* to have three cluster levels.
- **When the extra level is rejected:** on data with one true cluster level, 34 of 50 clients keep only 2 models (mean 2.4). Under IID, 26 of 50 keep only the global model (mean 1.8). Under client-wise Dirichlet 0.1 and multi-level data the mean is 4.7 of 5. — [arXiv PDF v2, Fig. 5, Table 4](https://arxiv.org/pdf/2405.16472)
- **Cluster count per level hardly matters** in FeMAM (CIFAR-100, Dirichlet 0.1, 50 clients): (2,2,2) 62.24; (5,5,5) 61.96; (8,8,8) 62.34; (10,10,10) 61.84; (25,25,25) 62.85; (5,10,15) 61.81; (15,10,5) 61.87. Coarse-to-fine order gave no advantage over fine-to-coarse. — [arXiv PDF v2, Table 3](https://arxiv.org/pdf/2405.16472)
- **Same tree depth for every layer is worse:** FedTreeLoRA, 20 clients: 1 cluster everywhere 87.20, 4 clusters 91.45, 8 clusters 90.74, adaptive per layer 92.36. Eight clusters (2.5 clients each) is already worse than four (5 each). Clustering each layer independently instead of cutting one tree: 89.47. — [arXiv HTML, Tables 4-5](https://arxiv.org/html/2603.13282)
- **Effect of client count, tree vs flat clustering** (FedTreeLoRA minus FedLEASE, GLUE, total data fixed so more clients means less data each): 10 clients 92.10 vs 91.11 (+0.99); 20 clients 92.36 vs 91.19 (+1.17); 40 clients 90.96 vs 89.24 (+1.72). With 16 clients in four clean task groups: 87.80 vs 86.27 (+1.53). With milder skew (Dirichlet 1): 91.33 vs 90.57 (+0.76). The two methods differ in more than tree vs flat, so this is not a pure depth ablation. — [arXiv PDF, Tables 1, 9-11, 13](https://arxiv.org/pdf/2603.13282)
- **Small clusters are avoided by design:** DemLearn drops the lower tree levels because their groups are small. It also reports that the number of levels K showed no clear effect, "likely due to the small-scale simulation" (50 clients). — [arXiv PDF v2, Secs. III-A, IV-C](https://arxiv.org/pdf/2007.03278v2)
- **HiLoRA does not test** leaving out only the middle tier or varying K; its Table 3 is a cumulative training progression. — [arXiv PDF](https://arxiv.org/pdf/2603.02785)

**Project evidence (local files, not literature)**
- The paper's ablation reports that removing the Parent head costs 5.15 points under extreme skew, and K=1 costs 8.19; it warns that full (N=15) and ablation (N=10) rows use different client counts, so gaps are "indicative". Default K is 3. — `D:\UROP\Topology-aware-FDL\paper\sections\experiments.tex`
- The existing grandparent pilot (20 clients, 4 parents, 30 rounds, α=0.5) uses the averaging-only Grandparent: `plain_body` sums through 2 grandparents with count weights. Clean open accuracy, seeds 42/123/7: grandparent 37.63/35.80/35.83; FedHEP 37.93/36.13/36.13, mean difference −0.31. — `D:\UROP\Topology-aware-FDL\oreh\output\results_grandparent\defense_study_runs\part2\` (`study_server.py`, `job_*.json`)
- In that pilot, parents are a **random permutation of clients** (`study_worker.py`, line 162), not similarity clusters.

### Inferences
- Since those two clean arms are algebraically the same method, the ≈0.3-point gap is not an effect of depth; it most likely reflects floating-point order and GPU nondeterminism. **Treat about 0.3 points as the pilot's noise floor**: any claimed gain must clearly exceed it.
- That pilot cannot answer the accuracy question: its Grandparent owns nothing, and random parents have no super-cluster structure to find.
- With 15 clients and K=3, a Grandparent can only be "two parents + one alone", nearly a copy of the Root or of a Parent. It is only meaningful with about 4-6 parents, which at 15-20 clients leaves 3-5 clients per parent. This tension is the main practical obstacle.
- FeMAM's insensitivity to K and to coarse/fine order suggests part of its gain is a boosting/ensemble effect rather than discovery of a real hierarchy. A control with random super-clusters is therefore essential.

### Gaps
- No paper was found that sweeps depth against clients per node. None was found that tests depth at ≤20 clients for image label skew; FedTreeLoRA is language-only with pretrained models.
- FeMAM v2 dropped the v1 level-removal table, so the typo could not be resolved.

## 3. Theory for intermediate levels

### Takeaway
Theory supports an intermediate level under two conditions: groups really differ at that scale, and each node has enough data. It reduces variance by pooling and adds bias when groups are wrong. With only two grandparents, the benefit is expected to be small unless super-cluster differences dominate.

### Cited Findings
- **Bias-variance:** Y. Mansour, M. Mohri, J. Ro, A. T. Suresh, "Three Approaches for Personalization with Applications to Federated Learning", arXiv 2002.10619 (2020) [PART]. With p clients, q clusters and m samples, the clustering bound lies between the global (q=1) and local (q=p) cases. More clusters worsen generalization but shrink the mismatch term. Average samples *per cluster* (m/q) should exceed the model's pseudo-dimension, and average samples per user (m/p) should exceed log q. — [arXiv PDF, Theorem 1, Corollary 2](https://arxiv.org/pdf/2002.10619)
- **Partial pooling:** Lyu et al. use cluster centres ~ N(global, σ²), clients ~ N(cluster centre, σ_j²). The regularized three-level estimator is the best linear unbiased one in its class and never worse in expected error than one shared model or purely local models. Assumes known clusters, known variances and linear models. They also show shrinkage estimators that beat it. On real donor data their model was only comparable to a single global model on average (cross-entropy 0.215 vs 0.211 as labelled in their Table 2). — [arXiv PDF, Sec. 5, Table 2](https://arxiv.org/pdf/2204.13619)
- **Trees in multi-task learning:** Y. Li, S. Oymak, "Provable Pathways: Learning Multiple Tasks over Multiple Paths", arXiv 2303.04338 (2023) [PART]. For one shared layer plus cluster-specific layers, the cluster part costs a factor √K. Two-layer sharing beats shallow alternatives most when there are many clusters relative to shared dimension (Kr ≫ R) and many tasks per cluster. Assumes task diversity; transfer guarantees need correct pathways. Experiments use two layers only. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2303.04338)
- **HiLoRA's bound** has error terms shrinking as 1/√(samples at root) and 1/√(samples in cluster), plus client-to-global and client-to-cluster mismatch. It is qualitative and says nothing about optimal depth. — [arXiv PDF, Theorem 1](https://arxiv.org/pdf/2603.02785)

### Inferences
- **Toy calculation by this researcher (not from any paper).** Gaussian model with client mean = global + grandparent + parent + client effects. Exact error of the best estimator *with* the grandparent level versus the best one *without* it, variances known, 5 clients per parent, 20 clients:

  | Share of variance at grandparent / parent / client | 4 parents, 2 grandparents | 8 parents, 2 grandparents |
  |---|---|---|
  | 0 / 0.5 / 0.5 | 0% | 0% |
  | 0.25 / 0.25 / 0.5 | 0.4-1.6% | 1.2-2.8% |
  | 0.5 / 0.1 / 0.4 | 1.9-6.7% | 5.4-11.1% |
  | 0.8 / 0.1 / 0.1 | 6-17% | 14-30% |

  (Ranges cover noise variance 0.3 to 10; the 8-parent column has 2-3 clients per parent.) These are error reductions in an idealized linear model, **not accuracy points**. They are upper bounds, because real clusters and variances must be estimated. Reading: the extra level pays only when the grandparent scale carries a large share of heterogeneity, and more so when parents are small.
- **Standard Dirichlet skew has no built-in super-clusters.** Clients are drawn independently, so similarities between parents are accidental. Expected gain there is close to zero. Structured skew (for example CIFAR-100's 20 superclasses, as in HiLoRA's SC-Dir) is where a Grandparent has a fair chance.
- FedHEP's shared backbone already pools everyone's data, so a Grandparent head can only improve the last linear layer (512 × 100 ≈ 51k weights). Its best chance is for classes that are rare in a parent but well covered by a sibling parent.

### Gaps
- No theorem was found that gives an optimal number of levels for FL, or a proven benefit of a second intermediate level.
- Guidance on estimating group variance from very few groups appeared only in search excerpts (a penalized-likelihood paper at core.ac.uk returned 403), so no source is cited for "two grandparents are too few to estimate their variance". It remains an inference.

## 4. Edge-fog-cloud hierarchical FL: communication or accuracy?

### Takeaway
Communication, time and convergence speed. These systems train one global model; more averaging tiers add no personal knowledge and cannot be cited as evidence that a Grandparent raises personalized accuracy.

### Cited Findings
- **HierFAVG**: L. Liu, J. Zhang, S. H. Song, K. B. Letaief, "Client-Edge-Cloud Hierarchical Federated Learning", arXiv 1905.06641 (2019) [PART]. Claims shorter training time and lower device energy than cloud-only FL. When edges are mutually IID, less frequent cloud averaging costs little; when edges are non-IID it slows training. — [arXiv PDF, Sec. IV](https://arxiv.org/pdf/1905.06641)
- **Hierarchical SGD, any number of levels**: J. Wang, S. Wang, R.-R. Chen, M. Ji, "Demystifying Why Local Aggregation Helps", AAAI 2022, [doi:10.1609/aaai.v36i8.20832](https://doi.org/10.1609/aaai.v36i8.20832) [PART]. The convergence bound is "sandwiched" between flat local SGD that averages every I steps and flat local SGD that averages every G steps (G > I). So a hierarchy can beat *infrequent* flat averaging but not *frequent* flat averaging. Reaching 50% on CIFAR-10 took 160.3 s vs 673.5 s because of cheaper communication. — [arXiv PDF v3, Secs. 4-6, Table 2](https://arxiv.org/pdf/2010.12998v3)
- **MTGC**: W. Fang, D.-J. Han, E. Chen, S. Wang, C. G. Brinton, "Hierarchical Federated Learning with Multi-Timescale Gradient Correction", arXiv 2409.18448 (2024) [PART]. Hierarchical FedAvg loses accuracy as heterogeneity grows. Adding **state** per tier (client-group and group-global correction terms) fixes the drift. Group correction matters more as the number of groups grows, client correction as clients per group grow. 100 clients, 10 groups, includes CIFAR-100 with ResNet-18. — [arXiv PDF v3](https://arxiv.org/pdf/2409.18448)
- **ICLR 2026**: Z. Zhou, Y. Li, X. Lyu, "Unified Analyses for Hierarchical Federated Learning: Topology Selection under Data Heterogeneity" [ABS; PDF blocked; not run through verify_reference]: "Inter-group heterogeneity dominates convergence dynamics across all topologies". — [ICLR page](https://iclr.cc/virtual/2026/poster/10007380)
- **PHE-FL**: S. Lee et al., "Personalizing Federated Learning for Hierarchical Edge Networks with Non-IID Data", arXiv 2504.08872 (2025) [PART]: mixing edge and cloud models helps when edges have a dominant label (CIFAR-10 47.22 vs 39.23 cloud-only, imbalanced test) and hurts slightly when edges are balanced (31.79 vs 32.99). No variance reported. — [arXiv HTML](https://arxiv.org/html/2504.08872v1)

### Inferences
- The exact-identity fact in the brief holds when all tiers aggregate every round with sample weights. It breaks if tiers aggregate at different frequencies, use non-linear/robust rules or unequal weights, or keep state. But the sandwich result shows different frequencies only trade accuracy for communication. Accuracy gains need per-node parameters or state.
- For robustness the identity also breaks (for example, medians of medians); that is a separate question from accuracy.

### Gaps
- No edge-cloud paper was found that isolates number of tiers while holding the local averaging frequency fixed and measures personalized accuracy.

## 5. Cheap designs for one backbone with several heads, smallest experiment, kill rule

### Takeaway
Try a **zero-initialized residual Grandparent correction, trained after Root and Parent are frozen, accepted per client only if it helps on validation data**. Before training anything, run an offline check on saved Parent heads. If correct super-clusters do not beat random ones, stop.

### Cited Findings (the design elements that have published support)
- Fit residuals of frozen upper levels; accept a level only if validation error drops. — [FeMAM, Secs. 3.5-3.6](https://arxiv.org/pdf/2405.16472)
- Penalize overlap between tiers: 92.8 to 94.1 on CIFAR-100 and 86.0 to 87.7 on DomainNet when the orthogonality term was added. — [HiLoRA, Table 4](https://arxiv.org/pdf/2603.02785)
- Cut one client tree at different heights instead of clustering twice: 92.36 vs 89.47. — [FedTreeLoRA, Table 5](https://arxiv.org/html/2603.13282)
- Pull each node toward its upper group by a proximal term. — [DemLearn](https://arxiv.org/pdf/2007.03278v2), [PerMFL](https://arxiv.org/pdf/2407.14251v1)
- A fusion weight over per-level classification heads is also an existing baseline family: FeMAM describes PM-MoE as training a personalized router over classification heads after federated training. PM-MoE itself was not opened. — [FeMAM, Sec. 5.1](https://arxiv.org/pdf/2405.16472)

### Inferences (all design advice below is this researcher's, ordered by recommendation)

| Design | What the Grandparent owns | Extra cost per client (d=512, C=100) | Main risk |
|---|---|---|---|
| **A. Shrink Parent toward Grandparent** | Average of its parents' heads; server sets W_parent ← (1−ρ)·W_parent + ρ·W_grandparent | None: no new upload, no new head | Equals a smoother Parent; may only re-tune K |
| **B. Residual head** (recommended trained variant) | Zero-initialized ΔW added to Root logits, trained on frozen backbone/Root | ≈51k weights, about the same as one head | Overfits with few clients |
| **C. Low-rank residual** | ΔW = U·V, rank 8 | 8·(512+100) ≈ 4.9k weights | Too weak if differences are class-specific |
| **D. Class prototypes** | Mean feature per class, pooled over sibling parents | 51k values per upload, no training | Class means reveal more about labels |
| **E. Full fourth head in the ensemble** | Independent head with own cross-entropy | ≈51k weights | Redundant with Root/Parent; steals loss weight from other heads and changes the backbone gradient |

- Design A is the cheapest *non-trivial* Grandparent. It escapes the averaging identity because the Grandparent changes what clients receive, not just the route to the Root.
- Design E confounds depth with loss weighting: FedHEP's three weights come from a degree-2 polynomial in the skew ratio, so a fourth tier needs a new weighting rule. Avoid it as the first test.

**Smallest experiment**
1. *Step 0, offline, no new training (if final Parent/Root/Local heads, the backbone and cluster assignments were saved; otherwise one run per seed).* Cluster parent heads (or the same sketches) into 2 super-clusters and sweep ρ in Design A on a held-out validation split, without retraining. Also record whether the between-super-cluster part of Parent-head variation exceeds that of random pairings. With 4 parents there are only 3 ways to form two pairs, so **use 6 parents, or evaluate all 3 pairings**.
2. *Step 1, only if step 0 is positive.* 20 clients (40 if affordable), similarity-based parents (not random), K = 4-6, 5 seeds, paired by seed. Two data settings: (i) ordinary Dirichlet, α = 0.1 and 0.5; (ii) **structured skew** built from CIFAR-100 superclasses with two nested scales, as a positive control.

| Arm | Purpose |
|---|---|
| FedHEP, best flat K tuned over {2,3,4,6} | Fair two-cluster-scale baseline |
| + Grandparent residual (B) with learned super-clusters | The proposal |
| + same residual with **random** super-clusters | Separates hierarchy from extra parameters |
| + same residual shared by **all** clients (a second Root) | Separates hierarchy from ensembling |
| Averaging-only Grandparent | Measures the noise floor; must equal the baseline |

Report mean personalized accuracy, bottom-10% clients, and accuracy on classes rare within a parent.

**Suggested decision rule** (thresholds are judgment, based on the ≈0.3-point local noise floor, the 0.8-1.8 points FeMAM got from *two* extra cluster levels, and the paper's +0.37-point v5.1 delta)
- *Continue* if, on ordinary Dirichlet, learned super-clusters beat the best flat K **and** the random-super-cluster arm by at least 1 point on average, with the same sign in at least 4 of 5 seeds and no loss for bottom-10% clients.
- *Kill for accuracy* if any holds: (a) learned ≈ random super-clusters (within 0.5 point); (b) re-tuning K alone matches it; (c) most clients reject the level on validation; (d) it fails **even on the structured positive control**. Case (d) is decisive.
- *Narrow the claim* if it works only on structured skew: then say "helps when client data have two nested group scales", not "improves non-IID accuracy".

**Expected outcome.** At 15-20 clients on ordinary Dirichlet skew, most likely zero to about one point, hard to separate from noise. Confidence: moderate; it rests on one depth study (FeMAM, 50 clients), one small-client tree-vs-flat comparison (FedTreeLoRA, about +1 point) and theory under idealized assumptions.

### Gaps
- No published result was found for any of designs A-E as a *second* intermediate tier on a single shared backbone, so expected gains are extrapolated.
- Whether the saved FedHEP outputs contain the heads needed for step 0 was not checked.

## 6. Has something very close to a 4-level single-backbone multi-head FL model been published?

### Takeaway
The **idea is already in print**: FeMAM (4+ levels) describes training only a light head per level on a shared feature extractor, as an untested implementation option. A paper that *evaluates* a 4-level shared-backbone multi-head model was not found in a limited search. So neither "multi-level personalized FL" nor "one head per level on a shared backbone" can be claimed as a new idea. Not finding an evaluation is not evidence of novelty either.

### Cited Findings (nearest neighbours)

| Work | Shared with the idea | Different |
|---|---|---|
| [FeMAM](https://arxiv.org/pdf/2405.16472) | ≥4 levels, global + several cluster + personal, outputs combined, CIFAR-100, ResNet-9; **shared-extractor + per-level heads described in the text just before Sec. 5 ("Training heads with a shared extractor")** | Experiments do not rely on the shared extractor; clusters not required to be nested; sequential training |
| [HiLoRA](https://arxiv.org/pdf/2603.02785) | One (frozen) backbone, light per-tier modules, learned clusters | 3 tiers; adapters, not heads; pretrained ViT |
| [DemLearn](https://arxiv.org/pdf/2007.03278v2) | Nested client tree, model at every node, 4 generalized levels | Full models tied by proximal terms; no head ensemble |
| [FedTreeLoRA](https://arxiv.org/html/2603.13282) | Nested client tree, shared base, ~20 clients | Tree mapped to network layers; no per-level ensemble |
| [FedCAM](https://neurips.cc/virtual/2023/poster/72950), [Fed-BAC](https://arxiv.org/html/2605.11815) | Global + cluster outputs summed | Two models only |

### What was searched (December 2026)
- General web search, about 15 queries on: multi-level / recursive / nested clustered FL; hierarchical Bayesian FL; global-cluster-local heads on a shared backbone; hierarchical LoRA; hierarchical prototypes; self-organizing hierarchical FL; four-tier personalized FL; coarse-to-fine clusters; three classifiers with a shared extractor; super-clusters with inheritance; additive clustered FL; over-clustering. Title search in Crossref: 2 queries, 20 results each.
- **Not searched:** Google Scholar, IEEE Xplore, ACM, OpenReview (blocked), citation lists of FeMAM/HiLoRA, theses, non-English work.
- One query that contained the project's own name was blocked by the permission system before it ran and was not retried, so no check for later papers citing or reusing that name was made.

### Inferences
- Because FeMAM names the shared-extractor variant without testing it, a Grandparent head would be read as an *evaluation or refinement* of FeMAM's suggestion, and must cite it.
- A defensible contribution would be narrower: *when* does a second cluster scale help at small client counts with only head-level parameters, with the random-super-cluster control. A careful negative result would also be informative, because no published depth study at ≤20 clients on image label skew was found.
- Any write-up should compare against FeMAM directly, since it uses the same dataset and the same backbone family.

### Gaps
- Before any novelty statement, check papers citing FeMAM, HiLoRA, DemLearn and FedCAM, plus IEEE Xplore.
