# Byzantine robustness in hierarchical / multi-tier FL, and whether a grandparent tier can help

**How to read this file.** Access labels: **[full]** = I read the method/results text of the paper (PDF or HTML); **[partial]** = only some sections; **[abstract]** = abstract or index record only. **[OWN]** = my derivation, toy computation or re-analysis, not a published claim. "3-tier" = client → parent → root. "4-tier" = client → parent → grandparent (GP) → root. Attackers are always counted as clients.

**Bottom line.** As a second robust *aggregator*, a GP tier over 4 parents cannot improve robustness. With 2 parents per GP, a "geometric median" has no majority to use, so one captured parent is enough to move the global model. [OWN] The minimum number of attackers that can break the tree falls from 6/20 (3-tier) to 3/20 (4-tier). Re-reading the pilot's saved jobs fits this: all large collapses relative to the 3-tier arm occurred in the runs where random placement had put ≥3 attackers into one parent. The only defensible role left for a GP is a *non-voting* one (containment on the downlink, or supplying a reference for detection), and published evidence for that is thin.

## Which papers study Byzantine-robust hierarchical or group-wise FL?

### Takeaway
Work that applies robustness in a hierarchy exists, but I found no paper that compares a 3-tier and a 4-tier system with a *robust rule at every level*. The paper closest to the question uses plain FedAvg at all levels, and reports that the 4-level system is the *most* vulnerable to backdoors. The best-supported designs are robust at one level only (filter at the edge and average above, or average in groups and filter above).

### Cited Findings

| Paper | Threat model and setup | Rule per level | Main result | Limits |
|---|---|---|---|---|
| **Security Assessment of Hierarchical Federated Deep Learning**, Alqattan, Sun, Liang, Nicosia, Snasel, Ranjan, Ojha, 2024, [arXiv 2408.10752](https://arxiv.org/abs/2408.10752) [full; key values only in figures] | 100 clients; 3-level = 20 regional servers × 5 clients; 4-level adds 4 edge servers. Dirichlet split; MNIST, FMNIST, CIFAR-10. 1/5/10 malicious clients *or* regional servers | FedAvg at every level (no robust aggregation) | Backdoor success is highest in the 4-level model, then 3-level, then 2-level. For untargeted/sign-flip attacks the hierarchical models degrade less than 2-level with 10 bad clients. Server-side sign flip: at most 0.4% extra error on MNIST/FMNIST and 3–4% on CIFAR-10 | Depth is confounded with training: 20 rounds for 2-level, 40 regional rounds for 3-level, 120 for 4-level. At most 10% bad clients. Cannot say anything about nested robust rules |
| **FedAegis**, Zhou, Li, Wang, Gu, Yu, IEEE GLOBECOM 2022, [DOI 10.1109/GLOBECOM48099.2022.10000981](https://doi.org/10.1109/globecom48099.2022.10000981), [PDF](https://par.nsf.gov/servlets/purl/10415032) [full] | 600 devices / 20 edges (MNIST, FMNIST), 500 / 10 (CIFAR-10). Only 10%, 6% and 1% compromised, **spread evenly** under edges. Edges and cloud trusted. Non-IID (2 classes per sub-dataset) | Robust rule (trimmed mean or median) **at the edge**; **data-weighted average at the cloud**; plus a distributionally robust loss | Flat FedAvg and trimmed mean did not converge under model attacks with non-IID data; FedAegis did | Robust at one level only. Gain is confounded with the robust loss. Authors say it is expected to work when compromised devices are *not* all under one or a few edges |
| **SHFL**, Tavallaie, Thilakarathna, Seneviratne S., Seneviratne A., Zomaya, 2024, [arXiv 2409.15067](https://arxiv.org/abs/2409.15067) [full] | 100 clients, 10 edges × 10. Random attackers: 5–10 (model poisoning) or 30–40 (label flip). Label-shard non-IID | Edge: drop the `a` clients farthest from the global model, average the rest. Cloud: convex optimisation of edge weights with a floor and cap | Non-IID MNIST, label flip, 40 attackers: SHFL 0.86, FedAvg 0.75, trimmed mean 0.75, Multi-Krum 0.47. Claims up to 31% less attack impact | Needs an estimate of attackers per edge. No malicious edge, no placement test, no theory, no adaptive attack |
| **SHIELD**, Siriwardhana, Porambage, Liyanage, Marchal, Ylianttila, IEEE TDSC 22(2):1845–1863 (online 2024), [DOI 10.1109/TDSC.2024.3472869](https://doi.org/10.1109/TDSC.2024.3472869) [abstract] | Malicious clients under intermediate aggregators | Own robust rule for hierarchies | States that robust rules made for a flat "n clients + server" system are not effective in hierarchical FL | Full text not accessible; levels, fan-out and attacker fraction unknown to me |
| **RoHFL** (*Toward Robust Hierarchical FL in Internet of Vehicles*), Zhou, Zheng, Huang, Shu, Jia, IEEE TITS 24(5):5600–5614, 2023, [DOI 10.1109/TITS.2023.3243003](https://doi.org/10.1109/tits.2023.3243003) [abstract, via search listing] | Malicious vehicles scaling gradients | Logarithm-based normalisation of scaled gradients | Described by Alqattan et al. as a robust method for 4-level HFL | Not read; no numbers quoted |
| **DARCS** (*Secure Cluster-Based Hierarchical FL in Vehicular Networks*), HaghighiFard, Coleri, 2025, [arXiv 2505.01186](https://arxiv.org/abs/2505.01186) [full] | 25–50 vehicles, 20% attackers, MNIST non-IID; Gaussian and gradient-ascent attacks | Cluster: z-score + cosine filter. Top: z-score, *temporal* cosine, and **cross-cluster cosine** check; reliability-weighted average | Removing the cross-cluster check raises the accuracy loss from about 3% to about 6% (Gaussian) and about 2% to about 5% (gradient ascent) | Preprint, MNIST only, number of clusters and attacker placement not stated |
| **SHARE** (*Secure Byzantine-Robust Distributed Learning via Clustering*), Velicheti, Xia, Koyejo, 2021, [arXiv 2110.02940](https://arxiv.org/abs/2110.02940) [full] | 60 clients, 12 malicious, CIFAR-10 (homogeneous) | Secure **mean** inside random clusters, robust rule across, repeated reclustering | Lemma 2: if the top rule tolerates q0, the two-level scheme tolerates only **q0/m** (cluster size m). Trimmed mean/Krum converge at cluster size 3 and degrade or diverge as clusters grow | Tolerance is lost as the price of privacy |
| **DETOX**, Rajput, Wang, Charles, Papailiopoulos, NeurIPS 2019, [arXiv 1907.12205](https://arxiv.org/abs/1907.12205) [full] | Data centre; groups of r nodes compute the *same* gradient; **randomly** chosen attackers | Majority vote in group → A0 (e.g. mean) in vote groups → A1 (robust) on top | Bulyan 11% → 60% with DETOX, VGG13-BN, CIFAR-100, ALIE | Gain comes from replicated computation, impossible with private client data |
| **ByzShield**, Konstantinidis, Ramamoorthy, MLSys 2021 (arXiv 2020), [arXiv 2010.04902](https://arxiv.org/abs/2010.04902) [partial] | Attacker who **chooses** which nodes to corrupt | Redundancy + majority vote | See placement section: grouped voting is *worse than flat* under worst-case placement | Also needs replicated data |
| **Byzantine-Robust Clustered FL**, Tao, Yang, Kulkarni, 2023, [arXiv 2306.00638](https://arxiv.org/abs/2306.00638) [partial] | Attackers may join **any** cluster; clusters have different tasks | Coordinate median or trimmed mean **per cluster**, no cross-cluster vote | Guarantee depends on the smallest cluster fraction p; accuracy worsens as p shrinks | Strong convexity, good initialisation, small synthetic-style experiments |
| **RFCL**, Alharbi, Marcolino, Gouglidis, Ni, ECAI 2023, [DOI 10.3233/FAIA230257](https://doi.org/10.3233/faia230257), [PDF](https://eprints.lancs.ac.uk/204514/1/1129Alharbi.pdf) [partial] | Label-skew non-IID (0.5), 3–18 attackers, CIFAR-10 and others | Cluster client models (PCA + HDBSCAN), keep mutually similar cluster centres by cosine, send back cluster-specific models | Lowest error among the rules tested by the authors | Similarity selection can drop rare but honest clusters (my reading); results in figures |
| **FLCert**, Cao, Zhang, Jia, Gong, 2022, [arXiv 2210.00584](https://arxiv.org/abs/2210.00584) [partial] | Arbitrary malicious clients | Train one model **per disjoint group**, majority/plurality vote on *predictions* | Certified: 81% on MNIST with 1,000 clients, 100 malicious, N = 500 groups. Certified level = about half the vote margin | Needs many groups; small groups give weaker models |
| **CARVY-FL**, Nakada et al., Aug 2026, [arXiv 2608.28992](https://arxiv.org/abs/2608.28992) [partial] | 100 clients, class-disjoint non-IID, 20 groups | As FLCert, but groups built to be *diverse* inside (anticlustering) | MNIST, 50 samples/client: certified accuracy with no attackers 90.2% vs **26.7%** when groups are formed by *similarity*; >80% certified up to 5 malicious vs 2 for random groups | New preprint, MNIST/FMNIST only |

- A follow-up by the Alqattan group, *Analysis of deep learning under adversarial attacks in hierarchical federated learning* (High-Confidence Computing 5(4):100321, 2025), was readable only through search extracts. These say that 4-level aggregation handles regional discrepancies but struggles with distributed attacks, and that depth and heterogeneity make detection harder — [DOI 10.1016/j.hcc.2025.100321](https://doi.org/10.1016/j.hcc.2025.100321) [abstract/extract only]

### Inferences
- The literature splits into (a) robust at the bottom + average on top, and (b) average at the bottom + robust on top. Nobody I found recommends geometric median on top of geometric median on top of geometric median. This is an absence in my search, not proof that no such work exists.
- Claims that "hierarchy improves robustness" rest on FedAvg with few attackers, where the harm is mostly diluted by averaging. They do not transfer to nested robust rules.

### Gaps
- SHIELD, RoHFL and the HCC 2025 paper should be read in full through a library account before any "first to show" claim; SHIELD is the nearest competitor.
- "Group-Wise Robust Aggregation", cited in RFCL as a cluster-based defense, could not be located.

## What is the breakdown point of nested robust aggregators, and what does it mean for 4 × 5 clients with 2 grandparents?

### Takeaway
Worst-case tolerance multiplies across levels, so it shrinks with depth: about 1/2, 1/4, 1/8. In the project's topology the minimum breaking set is 10/20 flat, 6/20 for 3-tier and only **3/20 for 4-tier** [OWN].

### Cited Findings
- The exact published analogue is the *remedian* (median of medians, k levels, buffers of b): its breakdown point is (⌈b/2⌉/b)^k, which tends to 2^-k for large b. The paper says that for k ≥ 2 the plain median is strictly more robust and that adding levels "decimates robustness" — [Labo, The Asymptotics of Wide Remedians, 2024, Sec. 1.1](https://arxiv.org/html/2409.09528)
- Geometric median of means over k batches of m machines tolerates q failures if 2(1+ε)q ≤ k ≤ m; a batch is lost if it holds one attacker — [Chen, Su, Xu, 2017, arXiv 1705.05491](https://arxiv.org/abs/1705.05491)
- With means inside clusters of size m, tolerance is divided by m — [SHARE Lemma 2](https://arxiv.org/abs/2110.02940)
- s-bucketing lowers honest variance by a factor s but can raise the Byzantine fraction up to s times. Bucket size must satisfy s ≈ δ_max/δ; δ_max < 1/2 for geometric median and coordinate median, < 1/4 for Krum — [Karimireddy, He, Jaggi, ICLR 2022, arXiv 2006.09365](https://arxiv.org/abs/2006.09365)
- Even one robust level tolerates less than 1/2 on heterogeneous data: the breakdown point is 1/(2+B²) under (G,B)-gradient dissimilarity. With one class per worker on MNIST, trimmed mean, Krum, coordinate median and geometric median (all with NNM) fail once attackers exceed 1/4 — [Allouah, Guerraoui, Gupta, Pinot, Rizk, NeurIPS 2023, arXiv 2309.13591](https://arxiv.org/abs/2309.13591)

### Inferences

**[OWN] Derivation 1: counting rule.** A median-type rule with b equal-weight inputs can be driven arbitrarily far once ⌈b/2⌉ inputs are corrupt (with b even, half suffices). A node is "captured" when that many children are captured or malicious. The minimum breaking set is therefore the product of ⌈b/2⌉ over levels, and this product never exceeds the flat value ⌈n/2⌉ for the same n. So **with equal trust and no new information, adding a feed-forward robust level cannot raise the worst-case breakdown point.**

| Topology | Breaks with (worst placement) | Survives at most (best placement) |
|---|---|---|
| Flat, 20 clients | 10 (50%) | 9 |
| 3-tier, 4 × 5 | 3 × 2 = **6 (30%)** | 5 + 2 + 2 + 2 = 11 |
| 4-tier, 4 × 5, 2 GP | 3 × 1 × 1 = **3 (15%)** | 2 × 4 = 8 |
| 3-tier, 15–16 clients (groups of 4; smallest 3) | 2 × 2 = 4 (25–27%) | 7 |
| 4-tier, 15–16 clients, 2 GP | 2 × 1 × 1 = **2 (12.5–13%)** | 4 |

At 20–30% attackers (4–6 of 20) the 4-tier system is already past its worst-case limit; the 3-tier one reaches it only at 6. The 4-tier tree is also worse under the *best* placement. "Break" here means the aggregate can be moved without bound by unbounded attacks. Clipping limits the damage per round; bounded attacks such as ALIE can hurt below these counts.

**[OWN] Derivation 2: probability under uniform random placement** (exact enumeration, 20 clients, 4 × 5).

| Attackers | 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| P(at least one captured parent) = P(4-tier broken) | 3.5% | 12.8% | 29.1% | 51.0% |
| P(two captured parents) = P(3-tier root broken) | 0% | 0% | 0% | 1.5% |

**[OWN] Derivation 3: geometric median of two points is not robust.** For two equal-weight points, every point on the segment minimises the summed distance; Weiszfeld started at the mean stays at the mean. With unequal weights, the heavier point *is* the minimiser. So a two-parent GP is either a plain average or "the heavier parent wins". The project's `defense_policy.py` does this: it takes a mass-weighted geometric median of each parent *pair*, with mass = group size / (1 + dispersion), and five Weiszfeld steps. I worked out that each step multiplies the mass ratio r, so the result puts weight r⁶/(1+r⁶) on the heavier parent: r = 1.1 gives 64%, 1.5 gives 92%. A captured parent whose members look alike (identical colluding uploads) has low dispersion, hence *more* mass. Two GPs then repeat the problem at the root.

**[OWN] Check against the pilot's saved results** (`oreh/output/results_grandparent/defense_study_runs/part2`, CIFAR-100, 20 clients, 30 rounds, defense on). I rebuilt parent groups and attacker IDs from the notebook's seeding code. Values are macro accuracy, 4-tier minus 3-tier, in percentage points.

| Seed, attackers | Attackers per parent | Captured parent? | Mean over 6 attacks | Worst attack |
|---|---|---|---|---|
| 42, 4 | 1,1,2,0 | no | −0.8 | −1.6 |
| 42, 6 | 2,1,1,2 | no | +0.4 | −1.6 |
| 7, 4 | 2,0,1,1 | no | −0.3 | −1.3 |
| 123, 4 | 0,1,0,**3** | yes | **−12.0** | −27.8 |
| 123, 6 | 0,1,1,**4** | yes | **−10.1** | −25.2 |
| 7, 6 | **3**,1,1,1 | yes | **−9.6** | −22.9 |

Overall the 4-tier arm was lower in 30 of 36 pairs, mean −5.4. The split matches Derivation 1 exactly, at the same attacker fractions. Caveat: there are only six placements from three seeds, so capture is confounded with seed and data split. It is strong supporting evidence, not a controlled test. Not every failure is explained by capture: with seed 42, 6 attackers and sign flip, *both* arms collapse (1.2 and 0.7) with no captured parent.

**[OWN] Derivation 4: label skew inside a 5-client parent.** Using f/n < 1/(2+B²): one attacker in five needs B² < 3; two in five need B² < 0.5. Under strong skew, a parent may effectively lose at **2 of 5**, not 3. Then the 4-tier minimum falls to 2/20 and the 3-tier one to 4/20. The theorem concerns learning over honest workers, so this transfer to one parent is heuristic.

**[OWN] Toy simulation** (synthetic vectors, 4 clusters, scaled sign-reversed attackers, not FL training). Relative error with 3 attackers in one parent: flat geometric median 0.24, 3-tier 0.42, 4-tier 2.73. The 4-tier result was identical to averaging the parents. With one attacker in each parent: 0.36, 0.17, 0.16. So grouping can help when attackers are spread evenly, and the parent level already delivers that benefit.

### Gaps
- I found no theorem that composes (f,κ)-robust rules over a tree under heterogeneity. The counting rule is elementary, but it is a lower-level argument than a convergence proof.
- Placement in the pilot was inferred from code, not read from a logged field; the runs should log it.

## How does attacker placement matter, and what if an intermediate aggregator is malicious?

### Takeaway
Placement decides the outcome in a tree, while a flat rule only sees the total count. A malicious intermediate node equals a fully captured subtree, and more robust aggregation above it helps only if the honest siblings outnumber it.

### Cited Findings
- Direct evidence that grouping is *worse than flat* against chosen placement: with 15 workers in groups of 3, the worst-case corrupted fraction was 0.4 for grouped majority vote vs 0.27 flat at q = 4, and 0.6 vs 0.40 at q = 6 — [ByzShield, Table 3](https://arxiv.org/abs/2010.04902)
- The same paper notes that DETOX's guarantee relies on *random* attackers and an attacker fraction under 1/40 — [ByzShield](https://arxiv.org/abs/2010.04902)
- FedAegis assumes attackers cannot choose their edge and spreads them evenly in its tests — [FedAegis](https://par.nsf.gov/servlets/purl/10415032)
- In *clustered* FL that assumption is weak: attackers can claim any cluster — [Tao et al., 2023](https://arxiv.org/abs/2306.00638)
- *Practical Poisoning Attacks with Limited Byzantine Clients in Clustered FL* (Vo, Ma, Bai, Ko, Nepal; IEEE S&P 2025, 1751–1769) first poisons the clustering, then exploits drift inside clusters. With about 0.1% compromised clients it reportedly affects about 4% of clients, and up to 38% against FLTrust and FLAME — [DOI 10.1109/SP61157.2025.00163](https://doi.org/10.1109/sp61157.2025.00163) [abstract extract only; check figures before citing]
- Concentration can also be useful: if attackers are *already identified*, packing them into the same clusters preserves more honest contributions — [FedSAC, Yao et al., 2025, arXiv 2503.18284](https://arxiv.org/abs/2503.18284) [partial]
- One theoretical result survives a Byzantine-majority sub-network, *provided* at least F+1 sub-networks are healthy and (simple case) there are at least 2F+1 sub-networks; the server uses trimmed exchange between sub-networks — [Mclaughlin, Ding, Erdogmus, Su, Asilomar 2024, DOI 10.1109/IEEECONF60004.2024.10942734](https://doi.org/10.1109/ieeeconf60004.2024.10942734), [PDF](https://par.nsf.gov/servlets/purl/10562098) [partial; hypothesis learning, not neural FL]
- **Malicious servers.** ByzSGD tolerates up to 1/3 Byzantine servers and 1/3 Byzantine workers in asynchronous settings because workers query *several replicated* servers and take a median of models; it assumes IID data — [El-Mhamdi, Guerraoui, Guirguis, Hoang, Rouault, PODC 2020, arXiv 1905.03853](https://arxiv.org/abs/1905.03853) [partial]
- Fed-MS has clients apply a trimmed-mean filter over several edge servers; CIFAR-10 accuracy rises from 10% to at least 76% when Byzantine servers are a minority — [Qi et al., ICDCS 2024, DOI 10.1109/ICDCS60910.2024.00095](https://doi.org/10.1109/icdcs60910.2024.00095) [abstract]
- In FedAvg HFL, sign-flipping regional servers caused only small losses in one study, with small attack budgets and no robust rules — [Alqattan et al., 2024](https://arxiv.org/abs/2408.10752)

### Inferences
- [OWN] A malicious *parent* costs the attacker one node instead of three clients. With 2 parents per GP it captures the GP. A malicious *GP* controls half the root's input and therefore breaks a two-GP root alone. The extra tier adds two new single points of failure.
- [OWN] Fixes that work for malicious servers use **replication** (a child reports to several parents and compares what comes back), not depth. A strict tree has exactly one path from client to root, so nobody can detect tampering on it without extra links.
- Expect adaptive attackers to aim for 3 in one parent. Reporting random placement alone will overstate 4-tier robustness.

### Gaps
- I found no FL paper that sweeps concentrated vs spread attackers at a fixed count with robust rules on 3 vs 4 tiers. That controlled comparison is itself a small publishable gap, subject to checking SHIELD and the HCC paper.

## How do non-IID clusters interact with robust rules, and what do bucketing, NNM and cluster references do?

### Takeaway
Clustering similar clients makes each parent easier to defend but makes the *parents* very different from each other, which makes cross-parent voting harder. Mixing methods reduce this problem only when there are many inputs and attackers are a clear minority; four parents are too few.

### Cited Findings
- Under non-IID data, median-type rules can ignore minority honest workers even with no attacker; bucketing averages random groups first so that inputs look more alike — [Karimireddy et al., ICLR 2022](https://arxiv.org/abs/2006.09365)
- NNM replaces each input with the mean of its n−f nearest neighbours; it upgrades a bounded-κ rule to the optimal order O(f/n), for f < n/2 — [Allouah, Farhadkhani, Guerraoui, Gupta, Pinot, Stephan, AISTATS 2023, arXiv 2302.01772](https://arxiv.org/abs/2302.01772)
- MNIST, extreme skew, 4 attackers of 17, worst accuracy over five attacks: geometric median alone 57.86%, bucketing + GM **39.83%**, NNM + GM **75.27%**. For ALIE alone, plain GM was best (92.01% vs 81.26% with NNM) — [same paper, Table 2](https://arxiv.org/abs/2302.01772)
- The NNM authors say random bucketing weakens worst-case robustness — [same paper](https://arxiv.org/abs/2302.01772)
- FedAegis motivates the edge layer by noting that trimming discards honest rare data; it avoids a robust rule at the cloud and averages there instead — [FedAegis](https://par.nsf.gov/servlets/purl/10415032)
- Grouping *similar* clients is bad for cross-group voting: certified accuracy with no attackers 26.7% vs 90.2% for deliberately diverse groups, with class-disjoint data — [CARVY-FL](https://arxiv.org/abs/2608.28992)
- For clustered tasks, robust aggregation per cluster without cross-cluster voting has guarantees, but they degrade as the smallest cluster shrinks — [Tao et al., 2023](https://arxiv.org/abs/2306.00638)

### Inferences
- [OWN] **Two design goals conflict.** Personalisation wants homogeneous clusters; cross-cluster voting wants exchangeable (diverse) clusters. If parents differ in label mix, "this parent is far from the others" is weak evidence of attack.
- [OWN] A GP over 2 parents is the same operation as 2-bucketing of four inputs with *fixed* buckets. One captured parent goes from 1/4 of inputs to 1/2, exactly the limit where geometric median stops working. Bucketing theory would have forbidden s = 2 here (s ≤ δ_max/δ < (1/2)/(1/4) = 2). Fixed buckets also lose the re-randomisation that bucketing relies on.
- [OWN] NNM at the root with n = 4, f = 1 averages the 3 nearest parents: valid on paper (f < n/2), but very coarse. At a GP with n = 2 it needs f = 0, so it degenerates to a mean.
- A better reference than "other parents now" is **the same parent's own history** plus a clean signal such as a small trusted set or an upper-bounded step. History is immune to honest differences between clusters, but not to an attacker present from round 1 or a slow drift.

### Gaps
- Pilot groups were assigned by random permutation, not by label similarity. Results for similarity-based parents could differ: less spread inside, more between.

## Can hierarchy help by containment, sibling comparison or parent cross-checks?

### Takeaway
Yes in principle, but mainly through **containment and detection, not extra voting**. The only direct ablation I found for cross-cluster comparison reports about 3 points on MNIST. It works at the root across all parents and does not need a GP.

### Cited Findings

| Mechanism | Evidence | Strength |
|---|---|---|
| Cross-cluster (sibling) cosine check at the top | DARCS ablation: loss about 6% → 3% and 5% → 2% when the check is added — [arXiv 2505.01186](https://arxiv.org/abs/2505.01186) | One preprint, MNIST, figure only; the paper's conclusion states 3–5% |
| Temporal check of each cluster head | Used in the same system, with rollback to stored parameters — [same](https://arxiv.org/abs/2505.01186) | I found no separate ablation |
| Containment by separate group models | Certified: one malicious client can affect only its own group's model — [FLCert](https://arxiv.org/abs/2210.00584) | Strongest theory; needs many groups and *no* parameter sharing between groups |
| Similar-cluster selection with cluster-specific return | Reported to isolate attackers — [RFCL](https://eprints.lancs.ac.uk/204514/1/1129Alharbi.pdf) | Empirical, no containment metric |
| Filter early at the edge, average above | [FedAegis](https://par.nsf.gov/servlets/purl/10415032) and [SHFL](https://arxiv.org/abs/2409.15067) | Moderate; spread or random attackers |
| Cross-checking via redundant servers | [ByzSGD](https://arxiv.org/abs/1905.03853), [Fed-MS](https://doi.org/10.1109/icdcs60910.2024.00095) | Good, but this is replication rather than depth |
| Re-randomised grouping across rounds | SHARE: more reclustering rounds help when groups often contain attackers — [arXiv 2110.02940](https://arxiv.org/abs/2110.02940) | Moderate; conflicts with stable personalised clusters |

### Inferences
- [OWN] **Two siblings can disagree but cannot show who is wrong.** Identifying one bad node by peer comparison needs at least 3 comparable peers. With 4 parents, comparing all four at the root is strictly better informed than comparing pairs at a GP.
- [OWN] **The current pilot cannot show containment.** `combine()` returns a single consensus backbone used by everyone, so a captured GP reaches all 20 clients. Containment requires a different downlink: each parent receives its GP's (or its own) backbone, with a gated and bounded share from the root. Then a captured parent would directly reach 5 clients and its GP subtree 10, instead of 20.
- [OWN] That gives a GP one testable role: a *fallback prior*. When a parent is flagged, its clients receive the GP or other-subtree model instead of the captured parent model. The simpler competitor, falling back to the root, does the same without a GP, so the GP must beat it on accuracy for honest clients.
- [OWN] The GP could forward both parent updates and their statistics unmerged, letting the root vote over 4 inputs. This is equivalent to 3-tier in robustness: it removes the harm but adds no benefit.

### Gaps
- No source measures blast radius (honest clients harmed outside the attacked cluster) in multi-tier personalised FL.
- No evidence found for parent-vs-grandparent cross-checking specifically.

## What is the smallest experiment, the minimum fan-out, and the result that should kill the idea?

### Takeaway
First run a cheap placement-controlled test on the existing 20-client setup, changing only what the GP does. A voting GP needs at least 3 children, so at least 27 clients in a uniform tree; even then it has no counting advantage at ≤30% attackers. Pursue the GP only if containment beats "fall back to root".

### Cited Findings
- Krum-type rules need a strictly smaller attacker fraction (δ_max < 1/4) than medians (< 1/2) — [Karimireddy et al.](https://arxiv.org/abs/2006.09365)
- With heterogeneous data, failure above 1/4 attackers has been observed for four standard rules — [Allouah et al., 2023](https://arxiv.org/abs/2309.13591)

### Inferences

**Minimum fan-out [OWN].** To outvote t bad children, a median needs b ≥ 2t+1, so **b ≥ 3 at every level that applies a robust rule**. Four parents cannot form two or more GPs with 3 children each.

| Uniform tree (clients per parent × parents per GP × GPs) | 4-tier breaks at | Same clients, 3-tier (9 parents) breaks at |
|---|---|---|
| 3 × 3 × 3 = 27 | 8 (29.6%) | 10 (37.0%) |
| 5 × 3 × 3 = 45 | 12 (26.7%) | 15 (33.3%) |

A 4-tier tree can beat 3-tier only if ≥5 of 9 parents are captured *and* ≥3 of them sit under one GP. With 45 clients that takes ≥15 attackers (33%). **Within the 20–30% range no placement exists where 4-tier survives by counting and 3-tier does not**, and the same holds for the 4 × 5 system. So scaling up fan-out fixes the pathology but does not create a benefit.

**Step 0: no training, about an hour [OWN].** Feed recorded or synthetic client updates to the aggregators. Compare distance to the honest mean for each attacker layout. Confirm that a GP that forwards parents unmerged reproduces 3-tier exactly (unit test).

**Step 1: smallest decisive training run (20 clients, 4 parents).**
- Arms: **A** 3-tier; **B** current 4-tier; **C** 4-tier with *non-voting* GP, root votes on 4 parents, GP model used only as the gated downlink prior; **D** 3-tier with the same gate, falling back to the root. D is the essential control.
- Placement at a fixed 4/20 attackers: spread (1,1,1,1) vs concentrated (3,1,0,0), with the data split and seed paired. Add (4,0,0,0) or one malicious parent if budget allows.
- Attacks: sign flip and delayed onset (largest pilot gaps), plus ALIE as a subtle attack. Keep label flip for a later check.
- Seeds: at least 5 paired. That is 4 arms × 2 placements × 3 attacks × 5 seeds = 120 runs, plus 20 clean runs. The one saved job I inspected logged about 167 s of training on a T4, so this is roughly 6–7 GPU-hours if typical.
- Metrics: honest macro accuracy; worst-10% honest clients; **accuracy of honest clients outside the attacked subtree** (containment); collapse rate; clean cost; flagged parents vs truth.

**Predictions [OWN].** B ≈ A when spread and B ≪ A when concentrated. If B ≈ A also when concentrated, my capture explanation is wrong and needs revisiting.

**Kill rules (suggested thresholds, to be fixed before running).**
1. Drop the *voting* GP now at fan-out 2. The derivation and the pilot agree; more seeds cannot repair it.
2. Drop the GP entirely if C does not beat **D** by ≥2 points on honest accuracy outside the attacked subtree (paired 95% interval above 0) in the concentrated setting, or if its clean cost exceeds 1 point, or if any collapse appears in C but not in D.
3. Drop the claim "more tiers improve robustness" if the gain vanishes under adaptive placement or with a malicious GP.
4. Only if C passes, run a 45-client (5 × 3 × 3) study, and include the equal-size 3-tier tree.

**Recommendation.** Keep 3 tiers for robustness. Put effort into (i) preventing capture of a parent, by per-client history-based detection and limits on how many unverified clients join one parent; (ii) comparing all four parents at the root, with each parent's own history as reference; (iii) a bounded downlink so a captured parent harms only its own clients. If a GP is kept for communication or personalisation, it should forward its children's updates without voting. A plausible paper angle is the negative result itself: depth lowers the breakdown point and the damage is governed by capture, not by attacker percentage.

### Gaps
- Thresholds (2 points, 1 point, 5 seeds) are judgement calls; pilot variance across seeds is large, so a power check on Step 1 pairs is advisable.
- The counting argument ignores detectors and momentum. A good detector that removes attackers *before* aggregation could change the picture, but it would help 3-tier equally unless it uses GP-specific information.
- Reference checks: lookup tools confirmed title, author and year for Alqattan 2024, FedAegis, SHFL, SHIELD, RoHFL, SHARE, RFCL, Mclaughlin 2024, CARVY-FL, Labo 2024 and ByzShield; title and year only for the S&P 2025, Fed-MS and HCC 2025 papers. The others were confirmed from the arXiv or proceedings page or PDF. Venue names for DETOX (NeurIPS 2019), ByzShield (MLSys 2021) and Allouah 2023 (NeurIPS) are from background knowledge; confirm in the bibliography.
