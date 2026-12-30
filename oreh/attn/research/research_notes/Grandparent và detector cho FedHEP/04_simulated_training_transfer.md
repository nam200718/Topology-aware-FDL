# Training a poisoning detector in simulation and transferring it to unseen datasets, models and attacks

Access labels used below:
- **[PDF]** = I read the relevant sections of the paper's own text.
- **[HTML-x]** = numbers came from an automated extraction of the arXiv/ar5iv full-text page; re-check the cell before quoting it in a paper.
- **[ABS]** = abstract / search-result level only.
- **[LOCAL]** = read from existing result files in this repository.
- **(proposal)** = my own design choice, not a published value.

## 1. Who trains an FL defense in simulation and then deploys it?

### Takeaway
The pattern "simulate attacks, train a detector offline, freeze it" is established (Quan 2022, FedGuard 2025, Sibai 2025, meta-Stackelberg 2024). But in every paper I could read in full, the simulation data came from the *same* dataset or task as the deployment. I found no paper that trains a round-level detector on dataset A and reports it frozen on dataset B in FL. The closest measured dataset-transfer gap is from centralized Trojan detection (MNTD).

### Cited Findings

| Work | Simulated training | Deployment / test | Same dataset? | Transfer evidence |
|---|---|---|---|---|
| Quan, Lee, Srivatsa, Srivastava, "Enhancing Robustness in FL by Supervised Anomaly Detection", ICPR 2022 [PDF] | Server holds 5% of the training set, generates benign and backdoor updates, trains a 4-layer MLP on one conv layer of ResNet-18 | CIFAR-10, SVHN, MNIST; 100 clients, 20 attackers | Yes (disjoint 5%) | Unseen trigger pattern only |
| FedGuard: Jiang, Shen, Zhang, Susilo, Zhang, 2025 preprint [HTML-x] | 100 shadow models from a seed set of 0.01% of the dataset, replicated 100x; SVM on 2 features | MNIST, Fashion-MNIST, GTSRB; 30 clients | Yes | None reported |
| Sibai: Götz, Krauß, Dmitrienko, ICCV 2025 [ABS + supplement snippet] | Shadow federations of 20 models (11 benign, 9 malicious, one of five backdoors) train a Siamese meta-classifier | F1 better than eight defenses (abstract claim) | Could not confirm | Could not confirm |
| Meta-Stackelberg: Li, Li, Pan, Xu, Zheng, Zhu, 2024 preprint [PDF for Table 6, HTML-x for the rest] | RL defense policy pre-trained against simulated attacks on generated data (cGAN for MNIST, diffusion for CIFAR-10) | MNIST CNN, CIFAR-10 ResNet-18; 100 clients | Yes (synthetic copy of the target) | Large gap when frozen, see below |
| Li, Cheng, Wang, Liu, Chen, "Learning to Detect Malicious Clients", 2020 preprint [PDF] | VAE trained on weight trajectories from *centralized* training on each dataset's test split | MNIST, FEMNIST, Sentiment140 | Yes, and it uses the test split | None |
| Raza et al., "Using Anomaly Detection to Detect Poisoning Attacks in FL", arXiv 2022 [PDF] | Reference + auditor model on a public dataset representing all classes of the application | ECG and HAR; only 3 edge devices | Yes | Authors state it fails if new data or classes keep emerging |
| AdaAggRL: Wang, Zhang, Wen, Qiu, Guo, AAAI 2025 [HTML-x] | TD3 policy learned in a simulated FL environment | MNIST, F-MNIST, EMNIST, CIFAR-10 | Per dataset | No held-out attack or dataset test found |
| Robust Federated Inference (DeepSet aggregator): Dhasade et al., ICLR 2026 [HTML-x] | Aggregator adversarially trained per dataset. This is inference, not FL training | CIFAR-10, CIFAR-100, AG-News | Yes | No cross-dataset test |

Sources: [Quan](https://par.nsf.gov/servlets/purl/10411918) (DOI 10.1109/ICPR56361.2022.9956655); [FedGuard](https://arxiv.org/html/2508.00636v1); [Sibai](https://iccv.thecvf.com/virtual/2025/poster/2483) and [its supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Gotz_Sibai_A_Few-Shot_ICCV_2025_supplemental.pdf) (DOI 10.1109/iccv51701.2025.00361); [meta-Stackelberg](https://arxiv.org/html/2410.17431v1); [Li 2020](https://arxiv.org/pdf/2002.00211); [Raza](https://arxiv.org/pdf/2207.08486v4); [AdaAggRL](https://arxiv.org/html/2406.14217v2); [DeepSet](https://arxiv.org/html/2510.00310v2).

**The most important negative result: a frozen simulated policy can fail.**
- In the meta-Stackelberg ablation under IPM, the pre-trained policy applied **without online adaptation** reached 0.1280 accuracy on CIFAR-10 and 0.6125 on MNIST. Adaptation **without pre-training** reached 0.3755 and 0.4134. No-attack FedAvg was 0.7082 and 0.9016 — [Table 6](https://arxiv.org/html/2410.17431v1)
- With adaptation, their meta-RL defense is reported at 0.6862 on CIFAR-10 under IPM — [Table 2](https://arxiv.org/html/2410.17431v1)
- The authors attribute the failure to distribution shift between the simulated and the real environment — [Appendix D](https://arxiv.org/html/2410.17431v1)
- Simulation quality mattered: with 100 / 60 / 20 root samples on MNIST, accuracy was 0.8951 / 0.8547 / 0.6902 — [Table 7](https://arxiv.org/html/2410.17431v1)
- The simulated game used 10 clients versus 100 in deployment, so client count also shifted — [appendix](https://arxiv.org/html/2410.17431v1)

**Shadow-training analogue with real transfer numbers: MNTD** (Xu, Wang, Li, Borisov, Gunter, Li, IEEE S&P 2021) [HTML-x]. It classifies whole models as Trojaned or not, outside FL.
- Scale: 2,048 Trojaned + 2,048 benign shadow models, plus 256 + 256 for validation — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137)
- Training data swapped from CIFAR-10 to TinyImageNet: AUC 91.95% → 83.41% (modification attack) and 95.45% → 93.78% (blending) — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137)
- MNIST swapped to USPS: 99.77% → 98.82% and 99.99% → 99.57% — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137)
- The ten TinyImageNet classes were hand-picked to correspond to CIFAR-10 labels, so this is a friendly transfer — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137)

**Learned-optimizer analogue: Celo** (Moudgil, Knyazev, Lajoie, Belilovsky, arXiv 2025) [HTML-x].
- Meta-trained on only four small image tasks (MNIST, Fashion-MNIST, SVHN, CIFAR-10; 8x8 images, small MLP) in under 24 hours on one RTX8000, then tested on 17 unseen tasks — [Celo](https://arxiv.org/html/2501.12670v2)
- Random task rescaling (τ log-uniform in 0.001–1000) raised the aggregate score from 1.07 to 1.20 — [Celo](https://arxiv.org/html/2501.12670v2)
- Single-stage training was reported to overfit quickly to the meta-training tasks — [Celo](https://arxiv.org/html/2501.12670v2)

### Inferences
- The proposed test (freeze, change dataset, change FL system) is stricter than what these papers report. That makes it a possible contribution, but it also means there is no published success to lean on. "I found none" is not proof that none exists.
- The 0.1280 result concerns an RL *control policy* over aggregation parameters, not a classifier on scale-free features. It is a warning, not a prediction that a detector will fail.
- It does justify one cheap non-frozen variant: **label-free calibration** (per-round robust normalisation and a threshold re-fit on unlabelled target rounds). Report "strictly frozen" and "calibrated" separately.
- Celo suggests that randomising feature scale may matter more than adding datasets. The equivalent here is randomising learning rate, local steps, update norm and training stage.
- Use scale-free and dimension-free inputs (per-round ranks, median/MAD z-scores, cosines, norm ratios). Raw weights tie the detector to one architecture, as in Quan and Li 2020.

### Gaps
- Sibai's main paper returned HTTP 403. It is the closest published competitor, and its training-dataset split, architecture transfer and adaptive-attack numbers must be read by hand before any novelty claim.
- Pre-training wall-clock cost is not reported in the meta-Stackelberg text I read.
- The meta-Stackelberg Table 2 and Table 6 settings may not be identical, so treat 0.128 vs 0.686 as indicative.

## 2. Evidence on generalisation to unseen attacks, datasets, architectures, heterogeneity and attacker ratios

### Takeaway
Within one attack family, unseen variants transfer well (AUC ≥0.96). Evidence across *families* is thin in FL and discouraging in a neighbouring field. Unseen architectures and datasets cost roughly 2–10 AUC points or more in the best available analogue.

### Cited Findings
- **Unseen variant, same family.** Quan's detector trained on one trigger pattern and tested on another has AUC 0.96–0.98 off-diagonal versus 0.99–1.00 on-diagonal. This is on MNIST only, and all patterns are backdoors with model scaling — [Quan, Table IV](https://par.nsf.gov/servlets/purl/10411918) [PDF]
- **Unseen trigger shapes.** MNTD scores 96.73–99.93% AUC on MNIST and 89.38–97.57% on CIFAR-10, so the harder dataset loses more — [MNTD, Table V](https://ar5iv.labs.arxiv.org/html/1910.03137) [HTML-x]
- **Unseen architecture.** MNTD leave-one-structure-out AUC is 81.25% (ResNet-18), 83.98% (ResNet-50), 89.84% (DenseNet-121), 82.03% (DenseNet-169), 87.89% (MobileNet v2), 85.94% (GoogLeNet) — [MNTD, Table VIII](https://ar5iv.labs.arxiv.org/html/1910.03137) [HTML-x]
- **Unseen attack family, RL defenses.** Meta-SG, pre-trained on RL attacks, adapts quickly to an unseen LMP attack. Meta-RL, pre-trained on fixed attacks, adapts slowly or not at all to the RL attack. Both use online adaptation — [meta-Stackelberg, Fig. 2](https://arxiv.org/html/2410.17431v1) [HTML-x]
- **Leave-attack-out in network intrusion detection (analogy only).** Recall of a supervised MLP fell from 0.9036 on a mixed test set to 0.1750 on three held-out attacks, and a CNN from 0.9010 to 0.1954. The benign-only LOF stayed at 0.8341 → 0.8370, but with low accuracy (0.6087 on the unknown set) — [Xu & Liu, 2025 preprint](https://arxiv.org/html/2506.19877v2) [HTML-x]
- **Non-IID level.** For FedGuard, GTSRB accuracy was 97.79% IID versus 87.27% at Dirichlet α=0.01, against 99.18% for attack-free FedAvg in the non-IID case — [FedGuard](https://arxiv.org/html/2508.00636v1) [HTML-x]
- The GAN-based defense of Zafar et al. holds about 0.88 on CIFAR-10 at α=100 but about 0.62–0.71 at α=0.1 — [Zafar et al.](https://arxiv.org/html/2503.20884v3) [HTML-x]
- **Attacker ratio.** Meta-RL was pre-trained on 5–50% malicious and tested on 20–40%, which is interpolation inside the training range, not extrapolation — [meta-Stackelberg, Fig. 4](https://arxiv.org/html/2410.17431v1) [HTML-x]

### Inferences
- "Unseen attack" must be defined by **family**, not by parameter. ALIE at z=0.5 versus z=1.0 is not held out. Min-Max versus Min-Sum is close to the same attack. IPM and sign-flip both send a negatively scaled direction, so leaving out only one of them leaks.
- Suggested families (proposal): (A) ALIE; (B) IPM + sign-flip; (C) Min-Max + Min-Sum; (D) label-flip. On-off and delayed onset are **schedules** that apply to any family, not families of their own.
- A one-class (benign-only) scorer is a required baseline, because it may beat the supervised detector exactly on unseen attacks.
- Expect label-flip to be the weakest family under strong label skew, because a label-flipped update can look like an honest client with unusual classes. This is a hypothesis to test.

### Gaps
- No FL paper I read reports leave-one-attack-*family*-out detection across ALIE / IPM / Min-Max / label-flip with a frozen classifier.
- No FL paper I read isolates the effect of Dirichlet α shift on a *trained* detector.

## 3. Source datasets for a CIFAR-100 target, overlap, and compute

### Takeaway
Start with **CIFAR-10 + FEMNIST** and domain randomisation. Add SVHN only if leave-one-dataset-out shows a large gap. CIFAR-10 alone is not a credible transfer claim. Skip Fashion-MNIST, and keep Tiny-ImageNet (or SVHN) as a second *target*, not a source.

### Cited Findings
- CIFAR-10 and CIFAR-100 are both labelled subsets of the same 80 Million Tiny Images collection. CIFAR-100 has 600 images per class against 6,000 for CIFAR-10 — [CIFAR page](https://cave.cs.toronto.edu/kriz/cifar.html)
- 3.3% of CIFAR-10 and 10% of CIFAR-100 test images have near-duplicates in their *own* training set — [Barz & Denzler, arXiv 1902.00423](https://arxiv.org/abs/1902.00423) [ABS]
- MNIST is called "intrinsically robust": the Trim attack with 20% malicious clients only reduced accuracy from 98.7% to 96.7%. FEMNIST and CIFAR-10 exposed failures that MNIST and Fashion-MNIST hid — [Khan et al., IEEE SPW 2023](https://par.nsf.gov/servlets/purl/10461810) [PDF]
- FEMNIST has 62 classes and 3,400 natural writers (clients) — [Khan et al.](https://par.nsf.gov/servlets/purl/10461810) [PDF]
- TinyImageNet shadow data transferred to CIFAR-10 at 83–94% AUC in MNTD — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137) [HTML-x]
- DomainBed argues that a domain-generalisation method is incomplete without a stated model-selection rule — [Gulrajani & Lopez-Paz, 2020](https://arxiv.org/abs/2007.01434) [ABS]
- **[LOCAL] run time.** In this repository's job JSONs under `results/`, FedAvg with ResNet-9, 15 clients and 3 local steps has a median of 259 s for 25 rounds (n=20) and 306 s for 30 rounds (n=51) on CIFAR-100. FEMNIST takes 349 s for 25 rounds (n=15). I did not verify which GPU produced these.

### Inferences

| Option | What it tests | Overlap / realism concern | Cost (about 5 min/run) | Verdict (proposal) |
|---|---|---|---|---|
| CIFAR-10 only | Change of class count and FL system | Same image source as CIFAR-100; leave-one-dataset-out impossible | 1x | Pilot and debugging only |
| CIFAR-10 + FEMNIST | Colour objects vs greyscale characters; 10 vs 62 classes; artificial vs natural clients | Two domains give only a weak estimate of between-domain variance | 2x | **Default** |
| + SVHN | Third visual domain, 10 classes, different imagery | Easy task, few classes | 3x | Add if the two-way gap is large |
| + Fashion-MNIST | Little beyond FEMNIST | Easy task; weak attacks barely matter | 4x | Skip |
| + Tiny-ImageNet | Many classes (200), close to the CIFAR-100 regime | Semantic class overlap with CIFAR-100; 64x64 images unless resized | Higher | Keep as second held-out target |

- The overlap risk for CIFAR-10 → CIFAR-100 is **not** label leakage, because the detector never sees images or labels. The risk is an over-strong claim: they share image statistics, so success shows transfer to a different *task*, not a different *visual domain*. A second target fixes this cheaply.
- The larger shift is probably the number of classes and the per-class sample count, which change label-skew geometry. FEMNIST (62 classes) covers this better than SVHN or Fashion-MNIST.
- Two datasets with wide randomisation should be preferred to five datasets with fixed settings. This follows from Celo by analogy and is not shown for FL.
- Budget: at 5 min/run on two GPUs, about 24 runs per hour if each GPU runs one job. If T4s are 2x slower than the logged hardware, halve that. Feature logging, larger local epochs and full shadow simulation all add cost, so time 3 runs first.

### Gaps
- I found no FL study of how many source datasets a detector needs. "Two, then three" is a judgement.
- I did not check for image duplicates between Tiny-ImageNet and CIFAR-100.

## 4. Generative or adversarially trained approaches (phase 2)

### Takeaway
Published evidence does not yet show that a learned generator of malicious updates beats a diverse set of formula-based attacks for training an FL detector. RL attackers are the strongest evidence that *adaptive* simulation finds weaknesses fixed attacks miss. Reported instability means phase 2 should be gated on phase 1 success.

### Cited Findings
- **RL attack simulation.** Li, Sun, Zheng (NeurIPS 2022) learn an attack policy in a simulated FL environment and report that it outperforms existing hand-crafted attacks — [paper](https://papers.neurips.cc/paper_files/paper/2022/file/e2ef0cae667dbe9bfdbcaed1bd91807b-Paper-Conference.pdf) [PDF, selected passages]
- The same paper says longer training usually helps "although the training process is not stable" — [paper](https://papers.neurips.cc/paper_files/paper/2022/file/e2ef0cae667dbe9bfdbcaed1bd91807b-Paper-Conference.pdf) [PDF]
- **Training the defense against learned attackers.** Pre-training on RL attacks (meta-SG) gave better robustness to RL attacks than pre-training on fixed attacks (meta-RL). A variant that also saw the LMP attack in pre-training (meta-SG plus) was only slightly better against LMP than meta-SG, which never saw it. So strong simulated attackers may substitute for seeing each attack, at least with online adaptation — [meta-Stackelberg, Section IV and Appendix D](https://arxiv.org/html/2410.17431v1) [PDF]
- **Adversarially trained detector.** Quan combines adversarial training with random detector ensembles. At round 100 under an adaptive attacker, AUC moved 0.990 → 0.964 (CIFAR-10), 0.980 → 0.921 (SVHN), 0.955 → 0.941 (MNIST). The authors say a much stronger attacker that targets only the detector remains open — [Quan, Table III](https://par.nsf.gov/servlets/purl/10411918) [PDF]
- **Adversarially trained aggregator.** DeepSet with trimmed mean reports worst-case accuracy of 49.6% versus 44.9% for the best baseline on CIFAR-100 (17 clients, 4 malicious, α=0.5). This is federated *inference* — [Dhasade et al.](https://arxiv.org/html/2510.00310v2) [HTML-x]
- **GAN used for validation data, not for attack generation.** Zafar, Teixeira, Toor train a cGAN from the global model and score clients on synthetic data. Results are strong near IID, erratic at α=0.1 (Fashion-MNIST 0.10 even with no attack for one variant), and adaptive attackers are left as future work — [Zafar et al.](https://arxiv.org/html/2503.20884v3) [HTML-x]
- **Randomised broad attack distribution instead of a generator.** MNTD samples Trojan settings from a wide hand-written distribution ("jumbo learning") with no GAN. MNTD-robust under adaptive attack ranges from 75.60% (CIFAR-10 blending) to 97.27% AUC — [MNTD, Table IX](https://ar5iv.labs.arxiv.org/html/1910.03137) [HTML-x]

### Inferences
- The best-value intermediate step ("phase 1.5") is **randomised formula attacks**: sample strength, direction, participating fraction, schedule and mixtures per run. It is stable, cheap and labelled by construction.
- A generator can produce samples that fool the detector but do not harm the FL model. Such samples are noise labelled as attacks and will raise false positives. Every generated sample used in training should pass a **harm check** (it degrades validation accuracy in simulation above a set margin).
- Evaluate phase 2 only against a held-out attack family and an attacker not used in generator training. Improvement on the generator's own samples is circular.
- Phase 2 passes only if it beats phase 1.5 with the same number of simulated runs (proposal).

### Gaps
- My searches found no paper comparing "formula attacks only" with "formula + GAN/VAE-generated malicious updates" as training sets for an FL detector. That ablation looks open, but the search was limited.

## 5. Evaluation pitfalls and the checklist that follows

### Takeaway
Two systematic reviews of 50 FL defense papers each find easy datasets, IID splits and naive attacks to be common. An adaptive attacker drove a published detector (FLDetector) to miss most malicious clients. An adaptive test is mandatory, not optional.

### Cited Findings
**Khan, Shejwalkar, Houmansadr, Anwar (IEEE SPW 2023) and the extended version, Khan et al., "Decoding FL Defenses" (arXiv 2502.05211, 2025)** [PDF both]
- 30% of the works rely mainly or only on MNIST; about 50% use IID data; about 40% use slow FedSGD-type training; about 40% test only naive attacks — [SPW](https://par.nsf.gov/servlets/purl/10461810), [Decoding](https://arxiv.org/pdf/2502.05211)
- Only 24% use the cross-device setting, and only 4% address per-client performance — [Decoding](https://arxiv.org/pdf/2502.05211)
- An adaptive attack on FLDetector gave FNR = 1 on FEMNIST in every setting tested. On CIFAR-10 with FedAvg and 20% malicious clients, FNR was 0.67 and FPR 0.17 — [Decoding, Table 3](https://arxiv.org/pdf/2502.05211)
- Detection errors hurt learning: for FedRecover on FEMNIST, at FPR = FNR = 0.5, accuracy was 59% against 82% achievable — [SPW](https://par.nsf.gov/servlets/purl/10461810)
- Recommendations: strong FL baselines, tasks of varying difficulty, realistic heterogeneity, strong and adaptive attacks — [SPW](https://par.nsf.gov/servlets/purl/10461810)

**Shejwalkar, Houmansadr, Kairouz, Ramage, "Back to the Drawing Board" (IEEE S&P 2022)** [PDF]
- They argue practical cross-device ratios are ≤0.1% for data poisoning and ≤0.01% for model poisoning, against the 25–50% assumed elsewhere — [paper, Table III](https://arxiv.org/pdf/2108.10241)
- For cross-silo FL (2–100 clients) they consider data poisoning the practical threat, not model poisoning — [paper, Table III](https://arxiv.org/pdf/2108.10241)
- Simple norm bounding is a strong baseline — [paper](https://arxiv.org/pdf/2108.10241)

**Arp et al., "Dos and Don'ts of ML in Computer Security" (USENIX Security 2022)** [PDF]
- All 30 reviewed security papers have at least three pitfalls, and data snooping is present in 57% — [paper](https://mlsec.tu-berlin.de/docs/2022-sec.pdf)
- With a 1:100 class ratio, 99% TPR at 1% FPR still means 100 false positives per 99 true positives. MCC and precision-recall are preferred when the minority class matters — [paper](https://mlsec.tu-berlin.de/docs/2022-sec.pdf)

### Inferences
- With 15–20 clients this is a **cross-silo** setting. One attacker is already 5–7%, so production cross-device ratios cannot be represented. State this, and include one- and two-attacker cases alongside 20–30%. Label-flip is the most defensible threat here under the S&P 2022 argument.
- **Adaptive evaluation, described at the level needed to test the defense.** Report three knowledge levels: (i) unaware; (ii) knows the feature list but not the weights; (iii) full access to the frozen detector and threshold. At level iii, constrain standard attacks so that their detector score stays below threshold, and plot **remaining damage versus detection rate** instead of one number. Also test evasion by timing (on-off below the memory length) and by reputation building before onset.
- The meaningful outcome under an adaptive attacker is how much damage is still possible, not AUC alone. A detector that forces the attacker to be nearly harmless has succeeded even at low AUC.

**Checklist (proposal, derived from the sources above)**
1. At least one hard target (CIFAR-100) and one extra held-out target.
2. Non-IID Dirichlet at several α, including values outside the training range.
3. Baselines: no defense, coordinate median or trimmed mean, Multi-Krum, norm bounding, FLTrust if root data is allowed, FLDetector (history-based), and the best **single hand-crafted feature** with a tuned threshold.
4. An oracle that removes the true attackers, as the upper bound.
5. A no-attack condition for every defense, with clean-accuracy cost and honest-client exclusion rate.
6. Attack potency check: an attack that does not hurt undefended FedAvg cannot count as "defended".
7. Attacks outside the training families, plus the adaptive levels above.
8. Attacker ratios including 0, 1 client, and a ratio above the training range.
9. Threshold fixed on source data. Report TPR at that threshold, FPR, MCC and PR-AUC, not only AUROC.
10. Per-client results (bottom 10% accuracy), since false positives fall on skewed honest clients.
11. Confidence intervals across runs, not across client-rounds.
12. State the server's extra knowledge (root data, individual updates). Individual-update inspection conflicts with secure aggregation.

### Gaps
- The 2023 and 2025 review papers share authors and the same 50-paper survey size, so they are not independent confirmation.

## 6. Splits, number of runs, and labels for on-off attackers

### Takeaway
Split by whole FL run, grouped by partition seed, then by attack family and dataset. Keep two separate labels: "this update was manipulated in this round" and "this client is compromised". Score them with separate heads or separate metrics.

### Cited Findings
- Arp et al. advise keeping test data separate until the final evaluation and accounting for temporal dependencies when splitting. They also list label inaccuracy and spurious correlations as pitfalls — [Arp et al.](https://mlsec.tu-berlin.de/docs/2022-sec.pdf) [PDF]
- On-off multi-shot attacks (OMBA) alternate honest and malicious rounds. In that study, three attackers with five shots and an off interval of 3 raised attack success to 92% on MNIST, and backdoored updates had cosine similarity close to benign ones (high p-values) — [Zeng, Zhou, Wu, Cai, SRDS 2022](https://zenghui9977.github.io/pubs/2022srds.pdf) [PDF]
- Their defense separates **attack-round** identification (80% accuracy) from **attacker** identification (50%), showing these are different problems with different difficulty — [SRDS 2022](https://zenghui9977.github.io/pubs/2022srds.pdf) [PDF]
- FLDetector flags clients by inconsistency across iterations, and MUD-HoG uses long and short gradient histories. Both are client-level decisions built from round-level evidence — [FLDetector, KDD 2022](https://arxiv.org/abs/2207.09209) [ABS]; [MUD-HoG, ESORICS 2022](https://arxiv.org/pdf/2208.10273) [ABS]
- Shadow-training scale elsewhere: 4,096 shadow models (MNTD), 100 shadow models (FedGuard) — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137), [FedGuard](https://arxiv.org/html/2508.00636v1) [HTML-x]

### Inferences

**Why random client-round splits leak.** Client-rounds in one run share the global model trajectory, the partition, the attacker identity and the attack parameters. Neighbouring rounds are near-duplicates. A random split measures memorisation of a run. The independent unit is the **run**, or more strictly the **partition seed**, because a clean run and its attacked twin share honest clients.

**Split hierarchy (proposal)**
1. Group key = (dataset, partition/init seed). All runs with the same key stay in one fold.
2. Inner loop: grouped CV for hyper-parameters and the threshold.
3. Leave-one-attack-family-out (4 folds).
4. Leave-one-dataset-out between sources. This is the **only** signal used to decide whether the detector is ready.
5. CIFAR-100 is opened once, after weights, features, normalisation and threshold are hashed and written down. Features already explored on CIFAR-100 in earlier pilots count as snooping: disclose this, and treat a second target (SVHN or Tiny-ImageNet) as the truly untouched test.

**Shortcuts to remove**
- Randomise which client index is malicious, the onset round, the ratio, and the data size of attackers.
- Never feed client id, round number as a raw integer, attack name, or dataset id.
- Use matched twins: the same seed with and without the attack, so that the detector cannot learn "odd partition = attack".
- Colluding attackers send identical vectors in simple ALIE / IPM / Min-Max code. A detector may learn "duplicates" only. Include a small-jitter variant and report a run with the duplicate-similarity feature removed.
- Include logs from **defended** trajectories, not only FedAvg. Once the detector filters clients, the global model moves differently from the training logs.

**Labels (proposal)**

| Label | Definition | Use |
|---|---|---|
| `a[i,t]` action | 1 if the submitted update or its training labels were altered in round t | Round head: training target and main metric |
| `c[i]` client | 1 if controlled by the attacker in this run | Client head: target only at/after first action |
| `onset[i]` | First round with a=1 | Detection delay, pre-onset false alarms |
| `d[i,t]` strength | Relative distance between the submitted update and the honest update the same client would have sent (simulator only) | Analysis, optional sample weight; never an input |

- Honest rounds of an on-off attacker: `a=0` for the round head. Calling them malicious teaches the detector to flag honest behaviour.
- For the client head, mask rounds before onset. Before onset nothing distinguishes the client, so a "miss" there is not an error.
- After onset, an honest-looking round of a compromised client keeps `c=1`, and the head may use history. Report this as *memory* performance, separately from round-level detection.
- Rounds with `a=1` but near-zero `d` (for example, ALIE with tiny strength) should stay in the test set and be reported by strength bin. Deleting them from the test inflates results.
- Pilot on-off grid: attack on 1, 3 or 5 rounds, off for 1, 3 or 5 rounds, random phase.

**How many runs.** Count runs, not rows.
- If 20 of 20 independent runs succeed, the exact one-sided 95% lower bound on the success rate is only 86%. For 12 of 12 it is 78%, and for 40 of 40 it is 93% (own calculation, 0.05^(1/n)).
- False alarms: 16 clients with 12 honest over 30 rounds gives 360 honest client-rounds per run. A 5% FPR means 18 wrongful exclusions per run; 1% means about 4 (own arithmetic). A round-level FPR near 1%, or temporal smoothing, is therefore needed for hard exclusion. Down-weighting is safer than removal.
- Sensible scale (proposal): 80–150 source runs for a small model (logistic regression, gradient boosting, small GRU). Plot a learning curve at 25 / 50 / 100% of runs. If held-out-family AUROC is still rising at 100%, add runs; if flat, add diversity.

### Gaps
- I found no FL paper that gives a sample-size analysis for detector training, or that states a labelling rule for the honest rounds of on-off attackers. The table above is my proposal.

## 7. Recommended smallest protocol with go/no-go criteria

### Takeaway
About 84 source runs, a small interpretable detector, and three cheap gates on source data before CIFAR-100 is touched. Stop if the detector does not beat the best single hand-crafted feature. All thresholds below are proposals anchored loosely on the cited numbers.

### Cited Findings
- Anchors: MNTD's dataset swap cost up to about 8.5 AUC points, and unseen architectures landed at 81–90% AUC — [MNTD](https://ar5iv.labs.arxiv.org/html/1910.03137) [HTML-x]
- Anchor: a frozen simulated policy without adaptation collapsed to 0.1280 on CIFAR-10 — [meta-Stackelberg, Table 6](https://arxiv.org/html/2410.17431v1) [PDF]
- Anchor: an adaptive attacker defeated FLDetector — [Decoding, Table 3](https://arxiv.org/pdf/2502.05211) [PDF]

### Inferences

**Stage A — source simulation (84 runs, about 7 GPU-hours at 5 min/run, about 3.5 h on two GPUs)**
- 2 datasets (CIFAR-10, FEMNIST) × 6 partition seeds × 7 conditions: clean, ALIE, IPM, sign-flip, Min-Max, Min-Sum, label-flip.
- Randomised per seed group: Dirichlet α in [0.1, 1] (natural writers for part of FEMNIST), 12–24 clients, learning rate, local steps. Twins in a group share these.
- Randomised per attacked run: attacker count from 1 to 30%, attack strength, schedule (always-on / on-off / delayed).
- Log per client-round: scale-free features, `a`, `c`, onset, `d`, and the global validation curve. Keep raw updates for a few runs only.
- Models in order: best single feature, logistic regression, gradient boosting, small GRU. A benign-only one-class scorer is also required.

**Stage B — gates on source data only**

| Gate | Test | GO | NO-GO action |
|---|---|---|---|
| G0 potency | Undefended FedAvg loses ≥3 points under the attack | ≥4 of 6 attacks potent | Raise strength or rounds; do not train on harmless attacks |
| G1 signal | Grouped CV, seen families | AUROC ≥0.90 | Features are inadequate: fix them before anything else |
| G2 unseen family | Leave-one-family-out | Mean AUROC ≥0.80, no family <0.65 | Restrict the claim to known families, or use the one-class scorer |
| G3 unseen dataset | Train on one source, test on the other, both ways | AUROC drop ≤0.10, and beats the best single feature by ≥0.03 with run-bootstrap CI above 0 | Add SVHN and scale randomisation once; if it still fails, use the hand-crafted score |

**Stage C — frozen target test on CIFAR-100, ResNet-9**
- *C1 passive scoring* (FedAvg runs, no filtering): 5 new seeds × 7 conditions = 35 runs, about 3 GPU-hours.
- *C2 closed loop*: 5 seeds × 7 conditions × 4 arms (strong robust baseline, best single feature, detector, oracle) = 140 runs, about 12 GPU-hours. The undefended FedAvg arm is already in C1.
- *C3 adaptive*: 5 seeds × 3 knowledge levels on the best detector, and the same on the strongest baseline = 30 runs.
- Total for all stages is about 290 runs, roughly 24 GPU-hours or 12 hours on two GPUs at the logged speed. Double it as a safety margin for slower GPUs and overhead.

| Gate | GO | NO-GO |
|---|---|---|
| G4 frozen detection | AUROC ≥0.80 and, at the source-fixed threshold, FPR ≤5% and TPR ≥50% on potent attacks | If AUROC is fine but FPR is off, only calibration failed: report it and test label-free calibration. If AUROC <0.70, transfer failed |
| G5 clean cost | Clean accuracy loss ≤1 point, and bottom-10% client accuracy loss ≤2 points | Switch from exclusion to down-weighting |
| G6 usefulness | Mean attacked accuracy ≥2 points above the strongest baseline, paired by seed, CI above 0, and ≥50% of the gap to the oracle closed | Detector is not worth its complexity |
| G7 adaptive | Accuracy under the level-iii attacker not below the strongest robust baseline | Use the detector only together with a robust aggregator, and state the limit |

**Phase 2 entry rule.** Start a learned generator only if G1 passes, G2 is the main weakness, and randomised formula attacks have already been tried. Keep it only if it raises held-out-family AUROC by ≥0.03 at an equal run budget without raising clean FPR.

**What can be claimed if everything passes.** "A detector trained only on simulated CIFAR-10 and FEMNIST runs, frozen, transferred to CIFAR-100 under these attacks, ratios and architecture." It would not support "dataset-agnostic" or "robust to unknown attacks". Architecture transfer needs its own test, for example a train on ResNet-9 and test on MobileNet pair.

**Cheapest first step.** 3 seeds × 7 conditions on CIFAR-10 only (21 runs, about 2 GPU-hours) to check G0 and G1 and to time the pipeline.

### Gaps
- All gate thresholds are engineering judgement, not published standards. Fix them in writing before Stage C.
- With 5 target seeds, only large effects are detectable. If G6 lands between 1 and 3 points, add seeds before concluding.
- Run-time figures come from local logs without verified hardware, so time a T4 before committing to the budget.
