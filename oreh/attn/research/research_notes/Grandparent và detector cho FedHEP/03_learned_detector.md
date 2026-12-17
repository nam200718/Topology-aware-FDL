# Learned detectors and aggregators over FL client updates (input for a set-attention detector)

**Access labels on sources**
- `[text]`: I read the relevant method/results passages in the paper's own text.
- `[page-summary]`: the full-text HTML was opened through a fetch tool that returned a summary. I did not read the text line by line, and long pages were cut at 100,000 characters. Re-check numbers before quoting them in a paper.
- `[abstract]`: abstract or record page only.
- `[snippet]`: search-engine excerpt only; the page was not opened.

`Inference` marks my own reasoning. It is not a claim of any source.

## Q1. Which papers learn a detector or aggregator over client updates?

### Takeaway
Learned detection is not new. Offline-trained, server-side neural detectors have existed since 2020 (VAE), 2021 (attention over clients) and 2022 (supervised MLP trained on simulated attacks). Most take raw or projected parameters, so they are tied to one model architecture. Most were tested on easy attacks (sign-flip, noise, backdoor), not on ALIE, Min-Max or Min-Sum.

### Cited Findings

**Summary table** (details and sources below)

| Work | Input per client | Model | Loss / training data | Output | Frozen? |
|---|---|---|---|---|---|
| Ji et al., IJCAI 2019 | Raw gradients, coordinate-wise rescaled; ARNN adds loss on public data | 2-layer LSTM/GRU, 20 units | Task loss over the trajectory (BPTT) | New global model, no client score | Yes |
| Li et al., 2020 | Random coordinate sample ("surrogate vector") | VAE, 2x500 hidden, latent 100 | Reconstruction; centralised training on public/test data | Reconstruction error, cut at round mean | Yes |
| **Wan & Chen (AAA), 2021** | Layer-wise PCA of updates | Attention: robust centre = query, clients = keys | L1 to true benign mean; simulated FL on server test set | Softmax weight, truncated at eps/n | Yes |
| Quan et al., ICPR 2022 | Weights of one conv layer | MLP [256,128,128,2] | Supervised benign/malicious; 5% held-out data, simulated backdoors | Benign/malicious class | Yes |
| G2uardFL, 2023 | 19 model-wise + 29 per-layer statistics | 2-layer GCN graph autoencoder | Edge BCE + clustering KL | Cluster, then filter | Unclear |
| Meta-Stackelberg, 2024 | Global model weights as state | RL / meta-RL policy | RL in simulated FL | Parameters of robust aggregation | No, adapts online |
| OptiGradTrust, 2025 | 6 statistics + gradient chunks | Transformer inside one client's gradient + Double DQN | Needs clean server validation set | Trust bin 0, 0.2, ..., 1 | No |
| FLAD, TDSC 2025 | Gradients | Feature-extraction networks + DBSCAN | Small clean dataset | Remove / keep | Not determined |
| FedStrategist, 2025 | 3 round-level statistics | LinUCB bandit | Online reward on server validation set | Choice of FedAvg / Median / Krum | No |
| FedLAW, ICLR 2026 | Gradients and losses | None; weights are decision variables | Alternating minimisation | Weight on sparse capped simplex | No, per-task |
| Robust Federated Inference, 2025 | Client *prediction* vectors, not updates | DeepSet | Cross-entropy + adversarial training | Class distribution | Yes |

**Ji et al. 2019, "Learning to Learn Gradient Aggregation by Gradient Descent", IJCAI 2019** — [DOI 10.24963/ijcai.2019/363](https://www.ijcai.org/proceedings/2019/363) `[text]`, reference verified
- An RNN at the server maps all worker gradients and a hidden state to the next global model. Aggregator parameters are frozen before evaluation. — [paper PDF](https://www.ijcai.org/proceedings/2019/0363.pdf)
- 10 workers, MNIST and CIFAR-10, with 3/10 or 7/10 Byzantine. With 7/10 Byzantine, Krum and the plain RNN crash. The variant given extra loss values on public data outperforms Krum "by 43.14%". — [paper PDF](https://www.ijcai.org/proceedings/2019/0363.pdf)
- The authors credit the majority-Byzantine result to the extra loss information, i.e. to trusted data, not to the learned architecture. — [paper PDF](https://www.ijcai.org/proceedings/2019/0363.pdf)

**Li et al. 2020, "Learning to Detect Malicious Clients for Robust Federated Learning"** — [arXiv 2002.00211](https://arxiv.org/abs/2002.00211) `[text]`, reference verified
- The VAE is trained on weights collected from centralised training on each dataset's test data. One detector is trained per FL task. The threshold is the mean reconstruction error of the round, and clients above it are excluded. — [arXiv 2002.00211](https://arxiv.org/pdf/2002.00211)
- 100 clients per round; 30 or 50 attackers (untargeted), 20 or 30 (backdoor). Detection F1 on FEMNIST / MNIST / Sentiment140: additive noise 1.00/1.00/1.00, sign-flip 0.97/0.99/1.00, backdoor 0.87/1.00/0.93. — [arXiv 2002.00211, Table 1](https://arxiv.org/pdf/2002.00211)
- Attacks were additive noise, sign-flip and backdoor only. — [arXiv 2002.00211](https://arxiv.org/pdf/2002.00211)

**Wan & Chen 2021, "Robust Federated Learning with Attack-Adaptive Aggregation" (AAA)** — [arXiv 2102.05257](https://arxiv.org/abs/2102.05257) `[text]`, reference verified. Full detail in Q2 and Q7.

**Quan, Lee, Srivatsa, Srivastava 2022, "Enhancing Robustness in Federated Learning by Supervised Anomaly Detection", ICPR 2022** — [DOI 10.1109/ICPR56361.2022.9956655](https://par.nsf.gov/servlets/purl/10411918) `[text]`, reference verified
- The server holds 5% of the training data, trains benign and poisoned local models itself, then trains a four-layer MLP to separate them. Clients classified malicious are dropped. — [author copy](https://par.nsf.gov/servlets/purl/10411918)
- 100 clients, ResNet-18, CIFAR-10 / SVHN / MNIST, 20 attackers by default. AUC 0.96-1.00. Training on one trigger pattern and testing on another gives AUC 0.96-0.98. — [author copy, Tables II and IV](https://par.nsf.gov/servlets/purl/10411918)
- A white-box adaptive attacker lowers CIFAR-10 AUC from about 0.99 to about 0.96. The authors defend with adversarial training and a randomised detector ensemble. — [author copy, Table III](https://par.nsf.gov/servlets/purl/10411918)
- "Unseen attack" means an unseen *backdoor trigger*, not an unseen attack family. Untargeted attacks were not evaluated. The authors leave stronger detector-targeted attacks to future work. — [author copy](https://par.nsf.gov/servlets/purl/10411918)

**G2uardFL 2023** — [arXiv 2306.04984](https://ar5iv.labs.arxiv.org/html/2306.04984) `[page-summary]`
- Clients are graph nodes. Edges combine cosine similarity of weights and gaps in L2 norms. A two-layer GCN autoencoder gives 32-dimensional embeddings. Clusters feed filtering, plus a historical benign score per client. No attention is described. — [G2uardFL](https://ar5iv.labs.arxiv.org/html/2306.04984)
- 200 clients, 10 per round, 25% malicious by default; backdoor attacks only. CIFAR-10 ASR falls to 10.61% at 73.05% task accuracy. — [G2uardFL](https://ar5iv.labs.arxiv.org/html/2306.04984)

**Meta-Stackelberg defence 2024** — [arXiv 2410.17431](https://arxiv.org/html/2410.17431v1) `[page-summary]`
- The defence policy is pre-trained in a simulator (small root data plus generative models, RL-based attacks), then adapted online. The action is compressed to 3 dimensions that set the aggregation and post-training defence. — [arXiv 2410.17431](https://arxiv.org/html/2410.17431v1)
- 100 devices, 10% sampled, MNIST and CIFAR-10. Under IPM on CIFAR-10: accuracy 0.6862 against 0.1369 for FedAvg. DBA still reaches 0.2838 backdoor accuracy. — [arXiv 2410.17431, Table 2](https://arxiv.org/html/2410.17431v1)

**OptiGradTrust 2025** — [arXiv 2507.23638](https://arxiv.org/html/2507.23638v1) `[page-summary]`
- Six hand-crafted features per client: VAE reconstruction error, cosine to a server reference gradient, mean cosine to other clients, L2 norm, sign-consistency ratio, Shapley value. — [arXiv 2507.23638](https://arxiv.org/html/2507.23638v1)
- 10 clients, up to 30% malicious. Attacks: scaling, partial scaling, sign-flip, Gaussian noise, label-flip. No ALIE, IPM or Min-Max. — [arXiv 2507.23638](https://arxiv.org/html/2507.23638v1)
- Needs a clean 1,000-sample server set. — [arXiv 2507.23638](https://arxiv.org/html/2507.23638v1)

**FLAD, Tang et al. 2025, IEEE TDSC 22(4):3993-4009** — [DOI 10.1109/TDSC.2025.3542437](https://kar.kent.ac.uk/115395/) `[abstract]`, reference verified
- Neural networks learn gradient features from a small clean dataset; DBSCAN removes abnormal gradients. — [Kent repository record](https://kar.kent.ac.uk/115395/)

**FedStrategist 2025** — [arXiv 2507.14322](https://arxiv.org/html/2507.14322) `[page-summary]`
- A contextual bandit picks the aggregation rule from update-norm variance, mean pairwise cosine and mean-update norm. One dataset, 20 clients, 5 malicious. Under its norm-matched stealth attack the policy chose FedAvg 92-94% of the time. — [arXiv 2507.14322](https://arxiv.org/html/2507.14322)

**FedLAW: Parsa et al., "Byzantine-Robust Federated Learning with Learnable Aggregation Weights", ICLR 2026** — [arXiv 2511.03529](https://arxiv.org/abs/2511.03529) `[text]`
- Learns weights w jointly with the model, min over w and theta of sum_i w_i f_i(theta), with w on a sparse unit-capped simplex. This is optimisation during FL, not a trained detector. Needs two communication rounds per epoch and a sparsity level tied to the number of Byzantine clients. — [arXiv 2511.03529](https://arxiv.org/pdf/2511.03529)
- CIFAR-10, label-flip, q=0.6, 40% adversaries: 70.5% against 62.2% for the best baseline. — [arXiv 2511.03529](https://arxiv.org/pdf/2511.03529)

**"Robust Federated Inference" 2025** — [arXiv 2510.00310](https://arxiv.org/html/2510.00310v2) `[page-summary]`
- A permutation-invariant DeepSet, trained offline with adversarially perturbed clients and combined at test time with a robust mean of embeddings. 10-25 clients. Gains of 4.7 to 22.2 points over the strongest baseline. — [arXiv 2510.00310](https://arxiv.org/html/2510.00310v2)
- It aggregates client predictions at inference time. It neither scores clients nor processes model updates. — [arXiv 2510.00310](https://arxiv.org/html/2510.00310v2)

**Detectors that are data-driven but not a trained network**
- BayBFed (IEEE S&P 2023): hierarchical Beta-Bernoulli posterior plus a CRP-based clustering with Jensen divergence. Output is keep/discard, not a probability of maliciousness. — [arXiv 2301.09508](https://ar5iv.labs.arxiv.org/html/2301.09508) `[page-summary]`
- SafeFL 2025: scores each local model by its loss on a synthetic dataset built from the global-model trajectory. — [arXiv 2505.09110](https://arxiv.org/html/2505.09110v2) `[page-summary]`
- FLTracer 2023: PCA plus MAD on four feature groups, and a Kalman filter across rounds. — [arXiv 2310.13424](https://arxiv.org/html/2310.13424v1) `[page-summary]`

### Inferences
- Raw or projected parameters tie a detector to one architecture. Relational statistics remove that tie in principle; whether they transfer in practice has to be shown by leave-one-dataset-out and leave-one-architecture-out tests.
- Report "unseen attack family" separately from "unseen parameter of a known attack". Quan et al. shows how easily these get conflated.

### Gaps
- FLAD's network, loss and training set size were not read (abstract only).
- No opened paper trains a detector on many datasets and then freezes it for a new one, apart from the limited AAA transfer test (Q2).

## Q2. Which use attention across clients, and is it for robustness?

### Takeaway
AAA (2021) uses learned attention over clients explicitly as a robustness mechanism. It is robust-centre-to-client attention, not client-to-client self-attention. A 2025/2026 Padua master's thesis appears to use learned inter-client attention for trust scores, but it could not be opened. FedAMP uses attention for personalisation.

### Cited Findings
- **AAA mechanism** — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257) `[text]`
  - Start from the coordinate-wise median, q_0 = med({x_i}).
  - Score s_i = cos(Q(q_t), K(x_i)). Q and K are 2-layer ReLU MLPs; the value encoder is the identity.
  - Weight w_i = exp(c s_i) / sum_j exp(c s_j), then w_i is set to 0 if w_i < eps/n. Next estimate q_{t+1} = sum_i w_i x_i.
  - Values used: c = 10, eps = 0.5, T = 5. T = 1 is reported as already sufficient to reject attackers.
- **AAA as probability.** The paper *motivates* the term e^{c s_i}/e^c as a stand-in for p(x_i is benign | q_t). It cites Guo et al. 2017 for the temperature, but c is a hyperparameter chosen by a sweep on validation accuracy. I found no calibration metric (ECE, Brier, NLL) in the text. — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257)
- **AAA training.** FL is simulated with the server's test set under each attack, three runs per attack (two train, one validation), 500 epochs, L1 loss between the predicted and true benign mean. — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257)
- **AAA tests.** 10 clients, 0-4 attackers, Dirichlet 0.9; MNIST, CIFAR-10, Tiny-ImageNet, IMDb. Attacks: negated update, backdoor, label-flip (IMDb). No ALIE, IPM, Min-Max or Min-Sum. — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257)
- **AAA ablation (CIFAR-10 backdoor, average ASR).** FedAvg 79.07%, plain MLP 77.53%, no scale factor 61.41%, no truncation 15.92%, full model 7.94%. The MLP "overfitted a certain permutation of the clients". — [arXiv 2102.05257, Table 1](https://arxiv.org/pdf/2102.05257)
- **AAA transfer.** Trained on CIFAR-10 backdoors, tested on CIFAR-100, on 100 clients and on new trigger patterns. Transfer works better at lower attacker fractions, and the model becomes "less confident" at high fractions. — [arXiv 2102.05257, Sec. 5.6](https://arxiv.org/pdf/2102.05257)
- **Padua thesis.** Reza Sarkhosh, "Trust-Aware Client Scoring in Federated Learning via Contrastive Attention and Representation Clustering", University of Padua, 2025/2026. Search excerpts describe a "learnable inter-client attention module" that compares all clients' representation vectors to give trust scores, with clustering and a contrastive loss toward dominant clusters. — [record](https://thesis.unipd.it/handle/20.500.12608/109309) `[snippet]`; the [PDF](https://thesis.unipd.it/retrieve/96df1d7e-cb82-4cb4-bd32-3bcd694854c0/Sarkhosh_Reza.pdf) returned HTTP 403
- **OptiGradTrust.** Its transformer attends over 64 chunks of *one* client's gradient, not across clients. — [arXiv 2507.23638](https://arxiv.org/html/2507.23638v1) `[page-summary]`
- **FedAMP (Huang et al., AAAI 2021).** Attentive message passing makes similar clients collaborate more. The abstract claims personalisation and convergence, not robustness. — [arXiv 2007.03797](https://arxiv.org/abs/2007.03797) `[abstract]`
- **FeRA (2025).** "Attention" there refers to variance measures in representation space, not trainable attention. — [arXiv 2505.10297](https://arxiv.org/html/2505.10297v3) `[snippet]`
- **Set Transformer (Lee et al., ICML 2019)** is the standard reference for permutation-invariant attention on sets, with inducing points to cut quadratic cost. — [arXiv 1810.00825](https://arxiv.org/abs/1810.00825) `[abstract]`

### Inferences
- AAA's clients interact only through the shared centre q_t and the softmax. Self-attention can also model pairs and groups, which is what colluding ALIE, Min-Max and Sybil attackers create. If near-duplicate similarity is already an input feature, self-attention may add little. A DeepSet with the same features is the ablation that decides this.
- Attention also lets attackers influence the scores of honest clients, because their tokens are context for everyone. Test for "framing": malicious tokens optimised to raise p_i for a chosen honest client.
- AAA's softmax weights sum to 1 across the round, so they are relative. A sigmoid per client can say "nobody is malicious". That is a real functional difference.

### Gaps
- Thesis method, data and results are unknown beyond excerpts. Read it manually before any novelty statement.
- Whether FedAMP-style attention resists poisoning was not examined.

## Q3. Which relational features discriminate, and where do they fail?

### Takeaway
No single feature covers all attacks. Sign statistics catch ALIE where distance and cosine do not, but are weak on sign-flip for ResNet-18. Pairwise similarity catches colluders but not single attackers. Density- or centre-based features fail under strong non-IID skew.

### Cited Findings
- **Norm ratio, sign proportions, cosine (SignGuard)** — [arXiv 2109.05872](https://ar5iv.labs.arxiv.org/html/2109.05872) `[page-summary]`
  - Keeps clients with norm / median norm in [0.1, 3.0], then clusters on the fractions of positive, zero and negative signs. 50 clients, 20% Byzantine.
  - It shows that an ALIE gradient can be closer to the true mean, and have higher cosine, than some honest gradients. Distance and cosine alone are therefore unreliable against ALIE; the sign distribution still shifts.
  - CIFAR-10 accuracy for SignGuard / DnC / Multi-Krum: LIE 92.93 / 47.37 / 42.58; Min-Max 92.56 / 52.94 / 21.17; Min-Sum 92.47 / 35.36 / 38.24; sign-flip 88.61 / 84.76 / 92.36.
  - Weak spot: under sign-flip on ResNet-18, plain SignGuard still admits 0.391 of malicious gradients. Adding cosine (SignGuard-Sim) cuts this to 0.098.
- **Sign statistics can be evaded.** The later ScaleSign attack reports up to 98.23% success against SignGuard. — [IEEE TIFS 2025 record](https://ieeexplore.ieee.org/document/10942405) `[snippet]`
- **Pairwise similarity (FoolsGold)** — [arXiv 1808.04866](https://ar5iv.labs.arxiv.org/html/1808.04866) `[page-summary]`
  - Uses maximum cosine between clients' *summed historical* updates. Works against groups of Sybils; does not detect a single attacker.
  - Attackers who poison only when their mutual similarity is below a threshold can evade it, given enough Sybils.
- **Projection on the top singular vector (DnC)** — [NDSS 2021 author copy](https://par.nsf.gov/servlets/purl/10286354) `[text]`, reference verified
  - Outlier score s_i = <g_i - mu, v>^2, with v the top right singular vector of the centred, subsampled gradients.
  - On non-IID FEMNIST with an attacker who knows benign gradients, Min-Sum reduces accuracy from 86.6% to 7.3%. The authors say benign FEMNIST gradients "do not point in a single direction", so DnC cannot reliably separate attackers. Against attackers who do not know benign gradients, the maximum impact is 12.7%.
  - The impact of all tested attacks grows with the non-IID degree (Fig. 3).
- **Dense cluster = honest fails under skew (STRIKE, AAAI 2025).** Byzantine gradients hide inside a skewed dense group of honest gradients. On FEMNIST with DnC and 20% Byzantine, accuracy is 17.56% against about 75.40% for the next-best attack. — [arXiv 2502.04890](https://arxiv.org/html/2502.04890) `[page-summary]`
- **Temporal consistency (FLDetector, KDD 2022).** Scores the error between predicted and received updates over N = 10 rounds. Accuracy drops beyond an attack-dependent non-IID level. The method starts at round 50 and assumes all clients participate every round. — [arXiv 2207.09209](https://ar5iv.labs.arxiv.org/html/2207.09209) `[page-summary]`
- **Temporal consistency can be gamed (PoisonedFL).** An attacker that is consistent across rounds makes FLDetector label all malicious clients benign. Tailored sign-based and distance-based GMM detectors are also defeated once the attacker flips a few signs or adds noise. — [arXiv 2404.15611](https://arxiv.org/html/2404.15611) `[page-summary]`
- **Per-layer and rank features (FLTracer).** Signs, ranks among clients, classifier-layer weights and convolution anomalies. Reported non-IID average TPR/FPR on untargeted attacks: FLTracer 95.24/2.95, DnC 74.19/22.72, Multi-Krum 31.82/32.49. — [arXiv 2310.13424](https://arxiv.org/html/2310.13424v1) `[page-summary]`
- **Deviation per layer (AAA).** The learned importance concentrates on specific ResNet downsampling layers for backdoors. Layer-wise PCA makes hiding harder than whole-vector PCA by a factor of sqrt(L) in the authors' argument. — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257) `[text]`
- **Norm, sparsity, skewness, layer ratios (TinyGuard).** Median/MAD fingerprint distance, 50-150 clients. Reported only against noise, sign-flip, scaling and label-flip, with detection precision about 0.80. — [arXiv 2602.02615](https://arxiv.org/html/2602.02615) `[page-summary]`

**Map from attack to feature (my synthesis of the findings above)**

| Attack | Most useful evidence | Known failure |
|---|---|---|
| Sign-flip | Cosine to robust centre | Sign proportions nearly symmetric on ResNet-18 |
| ALIE | Sign proportions; near-duplicates among colluders | Distance and cosine to centre |
| Min-Max / Min-Sum | Sign proportions; top singular direction (IID) | Non-IID with attacker knowledge of benign gradients |
| IPM | No feature-level result found in the opened papers | Gap |
| Label-flip | Classifier-layer deviation | Looks like a label-skewed honest client (inference) |
| Single attacker | Centre- or norm-based features | Pairwise similarity |
| On-off | History | Single-round features see nothing in "off" rounds |

### Inferences
- **Feature gap:** the planned list (cosine to centre, norm ratio, near-duplicate similarity, per-layer deviation) omits sign proportions, which have the clearest published evidence against ALIE. Add them, or per-coordinate rank statistics.
- Near-duplicate similarity is fragile: small independent noise per attacker removes exact duplicates. Train with jittered colluders.
- A robust centre computed from the same round is itself attackable. Computing features against two centres (median and previous global update) exposes disagreement.
- "Dataset-independent" is a hypothesis. Ranges of cosine and norm ratio move with non-IID degree, local epochs and number of clients. Robust z-scores within a round (median/MAD) reduce this, but fail when attackers approach half the round.

### Gaps
- I found no opened paper that reports per-feature AUROC across ALIE, IPM, Min-Max, Min-Sum, sign-flip and label-flip under one protocol. This table would be a useful contribution by itself.

## Q4. How do scores become real probabilities?

### Takeaway
Among the opened FL detection papers, none reports calibration error for a per-client maliciousness probability. Standard tools exist, but temperature scaling alone cannot correct a shift in attacker prevalence, and within-round dependence breaks procedures that multiply or combine client scores as if independent.

### Cited Findings

**Platt and temperature scaling** — Guo et al. 2017, [arXiv 1706.04599](https://ar5iv.labs.arxiv.org/html/1706.04599) `[page-summary]`
- Platt: q = sigmoid(a z + b). Temperature: softmax(z / T). Both are fitted by negative log-likelihood on held-out data with the network fixed.
- ECE = sum_m (|B_m| / n) |acc(B_m) - conf(B_m)|.
- The paper assumes training, validation and test data come from the same distribution.

**Shift of the base rate (label shift)** — Saerens et al. 2002, [DOI 10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446) (reference verified, paper not opened); formulas as given in Alexandari et al., [arXiv 1901.06852](https://ar5iv.labs.arxiv.org/html/1901.06852) `[page-summary]`
- Correction: p_t(y|x) = [pi_t(y)/pi_s(y)] p_s(y|x) / sum_y' [pi_t(y')/pi_s(y')] p_s(y'|x).
- Unknown pi_t by EM: the E-step applies the correction with the current pi_t; the M-step sets pi_t(y) = (1/N) sum_k p_t(y|x_k).
- EM needs calibrated inputs. The authors find temperature scaling alone often leaves systematic bias. They recommend bias-corrected temperature scaling, softmax(z_i/T + b_i), and setting pi_s to the mean calibrated prediction on validation data.

**Shift of features**
- Ovadia et al. 2019 report that post-hoc calibration "does indeed fall short" under dataset shift. — [arXiv 1906.02530](https://arxiv.org/abs/1906.02530) `[abstract]`

**Conformal p-values** — Bates, Candès, Lei, Romano, Sesia, Annals of Statistics 2023, [arXiv 2104.08279](https://ar5iv.labs.arxiv.org/html/2104.08279) `[page-summary]`
- With a score s that is *low* for outliers and n benign calibration points: u(x) = (1 + #{i : s(X_i) <= s(x)}) / (n + 1).
- p-values that share a calibration set are dependent but PRDS, so Benjamini-Hochberg controls FDR at pi_0 * alpha. Fisher's combination test is invalid: nominal 5% error becomes about 20.5% when there are 3 test points per calibration point.
- The theorem requires test inliers to be independent of each other and of the calibration data.
- A conformal p-value bounds the benign false-positive rate. It is not P(malicious | x).

**In FL**
- Rob-FCP (ICML 2024) scores clients by distance to nearest neighbours and estimates the *number* of malicious clients by Gaussian likelihood. It protects federated conformal prediction, not model training. — [arXiv 2406.01960](https://arxiv.org/html/2406.01960v1) `[page-summary]`
- SD-CSFL (WACV 2026) uses synthetic calibration data, entropy-based nonconformity scores and percentile thresholds against gradient manipulation and backdoors. It outputs a filter. — [WACV page](https://wacv.thecvf.com/virtual/2026/poster/516) `[snippet]`; the paper PDF returned HTTP 403
- BayBFed computes a Bayesian posterior as an intermediate, then thresholds a divergence. — [arXiv 2301.09508](https://ar5iv.labs.arxiv.org/html/2301.09508) `[page-summary]`
- Trust-aware DQN (2025) keeps a recursive belief, b_t proportional to P(o_t | s_t) b_{t-1}. Its reported ROC-AUC is only 0.531, and calibration is not reported. — [arXiv 2510.01261](https://arxiv.org/html/2510.01261) `[page-summary]`

### Inferences
All items here are my derivations, not statements of the sources.
- **Binary form for the planned detector.** With logit z = w.h + b, training prevalence pi_s and deployment prevalence pi_t:
  logit p_t = z/T + b_cal + log[pi_t/(1-pi_t)] - log[pi_s/(1-pi_s)].
  Example: p = 0.90 at pi_s = 0.5 becomes 0.50 at pi_t = 0.1.
- **T alone cannot do this.** Dividing by T never moves the point z = 0, whereas a prevalence change is an additive shift. Fit T *and* a bias. If training uses a positive-class weight w_pos, also subtract log(w_pos).
- **Why prevalence matters.** At 5% prevalence, 95% TPR and 5% FPR, only half of all flags are correct: 0.0475 / (0.0475 + 0.0475).
- **The correction is only approximate for a set model.** The network sees the whole round X and may infer the attacker fraction from context. The exact rule acts on the joint label vector: P_t(y|X) is proportional to P_s(y|X) P_t(y)/P_s(y). Adjusting each client's logit separately treats labels as conditionally independent, and can double-count prevalence the network already inferred.
- **Within-round dependence.** Clients share the robust centre, attention context and a coordinated attacker.
  - sum_i p_i is still the correct expected number of attackers if marginals are calibrated.
  - Its variance is not sum_i p_i(1-p_i); covariance terms must be added.
  - Products such as prod_i (1-p_i) for "no attacker present" are not valid.
  - Resample whole rounds (better, whole FL runs) for confidence intervals, not single clients.
- **EM at test time is risky.** With 10-20 clients per round the M-step is noisy, and an attacker can influence the estimate. Use a long window and clip pi_t, or report decisions over a range of pi_t.
- **Evaluation to report:** ECE and Brier with round-clustered bootstrap; reliability curves per attack, per non-IID level and per prevalence (e.g. 0, 5, 10, 20, 40%); performance at zero attackers.
- **Wording:** without a known pi_t, call the output "a score calibrated at prevalence pi_s", not "the probability that client i is malicious".

### Gaps
- No source found that measures calibration of FL maliciousness scores under prevalence shift. This rests on a limited search (see search log).
- Saerens 2002 and Ovadia 2019 full texts were not read.

## Q5. Soft weighting, hard filtering, reputation and on-off attackers

### Takeaway
I found no clean comparison of (1 - p) weighting against hard filtering with the same detector. Some stateful schemes do use slow recovery and fast penalty, and RepuNet tests intermittent attackers directly. No opened paper uses the terms saturating counter or hysteresis for per-client exclusion.

### Cited Findings

**Instantaneous weighting**
- FLTrust weights by ReLU(cosine to a trusted update) after norm rescaling, so it mixes soft weights with a hard zero. — [arXiv 2012.13995](https://ar5iv.labs.arxiv.org/html/2012.13995) `[page-summary]`
- AAA's truncation step matters: removing the hard cut raises average ASR from 7.94% to 15.92%. The authors note a softmax weight never reaches 0, which is dangerous for large-norm updates. — [arXiv 2102.05257](https://arxiv.org/pdf/2102.05257) `[text]`

**Reputation and state**

| Scheme | Rule | Recovery | On-off evidence |
|---|---|---|---|
| RECESS | Score falls by alpha x fixed step when flagged; excluded at 0; weights = softmax(score) | Score rises only after e.g. 10 consecutive good rounds | Argued; adaptive attack test shows small accuracy effect |
| AGSD | Trust history rises with good index, falls otherwise; only clients with history > 0 aggregate | Yes, through later good rounds | Attackers clean for 30 rounds are penalised once they start |
| FLARE | +0.05 benign, -0.15 suspicious; weight by reputation; excluded below half the threshold | Yes, slow | "Adaptive" attacker, 70% benign / 30% attack |
| RepuNet (decentralised) | Weighted history; model rejected below 0.6 | Yes, re-evaluated every round | Intermittent variants tested |
| HRA | r <- rho r + (1-rho) phi(distance); weight r x phi | Yes, by momentum | Not tested; named as a possible weakness |
| FLAIR | R_t = mu R_{t-1} + W, mu = 0.99; softmax weights | Yes, by decay | Not established here |
| FPP | x penalty (<1) after a bad round, x recovery (>1) after a good round, capped at 1 | Yes | 12 clients only |

Sources: [RECESS, arXiv 2310.05431](https://arxiv.org/pdf/2310.05431) `[text]`; [AGSD, arXiv 2410.11205](https://arxiv.org/pdf/2410.11205) `[text]`; [FLARE, arXiv 2511.14715](https://arxiv.org/html/2511.14715v1) `[page-summary]`; [RepuNet, arXiv 2506.19892](https://arxiv.org/html/2506.19892v1) `[page-summary]`; [HRA, arXiv 2509.18044](https://arxiv.org/html/2509.18044v1) `[page-summary]`; [FLAIR, ASIACCS 2023](https://par.nsf.gov/servlets/purl/10492607) `[text]`, reference verified; [FPP, arXiv 2511.02797](https://arxiv.org/pdf/2511.02797) `[text]`

- RECESS delays rewards specifically so that attackers cannot regain trust by pausing. — [arXiv 2310.05431, Sec. 4.3.1](https://arxiv.org/pdf/2310.05431)
- RepuNet's authors report that some intermittent attacks let nodes regain influence too quickly. — [arXiv 2506.19892](https://arxiv.org/html/2506.19892v1)
- HRA's ablation (logistic regression, 10 clients, 70% malicious): combined 98.66%, anomaly score only 84.77%, reputation only 78.52%. Soft versus hard weighting was not isolated. — [arXiv 2509.18044](https://arxiv.org/html/2509.18044v1)
- FLARE's reputation does not rescue a weak detector: under ALIE at 20% attackers it reaches 29.3% accuracy on CIFAR-10. — [arXiv 2511.14715](https://arxiv.org/html/2511.14715v1)
- FLDetector removes flagged clients and restarts training, i.e. exclusion is permanent. — [arXiv 2207.09209](https://ar5iv.labs.arxiv.org/html/2207.09209)

### Inferences
- **Leakage of soft weighting.** If honest clients score p_h and attackers p_m, the attackers' share is f(1-p_m) / [f(1-p_m) + (1-f)(1-p_h)]. With f = 0.2, p_m = 0.8, p_h = 0.1 this is about 5.3%. That is harmless for bounded norms and harmful for scaled updates. Combine (1 - p) with norm clipping and a hard cut near p = 1.
- Soft weighting costs less when an unusual honest client is misjudged; hard filtering removes its data completely. This argues for soft weighting under non-IID, but needs measurement.
- **Saturating counter with hysteresis.** It is close in spirit to RECESS (delayed recovery) and FLARE (asymmetric steps). Present it as an engineering variant, not as a new principle. A design to test: exclude at counter >= H, readmit only at counter <= L < H, with step up larger than step down.
- **Duty-cycle limit.** With step +u on a detected attack (detection rate d) and -v on a clean round, an attacker active a fraction a of the time drifts upward only if a*d*u > (1-a)*v (ignoring false positives). Below a* = v / (d*u + v) it is never excluded. With d = 0.9, u = 3, v = 1, a* is about 27%. The same formula with FPR gives the honest-client exclusion risk.
- Keep state outside the frozen detector, so that single-round and stateful gains can be reported separately.

### Gaps
- No published head-to-head of (1 - p), thresholding and counters on one detector was found.
- Partial participation makes counters slow: a client sampled in 10% of rounds accumulates little history. No opened paper quantified this for counters.

## Q6. Which simple baselines must the neural detector beat?

### Takeaway
The decisive baseline is logistic regression on the same features, followed by a DeepSet with the same features. Without both, any gain could come from the features and not from attention.

### Cited Findings
- FLTrust, FLAME, FLDetector and DnC are used as comparison points in recent detection papers: SafeFL compares with FLTrust, FLAME and FLDetector; FLTracer with FLAME, DnC and Multi-Krum; RECESS with FLTrust, DnC and FLDetector. — [SafeFL](https://arxiv.org/html/2505.09110v2), [FLTracer](https://arxiv.org/html/2310.13424v1), [RECESS](https://ar5iv.labs.arxiv.org/html/2310.05431) `[page-summary]`
- SafeFL's CIFAR-10 table reports detection accuracy under the Trim attack of 1.00 (SafeFL-CL), 0.96 (FLDetector), 0.85 (FLTrust), 0.78 (FLAME). With no attack: 1.00, 0.65, 0.82, 0.57. Existing detectors therefore flag many honest clients when nobody attacks. — [arXiv 2505.09110, Table 1](https://arxiv.org/html/2505.09110v2) `[page-summary]`
- FLAME rejects clients outside a majority cosine cluster (HDBSCAN, minimum size n/2 + 1), clips to the median norm and adds noise. It relies on noise for what filtering misses. Its "TPR" is defined as TP/(TP+FP), i.e. precision. — [arXiv 2101.02281](https://ar5iv.labs.arxiv.org/html/2101.02281) `[page-summary]`
- FLTrust needs a clean root set (100 examples by default) and degrades sharply when that set is strongly biased. — [arXiv 2012.13995](https://ar5iv.labs.arxiv.org/html/2012.13995) `[page-summary]`
- SignGuard outperforms DnC and Multi-Krum on LIE, Min-Max and Min-Sum in its authors' tests without any training. — [arXiv 2109.05872](https://ar5iv.labs.arxiv.org/html/2109.05872) `[page-summary]`

### Inferences
Recommended baseline ladder:

| Level | Baseline | Question answered |
|---|---|---|
| 1 | Best single feature with a threshold | Is learning needed? |
| 2 | Logistic regression, same features, same calibration | Is non-linearity needed? |
| 3 | Gradient-boosted trees or per-client MLP | Is cross-client context needed? |
| 4 | DeepSet (mean/max pooling) | Is *attention* needed? |
| 5 | AAA, re-trained on the same simulated attacks | Is this better than the closest prior work? |
| 6 | SignGuard-Sim, DnC, FLAME, FLTrust, FLDetector, Multi-Krum, median | Is it better than untrained defences? |
| 7 | Oracle that removes true attackers; FedAvg with no attack | What is the ceiling? |

- Give fair information: state which methods need a root dataset (FLTrust), the number of attackers (DnC, Krum) or full participation (FLDetector).
- Features computed relative to the round already contain cross-client context, so level 2 may be strong. If logistic regression matches the attention model, prefer it: it is easier to calibrate and audit.
- Compare at a fixed benign false-positive rate, e.g. TPR at 1% and 5% FPR, as well as AUROC. Include zero-attacker rounds.

### Gaps
- No opened paper compares a set model with logistic regression on identical relational features.

## Q7. Closest published work and exact differences

### Takeaway
The closest work I could read is AAA (Wan & Chen 2021): offline-trained, frozen, permutation-invariant attention over the clients of a round, for robustness. Quan et al. 2022 is closest in supervision. G2uardFL is closest in features. The Padua thesis may be closer still and must be read. The intended design is best described as a new combination of known parts, pending that check.

### Cited Findings

Sources for the table: [AAA](https://arxiv.org/pdf/2102.05257) `[text]`, [Quan et al.](https://par.nsf.gov/servlets/purl/10411918) `[text]`, [G2uardFL](https://ar5iv.labs.arxiv.org/html/2306.04984) `[page-summary]`.

| Aspect | Intended design | AAA 2021 | Quan et al. 2022 | G2uardFL 2023 |
|---|---|---|---|---|
| Token / input | Relational statistics | Layer-wise PCA of the update | One conv layer's weights | Per-client statistics + similarity graph |
| Cross-client interaction | Self-attention, all pairs | Robust centre attends to clients | None | GCN on similarity edges |
| Order / size of round | Equivariant, variable | Permutation invariant; tested at 10 and 100 clients | Per client | Graph, variable |
| Supervision | Label per client, cross-entropy | L1 to true benign mean | Label per client | Unsupervised |
| Output | Sigmoid p_i | Relative softmax weight, truncated | Class | Cluster, then filter |
| Calibration | Temperature on held-out rounds | None found | None found | None described |
| Training data | Simulated, several datasets | Simulated, server test set, per attack | Simulated, 5% held-out data | Encoder pre-trained on the graph |
| Hard attacks tested | Planned: ALIE, IPM, Min-Max/Sum, on-off | Not tested | Not tested | Backdoors only |

### Inferences
- **What overlaps with AAA:** offline training on simulated attacks, freezing, permutation symmetry, variable client count, attention for robustness, temperature in the score. None of these can be claimed as new.
- **What differs from AAA:** relational inputs instead of projected parameters; client-to-client self-attention; an absolute per-client probability with a proper scoring rule; explicit calibration and prevalence correction; evaluation on optimised untargeted attacks.
- **Safe wording:** "Unlike AAA, which attends from a robust centre to PCA-projected updates and outputs relative weights, we ... ". Avoid "first" and "novel".
- **Strongest possible contribution** may be empirical: whether attention over relational features beats logistic regression and DeepSet on unseen datasets, attack families and prevalences, with calibration reported.
- **Required robustness test:** a white-box attacker that differentiates through the frozen detector, as Quan et al. did. A frozen public detector is a fixed target. Expected trade-off: evading updates should also be less harmful, so report both p_i and the accuracy drop.

### Gaps
- AAA's 37-42 citing papers (OpenAlex / Semantic Scholar) were screened by title only. FLAD, FedStrategist and "Robust Federated Learning against both Data Heterogeneity and Poisoning Attack via Aggregation Optimization" ([arXiv 2211.05554](http://arxiv.org/abs/2211.05554)) are the relevant ones. The last was not opened.
- Absence of a matching paper in these searches is not evidence of novelty.

### Search log (2026-12-15)

| Topic searched | Tool | Closest hits |
|---|---|---|
| Attention-based robust aggregation | Web | AAA, FedLAW, OptiGradTrust |
| Offline / permutation-invariant / set-transformer detector | Web, twice | Li et al., SafeFL, Robust Federated Inference |
| GNN on client graph | Web, three times | G2uardFL; VGAE-MP is an attack |
| RL / meta-learned defence | Web | Meta-Stackelberg |
| Conformal / Bayesian / mixture detection | Web, twice | SD-CSFL, Rob-FCP, BayBFed |
| Reputation, on-off, quarantine, hysteresis, counters | Web, three times | RECESS, AGSD, FLARE, RepuNet, HRA, FLAIR, FPP |
| Supervised classifier on update features | Web | Quan et al., FLTracer |
| Cross-client / inter-client attention | Web, twice | Padua thesis, FeRA |
| Papers citing AAA | OpenAlex, Semantic Scholar | FLAD, FedStrategist |
| "Set transformer ... malicious client detection"; "calibrated probability malicious client ..." | Crossref titles | TRDL ([10.1016/j.ins.2026.124501](https://doi.org/10.1016/j.ins.2026.124501)), title only, not opened |

- **Blocked:** Padua thesis PDF (403); SD-CSFL paper PDF (403). BayBFed PDF was too large, so the HTML version was used.
- **Not searched:** OpenReview, IEEE Xplore, ACM DL and Google Scholar directly; non-English sources; patents.
- **Reference checks:** AAA, Li et al., Ji et al., Quan et al., FLAD, FLAIR, DnC and Saerens were verified by title, author and year. OptiGradTrust and Robust Federated Inference were matched by title only. The rest were opened at the URL given but not run through the verifier.
