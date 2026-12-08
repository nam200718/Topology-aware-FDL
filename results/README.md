# Experiment Results Directory

All experimental outputs, tables, plots, archives, and bundles are organized here by stage.

## Directory Layout

* **[`FedHEP_v5_Experimental_Report.docx`](./FedHEP_v5_Experimental_Report.docx)** — Minimal executive Word report comparing the best `FedHEP v5` (`topo_v51_bal_dl`, 3-seed) against submitted paper `FedHEP` and competing baselines (2 tables, 2 charts).
* **[`FEDHEP_V5_IMPROVEMENT_REPORT.md`](./FEDHEP_V5_IMPROVEMENT_REPORT.md)** — Markdown version of the quantitative evaluation comparing `FedHEP v5.1` against submitted paper `FedHEP`, `FedHEP v4`, and 8 competing baselines.
* **`v5_development/`** — Latest `FedHEP v5` & `v5.1` CIFAR-100 ResNet-9 lever screening + 3-seed (`42, 123, 7`) Kaggle `2x T4` validation:
  * `jobs/` — Per-regime, per-seed checkpoint JSONs (`v5_screen_cifar100_<regime>_s<seed>.json`).
  * `baseline_anchors/` — Read-only `seed=42` CIFAR-100 baseline JSONs (`t1b_cifar100_<regime>_s42.json`) for head-to-head comparison.
  * `tables/` — Aggregated markdown/JSON summaries (`V5_SCREEN_RESULTS.md`, `V5_SCREEN_CIFAR100.md`, `V5_SCREEN_CIFAR100_3SEED.txt`, and `v5_screen_*_summary.json`).
  * `plots/` — Publication-ready PNG (300 DPI) and vector PDF charts (`cifar100_regime_profile`, `cifar100_lever_delta`, `cifar100_pareto_acc_b10`, `cifar100_convergence`, `cifar100_hep_diagnostics`).
  * `run/` — Orchestrator execution metadata (`v5_screen_state.json`).
* **`v4_paper_suite/`** — Archived `FedHEP v4` paper benchmark jobs, tables, plots, and hardware profile (`hw_profile.json`).
* **`legacy_outputs/`** — Earlier development runs (`5090_run/`, `resnet9_suite/`, `scale50/`, `baselines/`, `section_5_*`, `comparison_study_*`, `root_legacy/`).
* **`archives/`** — Raw run pickup archives (`hep_v5_kaggle_pickup.tar.gz`, `results_5090_pickup.tar.gz`, `all_baselines_runpod_artifacts.zip`).
* **`bundles/`** — Generated Colab/Kaggle deployment tarballs (`fedhep_v5_kaggle_bundle.tar.gz`, `fedhep_v5_screen_code_only.tar.gz`).

*(Note: `../rebuttal_submitted/` remains self-contained with the AAMAS 2027 rebuttal experiment scripts and `AAMAS_2027_Rebuttal_Draft.docx`, and `../outputs/master_experimental_data.*` + `../outputs/kaggle_stage/` stay in place for script compatibility.)*

## Regenerating `v5_development` Charts

```bash
.venv_linux/bin/python -m src.experiments.v5_visualizer \
  --out-root results/v5_development \
  --dataset cifar100 \
  --seeds 42,123,7 \
  --baselines-dir results/v5_development/baseline_anchors
```
