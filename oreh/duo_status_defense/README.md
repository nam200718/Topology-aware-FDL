# Duo-status (Accept/Ignore) defense for FedHEP

Work from 2026-12-15 to 2026-12-17, separate from the midterm material in `oreh/`.

| Path | What |
|---|---|
| `fedhep_plus/` | Python package: attacks (ALIE, IPM, Min-Max, Min-Sum), formula detector, saturating-counter hook, FedHEP and baseline engines with attack injection, job runners, Kaggle helpers |
| `24-12-26/duo_v2_fedhep.ipynb`, `24-12-26/duo_v2_baselines.ipynb` | Kaggle notebooks of the duo v2 study, run in parallel: all FedHEP arms (234 jobs) and FedBABU / FedRS / Ditto (189 jobs) |
| `24-12-26/plan_duo_v2.md` | Duo v2: bugs found, changes, shared protocol, experiments |
| `fedhep_plus_resume.ipynb` | Kaggle notebook used for the FedHEP runs (clones the repo, calls `fedhep_plus`) |
| `fedhep_plus_pilot.ipynb`, `build_fedhep_plus_notebook.py` | First Kaggle notebook (code embedded with `%%writefile`) and its generator; kept for reference |
| `output/accept_ignore/baselines/` | 85 baseline result JSONs read by the resume notebook |
| `results/run1_kaggle_baselines/` | Raw output of Kaggle run 1 (baselines done, FedHEP jobs failed on a device bug) |
| `results/run2_kaggle_fedhep/` | Raw output of Kaggle run 2: all 153 runs merged (`exp_summary.csv` etc.) |
| `final_plan_dev.md` | Plan, locked config, how to read the results, Parent-head design (idea 3b) |
| `docs/fedhep_v5_explained.md` | Walkthrough of FedHEP v4/v5 |

Import `fedhep_plus` with `oreh/duo_status_defense` (and the repo root) on `sys.path`.
