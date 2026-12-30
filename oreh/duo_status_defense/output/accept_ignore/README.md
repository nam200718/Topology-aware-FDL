# Accept/Ignore experiment: saved results

`baselines/` holds the 85 baseline runs (FedBABU, FedRoD, IFCA, Ditto, Multi-Krum × clean +
8 attacks × rates 0.2 / 0.3) of the first Kaggle run of `fedhep_plus_pilot.ipynb` (package code identical
to commit `fb85988`), CIFAR-100 moderate, 15 clients, 25 rounds, eval every round, seed 42. One JSON per run,
written by `fedhep_plus/compare_runner.py`.

The FedHEP runs of that Kaggle run failed on a device bug in `fedhep_plus/detector.py`, which
baselines do not use, so these baseline results stay valid. `fedhep_plus_resume.ipynb` reads this
folder and runs only the 68 FedHEP jobs.
