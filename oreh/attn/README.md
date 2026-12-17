# AttNN: learned malicious-client detector (idea 2)

Work from 2026-12-16 to 2026-12-17, separate from the midterm material in `oreh/`.

| Path | What |
|---|---|
| `attnn/` | Python package: FL simulation and attack generation, features, AttNN / DeepSet models, training, evaluation, belief update |
| `attnn/attnn_pilot/` | Output of the MNIST pilot run (checkpoints, `eval_*` metrics and plots) |
| `attnn_mnist_pilot.ipynb` | Kaggle notebook for the MNIST pilot |
| `docs/attnn_mnist_plan.md` | Implementation plan (paths in it predate the move to `oreh/attn/`) |
| `research/` | Deep-research report and notes on grandparent nodes and learned detectors |

Import `attnn` with `oreh/attn`, `oreh/duo_status_defense` (it reuses `fedhep_plus.attacks`) and the repo root on `sys.path`.
