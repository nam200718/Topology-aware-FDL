# Server Administrator Job Specification — Federated Learning Benchmark (`FedHEP`)

## 1. Executive Summary
- **Job Purpose**: Academic machine learning benchmark evaluating **Topology-Aware Hierarchical Ensemble Partitioning (`FedHEP`)** on standard image classification datasets (`CIFAR-100`, `FEMNIST`) using `ResNet-9` and `MobileNetV3-Small`.
- **Execution Mode**: Unattended user-space batch job (`scripts/launch_5090_unattended.sh`) managing at most **4 worker subprocesses** (1 worker pinned per RTX 5090 GPU via `CUDA_VISIBLE_DEVICES`).
- **Privilege & Isolation**: Runs **100% in standard unprivileged user space**. Requires **no `sudo`/`root`**, no Docker/container daemon modifications, no kernel modules, no listening network ports, and no background system services.

---

## 2. Hardware & System Resource Bounds

| Resource | Guaranteed Upper Bound | Notes |
| :--- | :--- | :--- |
| **GPUs Used** | Up to `4x NVIDIA RTX 5090` (`cuda:0` .. `cuda:3`) | Strictly 1 single-GPU Python worker per GPU (`CUDA_VISIBLE_DEVICES` isolated). |
| **Peak VRAM per GPU** | `< 2.5 GB` per GPU (out of 32 GB per RTX 5090) | Small convolutional models (`ResNet-9` 1.38M params, `MobileNetV3-Small` 1.73M params) with in-memory CIFAR-100 / FEMNIST tensors. |
| **System RAM** | `< 8 GB` total across all 4 workers | Datasets are small (`< 500 MB`) and cached in memory. |
| **CPU Threads** | `4 – 8` cores total | Data loading uses in-VRAM `FastDataset` tensor slicing (`0` multiprocessing DataLoader workers). |
| **Disk Space** | `< 2.0 GB` total in `./outputs/` and `./data/` | Checkpoints (`round_checkpoint.pt`) are overwritten in-place each round and deleted upon task completion. |
| **Network Traffic** | `0 B/s` during training | Zero outbound/inbound network connections when `./data` is pre-bundled. |

---

## 3. Timeout, Deadlock & Fault-Tolerance Guarantees

To guarantee the server is **never held indefinitely by a hung process or runaway job**, the orchestrator (`scripts/run_5090_parallel_suite.py`) enforces three independent safety mechanisms:

1. **Progress-Aware Stall Watchdog (`--stall-timeout-sec 180`)**:
   - Every worker updates an atomic heartbeat file (`outputs/5090_run/heartbeats/<task_id>.json`) on **every client update and every communication round**.
   - Tasks that legitimately take longer (e.g., 50-client simulations) are **never killed** as long as their round/client progress advances.
   - If any worker makes **zero progress for 180 seconds** (e.g., CUDA hang or deadlock), the watchdog automatically terminates its entire process group (`os.killpg(pgid, SIGKILL)`) and retries from the last completed round checkpoint at most once (`--max-retries 1`).
2. **Global Hard Wall-Clock Deadline (`--max-wall-hours 2.0`)**:
   - The entire job suite enforces a strict global wall-clock limit (default **2.0 hours**).
   - If the deadline is reached, the orchestrator sends `SIGTERM` to active workers, saves mid-round checkpoints (`PAUSED_CHECKPOINTED`), compiles `outputs/5090_run/SUMMARY_REPORT.md`, packages `outputs/results_5090_pickup.tar.gz`, and exits cleanly (`exit 0`), freeing all GPUs immediately.
3. **Round-Level Mid-Task Checkpointing**:
   - If the job is stopped early by an administrator or user, no completed communication rounds are lost; re-running the launcher resumes from the exact next round (`completed_round + 1`).

---

## 4. Administrator Inspection & Control Commands

All commands below can be run from the job's working directory:

### Check Live Job Status & GPU Worker Heartbeats
```bash
bash scripts/launch_5090_unattended.sh --status
```

### Gracefully Stop the Job Immediately (Preserves Checkpoints & Frees GPUs in <15s)
```bash
bash scripts/launch_5090_unattended.sh --stop
```

### Inspect Master Log
```bash
tail -n 50 outputs/5090_run/orchestrator.log
```

### Emergency Force-Kill (If Needed)
```bash
kill -TERM $(cat outputs/5090_run/orchestrator.pid)
```
