"""Subprocess launcher (one process per device, deadline-aware) and restore of earlier Kaggle outputs."""
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence

# Packages live in oreh/<group>/<package>: oreh/duo_status_defense/fedhep_plus and
# oreh/attn/attnn. Both group folders go on sys.path so each imports the other top-level.
OREH = Path(__file__).resolve().parents[2]
ROOT = OREH.parent
PKG_DIRS = (OREH / "duo_status_defense", OREH / "attn")


def _env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *map(str, PKG_DIRS), env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_procs(cmds: Sequence[List[str]], logs: Sequence[Path], deadline: float, cwd,
              progress: Optional[Callable[[], str]] = None, poll: float = 60.0, tail: int = 12) -> List[int]:
    """Run commands in parallel; terminate them all once `deadline` (unix time) passes.
    Writers use tmp + os.replace, so terminating never leaves a half-written result."""
    procs = []
    for cmd, log in zip(cmds, logs):
        with open(log, "w") as f:
            procs.append(subprocess.Popen(cmd, cwd=str(cwd), env=_env(), stdout=f, stderr=subprocess.STDOUT))
    t0 = last = time.perf_counter()
    while any(p.poll() is None for p in procs):
        time.sleep(1.0)
        if progress is not None and time.perf_counter() - last >= poll:
            last = time.perf_counter()
            print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {progress()}", flush=True)
        if time.time() > deadline:
            print("Time budget reached: stopping processes; finished results are kept.", flush=True)
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
            break
    codes = [p.wait() for p in procs]
    for log, rc in zip(logs, codes):
        lines = Path(log).read_text(errors="replace").splitlines()
        print(f"--- {Path(log).name} (exit {rc}) ---\n" + "\n".join(lines[-tail:]), flush=True)
    return codes


def launch_shards(module: str, args: List[str], out_dir, devices: Sequence[str], work, deadline: float,
                  tag: str, poll: float = 60.0) -> List[int]:
    """`python -u -m module *args --out out_dir --device d --shard i/k --deadline ...`, one per device."""
    out_dir, work = Path(out_dir), Path(work)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = len(devices)
    cmds = [[sys.executable, "-u", "-m", module, *args, "--out", str(out_dir), "--device", d,
             "--shard", f"{i}/{k}", "--deadline", str(deadline)] for i, d in enumerate(devices)]
    logs = [work / f"{tag}_{i}.log" for i in range(k)]
    progress = lambda: f"{len(list(out_dir.glob('*.npz')))} result file(s) in {out_dir.name}"
    return run_procs(cmds, logs, deadline, work, progress, poll)


CKPT_FILES = ("ckpt_attnn.pt", "ckpt_deepset.pt", "ckpt_mlp.pt", "baselines.json")


def _ckpt_dataset(path: Path) -> str:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("config", {}).get("gen", {}).get("dataset", "mnist")


def find_transfer_ckpt(dest, dataset: str = "mnist", src="/kaggle/input") -> Optional[Path]:
    """Copy the checkpoints of an earlier run trained on `dataset` (a folder or a zip under `src`, e.g. the
    attached MNIST pilot output) into `dest`. Returns dest, or None if no such run is attached."""
    dest, src = Path(dest), Path(src)
    if (dest / "ckpt_attnn.pt").exists():
        return dest
    if not src.is_dir():
        return None
    for p in sorted(src.rglob("ckpt_attnn.pt")):
        if _ckpt_dataset(p) == dataset:
            dest.mkdir(parents=True, exist_ok=True)
            for name in CKPT_FILES:
                if (p.parent / name).exists():
                    shutil.copy2(p.parent / name, dest / name)
            return dest
    for z in sorted(src.rglob("attnn_*outputs*.zip")):
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if m.endswith("/ckpt_attnn.pt")]
            for m in members:
                folder = m.rsplit("/", 1)[0]
                tmp = dest / ".probe_ckpt_attnn.pt"
                dest.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(zf.read(m))
                ok = _ckpt_dataset(tmp) == dataset
                tmp.unlink()
                if ok:
                    for name in CKPT_FILES:
                        if f"{folder}/{name}" in zf.namelist():
                            (dest / name).write_bytes(zf.read(f"{folder}/{name}"))
                    return dest
    return None


def restore_from_inputs(dest, suffix: str = ".npz", src="/kaggle/input",
                        zip_glob: str = "attnn_*outputs*.zip") -> int:
    """Copy `*suffix` files that sat in a folder named like `dest` in an earlier run attached under
    `src` (as a folder or inside its zip). Existing files are kept; stale versions are just unused."""
    dest, src = Path(dest), Path(src)
    dest.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        return 0
    n = 0
    for p in src.rglob(f"{dest.name}/*{suffix}"):
        if not (dest / p.name).exists():
            shutil.copy2(p, dest / p.name)
            n += 1
    for z in src.rglob(zip_glob):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                parts = Path(member).parts
                if len(parts) >= 2 and parts[-2] == dest.name and member.endswith(suffix) \
                        and not (dest / parts[-1]).exists():
                    (dest / parts[-1]).write_bytes(zf.read(member))
                    n += 1
    return n
