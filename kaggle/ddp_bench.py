"""Supplementary experiment: training speed on one GPU against two (Kaggle, 2x Tesla T4).

Kept separate from the laptop study. Results go to external_t4x2/ddp_scaling.csv, never to results/stage*.csv.

`run_sweep` starts every run as fresh processes, one per GPU, in random order and appends one CSV row per run.
`worker` is what each GPU executes: one process per GPU, wrapped in DistributedDataParallel (DDP).
Speed only: models start from random weights and accuracy is not measured.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.models as tvm
from torch.nn.parallel import DistributedDataParallel as DDP

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
FIELDS = ["config_key", "repeat_id", "status", "error_msg", "smoke_test", "model", "n_gpus", "batch_per_gpu", "global_batch",
          "grad_sync", "precision", "warmup_steps", "timed_steps", "n_images", "wall_s", "ips", "step_ms", "vram_peak_mb_per_gpu",
          "weights_match", "final_loss", "job_total_s", "gpu_name", "power_w_total", "mem_util_mean_pct", "gpu_util_mean_pct",
          "gpu_clock_mean_mhz", "gpu_temp_peak_c", "n_readings_per_gpu",
          "torch_version", "storage_mode", "timestamp_utc"]


# ---------------------------------------------------------------- one GPU's work
def build_model(name: str) -> nn.Module:
    if name == "resnet50":
        model = tvm.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif name == "vit_b_16":
        model = tvm.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, len(CLASSES))
    else:
        raise ValueError(f"unknown model {name}")
    return model


def find_training_images(data_root: str) -> list[tuple[str, int]]:
    def class_of(p: Path) -> str:
        return p.parent.name.lower().replace("-", "_").replace(" ", "_")

    items = [(str(p), CLASSES.index(class_of(p))) for p in sorted(Path(data_root).rglob("*.jpg"))
             if p.parent.parent.name.lower() == "training" and class_of(p) in CLASSES]
    if not items:
        raise FileNotFoundError(f"no Training/<class>/*.jpg under {data_root}; is the dataset attached?")
    return items


def load_shard(data_root: str, n_total: int, rank: int, world: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode this GPU's share of the images into RAM once, so JPEG decoding is never inside the timer."""
    items = find_training_images(data_root)
    random.Random(449).shuffle(items)
    images, labels = [], []
    for path, label in items[:n_total][rank::world]:
        img = cv2.resize(cv2.imread(path, cv2.IMREAD_COLOR), (224, 224))
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
        labels.append(label)
    return torch.from_numpy(np.stack(images)), torch.tensor(labels)


def worker(a: argparse.Namespace) -> None:
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    use_cuda = a.device == "cuda"
    if use_cuda:
        # In a smoke test two processes may share one GPU. In a real run each gets its own.
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if use_cuda and torch.cuda.device_count() >= world else "gloo")

    out: dict = {}
    try:
        torch.manual_seed(449)
        x_all, y_all = load_shard(a.data_root, a.n_images_in_ram, rank, world)
        need = a.batch
        if len(x_all) < need:
            raise ValueError(f"{len(x_all)} images per GPU is less than batch {need}")
        n_batches = len(x_all) // need
        batches = [(x_all[i * need:(i + 1) * need], y_all[i * need:(i + 1) * need]) for i in range(n_batches)]
        if use_cuda:
            batches = [(x.pin_memory(), y.pin_memory()) for x, y in batches]

        model = build_model(a.model).to(device).train()
        net = DDP(model, device_ids=[device.index] if use_cuda else None) if world > 1 else model
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        loss_fn = nn.CrossEntropyLoss()

        def step(i: int) -> torch.Tensor:
            x, y = batches[i % n_batches]
            x = x.to(device, non_blocking=True).float().div_(255).sub_(0.5).div_(0.25)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            # no_sync() skips the gradient exchange. The model is then wrong, but it shows the cost of communication.
            skip = net.no_sync() if world > 1 and not a.sync else contextlib.nullcontext()
            with skip:
                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_cuda):
                    loss = loss_fn(net(x), y)
                scaler.scale(loss).backward()  # DDP averages the gradients of all GPUs here
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            return loss.detach()

        def fence() -> None:
            if use_cuda:
                torch.cuda.synchronize()
            if world > 1:
                dist.barrier()

        for i in range(a.warmup):
            step(i)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        fence()
        t_start, t0 = time.time(), time.perf_counter()
        for i in range(a.steps):
            loss = step(a.warmup + i)
        if use_cuda:
            torch.cuda.synchronize()
        wall = torch.tensor([time.perf_counter() - t0], dtype=torch.float64, device=device)
        t_end = time.time()

        vram = torch.tensor([torch.cuda.max_memory_allocated() / 2**20 if use_cuda else 0.0], dtype=torch.float64, device=device)
        match = ""
        if world > 1:
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)  # the job is as slow as its slowest GPU
            dist.all_reduce(vram, op=dist.ReduceOp.MAX)
            flat = torch.cat([p.detach().flatten() for p in model.parameters()])
            low, high = flat.clone(), flat.clone()
            dist.all_reduce(low, op=dist.ReduceOp.MIN)
            dist.all_reduce(high, op=dist.ReduceOp.MAX)
            match = bool(torch.equal(low, high))
        n_images = a.steps * a.batch * world
        out = {"status": "OK", "n_images": n_images, "wall_s": round(wall.item(), 4), "ips": round(n_images / wall.item(), 2),
               "step_ms": round(1000 * wall.item() / a.steps, 3), "vram_peak_mb_per_gpu": round(vram.item(), 1),
               "weights_match": match, "final_loss": round(loss.item(), 4),
               "t_start": t_start, "t_end": t_end}
    except Exception as exc:
        kind = "OOM" if isinstance(exc, torch.OutOfMemoryError) else "ERROR"
        Path(f"{a.out}.fail{rank}").write_text(json.dumps({"status": kind, "error_msg": f"rank {rank}: {exc}"[:400]}))
        os._exit(1)  # leave at once, so the launcher stops the other GPU instead of letting it wait forever
    if rank == 0:
        Path(a.out).write_text(json.dumps(out))
    if world > 1:
        dist.destroy_process_group()


# ---------------------------------------------------------------- the sweep
def make_configs(models: list[str], batches: list[int]) -> list[dict]:
    """Four runs per model and per-GPU batch b.

    1 GPU, b         baseline for weak scaling   (two GPUs do twice the work per step)
    1 GPU, 2b        baseline for strong scaling (two GPUs split the same work)
    2 GPUs, b        the real DDP run
    2 GPUs, b, off   the same without gradient exchange, to measure communication cost
    """
    found = {}
    for m in models:
        for b in batches:
            for gpus, batch, sync in [(1, b, True), (1, 2 * b, True), (2, b, True), (2, b, False)]:
                key = f"{m}__gpus{gpus}__b{batch}__{'sync' if sync else 'nosync'}"
                found[key] = {"config_key": key, "model": m, "n_gpus": gpus, "batch_per_gpu": batch, "grad_sync": sync}
    return list(found.values())


def query_gpus() -> list[list[float]]:
    try:
        txt = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [[float(v) for v in line.split(",")] for line in txt.strip().splitlines()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def cool_down(limit_c: float = 80, resume_c: float = 70, max_wait_s: float = 120) -> None:
    if max([g[0] for g in query_gpus()], default=0) <= limit_c:
        return
    end = time.time() + max_wait_s
    while time.time() < end and max([g[0] for g in query_gpus()], default=0) > resume_c:
        time.sleep(5)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpu_readings(path: Path, n_gpus: int, t_start: float | None, t_end: float | None) -> dict:
    """Average the nvidia-smi readings taken while the timed steps ran, for the GPUs in use.

    The start of the window is skipped because the power sensor lags behind the load.
    Power is summed over the GPUs in use (an idle second GPU is not counted). The rest are per-GPU means.
    """
    if t_start is None or t_end is None or not path.exists():
        return {}
    t_start += min(1.0, 0.25 * (t_end - t_start))
    per_gpu: dict[int, list[list[float]]] = {g: [] for g in range(n_gpus)}
    for line in path.read_text(errors="replace").splitlines():
        try:
            stamp, gpu, *values = [v.strip() for v in line.split(",")]
            when = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if int(gpu) in per_gpu and t_start <= when <= t_end:
                per_gpu[int(gpu)].append([float(v) if v[:1].isdigit() else float("nan") for v in values])
        except ValueError:
            continue  # a line cut off when the monitor stopped
    if not all(per_gpu.values()):
        return {"n_readings_per_gpu": 0}
    power, mem, util, clock, _ = np.array([np.mean(v, axis=0) for v in per_gpu.values()]).T
    return {"power_w_total": round(float(power.sum()), 2), "mem_util_mean_pct": round(float(mem.mean()), 2),
            "gpu_util_mean_pct": round(float(util.mean()), 1), "gpu_clock_mean_mhz": round(float(clock.mean()), 1),
            "gpu_temp_peak_c": max(r[4] for v in per_gpu.values() for r in v), "n_readings_per_gpu": min(len(v) for v in per_gpu.values())}


def launch(cfg: dict, data_root: str, steps: int, warmup: int, n_images_in_ram: int, device: str, smoke: bool, timeout_s: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.json"
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--model", cfg["model"], "--batch", str(cfg["batch_per_gpu"]), "--steps", str(steps), "--warmup", str(warmup),
               "--sync", str(int(cfg["grad_sync"])), "--data-root", data_root, "--n-images-in-ram", str(n_images_in_ram),
               "--device", device, "--smoke", str(int(smoke)), "--out", str(out)]
        t0 = time.perf_counter()
        # The same variables torchrun would set: who am I, how many of us, and where do we meet.
        env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(free_port()), "WORLD_SIZE": str(cfg["n_gpus"]), "OMP_NUM_THREADS": "1"}
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # number the GPUs the way nvidia-smi does
        timed_out, monitor, monitor_path = False, None, Path(tmp) / "gpu.csv"
        if device == "cuda":
            with monitor_path.open("w") as f:  # one reading per GPU every 200 ms, each with its own time stamp
                monitor = subprocess.Popen(["nvidia-smi", "-lms", "200", "--format=csv,noheader,nounits",
                                            "--query-gpu=timestamp,index,power.draw,utilization.memory,utilization.gpu,clocks.gr,temperature.gpu"],
                                           stdout=f, stderr=subprocess.DEVNULL)
        with (Path(tmp) / "log.txt").open("w+", encoding="utf-8", errors="replace") as log_file:
            procs = [subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env={**env, "RANK": str(r), "LOCAL_RANK": str(r)})
                     for r in range(cfg["n_gpus"])]
            try:
                while any(p.poll() is None for p in procs) and not any(p.poll() for p in procs):
                    if time.perf_counter() - t0 > timeout_s:
                        timed_out = True
                        break
                    time.sleep(0.2)
            finally:  # one failed, time ran out, or the notebook was stopped: leave no process behind
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                if monitor:
                    monitor.kill()
                    monitor.wait()
            log_file.seek(0)
            log = log_file.read()
        fails = [json.loads(f.read_text()) for f in sorted(Path(tmp).glob("run.json.fail*"))]
        if fails:
            res = next((f for f in fails if f["status"] == "OOM"), fails[0])
        elif out.exists() and all(p.returncode == 0 for p in procs):
            res = json.loads(out.read_text())
        else:
            res = {"status": "ERROR", "error_msg": (f"timeout after {timeout_s} s: " if timed_out else "") + log[-400:].replace("\n", " ")}
        res["job_total_s"] = round(time.perf_counter() - t0, 1)
        res.update(gpu_readings(monitor_path, cfg["n_gpus"], res.pop("t_start", None), res.pop("t_end", None)))
        return res


def run_sweep(data_root: str, csv_path: str, models: list[str], batches: list[int], repeats: int = 3, steps: int = 60, warmup: int = 20,
              n_images_in_ram: int = 2048, smoke: bool = False, device: str = "cuda", timeout_s: float = 900) -> None:
    """Run what is missing from the CSV. Finished rows, failures included, are never repeated or overwritten."""
    if not smoke and torch.cuda.device_count() < 2:
        raise RuntimeError("Two GPUs are needed. On Kaggle choose Settings > Accelerator > GPU T4 x2.")
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise RuntimeError("This CSV is from an older version of the code. Keep it, and use a new file name.")
            for r in reader:
                if (int(r["timed_steps"]), int(r["warmup_steps"]), r["smoke_test"]) != (steps, warmup, str(smoke)):
                    raise RuntimeError("This CSV used other steps or mode. Use a new file name, so different settings are not mixed.")
                done.add((r["config_key"], int(r["repeat_id"])))
    jobs = [(c, r) for c in make_configs(models, batches) for r in range(1, repeats + 1) if (c["config_key"], r) not in done]
    random.Random(449).shuffle(jobs)  # random order, so heat or a noisy neighbour does not favour one setting
    print(f"{len(done)} rows already saved, {len(jobs)} runs to go")
    for i, (cfg, rep) in enumerate(jobs, 1):
        cool_down()
        res = launch(cfg, data_root, steps, warmup, n_images_in_ram, device, smoke, timeout_s)
        row = {**cfg, "repeat_id": rep, "smoke_test": smoke, "global_batch": cfg["batch_per_gpu"] * cfg["n_gpus"], "warmup_steps": warmup,
               "timed_steps": steps, "precision": "fp16_amp" if device == "cuda" else "fp32",
               "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "torch_version": torch.__version__,
               "storage_mode": "ram_cached", "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **res}
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[{i}/{len(jobs)}] {cfg['config_key']} repeat {rep}: {res['status']} {res.get('ips', res.get('error_msg', ''))}", flush=True)


def compute_ppse(throughput_1: float, throughput_p: float, power_1: float, power_p: float) -> float:
    """Power-Performance Scalability Efficiency, Bahbouh & Ahmad (2025) eq. 10-12: speedup / power increase.

    Above 1, speed grew faster than power. Their 1 and 2 GPU measurements give 1.02.
    """
    return (throughput_p / throughput_1) / (power_p / power_1)


def compute_mbepr(bandwidth_1: float, bandwidth_p: float, power_1: float, power_p: float) -> float:
    """Memory Bandwidth Efficiency over Power Rate, same paper: bandwidth ratio / power increase.

    The paper divides the average bandwidth *per GPU* by the *total* power, so with P equally busy GPUs the
    value is about 1/P (0.5 for two), however well the job scales. Their 2 GPU measurement gives 0.50.
    We have no bandwidth counter, so the ratio uses nvidia-smi memory utilisation (share of time the memory
    was in use) as an estimate. Peak bandwidth cancels out because both GPUs are the same model.
    """
    return (bandwidth_p / bandwidth_1) / (power_p / power_1)


def summarize(csv_path: str):
    """Medians per setting, then speedup and efficiency per model and per-GPU batch."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    ok = df[df["status"] == "OK"]
    g = ok.groupby("config_key")["ips"]
    speed = pd.DataFrame({"median_ips": g.median(), "iqr": g.quantile(0.75) - g.quantile(0.25), "min": g.min(), "max": g.max(), "runs": g.count()})
    speed["vram_mb_per_gpu"] = ok.groupby("config_key")["vram_peak_mb_per_gpu"].median()
    speed["power_w_total"] = ok.groupby("config_key")["power_w_total"].median()
    speed["mem_util_pct"] = ok.groupby("config_key")["mem_util_mean_pct"].median()
    med, rows = speed["median_ips"], []
    for m, b in ok.loc[ok["n_gpus"] == 2, ["model", "batch_per_gpu"]].drop_duplicates().itertuples(index=False):
        two, off = med.get(f"{m}__gpus2__b{b}__sync"), med.get(f"{m}__gpus2__b{b}__nosync")
        for kind, base_b in (("strong", 2 * b), ("weak", b)):
            k1, k2 = f"{m}__gpus1__b{base_b}__sync", f"{m}__gpus2__b{b}__sync"
            one = med.get(k1)
            if one and two:
                rows.append({"model": m, "scaling": kind, "one_gpu_batch": base_b, "two_gpu_batch_each": b, "one_gpu_ips": one, "two_gpu_ips": two,
                             "speedup": two / one, "efficiency_pct": 50 * two / one,
                             "communication_pct_of_step": 100 * (1 - two / off) if off else float("nan"),
                             "ppse": compute_ppse(one, two, speed.at[k1, "power_w_total"], speed.at[k2, "power_w_total"]),
                             "mbepr_estimate": compute_mbepr(speed.at[k1, "mem_util_pct"], speed.at[k2, "mem_util_pct"],
                                                             speed.at[k1, "power_w_total"], speed.at[k2, "power_w_total"])})
    return speed, pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--sync", type=int, required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--n-images-in-ram", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--out", required=True)
    worker(p.parse_args())
