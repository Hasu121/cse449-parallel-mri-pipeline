"""PyTorch side of the Stage 8 denoising workload: DataLoader dataset and worker set-up."""

from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import Dataset

from src.denoise import preprocess_with_denoise
from src.preprocess import ALL_LOGICAL_CPUS, apply_process_affinity, enforce_single_thread


def worker_init(_worker_id: int = 0) -> None:
    enforce_single_thread()
    torch.set_num_threads(1)
    apply_process_affinity(ALL_LOGICAL_CPUS)


_BARRIER = None


def barrier_init(barrier) -> None:
    global _BARRIER
    worker_init()
    _BARRIER = barrier


def wait_ready(_: int) -> None:
    """Returns only once all N workers hold one of these tasks, so no worker is still importing."""
    _BARRIER.wait(timeout=180)


class DenoiseDataset(Dataset):
    """`n_items` samples cycling over `paths` with the chosen denoising cost."""

    def __init__(self, paths: Sequence[str], level: str, n_items: int) -> None:
        self.paths, self.level, self.n_items = list(paths), level, int(n_items)

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(preprocess_with_denoise(self.paths[idx % len(self.paths)], self.level))
