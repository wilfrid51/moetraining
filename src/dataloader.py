"""
Streaming DataLoader for pre-tokenized .npy shards.
Automatically uses ALL shards found in shard_dir.
No fixed range — drop shards in/out of the folder freely.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import glob
import random
import logging

logger = logging.getLogger(__name__)


def count_global_sequences(shard_dir: str, seq_len: int) -> int:
    """Total training windows across all .npy shards (one epoch of data)."""
    total = 0
    for path in sorted(glob.glob(os.path.join(shard_dir, "*.npy"))):
        arr = np.load(path, mmap_mode="r")
        total += len(arr) // seq_len
    return total


class NpyShardDataset(Dataset):
    """
    Memory-mapped .npy shard dataset.
    Loads ALL .npy files found in shard_dir.
    Each shard is a flat 1D uint32 array of token IDs.
    Packs into sequences of seq_len tokens with next-token prediction targets.
    """

    def __init__(
        self,
        shard_dir: str,
        seq_len: int = 2048,
        rank: int = 0,
        world_size: int = 1,
        shuffle_shards: bool = True,
        seed: int = 42,
    ):
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size

        # Discover ALL shards in folder — no filtering
        shard_paths = sorted(glob.glob(os.path.join(shard_dir, "*.npy")))
        assert len(shard_paths) > 0, f"No .npy files found in {shard_dir}"
        logger.info(f"Found {len(shard_paths)} shards in {shard_dir}")

        # Deterministic shuffle for reproducibility
        if shuffle_shards:
            rng = random.Random(seed)
            rng.shuffle(shard_paths)

        # Partition shards across ranks (each rank owns a subset)
        self.shard_paths = shard_paths[rank::world_size]
        logger.info(
            f"Rank {rank}: assigned {len(self.shard_paths)} / {len(shard_paths)} shards"
        )

        self._build_index()

    def _build_index(self):
        """Build flat index of all valid sequence start positions."""
        self.index = []  # list of (shard_path, start_token_idx)

        for shard_path in self.shard_paths:
            arr = np.load(shard_path, mmap_mode='r')
            n_tokens = len(arr)
            n_seqs = n_tokens // self.seq_len
            for i in range(n_seqs):
                self.index.append((shard_path, i * self.seq_len))

        logger.info(
            f"Rank {self.rank}: {len(self.index):,} sequences "
            f"({len(self.index) * self.seq_len / 1e9:.2f}B tokens)"
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        shard_path, start = self.index[idx]
        arr = np.load(shard_path, mmap_mode='r')
        # One contiguous window; HF ForCausalLMLoss shifts labels internally.
        input_ids = torch.from_numpy(
            arr[start : start + self.seq_len].astype(np.int64).copy()
        )
        return {"input_ids": input_ids}


def build_dataloader(
    shard_dir: str,
    seq_len: int,
    batch_size: int,
    rank: int,
    world_size: int,
    num_workers: int = 4,
    seed: int = 42,
    shuffle_shards: bool = True,
) -> DataLoader:

    dataset = NpyShardDataset(
        shard_dir=shard_dir,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        shuffle_shards=shuffle_shards,
        seed=seed,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2,
        persistent_workers=True,
    )

    return loader
