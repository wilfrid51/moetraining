"""
Utility functions: MoE health monitoring, system metrics, logging helpers.
"""

import os
import math
import logging
import torch
import torch.distributed as dist
from typing import Optional
import pynvml

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# MoE Expert Load Monitoring
# ─────────────────────────────────────────────

class MoELoadMonitor:
    """
    Tracks expert utilization across all layers.
    Detects routing collapse (all tokens → few experts).
    Call .update() each step, .report() every N steps.
    """

    def __init__(self, num_experts: int = 128, num_layers: int = 36):
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.reset()

    def reset(self):
        self.expert_counts = torch.zeros(
            self.num_layers, self.num_experts, dtype=torch.float32
        )
        self.n_steps = 0

    def update(self, router_indices: list):
        """
        router_indices: list of tensors, one per layer.
        Each tensor shape: (batch * seq_len, top_k)
        """
        for layer_idx, indices in enumerate(router_indices):
            if indices is None:
                continue
            flat = indices.reshape(-1).cpu()
            counts = torch.bincount(flat, minlength=self.num_experts).float()
            self.expert_counts[layer_idx] += counts
        self.n_steps += 1

    def report(self) -> dict:
        """Returns dict of MoE health metrics for W&B logging."""
        if self.n_steps == 0:
            return {}

        avg_counts = self.expert_counts / self.n_steps

        # Per-layer load std (lower = more balanced)
        load_std = avg_counts.std(dim=-1).mean().item()

        # Fraction of tokens going to top-1 most-used expert
        total_per_layer = avg_counts.sum(dim=-1, keepdim=True).clamp(min=1)
        load_frac = avg_counts / total_per_layer
        top1_frac = load_frac.max(dim=-1).values.mean().item()

        # Router entropy (higher = more uniform = healthier)
        # H = -sum(p * log(p))
        p = load_frac.clamp(min=1e-10)
        entropy = -(p * p.log()).sum(dim=-1).mean().item()
        max_entropy = math.log(self.num_experts)
        entropy_ratio = entropy / max_entropy  # 1.0 = perfectly uniform

        self.reset()

        return {
            "moe/expert_load_std": load_std,
            "moe/top1_expert_fraction": top1_frac,
            "moe/router_entropy": entropy,
            "moe/router_entropy_ratio": entropy_ratio,
        }


# ─────────────────────────────────────────────
# GPU Memory & Utilization
# ─────────────────────────────────────────────

class GPUMonitor:
    """Lightweight GPU stats via pynvml."""

    def __init__(self):
        try:
            pynvml.nvmlInit()
            self.available = True
        except Exception:
            self.available = False

    def report(self, local_rank: int = 0) -> dict:
        if not self.available:
            return {}
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return {
                "system/gpu_memory_gb": mem.used / 1e9,
                "system/gpu_memory_pct": mem.used / mem.total * 100,
                "system/gpu_utilization_pct": util.gpu,
            }
        except Exception:
            return {}


# ─────────────────────────────────────────────
# Token throughput estimator
# ─────────────────────────────────────────────

def estimate_mfu(
    model_active_params: int,
    tokens_per_sec: float,
    gpu_flops_bf16: float = 4.5e15,  # B200: ~4.5 PetaFLOPS BF16
) -> float:
    """
    Model FLOP Utilization (MFU).
    For transformer: ~6 × active_params FLOPs per token.
    MFU = actual_flops / peak_flops
    """
    flops_per_token = 6 * model_active_params
    actual_flops = flops_per_token * tokens_per_sec
    mfu = actual_flops / gpu_flops_bf16
    return mfu


# ─────────────────────────────────────────────
# Distributed helpers
# ─────────────────────────────────────────────

def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average a tensor across all ranks."""
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return tensor


def is_rank_zero() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def log_rank_zero(msg: str):
    if is_rank_zero():
        logger.info(msg)
