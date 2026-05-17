"""
Teutonic / Qwen3-MoE — FSDP2 + LoRA continued pretraining.

Fused MoE experts (`Qwen3MoeExperts` use 3D weight tensors), so naive per-expert
`ColwiseParallel` TP does not apply. We shard the full model with FSDP2 and
train only LoRA adapters for a small optimizer footprint.

Defaults target:
  model: /root/workspace/models/scoutminer/Teutonic-LXXX-5HBDijFD-auto12
  data:  /root/workspace/pretraining/dataset
"""

import os
import glob
import math
import time
import logging
import argparse
import json

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.distributed as dist
from torch.distributed import DeviceMesh
from torch.distributed._composable.fsdp import (
    fully_shard,
    MixedPrecisionPolicy,
    CPUOffloadPolicy,
    OffloadPolicy,
)

from transformers import AutoConfig
from peft import LoraConfig, get_peft_model, TaskType

import wandb

from dataloader import build_dataloader, count_global_sequences
from checkpoint import (
    save_lora_checkpoint,
    load_base_model_cpu,
    load_lora_checkpoint,
    schedule_full_merge_safetensors,
)
from utils import GPUMonitor


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _decoder_layers(model: torch.nn.Module):
    """Resolve `...layers` for CausalLM + PEFT wrappers."""
    m = model
    if hasattr(m, "base_model"):
        m = m.base_model
    if hasattr(m, "model"):
        m = m.model
    if hasattr(m, "model"):
        m = m.model
    return m.layers


def _maybe_resolve_local_dir(path: str) -> str:
    resolved = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(resolved):
        raise FileNotFoundError(f"Not a directory: {resolved}")
    if not os.path.isfile(os.path.join(resolved, "config.json")):
        raise FileNotFoundError(f"No config.json in {resolved}")
    return resolved


def _validate_pretoken_vocab(model_dir: str, shard_dir: str, rank: int) -> None:
    """Fail fast when .npy token ids are out of range for the model embedding table."""
    if rank != 0:
        return
    with open(os.path.join(model_dir, "config.json")) as f:
        vocab_size = int(json.load(f)["vocab_size"])
    shards = sorted(glob.glob(os.path.join(shard_dir, "*.npy")))
    if not shards:
        raise FileNotFoundError(f"No .npy shards in {shard_dir}")
    sample = shards[0]
    arr = np.load(sample, mmap_mode="r")
    max_id = int(arr.max())
    if max_id >= vocab_size:
        raise ValueError(
            f"Pretoken shard {sample} has token id {max_id} >= model vocab_size "
            f"{vocab_size} ({model_dir}). Shards under {shard_dir} look Teutonic/Gemma "
            f"(~262144 vocab); use a matching Teutonic checkpoint or retokenize for this model."
        )
    logger.info(
        f"Pretoken vocab OK: max_id={max_id} < vocab_size={vocab_size} (sample {os.path.basename(sample)})"
    )


@dataclass
class TrainConfig:
    model_path: str = (
        "/root/workspace/models/scoutminer/Teutonic-LXXX-5HBDijFD-auto12"
    )
    shard_dir: str = "/root/workspace/pretraining/dataset"
    seq_len: int = 2048

    max_steps: int = 10_000
    warmup_steps: int = 200
    # LoRA: higher peak LR helps loss drop quickly on adapters (watch stability).
    learning_rate: float = 5e-4
    min_lr: float = 5e-6
    lr_init: float = 1e-6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8

    per_gpu_batch_size: int = 1
    grad_accum_steps: int = 16

    # MoE FFN uses fused `nn.Parameter` tensors, not Linear `gate_proj`/`up_proj`; use `target_parameters` below.
    lora_rank: int = 16
    lora_alpha: int = 32
    # PEFT ParamWrapper (expert tensors) does not support lora_dropout > 0.
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ]
    )
    # Suffix match on `...mlp.experts.gate_up_proj` / `...down_proj` (see peft `target_parameters` docs).
    lora_target_parameters: List[str] = field(
        default_factory=lambda: ["experts.gate_up_proj", "experts.down_proj"]
    )
    # If True, skip expert-parameter LoRA (much smaller trainable set; MoE path has no gate_proj Linear).
    lora_attention_only: bool = False

    router_aux_loss_coef: float = 0.001
    z_loss_coef: float = 1e-4
    # Saves a lot of VRAM if False (no router logits in outputs → no aux/z in graph).
    output_router_logits: bool = False

    save_every: int = 10
    save_full_every_epochs: int = 0
    save_full_every_steps: int = 0  # if > 0, merged safetensors every N steps; 0 = LoRA-only checkpoints
    keep_last_full_n: int = 2
    checkpoint_dir: str = "/root/workspace/checkpoints/lora-run"
    keep_last_n: int = 3
    resume_from: Optional[str] = None

    log_every: int = 10
    wandb_project: str = "teutonic-moe-82b"
    wandb_run_name: str = "lora-fsdp-scoutminer"

    seed: int = 42
    fsdp_cpu_offload: bool = False
    fsdp_backward_prefetch: bool = False
    dataloader_num_workers: int = 2


def get_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr_init + (cfg.learning_rate - cfg.lr_init) * (
            step / max(1, cfg.warmup_steps)
        )
    progress = (step - cfg.warmup_steps) / max(
        1, cfg.max_steps - cfg.warmup_steps
    )
    return cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * (
        0.5 * (1.0 + math.cos(math.pi * progress))
    )


def compute_z_loss(router_logits: torch.Tensor, coef: float) -> torch.Tensor:
    log_z = torch.logsumexp(router_logits, dim=-1)
    return coef * (log_z ** 2).mean()


def _disable_fsdp_implicit_backward_prefetch(model: torch.nn.Module) -> None:
    if not hasattr(model, "set_modules_to_backward_prefetch"):
        return
    model.set_modules_to_backward_prefetch([model])
    for layer in _decoder_layers(model):
        if hasattr(layer, "set_modules_to_backward_prefetch"):
            layer.set_modules_to_backward_prefetch([layer])


def setup_model(cfg: TrainConfig, mesh: DeviceMesh) -> torch.nn.Module:
    rank = dist.get_rank()
    model_dir = _maybe_resolve_local_dir(cfg.model_path)

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config.use_cache = False
    config.output_router_logits = cfg.output_router_logits

    model = load_base_model_cpu(config, model_dir, rank)

    target_params = [] if cfg.lora_attention_only else list(cfg.lora_target_parameters)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        target_parameters=target_params or None,
        bias="none",
        modules_to_save=[],
    )
    model = get_peft_model(model, lora_config)
    if rank == 0:
        model.print_trainable_parameters()

    model = model.cuda()

    offload: OffloadPolicy = (
        CPUOffloadPolicy(pin_memory=True) if cfg.fsdp_cpu_offload else OffloadPolicy()
    )
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        output_dtype=torch.bfloat16,
    )

    causal_lm = model.base_model.model
    backbone = causal_lm.model
    for layer in backbone.layers:
        fully_shard(
            layer,
            mesh=mesh,
            mp_policy=mp,
            offload_policy=offload,
            reshard_after_forward=True,
        )
    # embed_tokens, norm, lm_head stay unsharded (full copy per rank; frozen base weights).

    if not cfg.fsdp_backward_prefetch:
        _disable_fsdp_implicit_backward_prefetch(backbone)

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    if rank == 0:
        logger.info(
            "Model ready — FSDP2 on decoder + causal wrapper, "
            f"LoRA r={cfg.lora_rank} α={cfg.lora_alpha}, "
            f"output_router_logits={cfg.output_router_logits}"
        )
    return model


def train(cfg: TrainConfig):
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(local_rank)
    torch.manual_seed(cfg.seed + rank)

    mesh = DeviceMesh("cuda", list(range(world_size)))

    model_dir = _maybe_resolve_local_dir(cfg.model_path)
    _validate_pretoken_vocab(model_dir, cfg.shard_dir, rank)
    dist.barrier()

    if rank == 0:
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=vars(cfg),
        )

    model = setup_model(cfg, mesh)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        n = sum(p.numel() for p in trainable)
        logger.info(f"Optimizer on {n:,} trainable params ({n / 1e6:.2f}M)")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.lr_init,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=not cfg.fsdp_cpu_offload,
    )

    loader = build_dataloader(
        shard_dir=cfg.shard_dir,
        seq_len=cfg.seq_len,
        batch_size=cfg.per_gpu_batch_size,
        rank=rank,
        world_size=world_size,
        num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed,
    )

    effective_batch_tokens = (
        cfg.per_gpu_batch_size * world_size * cfg.grad_accum_steps * cfg.seq_len
    )
    seqs_per_step = (
        world_size * cfg.per_gpu_batch_size * cfg.grad_accum_steps
    )
    total_seqs = count_global_sequences(cfg.shard_dir, cfg.seq_len)
    steps_per_epoch = max(1, total_seqs // seqs_per_step)
    if cfg.save_full_every_steps > 0:
        full_save_interval = cfg.save_full_every_steps
    else:
        full_save_interval = cfg.save_full_every_epochs * steps_per_epoch

    if rank == 0:
        logger.info(
            f"Effective batch: {effective_batch_tokens:,} tokens/step "
            f"({effective_batch_tokens / 1e6:.3f}M)"
        )
        logger.info(
            f"Dataset: {total_seqs:,} sequences, ~{steps_per_epoch:,} steps/epoch "
            f"({world_size} GPUs × batch {cfg.per_gpu_batch_size} × accum {cfg.grad_accum_steps})"
        )
        if cfg.save_full_every_steps > 0:
            logger.info(
                f"Full safetensors save every {cfg.save_full_every_steps} steps "
                f"(keep_last_full_n={cfg.keep_last_full_n})"
            )
        elif cfg.save_full_every_epochs > 0:
            logger.info(
                f"Full safetensors save every {cfg.save_full_every_epochs} epochs "
                f"({full_save_interval:,} steps; keep_last_full_n={cfg.keep_last_full_n})"
            )
            if full_save_interval > cfg.max_steps:
                logger.warning(
                    f"First full save at step {full_save_interval} exceeds max_steps "
                    f"{cfg.max_steps}; set SAVE_FULL_EVERY_STEPS for shorter runs."
                )
        else:
            logger.info(
                "Merged full-model saves disabled (LoRA adapter only); "
                "set --save-full-every-steps or --save-full-every-epochs to merge in the background."
            )

    start_step = 0
    if cfg.resume_from:
        start_step = load_lora_checkpoint(model, optimizer, cfg.resume_from, rank)

    model.train()
    data_iter = iter(loader)
    gpu_monitor = GPUMonitor()
    t0 = time.time()

    decoder_layers = _decoder_layers(model)

    for step in range(start_step, cfg.max_steps):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = total_aux = total_z = 0.0

        for accum in range(cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].cuda(non_blocking=True)
            # Match commit eval: labels == input_ids; HF loss uses labels[..., 1:].
            labels = input_ids

            sync_grads = accum == cfg.grad_accum_steps - 1
            for layer in decoder_layers:
                layer.set_requires_gradient_sync(sync_grads)

            outputs = model(
                input_ids=input_ids,
                labels=labels,
                output_router_logits=cfg.output_router_logits,
            )

            lm_loss = outputs.loss
            aux = getattr(outputs, "aux_loss", None)
            if aux is None:
                aux_t = lm_loss * 0.0
            else:
                aux_t = aux

            z_t = torch.zeros((), device=lm_loss.device, dtype=lm_loss.dtype)
            if cfg.output_router_logits and getattr(outputs, "router_logits", None):
                rls = [x for x in outputs.router_logits if x is not None]
                if rls:
                    z_t = sum(
                        compute_z_loss(rl, cfg.z_loss_coef) for rl in rls
                    ) / len(rls)

            loss = (lm_loss + aux_t + z_t) / cfg.grad_accum_steps
            loss.backward()

            total_loss += float(lm_loss.detach()) / cfg.grad_accum_steps
            total_aux += float(aux_t.detach()) / cfg.grad_accum_steps
            total_z += float(z_t.detach()) / cfg.grad_accum_steps

        torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
        optimizer.step()

        if (step + 1) % cfg.log_every == 0 and rank == 0:
            t1 = time.time()
            tok_s = effective_batch_tokens * cfg.log_every / max(t1 - t0, 1e-6)
            t0 = t1
            stats = gpu_monitor.report(local_rank)
            logger.info(
                f"step={step+1:6d} | loss={total_loss:.4f} | aux={total_aux:.5f} | "
                f"z={total_z:.6f} | lr={lr:.2e} | tok/s={tok_s:,.0f} | "
                f"gpu_mem={stats.get('system/gpu_memory_gb', 0):.1f}GB"
            )
            wandb.log(
                {
                    "train/loss": total_loss,
                    "train/aux_loss": total_aux,
                    "train/z_loss": total_z,
                    "train/lr": lr,
                    "train/tokens_per_sec": tok_s,
                    "train/step": step + 1,
                    **stats,
                }
            )

        need_lora_save = (step + 1) % cfg.save_every == 0
        need_full_save = (
            full_save_interval > 0 and (step + 1) % full_save_interval == 0
        )
        if need_lora_save or need_full_save:
            adapter_dir = save_lora_checkpoint(
                model, optimizer, step + 1, total_loss, cfg
            )
            if need_full_save:
                epoch = (step + 1) // steps_per_epoch
                schedule_full_merge_safetensors(
                    cfg, adapter_dir, step + 1, epoch, model_dir
                )

    if rank == 0:
        save_lora_checkpoint(model, optimizer, cfg.max_steps, total_loss, cfg)
        logger.info("Training complete.")
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=TrainConfig.model_path)
    p.add_argument("--shard_dir", type=str, default=TrainConfig.shard_dir)
    p.add_argument("--checkpoint_dir", type=str, default=TrainConfig.checkpoint_dir)
    p.add_argument("--max_steps", type=int, default=TrainConfig.max_steps)
    p.add_argument("--per_gpu_batch_size", type=int, default=TrainConfig.per_gpu_batch_size)
    p.add_argument("--grad_accum_steps", type=int, default=TrainConfig.grad_accum_steps)
    p.add_argument("--learning_rate", type=float, default=TrainConfig.learning_rate)
    p.add_argument("--warmup_steps", type=int, default=TrainConfig.warmup_steps)
    p.add_argument("--seq_len", type=int, default=TrainConfig.seq_len)
    p.add_argument("--lora_rank", type=int, default=TrainConfig.lora_rank)
    p.add_argument("--lora_alpha", type=int, default=TrainConfig.lora_alpha)
    p.add_argument(
        "--lora-attention-only",
        dest="lora_attention_only",
        action="store_true",
        help="LoRA on attention Linear layers only (no expert nn.Parameter adapters; lowest adapter VRAM).",
    )
    p.add_argument("--wandb_run_name", type=str, default=TrainConfig.wandb_run_name)
    p.add_argument("--save_every", type=int, default=TrainConfig.save_every)
    p.add_argument(
        "--save-full-every-epochs",
        dest="save_full_every_epochs",
        type=int,
        default=TrainConfig.save_full_every_epochs,
    )
    p.add_argument(
        "--save-full-every-steps",
        dest="save_full_every_steps",
        type=int,
        default=TrainConfig.save_full_every_steps,
        help="If > 0, save merged safetensors every N steps (overrides --save-full-every-epochs).",
    )
    p.add_argument(
        "--keep-last-full-n",
        dest="keep_last_full_n",
        type=int,
        default=TrainConfig.keep_last_full_n,
    )
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fsdp_cpu_offload", action="store_true")
    p.add_argument(
        "--output_router_logits",
        action="store_true",
        help="Return router logits (enables HF aux + z-loss; uses more VRAM).",
    )
    p.set_defaults(output_router_logits=False)
    p.add_argument(
        "--fsdp-backward-prefetch",
        dest="fsdp_backward_prefetch",
        action="store_true",
    )
    p.set_defaults(fsdp_backward_prefetch=False)
    args = p.parse_args()
    cfg = TrainConfig(**vars(args))
    train(cfg)
