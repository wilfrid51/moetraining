import os
import glob
import json
import logging
import shutil
import subprocess
import sys
import torch
import torch.distributed as dist
from peft.utils.save_and_load import get_peft_model_state_dict
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

_gloo_cpu_group = None
# Max flat tensor per Gloo broadcast when using rank-0-only load (~1 GiB bf16).
_BROADCAST_CHUNK_ELEMS = 256 * 1024 * 1024


def get_gloo_cpu_group():
    """Gloo subgroup for CPU tensor broadcast (main process group is NCCL)."""
    global _gloo_cpu_group
    if _gloo_cpu_group is None:
        _gloo_cpu_group = dist.new_group(backend="gloo")
    return _gloo_cpu_group


def _broadcast_cpu_tensors_chunked(tensors: list[torch.Tensor], src: int = 0) -> None:
    """Broadcast CPU weights via Gloo in chunks (NCCL cannot broadcast CPU tensors)."""
    cpu_group = get_gloo_cpu_group()
    rank = dist.get_rank()
    chunk: list[torch.Tensor] = []
    chunk_elems = 0

    def flush() -> None:
        nonlocal chunk, chunk_elems
        if not chunk:
            return
        sizes = [t.numel() for t in chunk]
        total = sum(sizes)
        dtype = chunk[0].dtype
        if rank == src:
            flat = torch.cat([t.reshape(-1) for t in chunk])
        else:
            flat = torch.empty(total, dtype=dtype)
        dist.broadcast(flat, src=src, group=cpu_group)
        if rank != src:
            offset = 0
            for t, n in zip(chunk, sizes):
                t.copy_(flat[offset : offset + n].view_as(t))
                offset += n
        chunk = []
        chunk_elems = 0

    for t in tensors:
        if chunk and chunk_elems + t.numel() > _BROADCAST_CHUNK_ELEMS:
            flush()
        chunk.append(t)
        chunk_elems += t.numel()
    flush()


def _load_base_model_rank0_broadcast(config, model_path: str, rank: int):
    """Rank 0 loads from disk; other ranks allocate empty shells; sync via Gloo."""
    from transformers import AutoModelForCausalLM

    if rank == 0:
        logger.info(f"Rank 0: Loading base model from {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )
    else:
        model = AutoModelForCausalLM.from_config(config)
        model = model.to(torch.bfloat16)

    tensors = [p.data for _, p in model.named_parameters()]
    tensors.extend(b.data for _, b in model.named_buffers() if b.numel() > 0)
    _broadcast_cpu_tensors_chunked(tensors, src=0)
    return model


def load_base_model_cpu(config, model_path: str, rank: int):
    """
    Load identical HF weights on every rank.

    Default: each rank reads from ``model_path`` (fast, no CPU broadcast).
    Set env ``LOAD_BASE_RANK0_ONLY=1`` for rank-0 disk load + Gloo broadcast
    (saves duplicate disk I/O on very large checkpoints).
    """
    from transformers import AutoModelForCausalLM

    rank0_only = os.environ.get("LOAD_BASE_RANK0_ONLY", "0").lower() in (
        "1",
        "true",
        "yes",
    )
    if rank0_only:
        model = _load_base_model_rank0_broadcast(config, model_path, rank)
    else:
        logger.info(f"Rank {rank}: Loading base model from {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )

    dist.barrier()
    if rank == 0:
        logger.info("Base weights ready on all ranks.")
    return model


def _gather_lora_state_dict(model: torch.nn.Module) -> dict:
    """Gather LoRA weights from FSDP DTensors. **All ranks must call this.**"""
    rank = dist.get_rank()
    adapter_sd: dict = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" not in name:
                continue
            t = p.data
            if hasattr(t, "full_tensor"):
                t = t.full_tensor()
            else:
                t = t.detach()
            if rank == 0:
                adapter_sd[name] = t.cpu()
    return adapter_sd


def save_lora_checkpoint(model, optimizer, step: int, loss: float, cfg):
    """Save LoRA adapter + optimizer. All ranks participate in FSDP gathers; rank 0 writes disk."""
    rank = dist.get_rank()
    save_dir = os.path.join(cfg.checkpoint_dir, f"step-{step:06d}")

    adapter_sd = _gather_lora_state_dict(model)

    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        # PEFT/HF disk format uses …lora_{A,B}.weight (adapter name stripped). Raw training keys use …lora_{A,B}.default.weight;
        # saving raw keys breaks PeftModel.from_pretrained / merge (double-insert of `.default`).
        disk_sd = get_peft_model_state_dict(
            model,
            state_dict=adapter_sd,
            adapter_name="default",
        )
        torch.save(disk_sd, os.path.join(save_dir, "adapter_model.bin"))
        torch.save(
            {"step": step, "loss": loss, "optimizer": optimizer.state_dict()},
            os.path.join(save_dir, "optimizer.pt"),
        )
        with open(os.path.join(save_dir, "train_state.json"), "w") as f:
            json.dump({"step": step, "loss": loss}, f, indent=2)

        if hasattr(model, "peft_config") and model.peft_config:
            pc = next(iter(model.peft_config.values()))
            pc.save_pretrained(save_dir)

        logger.info(f"Saved LoRA checkpoint → {save_dir}")

        all_ckpts = sorted(
            glob.glob(os.path.join(cfg.checkpoint_dir, "step-*")),
            key=lambda x: int(x.split("-")[-1]),
        )
        for old in all_ckpts[: -cfg.keep_last_n]:
            shutil.rmtree(old)
            logger.info(f"  Removed old checkpoint: {old}")

    dist.barrier()
    return save_dir


def _merge_script_path() -> str:
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts", "merge_lora.py")
    )


def schedule_full_merge_safetensors(
    cfg,
    adapter_dir: str,
    step: int,
    epoch: int,
    model_path: str,
) -> None:
    """Rank 0: start merge in a background process so training GPUs are not blocked."""
    if dist.get_rank() != 0:
        return

    out_dir = os.path.join(
        cfg.checkpoint_dir,
        f"epoch-{epoch:04d}-step-{step:06d}-merged",
    )
    merge_py = _merge_script_path()
    if not os.path.isfile(merge_py):
        raise FileNotFoundError(f"merge_lora.py not found: {merge_py}")

    log_path = os.path.join(cfg.checkpoint_dir, f"merge-step-{step:06d}.log")
    logger.info(
        f"Scheduling background merge (step {step}) → {out_dir} (log: {log_path})"
    )
    with open(log_path, "w", encoding="utf-8") as log_f:
        subprocess.Popen(
            [
                sys.executable,
                merge_py,
                "--base-model",
                model_path,
                "--adapter-dir",
                adapter_dir,
                "--output-dir",
                out_dir,
                "--dtype",
                "bfloat16",
                "--checkpoint-dir",
                cfg.checkpoint_dir,
                "--keep-last-n",
                str(cfg.keep_last_full_n),
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def load_lora_checkpoint(model, optimizer, resume_from: str, rank: int) -> int:
    """Load adapter_model.bin into current model (all ranks must run)."""
    path = os.path.join(resume_from, "adapter_model.bin")
    if not os.path.isfile(path):
        if rank == 0:
            logger.warning(f"No adapter_model.bin at {resume_from}; starting step 0.")
        return 0

    state = torch.load(path, map_location="cpu", weights_only=True)
    missing = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" not in name:
                continue
            blob_key = name
            if blob_key not in state and name.endswith(".weight") and ".default.weight" in name:
                blob_key = name.replace(".default.weight", ".weight", 1)
            if blob_key not in state:
                continue
            src = state[blob_key].to(device=p.device, dtype=p.dtype)
            if p.data.shape == src.shape:
                p.data.copy_(src)
            else:
                missing.append(name)
    if rank == 0 and missing:
        logger.warning(f"Skipped {len(missing)} adapter keys (shape mismatch): {missing[:5]}")

    opt_path = os.path.join(resume_from, "optimizer.pt")
    if os.path.isfile(opt_path):
        blob = torch.load(opt_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(blob["optimizer"])
        step = int(blob["step"])
        if rank == 0:
            logger.info(f"Resumed optimizer from step {step}")
        return step

    return 0
