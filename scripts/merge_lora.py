#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into the base HF model and write safetensors."""
import argparse
import glob
import os
import shutil
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _patch_weight_converter_for_peft019():
    """PEFT 0.19+ clones WeightConverter with distributed_operation=…; transformers 5.8.1 omits those kwargs."""
    import transformers.core_model_loading as cml

    _orig_init = cml.WeightConverter.__init__

    def __init__(
        self,
        source_patterns,
        target_patterns,
        operations=None,
        *,
        distributed_operation=None,
        quantization_operation=None,
        **kwargs,
    ):
        del kwargs  # unused; tolerate future keyword additions from PEFT/transformers
        if operations is None:
            raise TypeError("WeightConverter requires operations")
        _orig_init(self, source_patterns, target_patterns, operations)
        if distributed_operation is not None:
            self.distributed_operation = distributed_operation
        if quantization_operation is not None:
            self.quantization_operation = quantization_operation

    cml.WeightConverter.__init__ = __init__


_patch_weight_converter_for_peft019()

from peft import PeftModel


def _normalize_training_adapter_state_dict(sd: dict) -> dict:
    """FSDP checkpoints saved raw ``…lora_{A,B}.default.weight`` keys; PEFT expects ``…lora_{A,B}.weight``."""
    if not sd or not any(".lora_" in k for k in sd):
        return sd
    if not any(".default.weight" in k for k in sd):
        return sd
    return {k.replace(".default.weight", ".weight", 1): v for k, v in sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--checkpoint-dir", default="")
    ap.add_argument("--keep-last-n", type=int, default=0)
    args = ap.parse_args()

    if os.path.isdir(args.output_dir):
        shutil.rmtree(args.output_dir)

    dtype = {"bfloat16": "auto", "float16": "float16", "float32": "float32"}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )
    adapter_bin = os.path.join(args.adapter_dir, "adapter_model.bin")
    if not os.path.isfile(adapter_bin):
        raise FileNotFoundError(f"Missing adapter weights: {adapter_bin}")
    raw_sd = torch.load(adapter_bin, map_location="cpu", weights_only=True)
    disk_sd = _normalize_training_adapter_state_dict(raw_sd)
    if disk_sd is not raw_sd:
        with tempfile.TemporaryDirectory(prefix="peft-merge-") as tmp:
            torch.save(disk_sd, os.path.join(tmp, "adapter_model.bin"))
            cfg_src = os.path.join(args.adapter_dir, "adapter_config.json")
            if os.path.isfile(cfg_src):
                shutil.copy2(cfg_src, tmp)
            model = PeftModel.from_pretrained(model, tmp, is_trainable=False)
    else:
        model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output_dir, safe_serialization=True)

    tok_path = args.adapter_dir
    if not os.path.isfile(os.path.join(tok_path, "tokenizer_config.json")):
        tok_path = args.base_model
    tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
    tok.save_pretrained(args.output_dir)

    if args.checkpoint_dir and args.keep_last_n > 0:
        merged_dirs = sorted(
            glob.glob(os.path.join(args.checkpoint_dir, "epoch-*-merged")),
            key=lambda p: int(p.rsplit("-step-", 1)[1].split("-")[0]),
        )
        for old in merged_dirs[: -args.keep_last_n]:
            if old != args.output_dir:
                shutil.rmtree(old)


if __name__ == "__main__":
    main()
