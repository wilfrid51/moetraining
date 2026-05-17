#!/bin/bash
set -euo pipefail

NUM_GPUS=${1:-2}
MODEL_PATH=${MODEL_PATH:-"/root/workspace/models/merged/merged_20260515_181832_bb02ca66"}
SHARD_DIR=${SHARD_DIR:-"/root/workspace/pretraining/dataset"}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"/root/workspace/checkpoints/lora-run"}
# LoRA adapter checkpoint every N steps (first save at step N, 2N, …). Default 10.
SAVE_EVERY=${SAVE_EVERY:-10}
WANDB_RUN_NAME=${WANDB_RUN_NAME:-"lora-fsdp-$(date +%Y%m%d-%H%M)"}
LORA_RANK=${LORA_RANK:-16}
RESUME_FROM=${RESUME_FROM:-""}
# Merged full-model safetensors (background merge_lora) — off by default; only LoRA adapter checkpoints.
SAVE_FULL_EVERY_STEPS=${SAVE_FULL_EVERY_STEPS:-0}
# Optional: SAVE_FULL_EVERY_EPOCHS=20 merges every N epochs instead of steps (leave SAVE_FULL_EVERY_STEPS=0).
SAVE_FULL_EVERY_EPOCHS=${SAVE_FULL_EVERY_EPOCHS:-0}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1

echo "═══════════════════════════════════════════"
echo " Teutonic-MoE 82B  |  FSDP2 + LoRA"
echo " GPUs: $NUM_GPUS   |  LoRA rank: $LORA_RANK"
echo " Model: $MODEL_PATH"
echo " Checkpoints: $CHECKPOINT_DIR  (every $SAVE_EVERY steps)"
echo "═══════════════════════════════════════════"

RESUME_ARG=""
if [ -n "$RESUME_FROM" ]; then
    RESUME_ARG="--resume_from $RESUME_FROM"
fi

if [ "$SAVE_FULL_EVERY_EPOCHS" != "0" ]; then
    FULL_SAVE_ARGS="--save-full-every-epochs $SAVE_FULL_EVERY_EPOCHS --save-full-every-steps 0"
else
    FULL_SAVE_ARGS="--save-full-every-steps $SAVE_FULL_EVERY_STEPS"
fi

torchrun \
    --standalone \
    --nproc_per_node=$NUM_GPUS \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:29500 \
    src/train.py \
        --model_path         "$MODEL_PATH" \
        --shard_dir          "$SHARD_DIR" \
        --checkpoint_dir     "$CHECKPOINT_DIR" \
        --save_every         $SAVE_EVERY \
        --max_steps          5000 \
        --per_gpu_batch_size 2 \
        --grad_accum_steps   8 \
        --learning_rate      2e-4 \
        --warmup_steps       300 \
        --lora_rank          $LORA_RANK \
        --lora_alpha         $((LORA_RANK * 2)) \
        --wandb_run_name     "$WANDB_RUN_NAME" \
        $FULL_SAVE_ARGS \
        $RESUME_ARG
