FROM nvcr.io/nvidia/pytorch:25.04-py3

WORKDIR /workspace

# System deps
RUN apt-get update && apt-get install -y \
    git curl wget htop nvtop \
    libopenmpi-dev openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Flash Attention 3 for B200 (Blackwell native)
RUN pip install flash-attn==2.8.0 --no-build-isolation

# Copy training code
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

# Environment
ENV PYTHONPATH=/workspace
ENV TOKENIZERS_PARALLELISM=false
ENV NCCL_DEBUG=WARN
ENV TORCH_NCCL_ASYNC_ERROR_HANDLING=1
ENV CUDA_DEVICE_MAX_CONNECTIONS=1

CMD ["bash"]
