# vLLM + Qwen3.5-122B-A10B-FP8 on NVIDIA DGX Spark

> **This repository has been archived and consolidated into [spark_vllm_docker](https://github.com/JungkwanBan/spark_vllm_docker).**
> All future updates will be made in the unified repository.

[한국어](README.ko.md)

Serve **Qwen/Qwen3.5-122B-A10B-FP8** across two NVIDIA DGX Spark nodes using vLLM with Ray-based tensor parallelism over a 200 Gbps RoCE interconnect.

## Architecture

```
┌─────────────────────┐  200Gbps RoCE  ┌─────────────────────┐
│   spark01 (head)    │◄──────────────►│   spark02 (worker)  │
│   GB10 GPU (SM121)  │   10.10.10.x   │   GB10 GPU (SM121)  │
│   Ray head + vLLM   │                │   Ray worker         │
│   :8000 (API)       │                │                      │
└─────────────────────┘                └─────────────────────┘
```

- **Model**: Qwen3.5-122B-A10B-FP8 (Mixture-of-Experts, FP8 quantized)
- **Tensor Parallelism**: TP=2 across two DGX Spark nodes via Ray
- **Interconnect**: 200 Gbps RoCE (RDMA over Converged Ethernet)
- **Base Image**: `nvcr.io/nvidia/pytorch:26.01-py3`
- **GPU Arch**: SM121 (NVIDIA Blackwell GB10)

## Prerequisites

- 2x NVIDIA DGX Spark (or any GB10/Blackwell aarch64 system)
- NVIDIA Container Toolkit installed
- 200 Gbps RoCE or InfiniBand connectivity between nodes
- Docker with BuildKit enabled
- Model weights downloaded to both nodes

### Download Model Weights

```bash
# Using huggingface-cli (install with: pip install huggingface-hub)
huggingface-cli download Qwen/Qwen3.5-122B-A10B-FP8 \
  --local-dir /path/to/Qwen_Qwen3.5-122B-A10B-FP8
```

## Build

### Quick Build (both nodes)

```bash
git clone https://github.com/<your-username>/vllm-qwen3.5-dgx-spark.git
cd vllm-qwen3.5-dgx-spark

# Build the image (multi-stage: compiles FlashInfer for SM121, installs vLLM nightly)
docker buildx build -t vllm-spark:qwen3.5-fp8 --load .
```

> **Note**: The FlashInfer compilation stage takes a long time on the first build. Subsequent builds benefit from Docker BuildKit cache.

### Build on One Node, Transfer to the Other

```bash
# Build on spark01
docker buildx build -t vllm-spark:qwen3.5-fp8 --load .

# Transfer to spark02
docker save vllm-spark:qwen3.5-fp8 | ssh spark02 docker load
```

### Custom Build Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `BUILD_JOBS` | `16` | Parallel build jobs |
| `FLASHINFER_REF` | `main` | FlashInfer git ref (branch/tag/SHA) |
| `FLASHINFER_REPO` | `https://github.com/flashinfer-ai/flashinfer.git` | FlashInfer repository |
| `CUTLASS_REF` | `main` | CUTLASS git ref |
| `CUTLASS_REPO` | `https://github.com/NVIDIA/cutlass.git` | CUTLASS repository |
| `VLLM_VERSION` | `vllm==0.16.1rc1.dev75+ge3691988d.cu130` | vLLM wheel specifier |
| `TRANSFORMERS_VER` | `5.2.0` | transformers version |
| `TORCH_CUDA_ARCH_LIST` | `12.1a` | Target CUDA architecture |

```bash
# Example: pin to specific FlashInfer commit
docker buildx build \
  --build-arg FLASHINFER_REF=v0.2.3 \
  --build-arg BUILD_JOBS=8 \
  -t vllm-spark:qwen3.5-fp8 --load .
```

## Deploy

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env with your actual paths, IPs, and interface names
```

Key settings in `.env`:

```bash
# Path to model weights (must exist on both nodes)
MODEL_PATH=/path/to/Qwen_Qwen3.5-122B-A10B-FP8

# RoCE interface IPs (check with: ip addr show)
HEAD_ROCE_IP=10.10.10.1
WORKER_ROCE_IP=10.10.10.2

# Network interface names (check with: ip link show / ibstat)
ROCE_IF_NAME=enp1s0f0np0
IB_HCA_NAME=rocep1s0f0
```

### 2. Discover Network Interfaces

```bash
# Find RoCE / Ethernet interface name
ip link show | grep "state UP"

# Find InfiniBand HCA name
ls /sys/class/infiniband/
# or: ibstat
```

### 3. Start the Cluster

Copy `.env` and `docker-compose.yml` to both nodes, then:

```bash
# On spark02 (worker) - start first or in any order
docker compose --profile worker up -d

# On spark01 (head) - waits for worker to join before serving
docker compose --profile head up -d
```

The head node automatically waits for the worker to join the Ray cluster before starting the vLLM server.

### 4. Verify

```bash
# Check logs
docker logs -f vllm-qwen3.5-122b-fp8-head

# Test the API (from any machine that can reach spark01)
curl http://spark01:8000/v1/models

curl http://spark01:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-122B-A10B-FP8",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'
```

### 5. Stop

```bash
# On each node
docker compose --profile head down    # spark01
docker compose --profile worker down  # spark02
```

## Serving Parameters

Configured via `.env`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `HOST_PORT` | `8000` | API listen port |
| `MAX_MODEL_LEN` | `65536` | Maximum sequence length |
| `MAX_NUM_SEQS` | `4` | Maximum concurrent sequences |
| `GPU_MEMORY_UTILIZATION` | `0.90` | GPU memory fraction for KV cache |
| `SWAP_SPACE` | `0` | CPU swap space in GB |
| `MAX_NUM_BATCHED_TOKENS` | `32768` | Maximum tokens per batch |

## Patches Applied

This build includes the following patches to fix known issues:

1. **fastsafetensors natural sort** - Fixes incorrect weight file ordering in multi-node `fastsafetensors` loading ([vllm#34180](https://github.com/vllm-project/vllm/issues/34180))
2. **Qwen3.5 MoE RoPE validation fix** - Converts `ignore_keys_at_rope_validation` from `list` to `set` for compatibility with transformers 5.x which uses the `|` operator
3. **FlashInfer cubin cache** - Skips re-downloading cubins that are already cached and verified

These patches may become unnecessary as upstream projects incorporate the fixes.

## Troubleshooting

### Worker not joining the Ray cluster
- Verify RoCE connectivity: `ping -c 3 <HEAD_ROCE_IP>` from the worker node
- Check that `ROCE_IF_NAME` and `IB_HCA_NAME` match your actual interface names
- Inspect worker logs: `docker logs vllm-qwen3.5-122b-fp8-worker`

### Out of memory during model loading
- Reduce `GPU_MEMORY_UTILIZATION` (e.g., `0.85`)
- Reduce `MAX_MODEL_LEN` or `MAX_NUM_SEQS`

### FlashInfer build fails
- Ensure you have enough RAM (>32 GB recommended) during build
- Try reducing `BUILD_JOBS` (e.g., `--build-arg BUILD_JOBS=8`)

## Acknowledgments

- [vLLM](https://github.com/vllm-project/vllm) - High-throughput LLM serving engine
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) - Kernel library for LLM serving
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) - CUDA Templates for Linear Algebra
- [spark-vllm-docker](https://github.com/christopherowen/spark-vllm-mxfp4-docker) - Original DGX Spark vLLM Docker setup by Christopher Owen
- [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8) - Qwen team at Alibaba

## License

MIT
