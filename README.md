# nemochonk-hip

[日本語版 README はこちら (README.ja.md)](README.ja.md)

A standalone, zero-dependency C++20/HIP inference engine and OpenAI-compatible HTTP/SSE server for **`NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano Preview: 95.2B total / 6.7B active parameters), running directly from the official 4-shard `safetensors` checkpoint without `llama.cpp`, Python, or vLLM.

Designed for asymmetric dual-GPU consumer AMD hardware: **RX 7800 XT (`gfx1101`, 16 GB) + RX 9060 XT (`gfx1200`, 16 GB) + Ryzen 5 3600 (6C/12T, DDR4-3200)** on **ROCm 10.2**, achieving **~40 tok/s decode** and **185–212 tok/s prefill** at **131,072 context**.

## Highlights

- **Direct `safetensors` loading (no re-quantization pipeline)**:
  - Runs native MXFP4 (`e2m1 + ue8m0`) routed experts directly.
  - Packs FP8 (`e4m3fn + block-32 ue8m0`) trunk weights, GDP linear-attention projections, MoE `down_proj`/`up_proj`, and the distributed LM head in parallel at load time (all togglable back to BF16 via env vars; router `gate_w` remains BF16).
  - Unmaps shards immediately after loading to avoid double page-cache pressure.
- **Bandwidth-proportional Asymmetric Tensor Parallel (BIA-TP) + 2-tier Host Arena**:
  - Trunk layers split 62.5% : 37.5% across GPU 0 / GPU 1 (GDP `15:9`, DSA `10:6`, Dense FFN `7680:4608`, Shared Expert `2560:1536`, LM head `163840:98304`) with a 4-slot system-scope coherent AllReduce fused into WideResidual Write.
  - **15 of 28 MoE layers resident in dual-GPU VRAM** (`1952 : 2144` inverse-tilted Intra-Expert TP) at `--ctx 131072` with >250 MiB free VRAM on both cards.
  - Remaining 13 host MoE layers split between **Arena 1** (`hipHostMallocMapped`, 12 layers = 19.12 GiB < 23.48 GiB GTT) and **Arena 2** (`MAP_ANONYMOUS|MAP_POPULATE`, 1 layer + `tok_embeddings` = 3.09 GiB).
- **Custom HIP & AVX2 kernels**:
  - **Dual-regime static HIP Graphs**: separate zero-leak static graphs for `pos < 2048` and `pos >= 2048` (with fixed-grid FP8 indexer scores, 1024-thread 3-pass histogram top-k, and Split-KV FlashDecoding), eliminating decode drift at depth.
  - **Fused kernels**: 6-in-1 GDP projection, strided Conv1d+SiLU, fused 3-Householder GDP recurrence + RMSNormGated, fused `gemm_fp8 + clamped_relu2`, and packed 1.6 KB host-layer D2H handoff.
  - **Hybrid H1+H2 Host MoE**: 6-thread AVX2 `vpmaddubsw/vpmaddwd` CPU pool (idle-parking CV barrier, 0% idle CPU; 4-token weight-unpack amortization for prefill) overlapped with GPU 1 Gen4 x16 mapped DMA (`4:6` split on decode).
  - **On-device `min_p` compaction**: filters 262k FP32 logits on GPU and transfers only surviving candidates (<1 KB) for exact CPU `top_p` + RNG.
- **Native Tekken v15 tokenizer & OpenAI-compatible HTTP/SSE server**:
  - `/health`, `/v1/models`, `/v1/chat/completions` with streaming SSE, `[THINK]` reasoning separation, `[TOOL_CALLS]` parsing, `reasoning_effort`, `json_schema`, and multi-slot Host RAM prefix-state caching.
  - Optional native 3-token MTP speculative decoding (`--mtp`).

## Benchmarks (`--ctx 131072`, ROCm 10.2.0)

Hardware: RX 7800 XT (PCIe Gen3 x4) + RX 9060 XT (PCIe Gen4 x16) + Ryzen 5 3600 (6C/12T) + 48 GB DDR4-3200.

| Metric | Measured |
|---|---|
| Short-context decode (HTTP server, non-greedy) | **39.5–40.95 tok/s** |
| Depth decode (6.1k–48k context, `pos >= 2048` HIP Graph) | **39.16–39.63 tok/s** (zero depth drift) |
| Prefill (`pp 512` / 6.1k server prompt) | **211.9 tok/s** / **184.6 tok/s** |
| Free VRAM after full workload (`--ctx 131072`, 15 VRAM MoE layers) | **GPU 0: 416 MiB / GPU 1: 257 MiB** (0–1 MiB leak) |
| Golden numerical verification (`--verify-golden`, BF16 GDP) | Block 0 `cos=0.9999900`, Block 3 `cos=0.9999889`, Router `40/40` |
| Greedy agreement vs BF16 reference (`bench/greedy_agreement.py`) | **2/2 exact matches** |
| Determinism (`--temp 0 --determinism-test`) | **0/64 mismatches** |

## Build

Requires ROCm / HIP (`amdclang++`) and CMake >= 3.24. Set `ROCM_PATH` if ROCm is not in `/opt/rocm` or `$HOME/rocm-10/install`, and adjust `CMAKE_HIP_ARCHITECTURES` for your GPUs if needed.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## Usage

Set `MODEL_DIR` to your local `NemoChonk-Nano-95B-A7B-Preview` safetensors directory:

```bash
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview

# Start OpenAI-compatible server on :8080 (runs under systemd-run MemorySwapMax=0)
./start.sh

# Stop server
./stop.sh
```

CLI benchmarks & verification:

```bash
# Hardware / safetensors / memory budget probe
./build/nemochonk-hip --probe --model "$MODEL_DIR"

# Tokenizer, MXFP4/FP8 CPU vs GPU dequant, and host arena self-test
./build/nemochonk-hip --self-test --model "$MODEL_DIR"

# Generate NumPy golden fixtures (optional) and verify single-layer accuracy
python3 bench/verify_reference.py
./build/nemochonk-hip --verify-golden --model "$MODEL_DIR"

# Prefill + decode benchmark with per-stage timing breakdown
NEMOCHONK_PROFILE=1 ./build/nemochonk-hip --model "$MODEL_DIR" \
  --bench-pp 512 --max-tokens 64 --threads 6 --ctx 131072

# CLI chat + determinism test
./build/nemochonk-hip --model "$MODEL_DIR" --chat --temp 0 --max-tokens 64 \
  --threads 6 --reasoning-effort low --determinism-test \
  --prompt "Write a Python function to compute the nth Fibonacci number."
```

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | `./NemoChonk-Nano-95B-A7B-Preview` | Path to model safetensors directory |
| `CTX` | `131072` | Context length (`start.sh`) |
| `THREADS` | `6` | CPU MoE worker thread count (`start.sh`) |
| `API_KEY_FILE` | `./api.key` | Optional Bearer token file (`start.sh`) |
| `NEMOCHONK_HIP_GRAPHS` | `1` | Enable dual-regime static HIP Graphs |
| `NEMOCHONK_HYBRID_CPU_K` | `4` | Arena 1 decode experts assigned to CPU (rest on GPU 1) |
| `NEMOCHONK_ARENA1_LAYERS` | `12` | Host MoE layers placed in GTT-mapped Arena 1 |
| `NEMOCHONK_LM_HEAD_FP8` | `1` | Pack LM head to FP8 (`0` for BF16) |
| `NEMOCHONK_GDP_FP8` | `1` | Pack GDP projections to FP8 (`0` for BF16) |
| `NEMOCHONK_MOE_PROJ_FP8` | `1` | Pack MoE `down_proj`/`up_proj` to FP8 (`0` for BF16) |
| `NEMOCHONK_DEFAULT_TEMP` | `1.0` | Server default `temperature` when omitted in request |
| `NEMOCHONK_DEFAULT_TOP_P` | `1.0` | Server default `top_p` when omitted in request |
| `NEMOCHONK_DEFAULT_MIN_P` | `0.005` | Server default `min_p` when omitted in request |
| `NEMOCHONK_DEFAULT_MAX_TOKENS` | `8192` | Server default `max_tokens` when omitted in request |
| `NEMOCHONK_DEFAULT_REASONING_EFFORT` | `high` | Server default `reasoning_effort` (`low`, `high`, `max`, or empty) |
| `NEMOCHONK_PROFILE` | `0` | Print decode & prefill stage breakdown at exit |

## License

[MIT](LICENSE)
