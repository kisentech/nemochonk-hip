# nemochonk-hip: speed fix plan

Created 2026-12-18 from a review of the full source tree and the live server (`--ctx 131072`, binary built the
same day). **Nothing here is implemented yet.** Every gain is an estimate from microbenchmarks and code
reading. The built-in decode profile was not run, because the server was holding both GPUs.

Line numbers refer to the tree as of 2026-12-18.

## 1. Baseline

Measured from `server.log` over one agent workload (prompts of 10k–52k tokens):

| Metric | Value |
|---|---|
| Decode | 29.7 tok/s at 10k context, falling to 28.35 tok/s at 50k (33.7 → 35.3 ms/token) |
| Prefill | flat 148–156 tok/s, i.e. 1.67 s per 256-token chunk, independent of depth |
| README bench (`--ctx 32768`, greedy, `--bench-pp 512`) | tg 32.0–35.2 tok/s, pp 187 tok/s |

Placement at this context (`include/nemochonk/config.hpp:114`): 13 MoE layers in VRAM, 12 in Arena 1 (host
RAM, read by GPU 1), 3 in Arena 2 (host RAM, read by the CPU). **15 of the 28 MoE layers stream from host RAM
on every token**, 31.9 MiB per layer at top-10.

The server is ~3 tok/s slower than the README bench for three reasons that are each addressable: one extra
host layer at 131k context, the sampling path (D2), and attention cost at depth (P4).

## 2. Hardware bounds (measured 2026-12-18)

| Quantity | Measured |
|---|---|
| CPU streaming read | 34.5 GiB/s with 1 thread, 38.4 GiB/s with 6; more threads add nothing |
| GPU 1 reading mapped host memory | 28.2 GB/s at any grid size, equal to its copy engine (PCIe Gen4 x16 bound) |
| CPU and GPU 1 reading concurrently | **41–43 GB/s in total** (pure reads: 22.7 + 20.6; real MoE kernel: 17–20 + 22–23) |
| Real `CpuMoePool`, cold experts, 6 threads | 0.58 ms/layer for 5 experts, 1.17 ms for 10 (≈27 GiB/s); **290 ms/layer at T=256** |
| Per-core read bandwidth by access pattern, 1 thread | 9.3 GiB/s with the kernel's 4-row × 16 B interleave; 23.7 with a 1.5 KB-ahead prefetch; **33.7** when each row is consumed a full 64 B line per step |
| Tiny kernels back to back on one stream | 7.8 µs each on the 7800 XT, 4.0 µs on the 9060 XT (host enqueue 1.3 µs) |
| GPU→CPU handoff: 3 small D2H copies + event + host spin | 45 µs on GPU 0, 32 µs on GPU 1; one packed 1.6 KB copy: 34 / 24 µs |

Three consequences drive the plan:

1. **The CPU/GPU hybrid split cannot add bandwidth.** CPU reads and GPU 1's PCIe reads draw on the same
   ~41–43 GB/s. Each host MoE layer (31.9 MiB) has a floor of ~0.77 ms, so 15 host layers cost ≥ 11.5 ms per
   token whatever the split or the kernel efficiency. Only fewer host bytes per token go below that.
2. **Kernel count is expensive on the 7800 XT.** A decode step issues ~650 kernels per GPU; at 7.8 µs each
   that is up to 5 ms of dispatch per token.
3. **The CPU MoE kernel is memory-level-parallelism limited, not bandwidth limited.** Its load pattern keeps
   too few cache lines in flight per core.

## 3. Time budgets

### Decode: 33.5–35 ms per token

| Component | ms/token | Basis |
|---|---|---|
| Host MoE streaming, 15 layers | ~15 | measured floor (0.77 ms/layer) plus ~45 µs handoff and the tail per layer |
| GPU dispatch gaps, ~650 kernels per GPU | 2–5 | estimated from 7.8 µs/kernel |
| GEMV weight traffic on the 7800 XT | ~7 | roofline: GDP projections 3.6–3.8 ms, LM head 1.6 ms, the rest ~1.5–2 |
| AllReduce, ~100 per token | ~1.9 | README microbench: 19 µs per call |
| Sampling: 1 MB of FP32 logits to pageable memory, then a CPU scan | 0.5–0.8 | estimated |
| DSA at depth | +1.6 from 10k to 50k | measured from the log |

About 5 ms is not attributed. Running the profile (Step 0) is the first task because it replaces these
estimates with numbers.

### Prefill: 1.67 s per 256-token chunk

| Component | Time per chunk | Basis |
|---|---|---|
| Arena 1, 12 layers on GPU 1 | ~0.72 s | ~509 of 512 experts are touched per layer: 19 GiB over PCIe at 28.2 GB/s |
| Arena 2, 3 layers on CPU | ≈0.87 s | measured 290 ms/layer × 3 (270–350 ms across runs) |
| Everything else (trunk GEMM, VRAM MoE, attention, AllReduce) | ? | estimated 0.15–0.2 s from the README GEMM rates |

The two host rows sum to ~1.6 s, nearly the whole chunk, so in production at least one is lower than these
figures (real activations contain zero blocks that skip reads). Timers on the `T >= 16` path (Step 0) will
split it. Either way, host expert streaming is the bulk of prefill. It is paid once per chunk regardless of how
many tokens the chunk holds, and the CPU path repeats each expert's weights for every token that uses them.

## 4. Plan

### Step 0: measure (completed 2026-12-18)

Baseline (`NEMOCHONK_PROFILE=1 ./build/nemochonk-hip --bench-pp 512 --max-tokens 64 --threads 6 --ctx 131072`):
- `pp 512`: 2.85 s (**179.8 tok/s**)
- `tg 64`: 2.01 s (**31.85 tok/s**, 31.40 ms/tok)
- Decode breakdown (65 steps, `hybrid_cpu_k=5`, HIP graph active for `pos < 2048`):
  - `emb+init`: 0.07 ms
  - `vram_blks` (launch): 0.16 ms
  - `first_a1_pr` (VRAM prefix GPU exec, 13 VRAM MoE layers): **9.84 ms**
  - `arena1` (12 layers): `enq=0.56 + wait_prol=4.04 + cpu_moe=9.66 + tail=0.19` = **14.45 ms**
  - `arena2` (3 layers, printf label says `(2)`): `enq=0.14 + wait_prol=1.04 + cpu_moe=2.71 + tail=0.05` = **3.94 ms**
  - `lm_head+syn` (greedy): **2.94 ms**

### Summary

| ID | Item | Est. gain | Effort | Risk |
|---|---|---|---|---|
| W0 | Park idle `CpuMoePool` workers + skip non-final prefill `lm_head` | cleaner CPU/turbo + ~2 ms/chunk | S | none |
| G0 | Move 1–2 Arena 2 layers into Arena 1 (GTT 12 → 13/14) | prefill +0.23–0.46 s/chunk, decode −0.4–0.8 ms/tok | S | low |
| D3 | Zero-code: `NEMOCHONK_HYBRID_CPU_K=4`, `THREADS=12` | up to 2–4 % each | none | none |
| P1 | Expert-grouped CPU MoE (both Stage 0 & Stage 1) | prefill 150 → ~230 tok/s | M | low |
| D6 | CPU MoE kernel: full 64 B cache lines per row | 5–9 % decode | M | low |
| D1 | HIP graph for positions ≥ 2048 (fixed-grid indexer + Split-KV `pos0_ptr`) | 3–7 % decode at depth | M | medium |
| D2 | GPU `max_logit` + `min_p` compaction → CPU `top_p`/RNG | ~2 % decode (exact `top_p`) | M | low |
| P4 | Indexer and top-k kernels at depth (two-stage top-k) | removes the 10k → 50k decode drift | M | low |
| P2 | Prefill chunk 256 → 512 (tile `idx_scores`; widen 8-tok GPU MoE tile for 1024) | with P1: 270–340 tok/s | S–M | medium |
| D4 | Host-layer handoff: packed 1.6 KB D2H copy (keep GPU 1 move separate) | ~0.5–1 % decode | S | low |
| D5 | Kernel fusion | 2–4 % decode, overlaps with D1 | M | low |
| P3 | WMMA GEMM for T ≥ 16 | next prefill ceiling after P2 | M–L | medium |
| D7a | FP8 for LM head only (low numeric risk) | ~0.8 ms/tok decode, frees 465/279 MiB | S–M | low–medium |
| D7b | FP8 for GDP projections (gate on quality) | ~1.9 ms + 14th VRAM layer (frees 1,139/683 MiB) | M | high (numerics) |
| D8 | Static/LRU hot-expert cache in VRAM (revised from blind `t-1` prefetch) | depends on skew | L | research |

Recommended order: **Step 0 → W0 → G0 → D3 → P1+D6 → D1 → D2 → D4 → P4 → P2 → D7a → D5 → P3 → D7b → D8**.

### Decode

**D1 — HIP graph for positions ≥ 2048**
- Where: `src/engine.cpp:1219` gates the graph on `cur_pos_ < DSA_TOPK`; the captured DSA path
  (`src/engine.cpp:443`) has no indexer; `launch_dsa_indexer_scores` (`src/kernels/dsa_sparse_attn.hip:656`)
  uses a dynamic grid `dim3(T, (total_kv + 255) / 256)`; `launch_dsa_mqa_fwd_fp8` (`:674`) disables
  Split-KV FlashDecoding when `pos0_ptr != nullptr` (and `enqueue_vram_block_gpu` does not pass `dsa_split_buf`).
- Change: (1) convert `dsa_indexer_scores_kernel` to a fixed-grid / grid-stride loop reading `total_kv = *pos0_ptr + 1`
  from device memory; (2) add `pos0_ptr` support to `dsa_mqa_splitk_fp8_kernel` and pass `rt.dsa_split_buf` in
  `enqueue_vram_block_gpu`; (3) capture a second static graph for `pos >= 2048` that always includes indexer
  scores + top-k + Split-KV MQA. Select the graph by position.
- Expected: −1 to −2.5 ms/token at depth (≥ 2048).
- Risk: unlike `llama.cpp`, `nemochonk-hip` captures static `T == 1` graphs once and never updates them;
  still re-qualify VRAM with a 4 Hz sampler through conversation switches.

**D2 — Sample on device (GPU `min_p` compaction → CPU `top_p`/RNG)**
- Where: `src/engine.cpp:1269` copies full FP32 logits (1 MB) out every step to pageable memory
  (`src/server.cpp:517`); `src/engine.cpp:1320` scans all 262,144 logits on the CPU.
- Change: compute local max per shard on GPU (already exists via `launch_local_argmax_f32`), sync 16 bytes
  to get the global max and `min_p` threshold, then run a compact GPU filter kernel to gather only the
  surviving `(id, logit)` candidates (typically < 1 KB) to pinned host memory and finish `top_p` + RNG on
  the CPU. Keeps `top_p < 1.0` exact and preserves identical RNG consumption.
- Expected: −0.5 to −0.8 ms/token on non-greedy server decode.
- Risk: low (bit-exact `min_p` / `top_p` / RNG; greedy path unaffected).

**D3 — Zero-code experiments** (measure each within one load; tg drifts several tok/s between loads)
- `NEMOCHONK_HYBRID_CPU_K=4` (`src/engine.cpp:150`): under contention the DMA engine gets more of the shared
  budget per byte than the CPU kernel does, so give GPU 1 six experts instead of five.
- `THREADS=12`: one run showed 8–15 % faster CPU MoE; a later run under CPU contention was slower. Measure in
  situ.

**D4 — Host-layer handoff**
- Where: `src/engine.cpp:585` issues three D2H copies; `src/engine.cpp:716` spins on the event.
- Change: pack ids, weights and latent into one 1.6 KB copy (45 → 34 µs) on GPU 0. (Do not blindly move the
  4 prologue kernels onto GPU 1's main stream: GPU 1 is 1.75× slower in VRAM bandwidth and currently starts
  the Mixer first while GPU 0 runs the prologue; benchmark separately if attempted.)
- Expected: −0.15 to −0.3 ms/token.

**D5 — Kernel fusion** (lower priority than D1; same mechanism)
- Where: `wide_read_rmsnorm` before every GEMV, `clamped_relu2_bf16` after each `w1` GEMV, `rmsnorm_bf16`
  before `up_proj` (`src/engine.cpp:601–698`).
- Expected: −0.6 to −1.2 ms/token. Each kernel removed saves 4–8 µs on each GPU.

**D6 — CPU MoE kernel: full cache lines per row**
- Where: `src/cpu_moe.cpp:43` (`dot_mxfp4_q8_4rows_avx2`): four 16 B loads, one per row, consumed
  immediately. Changing the prefetch distance alone did not help (tested 512 B to 6 KB).
- Change: unroll four K-groups at a time so each row is loaded a full 64 B line per step, with all 16 loads
  issued before the compute. Same arithmetic in the same order, so results stay bit-identical.
- Expected: −1.5 to −3 ms/token. The layer cannot beat the 0.77 ms floor, but the CPU stops being the
  straggler and the split should be re-tuned afterwards (likely `NEMOCHONK_HYBRID_CPU_K=6`).
- Shares the kernel work with P1.

**D7a / D7b — FP8 for LM head (D7a) and GDP projections (D7b)** (numerics change; gate each)
- Where: LM head is BF16 (`src/model.cpp:679`), GDP weights are BF16 (`src/model.cpp:220`). The FP8 e4m3 +
  ue8m0 path already exists for DSA, dense FFN and shared experts.
- Change: per-32-block scales derived at load (no `qscale_weight` in checkpoint). Split into **D7a (LM head
  only)** first (low numeric risk, frees 465 / 279 MiB, saves ~0.8 ms/tok) and **D7b (GDP projections)**
  second (high numeric risk, frees 1,139 / 683 MiB; combined with D7a frees ~1,604 / ~962 MiB and fits a
  14th MoE layer in VRAM at 131k, which needs 765 + 867 MiB).
- Risk: `PLAN.md` keeps GDP in BF16 because the recurrence is sensitive to error. Off-reference.

**D8 — Hot-expert VRAM cache** (research; revised from blind `t-1` prefetch)
- Note: prefetching all 15 host layers' previous experts (480 MiB) does not fit GPU 1's 250 MiB margin rule
  (727 − 480 = 247 MiB) and takes ~17 ms over PCIe Gen4 x16 vs ~6 ms for the VRAM prefix.
- Revised idea: measure per-layer expert frequency skew with `--routing-stats`; if skewed, use VRAM freed by
  D7 for a small static/LRU hot-expert cache on GPU 0/1. Do not start before D1–D6 and D7 are settled.

### Prefill

**P1 — Expert-grouped CPU MoE**
- Where: `src/cpu_moe.cpp:207` (stage 0) and `src/cpu_moe.cpp:253` (stage 1) loop over every (token, expert)
  pair, so a layer at T=256 does 2,560 expert passes where ~509 are distinct. The GPU side already groups:
  `src/kernels/mxfp4_moe.hip:246`.
- Change: build per-expert token lists, load each weight block once and apply it to all its tokens, and use
  the D6 load pattern.
- Expected: 290 → 60–100 ms per Arena 2 layer, i.e. −0.5 to −0.8 s per chunk. Prefill 150 → ~230 tok/s.
- Risk: low. Keep the stage-1 accumulation in expert-slot order per (token, output) to stay bit-identical;
  otherwise re-run the determinism check.

**P2 — Prefill chunk 256 → 512 (then 1024 if widened)**
- Where: `src/server.cpp:522` (`kChunk`), `src/main.cpp:427` (`max_batch` 256), `src/engine.cpp:273`.
- Blockers:
  1. `idx_scores` is `[max_batch, max_ctx]` FP32 (512 MiB/GPU at 1024). Tile the indexer over slabs of ≤ 256
     tokens so `idx_scores` stays capped at 128 MiB/GPU.
  2. Other `B`-scaled buffers (`moe_h`, `moe_grp_y`, `gdp_qkv_*`, `ffn_h`, `dsa_q/o`) add ~160–200 MiB/GPU
     from `B = 256` to `B = 1024` (~55–65 MiB at `B = 512`). At 131k (437 MiB spare on GPU 0), `B = 512`
     is safe; `B = 1024` requires `moe_h` tiling or a 4 Hz margin check.
  3. `mxfp4_moe_w1/w2_grouped_kernel` (`src/kernels/mxfp4_moe.hip:270,364`) loops in 8-token tiles,
     re-reading host weights over PCIe every 8 tokens per expert. Past ~`T = 400` (avg > 8 tok/expert),
     widening that tile is required to keep amortizing Arena 1 PCIe traffic.
- Expected: with P1, 270–340 tok/s. Stop increasing chunk size when attention/indexer or VRAM margin bites.

**P3 — WMMA GEMM for T ≥ 16**
- Where: `src/kernels/trunk_gemm.hip:236` and `:318` use scalar FP32 FMA on LDS (6.5 / 4.6 TFLOPS in the
  README microbench).
- Becomes the ceiling once P2 lands: trunk GEMMs are an estimated 0.18 s per 256-token chunk.

**P4 — Indexer and top-k at depth**
- Where: `src/kernels/dsa_sparse_attn.hip:159` (scores: O(chunk × context)) and `:233` (top-k: one thread
  block makes up to 18 passes over the whole context).
- Explains the decode drift (+1.6 ms from 10k to 50k) and grows with larger chunks. A two-stage top-k
  (per-block candidates, then merge) is a contained change.

### Deferred

- **MTP** (`--mtp`): 27.4–29.3 tok/s against 32.0–35.2 without it (README). Each draft step runs a full LM
  head and two device syncs (`src/engine.cpp:1036`), and 4-token verify multiplies host reads while
  acceptance is only 2.6 tokens/step. Not worth revisiting until host bytes per token drop (D7, D8).
- **AllReduce**: ~19 µs per call, ~1.9 ms per token. Worth folding into D1/D5 rather than as its own item.
- **Hot-expert cache in VRAM**: no VRAM to put it in until D7 frees some.

## 5. Verification

Per change, in this order:

```sh
./build/nemochonk-hip --verify-golden                       # Block 0 cos >= 0.9999, Block 3, MTP (single GPU)
./build/nemochonk-hip --chat --temp 0 --max-tokens 64 --threads 6 --reasoning-effort low \
    --determinism-test --prompt "Write a Python function to compute the nth Fibonacci number."
NEMOCHONK_PROFILE=1 ./build/nemochonk-hip --bench-pp 512 --max-tokens 64 --threads 6 --ctx 131072
./start.sh && python3 bench/greedy_agreement.py --api-key-file ../api.key
python3 ../bench/compare_speed.py --label "<label>" [--save out.json]
python3 ../bench/compare_quality.py --label "<label>"
```

- `--verify-golden` uses the single-GPU path, so it does not exercise AllReduce, the hybrid path or graphs.
  Those need the server-level checks.
- Compare tok/s only within one load, and keep `--ctx`, `--threads` and `NEMOCHONK_HYBRID_CPU_K` identical
  between A and B.
- `--bench-pp` prefills from position 0, so it never reaches the indexer path. Use `compare_speed.py` with
  `--depth-bytes` for depth.
- D7 additionally needs `compare_quality.py` and a greedy agreement check against a BF16 build on a fixed
  prompt set.
- Margin rule from AGENTS.md: ≥ 250 MiB spare on the binding card at peak, read with a 4 Hz sampler. P1–P3
  raise GPU utilization during prefill; watch junction temperature (`gpu-senslog`).

## 6. Constraints and side findings

- **VRAM spare is thinner than the load line says.** `src/model.cpp:687` prints free VRAM before
  `Engine::init` allocates ~800 MiB of KV and score buffers. Measured at 44k context: 437 MiB free on the
  7800 XT, 727 MiB on the 9060 XT (the log said 1450 / 1712 at load). Still above the 250 MiB rule.
- **A 14th VRAM layer does not fit by trimming context alone.** It needs 765 MiB (GPU 0) + 867 MiB (GPU 1).
  At `--ctx 65536` my arithmetic leaves ~65 MiB on the 7800 XT; at 32768 it fits with margin. Freeing VRAM
  requires shrinking the trunk (D7).
- **The CPU workers never sleep** (`src/cpu_moe.cpp:164`): five threads spin-yield at 100 % CPU for the life
  of the process, including when idle and during prefill. Not a speed loss by itself, but it burns five cores
  and leaves the pool open to SMT pairing when other processes run. Park them after ~1 ms idle and pin main
  plus workers to distinct physical cores.
- **`--bench-micro` overstates the CPU kernel.** It uses a 64-expert pool with repeating ids and constant
  data (`src/main.cpp:191`). The README's 8.35–13.17 ms for 510 MiB is 38–60 GiB/s, at or above DRAM speed.
  A 512-expert arena with random ids and realistic scale bytes gives 27 GiB/s.

## 7. Caveats

- Decode items rest on a budget with ~5 ms unattributed. Step 0 corrects this.
- My measurement of empty-kernel HIP graphs returned nonsense, so the D1 gain is bounded from stream-launch
  costs, not from a graph measurement.
- The probes ran beside the idle server, whose five spinning workers share CPUs. Plain streaming reads were
  unaffected (34–38 GiB/s, matching earlier measurements), but the 12-thread results were distorted.
- Probe sources and binaries are in `/tmp/nch-probe.BtygAM` (not in the repo, lost on reboot). They use the
  project's own `cpu_moe.cpp` and `wtile_mxfp4.cpp`.

## Appendix: how the numbers were measured

| Probe | Method |
|---|---|
| CPU streaming read | 1 GiB anonymous THP buffer, 32 B loads, 1 and 6 threads |
| GPU 1 host reads | Kernel doing 16 B lane-contiguous loads over 2 GiB of `hipHostMallocMapped` memory, grid 64–512 blocks |
| Concurrent ceiling | GPU 1 read loop and a 6-thread CPU read loop on separate buffers, rates taken over the overlap window |
| CPU MoE kernel | The project's `CpuMoePool` on a 512-expert anonymous arena (1.6 GiB), random ids, random weights, scale exponents drawn from the checkpoint's range (77–122, median 120) |
| Access pattern | Same addresses read in four loop orders; XOR accumulate |
| Dispatch cost | 2000 empty kernels back to back, timed with events |
| Handoff | 300 repetitions of the engine's prologue sequence with a host `hipEventQuery` spin |
| Real scale range | `layers.5.experts.0.w1.weight_scale` read from the safetensors shard header |
