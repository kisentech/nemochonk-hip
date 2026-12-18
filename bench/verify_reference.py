#!/usr/bin/env python3
"""
Phase 0 numerical oracle for NemoChonk-Nano-95B-A7B-Preview.

Directly mmaps the 4 safetensors shards (no PyTorch / no intermediate files),
computes exact reference outputs in NumPy (FP32 accumulation matching the
official Mistral5-NemoChonk-Preview specification in include/nemochonk/spec_notes.md),
and writes compact golden fixtures to bench/golden/.
"""

import base64
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        os.environ.get(
            "NEMOCHONK_MODEL_DIR",
            "./NemoChonk-Nano-95B-A7B-Preview",
        ),
    )
)
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

# E2M1 LUT (16 values, bit 3 = sign)
E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def bf16_bytes_to_f32(buf: np.ndarray) -> np.ndarray:
    u32 = buf.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round-to-nearest-even) and return as float32."""
    u32 = x.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def ue8m0_to_f32(u8: np.ndarray) -> np.ndarray:
    u32 = u8.astype(np.uint32) << 23
    out = u32.view(np.float32)
    return np.where(u8 == 0, np.float32(0.0), out)


def quantize_fp8_e4m3fn_rtne(x: np.ndarray) -> np.ndarray:
    """Exact IEEE/OCP FP8 E4M3FN quantization (max=448.0, no inf, bias=7) returning float32 value."""
    x = np.clip(x.astype(np.float32), -448.0, 448.0)
    sign = np.signbit(x)
    ax = np.abs(x)

    # Subnormals: exp_bits == 0, value = m * 2^-9, m in 0..7 (step = 2^-9 = 1/512)
    # Normals: exp_bits in 1..15, value = (1 + m/8) * 2^(e-7)
    # Threshold between subnormal and normal: 2^-6 = 1/64 = 0.015625
    out = np.zeros_like(ax, dtype=np.float32)

    sub_mask = ax < (1.0 / 64.0)
    if np.any(sub_mask):
        # Round to nearest even multiple of 2^-9
        q = np.rint(ax[sub_mask] * 512.0)
        out[sub_mask] = q * (1.0 / 512.0)

    norm_mask = ~sub_mask
    if np.any(norm_mask):
        v = ax[norm_mask]
        u32 = v.view(np.uint32)
        # Keep top 3 mantissa bits (bits 22..20) with round-to-nearest-even on bits 19..0
        lsb = (u32 >> 20) & np.uint32(1)
        bias = np.uint32(0x7FFFF) + lsb
        u32_r = (u32 + bias) & np.uint32(0xFFF00000)
        v_r = u32_r.view(np.float32)
        out[norm_mask] = np.minimum(v_r, np.float32(448.0))

    return np.where(sign, -out, out)


def dequant_mxfp4(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """w_u8: [N, K//2] uint8, s_u8: [N, K//32] uint8 -> [N, K] float32."""
    N, K_half = w_u8.shape
    K = K_half * 2
    lo = E2M1_LUT[w_u8 & 0x0F]
    hi = E2M1_LUT[(w_u8 >> 4) & 0x0F]
    w = np.empty((N, K), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    scales = ue8m0_to_f32(s_u8)  # [N, K//32]
    return (w.reshape(N, K // 32, 32) * scales[:, :, None]).reshape(N, K)


def quant_dequant_fp8_weight(w_f32: np.ndarray, qscale_f32: np.ndarray) -> np.ndarray:
    """Simulate load-time BF16 + qscale_weight -> FP8 e4m3fn + ue8m0 -> dequantized float32."""
    N, K = w_f32.shape
    m, n = qscale_f32.shape
    assert N == m and K == n * 32
    # Verify power-of-two ue8m0
    bits = qscale_f32.view(np.uint32)
    assert np.all((bits & 0x807FFFFF) == 0), "qscale_weight not power of 2"
    scaled = w_f32.reshape(N, n, 32) / qscale_f32[:, :, None]
    q = quantize_fp8_e4m3fn_rtne(scaled)
    return (q * qscale_f32[:, :, None]).reshape(N, K)


def ue8m0_upward_scale(amax: np.ndarray, floor: float = 0.0) -> np.ndarray:
    amax = np.maximum(amax.astype(np.float32), np.float32(floor))
    scale = amax / np.float32(448.0)
    bits = (scale.view(np.uint32) + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    return bits.view(np.float32)


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        with open(model_dir / "consolidated.safetensors.index.json") as f:
            self.weight_map = json.load(f)["weight_map"]
        self.files = {}
        self.mmaps = {}
        self.headers = {}
        self.data_offsets = {}
        for shard in sorted(set(self.weight_map.values())):
            fp = open(model_dir / shard, "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen])
            self.files[shard] = fp
            self.mmaps[shard] = mm
            self.headers[shard] = hdr
            self.data_offsets[shard] = 8 + hlen

    def close(self):
        for mm in self.mmaps.values():
            mm.close()
        for fp in self.files.values():
            fp.close()

    def get_raw(self, name: str):
        shard = self.weight_map[name]
        meta = self.headers[shard][name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        base = self.data_offsets[shard]
        mv = memoryview(self.mmaps[shard])[base + start : base + end]
        return dtype, shape, mv

    def get_f32(self, name: str) -> np.ndarray:
        dtype, shape, mv = self.get_raw(name)
        if dtype == "BF16":
            arr = np.frombuffer(mv, dtype=np.uint16).reshape(shape)
            return bf16_bytes_to_f32(arr)
        elif dtype == "F32":
            return np.frombuffer(mv, dtype=np.float32).reshape(shape).copy()
        elif dtype == "U8":
            return np.frombuffer(mv, dtype=np.uint8).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def get_fp8_deq(self, name: str) -> np.ndarray:
        w = self.get_f32(name)
        qname = name[:-len("weight")] + "qscale_weight"
        if qname in self.weight_map:
            qs = self.get_f32(qname)
            return quant_dequant_fp8_weight(w, qs)
        return w

    def get_u8(self, name: str) -> np.ndarray:
        dtype, shape, mv = self.get_raw(name)
        assert dtype == "U8"
        return np.frombuffer(mv, dtype=np.uint8).reshape(shape).copy()


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = x.astype(np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return f32_to_bf16_round(x * (1.0 / np.sqrt(var + eps)) * w.astype(np.float32))


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return f32_to_bf16_round((x - mean) * (1.0 / np.sqrt(var + eps)) * w + b)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return np.where(x <= 20.0, np.log1p(np.exp(np.minimum(x, 20.0))), x)


def clamped_relu2(x: np.ndarray, scale: float = 16.0) -> np.ndarray:
    c = scale * np.tanh(x.astype(np.float32) / scale)
    c_bf16 = f32_to_bf16_round(c)
    r = np.maximum(0.0, c_bf16)
    return f32_to_bf16_round(r * r)


def wide_read_norm(streams: np.ndarray, read_logit: np.ndarray, norm_w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    # streams: [T, 3, 3072]
    factors = f32_to_bf16_round(sigmoid(read_logit))  # [3]
    mix = np.einsum("s,tsd->td", factors, streams)
    return rms_norm(f32_to_bf16_round(mix), norm_w, eps)


def wide_write(streams: np.ndarray, update: np.ndarray, write_logit: np.ndarray, retention_logit: np.ndarray, max_forget: float = 0.1) -> np.ndarray:
    w = 2.0 * sigmoid(write_logit)  # [3]
    r = 1.0 - max_forget * sigmoid(-retention_logit)  # [3]
    out = streams * r[None, :, None] + update[:, None, :] * w[None, :, None]
    return f32_to_bf16_round(out)


def run_gdp_layer(st: SafetensorsReader, layer_idx: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run GDP layer over sequence x: [T, 3072], starting from zero state. Returns (out [T, 3072], final_S [24, 64, 128])."""
    p = f"layers.{layer_idx}.attention"
    T = x.shape[0]
    wq = st.get_f32(f"{p}.wq.weight")
    wk = st.get_f32(f"{p}.wk.weight")
    wv = st.get_f32(f"{p}.wv.weight")
    wo_gate = st.get_f32(f"{p}.wo_gate.weight")
    wo = st.get_f32(f"{p}.wo.weight")
    w_decay = st.get_f32(f"{p}.w_decay.weight")
    w_beta = st.get_f32(f"{p}.w_beta.weight")
    A_log = st.get_f32(f"{p}.decay.A_log")
    dt_bias = st.get_f32(f"{p}.decay.dt_bias")
    q_conv_w = st.get_f32(f"{p}.q_conv1d.weight")  # [3072, 4]
    k_conv_w = st.get_f32(f"{p}.k_conv1d.weight")  # [9216, 4]
    v_conv_w = st.get_f32(f"{p}.v_conv1d.weight")  # [4608, 4]
    o_norm_w = st.get_f32(f"{p}.o_norm.weight")    # [1536]

    q_raw = x @ wq.T
    k_raw = x @ wk.T
    v_raw = x @ wv.T
    gate = x @ wo_gate.T
    decay_raw = x @ w_decay.T  # [T, 24]
    beta_raw = x @ w_beta.T    # [T, 72]

    def causal_conv1d_silu(inp, cw):
        # inp: [T, C], cw: [C, 4]
        out = np.zeros_like(inp, dtype=np.float32)
        for t in range(T):
            acc = np.zeros(inp.shape[1], dtype=np.float32)
            for k in range(4):
                src_t = t - (3 - k)
                if src_t >= 0:
                    acc += inp[src_t] * cw[:, k]
            out[t] = silu(acc)
        return out

    q_c = causal_conv1d_silu(q_raw, q_conv_w).reshape(T, 24, 128)
    k_c = causal_conv1d_silu(k_raw, k_conv_w).reshape(T, 24, 3, 128)
    v_c = causal_conv1d_silu(v_raw, v_conv_w).reshape(T, 24, 3, 64)

    g = -np.exp(A_log[None, :]) * softplus(decay_raw + dt_bias[None, :])  # [T, 24]
    beta = sigmoid(beta_raw).reshape(T, 24, 3)

    S = np.zeros((24, 64, 128), dtype=np.float32)
    o = np.zeros((T, 24, 64), dtype=np.float32)
    q_scale = np.float32(1.0 / np.sqrt(128.0))

    for t in range(T):
        for h in range(24):
            qh = q_c[t, h]
            qh = qh / np.sqrt(np.sum(qh * qh) + 1e-6) * q_scale
            S[h] *= np.exp(g[t, h])
            for u in range(3):
                kh = k_c[t, h, u]
                kh = kh / np.sqrt(np.sum(kh * kh) + 1e-6)
                v_pred = S[h] @ kh  # [64]
                delta = beta[t, h, u] * (v_c[t, h, u] - v_pred)
                S[h] += np.outer(delta, kh)
            o[t, h] = S[h] @ qh

    # RMSNormGated(group_size=64, eps=1e-5, norm_before_gate=False, activation="silu")
    o_flat = o.reshape(T, 24, 64)
    gate_h = gate.reshape(T, 24, 64)
    gated = o_flat * silu(gate_h)
    var = np.mean(gated * gated, axis=-1, keepdims=True)
    o_normed = (gated * (1.0 / np.sqrt(var + 1e-5))) * o_norm_w.reshape(1, 24, 64)
    o_normed = f32_to_bf16_round(o_normed.reshape(T, 1536))
    return f32_to_bf16_round(o_normed @ wo.T), S


def run_dense_ffn(st: SafetensorsReader, layer_idx: int, x: np.ndarray) -> np.ndarray:
    p = f"layers.{layer_idx}.ffn.ffn"
    w1 = st.get_fp8_deq(f"{p}.w1.weight")
    w2 = st.get_fp8_deq(f"{p}.w2.weight")
    h = clamped_relu2(x @ w1.T, 16.0)
    return f32_to_bf16_round(h @ w2.T)


def run_dsa_layer(st: SafetensorsReader, prefix: str, x: np.ndarray, fp8_kv: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Run DSA Sparse MQA + Indexer over x: [T, 3072]. Returns (out [T, 3072], indexer_scores [T, T])."""
    p = f"{prefix}.attention"
    T = x.shape[0]
    wq = st.get_fp8_deq(f"{p}.wq.weight")
    wk = st.get_fp8_deq(f"{p}.wk.weight")
    wv = st.get_fp8_deq(f"{p}.wv.weight")
    wo = st.get_fp8_deq(f"{p}.wo.weight")

    q = (x @ wq.T).reshape(T, 16, 256)
    k = x @ wk.T  # [T, 256]
    v = x @ wv.T  # [T, 256]

    if fp8_kv:
        # Quantize K and V per 128 elements with upward ue8m0 scale
        def q_kv(arr):
            arr2 = arr.reshape(T, 2, 128)
            amax = np.max(np.abs(arr2), axis=-1)
            sc = ue8m0_upward_scale(amax, 0.0)
            inv = np.where(sc == 0.0, 0.0, 1.0 / sc)
            q_val = quantize_fp8_e4m3fn_rtne(arr2 * inv[:, :, None])
            return (q_val * sc[:, :, None]).reshape(T, 256)
        k = q_kv(k)
        v = q_kv(v)

    # Indexer
    ip = f"{p}.indexer"
    q_in = layer_norm(x, st.get_f32(f"{ip}.q_input_norm.weight"), st.get_f32(f"{ip}.q_input_norm.bias"), 1e-6)
    wq_b = st.get_fp8_deq(f"{ip}.wq_b.weight")
    wk_idx = st.get_f32(f"{ip}.wk.weight")
    wproj = st.get_f32(f"{ip}.weights_proj.weight")

    qi = (q_in @ wq_b.T).reshape(T, 4, 128)
    ki = layer_norm(x @ wk_idx.T, st.get_f32(f"{ip}.k_norm.weight"), st.get_f32(f"{ip}.k_norm.bias"), 1e-6)
    wi = x @ wproj.T  # [T, 4]

    q_sc = ue8m0_upward_scale(np.max(np.abs(qi), axis=-1), 1e-10)
    q_fp8 = quantize_fp8_e4m3fn_rtne(qi / q_sc[:, :, None])
    k_sc = ue8m0_upward_scale(np.max(np.abs(ki), axis=-1), 1e-10)
    k_fp8 = quantize_fp8_e4m3fn_rtne(ki / k_sc[:, None])

    w_scale = np.float32((128.0 ** -0.5) * (4.0 ** -0.5))
    w_eff = wi * q_sc * w_scale  # [T, 4]
    idx_scores = np.full((T, T), -np.inf, dtype=np.float32)
    for t in range(T):
        for s in range(t + 1):
            dots = np.maximum(0.0, q_fp8[t] @ k_fp8[s])  # [4]
            idx_scores[t, s] = k_sc[s] * np.sum(w_eff[t] * dots)

    # MQA attention (T <= 2048 -> full causal)
    attn_out = np.zeros((T, 16, 256), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(256.0))
    for t in range(T):
        # q[t]: [16, 256], k[:t+1]: [t+1, 256]
        scores = (q[t] @ k[: t + 1].T) * scale  # [16, t+1]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out[t] = probs @ v[: t + 1]

    out = f32_to_bf16_round(attn_out.reshape(T, 4096) @ wo.T)
    return out, idx_scores


def run_shortcut_moe(st: SafetensorsReader, prefix: str, x_ffn: np.ndarray, x_sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Shortcut Latent MoE (routed + shared). Returns (routed_out, shared_out, topk_ids, topk_weights)."""
    T = x_ffn.shape[0]
    gate_w = st.get_f32(f"{prefix}.gate.weight")
    router_biases = st.get_f32(f"{prefix}.router_biases")
    down_w = st.get_f32(f"{prefix}.routed_expert_down_proj.weight")
    norm_w = st.get_f32(f"{prefix}.routed_expert_norm.weight")
    up_w = st.get_f32(f"{prefix}.routed_expert_up_proj.weight")

    logits = (x_sc @ gate_w.T).astype(np.float32)  # [T, 512]
    scores = sigmoid(logits)
    keys = scores + router_biases[None, :]

    topk_ids = np.zeros((T, 10), dtype=np.int32)
    topk_weights = np.zeros((T, 10), dtype=np.float32)
    for t in range(T):
        # Deterministic tie-break: smaller expert id wins
        order = sorted(range(512), key=lambda e: (-float(keys[t, e]), e))[:10]
        topk_ids[t] = order
        w = scores[t, order]
        topk_weights[t] = (w / np.sum(w)) * np.float32(3.16)

    latent = f32_to_bf16_round(x_sc @ down_w.T)  # [T, 768]
    routed_latent = np.zeros((T, 768), dtype=np.float32)

    # Cache dequantized experts used in this batch
    needed = sorted(set(int(e) for e in topk_ids.ravel()))
    exp_w = {}
    for e in needed:
        w1 = dequant_mxfp4(
            st.get_u8(f"{prefix}.experts.{e}.w1.weight"),
            st.get_u8(f"{prefix}.experts.{e}.w1.weight_scale"),
        )
        w2 = dequant_mxfp4(
            st.get_u8(f"{prefix}.experts.{e}.w2.weight"),
            st.get_u8(f"{prefix}.experts.{e}.w2.weight_scale"),
        )
        exp_w[e] = (w1, w2)

    for t in range(T):
        acc = np.zeros(768, dtype=np.float32)
        for k_i in range(10):
            e = int(topk_ids[t, k_i])
            w1, w2 = exp_w[e]
            h = clamped_relu2(latent[t] @ w1.T, 16.0)
            y = h @ w2.T
            acc += topk_weights[t, k_i] * y
        routed_latent[t] = acc

    routed_normed = rms_norm(f32_to_bf16_round(routed_latent), norm_w, 1e-5)
    routed_out = f32_to_bf16_round(routed_normed @ up_w.T)

    # Shared expert
    sw1 = st.get_fp8_deq(f"{prefix}.shared_experts.w1.weight")
    sw2 = st.get_fp8_deq(f"{prefix}.shared_experts.w2.weight")
    sh = clamped_relu2(x_ffn @ sw1.T, 16.0)
    shared_out = f32_to_bf16_round(sh @ sw2.T)

    return routed_out, shared_out, topk_ids, topk_weights


def generate_tokenizer_golden():
    """Verify Tekken v15 basic structure & save reference byte-level BPE test cases."""
    with open(MODEL_DIR / "tekken.json") as f:
        tk = json.load(f)

    n_special = tk["config"]["default_num_special_tokens"]
    vocab = tk["vocab"]
    # Build rank lookup: bytes -> rank (0..vocab_size-1), token_id = n_special + rank
    mergeable_ranks = {}
    for entry in vocab:
        raw = base64.b64decode(entry["token_bytes"])
        mergeable_ranks[raw] = entry["rank"]

    def bpe_encode_piece(piece_bytes: bytes) -> list[int]:
        if piece_bytes in mergeable_ranks:
            return [n_special + mergeable_ranks[piece_bytes]]
        parts = [bytes([b]) for b in piece_bytes]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                pair = parts[i] + parts[i + 1]
                r = mergeable_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [n_special + mergeable_ranks[p] for p in parts]

    # Simple pre-tokenized pieces (exact BPE check independent of regex engine)
    pieces = [
        "Hello",
        " world",
        "!",
        "こんにちは",
        "世界",
        "123",
        "456",
        "def",
        " fibonacci",
        "(n):",
        "\n    ",
        "return",
        " café",
        "🚀",
    ]
    piece_tests = []
    for s in pieces:
        ids = bpe_encode_piece(s.encode("utf-8"))
        piece_tests.append({"text": s, "ids": ids})

    return {
        "n_special": n_special,
        "vocab_size": tk["config"]["default_vocab_size"],
        "pattern": tk["config"]["pattern"],
        "piece_tests": piece_tests,
    }


def main():
    t0 = time.time()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading safetensors headers from {MODEL_DIR} ...")
    st = SafetensorsReader(MODEL_DIR)

    # 1. Sample 4-token input: [1 (<s>), 3 ([INST]), 1000+..., 4 ([/INST])]
    # Use deterministic token IDs including normal vocab tokens
    token_ids = np.array([1, 3, 22177, 4], dtype=np.int32)
    T = len(token_ids)

    # Read just the 4 embedding rows directly from mmap without loading 1.5 GiB!
    dtype, shape, mv = st.get_raw("tok_embeddings.weight")
    assert dtype == "BF16" and shape == (262144, 3072)
    emb = np.zeros((T, 3072), dtype=np.float32)
    for i, tid in enumerate(token_ids):
        off = int(tid) * 3072 * 2
        row_u16 = np.frombuffer(mv[off : off + 3072 * 2], dtype=np.uint16)
        emb[i] = bf16_bytes_to_f32(row_u16)
        del row_u16
    del mv

    streams0 = np.stack([emb, emb, emb], axis=1)  # [T, 3, 3072]
    print(f"Embedded {T} tokens (norm[0]={np.linalg.norm(emb[0]):.4f})")

    # 2. Block 0: L0 (GDP) + L1 (Dense FFN)
    t1 = time.time()
    x_l0_in = wide_read_norm(
        streams0,
        st.get_f32("layers.0.attention_connection.reader.read_logit"),
        st.get_f32("layers.0.attention_norm.weight"),
    )
    gdp_out, gdp_S = run_gdp_layer(st, 0, x_l0_in)
    streams_after_l0 = wide_write(
        streams0,
        gdp_out,
        st.get_f32("layers.0.attention_connection.writer.write_logit"),
        st.get_f32("layers.0.attention_connection.writer.discount.retention_logit"),
    )
    x_l1_in = wide_read_norm(
        streams_after_l0,
        st.get_f32("layers.1.ffn_connection.reader.read_logit"),
        st.get_f32("layers.1.ffn_norm.weight"),
    )
    ffn_out = run_dense_ffn(st, 1, x_l1_in)
    streams_after_l1 = wide_write(
        streams_after_l0,
        ffn_out,
        st.get_f32("layers.1.ffn_connection.writer.write_logit"),
        st.get_f32("layers.1.ffn_connection.writer.discount.retention_logit"),
    )
    print(
        f"Block 0 (L0 GDP + L1 Dense FFN) done in {time.time() - t1:.2f}s | "
        f"gdp_out rms={np.sqrt(np.mean(gdp_out**2)):.5f}, ffn_out rms={np.sqrt(np.mean(ffn_out**2)):.5f}"
    )

    # 3. Block 3 (L5: DSA Sparse MQA + Shortcut MoE), fed with streams_after_l1 as synthetic input
    t2 = time.time()
    x_l5_attn_in = wide_read_norm(
        streams_after_l1,
        st.get_f32("layers.5.attention_connection.reader.read_logit"),
        st.get_f32("layers.5.attention_norm.weight"),
    )
    x_l5_sc_in = wide_read_norm(
        streams_after_l1,
        st.get_f32("layers.5.shortcut_moe_reader.read_logit"),
        st.get_f32("layers.5.shortcut_moe_pre_norm.weight"),
    )
    dsa_out, dsa_idx_scores = run_dsa_layer(st, "layers.5", x_l5_attn_in, fp8_kv=True)
    streams_after_l5_attn = wide_write(
        streams_after_l1,
        dsa_out,
        st.get_f32("layers.5.attention_connection.writer.write_logit"),
        st.get_f32("layers.5.attention_connection.writer.discount.retention_logit"),
    )
    x_l5_ffn_in = wide_read_norm(
        streams_after_l5_attn,
        st.get_f32("layers.5.ffn_connection.reader.read_logit"),
        st.get_f32("layers.5.ffn_norm.weight"),
    )
    routed_out, shared_out, topk_ids, topk_weights = run_shortcut_moe(
        st, "layers.5", x_l5_ffn_in, x_l5_sc_in
    )
    streams_after_l5 = wide_write(
        streams_after_l5_attn,
        f32_to_bf16_round(routed_out + shared_out),
        st.get_f32("layers.5.ffn_connection.writer.write_logit"),
        st.get_f32("layers.5.ffn_connection.writer.discount.retention_logit"),
    )
    print(
        f"Block 3 (L5 DSA + Shortcut MoE) done in {time.time() - t2:.2f}s | "
        f"dsa rms={np.sqrt(np.mean(dsa_out**2)):.5f}, "
        f"routed rms={np.sqrt(np.mean(routed_out**2)):.5f}, "
        f"shared rms={np.sqrt(np.mean(shared_out**2)):.5f}"
    )
    print(f"  L5 topk_ids[0]: {topk_ids[0].tolist()}")

    # 4. MTP layer (mtp_layers.0) over 2 tokens
    t3 = time.time()
    T_mtp = 2
    mtp_e = rms_norm(emb[:T_mtp], st.get_f32("mtp_norm_e.weight"), 1e-5)
    mtp_h_in = rms_norm(
        f32_to_bf16_round(
            np.einsum(
                "s,tsd->td",
                f32_to_bf16_round(sigmoid(st.get_f32("wide_residual_readout.read_logit"))),
                streams_after_l5[:T_mtp],
            )
        ),
        st.get_f32("norm.weight"),
        1e-5,
    )
    mtp_h = rms_norm(mtp_h_in, st.get_f32("mtp_norm_h.weight"), 1e-5)
    mtp_lin_w = st.get_fp8_deq("mtp_linear.weight")
    mtp_x = f32_to_bf16_round(np.concatenate([mtp_e, mtp_h], axis=-1) @ mtp_lin_w.T)
    mtp_res = mtp_x.copy()
    mtp_attn_in = rms_norm(mtp_x, st.get_f32("mtp_layers.0.attention_norm.weight"), 1e-5)
    mtp_sc_in = rms_norm(mtp_res, st.get_f32("mtp_layers.0.shortcut_moe_pre_norm.weight"), 1e-5)
    mtp_attn_out, _ = run_dsa_layer(st, "mtp_layers.0", mtp_attn_in, fp8_kv=False)
    mtp_res = f32_to_bf16_round(mtp_res + mtp_attn_out)
    mtp_ffn_in = rms_norm(mtp_res, st.get_f32("mtp_layers.0.ffn_norm.weight"), 1e-5)
    mtp_routed, mtp_shared, mtp_topk_ids, mtp_topk_w = run_shortcut_moe(
        st, "mtp_layers.0", mtp_ffn_in, mtp_sc_in
    )
    mtp_out = rms_norm(
        f32_to_bf16_round(mtp_res + f32_to_bf16_round(mtp_routed + mtp_shared)),
        st.get_f32("mtp_norm.weight"),
        1e-5,
    )
    print(
        f"MTP layer done in {time.time() - t3:.2f}s | "
        f"mtp_out rms={np.sqrt(np.mean(mtp_out**2)):.5f}"
    )

    # Save binary golden fixtures (FP32 little-endian)
    arrays = {
        "token_ids.i32": token_ids,
        "emb.f32": emb,
        "streams0.f32": streams0,
        "l0_gdp_in.f32": x_l0_in,
        "l0_gdp_out.f32": gdp_out,
        "l0_gdp_state.f32": gdp_S,
        "streams_after_l0.f32": streams_after_l0,
        "l1_ffn_out.f32": ffn_out,
        "streams_after_l1.f32": streams_after_l1,
        "l5_dsa_out.f32": dsa_out,
        "l5_dsa_idx_scores.f32": dsa_idx_scores,
        "l5_topk_ids.i32": topk_ids,
        "l5_topk_weights.f32": topk_weights,
        "l5_routed_out.f32": routed_out,
        "l5_shared_out.f32": shared_out,
        "streams_after_l5.f32": streams_after_l5,
        "mtp_h_in.f32": mtp_h_in,
        "mtp_out.f32": mtp_out,
        "mtp_topk_ids.i32": mtp_topk_ids,
    }
    meta = {}
    for fname, arr in arrays.items():
        path = GOLDEN_DIR / fname
        arr.tofile(path)
        meta[fname] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}

    with open(GOLDEN_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # 5. Tokenizer golden
    t4 = time.time()
    tk_golden = generate_tokenizer_golden()
    with open(GOLDEN_DIR / "tokenizer_golden.json", "w") as f:
        json.dump(tk_golden, f, indent=2, ensure_ascii=False)
    print(f"Tokenizer golden generated in {time.time() - t4:.2f}s ({len(tk_golden['piece_tests'])} pieces)")

    st.close()
    print(f"All Phase 0 golden fixtures written to {GOLDEN_DIR} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
