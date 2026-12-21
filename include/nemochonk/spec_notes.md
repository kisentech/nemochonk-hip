# NemoChonk-Nano-95B-A7B-Preview 公式仕様ノート (`spec_notes.md`)

出典: `mistral/Mistral5-NemoChonk-Preview`（vLLM 公式リファレンス実装）および `<MODEL_DIR>/{params.json, tekken.json, consolidated.safetensors.index.json}`。

---

## 1. モデル全体構造とブロック対応

- `hybrid_layer_pattern`（長さ 72 サブレイヤ）:
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
- **40 デコーダブロック**（32 `M` + 8 `*`）に整理される（`vllm/models/mistral/common/layer_pattern.py:19-53`）。
  - 各ブロックは 1 つのミキサ（`M`=GDP 線形 Attention または `*`=DSA スパース MQA）と、0 または 1 つの FFN（`-`=Dense FFN、`E`=Shortcut Latent MoE、無印=FFN なし）からなる。
  - チェックポイント上のテンソル名規則:
    - `M` の直後に `-` が続く 4 箇所（`0+1`, `2+3`, `68+69`, `70+71`）は、`layers.{2k}.attention*` と `layers.{2k+1}.ffn*` に分かれて格納。
    - `M`/`*` の直後に `E` が続く 28 箇所（`L5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66`）は、`attention*` と `E` 側（`experts.*`, `shared_experts.*`, `gate.*`, `router_biases`, `routed_expert_*`, `shortcut_moe_*`, `ffn_*`）が **同じ `layers.N.*`** に格納され、`layers.{N+1}.*` は空。
    - FFN なし `M` は 8 箇所（`L4, 11, 20, 29, 38, 47, 56, 63`）。
- 基本ハイパーパラメータ（`params.json`）:
  - `dim = 3072`, `vocab_size = 262144`, `norm_eps = 1e-5`, `tied_embeddings = false`, `unemb_logits_in_fp32 = true`。

---

## 2. Wide Residual（3 ストリーム残差接続）

出典: `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py:58-238, 433-485`、`model.py:798, 831`。

- 初期化: `tok_embeddings[token_id]`（shape `[3072]`, BF16）を 3 本に複製し `streams [3, 3072]` で開始（`model.py:798`）。
- 読み出し (`WideResidualReadout.read_normed`, `wide_residual.py:441-447`):
  - `factors[s] = sigmoid(read_logit[s].float())`（`s in {0, 1, 2}`）
  - `mix = sum_{s=0}^{2} factors[s].to(bf16) * streams[s]`（FP32 累算）
  - `out = RMSNorm(mix.to(bf16), weight, eps=1e-5)`（`wide_residual.py:77-81`）
- 書き込み (`WideResidualConnection.write`, `wide_residual.py:178-183, 473-484`):
  - `write[s] = 2.0 * sigmoid(write_logit[s].float())`
  - `retention[s] = 1.0 - max_forget * sigmoid(-retention_logit[s].float())`（`max_forget = 0.1`）
  - `streams[s] = (streams[s].float() * retention[s] + update.float() * write[s]).to(bf16)`
- 最終読み出し: `wide_residual_readout.read_logit` → `norm.weight`（RMSNorm, `eps=1e-5`）→ `output.weight`（`[262144, 3072]`、FP32 logits）。

---

## 3. GDP 線形 Attention（3-Householder Gated DeltaProduct）

出典: `vllm/models/mistral/mistral_large5/nvidia/gdp.py:122-147, 672-682, 723-800, 930-965, 1526-1573`、`gdp_log_decay.py:31-35`、`vllm/third_party/flash_linear_attention/ops/fused_recurrent.py:123-151`、`vllm/model_executor/layers/layernorm.py:324-325`。

- パラメータ: `n_qk_heads = 24`, `n_v_heads = 24`, `qk_dim = 128`, `v_dim = 64`, `num_householder = 3`, `conv_kernel_size = 4`, `decay_lower_bound = None`。
- 全射影は `qscale_weight` 無しの **BF16 維持**（`fp8_scales.py:26, 164-169`）。
- 射影（入力 `x` は `attention_connection.reader` + `attention_norm` 出力 `[3072]`）:
  - `q = wq @ x` (`[3072]` = `[24, 128]`)
  - `k = wk @ x` (`[9216]` = `[24, 3, 128]`、チェックポイントは **head-major** `gdp.py:953`)
  - `v = wv @ x` (`[4608]` = `[24, 3, 64]`、**head-major** `gdp.py:956`)
  - `gate = wo_gate @ x` (`[1536]` = `[24, 64]`)
  - `decay_raw = w_decay @ x` (`[24]`)
  - `beta_raw = w_beta @ x` (`[72]` = `[24, 3]`、**head-major** `gdp.py:964`)
- Causal Conv1d (`k=4`, bias なし, SiLU 活性):
  - `q_conv1d [3072, 4]`, `k_conv1d [9216, 4]`, `v_conv1d [4608, 4]` をそれぞれチャネル独立に畳み込み（過去 3 トークン＋現在トークンの内積。先頭ゼロパディング）、`silu(y) = y / (1 + exp(-y))` を適用（`gdp.py:1417-1437`）。
- ゲート計算（FP32、`gdp.py:678, 936`）:
  - `softplus(z) = (z <= 20.0) ? log(1 + exp(z)) : z`
  - `g[h] = -exp(A_log[h].float()) * softplus(decay_raw[h].float() + dt_bias[h].float())`
  - `beta[h, u] = sigmoid(beta_raw[h, u].float())`（`u in {0, 1, 2}`、BF16 ではなく必ず FP32）
- 3-Householder Delta-Rule 更新（ヘッド `h` 独立、状態 `S[h]` は **FP32 `[v_dim=64, qk_dim=128]`**、初期値 0、`gdp.py:122-147`, `fused_recurrent.py:128-150`）:
  - L2 正規化（`eps = 1e-6`）:
    - `q_hat = q[h] / sqrt(sum(q[h]^2) + 1e-6) * (1 / sqrt(128))`
    - `k_hat[u] = k[h, u] / sqrt(sum(k[h, u]^2) + 1e-6)`
  - サブステップ `u = 0, 1, 2`:
    - `u == 0` のみ減衰: `S *= exp(g[h])`（`u = 1, 2` は `g = 0` すなわち減衰なし、`gdp.py:132-140`）
    - `v_pred = S @ k_hat[u]`（`[64]`）
    - `delta = beta[h, u] * (v[h, u] - v_pred)`
    - `S += outer(delta, k_hat[u])`（`S[j, i] += delta[j] * k_hat[u][i]`）
  - 最終サブステップ後のみ読み出し: `o[h] = S @ q_hat`（`[64]`）。
- 出力ゲート & Group RMSNorm（`RMSNormGated(group_size=64, eps=1e-5, norm_before_gate=False, activation="silu")`, `gdp.py:792-798`, `layernorm.py:324-325`）:
  - 各ヘッド `h`（64 要素）ごとに `z = o[h] * silu(gate[h])` を計算し、`RMSNorm(z, eps=1e-5) * o_norm[h]`。
- 出力射影: `out = wo @ o_normed`（`[3072]`）。

---

## 4. DSA スパース MQA（NoPE, 1 KV head + 4-head FP8 Indexer）

出典: `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py:718-813`, `sparse_mqa_fp8_cache.py:16-67`, `indexer.py:92-167, 260-362, 570-704`。

- パラメータ: `n_heads = 16`, `n_kv_heads = 1`, `head_dim = 256`, `NoPE`（RoPE なし）, `scaling = 1 / sqrt(256) = 1/16`。
- Indexer パラメータ: `index_n_heads = 4`, `index_head_dim = 128`, `topk = 2048`, `indexer_norm_eps = 1e-6`, `q_amax_floor = k_amax_floor = 1e-10`, `weights_scale = 128^-0.5 * 4^-0.5 = 1 / (16 * sqrt(2))`。
- `dsa.sharing = "full"` のため全 8 `*` 層と MTP 層が独自に Indexer を持つ。
- Indexer 演算（入力 `h` は `attention_norm` 出力 `[3072]`）:
  - `q_in = LayerNorm(h, q_input_norm.weight, q_input_norm.bias, eps=1e-6)`（平均減算＋分散正規化＋weight＋bias）
  - `q_idx = (wq_b @ q_in).view(4, 128)`（`wq_b` は `qscale_weight` 付き FP8 対象）
  - `k_idx = LayerNorm(wk @ h, k_norm.weight, k_norm.bias, eps=1e-6)`（`[128]`, BF16 射影）
  - `w_idx = weights_proj @ h`（`[4]`, BF16 射影）
  - FP8 量子化（`ue8m0` 切り上げ 2 べき乗スケール、`indexer.py:93-105`）:
    - `amax = max(max(|v|), 1e-10)`
    - `scale = ((bits_u32(amax / 448.0) + 0x007FFFFF) & 0x7F800000)` を `float32` として解釈
    - `q_fp8 = clamp(v / scale, -448, 448).to(fp8_e4m3fn)`
    - Indexer K キャッシュは 1 トークン 132 B（`128 B FP8 + 4 B fp32 scale`）。
  - スコア計算（`t <= pos` の因果範囲）:
    - `score[t] = k_scale[t] * sum_{h=0}^{3} (w_idx[h] * q_scale[h] * weights_scale) * relu(dot(q_fp8[h], k_fp8[t]))`
  - `n_kv <= 2048` の場合は全過去トークン（`0..pos`）に attend。`n_kv > 2048` の場合は `score[t]` 上位 2048 トークンを選択。
- KV キャッシュ（`sparse_mqa_fp8_cache.py:16-67`）:
  - **幹線 8 層 (`fp8_kv_cache = true`)**: 1 トークン 528 B = `[K e4m3 (256 B) | V e4m3 (256 B) | 4 × fp32 scale]`。K/V 各 256 要素を **128 要素ごと**（計 4 グループ）に `ue8m0` 切り上げスケール（`scale_floor = 0.0`）で FP8 e4m3 化。
  - **MTP 層 (`mtp.dsa.fp8_kv_cache = false`)**: K/V をそのまま **BF16** で保持（1024 B/token）。
- MQA Attention: 選択されたトークン集合上で `softmax(Q @ K^T / 16.0) @ V`（FP32 softmax）→ `wo @ attn_out`。

---

## 5. Dense FFN と Shortcut Latent MoE

出典: `vllm/models/mistral/mistral_large5/nvidia/mlp.py:17-36, 72-109`, `moe.py:51-199, 277-453`。

- **共通活性化 (`clamped_relu2`, `mlp.py:33-35`, `moe.py:195-199`)**:
  - `clamp_scale = 16.0`
  - `c = 16.0 * tanh(x.float() / 16.0)`
  - `y = (max(0.0, c.to(bf16)))^2`
- **Dense FFN（`L1, 3, 69, 71`）**:
  - 非ゲート 2 行列: `w2(clamped_relu2(w1(x)))`（`3072 -> 12288 -> 3072`、両行列 `qscale_weight` 付き）。
- **Shortcut Latent MoE（28 層 + MTP 1 層）**:
  - **Routed 分岐の入力**: Attention 実行 **前** の残差ストリームから `shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm` で `x_sc [3072]` を生成（MTP 層では `shortcut_moe_pre_norm(mtp_linear_out)`）。
  - **ルータ（FP32 演算、`moe.py:72-96, 179-188, 307-318`）**:
    - `logits = (gate.weight @ x_sc).float()`（`[512]`）
    - `scores = sigmoid(logits)`
    - `keys = scores + router_biases`（`router_bias_space = "score"`）
    - `topk_ids = topk(keys, 10)`（同点時は小さい expert ID 優先、`moe.py:78`）
    - `weights = scores[topk_ids]`
    - `weights = (weights / sum(weights)) * 3.16`（`routed_scale = 3.16`）
  - **潜在射影 & MXFP4 エキスパート（`moe.py:445-453`）**:
    - `latent = routed_expert_down_proj @ x_sc`（`[768]`, BF16）
    - `routed_latent = sum_{i=0}^{9} weights[i] * w2_{e_i}(clamped_relu2(w1_{e_i}(latent)))`
    - `routed_out = routed_expert_up_proj @ RMSNorm(routed_latent, routed_expert_norm, eps=1e-5)`（`[3072]`, BF16）
  - **共有 Expert**: Attention 書き込み **後** の残差ストリームから `ffn_connection.reader` + `ffn_norm` を読み、`shared_experts.w2(clamped_relu2(shared_experts.w1(x_ffn)))`（`3072 -> 4096 -> 3072`, `qscale_weight` 付き）。
  - **合流**: `ffn_update = shared_out + routed_out` を `ffn_connection.writer` で残差ストリームへ書き込む。

---

## 6. 量子化フォーマット（MXFP4 & FP8 e4m3 + ue8m0）

出典: `model.py:133-181`, `mxfp4_routed_experts.py:89-95`, `csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu:61-63, 126`。

- **MXFP4 Routed Experts (`w1.weight`, `w2.weight` + `*_scale`)**:
  - `weight`: `uint8 [N, K/2]`。1 バイトに 2 個の 4-bit E2M1 コード（**下位ニブル `byte & 0xF` が偶数 `k`、上位ニブル `(byte >> 4) & 0xF` が奇数 `k`**）。
  - E2M1 テーブル（bit 3 が符号）:
    - `0..7`: `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`
    - `8..15`: `{-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0}`
  - `weight_scale`: `uint8 [N, K/32]`（E8M0 符号なし指数、32 要素ごと）。
  - スケール復元: `e == 0` は非正規/0（`0x00000000` → `0.0f`）、`1 <= e <= 254` は `bit_cast<float>(uint32_t(e) << 23) = 2^(e - 127)`、`e == 255` は NaN（チェックポイントには出現しない）。実値 = `e2m1(nibble) * scale`。
- **FP8 e4m3 + ue8m0（`qscale_weight` 付き重み）**:
  - `qscale_weight` は F32 `[N, K/32]` で全要素が正の 2 のべき乗（`1 <= exp <= 254`, 仮数 0, `model.py:138-146`）。
  - ロード時パッキング: `e8m0 = (bits_u32(scale) >> 23) & 0xFF`, `q = round_fp8_e4m3fn(clamp(w / scale, -448.0, 448.0))`（`model.py:178-181`）。
  - 演算時逆量子化: `w_hat = float(q_fp8_e4m3fn) * bit_cast<float>(uint32_t(e8m0) << 23)`。

---

## 7. 3-token MTP ヘッド (`mtp_layers.0`)

出典: `vllm/models/mistral/mistral_large5/nvidia/mtp.py:52-298`。

- 入力正規化（`norm_strategy = "megatron"`, `mtp.py:229-231, 283-288`）:
  - `e_norm = RMSNorm(tok_embeddings[next_tok], mtp_norm_e, eps=1e-5)`
  - `h_norm = RMSNorm(h, mtp_norm_h, eps=1e-5)`
    - ステップ 1 の `h` は幹線の最終 `norm` 出力。ステップ 2・3 の `h` は前ステップの `mtp_norm` 出力。
  - `x = mtp_linear @ concat(e_norm, h_norm)`（**`e_norm` が先頭 3072 列、`h_norm` が後半 3072 列**、`mtp.py:115`）。
- `mtp_layers.0`（Wide Residual ではなく通常の単一残差接続、`mtp.py:167-192`）:
  - `residual = x`
  - `shortcut_in = residual`（`mtp_linear` 出力そのもの）
  - `attn_out = DSA_SparseMQA_BF16KV(RMSNorm(x, attention_norm))`
  - `residual = residual + attn_out`
  - `normed_ffn = RMSNorm(residual, ffn_norm)`
  - `routed_in = RMSNorm(shortcut_in, shortcut_moe_pre_norm)`
  - `ffn_out = shared_experts(normed_ffn) + routed_moe(routed_in)`
  - `out = RMSNorm(residual + ffn_out, mtp_norm)` → 共有 `output.weight` で logits 算出。

---

## 8. Tekken v15 トークナイザとチャットプロトコル

出典: `tekken.json`, `vllm/reasoning/mistral_reasoning_parser.py`, `vllm/tool_parsers/mistral_tool_parser.py`。

- 語彙構成: `default_num_special_tokens = 1000`（ID `0..999`）＋ BPE `vocab`（261,144 個、ID `1000 + rank`）。合計 `262,144`。
- 主要特殊トークン ID:
  - `0: <unk>`, `1: <s>`, `2: </s>`, `3: [INST]`, `4: [/INST]`
  - `5: [AVAILABLE_TOOLS]`, `6: [/AVAILABLE_TOOLS]`, `7: [TOOL_RESULTS]`, `8: [/TOOL_RESULTS]`, `9: [TOOL_CALLS]`
  - `17: [SYSTEM_PROMPT]`, `18: [/SYSTEM_PROMPT]`, `19: [TOOL_CONTENT]`
  - `32: [ARGS]`, `33: [CALL_ID]`, `34: [THINK]` (`is_control=false`), `35: [/THINK]` (`is_control=false`)
  - `36: [MODEL_SETTINGS]`, `37: [/MODEL_SETTINGS]`
- チャットテンプレート順序（公式 `InstructTokenizerV15` / `V13` 準拠: `call_id` はツール呼び出し・結果のどちらにもトークン化しない）:
  - `<s>` + (optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`) + (optional `[AVAILABLE_TOOLS]<json>[/AVAILABLE_TOOLS]`) + (optional `[MODEL_SETTINGS]<json>[/MODEL_SETTINGS]` を最初の `[INST]` 直前に配置。`reasoning_effort` は `"low"|"high"|"max"`, default `"high"`) + `[INST]...[/INST]` + assistant 応答（`[THINK]...[/THINK]` + content / `[TOOL_CALLS]<name>[ARGS]<json>`）+ `</s>`。
- ツール応答: `[TOOL_RESULTS]<content>[/TOOL_RESULTS]`（`[CALL_ID]` / `[TOOL_CONTENT]` は V13 以降では使用しない）。
- 推奨サンプリング: `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`, `reasoning_effort = "high"`。
