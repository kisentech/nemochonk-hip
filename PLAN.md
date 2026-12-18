# nemochonk-hip 推論ホスト制作プラン

作成日: 2026-12-18（rev 2: 数式確定仕様・VRAM/GTT 予算・屋根線性能モデル統合、`llama.cpp` 完全非依存）  
対象モデル: `<MODEL_DIR>`（`NemoChonk-Nano-95B-A7B-Preview`, Mistral 5 Nano Preview / 総 95.2B・アクティブ 6.7B）  
対象マシン: RX 7800 XT (`gfx1101`) + RX 9060 XT (`gfx1200`) + Ryzen 5 3600 + DDR4-3200 (`MemTotal` 47.0 GiB) / ROCm 10.2.0

---

## 1. ゴールと設計方針

外部推論ランタイム（`llama.cpp` や Python/vLLM）に一切依存せず、先行実装（`../qwen27b-hip`, `../qwen4-35b-hip`）と同じく **単一 C++20/HIP 実行バイナリ** として `NemoChonk-Nano-95B-A7B-Preview` を高速・決定論的にサーブする専用推論ホスト `nemochonk-hip` を構築する。

### コア方針

1. **再量子化なし・`safetensors` 直読み**:
   - ダウンロード済みの 4 シャード（計 58.94 GiB）を直接読み込む（中間ファイルや変換フォーマットは一切作らない）。
   - モデル全体の約 78% を占める Routed Experts（幹線 28 層分 44.62 GiB + MTP 1.59 GiB = 46.21 GiB）は純正 `MXFP4`（`e2m1` + `ue8m0` ブロックスケール）のまま演算する。
   - テキスト幹線（計 9.46 GiB BF16）のうち、リカレント誤差に敏感な GDP 線形 Attention（3.68 GiB）と LM head（1.50 GiB）等は `BF16` を維持する。一方、公式 `qscale_weight`（block `1×32`、2 のべき乗スケール）が付与された DSA 射影・共有 Expert・Dense FFN・`mtp_linear`（BF16 2.30 GiB + F32 qscale 0.14 GiB）は、ロード時に `round_fp8_e4m3(clamp(w / scale))` で **`FP8 e4m3`（＋ `ue8m0` 1B スケール）にパックして VRAM 格納することを必須** とする（7800 XT 側で約 0.7 GiB を節約して VRAM 予算を成立させるため。演算時は両 GPU ともレジスタ内で `BF16`/`FP32` に逆量子化して計算する）。
2. **異種デュアル GPU + 2 段ホストアリーナの非対称協調（BIA-TP + Shortcut MoE オフロード）**:
   - **`GPU 0` (`ROCm0`: RX 7800 XT, `gfx1101`, アイドル差引後 16193 MiB 使用可能)**: VRAM 帯域が **約 495 GB/s** と速い一方、チップセット経由 **PCIe Gen3 x4（実効 2.1–3.5 GB/s）** が狭い。ホスト RAM オフロード層には一切関与させず、VRAM 常駐の幹線スライスと VRAM 常駐 MoE / MTP スライスの高速処理に専念させる。
   - **`GPU 1` (`ROCm1`: RX 9060 XT, `gfx1200`, アイドル差引後 16239 MiB 使用可能)**: VRAM 帯域は **約 282 GB/s** だが、**CPU 直結 PCIe Gen4 x16（実効 22–25 GB/s）** を持ち、幹線・VRAM 常駐 MoE スライスに加えてホスト RAM との高速 DMA 経路を担う。
   - **GTT 上限（`23.48 GiB`）に適合する 2 段ホスト MoE アリーナ**: 実機の `amdgpu` GTT / TTM 上限（`mem_info_gtt_total = 23.48 GiB`）を超えないよう、ホスト配置 MoE 16 層（25.5 GiB）を **`hipHostMallocMapped` アリーナ 12 層（19.1 GiB）＋ `MemorySwapMax=0` 下の `MAP_ANONYMOUS | MAP_POPULATE` アリーナ 4 層（6.4 GiB、CPU 専用）** に分けて保持し、ファイル `mmap` ページキャッシュ追い出しによるディスク待ちも完全に防ぐ。
   - **Shortcut MoE の並列実行**: MoE 28 層は Attention 実行前の残差から並列に分岐する (§3.2)。GPU が Attention と共有 Expert を計算している間に、ホスト配置層の top-10 エキスパートを CPU AVX2 (H1) および GPU 1 mapped DMA (H2) で並列実行する。
3. **既存 `qwen4-35b-hip` 資産の最大活用**:
   - 全二重 SDMA AllReduce / コヒーレントホスト Broadcast、4 スロット MTP ロールバックリング＋適応的 MTP 深度制御、シングルスレッド OpenAI 互換 HTTP/SSE サーバ（`server.cpp`, `json.cpp`）、決定論的リダクション（float `atomicAdd` 排除）、`rocprofv3` 解析とベンチマーク群を流用・発展させる。
   - Vision（`vision_encoder` 等 3.11 GiB BF16）は初期フェーズではロード対象外とし、追加時は VRAM 常駐 MoE を 2 層ホストへ移して分離対応する。
4. **仕様参照と数値オラクルの一本化**:
   - 数式仕様の正は Mistral 公式リファレンス実装（`mistral/Mistral5-NemoChonk-Preview`、同リポジトリ内の RDNA3 用 `csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu` もカーネル参考にする）に統一する。
   - 数値検証オラクルは `safetensors` を直接 `mmap` して単層・小入力を厳密計算する軽量 Python/NumPy スクリプト（`bench/verify_reference.py`）で生成し、中間フォーマット変換を一切行わない。

---

## 2. モデル実構造とメモリ予算（実ファイル計測値）

### 2.1 サブレイヤ構造（全 72 サブレイヤ + MTP）

`params.json` の `hybrid_layer_pattern`（長さ 72）:
```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

| 記号 | 層数 | 対象インデックス | 役割・主要テンソル形状 (`dim=3072`) と確定仕様 |
|---|---:|---|---|
| `M` | 32 | `0, 2, 4, 7, 9, 11, ...` | **GDP 線形 Attention** (`Gated DeltaProduct`): `n_qk_heads=24, n_v_heads=24, qk_dim=128, v_dim=64`、`num_householder=3` (`wk [9216,3072]`, `wv [4608,3072]`, `w_beta [72,3072]`, `wq [3072,3072]`, `w_decay [24,3072]`, `q/k/v_conv1d [*,4]`, `wo_gate [1536,3072]`, `o_norm [1536]`, `wo [3072,1536]`)。`qscale` は無く `BF16` 維持 |
| `*` | 8 | `5, 12, 21, 30, 39, 48, 57, 64` | **DSA スパース MQA** (`NoPE`, `rope_head_dim=0`): `n_heads=16` (`wq [4096,3072]`), `n_kv_heads=1` (`wk/wv [256,3072]`), `wo [3072,4096]` + FP8 Indexer (`4 heads × 128`, `topk=2048`, `wq_b [512,3072]`, `wk [128,3072]`, `weights_proj [4,3072]`)。`qscale` は `wq/wk/wv/wo/indexer.wq_b` に付属。`dsa.sharing="full"` は全 8 層が独自インデクサを実行する意味（層間共有なし） |
| `-` | 4 | `1, 3, 69, 71` | **Dense FFN**: `w1 [12288, 3072]`, `w2 [3072, 12288]`（非ゲート 2 行列、活性化 `relu(16·tanh(x/16))²`） |
| `E` | 28 | 直前の `*` / `M` 層と同じ `layers.N` に格納 | **Latent Shortcut MoE** (`shortcut_moe_pos1=true`): 直前のサブレイヤ（`L5, 7, 9, 12, ...`）と同居。routed 分岐は **Attention 実行前** の残差ストリームを `shortcut_moe_reader.read_logit [3]` + `shortcut_moe_pre_norm [3072]` で読み、同じ正規化入力を `gate [512,3072]` と `routed_expert_down_proj [768,3072]` に通す。`router_biases [512]` (`NORMALIZED_SIGMOID`, top-10, `scale=3.16`) で選んだ `512 × (w1 [4096,768], w2 [768,4096] MXFP4)` → `routed_expert_norm [768]` → `routed_expert_up_proj [3072,768]`。共有 Expert (`shared_experts` 3072→4096→3072) は **Attention 実行後** の残差を `ffn_connection.reader` + `ffn_norm` で読む。出力は `shared + up_proj(latent)` |
| 全層共通 | 72 | 各サブレイヤ入出力 + 最終読み出し | **Wide Residual** (`num_residuals=3`): 埋め込みを 3 本に複製して開始。読み出しは `RMSNorm(Σ_s sigmoid(read_logit[s])·stream[s])`、書き込みは `stream ← diag(1 − 0.1·sigmoid(−retention_logit))·stream + (2·sigmoid(write_logit)) ⊗ update`（`max_forget=0.1`）。logit は定数のためロード時に一度だけ活性化して保持する。末尾は `wide_residual_readout.read_logit [3]` → `norm [3072]` → `output [262144, 3072]` (FP32 logits) |
| `mtp` | 1 (depth 3) | `mtp_layers.0` | **3-token MTP**: **`concat(mtp_norm_e(emb), mtp_norm_h(h))`（`emb` 側が先頭 3072 列、`h` 側が後半 3072 列）** → `mtp_linear [3072, 6144]` → `mtp_layers.0` → `mtp_norm` → 共有 `output.weight`。`h` は幹線の最終正規化出力（2・3 ステップ目は前ステップの `mtp_norm` 出力）、`emb` は次トークン埋め込み。MTP 内部は Wide Residual ではなく通常の残差接続で、routed 分岐は `mtp_linear` 出力を `shortcut_moe_pre_norm` で正規化したものを読む |

### 2.2 チェックポイント実サイズ内訳（safetensors ヘッダ集計）

| 区分 | 元 dtype | サイズ (GiB) | ホストでの扱い |
|---|---|---:|---|
| 幹線 `gdp` + `emb/out` + ルータ/潜在射影・Norm | `BF16` | 7.01 | `tok_embeddings` (1.50 GiB) は Host RAM 匿名アリーナのテーブル引き。残り **5.51 GiB** は `BF16` のまま両 GPU に BIA-TP 分割配置 |
| 幹線 `dsa` + `shared_experts` + Dense FFN | `BF16` 2.30 + `F32` qscale 0.14 | 2.45 | 公式 `qscale_weight` でロード時 `FP8 e4m3` + `ue8m0` 1B スケール化（**約 1.19 GiB**、F32 スケール保持時でも 1.30 GiB） |
| 幹線 Routed Experts（28 MoE 層 × 512 experts） | `U8` (`MXFP4`) | 44.62 | 1 層あたり **1.594 GiB**（1 expert = **3.188 MiB**）。**12 層（19.13 GiB）** を両 GPU VRAM に常駐、**16 層（25.50 GiB）** を 2 段 Host RAM アリーナに配置 |
| MTP ヘッド（幹線 + 512 experts） | `BF16` 0.15 + `U8` 1.59 + `F32` 0.01 | 1.75 | ドラフト毎ステップで走るため **全量を両 GPU VRAM に BIA-TP 分割常駐** |
| Vision エンコーダ & アダプタ | `BF16` | 3.11 | 初期実装ではロード対象外（VRAM/RAM 消費ゼロ） |

### 2.3 KV キャッシュ・リカレント状態メモリ

- **DSA KV + Indexer キャッシュ（幹線 8 層 + MTP 1 層 = 計 9 層のみ）**:
  - 層間共有は無いため KV と Indexer は 9 層分保持する。`n_kv_heads = 1` の MQA なので、両 GPU に同一 KV キャッシュをミラー保持しても容量負担が小さく、Attention の KV 転送をゼロにできる。
  - 1 トークンあたり: 幹線 8 層は FP8 K/V (`fp8_kv_cache=true`) が `256 + 256 B`、**MTP 層は BF16 K/V (`mtp.dsa.fp8_kv_cache=false`)** が `512 + 512 B`、Indexer K は全 9 層 FP8 (`fp8_indexer=true`) が `9 × 128 B`。スケール込みで **約 6.2 KiB / token**。
  - **131,072 (128K) コンテキストで約 0.78 GiB / GPU**（262K で約 1.55 GiB / GPU）。
- **GDP 線形 Attention 状態（32 層）**:
  - 1 層あたり `24 heads × 128 × 64 × 4 bytes (F32) = 768 KiB` ＋ `conv1d` 3 トークン履歴 `~100 KiB`。
  - 全 32 層 × 4 スロット（MTP ロールバックリング用）でも合計約 112 MiB（`15:9` ヘッド分割で 7800 XT 約 70 MiB、9060 XT 約 42 MiB、コンテキスト長に無関係で一定）。

### 2.4 目標メモリバジェット（`--ctx 131072` 時）

`AGENTS.md` のマージン規約（ワーストケースピークで空き VRAM `≥ 250 MiB`、初回リクエストで +100–500 MiB 増加し得る）に従い、物理容量からアイドル VRAM（実測: 7800 XT 175 MiB / 9060 XT 65 MiB）を差し引いた使用可能量に対し **ロード時点の空き各カード `≥ 700 MiB`** を確保する。

| デバイス / アリーナ | 使用可能上限 | 配分内訳 | 合計使用 | ロード時空き |
|---|---:|---|---:|---:|
| **GPU 0: RX 7800 XT** (`gfx1101`) | 16193 MiB | 幹線 TP 62.5% (4362) + KV/GDP リング (870) + MTP TP 62.5% (1120) + VRAM MoE 12層×`7/16` (8568) + ワークスペース (307) | 15227 MiB | **966 MiB** |
| **GPU 1: RX 9060 XT** (`gfx1200`) | 16239 MiB | 幹線 TP 37.5% (2617) + KV/GDP リング (842) + MTP TP 37.5% (672) + VRAM MoE 12層×`9/16` (11016) + ワークスペース/DMA (358) | 15505 MiB | **734 MiB** |
| **Host Arena 1: GTT Mapped** (`hipHostMallocMapped`) | 23.48 GiB (`mem_info_gtt_total`) | Host MoE **12 層** (19.13 GiB) + AllReduce/Broadcast/Stage コヒーレント領域 (~0.35 GiB) | ~19.48 GiB | **~4.0 GiB GTT 余裕** |
| **Host Arena 2: Anonymous Heap** (`MAP_ANONYMOUS\|MAP_POPULATE`) | 47.0 GiB (システム総 RAM) | Host MoE **4 層** (6.38 GiB, H1 CPU 専用) + `tok_embeddings` (1.50 GiB) + 会話状態キャッシュ (~0.85 GiB/会話) + Arena 1 & OS | ~28.2 GiB (総 RAM 合算) | **~18.8 GiB RAM 余裕** |

- **逆傾斜 Intra-Expert TP (`7:9` = `1792 : 2304`) の狙い**: 幹線と MTP を帯域比 `62.5% : 37.5%` で割ると GPU 1 側に約 1.75 GiB 多く VRAM 余裕が残る。そこへ VRAM 常駐 MoE 12 層の中間次元 `4096` を逆傾斜の `1792 : 2304`（どちらも 256 の倍数）で分割して載せることで、**全 12 層の MoE でも MTP ドラフトでも常に両 GPU（合算 777 GB/s）を並列稼働**させつつ両カードに 730–960 MiB の空きを残せる（対照候補として「各カード 6 層まるごと＋MTP GPU 1 固定」も Phase 3 で実測比較する）。
- 配分は `--probe` でロード前にシミュレーション出力し、Phase 3 / Phase 6 の 4 Hz サンプラ実測値で最終調整する。

---

## 3. 並列化・実行パイプラインと性能モデル

### 3.1 幹線 BIA-TP（帯域比に応じた非対称テンソル並列）
VRAM 帯域比（7800 XT `495 GB/s` : 9060 XT `282 GB/s` ≒ `63.7% : 36.3%`）に基づき Wave32 / タイル境界で分割する：
- **GDP 線形 Attention (24 heads)**: `GPU 0 : GPU 1 = 15 : 9`（または `16 : 8`）ヘッド分割。状態更新はヘッド単位で完全独立のため通信不要、`wo` 出力後に AllReduce。
- **DSA スパース MQA (16 Q-heads, 1 KV-head, 4 Indexer-heads)**: KV と Indexer は各層ごとに両カードでローカル保持（1 層あたり 640 B/token と極小）。16 Q-heads と `wo` を `10 : 6` 分割。
- **Dense FFN (12288) / Shared Expert (4096)**: 中間次元を `7680 : 4608` / `2560 : 1536`（256 の倍数）で分割。
- **LM Head (`262144 × 3072`) と分散サンプリング**: 語彙行を `163840 : 98304`（`62.5% : 37.5%`）に分割し、262K logits 全体の PCIe 転送を回避する。
  - **Greedy (`temp=0`)**: 各カードの局所 argmax `(max_logit, token_id)`（8 B）のみ交換。
  - **推奨 `min_p` サンプリング (`top_p=1.0, top_k=0, min_p>0`)**: 各カードの局所最大 logit（4 B）を交換して全局最大 `z_max` を共有すれば、`z_i ≥ z_max + T·ln(min_p)` のフィルタは正規化定数 `Z` に依存しないため **各シャード内で無近似に独立判定できる**。各シャードで候補 1 個と部分確率質量 `Z_d`（8 B）を抽出し、`Z_0 : Z_1` の比率で最終選択する（MTP Verify 時はドラフトトークンが属するシャードから該当確率 4 B のみ取得）。
  - **汎用 OpenAI クライアント互換フォールバック (`top_p < 1.0` または `top_k > 0` 指定時)**: `top_k > 0`（例: `k ≤ 256`）は各シャード上位 `k` 個の集約、`top_p < 1.0 && top_k == 0` 指定時のみ `min_p` 通過候補（または BF16 logits）をホスト集約して厳密に nucleus 境界を計算する。

### 3.2 Shortcut MoE 層の実行パイプライン
MoE を持つ 28 サブレイヤでは、Attention 実行前の残差から **(A) Attention/GDP → 残差書込 → 共有 Expert** と **(B) Routed Experts (`3072 → 768 → top-10 MXFP4 → 768 → 3072`)** が並列に走り、最後に `shared + up_proj(routed)` で合流する。

1. **VRAM 常駐 MoE 層（12 層 + MTP 1 層）**:
   - 主候補では全 12 層を `1792 : 2304` Intra-Expert TP（MTP は `2560 : 1536`）で両 GPU 並列実行し、`768` 次元（1.5 KiB/token）の状態で AllReduce してから `routed_expert_norm` → `up_proj` を行う。
2. **Host RAM 配置 MoE 層（16 層 = GTT Arena 12 層 + Anonymous Arena 4 層）**:
   - 層の冒頭で `gate [512, 3072]` と `routed_expert_down_proj [768, 3072]` を先行計算し、選択された top-10 ID と **768 要素（1.5 KiB/token）** の潜在ベクトルだけをコヒーレントホストメモリへ書き出す。
   - **同時に** GPU 0 / GPU 1 はメインストリームで Attention/GDP と共有 Expert を実行する。
   - ホスト側の実行経路はデコードとプリフィルで使い分ける：
     - **Mode H1（CPU AVX2 + F16C/FMA スレッドプール、デコード既定 & Arena 2 担当）**: Ryzen 5 3600 の 6C/12T が DDR4-3200（実測 ~38.3 GiB/s）上の `MXFP4` エキスパートを直接計算し、`768` 要素（1.5 KiB）だけを GPU へ返す。PCIe 往復は 3 KiB で済む。
     - **Mode H2（GPU 1 Gen4 x16 Mapped Host DMA、チャンクプリフィル主担当）**: Arena 1（12 層 = 19.13 GiB）の `MXFP4` タイルを RX 9060 XT (`GPU 1`) の別 `hipStream` から Gen4 x16 越し（22–25 GB/s）にフェッチして計算する。残る Arena 2（4 層 = 6.38 GiB）はプリフィル中も CPU H1 が並列処理する。
     - **Hybrid Decode (H1 + H2)**: デコード時も Arena 1 の一部エキスパート（例: 10 個中 3–4 個）を GPU 1 H2 に分担させる拡張（Phase 5 で評価）。

### 3.3 屋根線性能モデルと目標値（Phase 3 実測で更新）

デコード 1 ステップあたりのホストエキスパート読み出し量は **16 層 × 10 × 3.188 MiB = 510 MiB**。

| モード | ホスト読み出し経路 | ホスト 16 層の下限時間 | 備考 |
|---|---|---:|---|
| **H1 単独** (Decode 既定) | CPU DDR4-3200 (~38.3 GiB/s) | 約 13.0 ms | GPU 幹線 (~10 ms) と一部オーバーラップし、全体 **~18–22 ms/tok (45–55 tok/s)** |
| **H2 単独** (Arena 1 のみ) | GPU 1 Gen4 x16 (22–25 GB/s) | (16層換算 21–24 ms) | デコード単独には帯域不足。大チャンクプリフィルおよび Hybrid 補助に使う |
| **Hybrid (H1 + H2)** | CPU (~65%) + GPU 1 (~35%) | 約 8.5 ms | Phase 5 最適化ターゲット |

- **チャンクプリフィル（`chunk = 2048`）**: 512 experts / top-10 では `B ≥ 256` でほぼ全エキスパート（99%+）が選ばれる。`2048` チャンクあたり Arena 1（19.13 GiB）を GPU 1 H2（~0.90–0.98 s）、Arena 2（6.38 GiB）を CPU H1 で並列処理し、Gen3 x4 上の AllReduce（量子化 AllReduce 併用で圧縮）と幹線演算を合わせてチャンクあたり ~1.2–1.35 s（**1,500–1,700 tok/s**）が屋根線になる。
- **MTP の損益分岐と事前判定**: Verify (`B=4`) では 4 トークンが異なるエキスパートを選ぶとホスト読み出し量が単トークンの約 2.5–3.5 倍（重複率次第）に増える一方、GPU 側の幹線 (~10 ms) は 4 トークンで 1 回に償却され、MTP ドラフト自体も両 GPU 分割により高速（1 段 ~1.5–2 ms）に回る。Phase 2 で実テキスト・コード上のドラフト位置間エキスパート重複率を実測し、Phase 4 で **推奨サンプリング時に MTP なし比 +15% 以上の実効スループット向上が出る場合のみ既定 ON** にする。

| 指標 | Phase 3 ゲート目標 | Phase 5 最終目標（MTP なし基準） |
|---|---:|---:|
| デコード `tg`（短文、H1 / Hybrid） | ≥ 45 tok/s | ≥ 55 tok/s（MTP 有効時は ≥ 65 tok/s） |
| プリフィル `pp`（2048 チャンク、H2+H1） | ≥ 1350 tok/s | ≥ 1550 tok/s（128K 所要 ≤ 85 s） |

---

## 4. ディレクトリ・ファイル構成（`nemochonk-hip/`）

```text
nemochonk-hip/
├── CMakeLists.txt                  # ROCm 10.2 amdclang++, gfx1101;gfx1200, C++20/HIP
├── PLAN.md                         # 本ドキュメント
├── README.ja.md / README.md        # ビルド・起動方法・実測ベンチマーク記録
├── include/nemochonk/
│   ├── config.hpp                  # モデル定数 (72層パターン, SplitPlan, Arena1/Arena2/VRAM割当)
│   ├── spec_notes.md               # Phase 0 の出力: 公式参照実装から抽出した数式と出典 (ファイル・行)
│   ├── safetensors.hpp             # マルチシャード safetensors パーサ・テンソルローダ
│   ├── tokenizer_tekken.hpp        # Tekken v15 (262k BPE + Unicode カテゴリ表 + チャットテンプレート)
│   ├── wtile_mxfp4.hpp             # MXFP4 / FP8(ue8m0) / BF16 Wave32 タイル定義と CPU 参照逆量子化
│   ├── cpu_moe.hpp                 # AVX2 スレッドプールによるホスト MXFP4 Latent MoE ワーカー
│   ├── model.hpp                   # 重みロード・GPU0/GPU1/GTT Arena1/Anon Arena2 配置管理
│   ├── engine.hpp                  # 推論エンジン (Prefill, Decode, 4-slot MTP Ring, HIP Graph)
│   └── server.hpp                  # OpenAI 互換 HTTP/SSE サーバインターフェース
├── src/
│   ├── main.cpp                    # CLI (--self-test, --probe, --chat, --serve, --bench-*)
│   ├── safetensors.cpp
│   ├── tokenizer_tekken.cpp
│   ├── wtile_mxfp4.cpp
│   ├── cpu_moe.cpp                 # -mavx2 -mfma -mf16c 最適化カーネル
│   ├── model.cpp
│   ├── engine.cpp
│   ├── json.cpp                    # qwen4-35b-hip から流用・拡張
│   ├── server.cpp                  # reasoning_effort / [THINK] / [TOOL_CALLS] / json_schema 対応
│   └── kernels/
│       ├── probe.hip               # デバイス順序確認 (ROCm0=7800XT, ROCm1=9060XT)・GTT/帯域テスト
│       ├── mxfp4_moe.hip           # Wave32 MXFP4 Fused MoE (w1 -> squared_relu_clamp -> w2)
│       ├── trunk_gemm.hip          # BF16 / FP8(block-32 ue8m0 -> BF16逆量子化) Wave32 GEMV & GEMM
│       ├── wide_residual.hip       # 3-stream WideResidual read/write/retention + RMSNorm 融合
│       ├── gdp_linear_attn.hip     # conv1d(k=4) + 3-Householder Gated DeltaProduct (Decode & Chunk Prefill)
│       └── dsa_sparse_attn.hip     # FP8 4-head Indexer + Top-2048 選択 + 1-KV-head NoPE MQA
└── bench/
    ├── verify_reference.py         # safetensors 直読み + NumPy による単層・小入力ゴールデン値生成
    ├── golden/                     # verify_reference.py で生成した単層入出力・トークナイザ期待値
    ├── compare_speed.py            # qwen4-35b-hip/bench から移植 (pp / tg / vsteps / 4Hz VRAM)
    ├── compare_quality.py          # Greedy / 50K+ NIAH / Tool Call / Python コーディング検証
    ├── greedy_agreement.py         # 決定論性 (0/N 不一致) と最適化前後の出力一致検証
    └── analyze_trace.py            # rocprofv3 カーネルトレース集計
```

---

## 5. 技術要点と実装仕様

1. **`MXFP4` + `ue8m0` の高速逆量子化（HIP & AVX2）**:
   - `ue8m0` スケール（1 byte / 32 要素）は符号なし指数のみのため、`(uint32_t(scale) << 23)` のビットシフトで `float` 倍率へ即変換できる（境界値 `0` / `0xFF` の扱いは Phase 0 で公式実装と照合）。
   - `e2m1`（4-bit, 16通り: `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`）は Wave32 のレジスタ LUT / `v_perm_b32` または AVX2 の `_mm256_shuffle_epi8` (`pshufb`) で 32 要素一括展開する（公式リポジトリの `csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu` も実装参考にする）。
2. **`GDP`（3-Householder 線形 Attention）の更新順とレジスタ配置**:
   - トークンごとに 3 回の delta-rule サブステップを実行し、減衰 `g = softplus(w_decay·x + dt_bias)·(−exp(A_log))` は最初のサブステップのみ、`q`（L2 正規化）の読み出しは最終サブステップのみに適用する。`k` も各サブステップで L2 正規化し、`β = sigmoid(w_beta·x)`。
   - チェックポイントの `wk` / `wv` / `w_beta` および `k_conv1d` / `v_conv1d` は head-major 格納のため、ロード時に update-major へ並べ替える。
   - `conv1d(k=4)` → SiLU 後に更新を行い、出力は `silu(wo_gate·x)` ゲート → head 単位 RMSNorm → `o_norm` → `wo`。
   - リカレント状態 `S`（head あたり `128 × 64`）は必ず **`FP32`** で保持し、Decode（`B=1..4`）では Wave32 レジスタ内に状態を常駐させて 3 反復完了後に 1 回だけグローバルメモリへ書き戻す融合カーネルにする。
3. **`DSA`（スパース MQA）**:
   - 全 8 つの `*` 層および MTP 層が独自に 4-head FP8 Indexer（bias 付き LayerNorm `q_input_norm` / `k_norm` → スコア計算 → `topk=2048` 選択）を実行する。`n_kv ≤ 2048` の間はマスク無しの全件 MQA を行う。
   - 幹線 8 層の K/V キャッシュは `FP8`、MTP 層の K/V キャッシュは **`BF16`**、Indexer K キャッシュは全 9 層 `FP8`（スケール粒度は Phase 0 で公式実装を確認）。
4. **`Wide Residual`（3 ストリーム残差）**:
   - 読み出し `RMSNorm(Σ_s sigmoid(read_logit[s])·stream[s])`、書き込み `stream ← diag(1 − 0.1·sigmoid(−retention_logit))·stream + (2·sigmoid(write_logit)) ⊗ update`。
   - 各層の係数 3 要素は定数のため、ロード時に活性化済みの `float` 値へ事前変換しておく。
5. **ルーティング・活性化関数・演算精度**:
   - ルーティングは `NORMALIZED_SIGMOID` + `router_biases` (`router_bias_space="score"`) + `routed_scale=3.16` で top-10 を選択。
   - FFN 活性化は Dense FFN・共有 Expert・Routed Expert すべて共通で `relu(16·tanh(x/16))²`（`squared_relu_tanh_clamp_scale=16.0`）。
   - `gfx1101` (RDNA3) はハードウェア FP8 WMMA を持たないため、両 GPU 間の数値一貫性と精度を優先し、既定では `FP8` / `MXFP4` 重みを `BF16` / `FP32`（または `Q8_1` 整数内積）へ展開して演算する（動的 FP8 アクティベーション量子化 W8A8/W4A8 は Phase 5 の速度・精度比較オプションとする）。
6. **決定論性の維持**:
   - MoE top-10 合成や AllReduce で浮動小数点 `atomicAdd` を使わず、固定順加算で `temp=0` の自己一致率 100%（不一致 0）を保証する。
7. **`Tekken v15` トークナイザとプロトコル処理**:
   - `tekken.json`（`version = "v15"`, `vocab` 261,144 + `special_tokens` 1,000 = 262,144, base64 `token_bytes`）を C++ で直読みする。事前分割正規表現が `Lu/Ll/Lt` と `M` を使うため、大文字・小文字・結合文字を判定する軽量 Unicode カテゴリ表を組み込む。
   - `[SYSTEM_PROMPT]` (17/18)、`[AVAILABLE_TOOLS]` (5/6)、`[MODEL_SETTINGS]` (36/37: `reasoning_effort` と `json_schema` を保持し最初の user `[INST]` の直前に配置)、`[INST]` (3/4)、`[THINK]`/`[/THINK]` (34/35: **`is_control=false`**)、`[TOOL_CALLS]` (9) + `[CALL_ID]` (33) + `[ARGS]` (32)、`[TOOL_RESULTS]` (7/8) をサポートし、OpenAI API と相互変換する。
8. **サンプリング既定値**:
   - モデルカード推奨値である **`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`** を既定にする（`qwen4-35b-hip/src/server.cpp` 流用時の Qwen 向け既定値 `0.6 / 0.95 / top_k 20` は必ず置き換える）。
9. **2 段ホストアリーナとページ退避防止**:
   - ロード時に `safetensors` から **Arena 1 (`hipHostMallocMapped`, 12 層 = 19.13 GiB)** と **Arena 2 (`mmap(MAP_ANONYMOUS | MAP_POPULATE)`, 4 層 = 6.38 GiB + `tok_embeddings` 1.50 GiB)** へ重みを展開・コピーした後は、`safetensors` の `mmap` を閉じる（`munmap`）。これによりファイルページキャッシュによる RAM 二重消費と推論中の SSD 読み込みスパイクを根絶しつつ、GTT 上限（`23.48 GiB`）内に確実に収める。

---

## 6. 段階的実装ロードマップ

### Phase 0: 公式リファレンス仕様の確定と単層検証ハーネス作成（目安 1 日）
- 公式リファレンス（`mistral/Mistral5-NemoChonk-Preview`）のモデル実装・トークナイザ・tool-call パーサを参照し、全オペレータの正確な数式・境界処理（`ue8m0` スケール境界、DSA FP8 KV スケール粒度、MTP 2・3 段目の `h` 受け渡し、`[CALL_ID]` の扱い）を出典（ファイル・行番号）付きで `include/nemochonk/spec_notes.md` に記録する。
- `safetensors` を直接 `mmap` して NumPy（必要に応じて軽量 CPU venv の `tiktoken` / `mistral_common` のみ併用）で単層（GDP 層・DSA 層・Dense FFN 層・Shortcut MoE 層・MTP 層）の出力とトークン ID 列を計算する `bench/verify_reference.py` を作成し、`bench/golden/` に単体検証用ゴールデンデータを生成する。

### Phase 1: プロジェクト骨格・ローダ・トークナイザ・`--self-test`（目安 1–2 日）
- `CMakeLists.txt` 作成（`ROCM_PATH=$HOME/rocm-10/install` 固定対応、RPATH 設定）。
- `safetensors` 4 シャードローダ、2 段ホストアリーナ確保（Arena 1 GTT + Arena 2 Anonymous）、および `--probe`（`ROCm0=7800 XT`, `ROCm1=9060 XT` 検証、GTT 空き確認、全テンソル形状チェック、VRAM/Host メモリ予算表示）。
- `Tekken v15` C++ トークナイザ＋チャットテンプレート実装と `bench/golden/` との完全一致セルフテスト。
- `MXFP4` (`e2m1` + `ue8m0`) および公式 `qscale_weight` 付き `FP8` 逆量子化の CPU/GPU 等価性 `--self-test`。
- **ゲート**: トークナイザ一致 100%、逆量子化および GTT + Anonymous アリーナ確保の正常動作。

### Phase 2: 正解動作優先のフルモデルフォワード（Correctness Baseline）（目安 3–5 日）
- 各層の単体出力を `bench/golden/` と突き合わせて誤差検証した上で、72 サブレイヤ + LM Head のフルフォワードを通す（不具合切り分けを優先し、HIP Graph 無し・小バッチ逐次 Prefill から開始）。
- `--chat --temp 0` で日本語・英語・コーディングプロンプトに対するコヒーレントな出力と、複数回実行でのビット完全決定論性（自己一致 100%、不一致 0）を確認する。
- **MTP ルーティング重複率計測**: 実プロンプト生成時の隣接 4 トークン間での top-10 エキスパート重複率を計測し、Phase 4 での MTP Verify ホスト読み出し量を見積もる。
- **ゲート**: 単層ゴールデン一致、フルモデルでの正常応答と決定論（不一致 0）。

### Phase 3: BIA-TP デュアル GPU 分割 ＋ Shortcut MoE ホストオフロード（目安 3–5 日）
- `qwen4-35b-hip` の全二重 SDMA AllReduce & コヒーレントホスト Broadcast を統合し、幹線を両 GPU に帯域比分割する。
- デコードの H1（CPU AVX2 スレッドプール）およびプリフィルの H2（GPU 1 Gen4 x16 Mapped DMA、Arena 1 12層）＋ H1（Arena 2 4層）並列実行を統合する。
- VRAM 常駐 MoE 12 層の配置方式（主候補: `1792 : 2304` Intra-Expert TP ＋ MTP 分割 vs 対照: 各カード 6 層単位配置）と、どの 12 層を VRAM に置くかを実測比較して決定する。
- **ゲート**: デコード `tg ≥ 45 tok/s`、2048 チャンクプリフィル `pp ≥ 1350 tok/s`、4 Hz サンプラで両カードの空き VRAM `≥ 250 MiB`。

### Phase 4: MTP 状態リング & OpenAI 互換 HTTP サーバ（目安 2–4 日）
- `src/server.cpp` を統合し、`/health`, `/v1/models`, `/v1/chat/completions`（SSE ストリーミング、`[THINK]` 分離、Tool Calling、`json_schema`、`--api-key-file ../api.key`、既定サンプリング `1.0 / 1.0 / min_p=0.005`）および会話状態の RAM キャッシュを実装する。
- Phase 2 の重複率計測で伸び代が見込める場合、`mtp_layers.0`（BF16 KV）による最大 3 トークンドラフト＋ `B=4` Verify、4 スロット状態リング（DSA KV 巻き戻し + GDP 状態スナップショット切替）、適応的 MTP 深度制御を実装する。
- **ゲート**: OpenAI 互換 API 全機能の正常動作。MTP は推奨サンプリング下で MTP なし比 +15% 以上の伸びが確認できた場合のみ既定 ON（未満ならフラグオプションとして保持し既定 OFF）。

### Phase 5: RDNA3 / RDNA4 特化スピード最適化（`rocprofv3` 駆動、目安 5–10 日）
- `~/rocm-10/install/bin/rocprofv3 --kernel-trace` で Decode / MTP Verify / Prefill のボトルネックを計測しながら段階的に高速化する：
  1. **Hybrid Decode (H1 + H2) と量子化 AllReduce (`--ar-q4` / FP8)**: Arena 1 層のデコードを CPU と GPU 1 で分担し、プリフィル時の Gen3 x4 AllReduce ペイロードも圧縮して `tg ≥ 55 tok/s`・`pp ≥ 1550 tok/s` を狙う。
  2. **カーネル融合**: `WideResidual Read + RMSNorm`、`WideResidual Write/Retention`、MoE `w1 + squared_relu_clamp + w2` を融合し、1 ステップあたりのカーネル起動数を最小化する。
  3. **デュアル GPU HIP Graph 化**: VRAM 常駐区間および H2 ストリームを HIP Graph 化して起動ギャップを削る（会話キャッシュ復元との併用で VRAM リーク傾斜が出ないか反復復元テストで検証する）。
  4. **`GDP` チャンク並列 Prefill カーネル**: 32 層の線形 Attention の Prefill をチャンク並列化する。
  5. **（オプション）VRAM Hot-Expert キャッシュ / W4A8 実験**: 空き VRAM スロットへの高頻度エキスパートキャッシュや W4A8 GEMV の精度・速度トレードオフを評価する。

### Phase 6: 安定性・VRAM マージン・品質認定（Qualification）（目安 1–2 日）
- `AGENTS.md` のハードウェア制約・運用規約に従い最終検証を行う：
  - `systemd-run --user --scope -p MemorySwapMax=0` 下での起動スクリプト整備（既存サーバの停止確認、foreground ロード徹底）。
  - 4 Hz VRAM サンプラ下で短文・長文（128K 付近）・会話切替・全 depth 充填を通し、両カードとも最小空き VRAM `≥ 250 MiB` を検証。
  - 部分 prefix 再利用・状態復元の反復試験と複数回の fresh load を行い、`journalctl -k` で GPU page fault / segfault 0 件を確認。
  - 7800 XT / 9060 XT のジャンクション温度監視（stock clocks 維持、`gpu-tune` オーバードライブ無効のまま運用）。
  - `bench/compare_speed.py`, `bench/compare_quality.py`, `bench/greedy_agreement.py` による速度・50K+ NIAH 検索精度・Tool Call・コーディング品質の定量記録と `README.ja.md` / `README.md` へのまとめ。
