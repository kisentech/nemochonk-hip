# nemochonk-hip

[English README](README.md)

`NemoChonk-Nano-95B-A7B-Preview`（Mistral 5 Nano Preview: 総 95.2B / アクティブ 6.7B）を `llama.cpp` や Python/vLLM に一切依存せず、単一 C++20/HIP 実行バイナリでサーブする専用推論エンジン＋OpenAI 互換 HTTP/SSE サーバです。

対象環境: **RX 7800 XT (`gfx1101`, 16 GB) + RX 9060 XT (`gfx1200`, 16 GB) + Ryzen 5 3600 (6C/12T) + DDR4-3200 / ROCm 10.2.0**（`--ctx 131072` で **Decode 約 40 tok/s / Prefill 185–212 tok/s**）

## 主な特徴

- **再量子化パイプライン不要・`safetensors` 4 シャード直読み**:
  - Routed Experts（MXFP4 `e2m1 + ue8m0`）を純正のまま演算。
  - 幹線射影、GDP 線形 Attention 射影、MoE `down_proj`/`up_proj`、分散 LM Head をロード時に 6 スレッド並列で `FP8 e4m3fn + ue8m0` へパッキング（各環境変数で BF16 へ切替可、ルーター `gate_w` は BF16 維持）。ロード完了後に `munmap` してページキャッシュ二重消費を防止。
- **BIA-TP デュアル GPU + 2 段ホストアリーナ（`--ctx 131072`）**:
  - 幹線（GDP `15:9`、DSA `10:6`、Dense FFN `7680:4608`、Shared Expert `2560:1536`、LM Head `163840:98304`）を VRAM 帯域比 `62.5% : 37.5%` で非対称分割し、4 スロットリングの Coherent AllReduce + WideResidual Write 融合カーネルで同期。
  - **VRAM 常駐 MoE 15 層**（`1952 : 2144` 逆傾斜 Intra-Expert TP）を両 GPU に配置し、両カードとも空き VRAM 250 MiB 以上を確保。
  - 残りホスト MoE 13 層を **Arena 1 (`hipHostMallocMapped`, 12 層 = 19.12 GiB < GTT 23.48 GiB)** と **Arena 2 (`MAP_ANONYMOUS|MAP_POPULATE`, 1 層 + `tok_embeddings` = 3.09 GiB)** に分離保持。
- **カーネル融合・2 系統静的 HIP Graph・オンデバイスサンプリング**:
  - **2 系統 Dual-GPU HIP Graph**: `pos < 2048` 用と `pos >= 2048` 用（固定グリッド FP8 Indexer＋1024 スレッド 3 パスヒストグラム top-k＋Split-KV FlashDecoding）の 2 つの静的グラフを初回に 1 度だけキャプチャ（VRAM リークゼロ、深度ドリフト解消）。
  - **カーネル融合**: GDP 6 射影融合、ストライド Conv1d+SiLU、3-Householder 再帰＋RMSNormGated 融合、`gemm_fp8 + clamped_relu2` 融合、1.6 KB パック D2H ハンドオフ。
  - **Hybrid H1+H2 Host MoE**: アイドル時スリープ対応 6 スレッド AVX2 `vpmaddubsw/vpmaddwd`（Prefill 時はエキスパート別グルーピング＋4 トークン一括デクオンタイズ）と GPU 1 Gen4 x16 Mapped DMA を `4:6` で並列実行。
  - **GPU `min_p` 圧縮サンプリング**: 262k 語彙の FP32 logits を GPU 上でフィルタし、残存候補（< 1 KB）のみ D2H して CPU で厳密な `top_p`＋RNG を実行。
- **Tekken v15 トークナイザ & OpenAI 互換 HTTP/SSE サーバ**:
  - `tekken.json` 直読み、`[THINK]`/`[/THINK]` 推論分離、`[TOOL_CALLS]`/`[CALL_ID]`/`[ARGS]` ツール呼び出し、`reasoning_effort`、`json_schema`、マルチスロット Host RAM プレフィックス状態キャッシュ、任意有効化のネイティブ 3-token MTP（`--mtp`）。

## ビルド

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## サーバ起動 / 停止

```bash
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
./start.sh          # systemd-run --user --scope -p MemorySwapMax=0 下で起動し /health 待機
./stop.sh           # 停止
```

サーバ既定パラメータ（リクエスト JSON で省略された値）は環境変数または `--serve` 時の CLI オプション（`--temp`, `--top-p`, `--min-p`, `--max-tokens`, `--reasoning-effort`）で上書きできます（優先順位: リクエスト JSON > CLI オプション > 環境変数 > 組み込み既定値）。

| 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `NEMOCHONK_DEFAULT_TEMP` | `1.0` | サーバ既定の `temperature` |
| `NEMOCHONK_DEFAULT_TOP_P` | `1.0` | サーバ既定の `top_p` |
| `NEMOCHONK_DEFAULT_MIN_P` | `0.005` | サーバ既定の `min_p` |
| `NEMOCHONK_DEFAULT_MAX_TOKENS` | `8192` | サーバ既定の `max_tokens` |
| `NEMOCHONK_DEFAULT_REASONING_EFFORT` | `high` | サーバ既定の `reasoning_effort`（`low` / `high` / `max` / 空文字） |

## 検証・ベンチマークコマンド

```bash
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview

# GPU / GTT / safetensors 形状 / メモリ予算プローブ
./build/nemochonk-hip --probe

# Tekken v15・MXFP4/FP8 CPU vs GPU 逆量子化・2 段アリーナセルフテスト
./build/nemochonk-hip --self-test

# NumPy オラクル生成（任意）と単層ゴールデン検証
python3 bench/verify_reference.py
./build/nemochonk-hip --verify-golden

# プリフィル・デコード総合ベンチマーク（区間内訳表示）
NEMOCHONK_PROFILE=1 ./build/nemochonk-hip --bench-pp 512 --max-tokens 64 --threads 6 --ctx 131072

# CLI フルモデル生成・決定論テスト
./build/nemochonk-hip --chat --temp 0 --max-tokens 64 --threads 6 \
  --reasoning-effort low --determinism-test \
  --prompt "Write a Python function to compute the nth Fibonacci number."
```

## 実測結果（`--ctx 131072`, ROCm 10.2.0）

| 検証項目 | 結果 |
|---|---|
| 本番サーバ Decode（short, 非 greedy） | **39.5–40.95 tok/s** |
| 本番サーバ Decode（深度付き, `pos >= 2048` グラフ有効） | **39.16–39.63 tok/s**（深度ドリフトなし） |
| Prefill（`--bench-pp 512` / 本番 6.1k プロンプト） | **211.9 tok/s** / **184.6 tok/s** |
| 空き VRAM（`--ctx 131072`, 15 層 VRAM MoE, 35 リクエスト後） | **GPU 0: 416 MiB / GPU 1: 257 MiB**（リーク 0–1 MiB） |
| 単層ゴールデン検証（`--verify-golden`, BF16 GDP） | Block 0 `cos=0.9999900` / Block 3 `cos=0.9999889` / Router `40/40` / MTP `cos=0.9999710` |
| BF16 リファレンスとの Greedy 一致（`bench/greedy_agreement.py`） | **2/2 完全一致** |
| 決定論性（`--temp 0 --determinism-test`） | **0/64 不一致（100% ビット完全一致）** |

## ライセンス

[MIT](LICENSE)
