<h1 align="center">Noesis-Halo</h1>

<p align="center">
  <img alt="Version v2" src="https://img.shields.io/badge/version-v2-35505B?style=for-the-badge&labelColor=182D36">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-35505B?style=for-the-badge&labelColor=182D36&logo=python&logoColor=white">
  <img alt="C++17 Zero-Dep" src="https://img.shields.io/badge/C%2B%2B17-Zero--Dep-35505B?style=for-the-badge&labelColor=182D36&logo=cplusplus&logoColor=white">
  <img alt="Memory Strict Total-O(1)" src="https://img.shields.io/badge/Memory-Strict_Total--O(1)-35505B?style=for-the-badge&labelColor=182D36">
  <a href="LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <a href="docs/technical_report_ja.md"><img alt="Docs Technical Report" src="https://img.shields.io/badge/Docs-Technical_Report-35505B?style=for-the-badge&labelColor=182D36&logo=readthedocs&logoColor=white"></a>
  <a href="https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2"><img alt="Hugging Face 30B INT4 v2" src="https://img.shields.io/badge/Hugging_Face-30B_INT4_v2-35505B?style=for-the-badge&labelColor=182D36&logo=huggingface&logoColor=white"></a>
</p>

<p align="center">
  <strong>Strict Total-O(1) KV-Cache &amp; Hierarchical Memory Retrofit for Frozen Pretrained LLMs</strong>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <strong>日本語</strong>
</p>

<p align="center">
  <a href="docs/technical_report_ja.md">技術レポート (JA)</a> ·
  <a href="docs/technical_report.md">Technical Report (EN)</a> ·
  <a href="docs/strict_o1_total_memory_spec.md">Strict O(1) Spec</a> ·
  <a href="https://github.com/Altena-Works/llama.cpp-noesis">llama.cpp-noesis (C++17)</a> ·
  <a href="https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2">Muse-Glimmer 30B INT4 v2</a> ·
  <a href="https://github.com/Altena-Works/Noesis-Halo/tree/v1">v1 Archive</a>
</p>

任意の事前学習済み Hugging Face LLM に対し、**バックボーン重みを 0-bit 無改変**のまま **Strict Total-O(1) メモリ（GPU VRAM 増分 `0 B`・Host RAM 増分 `0 B`・ディスク退避 `0 B`・1 ステップ検索計算量 O(1)）** を後付けする長文記憶アーキテクチャおよびツールキットです。

標準的な Decoder Transformer（Qwen2.5 / Llama / GPT-2 等）から、Hybrid SWA-Global・NoPE・Attention Softcap・GQA・30B INT4 Out-of-Core モデル（Gemma-3 / Qwen3.5 / LFM3 / Muse-Glimmer 30B 等）まで、モデルコードを改変せず読み取り専用フックと `Cache` インターフェースのみで動作します。

- **技術レポート（詳細ベンチマーク・考察・Q&A）**: [`docs/technical_report_ja.md`](docs/technical_report_ja.md) ([English](docs/technical_report.md))
- **Strict Total-O(1) 設計仕様書**: [`docs/strict_o1_total_memory_spec.md`](docs/strict_o1_total_memory_spec.md)
- **C++17 ネイティブコア & `llama.cpp` 統合**: [`cpp/include/llama-noesis-halo.h`](cpp/include/llama-noesis-halo.h) / [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis)
- **30B INT4 後付けモデルバンドル（v2 最新）**: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2) *(SafeTensors, `meta-models/Muse-Glimmer-1.5-30B-INT4` バックボーン 0-bit 無改変・OOC `NeuralTopicGistEncoder` 統合済)* · [`Q4_K GGUF (14.61 GiB)`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF)
- **旧リリース（v1 アーカイブ）**: Git タグ [`v1`](https://github.com/Altena-Works/Noesis-Halo/tree/v1) / HF [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo)
- **関連アーキテクチャ（Zero-KV ネイティブ事前学習）**: [`Altena-Works/Noesis`](https://github.com/Altena-Works/Noesis)

> **ステータス（2026-12-27 / Noesis-Halo v2）**: **Noesis-Halo v2** では、**6+1 型付き有界辞書**（`DIRECTIVE / SPEAKER / CODE / ENTITY / DECISION / ANCHOR + general` + Tier-D Soft Floor）、**自然文反事実スワップ棄権 & 暗黙リビジョン**（OOD 64K `NL棄権 0% → 100%`・`NL暗黙改訂 50% → 100%`）、**42.2K 連続 6 ターン対話 `6/6 PASS`**、**0.5B→4B 6 モデル段階スケーリング `47/48 (97.9%) > Full-KV 39/48 (81.2%)`**、**`Muse-Glimmer-1.5-30B-INT4` v2 全検証 PASS（`T=4096 +0.028%`, 64K `14/14 PASS`, OOC Gist 統合済）**、**500M トークン実ページ全件検証（`Tier-XL 64×`・FP64 Cody-Waite RoPE・GPU KV Epoch Rebase `Δ0 MiB`・実 3,125 万頁 `Δ0 B`・`18/18 PASS`）**、および Thinking モデル向け **`HarmonyThinkingGuard`** + **0-bit BF16 Hybrid OOC**（`hybrid_ooc.py`）を追加・検証しました（[§9 検証結果サマリー](#9-検証結果サマリー通常-llm--v1--v2-比較) 参照）。

![Noesis-Halo v2 Architecture](docs/assets/architecture_noesis_halo_v2.png)

---

## 1. 設計原則と非交渉不変条件（Hard Invariants）

Noesis-Halo は、以下の 7 条件を全モデル・全評価で無例外に満たすよう設計されています（詳細仕様: [`docs/strict_o1_total_memory_spec.md`](docs/strict_o1_total_memory_spec.md)）。

| ID | 不変条件 | 厳密定義 |
| :--- | :--- | :--- |
| **INV-1** | **0-bit バックボーン凍結** | 元 LLM の全重みテンソルの SHA-256 が完全に不変。モデル本体へのモンキーパッチを行わず、フックと `Cache` API のみで介入する。 |
| **INV-2** | **0-bit 短文完全同一** | 追い出し未発生区間（ $`T \le W`$ ）では Recall・多重度マスク・補助経路を完全バイパスし、元モデルと `diff_bits == 0` で一致する。 |
| **INV-3** | **0-bit ゼロ先読み因果性** | チャンク内位置 $`t_0 + c`$ のロジットが未来トークン $`t_0 + c'`$ （ $`c' > c`$ ）の摂動に対して `diff_bits == 0` で完全不変。 |
| **INV-4** | **厳密 O(1) GPU VRAM** | 初期化後、 $`T = 4\text{K} \to 64\text{K} \to 1\text{M}+`$ にわたり永続 GPU バッファ増分が厳密 **`0 bytes`**。 |
| **INV-5** | **厳密 O(1) Host RAM & `0 B` ディスク** | 初期化時に全 Host 配列を固定確保し、増分 **`0 bytes`**・ディスク退避（SQLite 等）**`0 bytes`** を強制する。 |
| **INV-6** | **厳密 O(1) ステップ検索時間** | 走査上限を固定ブロック数 $`N_{\text{tot}} = 2{,}048`$ ・固定エピソード数 $`N_{\text{ep}} = 256`$ に制限し、検索遅延が $`T`$ に依存しない。 |
| **INV-7** | **チャンク不変性 & `0%` Revoked 漏洩** | `R → M → L` 昇格とエピソード分割はストリーミングチャンク幅 $`C \in \{1, 4, 16, 32\}`$ に対してビット一致。`Revoked (11)` 記憶は全経路で $`-\infty`$ 遮断（漏洩 `0%`）。 |

![0-Bit Frozen Backbone Lock (Animated)](docs/assets/anim_01_zero_bit_lock.svg)

---

## 2. 全体アーキテクチャ

Noesis-Halo は、**「近い記憶は生 KV、遠い記憶ほど位相整合しつつ粗粒化し、固有名詞・話者・方針・決定は 6+1 型付き固定辞書＋逐語保護枠へ、話題の流れと方向性はエピソード要約バンクへ分離し、境界コントローラで O(1) 再構成する」** 5 層（Tier-0 〜 Tier-3）構成をとります（全体フローは冒頭のアーキテクチャ図を参照）。

### 2 つの実行経路の統合
単一の `StrictO1PyramidConfig`（単一ロック設定 `W=1024, S=4, K=512`、棄権ゲート常時 ON）のまま、用途に応じて以下の 2 経路が自動で協調します。

1. **連続ストリーム経路（CSR: Causal-Staircase Recall）**: 言語モデリング・連続生成時に稼働。ゼロ先読み階段マスクと 2 段階 Quest 上界により、短期〜中期の PPL をほぼ無劣化（`< +0.1%` 級）に保ちます。
2. **境界再構成経路（Adaptive Per-Turn TBCR）**: ターン境界・質問境界で稼働。4 チャネル非対称 RRF（辞書・意味重心・Quest・エピソード Gist）と Dual Abstention Gate により、超長文から関連ブロックのみを O(1) 時間で GPU Recall 枠へ復帰させます。

---

## 3. 各層の詳細設計

### 3.1 Tier-0: GPU Working Desk（`StrictO1PyramidLayer`）
実装: [`tbcr_o1_controller.py`](o1_engram_retrofit/cache/tbcr_o1_controller.py)

- **固定レイアウト**: `[Sink(S=4) | Recall(K=512) | RecentRing(W=1024)]` を Global Attention 層（ $`L_g`$ 層）のみに適用します。ネイティブの SWA / Linear / SSM 層は既に O(1) のため無介入で透過します。
- **共有スクラッチマスクによるゼロ重み改変 $`+\log m_r`$ 注入**:
  - 初期化時に全層共有の固定 GPU バッファ 1 本（`[1, Hq_max, C_max, kv_max]`、約 `2〜3.6 MiB`、 $`L_g`$ に比例しない）を確保します。
  - Recall 枠に多重度 $`m_r > 1`$ （Tier-M / Tier-L プロトタイプ）が含まれる場合のみ、`forward_pre_hook` で共有マスクを差し替え、直後の `Cache.update()` で有効位置にのみ $`+\log m_r`$ を in-place 加算します。
  - `attention_mask` は Softcap 適用後・`softmax` 直前に加算されるため、Gemma-3 / Muse-Glimmer 等の Attention Softcap 付きモデルでも数学的に完全厳密です。

![Fixed GPU Desk & Hierarchical KV Pyramid (Animated)](docs/assets/anim_02_working_desk_pyramid.svg)

### 3.2 Tier-1: 階層曖昧化 KV ピラミッド（`HostPyramidKV`）
実装: [`pyramid_kv.py`](o1_engram_retrofit/cache/pyramid_kv.py)

全 Host 退避記憶を共通ブロック幅 $`P = 16`$ スロットの単一連続配列 `slot_id ∈ [0, N_tot - 1]` で管理します（標準プロファイル `O1-Std`: $`N_{\text{tot}} = 2{,}048`$ ブロック、`O1-Lite`: 半分の $`1{,}024`$ ブロック）。

| 層 | 固定ブロック数 | 圧縮率 | 1 ブロック構成（ $`P=16`$ スロット） | 論理被覆幅 | 置換ポリシー |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Tier-R**（直近生退避） | `256` | `1×` | 生 INT8 KV `16` スロット（全 $`m_s = 1`$ ） | `4,096` tok | FIFO リング（溢れを Tier-M ステージへ） |
| **Tier-M**（中距離曖昧化） | `512` | `4×` | 逐語アンカー `A_M=6` ( $`m=1`$ ) + 位相整合プロトタイプ `B_M=10` ( $`\sum m = 58`$ ) | `32,768` tok | FIFO リング（溢れを Tier-L ステージへ） |
| **Tier-L**（長期粗ブロック） | `1,024` | `16×` | 逐語アンカー `A_L=4` ( $`m=1`$ ) + 再統合プロトタイプ `B_L=12` ( $`\sum m = 252`$ ) | `262,144+` tok | 優先度置換（Salience × Access × 2-bit 状態） |
| **Tier-D**（辞書逐語保護） | `256` | `1×` | 識別子・訂正事実の逐語 INT8 KV `16`（全 $`m_s = 1`$ ） | 任意距離 ( $`T \to \infty`$ ) | 6+1 Soft Floor + Elastic 40 + 2-bit 状態置換 |

主な機構:
- **KIVI スタイル混合 INT8 量子化**: Key はブロック内チャネル外れ値に強い **per-channel INT8**（`_quantize_int8_per_channel`）、Value は **per-token 対称 INT8**（`_quantize_int8_sym`）で格納。
- **チャンクサイズ不変昇格**: 追い出しトークンがちょうど `16` 個揃うたびに Tier-R へ確定し、`4` R-ページで 1 M-ブロック、`4` M-ブロックで 1 L-マクロへ昇格するため、チャンクサイズ $`C`$ に依存せずビット一致します。
- **全層同期 Salience 選定**: 識別子一致・正規化 IDF・70% 深度隠れ状態ノルム・Key ノルムの加重和で全層共通の重要度 $`u_i`$ を計算し、逐語アンカー（`A_M=6`, `A_L=4`）を決定的に保護します。
- **Phase-Aligned FP32 RoPE Coarsening & 多重度保存**:
  背景サブグループ $`C_c`$ を代表位置 $`p_c = \lfloor \sum m_i p_i / m_c \rceil`$ へ厳密 FP32 相対回転 $`\tilde{k}_i = R(p_c - p_i) k_i`$ で位相整合した上で多重度加重平均し（NoPE 層は恒等）、Attention 時に $`+\log m_c`$ を加算して確率質量を保存します（常に $`\sum_{s=0}^{15} m_{b,s} \in \{16, 64, 256\}`$ ）。
- **統合固定索引**: 全ブロックの Quest 包絡線（`p_kmin / p_kmax` fp16）および孤立／双方向補間済み意味重心（`sem_iso / sem_ctx` fp16）を事前確保配列へ in-place 更新します。

![Phase-Aligned FP32 RoPE Coarsening (Animated)](docs/assets/anim_03_rope_phase.svg)

### 3.3 Tier-2: 純粋 RAM 完結・6+1 型付き有界識別子辞書（`BoundedIdentifierDict`）
実装: [`bounded_dict.py`](o1_engram_retrofit/cache/bounded_dict.py)

曖昧化（Tier-M / L）で薄れやすい方針・話者・コード・固有名詞・決定・時間アンカーを、補助 LLM なしで決定的に保持します。

- **2 分割 8-Way Set-Associative 固定ハッシュテーブル**: `2,048 sets × 8 ways = 16,384` キー × 最大 `8` 投稿（`disk_spill_enabled = False` をコード上で強制）。構造化識別子（Table A）と一般語（Table B）を分離し、大量のノイズ語による構造化キーの追い出しを防止します。
- **6+1 型付きクラス & Tier-D Soft Floor**: `DIRECTIVE / SPEAKER / CODE / ENTITY / DECISION / ANCHOR + general` の 6+1 クラスに固定最低保護枠（Soft Floor）＋共有 Elastic 40 枠を設け、特定クラスの大量流入（100 頁のエラーコード洪水等）でも他クラスの記憶が餓死しません。
- **世代番号整合（O(1) GC ゼロ無効化）**: ブロック $`b`$ が上書きされると `block_gen[b] += 1` されるだけで、辞書側の旧投稿は照合時の `post_gen != block_gen[b]` 判定により O(1) で無効化されます。
- **2-bit 信念状態 & Active Revision / Revocation**:
  - `00 Empty` / `01 Active` / `10 Superseded` / `11 Revoked`
  - 同一エンティティの明示的・暗黙的訂正（`updated / changed / revised / instead / 変更 / 修正 / 更新` 等）を検出すると旧 `Tier-D` ブロックへ自動で `Superseded` ペナルティを付与。
  - 明示的 `revoke`（`11`）は不可逆であり、全検索経路で $`-\infty`$ 遮断されます。

![Tier-D Verbatim Bypass & 6+1 Soft Floor (Animated)](docs/assets/anim_04_tier_d_bypass.svg)

### 3.4 Tier-2.5: コンパクト話題・方向性要約バンク（`EpisodeGistBank` + `NeuralTopicGistEncoder`）
実装: [`episode_gist.py`](o1_engram_retrofit/cache/episode_gist.py), [`gist_trainer.py`](o1_engram_retrofit/training/gist_trainer.py)

TBCR の固有名詞コアを保ったまま、「何の話題について話しており、どこへ向かったか」という中規模（メソスケール）の文脈概要を O(1) で保持する補助チャネル（Channel D）です。

- **`EpisodeGistBank`（固定 `N_ep = 256` エピソード）**:
  - 確定した 16 トークンページ単位でオンライン因果的に話題境界（コサイン類似度 `< 0.30`、構造ヘッダ、または最大 `12` ページ上限）を検出し、チャンク不変にエピソードを区切ります。
  - 各エピソードに重心 `ep_gist_vec`・冒頭 `ep_head_vec`・末尾 `ep_tail_vec`・**推移方向 `ep_dir_vec = normalize(tail - head)`** に加え、上位 `16` 語の機械的語幹スケッチと `4` 個の時間アンカー（年月）を固定配列で保持します。
- **`NeuralTopicGistEncoder`（オプション・既定 ON、約 `0.5M〜0.7M` パラメータ）**:
  - 既存の汎用埋め込みモデル（BGE / E5 / SBERT 等）と異なり、生テキストを外部エンコーダで再計算せず、**本体 LLM の 70% 深度隠れ状態**をそのまま流用します。
  - 構造: 背景平均除去 $`x = h - \mu_{\text{bg}}`$ → 閉形式の**スペクトル白色化射影** $`W_{\text{whiten}} \in \mathbb{R}^{256 \times D}`$ （All-but-the-Top + べき乗則により構文・位置の異方性ノイズを除去）→ **ゼロ初期化低ランク残差** $`B(\mathrm{SiLU}(A x))`$ （`rank = 64`、最悪でも解析的白色化と同等以上を構造保証）→ $`L_2`$ 単位球正規化。
  - **厳格な非汚染学習（Anti-Benchmaxing）**: 一般テキスト（WikiText-2 `train` / `validation`）のみを使用し、同一段落の前半↔後半対照学習で数秒（`2〜3 s`）で完結します。LongMemEval / LoCoMo 等の対話・QA ベンチマークデータは一切使用しません。
  - エンコーダ未装着時は自動的にパラメータゼロの機械的 + Salience 加重 Gist にフォールバックします。

### 3.5 Tier-3: 適応境界再構成コントローラ（`TBCRStrictO1Controller`）
実装: [`tbcr_o1_controller.py`](o1_engram_retrofit/cache/tbcr_o1_controller.py)

クエリ／ターン境界で、有効かつ非 `Revoked` なブロック集合（最大 `2,048` ブロック）に対し以下を O(1) 時間で実行します。

1. **4 チャネル非対称 RRF + Gram-Schmidt 直交残差拡張 + Per-Turn Continuity**:
   - **Channel A（Lexical）**: `BoundedIdentifierDict` の特異度加重 BM25 + Bigram（重み `1.1`）
   - **Channel B（Semantic + Gram-Schmidt）**: 双方向隣接補間済み意味重心 `SemCtx`（ $`\gamma_{\text{prev}} = 0.25,\; \gamma_{\text{next}} = 0.15`$ 、重み `1.4`）＋ 上位 2 アンカーへの直交射影残差 $`q_\perp`$ による最大 `10` 件の多ホップ・言い換えブリッジ抽出
   - **Channel C（Quest Attention 上界）**: 最終 Global 層の Quest 上界スコア（重み `0.8`）
   - **Channel D（Episode / Topic-Direction Gist）**: `EpisodeGistBank` による重心・末尾・推移方向＋語幹・日付一致スコア（重み `1.3`）
   - 指示語やフォローアップ質問では前ターンの EMA 文脈を引き継ぐ Per-Turn Continuity を適用。
2. **重複排除 & Adaptive Safe Soft-ID & 2-bit 信念フィルタ**:
   - 同一論理ページが複数層に存在する場合は常に細かい層（`Tier-D > Tier-R > Tier-M > Tier-L`）を採用し二重計上を防止。
   - 高特異度コード・複合識別子・話者制約を含むクエリに対して不一致候補へ Soft-ID ペナルティを適用し、`Superseded` ブロックを減衰、`Revoked` は完全除外。
3. **常時 ON Dual Abstention Gate（誤記憶混入防止）**:
   - **Relevance Floor**: 絶対証拠スコアが $`\tau_{\text{rel}} = 0.18`$ 未満かつ希少識別子一致ゼロなら棄権。
   - **反事実スワップマージン $`\Lambda_{\text{swap}}`$**: クエリ中の固有エンティティ・話者を候補内の別エンティティへ置換した反事実スコア $`S_{\text{alt}}^*`$ との差が閾値を下回る場合、別エンティティ記憶の誤帰属と判定して過去想起を棄権。
4. **Score-Variance 適応枠配分 + 時間分散 MMR**:
   - **Peaked**（単一針・固有事実: $`\Delta_5 \ge 0.18`$ かつトップ確信度 $`\ge 0.45`$ ）: `K_blk = 8`（`128` スロット）に絞り局所隣接 `±1` を補完。
   - **Flat-Hybrid**（多ホップ・要約・対話）: `K_blk = 24`（`384` スロット）を確保し、時間分散ペナルティ付き MMR（ $`\eta_{\text{time}} = 0.35`$ ）で複数時期から収集。
5. **Span-Aware Contiguous-Run FP32 RoPE Rephasing**:
   - 現在位置との距離が `rephase_recall_beyond`（既定 `16,384`、NoPE モデルは無効）を超える Recall スロット群に対し、連続ランの相対位置間隔を保ったまま FP32 厳密回転で作業窓直前へ再位相化します。

![Dual Abstention Gate & 2-Bit Revocation (Animated)](docs/assets/anim_05_abstention_gate.svg)

---

## 4. メモリ予算（T → ∞ 完全固定）

`O1-Std` プロファイル（ $`P = 16,\; N_{\text{tot}} = 2{,}048,\; V_{\text{dict}} = 16{,}384,\; N_{\text{ep}} = 256`$ ）における永続メモリ上限です。 $`T = 64\text{K} \to 1\text{M} \to 1\text{B}`$ へ伸長しても増分は **`0 B`** です（`O1-Lite` では Host ピラミッドが半分になります）。

| モデル | $`L_g / H_{kv} / D_h / D`$ | 固定 GPU VRAM（KV + 共有マスク） | 固定 Host RAM（`O1-Std` 実測/設計） | Full-KV O(T)（@1M 参考） |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | `28 / 2 / 128 / 1536` | `48.0 MiB` | `548.0 MiB` | ~28 GiB |
| **`Qwen2.5-3B-Instruct`** | `36 / 2 / 128 / 2048` | `61.9 MiB` | `704.2 MiB` | ~36 GiB |
| **`Qwen3.5-4B`** *(Hybrid)* | `8 / 4 / 256 / 2560` | `55.6 MiB` | `~605 MiB` | ~20 GiB |
| **`Muse-Glimmer-1.5-30B-INT4`** *(Hybrid NoPE)* | `13 / 2 / 128 / 6656` | `101.2 MiB` | `301.5 MiB` | ~13 GiB *(Global BF16)* |

> 計測条件および全実測内訳は [`docs/technical_report_ja.md`](docs/technical_report_ja.md) を参照してください（Host RAM には INT8 KV・fp16 スケール・Quest 索引・ステージングバッファ・意味重心・有界辞書・エピソード Gist バンクの全配列を含みます）。

![Strict Total-O(1) VRAM Across 4K to 1M Tokens (Animated)](docs/assets/anim_06_flat_o1_1m.svg)

---

## 5. スタンドアロン `<model>-noesis-halo` バンドル & SafeTensors 結合仕様

実装: [`bundle.py`](o1_engram_retrofit/bundle.py), [`episode_gist.py`](o1_engram_retrofit/cache/episode_gist.py)

任意の HF モデルを変換すると、元モデルの重みを 0-bit 維持したまま独立した `<model-name>-noesis-halo/` ディレクトリを生成します。`NeuralTopicGistEncoder` は名前空間 `noesis_halo_gist.*` およびヘッダ `__metadata__["noesis_halo_gist_config"]` として SafeTensors へ直接統合できます。

### 格納テンソル（`noesis_halo_gist.*`）
- `noesis_halo_gist.mu_bg` `[D]`
- `noesis_halo_gist.whiten_proj.weight` `[d_gist, D]`
- `noesis_halo_gist.res_a.weight` `[d_mid, D]`
- `noesis_halo_gist.res_b.weight` `[d_gist, d_mid]`
- `noesis_halo_gist.logit_scale` `[]`

### 3 つの SafeTensors 格納モード（`--gist-safetensors-mode`）
1. **`embedded`（既定）**:
   - 単一 `model.safetensors` モデル: 一時ファイル経由の原子的置換（`os.replace`）により `model.safetensors` へ直接結合（元 HF キャッシュのハードリンクを一切汚さず、結合後に既存全ベーステンソルの 0-bit SHA-256 を検証）。
   - Sharded モデル（30B 等）: 既存シャードを 1 バイトも触れず、`model.safetensors.index.json` の `weight_map` に `noesis_halo_gist.safetensors` シャードを登録。
   - ローカル重み無し（`--backbone-mode reference`）: 自動で `noesis_halo.safetensors` へフォールバック。
2. **`unified`**: 統合アダプタファイル `noesis_halo.safetensors` へ格納。
3. **`standalone`**: 専用ファイル `noesis_halo_gist.safetensors` へ格納。

### O(1) 自動ロード優先順位（`load_gist_from_bundle_dir`）
`safe_open` のヘッダインデックスを使い、巨大なベース重みを読み込まず対象 4〜5 テンソルのみを O(1) シーク読込します。
1. `model.safetensors.index.json`
2. 単一 `model.safetensors`
3. 統合 `noesis_halo.safetensors`
4. スタンドアロン `noesis_halo_gist.safetensors`

---

## 6. ネイティブ C++17 実装（`cpp/` & `llama.cpp-noesis` 連携）

Python 実装と数理・不変条件を完全同期した外部依存ゼロの C++17 コアを [`cpp/include/llama-noesis-halo.h`](cpp/include/llama-noesis-halo.h)・[`cpp/src/llama-noesis-halo.cpp`](cpp/src/llama-noesis-halo.cpp)・[`cpp/tests/test-noesis-halo.cpp`](cpp/tests/test-noesis-halo.cpp) に同梱しており、[`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis) にも統合されています（**既定で ON**：`--noesis-halo` 既定有効、`--no-noesis-halo` で無効化可。Python / PyTorch 推論だけで完結する場合は `llama.cpp-noesis` は不要です）。

- **実装コンポーネント**: `HostPyramidKV`（`R/M/L/XL (64×)/D` + Phase-Aligned FP64 Cody-Waite RoPE Coarsening + $`+\log m_r`$ マスク注入）、8-Way `BoundedIdentifierDict`、`EpisodeGistBank`、W-TinyLFU 優先度減衰（`P0/P1/P2/P3`）、GPU KV Epoch Rebase 論理↔物理座標変換、Adaptive Per-Turn TBCR 6 ステップルーター、不可逆 `llama_noesis_halo_revoke()`。
- **ゼロ依存 SafeTensors O(1) シークローダー**:
  - `llama_noesis_halo_load_gist_safetensors(ctx, path)` が `model.safetensors` / `model.safetensors.index.json` / `noesis_halo.safetensors` / `noesis_halo_gist.safetensors`（`F32` / `F16` / `BF16`、prefix 有無両対応）を外部ライブラリなしで直接シーク読込します。
  - 実機計測: `2,946.4 MiB` の実 `Qwen2.5-1.5B` `model.safetensors` から **`1.07 ms`** で読込完了、Python↔C++ 射影最大絶対誤差 **`3.28e-7`**（`Qwen2.5-3B`: `1.36 ms`, `3.13e-7`）。
  - `-O2 -Wall -Wextra -Werror` で警告ゼロ・**全 8/8 単体テスト PASS**（`500M` トークンまで Host 増分 `0 B`、FP64 RoPE `500M` & `2.5B` 往復誤差 `< 1e-4`、チャンク不変、ゼロ固有名詞エピソード想起、SafeTensors ローダー）。

```bash
# 単体 + 500M ホライズン不変条件テスト（8/8 PASS）
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -Icpp/include cpp/src/llama-noesis-halo.cpp cpp/tests/test-noesis-halo.cpp \
  -o test-noesis-halo && ./test-noesis-halo

# 実 31,250,000 ページ（5 億トークン・スキップ無し）全件ストレスベンチマーク
g++ -std=c++17 -O2 -Icpp/include \
  cpp/src/llama-noesis-halo.cpp cpp/tests/stress-noesis-halo-500m.cpp \
  -o stress-noesis-halo-500m && ./stress-noesis-halo-500m
```

---

## 7. クイックスタート & CLI

### インストール
```bash
git clone https://github.com/Altena-Works/Noesis-Halo.git
cd Noesis-Halo
pip install -e .
```
依存: `python>=3.10`, `torch>=2.5`, `transformers>=5.0`, `numpy>=1.24`, `safetensors>=0.4`

### CLI コマンド（`noesis-halo` / `o1-retrofit`）
実装: [`cli.py`](o1_engram_retrofit/cli.py), [`auto.py`](o1_engram_retrofit/auto.py)

```bash
# 1. モデル構造の自動検査（重み無改変・--config-only 可）
noesis-halo inspect --model Qwen/Qwen2.5-3B-Instruct --config-only

# 2. ワンショット変換（Strict Total-O(1) + WikiText-2 非汚染 NeuralTopicGistEncoder 学習 + SafeTensors 統合）
noesis-halo auto \
  --model Qwen/Qwen2.5-1.5B \
  --mode strict-o1 \
  --o1-profile O1-Std \
  --recall-slots 512 \
  --gist-safetensors-mode embedded

# 3. 既存の <model>-noesis-halo バンドルへ NeuralTopicGistEncoder を後付け統合
noesis-halo integrate-gist \
  --model-dir models/Qwen2.5-1.5B-noesis-halo \
  --gist-safetensors-mode embedded \
  --upgrade-strict-o1

# 4. O(1) GPU VRAM / 状態不変条件の監査
noesis-halo audit --model-dir models/Qwen2.5-1.5B-noesis-halo
```

スタンドアロン統合スクリプト（30B INT4 OOC 対応）、オプションのネイティブ高速化ビルド（C++17 / CUDA / Rust）、および単体テスト:
```bash
# オプション: ネイティブ C++17 コア・CUDA/CPU 融合カーネル・Rust ホットパスをビルド（PyTorch から自動利用）
python scripts/build_native.py
python scripts/test_native_backends.py

python scripts/test_tbcr_unit.py
python scripts/integrate_noesis_halo_gist.py --model Qwen/Qwen2.5-1.5B --gist-safetensors-mode embedded
```

### Python API からの利用
```python
from o1_engram_retrofit import load_noesis_halo_model

# SafeTensors から NeuralTopicGistEncoder を自動検出し StrictO1Runtime へ接続
model, tokenizer, profile, runtime = load_noesis_halo_model(
    "4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2",  # またはローカルの <model>-noesis-halo バンドル
    device="cuda:0",
)
# ストリーミング推論（O(1) GPU VRAM / O(1) Host RAM / 0 B Disk）
logits, _ = runtime.stream_forward(input_ids, chunk_size=32)
runtime.reset()
```

---

## 8. リポジトリ構成

```text
Noesis-Halo/
├── README.md                            # English README
├── README_ja.md                         # 日本語 README（本ファイル）
├── LICENSE                              # MIT + NO CLAUDE License (MITNC-1.0)
├── NOTICE                               # サードパーティモデル & エコシステム表記
├── pyproject.toml                       # Python パッケージ定義 (LicenseRef-MITNC-1.0)
├── o1_retrofit.py                       # CLI エントリポイントラッパー
├── cpp/
│   ├── CMakeLists.txt                   # 共有ライブラリ (`noesis_halo_core`) & C++ テストビルド
│   ├── include/llama-noesis-halo.h      # 外部依存ゼロ C++17 公開ヘッダ
│   ├── src/llama-noesis-halo.cpp        # C++17 Total-O(1) コア + SafeTensors O(1) シークローダー
│   ├── kernels/                         # PyTorch 向け CPU/CUDA 融合カーネル（Q4/INT8 逆量子化・SO(8)・Causal EMA）
│   └── tests/
│       ├── test-noesis-halo.cpp          # C++17 8 スイート不変条件・FP64 RoPE・500M ホライズンテスト
│       ├── stress-noesis-halo-500m.cpp   # 実 31,250,000 ページ（500M トークン）全件ストレスベンチマーク
│       └── bench-noesis-halo-latency.cpp # C++17 4K->1M レイテンシ計測ベンチマーク
├── rust/
│   └── noesis_halo_rust/                # Pure-std Rust cdylib（4-way Engram・FP64 Sparse KKT・1D Ward・BoundedDict）
├── docs/
│   ├── technical_report.md              # Technical report (full results & Q&A, EN)
│   ├── technical_report_ja.md           # 技術レポート（全検証詳細 & 二層 Q&A, JA）
│   ├── strict_o1_total_memory_spec.md   # Strict Total-O(1) 詳細設計仕様書
│   └── assets/                          # アーキテクチャ図・主要結果サマリー図・詳細検証図 (SVG + 2x PNG)
├── o1_engram_retrofit/
│   ├── cli.py                           # Unified CLI (`inspect`, `auto`, `integrate-gist`, `audit`)
│   ├── auto.py                          # ワンショット変換 (`auto_retrofit_strict_o1` / `auto_retrofit`)
│   ├── bundle.py                        # `<model>-noesis-halo` 入出力・SafeTensors 統合・`StrictO1Runtime`
│   ├── discovery.py                     # 任意 HF モデル構造の自動発見（SWA/NoPE/Softcap/GQA）
│   ├── profile.py / calibration.py / guards.py
│   ├── quantized_ooc.py / ooc_streaming.py  # 30B INT4 1層ずつ OOC ストリーミング & 70%層特徴抽出
│   ├── hybrid_ooc.py / runtime.py       # 0-bit BF16 Hybrid OOC ローダー & 統合ランタイム
│   ├── cache/
│   │   ├── pyramid_kv.py                # Tier-1 HostPyramidKV (R/M/L/D, Phase-Aligned RoPE, KIVI INT8)
│   │   ├── bounded_dict.py              # Tier-2 8-Way 6+1 Typed BoundedIdentifierDict + 2-bit 信念状態
│   │   ├── episode_gist.py              # Tier-2.5 EpisodeGistBank + NeuralTopicGistEncoder + SafeTensors API
│   │   ├── tbcr_o1_controller.py        # Tier-0/3 StrictO1PyramidLayer + TBCRStrictO1Controller
│   │   ├── thinking_guard.py            # Harmony Thinking-Model ターン内隔離 & ターン末パージ
│   │   ├── tiered_kv.py                 # 対照群: O(T) Host RAM 比較ベースライン
│   │   └── sink_window.py / masks.py / positions.py / streaming.py
│   ├── training/
│   │   ├── gist_trainer.py              # WikiText-2 一般テキスト NeuralTopicGistEncoder 学習器
│   │   └── trainer.py / losses.py / teacher_cache.py  # オプション Sidecar 学習器
│   ├── engram/
│   │   ├── online_evicted.py            # 厳密有界 Suffix Engram (`max_cands` キャップ付)
│   │   └── scoped_key.py / sparse_kkt.py / revision.py / storage.py / tokenizer_bridge.py
│   ├── sidecar/                         # オプション残差 Sidecar モジュール
│   └── evaluation/                      # PPL / Recall / VRAM 監査ユーティリティ
└── scripts/
    ├── test_tbcr_unit.py                # Strict Total-O(1) v2 コア単体テスト (15/15 PASS)
    ├── eval_500m_comparison.py          # 4K->500M Full-KV OOM・FP32 vs FP64 RoPE・C++17 500M 計測
    ├── eval_chat_lane_multisuite.py     # 対称 Chat Template マルチスイート評価
    ├── eval_ood_64k_recall_and_adv.py   # 64K OOD 想起・敵対的棄権評価
    ├── eval_v2_progressive_scaling.py   # 6+1 汎用辞書 0.5B→4B 6 モデル段階スケーリング評価
    ├── integrate_noesis_halo_gist.py    # 学習・SafeTensors 統合・ラウンドトリップ検証 CLI
    ├── train_and_eval_tbcr_gist.py      # 層分離マルチスイート評価（Dev / Holdout / LongMemEval-S / LoCoMo）
    ├── verify_gate5_strict_o1.py        # 1M 不変条件・PPL・長文想起検証ランナー
    ├── verify_gate5_dialogue_100mib.py  # 42.2K 連続 6 ターン対話 & 長文時系列 QA 監査
    ├── verify_gate5_3_muse_glimmer_30b.py # 30B INT4 実重み検証 & OOC Gist 統合
    ├── verify_llm_jp_42_8b_thinking_v2.py # 8B Thinking モデル (Harmony ThinkingGuard) 検証
    ├── plot_summary_overview_v2.py      # 主要結果 1 枚サマリー図生成 (EN)
    ├── build_readme_animated_svgs.py    # 6 場面の GitHub 対応技術 Animated SVG 生成
    ├── plot_architecture_v2.py          # 純粋アーキテクチャ図生成 (EN)
    ├── plot_muse_glimmer_30b_benchmark.py # 30B INT4 v2 ベンチマーク比較図生成 (EN)
    ├── plot_v2_vs_v1_baseline.py        # Baseline / v1 / v2 総合比較図生成 (EN)
    └── plot_v2_progressive_scaling.py   # 0.5B→4B 6 モデルスケーリング図生成 (EN)
```

---

## 9. 検証結果サマリー（通常 LLM / v1 / v2 比較）

以下はすべて単一の 16 GB GPU（RTX 5070 Ti）上で計測した、**Noesis-Halo v2**（単一ロック設定 `W=1024, S=4, K=512`・棄権ゲート常時 ON）と **通常 LLM（`Full-KV` O(T) / `Sliding Window K=0`）および v1** の直接比較結果です。

![Noesis-Halo Baseline / v1 / v2 Comprehensive Comparison](docs/assets/comparison_baseline_v1_v2.png)

![Noesis-Halo v2 0.5B-4B Progressive Scaling](docs/assets/v2_progressive_scaling_6plus1.png)

![Muse-Glimmer-1.5-30B-INT4 Standard vs. Noesis-Halo v2 Benchmark](docs/assets/benchmark_muse_glimmer_30b_comparison.png)

![Noesis-Halo v2 500M Horizon & FP64 RoPE Verification](docs/assets/summary_noesis_halo_v2_500m_performance.png)

> **選択的 O(1) 記憶に関する補足**: 500M トークンで GPU KV `61.9 MiB` / `101.2 MiB` 一定となるのは、**全 5 億トークンを均等に可逆圧縮しているためではありません**（1 tok あたり 1 B 未満での全件可逆保持は情報理論的に不可能です）。指示・識別子・最新改訂等の重要事実だけを `Tier-D` へ高精度 KV のまま逐語ピン留めし、雑談・一過性ノイズ（`P3`）や遠い背景は積極的に淘汰・階層粗視化（`Tier-M/L/XL`）する **選択的 O(1) 記憶アーキテクチャ** です。

### 確定済み検証結果（Noesis-Halo v2）

| 検証項目 | 判定 | 主な実測値（v2 vs v1 / Baseline） |
| :--- | :---: | :--- |
| **1M メモリ・数理不変条件** | **ALL PASS** | `4K → 1M` GPU/Host/Disk 増分 **`0 B`**、64K→1M RSS 差 **`+0.65 MiB`**、遅延比 `1M/64K = 1.040×` (`1M/512K = 1.111×`)、$`+\log m_r`$ Attention 誤差 `1.43e-6`（Softcap `1.55e-6`）、`C=1/16/32` ビット一致、RoPE 位相整合 `1.000 vs 0.845`、短文・ゼロ先読み・バックボーン `0-bit` 不変、Revoked 漏洩 `0%` |
| **WikiText-2 PPL & 強制 4× 圧縮耐性** | **3B PASS / 順序逆転解消** | `Qwen2.5-3B`（GPU `61.9M`/Host `704.2M`）: `T=2048` **`-0.081%`**, `T=4096` **`+0.045%`** (`v1 +0.050%`), 強制 4× 圧縮 **`+0.611%`** `< Naive +0.636%` << `Sliding Window +3.449%`（誤差 `-82.3%`）。`Qwen2.5-1.5B`（GPU `48.0M`/Host `548.0M`）: `T=2048` **`-0.013%`**, `T=4096` `+0.113%` (`late +0.053%`), 強制 4× 圧縮 **`+0.450%`** `< Naive +0.460%` << `Sliding Window +3.117%`（誤差 `-85.6%`・v1 の逆転を解消） |
| **64K 長文想起 & 敵対的棄権（`Qwen2.5-3B-Instruct`）** | **10/11 100%** | `Recall@512` **`100%`**, `自然文 64K 想起` **`100%`** (`Full-KV 40%`, `v1 80%`), `自然文暗黙リビジョン` **`100%`** (`Full-KV 0%`, `v1 50%`, 旧値漏洩 `0%`), **`自然文敵対棄権 100%`** (`Full-KV 100%`, `v1 0%`), `自然文敵対非漏洩 100%` (`Full-KV 75%`, `v1 25%`), `コード敵対棄権 100%` (`Full-KV 100%`), `コード 64K Gen 80%` (`Full-KV 60%`, `v1 60%`) — GPU KV `61.9 MiB`（`Full-KV 2,304 MiB` 比 `37.2×` 圧縮） |
| **0.5B→4B 6 モデル段階スケーリング（16K + 100 頁洪水）** | **47/48 (97.9%) > Full-KV** | `Qwen2.5-0.5B / Qwen3.5-0.8B / Qwen2.5-1.5B / LFM3-1.7B / Qwen2.5-3B-Instruct / Qwen3.5-4B`: **v2 `47/48 (97.9%)`**（5/6 モデルで `100%` 達成、敵対ゲート棄権 **`12/12 = 100%`**）に対し `Full-KV O(T)` は `39/48 (81.2%)`（敵対漏洩 `9/12`）、`Sliding Window` は正例 `16.7%` |
| **42.2K 連続 6 ターン対話 & 時系列 QA（`Qwen2.5-3B-Instruct`）** | **ALL PASS** | **42.2K 連続 6 ターン対話**: Full-KV `1,482.8 MiB` を GPU **`61.9 MiB`（`23.9×` 圧縮, `Δ=0 B`）** で **`6/6 PASS`**（`v1 5/6` から T1 過棄権解消）。**長文時系列 QA（`>100 MiB, n=16`）**: **`12.50%`**（`v1 6.25%` / `Sliding Window 6.25%` の **2×**, 誤棄権 `0`） |
| **長文対話 QA ベンチマーク（`Qwen2.5-3B-Instruct`）** | **全面改善** | **LongMemEval (Dev)**: `81.25%` Bidir / `78.12%` Strict（`> Full-KV 78.12% / 75.00%`）；**LongMemEval (Holdout)**: **`90.62%` (`29/32`)**（`v1 87.5%` から `+3.1 pp`, `Sliding Window 25.0%`）；**LongMemEval-S**: **`50.0%` (`F1 0.4268`)**（`> Full-KV 16.67% bidir / 0.0% strict, F1 0.2209`）；**LoCoMo**: **`18.0%`**（`v1 12.0%` から `+6.0 pp`, `F1 0.2476 > Full-KV 0.2256`）。全 LongMemEval 誤棄権 `0/64` |
| **`Muse-Glimmer-1.5-30B-INT4` v2 全検証** | **ALL PASS** | 全不変条件 PASS（`0-bit` 短文・ゼロ先読み・3 INT4 シャード SHA-256 一致、ピーク VRAM `12.53 GiB`、GPU/Host 増分 `0 B`）。WikiText-2 PPL: `T=2048` **`-0.011%`**（`Chunk=8`）/ **`+0.003%`**（`Chunk=4`）, `T=4096` **`+0.028%`**（`Top-1 98.71%`）, 強制 4× 圧縮 **`+0.483%`** vs `Sliding Window +2.332%`（誤差 `-79%`）。**64K 精密想起（Topic Gist ON, `8.21 MiB` 統合済）全項目 `14/14 PASS`**（`213.7 tok/s`, GPU `101.2M` / Host `301.5M`, `Δ=0 B`） |
| **CPU 単体テスト & C++17 一致** | **15/15 + 8/8 PASS** | `scripts/test_tbcr_unit.py` 全 15 スイート PASS（6+1 Soft Floor・反事実スワップ・非重複粗視化含む）。C++17 `test-noesis-halo` 8/8 PASS；SafeTensors 読込 `1.07 / 1.36 ms`、Py↔C++ 誤差 `3.28e-7 / 3.13e-7` |
| **500M 全件ホライズン & GPU KV Epoch Rebase（`llama.cpp-noesis`）** | **ALL PASS** | **500M 実ページ全件（`stress-noesis-halo-500m`）**: 連続 `31,250,000` 頁（実 `500,000,000` tok・スキップ無し）を `0.967 Mtok/s` で投入し **`Δ0 B` Host 増分**（OS RSS `13.09 MiB`）、W-TinyLFU 半減 `1,907` 回・`Tier-XL` `953.7` 周、**`18/18 PASS`**（`P0 4/4`・`P1 4/4`・`改訂 2/2`・`敵対棄権 6/6`・`破棄 2/2`）。**FP64 Cody-Waite RoPE**（CPU/CUDA）で FP32 位相崩壊（500M で `2/32` 衝突）を完全解消（`32/32` 一意）。**実機 30B `Q4_K` GPU KV Epoch Rebase**（RTX 4080）で 3 連続 Rebase（`delta=3248 → 6704 → 9856`）＋マルチターン再利用を **`Δ0 MiB` VRAM**（`15,274 MiB` 一定）で完走 |

### 残る既知の境界領域（Open Boundaries）
- **多セッション集計・時系列推論（LoCoMo `18.0%` vs `Full-KV 24.0%`, 長文時系列 QA `12.5%`）**: v1 から大きく改善し LoCoMo F1 (`0.2476`) では Full-KV (`0.2256`) を上回りましたが、複数セッションに跨がる厳密一致集計には依然余地があります。
- **`Qwen2.5-1.5B` `T=4096` PPL（`+0.113%`, `late +0.053%`）および `64K コード生成`（`80%`, `Recall@512 = 100%`）**: 検索段階は 100% 到達しており、3B モデルの長文生成耐性に起因する軽微なギャップのみが残っています。

---

## 10. 理論的限界と既知の制約

1. **情報理論的容量上限（鳩の巣原理）**: 厳密 Total-O(1) のため、1 ストリーム内に `N_D = 256` 件を大きく超える独立ランダム識別子が同時投入されると、優先度の低い旧識別子は `Tier-D` から淘汰されます（`Tier-L` 逐語アンカーが第二防衛線となり、想起不能時は Dual Abstention Gate が捏造を抑制します）。
2. **遠距離背景の細部文体曖昧化**: `Tier-M`（`4×`）および `Tier-L`（`16×`）の背景スロットは位相整合プロトタイプへ統合されるため、背景箇所の一字一句の再現性は生 KV より緩やかに低下します（Phase-Aligned RoPE + $`\log m_r`$ により大意と Attention 分母バランスを保存します）。
3. **`NeuralTopicGistEncoder` のバックボーン依存性**: 各バックボーン固有の 70% 深度隠れ空間に紐づくため、別モデルへ直接流用はできません（ただし一般テキスト WikiText-2 からの閉形式白色化＋軽量残差学習は数秒で完結します）。

---

## Citation

```bibtex
@software{altenaworks2026noesishalo,
  title   = {Noesis-Halo: Strict Total-O(1) KV-Cache and Hierarchical Memory Architecture for Frozen Pretrained LLMs},
  author  = {Altena Works},
  year    = {2026},
  url     = {https://github.com/Altena-Works/Noesis-Halo}
}
```

---

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** — `SPDX-License-Identifier: LicenseRef-MITNC-1.0` (source-available, not OSI Open Source).

- Copyright (c) 2026 Altena Works. Full verbatim terms in [`LICENSE`](LICENSE); third-party model and ecosystem notices in [`NOTICE`](NOTICE).
- Commercial use, modification, redistribution, and sublicensing are permitted free of charge for all non-Excluded parties; all rights (including text-and-data-mining rights under EU Directive 2019/790 Art. 4(3) and equivalent laws worldwide) are reserved against Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE).
- Retrofitted third-party pretrained checkpoints (such as [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2)) preserve all upstream backbone licenses intact.
