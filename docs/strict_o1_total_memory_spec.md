# Strict Total-O(1) Memory Architecture Specification (`Noesis-Halo v1 / Gate 5`)

**文書ID**: `SPEC-O1-TOTAL-V2`
**対象リポジトリ**: `Altena-Works/Noesis-Halo`
**ステータス**: 設計仕様書（実験用・厳密 Total-O(1) 担保版）
**作成日**: 2026-12-24

---

## 0. 要旨（Executive Summary）

現行の `-noesis-halo`（`TieredEvictedPageLayer` + `TieredEvictedKVController`）は、**GPU KV VRAM を厳密 O(1)（増分 0 B）** に固定したまま `T=2048/4096` で `< +0.05%` の近恒等 PPL と `64K〜1M` トークンでの 100% ゼロテンプレート想起を達成した。しかし、退避 KV スラブ（`_HostKVSlab`）、2 階層 Quest 索引、語彙転置索引、意味重心配列がすべて **Host CPU RAM 上で O(T) に線形増大** しており、検索計算量も $`T \to \infty`$ で O(T) となる制約が残っている。

本仕様書は、実験として **$`T \to \infty`$ における厳密な Total-O(1)（GPU VRAM 増分 0 B・Host RAM 増分 0 B・ディスク退避 0 B・1 ステップ検索計算量 O(1)）** を無例外で担保するため、以下の 3 つの設計思想を単一ランタイムへ統合する仕様を定義する。

1. **Noesis 階層曖昧化思想（`R / M / L` 固定ピラミッド）**: 過去になるほど KV を粗粒化・ブロック化する 3 層固定ピラミッド（`1× → 4× → 16×`）へ置換し、**Phase-Aligned RoPE Coarsening** と **多重度保存バイアス $`+\log m_c`$** により、元モデルの重みを 1 ビットも変えずにソフトマックス分母と文脈大意を保存する。
2. **有界識別子辞書＋2-bit 信念状態（`BoundedIdentifierDict` + `Tier-D`）**: 曖昧化で失われる固有名詞・数値・コード・訂正事実を、補助 LLM なしで決定的抽出し、**純粋 RAM 完結の固定容量辞書＋逐語アンカー KV 保護枠（`Tier-D`）** へ保存する。SQLite 等のディスク退避は本実験仕様では完全に無効化する。
3. **TBCR 境界再構成思想（`TBCRStrictO1Controller`）**: 進行中の作業窓は生 KV のまま無劣化維持し、境界起動の固定サイズ検索・双方向隣接補間・非対称 RRF + Gram-Schmidt 直交残差拡張・Safe Soft-ID ペナルティ・Peaked/Flat 適応枠配分・Dual Abstention Gate を導入し、**検索時間と誤記憶混入を同時に O(1) 制御**する。

---

## 1. 非交渉不変条件（Hard Invariants）

本仕様に基づくすべての実装・実験は、以下の 7 条件を **0 例外** で満たさなければならない。

| ID | 不変条件 | 厳密定義・検証基準 |
|:--- |:--- |:--- |
| **INV-1** | **0-bit バックボーン凍結** | 元 LLM の全重みテンソル（Attention / FFN / Norm / Embedding / LM Head）の SHA-256 が完全に不変。モデルコードの改変・モンキーパッチを行わず、読み取り専用フックと `Cache` インターフェースのみで動作する。 |
| **INV-2** | **0-bit 短文完全同一** | $`T \le W`$ （追い出し未発生区間）では Recall 枠・多重度マスク・Sidecar・Engram を完全バイパス（`attn_mask = None`, `R_len = 0`）し、ネイティブ推論と `diff_bits == 0` で一致する。 |
| **INV-3** | **0-bit ゼロ先読み因果性** | 任意のチャンク位置 $`t_0 + c`$ のロジットが、未来トークン $`t_0 + c'`$ ( $`c' > c`$ ) の摂動に対して `diff_bits == 0` で完全不変であること。 |
| **INV-4** | **厳密 O(1) GPU VRAM** | 初期化完了後、 $`T = 4\text{K} \to 64\text{K} \to 256\text{K} \to 1\text{M}`$ における全永続 GPU バッファ増分が **厳密 `0 bytes`**。 |
| **INV-5** | **厳密 O(1) Host RAM & 0 B ディスク** | 初期化完了後、全 Host テンソル・辞書・索引の確保バイト増分が **厳密 `0 bytes`**（Python `dict`/`list` の動的伸長を禁止、SQLite 等の外部ストレージ退避は `0 bytes`）。プロセス RSS も飽和点以降 $`T=1\text{M}`$ まで平坦であること。 |
| **INV-6** | **厳密 O(1) ステップ検索時間** | 1 回の境界ルーティングおよび 1 ステップ生成あたりの CPU 検索 FLOPs / 走査ブロック数が $`N_{\text{tot}}`$ 上限で固定され、 $`T = 64\text{K} \to 256\text{K} \to 1\text{M}`$ で線形増加しないこと。 |
| **INV-7** | **チャンクサイズ不変性 & 0% Revoked 漏洩** | `R → M → L` の昇格・曖昧化結果はストリーミングチャンクサイズ $`C`$ に依存しない（Carbon MAJOR-5 準拠）。`Revoked (11)` 状態の事実は全検索経路で $`-\infty`$ 遮断され、直接漏洩率 `0.0%` を保証する。 |

---

## 2. 現行実装の O(T) 箇所の完全棚卸しと置換方針

現行コードベース（[tiered_kv.py](../o1_engram_retrofit/cache/tiered_kv.py), [online_evicted.py](../o1_engram_retrofit/engram/online_evicted.py)）に存在する **O(T) 増大箇所は計 5 箇所** あり、本仕様ですべて固定容量構造へ置換する。

| # | 現行ファイル・箇所 | 現行の O(T) 原因 | 本仕様での厳密 O(1) 置換先 |
|:---: |:--- |:--- |:--- |
| 1 | `tiered_kv.py`: `_HostKVSlab` (`L43-187`) | `4096` tok ブロックを無制限に `append` | **`HostPyramidKV`**（固定 `N_R + N_M + N_L + N_D` ブロック事前確保・上書きリング／優先度置換） |
| 2 | `tiered_kv.py`: `_p_kmin/max`, `_m_kmin/max` (`L301-365`) | ページ数 $`T/16`$ に応じて倍々再確保 | **`HostPyramidKV` 統合固定 Quest 配列**（`[Hkv, N_tot, Dh]` fp16 事前確保、in-place 更新） |
| 3 | `tiered_kv.py`: `_tok_history`, `_inverted`, `_page_doc_freq` (`L875-880`) | 全トークン列と全転置投稿リストを無制限保持 | **固定リング `_tok_ring[W+P+64]` ＋ `BoundedIdentifierDict`**（固定 `V_dict` 語 × `M_post` 投稿の固定長配列テーブル） |
| 4 | `tiered_kv.py`: `_sem_centroids`, `_sem_mat` (`L882-889`) | `16` tok ごとにベクトルを `list.append` し毎回 `torch.stack` | **固定配列 `_sem_iso[N_tot, D]` / `_sem_ctx[N_tot, D]`**（fp16 事前確保、in-place 更新） |
| 5 | `online_evicted.py`: `suffix_tables[n][key]` (`L150-154`) | 親 `OrderedDict` は有界だが、各キー内の次トークン `dict[int, float]` が語彙サイズ $`V`$ まで無上限に成長し得る | 各キーの次トークン候補数を **`<= max_cands`（固定 8 件、最小カウント置換）** に厳密キャップ |

> **注**: `ScopedByteTokenKKT` の SQLite 永続化経路（[storage.py](../o1_engram_retrofit/engram/storage.py)）は本実験モードでは使用しない（`disk_spill_enabled = False` をハード強制）。

---

## 3. 全体アーキテクチャ

```text
                       Input Token Stream (T -> infinity)
                                       │
              ┌────────────────────────┴────────────────────────┐
              ▼                                                 ▼
   Frozen Backbone (0-bit unchanged)                Sliding Token Ring [W+P+64]
   ├─ Native SWA / Linear / SSM: native O(1)        (O(1) deterministic text/ID)
   └─ Full Attention (L_g layers):                              │
        │                                                       │
        │  [Tier-0: GPU Working Desk — Strict O(1) VRAM]        │
        │  [ Sink(S) | Recall(K_slots) | RecentRing(W) ]        │
        │     ▲           ▲                   │                 │
        │     │     +log(m_r) mask            │ Evict P=16 page │
        │     │     (pre-hook scratch)        ▼                 ▼
        │     │            ┌──────────────────────────────────────────────┐
        │     │            │    [Tier-1: HostPyramidKV — Strict O(1)]     │
        │     │            │  Tier-R (Raw 1x)  : N_R=256  x 16 = 4K tok   │
        │     │            │    │ (4 pages -> 1 M-block, chunk-invariant) │
        │     │            │  Tier-M (4x Blur) : N_M=512  x 16 (6A+10P)   │
        │     │            │    │ (4 M-blks -> 1 L-macro, chunk-invariant)│
        │     │            │  Tier-L (16x Blur): N_L=1024 x 16 (4A+12P)   │
        │     │            │    └─ Salience x Access x 2-bit Eviction     │
        │     │            │  + Fixed Quest [Hkv, N_tot, Dh]              │
        │     │            │  + Fixed SemIso/SemCtx [N_tot, D]            │
        │     │            └───────────────────────┬──────────────────────┘
        │     │                                    │ High-specificity ID / Fact
        │     │                                    ▼
        │     │            ┌──────────────────────────────────────────────┐
        │     │            │ [Tier-2: BoundedIdentifierDict + Tier-D KV]  │
        │     │            │  - Fixed Hash Table: V_dict=16,384 x 8 posts │
        │     │            │  - 2-bit Belief: Active / Superseded / Revok │
        │     │            │  - Tier-D Verbatim KV: N_D=256 x 16 = 4K slt │
        │     │            │  - ZERO Disk / ZERO SQLite / ZERO Unbounded  │
        │     │            └───────────────────────┬──────────────────────┘
        │     │                                    │
        │     └──────────────[Tier-3: TBCRStrictO1Controller]◄────────────┘
        │                    (Boundary-triggered O(1) scan over N_tot=2048)
        │                    1. Bidirectional SemCtx (gamma_p=0.25, n=0.15)
        │                    2. Asymmetric RRF + Gram-Schmidt Residual
        │                    3. Safe Soft-ID + 2-bit Belief Filter
        │                    4. Peaked/Flat Adaptive K_slots + Time MMR
        │                    5. Dual Conformal Abstention Gate
        ▼
   Frozen Final Norm -> LM Head -> (Optional Gated Sidecar / Bounded Suffix Engram)
```

---

## 4. 詳細仕様：Tier-1 階層曖昧化 KV ピラミッド（`HostPyramidKV`）

### 4.1 統一ブロック抽象（Unified Slot-Block Layout）

すべての Host 退避層（`Tier-R`, `Tier-M`, `Tier-L`, `Tier-D`）は、**共通ブロック幅 $`P = 16`$ スロット** を持つ単一の連続固定バッファ `slot_id ∈ [0, N_tot - 1]` として管理する。

| 層 | スロット ID 範囲 | 固定ブロック数 | 圧縮率 | 1 ブロック構成（ $`P=16`$ スロット） | 論理被覆幅（満杯前） | 置換ポリシー |
|:--- |:--- |:---: |:---: |:--- |:---: |:--- |
| **Tier-R** *(直近生退避)* | `[0, N_R)` | `256` | `1×` | 生 INT8 トークン `16`（全 $`m_s=1`$ ） | `4,096` tok | FIFO リング（溢れを Tier-M ステージへ） |
| **Tier-M** *(中距離曖昧化)* | `[N_R, N_R+N_M)` | `512` | `4×` | 逐語アンカー `A_M=6` ( $`m=1`$ ) + 位相整合プロトタイプ `B_M=10` ( $`\sum m = 58`$ ) | `32,768` tok | FIFO リング（溢れを Tier-L ステージへ） |
| **Tier-L** *(長期粗ブロック)* | `[N_R+N_M, N_R+N_M+N_L)` | `1,024` | `16×` | 逐語アンカー `A_L=4` ( $`m=1`$ ) + 再統合プロトタイプ `B_L=12` ( $`\sum m = 252`$ ) | `262,144` tok | **優先度置換**（最低優先ブロックのみ上書き） |
| **Tier-D** *(辞書逐語保護)* | `[N_R+N_M+N_L, N_tot)` | `256` | `1×` | 識別子・訂正事実の逐語 INT8 KV `16`（全 $`m_s=1`$ ） | 任意距離 ( $`T \to \infty`$ ) | **2-bit 状態 + Salience/IDF 置換** |

- **総ブロック数**: $`N_{\text{tot}} = 256 + 512 + 1,024 + 256 = 2,048`$ ブロック（全 Global 層あたり固定 `32,768` スロット）。
- **多重度保存不変条件**:
  任意の有効ブロック $`b`$ のスロット多重度 $`m_{b,s} \in \mathbb{Z}_{\ge 1}`$ は、常にそのブロックが表現する元トークン総数 $`M_{\text{tier}}`$ と一致する：

  ```math
  \sum_{s=0}^{P-1} m_{b,s} = M_{\text{tier}} \in \{16\ (\text{R, D}),\; 64\ (\text{M}),\; 256\ (\text{L})\}
  ```

### 4.2 全層同期・決定的アンカー選定（Synchronized Salience）

各 Global 層がバラバラのトークンを逐語アンカーに選ぶと、層間で位置座標と多重度マスクが非同期になり、ルーティングとマスク構築が複雑化する。そこで、追い出しページ $`p`$ （`16` トークン）が確定した時点で、**全層共通のトークン重要度スコア $`u_i`$** を 1 回だけ計算する：

```math
u_i = w_{\text{id}} \cdot \mathbb{I}_{\text{id}}(x_i) + w_{\text{idf}} \cdot \widehat{\mathrm{idf}}(x_i) + w_{\text{surp}} \cdot \frac{\|\tilde{h}_i^{(0.7)}\|_2}{\bar{r}_h + \epsilon} + w_{\text{knorm}} \cdot \frac{1}{L_g H_{kv}} \sum_{\ell, h} \frac{\|k_{\ell,h,i}\|_2}{\bar{r}_{k,\ell,h} + \epsilon}
```

- $`\mathbb{I}_{\text{id}}(x_i) \in \{0, 1\}`$: TBCR 決定的識別子抽出に属するトークン（大文字固有語・英数コード・ハイフンコード・カタカナ・数値列）。
- $`\widehat{\mathrm{idf}}(x_i) \in [0, 1]`$: `BoundedIdentifierDict` の固定語彙カウンタから算出した正規化希少度（初回・低頻度トークンほど 1 に近い）。
- $`\tilde{h}_i^{(0.7)}`$: 70% 深度デコーダ層の因果中心化隠れ状態（既存 `_sem_hk` からゼロ追加計算で取得）。
- デフォルト重み: $`(w_{\text{id}}, w_{\text{idf}}, w_{\text{surp}}, w_{\text{knorm}}) = (2.0, 1.0, 0.5, 0.25)`$ 。同点時は早い絶対位置を優先する完全決定的タイブレーク。

### 4.3 チャンクサイズ不変の階層昇格（`R → M → L`）

[HierarchicalMLIBank](../o1_engram_retrofit/sidecar/hierarchical_bank.py) と同一の **Carbon MAJOR-5 契約** を採用する：

1. **ページ確定**: 追い出し済みトークンが $`P=16`$ 個揃うたびに 1 ページを確定し、Tier-R のリング位置 `r_ptr` へ書き込む。
2. **Tier-R → Tier-M 昇格**:
   - `r_ptr` 上書きによって Tier-R から押し出される旧ページ（ちょうど $`N_R`$ ページ前の生ページ）を、事前確保済みの固定ステージングバッファ `stage_m[4]` へ格納する。
   - `stage_m` にちょうど `4` ページ（論理連続 `64` トークン）が揃った時点で 1 個の Tier-M ブロックへ圧縮し、`m_ptr` へ書き込む。
3. **Tier-M → Tier-L 昇格**:
   - `m_ptr` 上書きによって Tier-M から押し出される旧 M-ブロックを、事前確保済みの固定ステージングバッファ `stage_l[4]` へ格納する。
   - `stage_l` にちょうど `4` M-ブロック（論理連続 `256` トークン）が揃った時点で 1 個の Tier-L マクロへ再圧縮し、Tier-L へコミットする。
4. **チャンク不変性**: どの昇格も `16 tok` / `4 R-pages` / `4 M-blocks` の固定論理境界のみで発火するため、入力チャンクサイズ $`C \in \{1, 4, 8, 32, 128\}`$ に対してピラミッド内部状態が **ビット単位で完全一致** する。

### 4.4 Phase-Aligned RoPE Coarsening（位相整合 KV 曖昧化）

4 ページ（`64` トークン、または 4 M-ブロック = `64` スロット）を 1 ブロック（ $`P=16`$ スロット：`A` 逐語アンカー＋`B` 背景プロトタイプ）へ圧縮するアルゴリズムを以下に定める。

1. **逐語アンカー抽出（`A` スロット）**:
   - 入力 `64` スロットのうち、**$`m_i = 1`$ （まだ統合されていない生トークン）** から重要度 $`u_i`$ 上位 $`A`$ 個（Tier-M: `A_M=6`, Tier-L: `A_L=4`）を抽出し、**元の INT8 KV・元の絶対位置 $`p_i`$ ・多重度 $`m=1`$ を無改変のまま保持**する。
2. **背景スロットのグループ化（`B` 連続サブスパン）**:
   - 残りの背景スロット（Tier-M: `58` 個、Tier-L: `60` 個）を時系列順に保ったまま、累積多重度 $`\sum m_i`$ がほぼ均等になるよう **$`B`$ 個の連続サブグループ**$`C_1, \dots, C_B`$ （Tier-M: `B_M=10`, Tier-L: `B_L=12`）に分割する。
   - *連続サブグループを採用する理由*: (a) 計算量が厳密 $`O(P)`$ で軽量かつ決定的、(b) 局所的なフレーズ連続性と時間順序を壊さない、(c) グループ内の位置幅 $`|p_i - p_c|`$ が最小化される。
3. **FP32 位相整合・多重度加重統合**:
   - 各サブグループ $`C_c`$ について、代表位置 $`p_c`$ と新多重度 $`m_c`$ を計算する：

     ```math
     m_c = \sum_{i \in C_c} m_i, \qquad p_c = \left\lfloor \frac{\sum_{i \in C_c} m_i p_i}{m_c} \right\rceil
     ```

   - RoPE を持つ Global 層（`inv_freq is not None`）では、各メンバーキー $`k_i`$ （FP32 逆量子化済み）を既存の厳密 FP32 回転 `rephase_keys_fp32` により共通位相 $`p_c`$ へ回転する：

     ```math
     \tilde{k}_i = R(p_c - p_i)\, k_i = R(p_c)\, k_i^{\text{pre}}
     ```

     （NoPE 層、例：Muse-Glimmer Global 13 層では $`R(\cdot) = I`$ として $`\tilde{k}_i = k_i`$ 。）
   - 多重度加重平均によりプロトタイプ $`(\bar{k}_c, \bar{v}_c)`$ を生成し、対称 per-token INT8 量子化して保存する：

     ```math
     \bar{k}_c = \frac{1}{m_c}\sum_{i \in C_c} m_i \tilde{k}_i, \qquad \bar{v}_c = \frac{1}{m_c}\sum_{i \in C_c} m_i v_i
     ```

   - スロット重要度は $`u_c = \max_{i \in C_c} u_i`$ （背景の代表最大値）を継承し、ブロック内 `16` スロットは代表位置 $`p_s`$ の昇順に整列して格納する。
4. **Quest 包絡線の同時更新（in-place）**:
   - ブロック $`b`$ の格納直後に、全ヘッド $`h`$ について `p_kmin[h, b] = min_s k[h, b, s]`, `p_kmax[h, b] = max_s k[h, b, s]` を固定バッファへ上書きする。
   - ブロックの意味重心 `sem_iso[b]` も、構成ページの正規化平均として固定配列へ上書きする。

### 4.5 多重度保存バイアス +log(m_r) とゼロ改変マスク注入契約

背景 $`m_r`$ トークンを 1 スロット $`(\bar{k}_r, \bar{v}_r)`$ へ統合したとき、元の Attention 分布における該当クラスタの確率質量を保存するため、スロット $`r`$ の Attention ロジットへ **$`\log m_r`$** を加算する：

```math
\alpha_r = \frac{m_r \exp\!\left(s(q, \bar{k}_r)\right)}{\sum_{j} m_j \exp\!\left(s(q, \bar{k}_j)\right)} = \mathrm{softmax}_r\!\Big(s(q, \bar{k}_r) + \log m_r\Big)
```

ここで $`s(q, k)`$ はモデルの生スコア関数（Gemma-3 / Muse-Glimmer の `softcap * tanh(q·k / (sqrt(d) * softcap))` を含む）。**`attention_mask` はソフトキャップ適用後・`softmax` 直前に加算される**ため、 $`+\log m_r`$ を 4D 加算マスクへ載せる方式は **ソフトキャップ付きモデルでも数学的に完全厳密** である。

#### ゼロ重み改変・固定 VRAM 注入プロトコル（Pre-Hook 共有スクラッチマスク）
- **課題**: HF `transformers` では `attn.forward` 内で `q_proj` → `past_key_values.update()` → `sdpa(q, k, v, attn_mask)` の順に実行されるため、モデル呼び出し前に渡した `attention_mask` には各層・各ヘッドが選んだスロットの $`\log m_r`$ がまだ入っていない。
- **解決（Strict O(1) 共有スクラッチバッファ）**:
  1. ランタイム初期化時に、全層で共有する **1 個の固定 GPU テンソル** `_shared_attn_mask`（形状 `[1, Hq_max, C_max, kv_max]`、例：`32 × 32 × 1,800 × 2 B ≈ 3.5 MiB`、**全層共有のため $`L_g`$ に比例せず厳密 O(1)**）を事前確保する。
  2. 短文（ $`t_0 = 0, C \le W`$ ）または全 Recall スロットが $`m_r = 1`$ （Tier-R / Tier-D のみ）の場合は、**一切介入せず元の `[1, 1, C, kv_len]` マスクをそのまま透過**する（既存 CSR と 0-bit 同一）。
  3. Recall に 1 個でも $`m_r > 1`$ （Tier-M / Tier-L プロトタイプ）が含まれる場合のみ、`attn` の `forward_pre_hook` が `_shared_attn_mask[:,:Hq,:C,:kv_len]` ビューへ基本因果マスク（CSR 階段 $`-\infty`$ を含む）をコピーして `kwargs["attention_mask"]` に差し替え、直後の `lyr.update()` 内で各ヘッド $`h`$ の Recall 領域 `[n_sink: n_sink + R_len]` に対し **有効位置（`> neg_inf / 2`）のみ in-place で `+= log(m_{h,r})`** を加算する（GQA グループ $`G = H_q / H_{kv}`$ へブロードキャスト）。
  4. **Gate 5-0 単体検証義務**: 「プロトタイプを物理的に $`m_r`$ 回複製して SDPA した場合」と「1 スロット＋マスク $`+\log m_r`$ で SDPA した場合」の出力差が FP32 で `<= 1e-5` であることを自動テストで保証する。

### 4.6 Tier-L 満杯時の優先度置換規則

Tier-L が上限 $`N_L = 1,024`$ ブロックに達した後は、新規マクロの優先度 $`P_{\text{new}}`$ と既存最小優先度 $`P_{\min}`$ を比較し、 $`P_{\text{new}} > P_{\min}`$ のときのみ上書きする（同点時は古い方を置換）：

```math
P(b) = \mathbb{I}[\text{state}(b) = \text{Active}] \cdot \Big( \bar{u}_b + 0.5 \log(1 + \text{hits}_b) \Big) - 10^6 \cdot \mathbb{I}[\text{state}(b) = \text{Revoked}] - 2.0 \cdot \mathbb{I}[\text{state}(b) = \text{Superseded}]
```

- `Revoked` ブロックは即座に最優先回収対象となり、`Superseded` ブロックは Active より先に自然淘汰される。

---

## 5. 詳細仕様：Tier-2 純粋 RAM 完結・有界識別子辞書 & `Tier-D`（`BoundedIdentifierDict`）

### 5.1 厳密 O(1) データ構造（動的メモリ伸長ゼロ）

実験として O(1) を厳密に担保するため、Python 標準の無制限 `dict` / `list` 追記および SQLite ディスク溢れを **全面禁止** し、以下の固定サイズ配列構造を初期化時に一括確保する。

| 構造体 | 固定容量 | 型・レイアウト | 役割 |
|:--- |:---: |:--- |:--- |
| `_tok_ring` | `W + P + 64` | `int32[L_ring]` | 直近窓＋追い出し境界のトークン履歴リング |
| `key_hash` | `V_dict = 16,384` | `uint64[V_dict]` | 識別子（正規化文字列または希少トークン ID）の 64-bit FNV/SipHash キー（オープンアドレス／固定スロット LRU） |
| `key_df` | `V_dict = 16,384` | `uint32[V_dict]` | 観測総ブロック頻度（IDF 計算用、飽和上限 `2^31-1`） |
| `key_prio` | `V_dict = 16,384` | `float32[V_dict]` | 置換優先度（希少度 × 最新参照時刻） |
| `post_blk` | `V_dict × M_post` (`M_post=8`) | `int32[V_dict, 8]` | 紐づく `HostPyramidKV` ブロック ID（`-1`＝空） |
| `post_gen` | `V_dict × M_post` | `uint32[V_dict, 8]` | ブロック世代番号（上書きによる stale 参照を O(1) 検出・無効化！） |
| `post_tf` | `V_dict × M_post` | `uint8[V_dict, 8]` | ブロック内出現回数 |
| `post_state` | `V_dict × M_post` | `uint8[V_dict, 8]` | 2-bit 信念状態（`00=Empty, 01=Active, 10=Superseded, 11=Revoked`） |
| `tier_d_toks` | `N_D = 256 × 16` | `int32[256, 16]` | `Tier-D` 保護ブロックの逐語トークン列（Bigram 検証・識別子照合用） |
| `tier_d_fact_hash` | `N_D = 256` | `uint64[256]` | `(scope, entity, attribute)` ハッシュ（Active Revision / Revoke 対象特定用） |
| `block_gen` | `N_tot = 2,048` | `uint32[N_tot]` | 各ブロックの単調増加世代カウンタ（上書きのたびに `+1`） |

> **世代番号（`block_gen` vs `post_gen`）による厳密整合性**: Tier-R/M/L/D のブロック $`b`$ が上書きされたとき、`block_gen[b] += 1` するだけで、辞書内の旧投稿は参照時に `post_gen != block_gen[b]` で O(1) に自動無効化される（全辞書走査によるガベージコレクションが不要＝計算量 O(1)）。

### 5.2 補助 LLM ゼロの識別子抽出と `Tier-D` 自動ピン留め

ページ確定時（`16` トークン単位）に、以下を決定的に実行する：

1. **識別子抽出（TBCR ルール移植）**:
   - トークナイザが利用可能な場合、当該ページ（＋前後 2 トークン境界重複）をデコードし、`tbcr_core.py` の `extract_identifiers` と同一規則（文頭以外の大文字語、数字含有コード、ハイフン大文字コード、2 文字以上カタカナ）で識別子トークン群を抽出する。
   - トークナイザ非接続環境（生 token ID 評価）では、直近リング外の低頻度トークン ID（`df <= 3` または大 ID 帯）を識別子キーとして自動フォールバックする。
2. **辞書登録と有界置換**:
   - 抽出された識別子キーとページ内希少トークン（最大 `8` 語／ページ）を固定テーブルへ登録。
   - `V_dict` 満杯時は、固定サイズ・クロック／ミニバッチサンプル（例：`16` スロット走査）により最小 `key_prio` のエントリを O(1) で置換する（全表走査なし）。
   - 1 キーの投稿枠 `M_post = 8` 満杯時は、`Revoked` → `stale (gen不一致)` → `Superseded` → 最古の `Active` の順で O(1) 上書きする。
3. **`Tier-D` 逐語 KV 保護枠への自動ピン留め**:
   - ページ内の最大識別子スコア $`\max_{i \in p} u_i`$ が閾値 $`\tau_{\text{pin}}`$ （例：`>= 2.5`、すなわち TBCR 識別子ヒット＋高希少度、または明示的な Fact/Revision 登録）を超えた場合、そのページの生 INT8 KV を **Tier-R だけでなく `Tier-D` にもコピーしてピン留め**する。
   - `Tier-D`（`256` ブロック = `4,096` 逐語 KV スロット）満杯時は、`Revoked` → `Superseded` → 最低 `(id_specificity + 0.5*log(1+hits))` の順に置換する。
   - これにより、背景文書が `1M` トークン以上流れて Tier-R/M/L を何周しても、**最大 `256` 件の高特異度事実・針・コードの完全生 KV が無劣化（ $`m=1`$ ）で保護**される。

### 5.3 2-bit 信念状態と Active Revision / Revocation 契約

- **状態遷移**:
  - `00 (Empty)` → `01 (Active)`: 新規登録
  - `01 (Active)` → `10 (Superseded)`: 同一 `fact_hash`（同一エンティティ・属性）の更新検出、または明示的 `supersede_fact()` 呼び出し時
  - `*` → `11 (Revoked)`: 明示的 `revoke_fact()` 呼び出し時（不可逆、検索スコア $`-\infty`$ 、即時漏洩 0%）
- **自動 Active Revision 検出（ゼロテンプレート会話向け）**:
  - 新規ピン留めページの識別子集合が既存の `Active` な `Tier-D` ブロックと主要エンティティキーを共有し、かつ訂正マーカー（英語：`updated / changed / revised / now / actually / instead / no longer`、日本語：`変更 / 修正 / 更新 / 訂正 / 廃止 / ではなく`）を近傍に含む場合、旧 `Tier-D` ブロックに自動的に `Superseded` フラグ（または減衰ペナルティ）を付与する。

### 5.4 `OnlineEvictedEngramState` の厳密有界化修正

[online_evicted.py](../o1_engram_retrofit/engram/online_evicted.py#L140-L155) の `_insert_suffix_evicted()` において、各 `suffix_tables[n][key]` の値である `dict[int, float]` が最大 `max_cands`（既定 `8`）件を超えないよう、上限到達時は最小カウントのキーを置換する制約を追加し、Suffix Engram 側の Host RAM も厳密な定数上限で閉じる。

---

## 6. 詳細仕様：Tier-3 TBCR 境界再構成コントローラ（`TBCRStrictO1Controller`）

### 6.1 2 つの実行経路の厳密分離と統合

本コントローラは、用途の異なる 2 つの動作モードを単一の `HostPyramidKV` 上でシームレスに統合する。

1. **連続ストリーム近恒等モード（CSR 経路 — PPL 維持）**:
   - 連続テキスト生成・WikiText-2 のような言語モデルストリームでは、既存の **Strictly Causal Zero-Lookahead Causal-Staircase Recall (CSR)** をそのまま `HostPyramidKV` 上で実行する。
   - **重要**: `Tier-R`（`4,096` 生トークン）は `T=2048/4096` の追い出し全区間を無圧縮でカバーするため、**近距離〜中距離（`T <= W + 4096`）では現行 Gate 4D/30B と同等の `< +0.05%` 近恒等 PPL がそのまま保証される**。
   - `T > W + 4096` の遠距離では、CSR の Stage-1 Quest 上界が固定 `[Hkv, N_tot, Dh]`（最大 `2,048` ブロック）を O(1) で走査し、Tier-R/M/L/D を横断して最適なトークン／プロトタイプを選択する（選択されたプロトタイプには $`+\log m_r`$ バイアスを自動適用）。

2. **境界起動 TBCR ルーティングモード（長文 QA・針探し・訂正・対話）**:
   - クエリ境界／ターン境界で `route_blocks_for_query()` を起動し、固定 $`N_{\text{tot}} = 2,048`$ ブロックに対して以下の 6 ステップを **O(1) 時間** で実行して `forced_block_ids` と Recall 枠予算 $`K_{\text{route}}`$ を決定する。

### 6.2 TBCR 6 ステップ O(1) 再構成アルゴリズム（外部 LLM / 外部埋め込み器ゼロ）

#### Step 1: 双方向隣接補間付き固定意味重心（γ_prev=0.25, γ_next=0.15）
ブロック $`b`$ が更新される際、論理位置が連続する前後ブロック $`b_{\text{prev}}, b_{\text{next}}`$ が同一層内に存在すれば、以下を固定配列 `_sem_ctx[b]` に O(1) 更新する：

```math
c_b^{\text{ctx}} = \mathrm{normalize}\!\Big((1 - w_p - w_n)\, c_b^{\text{iso}} + w_p\, c_{b_{\text{prev}}}^{\text{iso}} + w_n\, c_{b_{\text{next}}}^{\text{iso}}\Big)
```

ここで $`w_p = 0.25`$ （前方連続時）、 $`w_n = 0.15`$ （後方連続時）。

#### Step 2: 非対称 RRF + Gram-Schmidt 直交残差拡張
クエリ $`q`$ （トークン列 $`q_{\text{tok}}`$ 、テキスト $`q_{\text{txt}}`$ 、70% 深度中心化隠れ状態 $`q_h`$ ）に対し、有効かつ非 `Revoked` なブロック集合 $`\mathcal{B}_{\text{elig}} \subseteq [0, N_{\text{tot}})`$ 上で 3 つのスコアを計算する：

1. **Dense Semantic（ $`O(N_{\text{tot}} D)`$ 固定行列積）**: $`s_{\text{sem}}(b) = \langle c_b^{\text{ctx}}, \hat{q}_h \rangle`$ 、上位 `32` ブロック $`R_{\text{sem}}`$ 。
2. **Bounded Dictionary BM25 + Bigram（ $`O(|q_{\text{tok}}| \cdot M_{\text{post}})`$ ）**: `BoundedIdentifierDict` から `post_gen == block_gen[b]` かつ非 `Revoked` な投稿のみ集計（特異度重み $`\mathrm{idf}^2 / \mathrm{df}^{0.75}`$ ）、上位 `32` ブロック $`R_{\text{lex}}`$ 。
3. **Quest Attention Upper Bound（ $`O(N_{\text{tot}} D_h)`$ 固定内積）**: 代表層または最終 Global 層の Quest 上界スコア、上位 `32` ブロック $`R_{\text{quest}}`$ 。

これらを **非対称 RRF**（ $`k_0 = 60`$ ）で統合する：

```math
S_{\text{RRF}}(b) = \frac{1.5}{60 + r_{\text{sem}}(b)} + \frac{1.0}{60 + r_{\text{lex}}(b)} + \frac{0.8}{60 + r_{\text{quest}}(b)}
```

さらに、Dense 上位 2 ブロック $`a_1, a_2`$ に対して **Gram-Schmidt 直交残差クエリ**$`q_\perp = \mathrm{normalize}(q_h - \mathrm{proj}_{\mathrm{span}(a_1, a_2)}(q_h))`$ を計算し、`sem_ctx @ q_perp` の上位から最大 `10` 件の未選出ブリッジブロックを候補プール $`\mathcal{C}`$ （最大 `36` ブロック）へ追加する（多ホップ・言い換え想起の救済）。

#### Step 3: Safe Soft-ID ペナルティ & 2-bit 信念状態補正
候補 $`b \in \mathcal{C}`$ に対し、クエリ識別子一致率 $`m_{\text{id}}(q, b) \in [0, 1]`$ （`Tier-D` / `Tier-R` のトークンテキストまたは識別子ハッシュ一致率）および 2-bit 状態を用いて調整スコアを算出する：

```math
S_{\text{adj}}(b) = \tilde{S}_{\text{raw}}(b) - \alpha_{\text{id}}\big(1 - m_{\text{id}}(q, b)\big) - \beta_{\text{sup}}\,\mathbb{I}[\text{state}(b)=\text{Superseded}] - \infty \cdot \mathbb{I}[\text{state}(b)=\text{Revoked}]
```

- 既定値: $`\alpha_{\text{id}} = 0.45`$ （正規化スコア $`[0, 1]`$ スケール時）、 $`\beta_{\text{sup}} = 0.35`$ （履歴質問時は `0.0`）。
- 同一論理位置スパンが `Tier-D` と `Tier-R/M/L` に重複存在する場合は、**常に無圧縮の `Tier-D`（またはより細かい層）を優先し、粗ブロック側を重複除外**する（二重計上ゼロ）。

#### Step 4: Dual Abstention Gate（棄権ゲート）
調整スコア降順にソートした上位候補 $`b_{(1)}, b_{(2)}, \dots`$ に対し、以下のいずれかを満たす場合は **過去想起を棄権（`forced_block_ids = []`、`abstained = True`）** とする：

1. **関連度下限（Relevance Floor）**: $`\max_b \tilde{S}_{\text{raw}}(b) < \tau_{\text{rel}}`$ （かつ希少識別子一致ゼロ）。
2. **反事実識別子・属性マージン（Attribution Margin $`\Lambda_{\text{swap}}`$ ）**:
   クエリに単一の固有エンティティ／話者 $`e_q`$ が含まれるとき、候補プール内の他エンティティ $`e' \neq e_q`$ へ置換した反事実クエリ $`q_{\text{swap}}(e')`$ の辞書＋意味スコア最大値 $`S_{\text{alt}}^*`$ との差

   ```math
   \Lambda_{\text{swap}} = S_{\text{adj}}(b_{(1)}; q) - S_{\text{alt}}^*
   ```

   が $`\Lambda_{\text{swap}} < \tau_{\text{swap}}`$ かつ $`S_{\text{alt}}^* > \tau_{\text{alt}}`$ の場合、誤帰属（他人の記憶の混入）と判定して棄権する。

#### Step 5: Score-Variance 適応 Recall 枠配分（Peaked / Flat）＋ 時間分散 MMR
上位 1 位と 5 位のスコア差 $`\Delta_5 = S_{\text{adj}}(b_{(1)}) - S_{\text{adj}}(b_{(5)})`$ により Recall 枠配分を自動切替する：

| レジーム | 判定条件 | 割当 Recall ブロック上限 | 隣接拡張半径 | 時間分散 MMR $`\eta_{\text{time}}`$ | 目的 |
|:--- |:--- |:---: |:---: |:---: |:--- |
| **Peaked** *(単一針・固有事実)* | $`\Delta_5 \ge \tau_{\text{peak}}`$ かつ $`S_{\text{adj}}(b_{(1)}) \ge \tau_{\text{conf}}`$ | `K_blk_peaked = 8` (`128` スロット) | `±1` ブロック | `0.0` | 高精度な局所文脈に絞りノイズ混入を遮断 |
| **Flat** *(多ホップ・列挙・要約)* | 上記以外 | `K_blk_flat = 24` (`384` スロット) | `±0..1` | `0.35` | 複数時期の粗ブロックを MMR で分散収集 |

MMR 選択ゲイン：

```math
\mathrm{Gain}(b) = \sigma\!\big(\gamma_s S_{\text{adj}}(b)\big) - 0.35 \left( \max_{j \in \mathcal{S}} \langle c_b^{\text{iso}}, c_j^{\text{iso}} \rangle + \eta_{\text{time}} \cdot \mathbb{I}\!\big[\exists j \in \mathcal{S},\, |p_b - p_j| \le 512\big] \right)
```

#### Step 6: 連続ラン Adaptive FP32 RoPE Rephasing & 多重度マスク出力
選出されたブロック群（最大 `K_slots`）を論理位置昇順に並べて `recall_k, recall_v` へロードし、遠距離トークン（`t0 - pos > rephase_recall_beyond`）には既存の **Contiguous-Run FP32 RoPE Rephasing** を適用する。あわせて、各スロットの $`\log m_r`$ ベクトルを §4.5 のスクラッチマスクへ書き込む。

---

## 7. 厳密メモリ予算・データ構造バイト算出表（`O1-Std` プロファイル）

### 7.1 計算式（T に完全非依存）

- **パラメータ**: $`P=16,\; N_R=256,\; N_M=512,\; N_L=1024,\; N_D=256 \implies N_{\text{tot}} = 2,048`$ ブロック（`32,768` スロット／Global 層）、 $`V_{\text{dict}}=16,384,\; M_{\text{post}}=8`$ 。
- **Host INT8 KV 本体 + fp16 スケール**:

  ```math
  \mathrm{Bytes}_{\text{KV}} = L_g \times (N_{\text{tot}} \cdot P) \times \big(2 H_{kv} D_h + 4 H_{kv}\big)
  ```

- **Host Quest 固定索引（`kmin + kmax` fp16）**:

  ```math
  \mathrm{Bytes}_{\text{Quest}} = L_g \times N_{\text{tot}} \times (4 H_{kv} D_h)
  ```

- **Host ステージングバッファ（`stage_m[4]` + `stage_l[4]`）**:

  ```math
  \mathrm{Bytes}_{\text{Stage}} = L_g \times (8 \cdot P) \times \big(2 H_{kv} D_h + 4 H_{kv}\big) \approx 0.4\%\ \text{of}\ \mathrm{Bytes}_{\text{KV}}
  ```

- **Host 固定意味重心（`sem_iso + sem_ctx` fp16）**:

  ```math
  \mathrm{Bytes}_{\text{Sem}} = 2 \times N_{\text{tot}} \times D \times 2 = 8,192 \cdot D\ \text{bytes}
  ```

- **Host 有界辞書＋ブロックメタ＋トークンリング**:

  ```math
  \mathrm{Bytes}_{\text{Dict}} = V_{\text{dict}}(8 + 4 + 4 + 10 M_{\text{post}}) + N_{\text{tot}} \cdot 224 + N_D \cdot 72 + (W+P+64)\cdot 4 \approx 2.1\text{ MiB}
  ```

### 7.2 代表モデルでの厳密固定上限（ $`T = 64\text{K} \to 1\text{M} \to 1\text{B}`$ で増分 0 B）

| モデル | $`L_g`$ / $`H_{kv}`$ / $`D_h`$ / $`D`$ | GPU KV VRAM（固定） | GPU 共有マスク上限 | Host KV + Quest + Stage | Host Sem + Dict | **Host RAM 合計（完全固定）** | 旧実装（1M 時） |
|:--- |:--- |:---: |:---: |:---: |:---: |:---: |:---: |
| **`Muse-Glimmer-1.5-30B`** | `13 / 2 / 128 / 6656` | **`97.6–100.8 MiB`** | `<= 3.5 MiB` | `238.1 MiB` | `54.1 MiB` | **`292.2 MiB`** | ~8.5 GiB *(10M: 85 GiB)* |
| **`Qwen2.5-1.5B`** | `28 / 2 / 128 / 1536` | **`~68 MiB`** | `<= 2.0 MiB` | `512.8 MiB` | `14.1 MiB` | **`526.9 MiB`** | ~18 GiB |
| **`Qwen2.5-3B-Instruct`** | `36 / 2 / 128 / 2048` | **`~88 MiB`** | `<= 2.5 MiB` | `659.3 MiB` | `18.1 MiB` | **`677.4 MiB`** | ~23 GiB |
| **`Qwen3.5-4B`** *(Hybrid)* | `8 / 4 / 256 / 2560` | **`~76 MiB`** | `<= 3.0 MiB` | `583.0 MiB` | `22.1 MiB` | **`605.1 MiB`** | ~20 GiB |

> **軽量実験プロファイル（`O1-Lite`）**: `N_R=128, N_M=256, N_L=512, N_D=128`（ $`N_{\text{tot}}=1,024`$ ）とすれば Host RAM をさらにちょうど **半分（Muse-Glimmer 30B で `~148 MiB`）** に圧縮でき、高圧置換下での曖昧化挙動を短時間で検証できる。

---

## 8. モジュール構成・インターフェース設計

既存コード（Gate 4 実績資産）への破壊的変更を避けつつ、新規モジュールとして追加し、ファクトリ関数と `noesis_halo_adapter_config.json` で切替可能とする。

### 8.1 新規・変更ファイル一覧

| ファイル | 種別 | 責務 |
|:--- |:---: |:--- |
| `o1_engram_retrofit/cache/pyramid_kv.py` | **新規** | `StrictO1PyramidConfig`, `HostPyramidKV`（固定 `R/M/L/D` INT8 バッファ・チャンク不変昇格・Phase-Aligned RoPE Coarsening・固定 Quest 索引・`host_bytes()` 厳密集計） |
| `o1_engram_retrofit/cache/bounded_dict.py` | **新規** | `BoundedIdentifierDict`（固定容量ハッシュ＋投稿テーブル・世代番号整合・TBCR 決定的識別子抽出・2-bit 信念状態管理・`host_bytes()`） |
| `o1_engram_retrofit/cache/tbcr_o1_controller.py` | **新規** | `StrictO1PyramidLayer(SinkWindowLayer)`, `TBCRStrictO1Controller`（共有スクラッチマスクによる $`+\log m_r`$ 注入、CSR＋TBCR 6 ステップ境界再構成、Dual Abstention Gate、Peaked/Flat MMR） |
| `o1_engram_retrofit/engram/online_evicted.py` | **微修正** | `_insert_suffix_evicted()` 内の `dict[int, float]` を `<= max_cands` に厳密有界化、`host_bytes()` メソッド追加 |
| `o1_engram_retrofit/cache/tiered_kv.py` | **維持** | 既存 Gate 4 比較ベースライン（O(T) Host RAM 対照群）として無改変保持 |
| `scripts/verify_gate5_strict_o1.py` | **新規** | Gate 5 Kill-First 検証ランナー（G5-0〜G5-3 自動実行・`research_ledger.jsonl` 記録） |

### 8.2 主要設定データクラス（`StrictO1PyramidConfig`）

```python
@dataclass(frozen=True)
class StrictO1PyramidConfig:
    # Tier-0 GPU working window
    window_size: int = 1024
    sink_size: int = 4
    recall_slots: int = 512
    # Tier-1 Host R/M/L/D pyramid (strictly pre-allocated O(1))
    page_size: int = 16
    n_recent_blocks: int = 256      # Tier-R: 4,096 raw tokens (1x)
    n_mid_blocks: int = 512         # Tier-M: 32,768 covered tokens (4x)
    n_long_blocks: int = 1024       # Tier-L: 262,144+ covered tokens (16x)
    n_dict_blocks: int = 256        # Tier-D: 4,096 verbatim pinned slots (1x)
    mid_anchors: int = 6            # A_M verbatim slots per M-block
    long_anchors: int = 4           # A_L verbatim slots per L-macro
    # Tier-2 Bounded Identifier Dictionary (0 B disk spill)
    dict_max_keys: int = 16384
    dict_max_postings: int = 8
    pin_salience_thresh: float = 2.5
    disk_spill_enabled: bool = False  # Hard-enforced False in Strict-O(1) mode
    # Tier-3 TBCR Controller
    gamma_prev: float = 0.25
    gamma_next: float = 0.15
    alpha_soft_id: float = 0.45
    beta_superseded: float = 0.35
    tau_rel: float = 0.18
    tau_swap: float = -0.15
    tau_alt: float = 0.35
    tau_peak_delta5: float = 0.18
    tau_peak_conf: float = 0.45
    k_blk_peaked: int = 8
    k_blk_flat: int = 24
    eta_time_flat: float = 0.35
    # Multiplicity & RoPE
    enable_log_mult_bias: bool = True
    enable_phase_aligned_coarsening: bool = True
    rephase_recall_beyond: int | None = 16384
```

### 8.3 `noesis_halo_adapter_config.json` 拡張フィールド

スタンドアロンモデル出力（`models/<model>-noesis-halo/`）に以下の後方互換フィールドを追加する：

```json
{
  "memory_backend": "strict_o1_pyramid_tbcr",
  "strict_o1_pyramid": {
    "profile": "O1-Std",
    "n_recent_blocks": 256,
    "n_mid_blocks": 512,
    "n_long_blocks": 1024,
    "n_dict_blocks": 256,
    "dict_max_keys": 16384,
    "dict_max_postings": 8,
    "disk_spill_enabled": false,
    "enable_log_mult_bias": true,
    "enable_phase_aligned_coarsening": true
  }
}
```

---

## 9. 実験計画と事前宣言 Kill-First Gate 5（ETRIeL 契約）

本実験では、**Gate 5-0（数理・メモリ不変条件）を最大 10 分以内で最速実行**し、1 項目でも違反すれば即座に修正・再検証する Kill-First 規律を適用する。すべての実験結果は `research_ledger.jsonl` へ記録する。

### G5-0: 厳密 Total-O(1)・数理不変条件ゲート（Kill-First, `<= 5 min`）

| 項目 | 検証内容 | PASS 基準 | KILL / PIVOT 条件 |
|:--- |:--- |:--- |:--- |
| **G5-0a** | GPU / Host 永続バイト平坦性（`4K → 16K → 64K → 256K → 1M`） | `gpu_delta == 0 B` **かつ** `host_struct_delta == 0 B` **かつ** `disk_bytes == 0 B` | `> 0 B` は即 **KILL（実装バグ）** |
| **G5-0b** | プロセス RSS 平坦性（飽和点 `T=64K` → `256K` → `1M`, `gc.collect()` 後） | `RSS(1M) - RSS(64K) <= 16 MiB`（Python アロケータ揺らぎ以内、線形増加なし） | 線形増加が見られたら **KILL（リーク特定）** |
| **G5-0c** | 検索レイテンシ O(1) 平坦性（`64K` vs `256K` vs `1M`） | `lat(1M) / lat(64K) <= 1.25×` | `> 2.0×` は **KILL（O(T) 走査残存）** |
| **G5-0d** | $`+\log m_r`$ マスク等価性（単体＋実モデル Softcap 有無） | 物理 $`m_r`$ 複製 SDPA との差 `max_abs_err <= 1e-5`（FP32） | `> 1e-4` は **KILL（マスク注入順バグ）** |
| **G5-0e** | 0-bit 短文同一・0-bit ゼロ先読み・0-bit バックボーン・チャンク不変 | 全項目 `diff_bits == 0`、`C=1` vs `C=16` vs `C=32` で `HostPyramidKV` 完全一致 | 1 bit でも不一致なら **KILL** |
| **G5-0f** | 2-bit Revoked 漏洩・Foil フリップ | `Revoked` 直接漏洩 `0%`、別エンティティ Foil 誤発火 `0%` | `> 0%` は **KILL** |

### G5-1: 近距離〜中距離 PPL 近恒等監査（`Qwen2.5-1.5B` / `Qwen2.5-3B-Instruct`, `<= 10 min`）

- **評価**: Unseen WikiText-2 test（`T=2048 C=8/4 K=512`, `T=4096 C=4 K=768`）および強制曖昧化ストレス（`O1-Lite` で `N_R=32` に縮めて `T=4096` の後半を意図的に Tier-M 曖昧化領域へ落とすテスト）。
- **PASS**:
  - `O1-Std`: `T=2048` および `T=4096` で **`relPPL < +0.10%`**（Tier-R 無劣化確認）。
  - 強制曖昧化ストレス（`N_R=32`, Tier-M 経由）: `Phase-Aligned + log(m)` が「素朴平均（位相未整合・`log(m)` なし）」より **統計的に有意に低い PPL / KL** を示し、かつ `Bounded K=0` より大幅に改善すること。

### G5-2: 超長文 64K〜1M 想起・訂正・棄権 & LongMemEval 監査（`Qwen2.5-1.5B` / `3B` / `Qwen3.5-4B`）

- **対照群**: 現行 O(T) Host RAM 版（`tiered_kv.py`）との直接比較（同一プロンプト・同一シード）。
- **PASS**:
  - **64K & 1M ゼロテンプレート想起**（`O1-Std`・純粋 RAM O(1)）:
    - S-NIAH `>= 95%`（目標 `100%`）
    - Multi-Needle `>= 90%`（目標 `100%`）
    - Active Revision `100%`（旧値漏洩 `0%`）
    - Paraphrased QA `100%`（言い換え・語彙一致ゼロでも `sem_ctx` + `Tier-M/L` で想起）
    - **敵対的棄権（Unanswerable / Wrong-Speaker Swap）**: 棄権適合率 `>= 90%`（誤記憶混入を TBCR Dual Abstention Gate が遮断）
  - **LongMemEval**: 現行 O(T) 版（`0.3438`, Teacher `0.3750`）に対し **`-2pt` 以内（`>= 0.32`）**、目標は TBCR 効果による **`>= 0.35`**。
- **PIVOT 基準**: S-NIAH が `Tier-D` 溢れにより `80–94%` に落ちる場合は、`pin_salience_thresh` および `N_D / N_L` 配分（同一総 RAM 予算内でのリバランス）を調整して再検証する。

### G5-3: `Muse-Glimmer-1.5-30B-INT4` 実重み反映検証

- `models/Muse-Glimmer-1.5-30B-INT4-noesis-halo` のバックボーン（0-bit 不変）上で `StrictO1PyramidLayer` + `TBCRStrictO1Controller` を稼働させ、以下を実測検証する：
  - **GPU KV VRAM**: `<= 105 MiB`（増分 `0 B`）
  - **Host RAM 合計**: `<= 320 MiB`（`64K → 256K` 増分 `0 B`）
  - **T2048 / T4096 CSR PPL**: `< +0.10%`
  - **64K ゼロテンプレート想起**: `10/10` (`100%`) ＋ 敵対的棄権 `PASS`
  - *(付帯検証)*: Stage 3 Sidecar については、独立検証で Val KL/PPL を改善しない場合は自動デタッチ（`gate=0`, 0-bit 不変）する安全契約を明文化し、悪化モデル（先の `NLL_rec = -194%`）が推論経路を汚染しないことを保証する。

---

## 10. 理論的限界・リスクと緩和策（正直な制約明記）

厳密 Total-O(1) メモリを採択する以上、情報理論的な下界に由来する以下の限界を仕様として明示する。

1. **情報理論的容量上限（鳩の巣原理）**:
   - Host RAM を厳密 O(1)（例：`292 MiB`、`N_D = 256` 逐語スパン＋`N_L = 1,024` 粗マクロ）に固定するため、**1 ストリーム内に `256` 件を超える独立したランダム識別子（UUID 等）が同時に投入された場合**、優先度の低い旧識別子は `Tier-D` から追い出され、完全逐語再現は原理的に不可能になる。
   - **緩和策**: (a) 頻繁に参照・言及される事実は `hits` 加点により残留させ、(b) `Tier-L` 内の逐語アンカー `A_L=4` が第二防衛線として機能し、(c) 思い出せない場合は TBCR Dual Abstention Gate で無理に捏造せず棄権する。
2. **長距離の細部文体・逐語引用の曖昧化**:
   - `Tier-M`（`4×`）および `Tier-L`（`16×`）の背景トークンは位相整合プロトタイプへ統合されるため、背景箇所の一字一句の再現性（NLL）は生 KV より緩やかに低下する。
   - **緩和策**: 直近 `4,096` トークンは `Tier-R` で無圧縮保持し、さらに `Phase-Aligned RoPE Coarsening` と $`+\log m_r`$ により背景の大意・トピック・Attention 分母バランスを最大限維持する。
3. **ソフトキャップ・GQA・共有マスクのフレームワーク互換性**:
   - 一部のカスタムモデル実装が `attention_mask` を `forward_pre_hook` 後に内部コピーする場合、in-place 書き換えが反映されないリスクがある。
   - **緩和策**: G5-0d 単体テストを全対応アーキテクチャで必須実行し、コピーが検出されたアーキテクチャではフォールバック（`m_r=1` 相当またはカスタム SDPA ラッパ検出警告）を明示エラーとして検知する。

---

## 11. 承認後の実行ロードマップ

1. **Step 1（Carbon 数理・設計レビュー）**: 本仕様書（特に §4.4 Phase-Aligned RoPE Coarsening、§4.5 $`+\log m_r`$ 共有スクラッチマスク契約、§5.1 世代番号整合、§6.2 TBCR 棄権・MMR）の独立レビューを実施。
2. **Step 2（Neon 実装）**: `pyramid_kv.py`, `bounded_dict.py`, `tbcr_o1_controller.py`, `online_evicted.py`（`max_cands` 有界化）および `verify_gate5_strict_o1.py` を実装。
3. **Step 3（Kill-First Gate 5-0〜5-2 実行）**: RTX 5070 Ti にて `G5-0` → `G5-1` → `G5-2` を順次実行し、`research_ledger.jsonl` へ記録。
4. **Step 4（G5-3 30B 実重み検証・成果物反映）**: `Muse-Glimmer-1.5-30B-INT4-noesis-halo` 上で実測検証し、結果を報告。
