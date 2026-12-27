# Noesis-Halo v2 技術レポート：凍結 LLM に対する厳密 Total-O(1) KV キャッシュおよび階層記憶アーキテクチャ

[English](technical_report.md) · **日本語**

**公開日**: 2026年12月27日（v2 更新 / v1 初稿: 2026年12月25日）  
**著者**: Altena Works  
**対象リポジトリ**: [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo)（v1 アーカイブ: [`tag/v1`](https://github.com/Altena-Works/Noesis-Halo/tree/v1)） / [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis)  
**対象モデルバンドル**: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2)（v1: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo)）  
**ライセンス**: MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`、上流ベース重みは `Apache-2.0` 等を無改変保持)

---

## v2 主要アップデート（Baseline / v1 / v2 実測比較）

Noesis-Halo v2 では、6+1 型付き有界辞書・自然文反事実スワップ棄権・旧コード保護・強制圧縮順序修正・Topic Gist Encoder 統合・Thinking Guard を導入し、v1 で確認されていた主要課題を大幅に改善しました。

- **64K 長文想起 & 敵対的棄権（`Qwen2.5-3B-Instruct`）**: `自然文敵対棄権ゲート 0% → 100%`、`自然文敵対非漏洩 0% → 100%`、`自然文暗黙リビジョン 50% → 100%`、`自然文 64K 想起 80% → 100%`、`コード 64K 生成 60% → 80%`（`Recall@512 = 100%`、旧値漏洩 `0%`）。
- **0.5B→4B 6 モデル段階スケーリング（16K + 100 頁洪水）**: **v2 `47/48 (97.9%)`**（敵対ゲート棄権 `12/12 = 100%`）で `Full-KV O(T)` の `39/48 (81.2%)` を大幅に上回り、6 モデル中 5 モデルで `100% (8/8)` を達成。
- **42.2K 連続 6 ターン対話 & 時系列 QA**: 42.2K 連続 6 ターン対話 **`6/6 PASS`**（`v1 5/6`、`Full-KV 1,482.8 MiB → GPU 61.9 MiB / 23.9×`、`Δ0 B`）、長文時系列 QA `12.50%`（`v1 6.25%` の `2×`）。
- **長文対話 QA ベンチマーク（`Qwen2.5-3B-Instruct`）**: LongMemEval (Holdout) **`90.62%` (`29/32`, `+3.1pt`)**、LongMemEval-S **`50.0%` (`F1 0.4268 > Full-KV 0.2209`)**、LoCoMo **`18.0%` (`+6.0pt`, `F1 0.2476 > Full-KV 0.2256`)**、全 LongMemEval 誤棄権 `0/64`。
- **`Muse-Glimmer-1.5-30B-INT4` v2（単一 16 GB RTX 5070 Ti）**: WikiText-2 `T=2048 Chunk=8 -0.011%`, `T=2048 Chunk=4 +0.003%`, `T=4096 Chunk=4 +0.028%`, 強制 4× 圧縮 `+0.483%`（`Sliding Window +2.332%` 比 `-79%`）、64K（Topic Gist ON）全項目 **`14/14 PASS`**（`213.7 tok/s`, GPU `101.2M` / Host `301.5M`, `Δ0 B`, 0-bit SHA-256 検証済）。

![Noesis-Halo Baseline / v1 / v2 Comprehensive Comparison](assets/comparison_baseline_v1_v2.png)

![Noesis-Halo v2 0.5B-4B Progressive Scaling](assets/v2_progressive_scaling_6plus1.png)

![Muse-Glimmer-1.5-30B-INT4 Standard vs. Noesis-Halo v2 Benchmark](assets/benchmark_muse_glimmer_30b_comparison.png)

---

## ハイライト

Noesis-Halo は、既存の学習済み大規模言語モデル（LLM）の重みを **1 ビットも改変せず（0-bit 凍結・勾配計算ゼロ）** に後付け適用し、コンテキスト長が 100 万トークン（1M）を超えて伸長しても **GPU VRAM・ホスト RAM・ディスク退避・ステップあたり検索計算量のすべてを厳密な定数 O(1)** に閉じ込める階層記憶アーキテクチャです。本レポートでは、単一の民生用 16 GB GPU（RTX 5070 Ti）上で実施した **「通常版 LLM（`Full-KV` O(T) / `Bounded K=0`）」と「標準 Noesis-Halo（`O1-Std` / `TBCR_Base`）」の直接比較** を報告します。

1. **1M トークンで GPU KV を最大 598 倍圧縮し、増分 0 バイトを厳密実証**  
   適用前の標準 Transformer（`Full-KV` O(T)）では 1M トークン時に 13〜36 GiB の GPU VRAM を要し 16 GB GPU で OOM（メモリ不足）となります。Noesis-Halo 適用後は GPU KV 作業枠を **`48.0 MiB`（1.5B, 598 倍圧縮）・`61.9 MiB`（3B, 595 倍圧縮）・`101.2 MiB`（30B INT4, 132 倍圧縮）** に固定し、`4K → 1M` 全域で **GPU 増分 `0 B`・ホスト RAM 増分 `0 B`・ディスク退避 `0 B`・検索遅延比 `0.471×`**（1M / 64K）を確認しました。
2. **重み 0-bit 不変のまま、WikiText-2 で適用前 Full-KV と ±0.1% 級の近恒等 PPL を維持**  
   `T=2048` では全 3 モデルで適用前 Full-KV とほぼ同等〜わずかに良好（`1.5B: -0.013%`、`3B: -0.081%`、`30B: -0.021%`）、`T=4096` でも `3B: +0.050%`・`30B: +0.044%`・`1.5B: +0.104%`（Top-1 一致率 `98.07〜99.19%`）を達成しました。同一の固定ウィンドウ制約下（適用前 `Bounded K=0`）と比べ、強制粗視化時でも ΔPPL 誤差を **`74〜84%`** 削減しています。
3. **30B INT4 64K 全項目 100% PASS（Active Revision 含む）・64K〜1M 構造化想起で敵対的棄権 20/20（100%）**  
   単一 16 GB GPU 上の `Muse-Glimmer-1.5-30B-INT4` 64K ストリーミングで、S-NIAH `5/5`・Multi-Needle `3/3`・**Active Revision `1/1`（旧値漏洩 0）**・換言 QA `1/1`・敵対的棄権 `4/4` の全項目 100% PASS（`223.0 tok/s`, ΔGPU/Host `0 B`）を達成しました。`1.5B / 3B / 30B` の全 5 ラン合計でも敵対的棄権 `20/20`・Multi-Needle `15/15`・換言 QA `5/5`・S-NIAH `24/25` を達成しています。
4. **完全対称プロンプト Chat 評価で LongMemEval は Full-KV と近恒等（Holdout32 `87.5%` vs `90.6%`）、一方 LoCoMo・自然文棄権の限界も明確化**  
   プロンプト配置を完全一致させた `Qwen2.5-3B-Instruct` 対称 Chat 評価において、Noesis-Halo（`TBCR_Base`）は **Dev32 `81.25%`（Full-KV `78.12%` 超過）**・**Blind Holdout32 `87.50%`（Full-KV `90.62%` と 1 問差、K=0 比 `+62.5pt`）**・**Blind LME-S `16.67%`（F1 `0.259` > Full-KV `0.213`）** を達成しました。同時に、Blind LoCoMo 多セッション QA（`12.0%` vs Full-KV `26.0%`）およびコードを含まない純粋自然文の敵対的棄権（OOD 監査ゲート `0/4`）を明確な残課題として特定し、自然文固有主語の反事実スワップ棄権パッチ（CPU 単体テスト `9/9 PASS`）を先行実装しました。

### 表 1：通常版ベースモデル（Full-KV / Bounded K=0）vs 標準 Noesis-Halo（`O1-Std` / `TBCR_Base`）総合比較

| 評価軸 | 対象モデル | 通常版 (`Full-KV` / `K=0`) | **標準 Noesis-Halo (`O1-Std`)** | 到達度・備考 |
| :--- | :--- | :---: | :---: | :--- |
| **1M GPU KV 容量** | `1.5B` / `3B` / `30B` | `28G` / `36G` / `13G` *(OOM)* | **`48.0M` / `61.9M` / `101.2M`** | **`598×` / `595×` / `132×` 圧縮**（増分 `0 B`） |
| **1M 固定 Host RAM / Disk** | `1.5B` / `3B` / `30B` | GPU 収容不可 *(O(T) 増大)* | **`548M` / `704M` / `300–313M` / `0 B`** | 初期化後増分 **`0 B`**（RSS Δ `+0.50 MiB`） |
| **WikiText-2 PPL (`T=2048`)** | `1.5B` / `3B` / `30B` | `8.128` / `7.675` / `7.318` | **`8.127` / `7.669` / `7.316`** | ΔPPL **`-0.013%` / `-0.081%` / `-0.021%`** |
| **WikiText-2 PPL (`T=4096`)** | `1.5B` / `3B` / `30B` | `7.654` / `7.132` / `6.901` | **`7.662` / `7.135` / `6.904`**† | ΔPPL **`+0.104%` / `+0.050%` / `+0.044%`**† |
| **強制粗視化 PPL (`T=4096`)** | `1.5B` / `3B` / `30B` | `+3.12%` / `+3.45%` / `+2.33%` *(K=0)* | **`+0.495%` / `+0.652%` / `+0.617%`**† | 固定窓比で ΔPPL 誤差 **`-74%〜-84%`** |
| **64K / 1M 精密想起 (全 5 ラン)** | `1.5B` / `3B` / `30B` | 1M: OOM / `K=0`: 窓外 `0%` | **30B 64K 100% · Adv `20/20` · Multi `15/15`** | S-NIAH `24/25` · Rev `4/5` · Para `5/5` |
| **対称 Chat: LME Dev32** | `Qwen2.5-3B-Instruct` | `78.12%` Bidir *(`K=0: 9.38%`)* | **`81.25%` Bidir** *(Strict `78.12%`)* | **Full-KV 超え**（`+3.1pt`, 誤棄権 `0`） |
| **対称 Chat: LME Blind Holdout32** | `Qwen2.5-3B-Instruct` | **`90.62%`** *(`29/32`, `K=0: 25.0%`)* | **`87.50%`** *(`28/32`, 誤棄権 `0`)* | **Full-KV ほぼ同等**（1 問差, `K=0` 比 `+62.5pt`） |
| **対称 Chat: LME-S Haystack** | `Qwen2.5-3B-Instruct` | `16.67%` Bidir *(F1 `0.213`)* | **`16.67%` Bidir** *(Strict `16.67%`, F1 `0.259`)* | **Full-KV 同等〜上回り** |
| **対称 Chat: Blind LoCoMo** | `Qwen2.5-3B-Instruct` | **`26.0%`** *(敵対非漏洩 `11/15`)* | `12.0%` *(`K=0: 2.0%`, 非漏洩 `14/15`)* | `K=0` の 6 倍だが Full-KV の約半分（残課題） |
| **32K 連続対話 GPU メモリ** | `Qwen2.5-3B-Instruct` | `1,173.3 MiB` *(O(T) Raw KV)* | **`61.9 MiB`** *(+0 B)* | **`18.9×` 圧縮**、6-Turn 監査 `5/6 PASS` |
| **バックボーン重み・短文恒等性** | 全モデル | 基準（元モデル） | **`0-bit` 不変 / `T≤1024` `0-bit` 一致** | 全 Shard SHA-256 一致確認済 |

*表 1 注記：全数値は RTX 5070 Ti（16 GB VRAM）単機での自社実測値です。†30B `T=4096`（`+0.044%`）および強制粗視化（`+0.617%`）はアーカイブ済みの v2.1 実測（`gate5_3_muse_glimmer_30b_v21_backup.json`）、30B `T=2048`・`T=4096 K=0`・64K 全項目 PASS は最新実測（`gate5_3_muse_glimmer_30b.json`）です。*

![図 1：Noesis-Halo 5 層 Strict Total-O(1) アーキテクチャ](assets/architecture_noesis_halo_v2.png)

*図 1：Noesis-Halo の 5 層アーキテクチャ仕様図（実測値非依存の構造図）。Tier-0（GPU 固定作業机）、Tier-1（ホスト側 `R/M/L/D` 階層粗視化ピラミッド）、Tier-2（純 RAM 8-way 有界識別子辞書＋2-bit 信念状態）、Tier-2.5（因果エピソード要約バンク＋任意 SafeTensors 射影）、Tier-3（CSR / 6 段階 TBCR 境界コントローラ）および C++17 ネイティブ実装の役割とデータ経路を示す。*

---

## はじめに

標準的な Transformer ベースの LLM は、過去のトークンのキー・バリュー表現（KV キャッシュ）をコンテキスト長 $`T`$ に比例して保持するため、長文になるほど GPU メモリと注意計算量が線形（O(T)）に膨張します。16 GB 級の民生用 GPU で 3B〜30B クラスのモデルを運用する場合、数十万トークン規模の連続対話や文書処理はメモリ不足で即座に破綻します。一方で、単純に古い KV を切り捨てるスライディングウィンドウ方式（`Bounded K=0`）では、窓外へ押し出された瞬間に過去の固有名詞・決定事項・文脈が完全に失われます。

**Noesis-Halo** は、このトレードオフを「モデルの再学習なし・重み 0-bit 不変・推論時勾配計算ゼロ」のまま解消することを目的に設計された **厳密 Total-O(1) 階層記憶アーキテクチャ** です。既存の学習済みモデル（Dense Transformer、Hybrid SWA-Global、NoPE、Attention Softcap、INT4 量子化モデルを含む）に対し、読み取り専用フックと標準キャッシュインタフェースのみを通じて後付け（Retrofit）できる点が特徴です。

本レポートでは、標準 Noesis-Halo（`O1-Std` / `TBCR_Base`）が素の通常 LLM（`Full-KV` / `Bounded K=0`）に対してどこまで到達しているか、そして現時点で残る明確な限界領域を、一次実測データに基づいて整理します。

---

## 成果概要

### その 1：GPU・ホスト RAM・ディスク・検索時間のすべてを厳密 O(1) に固定

**厳密 Total-O(1)** とは、入力トークン数 $`T`$ が 4K から 100 万（1M）、さらには無限大へ伸びても、GPU VRAM・CPU 側ホスト RAM・ディスク退避量・1 ステップあたりの検索処理時間のいずれもが上限値で固定され、1 バイトも増加しない性質を指します。

適用前の `Qwen2.5-3B` は 455K トークン付近で 16 GB VRAM 上限を突破し 1M で 36.0 GiB に達するのに対し、Noesis-Halo は **`61.9 MiB` の完全な定数（増分 `0 B`）** を維持します。ホスト RAM も `704.2 MiB`（`1.5B` は `548.0 MiB`、`30B` は `300.4〜312.9 MiB`）で完全固定され、64K→1M 間の OS プロセス RSS 変動は `+0.50 MiB`、検索遅延比は `1M / 64K = 0.471×`（`0.120 ms → 0.056 ms`）と線形増加が一切ないことを確認しました。

### その 2：重み 0-bit 不変のまま、言語モデリング性能を適用前と ±0.1% 級で維持

Noesis-Halo は、過去へ押し出された KV を距離に応じて 3 階層（生保存 `1×` → 中距離 `4×` → 長期 `16×`）に段階的に圧縮（粗視化）します。単純に過去のキーベクトルを平均すると位置符号化（RoPE）の位相がズレて注意スコアが崩壊するため、**Phase-Aligned FP32 RoPE Ward 粗視化**（共通位相へ回転整合した上で統合）と、統合したトークン数 $`m_c`$ の重みをソフトマックス分母へ戻す **多重度保存バイアス $`+\log m_c`$** を共有アテンションマスク経由で注入します。

`T=2048` では全 3 モデルが適用前 Full-KV と近恒等〜微小な負の ΔPPL（`1.5B: -0.013%`、`3B: -0.081%`、`30B: -0.021%`）、`T=4096` でも `30B: +0.044%`・`3B: +0.050%`・`1.5B: +0.104%`（Top-1 一致率 `98.1〜99.2%`）に収まりました。同一ウィンドウ幅の `Bounded K=0` と比較して、強制的に全退避 KV を粗視化するストレス条件でも ΔPPL 誤差を **`74〜84%`** 削減しています。

### その 3：30B INT4 64K 全項目 100% PASS と 1M 精密想起・敵対的棄権の両立

粗視化だけではパスワード・型番・固有名詞といった 1 文字違いが致命的になる精密情報がぼやけます。そこで Noesis-Halo は、補助 LLM を使わずに決定的に抽出した識別子・数値・固有語を純 RAM 固定辞書（`BoundedIdentifierDict`）と逐語保護枠（`Tier-D`）に隔離し、さらに各記憶へ **2-bit 信念状態（Active / Superseded / Revoked）** を付与します。

`1.5B`・`3B`（各 64K / 1M）および `30B INT4`（64K）の全 5 ランにおいて、**存在しない架空コード・エンティティを問う敵対的プローブ（AdvAbst）で `20/20（100%）` の完全棄権（誤エンティティ漏洩 0 件）**、Multi-Needle `15/15（100%）`、換言 QA `5/5（100%）` を達成しました。継続ページと `Tier-D` への Superseded 伝播修正を適用した **`Muse-Glimmer-1.5-30B-INT4` 64K は Active Revision `1/1`（旧値漏洩 0）を含む全項目 100% PASS** を単一 16 GB GPU（`223.0 tok/s`, ΔMem `0 B`）で完走しています。

### その 4：完全対称 Chat 評価での LongMemEval 近恒等性と、OOD・LoCoMo 監査による限界の可視化

プロンプト構造を `Full-KV` / `Bounded K=0` / `TBCR_Base` 間で完全対称化したマルチスイート評価（`Qwen2.5-3B-Instruct`）を実施した結果：
- **LongMemEval Dev32 (`2.3K tok`)**: `TBCR_Base` **`81.25%` Bidir (`78.12%` Strict)** vs `Full-KV` `78.12%` (`75.00%`), `Bounded K=0` `9.38%`（誤棄権 `0`）。
- **LongMemEval Blind Holdout32 (`3.0K tok`, 未見)**: `TBCR_Base` **`87.50%` (`28/32`)** vs `Full-KV` `90.62%` (`29/32`), `Bounded K=0` `25.00%`（誤棄権 `0`）。
- **LongMemEval-S Blind Haystack (`7.7K tok`)**: `TBCR_Base` **`16.67%` (`Strict 16.67%`, F1 `0.259`)** vs `Full-KV` `16.67%` (`Strict 0.00%`, F1 `0.213`), `K=0` `0.00%`。
- **33.4K 連続 6 ターン対話（`G5-D Suite B`）**: Native KV `1,173.3 MiB` を GPU **`61.9 MiB`（`18.9×` 圧縮, `Δ=0 B`）** に抑え `5/6` ターン合格。

一方で、以下の 2 つの明確な限界も厳格な反 Benchmaxing 監査によって可視化されました：
1. **Blind LoCoMo 多セッション QA (`11.6K tok, 50問`)**: `TBCR_Base 12.0%`（F1 `0.139`）vs `Full-KV 26.0%`（F1 `0.236`）。`Bounded K=0`（`2.0%`）の 6 倍だが Full-KV の約半分に留まります。
2. **純粋自然文（非コード）の OOD 64K 敵対的棄権・暗黙上書き**: 構造化コードに依存しない新規 OOD 64K 監査（`eval_ood_64k_recall_and_adv.json`）では、検索 `Recall@512` 自体はコード・散文とも **100%**（生成正答: コード `60%`・散文 `80%`）、コード棄権 `100%` だったものの、**自然文のみの敵対棄権ゲート発火は `0/4`（非漏洩 `1/4`）・明示マーカー無しの暗黙上書きは `50%`** に留まりました。これに対し、自然文固有主語の反事実スワップ棄権（`nl_counterfactual_swap`）および暗黙上書き処理を先行実装し、CPU 単体回帰テスト `9/9 PASS` を確認しています。

---

## 技術詳細

### システム・モデル仕様

| 項目 | 仕様 |
| :--- | :--- |
| **アーキテクチャ名称** | Noesis-Halo（Strict Total-O(1) 5 層階層記憶アーキテクチャ） |
| **適用方式** | 読み取り専用フック＋標準 `Cache` インタフェースによる後付け（重み `0-bit` 不変・推論時勾配ゼロ） |
| **対応バックボーン構造** | 標準 Dense Transformer（RoPE / GQA）、Hybrid SWA-Global、NoPE、Attention Softcap、Linear/SSM Hybrid、INT4 量子化 OOC モデル |
| **Tier-0（GPU 作業机）** | Global 層のみ適用：`[Sink(S=4) \| Recall(K=512) \| RecentRing(W=1024)]`＋単一共有スクラッチマスク（SWA/SSM 層は無介入パススルー） |
| **Tier-1（ホスト KV ピラミッド）** | 事前確保 $`N_{\text{tot}} = 2{,}048`$ ブロック × $`P = 16`$ スロット（非対称 per-channel INT8 Key / per-token INT8 Value）：`Tier-R(256, 1×)` → `Tier-M(512, 4×)` → `Tier-L(1024, 16×)` + `Tier-D(256, 1×)` |
| **Tier-2（有界識別子辞書）** | 純 RAM 8-way セットアソシアティブ固定ハッシュ表（`16,384` キー × 最大 16 投稿、`len>=3` ＋ CJK バイグラム、世代スタンプ O(1) 無効化、2-bit 信念状態 `Active/Superseded/Revoked`） |
| **Tier-2.5（エピソード要約バンク）** | 固定 `N_ep=256` オンライン因果エピソード（重心・冒頭・末尾・推移方向＋16 語幹＋4 日付アンカー）。任意で SafeTensors 同梱の軽量トピック射影（`noesis_halo_gist.*`）を接続可能、未装着時はゼロパラメータ自動フォールバック |
| **Tier-3（境界コントローラ）** | 連続ストリーム用ゼロ先読み CSR（2 段階 Quest 上界）＋ターン境界 6 段階 TBCR（4 経路非対称 RRF＋Gram-Schmidt 直交残差＋Dual Abstention Gate＋Submodular MMR＋FP32 RoPE 再位相化） |
| **ネイティブ実装** | 依存関係ゼロの C++17 単体コア（`cpp/include/llama-noesis-halo.h`, `cpp/src/llama-noesis-halo.cpp`）、SafeTensors O(1) シークローダ内蔵（`Altena-Works/llama.cpp-noesis` 統合） |

### モデル別の固定メモリ予算（`O1-Std`、T → ∞ で増分 `0 B`）

| モデル | Global 層構成 ( $`L_g / H_{kv} / D_h / D`$ ) | バックボーン再学習 | 固定 GPU VRAM（KV + 共有マスク） | 固定 Host RAM (`O1-Std`) | 旧 O(T) Global KV (@1M) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | `28 / 2 / 128 / 1536` | **0 steps (0-bit)** | `48.0 MiB` | `548.0 MiB` | ~28 GiB |
| **`Qwen2.5-3B-Instruct`** | `36 / 2 / 128 / 2048` | **0 steps (0-bit)** | `61.9 MiB` | `704.2 MiB` | ~36 GiB |
| **`Muse-Glimmer-1.5-30B-INT4`** | `13 / 2 / 128 / 6656` *(+39 SWA)* | **0 steps (0-bit)** | `101.2 MiB` | `300.4–312.9 MiB` | ~13 GiB |

---

### 評価結果詳細

#### 1. 厳密 Total-O(1) 不変条件監査（`G5-0` / `G5-3`）

| 監査項目 | `Qwen2.5-1.5B` (`G5-0`) | `Muse-Glimmer-30B-INT4` (`G5-3`) | 判定 |
| :--- | :---: | :---: | :---: |
| **バックボーン重み SHA-256 変更ビット数** | `0 bits` | `0 bits` *(全 3 shards)* | **PASS** |
| **短文完全同一 (`T = 1024`)** | `diff_bits = 0` (`max_abs = 0.0`) | `diff_bits = 0` (`max_abs = 0.0`) | **PASS** |
| **ゼロ先読み因果性（未来摂動耐性）** | `diff_bits = 0` *(未来差 `21.94`)* | `diff_bits = 0` *(未来差 `18.59`)* | **PASS** |
| **GPU / Host / Disk 増分 (`4K → 1M / 64K`)** | **`0 B / 0 B / 0 B`** | **`0 B / 0 B / 0 B`** | **PASS** |
| **プロセス RSS 増分 (`64K → 1M`)** | `+0.50 MiB` (`694.77 → 695.27 MiB`) | `64K` 完了時安定 | **PASS** |
| **検索遅延比 (`1M / 64K` · `1M / 512K`)** | `0.471×` (`0.120 → 0.056 ms`) · `0.890×` | 64K 境界ルート安定 | **PASS** |
| **チャンク幅不変性 (`C ∈ {1, 16, 32}`)** | Bit-exact 一致・多重度保存一致 | 同一コアロジック適用 | **PASS** |
| **SDPA / Softcap $`+\log m`$ 数値誤差** | `1.43e-6` / `1.55e-6` | Live 全有限値 | **PASS** |
| **RoPE 位相整合コサイン類似度** | `1.0000` *(Naive 平均: `0.8445`)* | NoPE 層（恒等写像） | **PASS** |
| **Revoked 記憶漏洩 / フォイル棄権** | `0%` 漏洩 / 棄権 `True` | `0%` 漏洩 / 棄権 `True` | **PASS** |

#### 2. WikiText-2 TEST 言語モデリング PPL 恒等性 & 強制粗視化耐性（`G5-1` / `G5-3`）

| モデル | 評価条件 | 適用前 Teacher PPL | Noesis-Halo PPL | `ΔPPL (all)` | `ΔPPL (late)` | KL 発散 | Top-1 一致 | 固定 GPU / Host |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | `T=2048` O1-Std (`C=8, K=512`) | `8.1284` | **`8.1273`** | **`-0.013%`** | `+0.040%` | `0.00107` | `98.29%` | `48.0 / 548.0 MiB` |
| **`Qwen2.5-1.5B`** | `T=4096` O1-Std (`C=4, K=512`) | `7.6535` | `7.6615` | `+0.104%` | `+0.041%` | `0.00160` | `98.17%` | `48.0 / 548.0 MiB` |
| **`Qwen2.5-1.5B`** | 強制粗視化 `T=4096` (`N_R=32`) | `7.6535` *(K=0: `+3.117%`)* | **`7.6914`** | **`+0.495%`** | `+0.562%` | `0.00653` | `97.22%` | `48.0 / 116.0 MiB` |
| **`Qwen2.5-3B-Instruct`** | `T=2048` O1-Std (`C=8, K=512`) | `7.6748` | **`7.6686`** | **`-0.081%`** | **`-0.087%`** | `0.00101` | `98.52%` | `61.9 / 704.2 MiB` |
| **`Qwen2.5-3B-Instruct`** | `T=4096` O1-Std (`C=4, K=512`) | `7.1315` | **`7.1350`** | **`+0.050%`** | `+0.053%` | `0.00170` | `98.07%` | `61.9 / 704.2 MiB` |
| **`Qwen2.5-3B-Instruct`** | 強制粗視化 `T=4096` (`N_R=32`) | `7.1315` *(K=0: `+3.449%`)* | **`7.1779`** | **`+0.652%`** | `+0.857%` | `0.00787` | `97.22%` | `61.9 / 148.6 MiB` |
| **`Muse-Glimmer-30B`** | `T=2048` O1-Std (`C=8, K=512`) | `7.3179` | **`7.3164`** | **`-0.021%`** | **`-0.133%`** | `0.00056` | **`99.17%`** | `101.2 / 312.9 MiB` |
| **`Muse-Glimmer-30B`** | `T=2048` O1-Std (`C=4, K=512`) | `7.3179` | **`7.3187`** | **`+0.011%`** | **`-0.069%`** | `0.00054` | **`99.19%`** | `101.2 / 312.9 MiB` |
| **`Muse-Glimmer-30B`** | `T=4096` O1-Std (`C=4, K=512`)† | `6.9011` | **`6.9041`** | **`+0.044%`** | **`-0.010%`** | `0.00147` | **`98.68%`** | `101.2 / 323.0 MiB` |
| **`Muse-Glimmer-30B`** | 強制粗視化 `T=4096` (`N_R=32`)† | `6.9011` *(K=0: `+2.332%`)* | **`6.9436`** | **`+0.617%`** | `+0.756%` | `0.00373` | `97.66%` | `101.2 / 83.7 MiB` |

#### 3. 64K / 1M 精密想起・敵対的棄権（`G5-2` / `G5-3`）

| モデル・コンテキスト長 | S-NIAH | Multi-Needle | Active Revision | Paraphrased QA | 敵対的棄権 (AdvAbst) | ΔGPU / ΔHost | 処理速度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B` · 64K** | **`5/5`** | **`3/3`** | `0/1` *(漏洩なし)* | **`1/1`** | **`4/4`** *(漏洩 0)* | `0 B / 0 B` | `2,766 tok/s` |
| **`Qwen2.5-3B` · 64K** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(漏洩 0)* | `0 B / 0 B` | `2,204 tok/s` |
| **`Qwen2.5-1.5B` · 1M** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(漏洩 0)* | `0 B / 0 B` | `2,507 tok/s` |
| **`Qwen2.5-3B` · 1M** | `4/5` *(1 桁ズレ)* | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(漏洩 0)* | `0 B / 0 B` | `2,051 tok/s` |
| **`Muse-30B-INT4` · 64K** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(漏洩 0)* | `0 B / 0 B` | `223.0 tok/s` |
| **全 5 ラン合計** | **`24/25 (96%)`** | **`15/15 (100%)`** | **`4/5 (80%)`** | **`5/5 (100%)`** | **`20/20 (100%)`** | **`0 B / 0 B`** | — |

#### 4. 完全対称 Chat 評価・長期対話・未見 OOD 64K 監査（`Qwen2.5-3B-Instruct`）

| スイート / プロトコル | 問題数 / 平均長 | 通常 `Full-KV` (O(T)) | 通常 `Bounded K=0` | **標準 Noesis-Halo (`TBCR_Base`)** | 備考・境界 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **対称 Chat: LME Dev32** | `32` / `2.3K tok` | `78.12%` Bidir (`75.0%` Strict) | `9.38%` | **`81.25%` Bidir (`78.12%` Strict)** | **Full-KV 超え**, 誤棄権 `0/32` |
| **対称 Chat: LME Blind Holdout32** | `32` / `3.0K tok` | **`90.62%`** (`29/32`) | `25.00%` (`8/32`) | **`87.50%`** (`28/32`) | 1 問差の近恒等, 誤棄権 `0/32` |
| **対称 Chat: LME-S Blind Haystack** | `6` / `7.7K tok` | `16.67%` Bidir (`0.0%` Strict, F1 `0.213`) | `0.00%` (F1 `0.186`) | **`16.67%` Bidir (`16.67%` Strict, F1 `0.259`)** | Full-KV 同等〜上回り |
| **対称 Chat: Blind LoCoMo** | `50 QA / 15 Adv` (`11.6K`) | **`26.0%`** (F1 `0.236`, 非漏洩 `11/15`) | `2.0%` (`0/15`) | `12.0%` (F1 `0.139`, 非漏洩 `14/15`) | 明確な残課題（ゲート発火 `0/15`） |
| **Raw 補完: Blind Holdout32 / `>100 MiB` 時系列** | `32` / `16` (`4.8K–8.9K`) | Holdout `50.0%` | Holdout `18.8%` / 時系列 `6.25%` | Holdout `34.4–37.5%` / 時系列 `6.25%` | 冒頭指示退避＋多ホップ集計がボトルネック |
| **32K 連続 6 ターン対話 (`G5-D Suite B`)** | `6` / `33.4K tok` | Native KV `1,173.3 MiB` | — | **`5/6 PASS`** (GPU `61.9M`, `18.9×`) | T2–T6 合格、T1 初期コードのみ過棄権 |
| **未見 OOD 64K 監査 (`eval_ood_64k`)** | `65.5K tok` 新規設問 | OOM | 窓外 `0%` | Recall@512 **100%** / コード `60%` / 散文 **`80%`** / コード棄権 **`100%`** / **NL 棄権ゲート `0%`** | NL 敵対棄権・暗黙上書き (`50%`) 改善パッチ実装済（CPU `9/9 PASS`） |

#### 5. C++17 ネイティブ実装（`llama.cpp-noesis` 連携）

PyTorch 参照実装と数理・不変条件を同期した外部依存ゼロの C++17 コア（`include/llama-noesis-halo.h`, `src/llama-noesis-halo.cpp`, `tests/test-noesis-halo.cpp`）を `Altena-Works/llama.cpp-noesis` および `Altena-Works/Noesis-Halo/cpp/` へ整備済みです。SafeTensors O(1) シークローダは `2.95 GiB` モデルから **`1.07 ms`** で読込を完了し、Python↔C++ 射影最大絶対誤差 **`3.28e-7`** を達成しています。

---

## 既知の限界と今後の開発項目

1. **複数セッション集計・時系列推論（Blind LoCoMo `12%` vs `26%`, `G5-D Suite A 6.25%`）**: `K=512` の疎選択枠では単一〜数箇所の根拠回収は高精度ですが、会話全体を通した回数集計・時系列順序推論には構造的ギャップが残ります。
2. **純粋自然文の敵対的棄権と暗黙上書き**: OOD 監査で見つかった自然文敵対棄権ゲート未発火（`0/4`）と暗黙上書き（`50%`）について、`tbcr_o1_controller.py` / `bounded_dict.py` に自然文固有主語の反事実スワップ棄権（`nl_counterfactual_swap`）を実装し CPU 単体テスト `9/9 PASS` まで完了済みです。GPU 実機での OOD 64K / Blind LoCoMo 再計測を次ステップで実施します。
3. **軽微な残課題**: `Qwen2.5-1.5B` `T=4096` PPL（`+0.104%`）、`1.5B 64K` Active Revision（`0/1`, 漏洩 0）、`3B 1M sniah_02` 1 桁ズレ（`482→488`）、Raw 補完時の先頭システム指示退避（固定 System-Prefix 保護で対応予定）。

---

## ライセンスと配布先

- **コード・仕様書・C++17 コア**: [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo) — `MITNC-1.0` (`LicenseRef-MITNC-1.0`)
- **C++ / GGUF 推論エンジン**: [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis) — `MITNC-1.0` (`LicenseRef-MITNC-1.0`、上流 `llama.cpp` コードは原 `MIT` 保持)
- **30B INT4 Retrofit バンドル（v2 最新）**: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2)（v1: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo)、上流 30B 重みは 0-bit 無改変・`Apache-2.0` および `USAGE_POLICY.md` 保持） · [`Q4_K GGUF (14.61 GiB)`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF)

---

## 追記：500M トークン実ページ全件検証・FP64 Cody-Waite RoPE・GPU KV Epoch Rebase（2026-12-27）

ネイティブ C++17 コア（`cpp/src/llama-noesis-halo.cpp`）および [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis) において、1M トークン以降の超長期ホライズン（500M トークン）における 3 つの物理障壁を解消・実測検証しました。

![Noesis-Halo v2 500M Horizon & FP64 RoPE Verification](assets/summary_noesis_halo_v2_500m_performance.png)

1. **Tier-XL (`64×`) & W-TinyLFU 優先度減衰（選択的 O(1) 記憶）**:
   - `stress-noesis-halo-500m.cpp` により、スキップ一切なしの連続 **`31,250,000` ページ（実 `500,000,000` トークン）** を `O1-Std` 構成で投入（`0.967 Mtok/s`, `516.98 s`）。
   - **Host 増分 `Δ0 B`**（OS RSS `13.09 MiB`）・W-TinyLFU 半減 `1,907` 回・`Tier-XL` `953.7` 周・雑談/一過性ノイズ `15,624,986` 頁自動淘汰ののち、**`18/18` プローブ全問 PASS**（`P0` 指示 `4/4`、`P1` 用語 `4/4`、Active Revision `2/2`、敵対棄権 `6/6`、不可逆破棄 `2/2`）。
   - *注*: これは全 5 億トークンの均等可逆圧縮（`< 1 B/tok` は情報理論的に不可能）ではなく、重要事実を `Tier-D` へ高精度 KV で逐語保護しつつノイズを淘汰・粗視化する選択的 O(1) 記憶です。
2. **FP64 Cody-Waite RoPE（CPU & CUDA）**:
   - 標準 FP32 RoPE は $`2^{24}`$ トークン超で隣接位置の ULP が潰れ、500M トークン時点で連続 32 位置が `2/32` 通りへ崩壊（`max_cos_err = 1.999`）します。
   - `ggml/src/ggml-cpu/ops.cpp`・`ggml/src/ggml-cuda/rope.cu`・`llama-noesis-halo.cpp` を FP64 位相＋2 項 Cody-Waite $`2\pi`$ 剰余へ置換し、500M および 2.5B トークン往復位相誤差 `< 1e-4`・連続 32 位置 `32/32` 一意を検証しました。
3. **実機 30B `Q4_K` GPU KV Epoch Rebase（RTX 4080）**:
   - 論理位置と物理 KV 座標を分離する GPU KV Epoch Rebase（`seq_rm` / `seq_pos_max` 座標変換含む）を実装し、`Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-Q4_K.gguf`（`-c 2560`, `-ngl 99`, `LLAMA_NOESIS_HALO_EPOCH_TRIGGER=8192`）でマルチターン接頭辞再利用（`cache_n = 10,781 → 14,457`）および 3 連続 Epoch Rebase（`delta = 3248 → 6704 → 9856`）をエラーゼロ・VRAM 完全一定（`15,274 MiB`, **`Δ0 MiB`**）で完走しました。
