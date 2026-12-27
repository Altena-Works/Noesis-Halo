# Noesis-Halo v2 Technical Report: Strict Total-O(1) KV-Cache and Hierarchical Memory Architecture for Frozen Pretrained LLMs

**English** · [日本語](technical_report_ja.md)

**Publication Date**: December 27, 2026 (v2 update / v1 initial draft: December 25, 2026)  
**Author**: Altena Works  
**Target Repositories**: [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo) (v1 archive: [`tag/v1`](https://github.com/Altena-Works/Noesis-Halo/tree/v1)) / [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis)  
**Target Model Bundles**: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2) (v1: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo))  
**License**: MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`; upstream base weights remain 0-bit unchanged under `Apache-2.0` etc.)

---

## Major v2 Updates (Baseline / v1 / v2 Measured Comparison)

Noesis-Halo v2 introduces the 6+1 typed bounded dictionary, natural-language counterfactual-swap abstention, legacy code protection, forced-coarsening order fix, integrated Topic Gist Encoder, and Thinking Guard—substantially resolving the primary limitations identified in v1:

- **64K Long-Context Recall & Adversarial Abstention (`Qwen2.5-3B-Instruct`)**: `NL Adversarial Abstention Gate 0% → 100%`, `NL Adversarial No-Leak 0% → 100%`, `NL Implicit Revision 50% → 100%`, `NL Prose 64K Recall 80% → 100%`, and `Code 64K Generation 60% → 80%` (`Recall@512 = 100%`, stale leak `0%`).
- **0.5B → 4B 6-Model Progressive Scaling (16K + 100-Page Flood)**: **v2 `47/48 (97.9%)`** (adversarial gate abstention `12/12 = 100%`), substantially outperforming `Full-KV O(T)` at `39/48 (81.2%)` and achieving `100% (8/8)` on 5 of 6 models.
- **42.2K 6-Turn Continuous Dialogue & Temporal QA**: 42.2K 6-turn continuous dialogue **`6/6 PASS`** (`v1 5/6`, `Full-KV 1,482.8 MiB → GPU 61.9 MiB / 23.9×`, `Δ0 B`), and long temporal QA `12.50%` (`2×` v1's `6.25%`).
- **Long-Dialogue QA Benchmarks (`Qwen2.5-3B-Instruct`)**: LongMemEval (Holdout) **`90.62%` (`29/32`, `+3.1 pt`)**, LongMemEval-S **`50.0%` (`F1 0.4268 > Full-KV 0.2209`)**, LoCoMo **`18.0%` (`+6.0 pt`, `F1 0.2476 > Full-KV 0.2256`)**, with `0/64` false abstentions across all LongMemEval queries.
- **`Muse-Glimmer-1.5-30B-INT4` v2 (Single 16 GB RTX 5070 Ti)**: WikiText-2 `T=2048 Chunk=8 -0.011%`, `T=2048 Chunk=4 +0.003%`, `T=4096 Chunk=4 +0.028%`, Forced 4× compression `+0.483%` (`-79%` error vs. `Sliding Window +2.332%`), and 64K streaming recall (Topic Gist ON) **`14/14 PASS`** (`213.7 tok/s`, GPU `101.2M` / Host `301.5M`, `Δ0 B`, 0-bit SHA-256 verified).

![Noesis-Halo Baseline / v1 / v2 Comprehensive Comparison](assets/comparison_baseline_v1_v2.png)

![Noesis-Halo v2 0.5B-4B Progressive Scaling](assets/v2_progressive_scaling_6plus1.png)

![Muse-Glimmer-1.5-30B-INT4 Standard vs. Noesis-Halo v2 Benchmark](assets/benchmark_muse_glimmer_30b_comparison.png)

---

## Highlights

Noesis-Halo is a hierarchical memory architecture that retrofits existing pretrained Large Language Models (LLMs) **without modifying a single bit of model weights (0-bit frozen, zero inference-time gradients)**, bounding **GPU VRAM, Host RAM, disk spill, and per-step retrieval compute to strict constants O(1)** even beyond 1 million tokens (1M) and up to 500 million tokens (500M). This report presents direct comparisons conducted on a single consumer 16 GB GPU (RTX 5070 Ti) between **standard base LLMs (`Full-KV` O(T) / `Bounded K=0`) and standard Noesis-Halo (`O1-Std` / `TBCR_Base`)**.

1. **Up to 598× GPU KV Reduction at 1M Tokens with Strictly Proven 0-Byte Growth**  
   Standard Transformers (`Full-KV` O(T)) require 13–36 GiB of GPU VRAM at 1M tokens and immediately OOM on 16 GB GPUs. With Noesis-Halo attached, the GPU KV working desk is fixed at **`48.0 MiB` (1.5B, 598× reduction), `61.9 MiB` (3B, 595× reduction), and `101.2 MiB` (30B INT4, 132× reduction)**, with verified **`0 B` GPU growth, `0 B` Host RAM growth, `0 B` disk spill, and `0.471×` retrieval latency ratio (`1M / 64K`)** across the entire `4K → 1M` span.
2. **Near-Identity WikiText-2 PPL (±0.1% Class) with 0-Bit Unchanged Weights**  
   At `T=2048`, all three models match or slightly improve upon pre-retrofit Full-KV (`1.5B: -0.013%`, `3B: -0.081%`, `30B: -0.021%`); at `T=4096`, deltas remain `3B: +0.050%`, `30B: +0.044%`, and `1.5B: +0.104%` (Top-1 token agreement `98.07–99.19%`). Under forced coarsening compared against the same fixed-window baseline (`Bounded K=0`), ΔPPL error is reduced by **`74–84%`**.
3. **30B INT4 64K 100% PASS (Including Active Revision) & 20/20 (100%) Adversarial Abstention across 64K–1M**  
   On a single 16 GB GPU, `Muse-Glimmer-1.5-30B-INT4` 64K streaming achieves 100% PASS across S-NIAH `5/5`, Multi-Needle `3/3`, **Active Revision `1/1` (`0` stale leaks)**, Paraphrased QA `1/1`, and Adversarial Abstention `4/4` (`223.0 tok/s`, ΔGPU/Host `0 B`). Across all 5 runs (`1.5B / 3B / 30B`), totals reach `20/20` adversarial abstention, `15/15` Multi-Needle, `5/5` Paraphrased QA, and `24/25` S-NIAH.
4. **Symmetric-Prompt Chat Evaluation: Near-Parity on LongMemEval (Holdout32 `87.5%` vs. `90.6%`) and Transparent Boundary Analysis**  
   Under strictly symmetric prompt placement on `Qwen2.5-3B-Instruct`, Noesis-Halo (`TBCR_Base`) achieves **Dev32 `81.25%` (exceeding Full-KV `78.12%`)**, **Blind Holdout32 `87.50%` (1 question behind Full-KV `90.62%`, `+62.5 pt` over `K=0`)**, and **Blind LME-S `16.67%` (`F1 0.259 > Full-KV 0.213`)**. Simultaneously, anti-benchmaxing audits explicitly surfaced remaining gaps on Blind LoCoMo multi-session QA (`12.0%` vs. Full-KV `26.0%`) and code-free natural-language adversarial abstention (v1 OOD audit `0/4`), leading directly to the v2 counterfactual-swap abstention and implicit revision upgrades reported in the v2 summary above.

### Table 1: Standard Base Models (`Full-KV` / `Bounded K=0`) vs. Standard Noesis-Halo (`O1-Std` / `TBCR_Base`) Overview

| Evaluation Axis | Target Models | Standard (`Full-KV` / `K=0`) | **Standard Noesis-Halo (`O1-Std`)** | Attainment & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **1M GPU KV Capacity** | `1.5B` / `3B` / `30B` | `28G` / `36G` / `13G` *(OOM)* | **`48.0M` / `61.9M` / `101.2M`** | **`598×` / `595×` / `132×` reduction** (`0 B` growth) |
| **1M Fixed Host RAM / Disk** | `1.5B` / `3B` / `30B` | Cannot fit on GPU *(O(T) growth)* | **`548M` / `704M` / `300–313M` / `0 B`** | Post-init growth **`0 B`** (RSS Δ `+0.50 MiB`) |
| **WikiText-2 PPL (`T=2048`)** | `1.5B` / `3B` / `30B` | `8.128` / `7.675` / `7.318` | **`8.127` / `7.669` / `7.316`** | ΔPPL **`-0.013%` / `-0.081%` / `-0.021%`** |
| **WikiText-2 PPL (`T=4096`)** | `1.5B` / `3B` / `30B` | `7.654` / `7.132` / `6.901` | **`7.662` / `7.135` / `6.904`**† | ΔPPL **`+0.104%` / `+0.050%` / `+0.044%`**† |
| **Forced Coarsening PPL (`T=4096`)** | `1.5B` / `3B` / `30B` | `+3.12%` / `+3.45%` / `+2.33%` *(K=0)* | **`+0.495%` / `+0.652%` / `+0.617%`**† | **`-74% to -84%`** ΔPPL error vs. fixed window |
| **64K / 1M Exact Recall (5 runs)** | `1.5B` / `3B` / `30B` | 1M: OOM / `K=0`: `0%` out-of-window | **30B 64K 100% · Adv `20/20` · Multi `15/15`** | S-NIAH `24/25` · Rev `4/5` · Para `5/5` |
| **Symmetric Chat: LME Dev32** | `Qwen2.5-3B-Instruct` | `78.12%` Bidir *(`K=0: 9.38%`)* | **`81.25%` Bidir** *(Strict `78.12%`)* | **Exceeds Full-KV** (`+3.1 pt`, `0` false abstentions) |
| **Symmetric Chat: LME Blind Holdout32** | `Qwen2.5-3B-Instruct` | **`90.62%`** *(`29/32`, `K=0: 25.0%`)* | **`87.50%`** *(`28/32`, `0` false abstentions)* | **Near-parity with Full-KV** (1-question gap, `+62.5 pt` vs. `K=0`) |
| **Symmetric Chat: LME-S Haystack** | `Qwen2.5-3B-Instruct` | `16.67%` Bidir *(F1 `0.213`)* | **`16.67%` Bidir** *(Strict `16.67%`, F1 `0.259`)* | **Matches / exceeds Full-KV** |
| **Symmetric Chat: Blind LoCoMo** | `Qwen2.5-3B-Instruct` | **`26.0%`** *(Adv no-leak `11/15`)* | `12.0%` *(`K=0: 2.0%`, no-leak `14/15`)* | `6×` higher than `K=0`, ~half of Full-KV (improved to `18.0%` in v2) |
| **32K Continuous Dialogue GPU Mem** | `Qwen2.5-3B-Instruct` | `1,173.3 MiB` *(O(T) Raw KV)* | **`61.9 MiB`** *(+0 B)* | **`18.9×` reduction**, 6-turn audit `5/6 PASS` (`6/6` at 42.2K in v2) |
| **Backbone Weights & Short-Context Identity** | All models | Reference (original model) | **`0-bit` unchanged / `T≤1024` `0-bit` exact** | All shard SHA-256 hashes verified |

*Note on Table 1: All figures are first-party measurements on a single RTX 5070 Ti (16 GB VRAM). †30B `T=4096` (`+0.044%`) and forced coarsening (`+0.617%`) are from archived v2.1 runs (`gate5_3_muse_glimmer_30b_v21_backup.json`); 30B `T=2048`, `T=4096 K=0`, and 64K 100% PASS are from `gate5_3_muse_glimmer_30b.json` (and further improved to `T=4096 +0.028%`, forced 4× `+0.483%` in v2).*

![Figure 1: Noesis-Halo 5-Tier Strict Total-O(1) Architecture](assets/architecture_noesis_halo_v2.png)

*Figure 1: Structural specification of the 5-tier Noesis-Halo architecture (measurement-independent diagram). Shows the roles and data paths of Tier-0 (fixed GPU working desk), Tier-1 (Host `R/M/L/D` hierarchical coarsening pyramid), Tier-2 (pure-RAM 8-way bounded identifier dictionary + 2-bit belief states), Tier-2.5 (causal episode gist bank + optional SafeTensors topic projection), Tier-3 (CSR / 6-stage TBCR boundary controller), and the zero-dependency C++17 native core.*

---

## Introduction

Standard Transformer-based LLMs store Key-Value (KV) states linearly in sequence length $`T`$, causing both GPU memory consumption and attention compute to grow as O(T) per token. When operating 3B–30B parameter models on consumer 16 GB GPUs, continuous sessions spanning hundreds of thousands of tokens rapidly fail with out-of-memory (OOM) errors. Conversely, naive sliding-window eviction (`Bounded K=0`) discards entities, instructions, and decisions the instant they leave the active window.

**Noesis-Halo** is a **Strict Total-O(1) hierarchical memory architecture** designed to resolve this trade-off with **zero retraining, 0-bit unchanged weights, and zero inference-time gradients**. It attaches cleanly to existing pretrained models—including Dense Transformers, Hybrid SWA-Global, NoPE, Attention Softcap, and INT4 quantized out-of-core models—strictly via read-only hooks and the standard `Cache` interface.

This report organizes primary empirical evidence showing how close standard Noesis-Halo (`O1-Std` / `TBCR_Base`) comes to full-context base LLMs (`Full-KV` / `Bounded K=0`), alongside the exact boundaries that remain open.

---

## Summary of Key Results

### 1. Strict O(1) Bounds Across GPU, Host RAM, Disk, and Retrieval Time

**Strict Total-O(1)** means that as input length $`T`$ extends from 4K to 1M and beyond, GPU VRAM, CPU Host RAM, disk spill, and per-step retrieval compute all remain strictly fixed at preallocated ceilings with zero byte growth.

While standard `Qwen2.5-3B` exceeds 16 GB VRAM around 455K tokens and reaches 36.0 GiB at 1M, Noesis-Halo stays at a **flat `61.9 MiB` (`0 B` growth)**. Host RAM is likewise fixed at `704.2 MiB` (`548.0 MiB` for `1.5B`, `300.4–312.9 MiB` for `30B`), with OS process RSS changing by only `+0.50 MiB` between 64K and 1M and retrieval latency ratio `1M / 64K = 0.471×` (`0.120 ms → 0.056 ms`), confirming zero linear drift.

### 2. Near-Identity Language Modeling (±0.1% PPL) with 0-Bit Frozen Weights

Evicted KV states are progressively coarsened across three tiers according to recency (raw `1×` → mid-range `4×` → long-range `16×`). Because naive averaging of distant Keys corrupts RoPE phases and collapses attention logits, Noesis-Halo applies **Phase-Aligned FP32 RoPE Ward Coarsening** (rotating subgroups to a shared representative phase before weighted merging) and restores exact softmax denominator mass via **multiplicity bias $`+\log m_c`$** injected through a single shared attention mask scratch buffer.

At `T=2048`, all three models match or slightly beat Full-KV (`1.5B: -0.013%`, `3B: -0.081%`, `30B: -0.021%`); at `T=4096`, deltas remain `30B: +0.044%`, `3B: +0.050%`, and `1.5B: +0.104%` (Top-1 match `98.1–99.2%`). Under forced coarsening stress against identical-window `Bounded K=0`, ΔPPL error drops by **`74–84%`**.

### 3. 30B INT4 64K 100% PASS and 1M Exact Recall + Adversarial Abstention

Coarsening alone softens exact identifiers such as codes, passwords, and entity names. Noesis-Halo isolates deterministically extracted identifiers, numbers, and proper nouns—without an auxiliary LLM—into a pure-RAM fixed hash table (`BoundedIdentifierDict`) and verbatim pin tier (`Tier-D`), paired with **2-bit belief states (`Active / Superseded / Revoked`)**.

Across all five `1.5B`, `3B` (64K / 1M), and `30B INT4` (64K) runs, Noesis-Halo achieves **`20/20 (100%)` adversarial abstention on nonexistent codes/entities (`0` hallucinated leaks)**, `15/15 (100%)` Multi-Needle, and `5/5 (100%)` Paraphrased QA. With continuation-page and `Tier-D` Superseded propagation enabled, **`Muse-Glimmer-1.5-30B-INT4` 64K passes 100% of probes including Active Revision `1/1` (`0` stale leaks)** on a single 16 GB GPU (`223.0 tok/s`, ΔMem `0 B`).

### 4. Symmetric Chat Evaluation on LongMemEval and Anti-Benchmaxing OOD / LoCoMo Audits

Under strictly symmetric prompt templates across `Full-KV`, `Bounded K=0`, and `TBCR_Base` (`Qwen2.5-3B-Instruct`):
- **LongMemEval Dev32 (`2.3K tok`)**: `TBCR_Base` **`81.25%` Bidir (`78.12%` Strict)** vs. `Full-KV` `78.12%` (`75.00%`), `Bounded K=0` `9.38%` (`0` false abstentions).
- **LongMemEval Blind Holdout32 (`3.0K tok`, unseen)**: `TBCR_Base` **`87.50%` (`28/32`)** vs. `Full-KV` `90.62%` (`29/32`), `Bounded K=0` `25.00%` (`0` false abstentions) — upgraded to **`90.62%` (`29/32`)** in v2.
- **LongMemEval-S Blind Haystack (`7.7K tok`)**: `TBCR_Base` **`16.67%` (`Strict 16.67%`, F1 `0.259`)** vs. `Full-KV` `16.67%` (`Strict 0.00%`, F1 `0.213`), `K=0` `0.00%` — upgraded to **`50.0%` (`F1 0.4268`)** in v2.
- **33.4K 6-Turn Continuous Dialogue (`G5-D Suite B`)**: Compresses Native KV `1,173.3 MiB` to **`61.9 MiB` (`18.9×` reduction, `Δ=0 B`)** with `5/6` PASS in v1 and **`6/6 PASS` at 42.2K (`23.9×`)** in v2.

Meanwhile, strict anti-benchmaxing audits initially revealed two clear v1 gaps:
1. **Blind LoCoMo Multi-Session QA (`11.6K tok, 50 queries`)**: v1 `TBCR_Base 12.0%` (F1 `0.139`) vs. `Full-KV 26.0%` (F1 `0.236`); v2 raised this to **`18.0%`** and surpassed Full-KV on F1 (`0.2476` vs. `0.2256`).
2. **Code-Free Pure Natural-Language OOD 64K Adversarial Abstention & Implicit Revision**: In v1's OOD 64K audit (`eval_ood_64k_recall_and_adv.json`), retrieval `Recall@512` was already **100%** (code gen `60%`, prose gen `80%`, code abstain `100%`), but pure-NL adversarial gate firing was `0/4` (`1/4` no-leak) and implicit revision without explicit markers was `50%`. Introducing `nl_counterfactual_swap` and implicit-revision detection in v2 lifted both to **`100%`** on live GPU OOD 64K evaluation.

---

## Technical Details

### System & Model Specification

| Component | Specification |
| :--- | :--- |
| **Architecture Name** | Noesis-Halo (Strict Total-O(1) 5-Tier Hierarchical Memory Architecture) |
| **Attachment Mechanism** | Read-only hooks + standard `Cache` interface retrofit (`0-bit` unchanged weights, zero inference-time gradients) |
| **Supported Backbones** | Standard Dense Transformers (RoPE / GQA), Hybrid SWA-Global, NoPE, Attention Softcap, Linear/SSM Hybrids, INT4 quantized OOC models |
| **Tier-0 (GPU Working Desk)** | Applied strictly to Global layers: `[Sink(S=4) \| Recall(K=512) \| RecentRing(W=1024)]` + single shared scratch mask (SWA/SSM layers pass through untouched) |
| **Tier-1 (Host KV Pyramid)** | Preallocated $`N_{\text{tot}} = 2{,}048`$ blocks × $`P = 16`$ slots (asymmetric per-channel INT8 Key / per-token INT8 Value): `Tier-R(256, 1×)` → `Tier-M(512, 4×)` → `Tier-L(1024, 16×)` + `Tier-D(256, 1×)` *(+ `Tier-XL 64×` in native C++17 500M core)* |
| **Tier-2 (Bounded Identifier Dict)** | Pure-RAM 8-way set-associative fixed hash table (`16,384` keys × up to 16 postings, `len>=3` + CJK bigrams, generation-stamp O(1) invalidation, 2-bit belief states `Active/Superseded/Revoked`, 6+1 typed Soft Floor in v2) |
| **Tier-2.5 (Episode Gist Bank)** | Fixed `N_ep=256` online causal episodes (centroid, head, tail, trajectory vector + 16 stems + 4 date anchors). Optional SafeTensors lightweight topic projection (`noesis_halo_gist.*`), zero-parameter fallback when absent |
| **Tier-3 (Boundary Controller)** | Continuous-stream zero-lookahead CSR (2-stage Quest upper bound) + turn-boundary 6-stage TBCR (4-channel asymmetric RRF + Gram-Schmidt orthogonal expansion + Dual Abstention Gate + temporal-spread MMR + FP32 RoPE rephasing) |
| **Native Implementation** | Zero-dependency standalone C++17 core (`cpp/include/llama-noesis-halo.h`, `cpp/src/llama-noesis-halo.cpp`) with built-in O(1) SafeTensors seek loader (integrated into `Altena-Works/llama.cpp-noesis`) |

### Per-Model Fixed Memory Budgets (`O1-Std`, `0 B` Growth as T → ∞)

| Model | Global Layer Shape ( $`L_g / H_{kv} / D_h / D`$ ) | Backbone Retraining | Fixed GPU VRAM (KV + Shared Mask) | Fixed Host RAM (`O1-Std`) | Standard O(T) Global KV (@1M) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | `28 / 2 / 128 / 1536` | **0 steps (0-bit)** | `48.0 MiB` | `548.0 MiB` | ~28 GiB |
| **`Qwen2.5-3B-Instruct`** | `36 / 2 / 128 / 2048` | **0 steps (0-bit)** | `61.9 MiB` | `704.2 MiB` | ~36 GiB |
| **`Muse-Glimmer-1.5-30B-INT4`** | `13 / 2 / 128 / 6656` *(+39 SWA)* | **0 steps (0-bit)** | `101.2 MiB` | `300.4–312.9 MiB` | ~13 GiB |

---

### Detailed Evaluation Results

#### 1. Strict Total-O(1) Invariant Audit (`G5-0` / `G5-3`)

| Audit Item | `Qwen2.5-1.5B` (`G5-0`) | `Muse-Glimmer-30B-INT4` (`G5-3`) | Verdict |
| :--- | :---: | :---: | :---: |
| **Backbone Weight SHA-256 Bit Diffs** | `0 bits` | `0 bits` *(all 3 shards)* | **PASS** |
| **Short-Context Identity (`T = 1024`)** | `diff_bits = 0` (`max_abs = 0.0`) | `diff_bits = 0` (`max_abs = 0.0`) | **PASS** |
| **Zero-Lookahead Causality (Future Perturbation)** | `diff_bits = 0` *(future diff `21.94`)* | `diff_bits = 0` *(future diff `18.59`)* | **PASS** |
| **GPU / Host / Disk Growth (`4K → 1M / 64K`)** | **`0 B / 0 B / 0 B`** | **`0 B / 0 B / 0 B`** | **PASS** |
| **Process RSS Growth (`64K → 1M`)** | `+0.50 MiB` (`694.77 → 695.27 MiB`) | Stable through `64K` | **PASS** |
| **Retrieval Latency Ratio (`1M / 64K` · `1M / 512K`)** | `0.471×` (`0.120 → 0.056 ms`) · `0.890×` | Stable at 64K boundaries | **PASS** |
| **Chunk-Width Invariance (`C ∈ {1, 16, 32}`)** | Bit-exact & multiplicity-conserving | Same core logic | **PASS** |
| **SDPA / Softcap $`+\log m`$ Numerical Error** | `1.43e-6` / `1.55e-6` | All live outputs finite | **PASS** |
| **RoPE Phase-Alignment Cosine Similarity** | `1.0000` *(Naive mean: `0.8445`)* | NoPE layers (identity) | **PASS** |
| **Revoked Memory Leak / Foil Abstention** | `0%` leak / Abstain `True` | `0%` leak / Abstain `True` | **PASS** |

#### 2. WikiText-2 TEST Language Modeling PPL Identity & Forced Coarsening Resilience (`G5-1` / `G5-3`)

| Model | Condition | Base Teacher PPL | Noesis-Halo PPL | `ΔPPL (all)` | `ΔPPL (late)` | KL Divergence | Top-1 Match | Fixed GPU / Host |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | `T=2048` O1-Std (`C=8, K=512`) | `8.1284` | **`8.1273`** | **`-0.013%`** | `+0.040%` | `0.00107` | `98.29%` | `48.0 / 548.0 MiB` |
| **`Qwen2.5-1.5B`** | `T=4096` O1-Std (`C=4, K=512`) | `7.6535` | `7.6615` | `+0.104%` | `+0.041%` | `0.00160` | `98.17%` | `48.0 / 548.0 MiB` |
| **`Qwen2.5-1.5B`** | Forced Coarsen `T=4096` (`N_R=32`) | `7.6535` *(K=0: `+3.117%`)* | **`7.6914`** | **`+0.495%`** | `+0.562%` | `0.00653` | `97.22%` | `48.0 / 116.0 MiB` |
| **`Qwen2.5-3B-Instruct`** | `T=2048` O1-Std (`C=8, K=512`) | `7.6748` | **`7.6686`** | **`-0.081%`** | **`-0.087%`** | `0.00101` | `98.52%` | `61.9 / 704.2 MiB` |
| **`Qwen2.5-3B-Instruct`** | `T=4096` O1-Std (`C=4, K=512`) | `7.1315` | **`7.1350`** | **`+0.050%`** | `+0.053%` | `0.00170` | `98.07%` | `61.9 / 704.2 MiB` |
| **`Qwen2.5-3B-Instruct`** | Forced Coarsen `T=4096` (`N_R=32`) | `7.1315` *(K=0: `+3.449%`)* | **`7.1779`** | **`+0.652%`** | `+0.857%` | `0.00787` | `97.22%` | `61.9 / 148.6 MiB` |
| **`Muse-Glimmer-30B`** | `T=2048` O1-Std (`C=8, K=512`) | `7.3179` | **`7.3164`** | **`-0.021%`** | **`-0.133%`** | `0.00056` | **`99.17%`** | `101.2 / 312.9 MiB` |
| **`Muse-Glimmer-30B`** | `T=2048` O1-Std (`C=4, K=512`) | `7.3179` | **`7.3187`** | **`+0.011%`** | **`-0.069%`** | `0.00054` | **`99.19%`** | `101.2 / 312.9 MiB` |
| **`Muse-Glimmer-30B`** | `T=4096` O1-Std (`C=4, K=512`)† | `6.9011` | **`6.9041`** | **`+0.044%`** | **`-0.010%`** | `0.00147` | **`98.68%`** | `101.2 / 323.0 MiB` |
| **`Muse-Glimmer-30B`** | Forced Coarsen `T=4096` (`N_R=32`)† | `6.9011` *(K=0: `+2.332%`)* | **`6.9436`** | **`+0.617%`** | `+0.756%` | `0.00373` | `97.66%` | `101.2 / 83.7 MiB` |

#### 3. 64K / 1M Exact Recall & Adversarial Abstention (`G5-2` / `G5-3`)

| Model & Context Length | S-NIAH | Multi-Needle | Active Revision | Paraphrased QA | Adversarial Abstention (AdvAbst) | ΔGPU / ΔHost | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B` · 64K** | **`5/5`** | **`3/3`** | `0/1` *(no leak)* | **`1/1`** | **`4/4`** *(0 leaks)* | `0 B / 0 B` | `2,766 tok/s` |
| **`Qwen2.5-3B` · 64K** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(0 leaks)* | `0 B / 0 B` | `2,204 tok/s` |
| **`Qwen2.5-1.5B` · 1M** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(0 leaks)* | `0 B / 0 B` | `2,507 tok/s` |
| **`Qwen2.5-3B` · 1M** | `4/5` *(1-digit slip)* | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(0 leaks)* | `0 B / 0 B` | `2,051 tok/s` |
| **`Muse-30B-INT4` · 64K** | **`5/5`** | **`3/3`** | **`1/1 (PASS)`** | **`1/1`** | **`4/4`** *(0 leaks)* | `0 B / 0 B` | `223.0 tok/s` |
| **Total Across 5 Runs** | **`24/25 (96%)`** | **`15/15 (100%)`** | **`4/5 (80%)`** | **`5/5 (100%)`** | **`20/20 (100%)`** | **`0 B / 0 B`** | — |

#### 4. Symmetric Chat Evaluation, Long Dialogue & Unseen OOD 64K Audit (`Qwen2.5-3B-Instruct`)

| Suite / Protocol | Queries / Mean Len | Standard `Full-KV` (O(T)) | Standard `Bounded K=0` | **Standard Noesis-Halo (`TBCR_Base`)** | Notes & Boundaries |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Symmetric Chat: LME Dev32** | `32` / `2.3K tok` | `78.12%` Bidir (`75.0%` Strict) | `9.38%` | **`81.25%` Bidir (`78.12%` Strict)** | **Exceeds Full-KV**, `0/32` false abstentions |
| **Symmetric Chat: LME Blind Holdout32** | `32` / `3.0K tok` | **`90.62%`** (`29/32`) | `25.00%` (`8/32`) | **`87.50%`** (`28/32`) | 1-question gap (`90.62%` in v2), `0/32` false abstentions |
| **Symmetric Chat: LME-S Blind Haystack** | `6` / `7.7K tok` | `16.67%` Bidir (`0.0%` Strict, F1 `0.213`) | `0.00%` (F1 `0.186`) | **`16.67%` Bidir (`16.67%` Strict, F1 `0.259`)** | Matches/exceeds Full-KV (`50.0%`, F1 `0.4268` in v2) |
| **Symmetric Chat: Blind LoCoMo** | `50 QA / 15 Adv` (`11.6K`) | **`26.0%`** (F1 `0.236`, no-leak `11/15`) | `2.0%` (`0/15`) | `12.0%` (F1 `0.139`, no-leak `14/15`) | Open boundary (`18.0%`, F1 `0.2476` in v2) |
| **Raw Completion: Blind Holdout32 / `>100 MiB` Temporal** | `32` / `16` (`4.8K–8.9K`) | Holdout `50.0%` | Holdout `18.8%` / Temporal `6.25%` | Holdout `34.4–37.5%` / Temporal `6.25%` | Prefix eviction + multi-hop aggregation (`12.50%` temporal in v2) |
| **32K 6-Turn Continuous Dialogue (`G5-D Suite B`)** | `6` / `33.4K tok` | Native KV `1,173.3 MiB` | — | **`5/6 PASS`** (GPU `61.9M`, `18.9×`) | T2–T6 PASS (`6/6 PASS` at 42.2K in v2) |
| **Unseen OOD 64K Audit (`eval_ood_64k`)** | `65.5K tok` fresh probes | OOM | `0%` out-of-window | Recall@512 **100%** / Code `60%` / Prose **`80%`** / Code Abstain **`100%`** / **NL Gate `0%`** | Resolved in v2: NL Abstain **`100%`**, NL Implicit Revision **`100%`**, Prose **`100%`**, Code **`80%`** |

#### 5. Native C++17 Implementation (`llama.cpp-noesis` Integration)

A zero-dependency C++17 core synchronized with the PyTorch reference math and hard invariants (`include/llama-noesis-halo.h`, `src/llama-noesis-halo.cpp`, `tests/test-noesis-halo.cpp`) is maintained in both `Altena-Works/llama.cpp-noesis` and `Altena-Works/Noesis-Halo/cpp/`. The built-in O(1) SafeTensors seek loader loads the topic gist tensors from a `2.95 GiB` model file in **`1.07 ms`** with **`3.28e-7`** max absolute Python↔C++ projection error.

---

## Known Limitations & Future Roadmap

1. **Multi-Session Aggregation & Temporal Reasoning (`LoCoMo v1 12% → v2 18%` vs. `Full-KV 24–26%`, long temporal QA `12.5%`)**: While sparse `K=512` recall recovers localized facts with high precision and v2 surpasses Full-KV on LoCoMo F1 (`0.2476` vs. `0.2256`), exact-match counting and global chronological ordering across many dispersed sessions still have headroom.
2. **Natural-Language Adversarial Abstention & Implicit Revision**: The v1 OOD gaps (`0/4` NL abstention, `50%` implicit revision) were addressed in v2 via `nl_counterfactual_swap` and implicit-update detection in `tbcr_o1_controller.py` / `bounded_dict.py`, reaching **`100%`** on live GPU OOD 64K evaluation.
3. **Minor Residual Items**: `Qwen2.5-1.5B` `T=4096` PPL (`+0.104–0.113%`, `late +0.041–0.053%`), `1.5B 64K` Active Revision (`0/1`, `0` stale leak), `3B 1M sniah_02` 1-digit slip (`482→488`), and `64K Code Gen` (`80%` with `Recall@512 = 100%`) reflect small base-model generation margins rather than retrieval failure.

---

## Licensing & Distribution

- **Code, Specifications & C++17 Core**: [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo) — `MITNC-1.0` (`LicenseRef-MITNC-1.0`)
- **C++ / GGUF Inference Engine**: [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis) — `MITNC-1.0` (`LicenseRef-MITNC-1.0`; upstream `llama.cpp` files retain original `MIT`)
- **30B INT4 Retrofit Bundle (v2 Latest)**: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2) (v1: [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo); upstream 30B weights remain 0-bit unchanged under `Apache-2.0` and `USAGE_POLICY.md`) · [`Q4_K GGUF (14.61 GiB)`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF)

---

## Addendum: Exhaustive 500M-Token Page Verification, FP64 Cody-Waite RoPE & GPU KV Epoch Rebase (December 27, 2026)

In the native C++17 core (`cpp/src/llama-noesis-halo.cpp`) and [`Altena-Works/llama.cpp-noesis`](https://github.com/Altena-Works/llama.cpp-noesis), we resolved and empirically verified three physical barriers along the ultra-long horizon past 1M tokens up to **500M tokens**:

![Noesis-Halo v2 500M Horizon & FP64 RoPE Verification](assets/summary_noesis_halo_v2_500m_performance.png)

1. **Tier-XL (`64×`) & W-TinyLFU Priority Decay (Selective O(1) Memory)**:
   - Using `stress-noesis-halo-500m.cpp`, we streamed **`31,250,000` consecutive actual pages (`500,000,000` tokens, zero skip)** through the `O1-Std` engine (`0.967 Mtok/s`, `516.98 s`).
   - With **`Δ0 B` host memory growth** (`13.09 MiB` OS RSS), `1,907` W-TinyLFU halving epochs, `953.7` `Tier-XL` wraps, and `15,624,986` casual/transient pages automatically pruned, all **`18/18` end-of-stream probes passed** (`P0` directives `4/4`, `P1` domain terms `4/4`, Active Revision `2/2`, Adversarial Abstention `6/6`, Irreversible Revocation `2/2`).
   - *Clarification*: This is **selective O(1) retention + hierarchical coarsening**, not lossless uniform compression of all 500M tokens (which is information-theoretically impossible at `< 1 B/tok`). High-priority directives, identifiers, and latest revisions are pinned verbatim in `Tier-D` at full KV fidelity while low-priority filler and background prose are actively pruned or coarsened.
2. **FP64 Cody-Waite RoPE (CPU & CUDA)**:
   - Standard FP32 RoPE loses single-token ULP resolution past $`2^{24}`$ tokens; at 500M tokens, 32 consecutive positions collapse to only `2/32` distinct states (`max_cos_err = 1.999`).
   - Replacing phase arithmetic in `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/rope.cu`, and `llama-noesis-halo.cpp` with FP64 phase + 2-term Cody-Waite $`2\pi`$ reduction achieves `< 1e-4` round-trip phase error at both 500M and 2.5B tokens and restores `32/32` unique consecutive positions.
3. **Live 30B `Q4_K` GPU KV Epoch Rebase (RTX 4080)**:
   - Implemented GPU KV Epoch Rebase separating logical positions from physical KV coordinates (including `seq_rm` / `seq_pos_max` translation).
   - Verified live on `Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-Q4_K.gguf` (`-c 2560`, `-ngl 99`, `LLAMA_NOESIS_HALO_EPOCH_TRIGGER=8192`) across multi-turn prefix reuse (`cache_n = 10,781 → 14,457`) and 3 consecutive Epoch Rebases (`delta = 3248 → 6704 → 9856`) with zero errors and flat VRAM (`15,274 MiB`, **`Δ0 MiB`**).
