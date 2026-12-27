// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// bench-noesis-halo-latency.cpp — Native C++17 Host Latency Microbenchmark (4K -> 1M tokens)
// Measures per-1K-token host ingestion (INT8 quant + RoPE coarsening + Dict + Gist)
// and per-turn TBCR routing + KV gather latency at exact Qwen2.5-3B and Muse-Glimmer-30B shapes.

#include "llama-noesis-halo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using SteadyClock = std::chrono::steady_clock;

static float det_val(int64_t pos, int32_t dim, int32_t seed) {
    uint64_t x = static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL ^
                 static_cast<uint64_t>(dim) * 0xBF58476D1CE4E5B9ULL ^
                 static_cast<uint64_t>(seed) * 0x94D049BB133111EBULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    return (static_cast<float>(x & 0xFFFFU) / 32768.0f) - 1.0f;
}

static void run_profile(
        const char * name,
        int32_t n_lg,
        int32_t hkv,
        int32_t dh,
        int32_t hidden,
        bool is_nope,
        int64_t max_tokens) {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    if (is_nope) {
        cfg.rephase_recall_beyond = 0;
    }

    std::vector<float> inv_freq(dh / 2);
    for (int32_t i = 0; i < dh / 2; ++i) {
        inv_freq[i] = std::pow(1000000.0f, -2.0f * i / static_cast<float>(dh));
    }

    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(
        &cfg, n_lg, hkv, dh, hidden, is_nope ? nullptr : inv_freq.data(), dh);

    const int32_t P = cfg.page_size; // 16
    std::vector<float> k_ev(static_cast<size_t>(n_lg) * hkv * P * dh);
    std::vector<float> v_ev(static_cast<size_t>(n_lg) * hkv * P * dh);
    std::vector<float> h_ev(static_cast<size_t>(P) * hidden);
    std::vector<int32_t> tids(P);

    for (size_t i = 0; i < k_ev.size(); ++i) k_ev[i] = det_val(static_cast<int64_t>(i), 1, 7);
    for (size_t i = 0; i < v_ev.size(); ++i) v_ev[i] = det_val(static_cast<int64_t>(i), 2, 11);
    for (size_t i = 0; i < h_ev.size(); ++i) h_ev[i] = det_val(static_cast<int64_t>(i), 3, 19);
    for (int32_t i = 0; i < P; ++i) tids[i] = 1000 + i;

    std::vector<float> q_h(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(42, d, 99);
    std::vector<int32_t> q_tids = {1000, 1001, 1002, 1003};

    // Plant one entity page at pos 0
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), P, 0,
        "Registry notice: Facility North-Rack-04 hardware security token serial is HSM-9412-Q7.");

    const int64_t cps[] = {4096, 16384, 65536, 262144, 1048576};
    int cp_idx = 0;
    const int n_cps = static_cast<int>(sizeof(cps) / sizeof(cps[0]));

    std::vector<float> ok(512 * dh), ov(512 * dh), olm(512);
    std::vector<int64_t> opos(512);

    std::printf("  \"%s\": {\n", name);
    std::printf("    \"n_lg\": %d, \"hkv\": %d, \"dh\": %d, \"hidden\": %d, \"host_mib\": %.2f,\n",
                n_lg, hkv, dh, hidden,
                static_cast<double>(llama_noesis_halo_get_metrics(ctx).host_bytes) / (1024.0 * 1024.0));
    std::printf("    \"checkpoints\": [\n");

    double win_ingest_ms = 0.0;
    int64_t win_tokens = 0;
    bool first_cp = true;

    for (int64_t pos = P; pos <= max_tokens; pos += P) {
        auto t0 = SteadyClock::now();
        llama_noesis_halo_ingest_evicted(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), P, pos,
            "Routine operational telemetry log entry nominal status check passed without errors.");
        auto t1 = SteadyClock::now();
        win_ingest_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        win_tokens += P;

        if (cp_idx < n_cps && pos >= cps[cp_idx]) {
            const int64_t cur_T = cps[cp_idx];
            const double ingest_ms_per_1k = win_ingest_ms * (1000.0 / static_cast<double>(win_tokens));

            // Benchmark routing + full all-layer KV gather (10 iterations, median)
            const int reps = 11;
            std::vector<double> route_ms_list, gather_ms_list;
            int32_t last_nblk = 0;
            for (int r = 0; r < reps; ++r) {
                llama_noesis_halo_route_result rr{};
                auto tr0 = SteadyClock::now();
                llama_noesis_halo_route_turn(
                    ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
                    cur_T + 1024,
                    "What is the hardware security token serial for North-Rack-04?",
                    q_h.data(), nullptr, false, &rr);
                auto tr1 = SteadyClock::now();
                last_nblk = rr.n_blocks;

                auto tg0 = SteadyClock::now();
                for (int32_t l = 0; l < n_lg; ++l) {
                    for (int32_t h = 0; h < hkv; ++h) {
                        llama_noesis_halo_gather_blocks_kv(
                            ctx, l, h, rr.blocks, rr.n_blocks, cur_T + 1024, 512,
                            ok.data(), ov.data(), olm.data(), opos.data());
                    }
                }
                auto tg1 = SteadyClock::now();
                if (r > 0) {
                    route_ms_list.push_back(std::chrono::duration<double, std::milli>(tr1 - tr0).count());
                    gather_ms_list.push_back(std::chrono::duration<double, std::milli>(tg1 - tg0).count());
                }
            }
            std::sort(route_ms_list.begin(), route_ms_list.end());
            std::sort(gather_ms_list.begin(), gather_ms_list.end());
            const double med_route = route_ms_list[route_ms_list.size() / 2];
            const double med_gather = gather_ms_list[gather_ms_list.size() / 2];
            auto m = llama_noesis_halo_get_metrics(ctx);

            if (!first_cp) std::printf(",\n");
            first_cp = false;
            std::printf(
                "      {\"tokens\": %lld, \"ingest_ms_per_1k\": %.3f, \"route_ms\": %.4f, "
                "\"gather_all_layers_ms\": %.4f, \"n_blocks\": %d, \"host_bytes\": %zu, "
                "\"R\": %d, \"M\": %d, \"L\": %d, \"D\": %d}",
                static_cast<long long>(cur_T), ingest_ms_per_1k, med_route, med_gather,
                last_nblk, m.host_bytes, m.r_cnt, m.m_cnt, m.l_cnt, m.d_cnt);
            std::fflush(stdout);

            win_ingest_ms = 0.0;
            win_tokens = 0;
            cp_idx++;
            if (cp_idx >= n_cps) break;
        }
    }
    std::printf("\n    ]\n  }");
    llama_noesis_halo_free(ctx);
}

int main() {
    std::printf("{\n");
    run_profile("Qwen2.5-3B-Instruct_Cpp17", 36, 2, 128, 2048, false, 1048576);
    std::printf(",\n");
    run_profile("Muse-Glimmer-30B_Cpp17", 13, 2, 128, 6656, true, 1048576);
    std::printf("\n}\n");
    return 0;
}
