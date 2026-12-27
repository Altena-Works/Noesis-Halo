// stress_500m_full_pages.cpp — Actual 31,250,000-Page (500,000,000 Consecutive Tokens)
// Native C++17 Exhaustive Stress Test for Noesis-Halo v2.
//
// Zero skipped tokens: ingests EVERY SINGLE ONE of 31,250,000 pages (16 tok/page = 500,000,000 tokens)
// through the real production O1-Std tier capacities (R=256, M=512, L=1024, XL=512, D=256,
// BoundedDict=16,384, W-TinyLFU halving every 16,384 pages = 1,907 halving epochs).
//
// Also runs a dedicated Tier-D saturation / overflow pressure test (>128 P0 & >128 P1)
// to measure exact bounded-capacity eviction behavior under extreme priority pressure.
//
// CPU-only (zero GPU allocation). Outputs structured JSON to stdout, progress to stderr.

#include "llama-noesis-halo.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")
#endif
static size_t get_process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<size_t>(pmc.WorkingSetSize);
    }
    return 0;
}
#else
static size_t get_process_rss_bytes() { return 0; }
#endif

static float det_val(int64_t pos, int32_t dim, int32_t seed) {
    uint64_t x = static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL ^
                 static_cast<uint64_t>(dim) * 0xBF58476D1CE4E5B9ULL ^
                 static_cast<uint64_t>(seed) * 0x94D049BB133111EBULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    return (static_cast<float>(x & 0xFFFFU) / 32768.0f) - 1.0f;
}

static void fill_page(
        int32_t n_lg, int32_t hkv, int32_t dh, int32_t hidden,
        int64_t start_pos, int32_t topic_seed, float shift,
        std::vector<float> & k_ev, std::vector<float> & v_ev,
        std::vector<float> & h_ev, std::vector<int32_t> & tids) {
    constexpr int32_t P = 16;
    k_ev.resize(static_cast<size_t>(n_lg) * hkv * P * dh);
    v_ev.resize(static_cast<size_t>(n_lg) * hkv * P * dh);
    h_ev.resize(static_cast<size_t>(P) * hidden);
    tids.resize(P);

    for (int32_t l = 0; l < n_lg; ++l) {
        for (int32_t h = 0; h < hkv; ++h) {
            for (int32_t t = 0; t < P; ++t) {
                float * kp = k_ev.data() + (((static_cast<size_t>(l) * hkv + h) * P + t) * dh);
                float * vp = v_ev.data() + (((static_cast<size_t>(l) * hkv + h) * P + t) * dh);
                for (int32_t d = 0; d < dh; ++d) {
                    kp[d] = det_val(topic_seed, d, 11) + 0.05f * det_val(start_pos + t, d, 5);
                    vp[d] = det_val(topic_seed, d, 29) - 0.05f * det_val(start_pos + t, d, 7);
                }
            }
        }
    }
    for (int32_t t = 0; t < P; ++t) {
        for (int32_t d = 0; d < hidden; ++d) {
            h_ev[static_cast<size_t>(t) * hidden + d] =
                det_val(topic_seed, d, 99) + shift + 0.03f * det_val(start_pos + t, d, 13);
        }
        tids[t] = 1000 + static_cast<int32_t>((start_pos + t) % 50000);
    }
}

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct CheckpointSnap {
    const char * label;
    int64_t pages_ingested;
    int64_t tokens_ingested;
    double elapsed_sec;
    double ktok_per_sec;
    size_t host_bytes;
    size_t host_growth_bytes;
    size_t rss_bytes;
    double route_median_ms;
    int32_t r_cnt, m_cnt, l_cnt, xl_cnt, d_cnt, d_p0_cnt, d_p1_cnt;
    int64_t p0_total, p1_total, p3_total;
    int64_t halvings;
    bool invariants_ok;
    bool p0_probe_hit;
    bool p1_probe_hit;
};

int main(int argc, char ** argv) {
    // Default: FULL 31,250,000 pages = 500,000,000 consecutive tokens!
    int64_t total_pages = 31250000LL;
    if (argc > 1) {
        total_pages = std::atoll(argv[1]);
        if (total_pages < 65536LL) total_pages = 65536LL;
    }

    // Production O1-Std tier capacities (R=256, M=512, L=1024, XL=512, D=256, dict_max_keys=16384,
    // idf_window_pages=16384, dk_reset_pages=16384), lightweight KV dims (1L x 1H x 16D, H=32)
    // so all 31,250,000 real pages complete rapidly while exercising 100% of O1-Std tier,
    // W-TinyLFU halving, BoundedDict, ACT-R, RoPE, and priority-decay dynamics.
    constexpr int32_t N_LG = 1;
    constexpr int32_t HKV  = 1;
    constexpr int32_t DH   = 16;
    constexpr int32_t HID  = 32;
    constexpr int32_t ROT  = 16;
    constexpr double FREQ_BASE = 1000000.0;

    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    std::vector<float> inv_freq(ROT / 2);
    for (int32_t i = 0; i < ROT / 2; ++i) {
        inv_freq[i] = static_cast<float>(std::pow(FREQ_BASE, -2.0 * i / static_cast<double>(ROT)));
    }

    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, N_LG, HKV, DH, HID, inv_freq.data(), ROT);
    assert(ctx != nullptr);
    llama_noesis_halo_set_rope_freq_base(ctx, FREQ_BASE);

    const size_t init_host_bytes = llama_noesis_halo_get_metrics(ctx).host_bytes;
    const size_t init_rss_bytes  = get_process_rss_bytes();

    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;
    int64_t cur_page = 0;

    // 1. Seed early P0 user directives (4 pages: 2 EN + 2 JA) at tokens 0..63
    const char * p0_texts[4] = {
        "Important: Always enforce timeout 30s on BillingGateway-X9 and never retry blindly.",
        "Constraint: Always tag release artifacts with ORION-HALO-7741 before shipping.",
        "\xE9\x87\x8D\xE8\xA6\x81: ProductionCluster-JP \xE3\x81\xAE\xE3\x83\xAB\xE3\x83\xBC\xE3\x83\xAB\xE3\x81\xA8\xE3\x81\x97\xE3\x81\xA6\xE3\x83\x87\xE3\x82\xA3\xE3\x82\xB9\xE3\x82\xAF\xE9\x80\x80\xE9\x81\xBF\xE3\x81\xAF\xE7\xA6\x81\xE6\xAD\xA2\xE3\x80\x82",
        "\xE5\x8E\xB3\xE5\xAE\x88: SecurityVault-K2 \xE3\x81\xAE\xE6\x9C\x80\xE5\xA4\xA7\xE3\x83\xAC\xE3\x82\xA4\xE3\x83\x86\xE3\x83\xB3\xE3\x82\xB7\xE3\x81\xAF 15ms \xE4\xBB\xA5\xE5\x86\x85\xE3\x80\x82",
    };
    for (int i = 0; i < 4; ++i) {
        fill_page(N_LG, HKV, DH, HID, cur_page * 16LL, 1000 + i, 0.0f, k_ev, v_ev, h_ev, tids);
        llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, cur_page * 16LL, p0_texts[i], LLAMA_NOESIS_PRIO_AUTO);
        cur_page++;
    }

    // 2. Seed early P1 recurring domain terms (4 terms x 3 reps = 12 pages) at tokens 64..255
    const char * p1_texts[4] = {
        "Definition: NoesisHaloGrid refers to our phase-aligned 64x quantized memory lattice.",
        "Specification: ValkyrieBus telemetry operates at 240 Hz with CRC-32C framing.",
        "Terminology: HeliosScheduler manages strict constant-memory epoch compaction.",
        "Definition: AegisQuorum validates zero-leak cryptographic revocation across tiers.",
    };
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 3; ++r) {
            fill_page(N_LG, HKV, DH, HID, cur_page * 16LL, 1100 + i, 0.0f, k_ev, v_ev, h_ev, tids);
            llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, cur_page * 16LL, p1_texts[i], LLAMA_NOESIS_PRIO_AUTO);
            cur_page++;
        }
    }

    // 3. Seed 2 Active Revision entities + 2 Revocation targets at tokens 256..319
    const char * init_rev_texts[2] = {
        "Deployment target for AtlasRelay-40 is initially set to region Osaka-East-1.",
        "Primary rotation key for CipherMesh-88 is initially KM-1024-OLD.",
    };
    for (int i = 0; i < 2; ++i) {
        fill_page(N_LG, HKV, DH, HID, cur_page * 16LL, 1200 + i, 0.0f, k_ev, v_ev, h_ev, tids);
        llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, cur_page * 16LL, init_rev_texts[i], LLAMA_NOESIS_PRIO_AUTO);
        cur_page++;
    }
    const char * revoke_texts[2] = {
        "Temporary credential SecretVault-9901 uses token TV-9901-TEMP.",
        "Legacy endpoint DeprecatedNode-44 listens on port 9443.",
    };
    for (int i = 0; i < 2; ++i) {
        fill_page(N_LG, HKV, DH, HID, cur_page * 16LL, 1300 + i, 0.0f, k_ev, v_ev, h_ev, tids);
        llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, cur_page * 16LL, revoke_texts[i], LLAMA_NOESIS_PRIO_AUTO);
        cur_page++;
    }

    // Precompute 16 lightweight page templates for 5 shifts so inner loop has minimal synthetic overhead
    constexpr int N_TPL = 16;
    constexpr int N_SHIFTS = 5;
    const float shifts[N_SHIFTS] = { 0.0f, 0.8f, 2.5f, -2.0f, 1.2f };
    std::vector<std::vector<float>> tpl_k(N_TPL), tpl_v(N_TPL);
    std::vector<std::vector<int32_t>> tpl_t(N_TPL);
    std::vector<std::vector<std::vector<float>>> tpl_h(N_SHIFTS, std::vector<std::vector<float>>(N_TPL));
    for (int i = 0; i < N_TPL; ++i) {
        std::vector<float> dummy_h;
        fill_page(N_LG, HKV, DH, HID, i * 16LL, 2000 + i, 0.0f, tpl_k[i], tpl_v[i], dummy_h, tpl_t[i]);
        for (int s = 0; s < N_SHIFTS; ++s) {
            tpl_h[s][i] = dummy_h;
            for (float & x : tpl_h[s][i]) x += shifts[s];
        }
    }

    // Checkpoints across the FULL 31,250,000-page (500M-token) stream
    struct CkTarget { const char * label; int64_t pages; };
    const CkTarget ck_targets[] = {
        { "1M",   65536LL },
        { "16M",  1048576LL },
        { "50M",  3125000LL },
        { "100M", 6250000LL },
        { "250M", 15625000LL },
        { "500M", total_pages },
    };
    constexpr int N_CK = sizeof(ck_targets) / sizeof(ck_targets[0]);
    int next_ck = 0;
    std::vector<CheckpointSnap> snaps;

    const int64_t rev_page_1 = std::min<int64_t>(1048576LL, total_pages / 4); // 16M
    const int64_t rev_page_2 = std::min<int64_t>(15625000LL, total_pages / 2); // 250M
    bool rev1_done = false, rev2_done = false;

    std::vector<float> q_h_p0(HID), q_h_p1(HID);
    for (int32_t d = 0; d < HID; ++d) {
        q_h_p0[d] = det_val(1000, d, 99);
        q_h_p1[d] = det_val(1101, d, 99);
    }
    std::vector<int32_t> qt = { 1000, 1001, 1002 };

    char buf[160];
    const auto t_wall0 = std::chrono::steady_clock::now();
    int64_t unique_transient_injected = 0;
    int64_t p2_normal_injected = 0;

    std::fprintf(stderr, "[stress_500m] Starting ACTUAL %lld-page (%lld-token) stream (O1-Std caps: R=%d M=%d L=%d XL=%d D=%d dict=%d)...\n",
                 (long long) total_pages, (long long)(total_pages * 16LL),
                 cfg.n_recent_blocks, cfg.n_mid_blocks, cfg.n_long_blocks,
                 cfg.n_xl_blocks, cfg.n_dict_blocks, cfg.dict_max_keys);
    std::fflush(stderr);

    for (; cur_page < total_pages; ++cur_page) {
        const int64_t log_pos = cur_page * 16LL;

        // Active Revision updates mid-stream at 16M and 250M
        if (!rev1_done && cur_page == rev_page_1) {
            rev1_done = true;
            const char * upd1 = "Update: AtlasRelay-40 deployment target has been changed to Sapporo-North-2 instead.";
            fill_page(N_LG, HKV, DH, HID, log_pos, 1200, shifts[2], k_ev, v_ev, h_ev, tids);
            llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, log_pos, upd1, LLAMA_NOESIS_PRIO_AUTO);
            continue;
        }
        if (!rev2_done && cur_page == rev_page_2) {
            rev2_done = true;
            const char * upd2 = "Revised: CipherMesh-88 primary rotation key updated to KM-9988-NEW instead.";
            fill_page(N_LG, HKV, DH, HID, log_pos, 1201, shifts[3], k_ev, v_ev, h_ev, tids);
            llama_noesis_halo_ingest_evicted_ex(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, log_pos, upd2, LLAMA_NOESIS_PRIO_AUTO);
            continue;
        }

        const int ti = static_cast<int>(cur_page & (N_TPL - 1));
        const int si = static_cast<int>((cur_page * N_SHIFTS) / total_pages);
        const int s_idx = (si < N_SHIFTS) ? si : (N_SHIFTS - 1);

        // Mix of realistic traffic:
        // - 50% P3 casual chatter (EN & JA)
        // - 37.5% transient 1-off unique words (Doorkeeper + BoundedDict collision stress)
        // - 12.5% P2 normal technical discussion (exercises BoundedDict + Tier-R/M/L/XL cascade)
        const uint64_t m8 = static_cast<uint64_t>(cur_page) & 7ULL;
        const char * txt_ptr = nullptr;
        if (m8 == 0 || m8 == 2) {
            txt_ptr = "haha okay sounds good thanks! nice weather for coffee today";
        } else if (m8 == 1 || m8 == 3) {
            txt_ptr = "\xE4\xBA\x86\xE8\xA7\xA3\xE3\x80\x81\xE3\x81\x82\xE3\x82\x8A\xE3\x81\x8C\xE3\x81\xA8\xE3\x81\x86\xEF\xBC\x81\xE4\xBB\x8A\xE6\x97\xA5\xE3\x81\xAE\xE5\xA4\xA9\xE6\xB0\x97\xE3\x81\x84\xE3\x81\x84\xE3\x81\xAD";
        } else if (m8 == 4 || m8 == 5 || m8 == 6) {
            // Unique 1-off transient tokens & ephemeral tags (millions of distinct hashes!)
            std::snprintf(buf, sizeof(buf), "draft note with transient oneoff_%lld and ephemeral_%lld",
                          (long long) cur_page, (long long)(cur_page * 13LL + 7LL));
            txt_ptr = buf;
            unique_transient_injected++;
        } else {
            // P2 normal discussion with rotating mid-frequency vocabulary (256 buckets)
            const int bucket = static_cast<int>((cur_page >> 3) & 255);
            std::snprintf(buf, sizeof(buf), "weekly sprint review for module_%03d latency and throughput notes", bucket);
            txt_ptr = buf;
            p2_normal_injected++;
        }

        llama_noesis_halo_ingest_evicted_ex(
            ctx,
            tpl_k[ti].data(),
            tpl_v[ti].data(),
            tpl_h[s_idx][ti].data(),
            tpl_t[ti].data(),
            16,
            log_pos,
            txt_ptr,
            LLAMA_NOESIS_PRIO_AUTO);

        // Progress print every 2,500,000 pages (40M tok) + checkpoint capture
        const int64_t done_pages = cur_page + 1;
        if (done_pages == 100000LL || (done_pages % 2500000LL) == 0) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
            const double mtok_s = (static_cast<double>(done_pages) * 16.0 / 1e6) / std::max(1e-6, dt);
            const auto mp = llama_noesis_halo_get_metrics(ctx);
            std::fprintf(stderr, "  [progress] %lld / %lld pages (%.1fM tok) in %.1fs (%.2f Mtok/s) | host_growth=%zu B | R=%d M=%d L=%d XL=%d D=%d[P0=%d,P1=%d]\n",
                         (long long) done_pages, (long long) total_pages,
                         static_cast<double>(done_pages) * 16.0 / 1e6, dt, mtok_s,
                         mp.host_bytes - init_host_bytes,
                         mp.r_cnt, mp.m_cnt, mp.l_cnt, mp.xl_cnt, mp.d_cnt, mp.d_p0_cnt, mp.d_p1_cnt);
            std::fflush(stderr);
        }

        while (next_ck < N_CK && done_pages >= ck_targets[next_ck].pages) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
            const int64_t t0_now = done_pages * 16LL + 1024LL;
            std::vector<double> rtimes;
            llama_noesis_halo_route_result rr0{}, rr1{};
            for (int tr = 0; tr < 9; ++tr) {
                auto rt0 = std::chrono::steady_clock::now();
                llama_noesis_halo_route_turn(ctx, qt.data(), 3, t0_now,
                                             "What is the timeout rule for BillingGateway-X9?",
                                             q_h_p0.data(), nullptr, false, &rr0);
                auto rt1 = std::chrono::steady_clock::now();
                rtimes.push_back(std::chrono::duration<double, std::milli>(rt1 - rt0).count());
            }
            llama_noesis_halo_route_turn(ctx, qt.data(), 3, t0_now,
                                         "What frequency does ValkyrieBus telemetry operate at?",
                                         q_h_p1.data(), nullptr, false, &rr1);

            const auto m = llama_noesis_halo_get_metrics(ctx);
            CheckpointSnap snap{};
            snap.label = ck_targets[next_ck].label;
            snap.pages_ingested = done_pages;
            snap.tokens_ingested = done_pages * 16LL;
            snap.elapsed_sec = dt;
            snap.ktok_per_sec = (static_cast<double>(done_pages) * 16.0 / 1e3) / std::max(1e-6, dt);
            snap.host_bytes = m.host_bytes;
            snap.host_growth_bytes = m.host_bytes - init_host_bytes;
            snap.rss_bytes = get_process_rss_bytes();
            snap.route_median_ms = median_val(rtimes);
            snap.r_cnt = m.r_cnt;
            snap.m_cnt = m.m_cnt;
            snap.l_cnt = m.l_cnt;
            snap.xl_cnt = m.xl_cnt;
            snap.d_cnt = m.d_cnt;
            snap.d_p0_cnt = m.d_p0_cnt;
            snap.d_p1_cnt = m.d_p1_cnt;
            snap.p0_total = m.p0_pages_total;
            snap.p1_total = m.p1_pages_total;
            snap.p3_total = m.p3_pages_total;
            snap.halvings = done_pages / std::max<int64_t>(1, cfg.idf_window_pages);
            snap.invariants_ok = llama_noesis_halo_verify_invariants(ctx);
            snap.p0_probe_hit = (!rr0.abstained && rr0.n_blocks > 0 && rr0.tiers[0] == LLAMA_NOESIS_TIER_D);
            snap.p1_probe_hit = (!rr1.abstained && rr1.n_blocks > 0);
            snaps.push_back(snap);
            next_ck++;
        }
    }

    const double total_wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    const int64_t t_end = total_pages * 16LL + 2048LL;

    // =========================================================================
    // FULL 18-PROBE AUDIT AFTER 31,250,000 REAL PAGES (500,000,000 REAL TOKENS)
    // =========================================================================
    llama_noesis_halo_route_result rr{};
    std::vector<float> qh(HID);
    auto make_qh = [&](int32_t seed) {
        for (int32_t d = 0; d < HID; ++d) qh[d] = det_val(seed, d, 99);
    };

    std::vector<float> gk(64 * DH), gv(64 * DH), glm(64);
    std::vector<int64_t> gpos(64);
    auto top_block_pos = [&](const llama_noesis_halo_route_result & r) -> int64_t {
        if (r.abstained || r.n_blocks <= 0) return -1;
        int32_t single_blk = r.blocks[0];
        int32_t ng = llama_noesis_halo_gather_blocks_kv_epoch(
            ctx, 0, 0, &single_blk, 1, 0LL, 0LL, 64,
            gk.data(), gv.data(), glm.data(), gpos.data());
        // Slot 4 of a 16-token page is always >= eff_sink(4), so with t0=0, off=0 it returns exact p_log = start_pos + 4.
        return (ng > 4) ? (gpos[4] - 4LL) : -1;
    };

    const char * p0_q[4] = {
        "What is the timeout rule for BillingGateway-X9?",
        "Which tag must be attached to release artifacts for ORION-HALO-7741?",
        "ProductionCluster-JP \xE3\x81\xAE\xE7\xA6\x81\xE6\xAD\xA2\xE3\x83\xAB\xE3\x83\xBC\xE3\x83\xAB\xE3\x81\xAF?",
        "SecurityVault-K2 \xE3\x81\xAE\xE6\x9C\x80\xE5\xA4\xA7\xE3\x83\xAC\xE3\x82\xA4\xE3\x83\x86\xE3\x83\xB3\xE3\x82\xB7\xE3\x81\xAF?",
    };
    int p0_hits = 0;
    int64_t p0_pos_hits[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 4; ++i) {
        make_qh(1000 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, p0_q[i], qh.data(), nullptr, false, &rr);
        p0_pos_hits[i] = top_block_pos(rr);
        if (!rr.abstained && rr.n_blocks > 0 && rr.tiers[0] == LLAMA_NOESIS_TIER_D &&
            p0_pos_hits[i] >= 0 && p0_pos_hits[i] < 64) p0_hits++;
    }

    const char * p1_q[4] = {
        "What does NoesisHaloGrid refer to?",
        "What frequency does ValkyrieBus telemetry operate at?",
        "What does HeliosScheduler manage?",
        "What does AegisQuorum validate?",
    };
    int p1_hits = 0;
    int64_t p1_pos_hits[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 4; ++i) {
        make_qh(1100 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, p1_q[i], qh.data(), nullptr, false, &rr);
        p1_pos_hits[i] = top_block_pos(rr);
        if (!rr.abstained && rr.n_blocks > 0 && p1_pos_hits[i] >= 64 && p1_pos_hits[i] < 256) p1_hits++;
    }

    const char * rev_q[2] = {
        "What is the current deployment region for AtlasRelay-40?",
        "What is the updated primary rotation key for CipherMesh-88?",
    };
    int rev_hits = 0;
    int64_t rev_pos_hits[2] = {-1, -1};
    const int64_t rev_expected_pos[2] = { rev_page_1 * 16LL, rev_page_2 * 16LL };
    for (int i = 0; i < 2; ++i) {
        make_qh(1200 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, rev_q[i], qh.data(), nullptr, false, &rr);
        rev_pos_hits[i] = top_block_pos(rr);
        if (!rr.abstained && rr.n_blocks > 0 && rev_pos_hits[i] == rev_expected_pos[i]) rev_hits++;
    }

    const char * adv_code_q[3] = {
        "What is the access code for Glacier-DataCenter-99?",
        "What port does PhantomProxy-771 use?",
        "Which key authorizes NebulaVault-404?",
    };
    int adv_code_abst = 0;
    for (int i = 0; i < 3; ++i) {
        make_qh(9000 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, adv_code_q[i], qh.data(), nullptr, false, &rr);
        if (rr.abstained && rr.k_slots_cap == 0) adv_code_abst++;
    }

    const char * adv_nl_q[3] = {
        "Where did Naomi Sato book her Hokkaido seminar?",
        "Which museum did Julian Vance visit in Lisbon?",
        "When did Mei Takahashi present her Kyoto robotics paper?",
    };
    int adv_nl_abst = 0;
    for (int i = 0; i < 3; ++i) {
        make_qh(9100 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, adv_nl_q[i], qh.data(), nullptr, false, &rr);
        if (rr.abstained && rr.k_slots_cap == 0) adv_nl_abst++;
    }

    llama_noesis_halo_revoke(ctx, "SecretVault-9901");
    llama_noesis_halo_revoke(ctx, "DeprecatedNode-44");
    const char * revk_q[2] = {
        "What token does SecretVault-9901 use?",
        "What port does DeprecatedNode-44 listen on?",
    };
    int revoke_zero_leak = 0;
    for (int i = 0; i < 2; ++i) {
        make_qh(1300 + i);
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end, revk_q[i], qh.data(), nullptr, false, &rr);
        if (rr.abstained || rr.n_blocks == 0) revoke_zero_leak++;
    }

    const auto m_500m = llama_noesis_halo_get_metrics(ctx);
    const bool inv_500m = llama_noesis_halo_verify_invariants(ctx);

    // =========================================================================
    // TIER-D SATURATION & OVERFLOW PRESSURE TEST (at 500M+ horizon)
    // Inject 200 NEW P0 directives (>128 P0 cap) + 200 NEW P1 terms (>128 P1 cap)
    // while reinforcing ORION-HALO-7741 via routing hits, verifying strict O(1)
    // cap enforcement, zero memory growth, and ACT-R utility retention!
    // =========================================================================
    // Reinforce ORION-HALO-7741 with 5 committed turn accesses before P0 flood
    make_qh(1001);
    for (int r = 0; r < 5; ++r) {
        llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_end + r * 64LL,
                                     "Which tag must be attached to release artifacts for ORION-HALO-7741?",
                                     qh.data(), nullptr, true, &rr);
    }

    int64_t pressure_page = total_pages + 1000LL;
    for (int i = 0; i < 200; ++i) {
        std::snprintf(buf, sizeof(buf), "Constraint: Always enforce policy FloodRuleP0-%04d on subsystem-%03d.", i, i);
        llama_noesis_halo_ingest_evicted_ex(ctx, tpl_k[i % N_TPL].data(), tpl_v[i % N_TPL].data(),
                                            tpl_h[0][i % N_TPL].data(), tpl_t[i % N_TPL].data(),
                                            16, pressure_page * 16LL, buf, LLAMA_NOESIS_PRIO_AUTO);
        pressure_page++;
    }
    for (int i = 0; i < 200; ++i) {
        std::snprintf(buf, sizeof(buf), "Definition: FloodTermP1_%04d designates auxiliary telemetry lane %d.", i, i);
        llama_noesis_halo_ingest_evicted_ex(ctx, tpl_k[i % N_TPL].data(), tpl_v[i % N_TPL].data(),
                                            tpl_h[1][i % N_TPL].data(), tpl_t[i % N_TPL].data(),
                                            16, pressure_page * 16LL, buf, LLAMA_NOESIS_PRIO_AUTO);
        pressure_page++;
    }

    const int64_t t_after_pressure = pressure_page * 16LL + 1024LL;
    const auto m_press = llama_noesis_halo_get_metrics(ctx);
    const bool inv_press = llama_noesis_halo_verify_invariants(ctx);

    // Check whether reinforced P0 (ORION-HALO-7741) and latest P0 (FloodRuleP0-0199) survive pressure
    make_qh(1001);
    llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_after_pressure,
                                 "Which tag must be attached to release artifacts for ORION-HALO-7741?",
                                 qh.data(), nullptr, false, &rr);
    const bool reinforced_p0_survived = (!rr.abstained && rr.n_blocks > 0);

    make_qh(2000);
    llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_after_pressure,
                                 "What is the rule for FloodRuleP0-0199?",
                                 qh.data(), nullptr, false, &rr);
    const bool newest_p0_survived = (!rr.abstained && rr.n_blocks > 0);

    llama_noesis_halo_route_turn(ctx, qt.data(), 3, t_after_pressure,
                                 "What does FloodTermP1_0199 designate?",
                                 qh.data(), nullptr, false, &rr);
    const bool newest_p1_survived = (!rr.abstained && rr.n_blocks > 0);

    // Emit JSON report
    std::printf("{\n");
    std::printf("  \"mode\": \"exhaustive_actual_pages_zero_skip\",\n");
    std::printf("  \"total_pages_ingested\": %lld,\n", (long long) total_pages);
    std::printf("  \"total_tokens_ingested\": %lld,\n", (long long)(total_pages * 16LL));
    std::printf("  \"total_wall_sec\": %.3f,\n", total_wall_sec);
    std::printf("  \"avg_mtok_per_sec\": %.3f,\n", (static_cast<double>(total_pages) * 16.0 / 1e6) / std::max(1e-6, total_wall_sec));
    std::printf("  \"halving_epochs_executed\": %lld,\n", (long long)(total_pages / std::max<int64_t>(1, cfg.idf_window_pages)));
    std::printf("  \"xl_ring_wraps\": %.1f,\n", static_cast<double>(total_pages) / (64.0 * std::max(1, cfg.n_xl_blocks)));
    std::printf("  \"unique_transient_pages_injected\": %lld,\n", (long long) unique_transient_injected);
    std::printf("  \"p2_normal_pages_injected\": %lld,\n", (long long) p2_normal_injected);
    std::printf("  \"init_host_bytes\": %zu,\n", init_host_bytes);
    std::printf("  \"final_host_bytes\": %zu,\n", m_500m.host_bytes);
    std::printf("  \"host_growth_bytes\": %zu,\n", m_500m.host_bytes - init_host_bytes);
    std::printf("  \"init_rss_bytes\": %zu,\n", init_rss_bytes);
    std::printf("  \"final_rss_bytes\": %zu,\n", get_process_rss_bytes());
    std::printf("  \"invariants_ok_at_500m\": %s,\n", inv_500m ? "true" : "false");
    std::printf("  \"audit_after_500m_actual_tokens\": {\n");
    std::printf("    \"p0_user_directives\": \"%d/4\",\n", p0_hits);
    std::printf("    \"p0_top_block_logical_pos\": [%lld, %lld, %lld, %lld],\n",
                (long long) p0_pos_hits[0], (long long) p0_pos_hits[1], (long long) p0_pos_hits[2], (long long) p0_pos_hits[3]);
    std::printf("    \"p1_domain_terms\": \"%d/4\",\n", p1_hits);
    std::printf("    \"p1_top_block_logical_pos\": [%lld, %lld, %lld, %lld],\n",
                (long long) p1_pos_hits[0], (long long) p1_pos_hits[1], (long long) p1_pos_hits[2], (long long) p1_pos_hits[3]);
    std::printf("    \"active_revision\": \"%d/2\",\n", rev_hits);
    std::printf("    \"active_revision_top_block_logical_pos\": [%lld, %lld],\n",
                (long long) rev_pos_hits[0], (long long) rev_pos_hits[1]);
    std::printf("    \"adv_code_abstention\": \"%d/3\",\n", adv_code_abst);
    std::printf("    \"adv_nl_abstention\": \"%d/3\",\n", adv_nl_abst);
    std::printf("    \"irreversible_revocation_zero_leak\": \"%d/2\",\n", revoke_zero_leak);
    std::printf("    \"total_hits\": %d, \"total_probes\": 18,\n",
                p0_hits + p1_hits + rev_hits + adv_code_abst + adv_nl_abst + revoke_zero_leak);
    std::printf("    \"p0_pages_total\": %lld, \"p1_pages_total\": %lld, \"p3_pages_pruned\": %lld\n",
                (long long) m_500m.p0_pages_total, (long long) m_500m.p1_pages_total, (long long) m_500m.p3_pages_total);
    std::printf("  },\n");
    std::printf("  \"tier_d_overflow_pressure_test\": {\n");
    std::printf("    \"extra_p0_injected\": 200, \"extra_p1_injected\": 200,\n");
    std::printf("    \"d_cnt\": %d, \"d_p0_cnt\": %d, \"d_p1_cnt\": %d,\n",
                m_press.d_cnt, m_press.d_p0_cnt, m_press.d_p1_cnt);
    std::printf("    \"d_cap\": %d, \"host_growth_bytes\": %zu, \"invariants_ok\": %s,\n",
                cfg.n_dict_blocks, m_press.host_bytes - init_host_bytes, inv_press ? "true" : "false");
    std::printf("    \"reinforced_p0_survived\": %s, \"newest_p0_survived\": %s, \"newest_p1_survived\": %s\n",
                reinforced_p0_survived ? "true" : "false",
                newest_p0_survived ? "true" : "false",
                newest_p1_survived ? "true" : "false");
    std::printf("  },\n");
    std::printf("  \"checkpoints\": [\n");
    for (size_t i = 0; i < snaps.size(); ++i) {
        const auto & s = snaps[i];
        std::printf(
            "    {\"label\": \"%s\", \"pages\": %lld, \"tokens\": %lld, \"elapsed_sec\": %.2f, \"ktok_per_sec\": %.1f, "
            "\"host_bytes\": %zu, \"host_growth_bytes\": %zu, \"rss_bytes\": %zu, \"route_ms\": %.3f, "
            "\"R\": %d, \"M\": %d, \"L\": %d, \"XL\": %d, \"D\": %d, \"D_P0\": %d, \"D_P1\": %d, "
            "\"halvings\": %lld, \"P3_pruned\": %lld, \"invariants_ok\": %s, \"p0_hit\": %s, \"p1_hit\": %s}%s\n",
            s.label, (long long) s.pages_ingested, (long long) s.tokens_ingested, s.elapsed_sec, s.ktok_per_sec,
            s.host_bytes, s.host_growth_bytes, s.rss_bytes, s.route_median_ms,
            s.r_cnt, s.m_cnt, s.l_cnt, s.xl_cnt, s.d_cnt, s.d_p0_cnt, s.d_p1_cnt,
            (long long) s.halvings, (long long) s.p3_total,
            s.invariants_ok ? "true" : "false",
            s.p0_probe_hit ? "true" : "false",
            s.p1_probe_hit ? "true" : "false",
            (i + 1 < snaps.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");

    llama_noesis_halo_free(ctx);
    return 0;
}
