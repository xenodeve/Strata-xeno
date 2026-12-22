// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/prefill.hpp"
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "strata/core/mtp.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/split_plan.hpp"
#include "strata/prefill/kv_stage_plan.hpp"
#include "strata/timeline.hpp"
#include "strata/timeline_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
void warm() {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
size_t q8_row_bytes(int64_t) { return 0; }
void gather_q8_rows(const void*, int64_t, const int32_t*, int64_t, int64_t, void*, void*) {}
void gather_native_group(const uint8_t* const*, int, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t,
                         void*) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
void expert_rows(Context&, const ExpertRows&, void*) {}
void expert_rows_gate_up(Context&, const ExpertRows&, void*) {}
void expert_rows_down(Context&, const ExpertRows&, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
}  // namespace strata::prefill::fused
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace strata::metal_engine {
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
int64_t N = 2560, HC = 4, D = N * HC, LR = 320, K = 10, NE = 512, FF = 640, FF2 = 1280;
int64_t C = 10240, ZV = 6144, HV = 48, NH = 24;

void sync_prefill_geom(const core::ModelGeometry& g, int64_t k_used) {
    N = g.n_embd;
    HC = g.hc;
    D = g.hc_dim();
    LR = g.hc_lr;
    K = k_used;
    NE = g.n_expert;
    FF = g.n_ff;
    FF2 = 2 * g.n_ff;
    HV = g.ssm_v_heads;
    C = g.ssm_conv_channels;
    ZV = g.ssm_value_dim;
    NH = g.n_head;
    PrefillGeom pg;
    pg.N = N; pg.HC = HC; pg.D = D; pg.LR = LR; pg.K = K; pg.NE = NE; pg.FF = FF;
    pg.S = g.ssm_state_size; pg.HK = g.ssm_k_heads; pg.HV = HV; pg.C = C; pg.ZV = ZV;
    pg.NH = NH; pg.NKV = g.n_head_kv; pg.HD = g.head_dim;
    set_prefill_geom(pg);
}
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// #789: a staged chunk (below stream_all_min) keeps STAGE actual transfers ahead and queues the shared expert after the
// routing sync.  Upstream turns it on by default; xeno (merge 0.1.42): OFF by default here - it reschedules the served
// D2x's short prompt parts and has not been measured on them.  STRATA_PREFILL_STREAM_AHEAD=1 arms it (the ABBA arm).
inline bool stream_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PREFILL_STREAM_AHEAD");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 512;           // the arrays; the ring itself is ring_slots(), at most ring_cap()
                                        // (xeno #103: upstream 1024 - its P3 ring, not ported: see ring_cap)
// #119: the split layout's chunk floor (STRATA_PREFILL_SPLIT_MIN, default 2048: was the constant STREAM_ALL_MIN)
inline int64_t split_min() { static const int64_t v = split_min_from(std::getenv("STRATA_PREFILL_SPLIT_MIN")); return v; }
constexpr int MMQ_GROUP = 16;
static_assert(MMQ_GROUP <= mmq::kGatherGroupMax, "one gather_native_group launch must hold an MMQ group");                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// #828: STRATA_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// #1057: the Stager threads wait by sleeping (atomic wait, blocking-sync events) instead of a yield spin.  On Linux the
// spinners starved a pinned host thread (DGX Spark IQ3_S 8K prompt 91 -> 1,222 tok/s with sleeping waits); on Windows
// the 5070 read an 8K Q2_0 prompt 1.2% slower with them (1,469.5 -> 1,452 tok/s, 10 pairs), so they stay spinning
// there.  Same output either way.  STRATA_STAGER_SLEEP=1/0 forces either.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(_WIN32)
        return false;
#else
        return true;
#endif
    }();
    return v;
}
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
int64_t g_stream_min_share = 0;
inline int64_t stream_all_min() {
    static const int64_t env = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    if (env >= 0) return env;
    return g_stream_min_share > 0 ? g_stream_min_share : kStreamAllMinDefault;
}
// STRATA_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share - and only while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): STRATA_PREFILL_CPU_SHARE unset
// behaves as `auto` with STRATA_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// STRATA_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify; the layer split, batch slots and HIP stay off.
bool g_split_layout = false;   // #35 D6 (Prefill::set_split_layout)
bool g_share_default = false;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::atof(e), 0.0, 1.0);
    }();
    return v;
}
// #142: STRATA_SPLIT_ROUTED_MAX - a split chunk below it copies only its routed host experts (0: never)
inline int64_t split_routed_max() {
    static const int64_t v = split_routed_max_from(std::getenv("STRATA_SPLIT_ROUTED_MAX"));
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    // xeno (merge 0.1.42): the default never applies with the split layout (STRATA_PREFILL_EXPERT_SPLIT, the served
    // D2x): it would move the served prompt path's outputs.  STRATA_PREFILL_CPU_SHARE=auto (or x) still turns it on
    return v == -2.0 ? (g_share_default && !g_split_layout ? -1.0 : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// STRATA_PREFILL_CPU_SHARE_MAX (default 3072, at least 1024): with the share on, chunks below it are staged after their
// routing - so they can hand the CPU its share - instead of streaming every expert the cards do not hold.  The share pays
// on chunks up to ~3K tokens, where few tokens route to many of the streamed experts; 1024 keeps the old limit.
inline int64_t cpu_share_max() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX");
        return e ? std::max<int64_t>(kStreamAllMinDefault, (int64_t) std::atoll(e)) : (int64_t) 3072;
    }();
    static const bool explicit_max = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX") != nullptr;
    if (g_share_default && cpu_share_explicit() == -2.0 && !explicit_max) return kStreamAllMinDefault;   // its measured range
    return v;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
std::atomic<bool> g_cpu_pool_busy{false};
double g_pinned_share = 1.0;
// #181 / #183, opt-in (they move outputs): the format the expert split's routed partial crosses the x4 in, back to the
// 5060.  fp32 by default; STRATA_SPLIT_BO=bf16 (or STRATA_SPLIT_BO_BF16=1) halves the bytes (xeno_combine_bf16_parity),
// STRATA_SPLIT_BO=q8 sends uint8 codes per 128-value group with the group's minimum and step (xeno_combine_q8_parity).
// The fp32 copy held 17 % of a 36K read (#179)
enum class BoWire { F32, BF16, Q8 };
BoWire split_bo_wire() {
    static const BoWire v = [] {
        const char* e = std::getenv("STRATA_SPLIT_BO");
        if (e != nullptr && std::strcmp(e, "q8") == 0) return BoWire::Q8;
        if (e != nullptr && std::strcmp(e, "bf16") == 0) return BoWire::BF16;
        // an unknown value is said, not ignored in silence: a run meant as q8 would report fp32's numbers
        if (e != nullptr && *e != 0 && std::strcmp(e, "fp32") != 0)
            std::fprintf(stderr, "strata prefill: STRATA_SPLIT_BO=%s is not bf16, q8 or fp32 - ignored\n",
                         e);
        if (e != nullptr && *e != 0) return BoWire::F32;   // fp32, or an unknown value: the old alias does not override it
        const char* b = std::getenv("STRATA_SPLIT_BO_BF16");
        return b != nullptr && std::atoi(b) != 0 ? BoWire::BF16 : BoWire::F32;
    }();
    return v;
}
// a lane's wire: the switch's format in the split layout, fp32 outside it.  carve() and bytes_needed() both take the
// receive buffer for it right after bo; the lane keeps it (Impl::bo_fmt) beside that buffer
BoWire lane_bo_wire() { return g_split_layout ? split_bo_wire() : BoWire::F32; }
// the bytes of the 4070's routed partial on the wire in format f
size_t bo_wire_bytes(BoWire f, int64_t T) {
    switch (f) {
        case BoWire::F32: return (size_t) (T * N) * 4;
        case BoWire::BF16: return (size_t) (T * N) * 2;
        case BoWire::Q8: return split_q8_bytes(T);
    }
    return 0;
}
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
//
// Those are slots on the pack they were measured on, and a slot is one WHOLE expert blob - a Q2_0 blob is
// 1,382,400 B, so 384 slots is 506 MiB.  On a pack with bigger blobs the same slot count is a different amount of
// memory: 1,912 MiB on Q8_0 (5,222,400 B), which is more than half of an 8 GB card's expert cache and what held
// that card at a 1,024-token chunk when its own buffers would have fitted 6,144.  Measured on the 4-way rig, one
// env var and nothing else: chunk 1,024 -> 6,144, prefill 87 -> 402 tok/s.  So the budget is kept in BYTES and the
// slot count is derived from the pack (`ring_budget_slots`); Q2_0 still resolves to exactly 1024 (fused) and 384,
// so the pack all of this was tuned on does not move.
// #41: the order a layer's experts run in - the row layout, the MMQ groups and both stream plans follow it.  A row's
// bytes do not depend on its group (xeno_moe_layer_cross_arch), so the output does not change (gate 2).
//   STRATA_EXPERT_ORDER=reverse   reverse id order (the gate-2 check)
//   STRATA_EXPERT_ORDER=<file>    a static per-layer order (tests/xeno/perf/make_expert_order.py: mean router rank
//                                 first), which keeps a Dm frontier small (#41: 29.7 % of T*K against 48.9 % in id order)
//   unset                         id order
struct ExpertOrder {
    bool reverse = false;
    int64_t layers = 0, experts = 0;
    std::vector<int32_t> at, pos;   // per layer: position -> expert, expert -> position
};
inline const ExpertOrder& expert_order() {
    static const ExpertOrder o = [] {
        ExpertOrder r;
        const char* e = std::getenv("STRATA_EXPERT_ORDER");
        if (e == nullptr || *e == 0) return r;
        if (std::strcmp(e, "reverse") == 0) { r.reverse = true; return r; }
        std::FILE* f = std::fopen(e, "rb");
        int32_t hdr[3] = {0, 0, 0};
        if (f == nullptr || std::fread(hdr, 4, 3, f) != 3 || hdr[0] != 0x4F585053 || hdr[1] <= 0 || hdr[2] <= 0) {
            std::fprintf(stderr, "strata prefill: STRATA_EXPERT_ORDER=%s is not an expert-order file; id order\n", e);
            if (f) std::fclose(f);
            return r;
        }
        r.layers = hdr[1];
        r.experts = hdr[2];
        // the header must match the file's size before anything is sized from it (a corrupt one would throw here)
        std::fseek(f, 0, SEEK_END);
        const long long bytes = (long long) std::ftell(f);
        std::fseek(f, 12, SEEK_SET);
        if (r.layers > 4096 || r.experts > 65536 || bytes != 12 + 4LL * r.layers * r.experts) {
            std::fprintf(stderr, "strata prefill: STRATA_EXPERT_ORDER=%s: header and size disagree; id order\n", e);
            std::fclose(f);
            return ExpertOrder{};
        }
        r.at.resize((size_t) (r.layers * r.experts));
        r.pos.assign(r.at.size(), -1);
        const bool ok = std::fread(r.at.data(), 4, r.at.size(), f) == r.at.size();
        std::fclose(f);
        for (int64_t l = 0; ok && l < r.layers; ++l)
            for (int64_t i = 0; i < r.experts; ++i) {
                const int32_t x = r.at[(size_t) (l * r.experts + i)];
                if (x >= 0 && x < r.experts) r.pos[(size_t) (l * r.experts + x)] = (int32_t) i;
            }
        for (int32_t v : r.pos)
            if (!ok || v < 0) {   // not a permutation of every layer: never run a partial order
                std::fprintf(stderr, "strata prefill: STRATA_EXPERT_ORDER=%s is not a permutation; id order\n", e);
                return ExpertOrder{};
            }
        std::fprintf(stderr, "strata prefill: expert order from %s (%lld layers x %lld experts)\n", e,
                     (long long) r.layers, (long long) r.experts);
        return r;
    }();
    return o;
}
inline int32_t expert_at(int64_t l, int32_t i, int64_t n_expert) {
    const ExpertOrder& o = expert_order();
    if (o.reverse) return (int32_t) (n_expert - 1 - i);
    if (!o.at.empty() && (l >= o.layers || n_expert != o.experts)) {   // say once that this layer runs in id order
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata prefill: the expert order covers %lld layers x %lld experts; layer %lld "
                                 "(%lld experts) and any like it run in id order\n", (long long) o.layers,
                         (long long) o.experts, (long long) l, (long long) n_expert);
    }
    if (!o.at.empty() && l < o.layers && n_expert == o.experts) return o.at[(size_t) (l * o.experts + i)];
    return i;
}
// an expert's position in that order (n_expert itself: past every expert)
inline int64_t expert_pos(int64_t l, int64_t e, int64_t n_expert) {
    if (e >= n_expert) return e;
    const ExpertOrder& o = expert_order();
    if (o.reverse) return n_expert - 1 - e;
    if (!o.pos.empty() && l < o.layers && n_expert == o.experts) return o.pos[(size_t) (l * o.experts + e)];
    return e;
}
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
int g_ring_budget = 0;
int64_t g_ring_small_max = 0;
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
// (upstream's measurements, not repeated here.)  A native pack's kernels are opt-in (=1): unset, this is false.
// xeno: the fused path's group() and kernels walk the experts in id order against the streamed sequence, so a
// STRATA_EXPERT_ORDER (#41 gate 2) keeps MMQ
inline bool expert_id_order() {
    const ExpertOrder& o = expert_order();
    return !o.reverse && o.at.empty();
}
// xeno: also never the split layout (#35 D6: its one-card ring holds ring_cap(T) < T tokens, and its big chunks run
// their routed experts on the peer card) nor another expert order - so neither the ring nor the buffers grow for a
// fused path that cannot run
inline bool fused_ring() {
    if (g_split_layout || !expert_id_order()) return false;   // xeno; fused::enabled() is read below (upstream)
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    // the Q2_0 pack: fused::enabled().  A native pack: native_supported() alone - it implies enabled() wherever the Q2_0
    // kernels exist, and on gfx12 (the native kernels only) enabled() is false while the native layers do run fused.
    if (!lay.native) return fused::enabled();
    // xeno (merge 0.1.38): ANY layer, as before.  Upstream (220e0e8) asks for EVERY layer because its fused_layout()
    // shrinks the MoE buffers to the fused path's needs and an uncovered layer (Unsloth UD-IQ4_XS's Q8_0 down) then ran
    // MMQ in them and overflowed.  Here moe_bufs keeps MMQ's full size (max of the two, the 0.1.37 merge), so a mixed
    // pack - the served Swift 1.5 IQ2_XS has three IQ1_M layers - keeps the fused kernels on its covered layers.
    static const bool any = [&lay] {
        for (const auto& f : lay.fmt)
            if (fused::native_supported(f.gu_type, f.d_type)) return true;
        return false;
    }();
    return any;
}
// the largest ring: 512 slots.  Upstream takes 1024 with the Q2_0 pack's fused experts, which fit only with P3's smaller
// buffers; the fork keeps MMQ's (moe_bufs), so its ring stays at the 512 the native packs' fused layers were measured at
inline int ring_cap() { return RING_MAX; }
// 0.1.39's ring before the cap: 512 fused (xeno #103; upstream 1024) / 384 pinned, 96 when a large share goes through
// host copies.  One copy for ring_slots and ring_default_slots (#212 review).
inline int pinned_ring_slots() { return g_pinned_share >= 0.9 ? (fused_ring() ? 512 : 384) : 96; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default upstream (#583); STRATA_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It
// moves the prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk),
// so a long prompt's experts are read through a different mix of resident and streamed groups and its bits differ
// from 0.1.39's (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same
// band).  xeno (merge 0.1.42): OFF by default - the served D2x runs --prefill auto, so the byte budget would move its
// ring, its loan and its outputs; STRATA_RING_BYTES=1 is upstream's default (the A/B arm).  The loan's corrected count
// upstream gates on it is the fork's own and always on (bytes_needed).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = std::getenv("STRATA_EMB_REUSE_ACCOUNT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool ring_bytes_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RING_BYTES"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    const int cap = ring_cap();
    return (int) (n <= 0 ? 0 : (n > cap ? cap : n));
}
inline int ring_slots(size_t T) {
    const char* v = std::getenv("STRATA_PREFILL_RING");
#if defined(STRATA_USE_HIP)
    // S6: with the matrix-core attention (the gfx12 default since 148-amd; STRATA_HIP_WMMA=1 or auto elsewhere / forced, on a card that
    // has it) a 96-slot ring: measured with it, 9070 XT 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    static const bool wmma = strata::kernels::qsa_prompt_attn_matrix_cores_requested();
    // (xeno: the split layout's threshold, as below)
    if (!v && g_ring_override <= 0 && wmma)
        return (int64_t) T >= (g_split_layout ? split_min() : stream_all_min()) ? 96 : STAGE;
#endif
    // 0.1.39's ring (fused 512 here - xeno #103: upstream 1024, capped to ring_cap() - / 384 pinned, 96 when a large
    // share goes through host copies), and the #583 byte budget the auto scan chose for chunks past the size 0.1.39's
    // rule would have picked (set_ring_budget; only with STRATA_RING_BYTES=1 in the fork)
    const int pinned_ring = pinned_ring_slots();
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    // xeno #56: the same threshold as `stream_all` - the split layout's split_min() (#119; default 2048: a ring for
    // 1024+ chunks once grew each wave lane's loan by ~0.5 GB for a chunk that could not stream all; at 256 and 512 the
    // served D2x still borrows 2,740 slots, sm119-*.log)
    return (int64_t) T >= (g_split_layout ? split_min() : stream_all_min()) ? big : STAGE;
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
static constexpr int kHandPiecesMax = 16;
static int handoff_pipe_pieces() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HANDOFF_PIPE");
        const int p = e ? std::atoi(e) : 0;
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_pipe_worker() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HANDOFF_PIPE_WORKER"); return !e || std::atoi(e) != 0; }();
    return handoff_pipe_pieces() > 0 && v;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = std::thread([this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
static int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
inline bool hc_upmix() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HC_UPMIX"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in STRATA_PF_HCDOWN=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (strata_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_HCDOWN"); return e && e[0] == '1'; }();
    return v;
}
constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HCD_EXACT"); return e && e[0] == '1'; }();
    return v;
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact(); }
inline bool cvec_fuse() {
    static const bool v = [] { const char* e = std::getenv("STRATA_CVEC_FUSE"); return e && e[0] == '1'; }();
    return v;
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        const char* p = std::getenv("STRATA_PF_PAD"); const char* g = std::getenv("STRATA_PF_GEMM");
        return p && p[0] == '1' && g && g[0] == '1';
    }();
    return v;
}
constexpr int64_t ZV_PAD = 64;

// F-1 (upstream 882bb6d, #42): STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix, and
// no F-2 fusion), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}
// #35 D6: the tokens the one-card stream ring is sized for: every chunk, or in a full split only the chunks below
// split_min() (a bigger one streams nothing here: its routed experts run on the peer card or, #133, from this card's
// cache).  The MoE buffers themselves hold the chunk: a split chunk computes CUDA0's own experts here (#133)
bool split_layout_usable();   // below: the split's static conditions (a native pack, a layer on MMQ)
bool split_layout_full();     // ... and every layer on MMQ (#113)
bool split_layer(int64_t l);  // layer l's routed experts run on the peer card in a split chunk (#113)
void split_group_bytes(int64_t n_layers, size_t& gub, size_t& db);   // #208: below
bool split_env_on() {   // #32 S4: STRATA_PREFILL_EXPERT_SPLIT=1 asks for the expert split
    static const bool on = [] { const char* v = std::getenv("STRATA_PREFILL_EXPERT_SPLIT"); return v && std::atoi(v) != 0; }();
    return on;
}
// #113: a layer that is not on MMQ runs a split chunk on this card, so a partial split's ring holds the chunk
inline size_t ring_cap(size_t T) {
    return g_split_layout && split_layout_full() ? std::min(T, (size_t) split_min() - 1) : T;
}


double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; failed_bytes = bytes; return nullptr; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs.  (xeno #31: 128 and 384 measured no faster at 8K and cost pinned RAM.)
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue).  Else `src` set: a memcpy from it.  Neither
    // (#11): (l, e) is on NVMe - read from the pack through `xsrc`, never admitted.
    // #142 `skip` set: the job is skipped once its layer's routing says no token routes to the expert (copied while
    // the layer is not routed yet)
    struct Job {
        const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = -1, e = -1;
        const std::atomic<bool>* skip = nullptr;
    };
    core::ExpertSource* xsrc = nullptr;   // #11: the NVMe tier's experts are read, never admitted
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            // #35 D4: a thread that waits for a DMA sleeps instead of spinning (the host thread needs the core)
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess)
                return false;
        }
        cudaGetDevice(&device);
        int n_pinned = 0;
        for (int i = 0; i < kRing; ++i) n_pinned += pinned[i] ? 1 : 0;
        // a pageable staging buffer makes every DMA from it synchronous on the launching thread: say so
        std::fprintf(stderr, "strata prefill: stager %d threads, %d of %d staging buffers pinned\n", nthreads, n_pinned,
                     kRing);
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this, t] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else strata::aux_cpus::pin_current_thread();
                work(t);
            });
        return true;
    }
    ~Stager() {
        const bool tr = std::getenv("STRATA_EXIT_TRACE") != nullptr;   // #45 exit-hang probe
        if (tr) { std::fprintf(stderr, "exit trace: ~Stager start, active %d\n", active.load()); std::fflush(stderr); }
        finish();
        if (tr) { std::fprintf(stderr, "exit trace: ~Stager finished\n"); std::fflush(stderr); }
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        if (tr) { std::fprintf(stderr, "exit trace: ~Stager joining %zu threads, quit %d gen %u\n", threads.size(), (int) quit, gen); std::fflush(stderr); }
        for (size_t ti = 0; ti < threads.size(); ++ti) {
            threads[ti].join();
            if (tr) { std::fprintf(stderr, "exit trace: ~Stager joined %zu\n", ti); std::fflush(stderr); }
        }
        if (tr) { std::fprintf(stderr, "exit trace: ~Stager joined\n"); std::fflush(stderr); }
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work(int id) {
        cudaSetDevice(device);
        if (timeline::enabled()) {
            char nm[40];
            std::snprintf(nm, sizeof nm, "prefill stager %d", id);
            timeline::name_thread(nm);
        }
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) {
                    lk.unlock();
                    // #185: this thread's tail reader handle and buffer (the source's read_into), closed here: at the
                    // thread's exit their close would run under the loader lock and never return
                    strata::platform::DirectFile::release_this_thread();
                    if (std::getenv("STRATA_EXIT_TRACE")) { std::fprintf(stderr, "exit trace: stager %d returns\n", id); std::fflush(stderr); }
                    return;
                }
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                // pp-opt (upstream): the run [j, j + k) - first every job's buffer wait, then the copies, the source's
                // blobs as one request (copy_blobs).  STRATA_STAGER_BATCH unset and no GGUF read in place: k = 1, the
                // fork's per-job walk exactly
                bool skipped[kMaxBatch];
                for (int i = j; i < j + k; ++i) {
                    const Job& jb = jobs[(size_t) i];
                    // #142: routed past it - no buffer, no copy (the issuer skips it too)
                    const bool sk = jb.skip != nullptr && jb.skip->load(std::memory_order_relaxed);
                    skipped[i - j] = sk;
                    const int b = i % kRing;
                    if (i >= kRing) {
                        timeline::Span wait_span("stager wait buffer", i, i - kRing);
                        if (!sk) {
                            for (int v; (v = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(v);
                            cudaEventSynchronize(dma_done[b]);
                        }
                        // #142: ready[i] means every earlier job of this buffer is done writing it.  The issuer may skip
                        // a job a stager is still copying (taken before its layer was routed), so each job - a skipped
                        // one too, or the chain breaks across it - waits for the buffer's previous job first
                        (void) wait(i - kRing);
                    } else if (!sk) {
                        // upstream 0.1.38 (3a91b9c): a generation's first kRing jobs wait for the previous generation's
                        // last DMA from the buffer, which nothing else waits for when a chunk ends without a sync (no
                        // MTP) or the DMA was a ring entry the routing skipped (an event never recorded returns at once)
                        timeline::Span wait_span("stager wait buffer", i, -1);
                        cudaEventSynchronize(dma_done[b]);
                    }
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                for (int i = j; i < j + k; ++i) {
                    if (skipped[i - j]) continue;
                    const Job& jb = jobs[(size_t) i];
                    uint8_t* const bf = buf[i % kRing];
                    if (jb.from) {   // CS-T: the source assembles the blob into the buffer (the run's in one request)
                        from = jb.from;
                        rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = bf; ++nr;
                        continue;
                    }
                    timeline::Span stage_span(jb.src ? "stager memcpy" : "stager nvme read", i, jb.l);
                    if (jb.src) {
                        std::memcpy(bf, jb.src, jb.bytes);
                    } else {
                        std::string rerr;
                        if (!xsrc || !xsrc->read_into(jb.l, jb.e, bf, rerr)) {
                            std::fprintf(stderr, "prefill: NVMe read of (%d,%d) failed: %s\n", jb.l, jb.e, rerr.c_str());
                            std::abort();   // never stale expert data
                        }
                    }
                }
                if (nr > 0) {
                    timeline::Span stage_span("stager copy blob", j, rl[0]);
                    if (!from->copy_blobs(rl, re, rd, nr)) {
                        std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0],
                                     rl[0]);
                        std::abort();
                    }
                }
                for (int i = j; i < j + k; ++i) {
                    ready[(size_t) i].store(1, std::memory_order_release);
                    ready[(size_t) i].notify_all();
                }
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) ready[(size_t) j].wait(0);
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        skip_one(j);
    }
    /// #142: the launching thread is past job j without a DMA (no token routes to it).  It does not wait for a stager
    /// still copying j: the job that next takes j's buffer waits for j's ready flag (work).
    void skip_one(int j) {
        issued.store(j + 1, std::memory_order_release);
        issued.notify_all();
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        issued.notify_all();
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// #32 S4 expert_split (STRATA_PREFILL_EXPERT_SPLIT=1), the simulator's whole_4070 policy (it wins every layer of
// the real 8K dual-GPU trace, 2.2 vs 4.0 s lower bound): the 4070 runs the routed experts of an MoE layer it holds or
// the host does, and their routed sum; #133: CUDA0 runs the ones its own cache holds (their rows are the layer's last
// block), so no expert weight crosses the 5060's x4.  The 5060 keeps the trunk, the router and the shared expert, and
// finishes bo with its own experts' routed sum and the shared term (moe_split_finish; xeno_combine_partial_parity).  Per
// layer, over the x4: the per-token q8 activations and the gates go down (5060 -> pinned host -> 4070) and the routed
// sum comes back.  The 4070's experts reach it over its own x16: the ones it owns in place, the host ones through a
// pinned stager and a ring.  The products are mmq::expert_rows, byte-identical across the cards
// (xeno_moe_layer_cross_arch).
// #35 D7: a wave lane's stream priority (wave_lane_high picks the lane; #188: by default neither is high).
// #188: which wave lane's streams run at the cards' highest priority (STRATA_PREFILL_WAVE_PRIO): 1 (default) neither;
// 0 lane 1, the chunk ahead (D7's rule); 2 lane 2.  Lane 1's priority starved lane 2's trunk, so lane 2 reached the
// 4070 late and the 4070's ring waited on it: equal priority read 45K tokens 13.4 % faster on Gyro-M (8K 12.5 %, 4K
// 6.3 %; Swift 1.5 45K 6.9 %, 8K 6.4 %) with the same outputs.  generate.cpp's make_lane_streams reads the same variable
inline bool wave_lane_high(int lane) {
    static const int mode = [] { const char* e = std::getenv("STRATA_PREFILL_WAVE_PRIO"); return e ? std::atoi(e) : 1; }();
    return mode == 0 ? lane == 0 : mode == 2 ? lane == 1 : false;
}
inline int wave_priority(bool high) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    return high ? greatest : least;
}
inline bool make_stream(cudaStream_t* st, int prio) {
    return cudaStreamCreateWithPriority(st, cudaStreamNonBlocking, prio) == cudaSuccess;
}
// #208: every device buffer SplitTier::init allocates on the peer card, in init's order.  init allocates exactly
// these, and Prefill::split_device_bytes prices the 4070's share with them before the expert tier takes the rest.
struct SplitSizes {
    static constexpr int64_t R = 4096;   // rows per sub-product (an expert with more rows spans several)
    size_t xtok, xq, hq, gu, h, dm, bo, tk, ids, bounds, grp_gu, grp_d, ring;   // tk: w, rows and slot each
    int64_t bounds_cap;
    static size_t blob_bytes(size_t max_blob) { return (max_blob + 255) / 256 * 256; }   // a ring slot
    SplitSizes(int64_t T, int64_t n_expert, size_t gub, size_t db, size_t blob, int ring_slots) {
        const int64_t TK = T * 10;
        bounds_cap = 2 * n_expert + 2 * (TK / R + 2) + 8;
        xtok = mmq::q8_bytes(T, N);
        xq = mmq::q8_bytes(R, N);
        hq = mmq::q8_bytes(R, FF);
        gu = (size_t) (R * FF2) * 4;
        h = (size_t) (R * FF) * 4;
        dm = (size_t) (TK * N) * 4;
        bo = (size_t) (T * N) * 4;
        tk = (size_t) TK * 4;
        ids = (size_t) R * 4;
        bounds = (size_t) bounds_cap * 4;
        grp_gu = MMQ_GROUP * gub + MMQ_TAIL;
        grp_d = MMQ_GROUP * db + MMQ_TAIL;
        ring = ring_slots > 0 ? (size_t) ring_slots * blob : 0;
    }
    size_t total() const {
        return xtok + xq + hq + gu + h + dm + bo + 3 * tk + ids + bounds + grp_gu + grp_d + ring;
    }
};
struct SplitTier {
    static constexpr int64_t R = SplitSizes::R;
    // 4070 expert staging slots.  96, 192, 320, 480 and 512 measured the same (8.85-9.1 s at 8K) once the 5060's
    // experts came down on their own thread: the smallest keeps the VRAM
    // #35 D4: 512 (a whole layer, +~500 MB of VRAM) measured 1.6 % vs 1.0 % faster than D1: not worth it; the wave's
    // stream-owning lane takes kWaveRing (it feeds both lanes' layer); #188: 1024 read 45K tokens in 0.954 of 512's time
    // under D7's lane priorities, 0.997 with the equal ones (and costs 637 MiB of the 4070 tier): kept at 512
    static constexpr int kRing = 96, kWaveRing = 512;
    int RING = kRing;
    int dev = -1, home = 0;
    int64_t T = 0;                       // the token capacity
    size_t blob = 0;                     // the largest expert blob, 256-byte aligned (SplitSizes::blob_bytes)
    // on the 4070: compute, host expert copies, late inputs
    cudaStream_t s = nullptr, c = nullptr, u = nullptr;
    std::unique_ptr<mmq::Context> ctx;       // on the 4070
    const float* had_sh = nullptr;           // APR: the 4070's copy of the n_ff (640) sign vector (nullptr: identity)
    std::unique_ptr<Stager> stager;          // on the 4070: host experts into pinned buffers
    void *xtok = nullptr, *xq = nullptr, *hq = nullptr;
    float *gu = nullptr, *h = nullptr, *dm = nullptr, *w = nullptr, *bo = nullptr;   // bo: the routed sum
    int32_t *rows = nullptr, *slot = nullptr, *ids = nullptr, *bounds = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr, *ring = nullptr;
    size_t grp_gu_bytes = 0, grp_d_bytes = 0;
    // pinned relay buffers (portable) and the host side of the uploads
    uint8_t *hx = nullptr;
    float *hw = nullptr, *hbo = nullptr;
    int32_t *hrows = nullptr, *hslot = nullptr, *hbounds = nullptr;
    int64_t hbounds_cap = 0;
    // on the 5060: the activations in host, the gates in host, the output uploaded
    cudaEvent_t ev_x = nullptr, ev_gates = nullptr, ev_done = nullptr;
    cudaEvent_t ev_q = nullptr;   // on the 5060: the relay stream waits for the compute stream's quantize
    // on the 4070: the inputs read, the uploads read, the output in host, a ring slot free, copied
    cudaEvent_t ev_xread = nullptr, ev_gatesread = nullptr, ev_meta = nullptr, ev_bo = nullptr;
    std::vector<cudaEvent_t> used, copied;   // per ring slot
    // the chunk's stream plan: every expert of every layer the 4070 does not own, in (layer, id) order; entry k lands
    // in ring slot k % RING and is issued (by the issuer thread) once entry k - RING is consumed
    struct Entry { int32_t l, e; int job; uint8_t kind; };   // kind: 2 pinned host, 3 staged (#133: no 1, CUDA0's own)
    std::vector<Entry> seq;
    std::vector<size_t> seq_start;                           // per layer, and one past the last
    // #142: a chunk below STRATA_SPLIT_ROUTED_MAX skips the entries its routing does not reach - once the host thread
    // has routed a layer (split_mark_routed), an entry not yet staged or issued is skipped if no token routes to it.
    // Nothing waits for the routing: an entry whose layer is not routed yet is copied, as the walk does (its lookahead
    // is kept), and the consumer reads only routed entries, so a copy that turns out unneeded is never read
    bool routed_only = false;
    std::unique_ptr<std::atomic<bool>[]> skip;
    size_t skip_cap = 0;
    bool arm_skip() {   // the plan is built: every entry copied until its layer is routed; false: not one unit
        if (unit_jobs.size() != 1) return false;   // split_routed_only never takes a wave
        if (skip_cap < seq.size()) {
            skip_cap = seq.size();
            skip.reset(new std::atomic<bool>[skip_cap]);
        }
        for (size_t k = 0; k < seq.size(); ++k) {
            skip[k].store(false, std::memory_order_relaxed);
            if (seq[k].kind == 3) unit_jobs[0][(size_t) seq[k].job].skip = &skip[k];
        }
        return true;
    }
    void mark_routed(int64_t l, const int32_t* cnt) {   // the host thread has routed layer l (a one-unit plan)
        if (!routed_only) return;
        const size_t a = seq_start[(size_t) l], b = seq_start[(size_t) l + 1];
        split_mark_routed(seq.data() + a, b - a, cnt, &skip[a]);
    }
    std::atomic<size_t> consumed{0}, issued{0};
    std::atomic<bool> stop{false};
    std::thread issuer;
    // #35 D7: the expert stream above (ring, plan, issuer, stager) belongs to one SplitTier, `xs`.
    // In a wave both lanes gather from it, so a layer's experts cross the x16 once for the pair of chunks: lane 2's
    // gathers record used1 and its progress is consumed1; a slot is reused once both lanes have gathered it.  The
    // plan is per unit (a chunk, or a wave's chunk pair): seq_start holds units * (layers + 1) entries.
    SplitTier* xs = this;
    bool stream_owner = true;              // false: lane 2's SplitTier (no ring, stager or plan of its own)
    static constexpr size_t kNever = (size_t) 1 << 60;   // a counter past any entry (a lane that no longer holds)
    std::vector<cudaEvent_t> used1;        // lane 2's gathers, per ring slot
    std::atomic<size_t> consumed1{kNever};
    std::atomic<int> lanes_done{0};
    int lanes_expected = 1;                // the lanes that consume this plan (2: a wave whose lane 2 has a chunk)
    std::atomic<bool> aborted{false};      // a wave lane failed: every waiter below gives up
    bool plan_live = false;
    int64_t layers = 0;
    std::vector<std::vector<Stager::Job>> unit_jobs;
    std::vector<size_t> unit_first;        // per unit: its first entry, and one past the last unit
    // #35 D4: every wait below blocks on the atomic it watches (a spinning helper took the host thread's core: with a
    // whole-layer ring, host grouping rose from 3.6 to 14.5 ms per layer); join sets them past any wait's target
    template <class A> static void publish(A& a, size_t v) { a.store(v, std::memory_order_release); a.notify_all(); }
    template <class A> static bool wait_above(A& a, size_t k, const std::atomic<bool>& stop) {   // until a > k
        for (size_t v; (v = a.load(std::memory_order_acquire)) <= k;) {
            if (stop.load(std::memory_order_acquire)) return false;
            a.wait(v);
        }
        return !stop.load(std::memory_order_acquire);
    }
    void join_issuer() {
        stop.store(true);
        for (auto* a : {&consumed, &consumed1, &issued}) publish(*a, kNever);
        if (issuer.joinable()) issuer.join();
        if (stager) stager->finish();
        if (dev >= 0) { Dev g(dev); clk_c.resolve(true); }
        stop.store(false);
        plan_live = false;
    }
    // per chunk: the 4070's experts by source (its slots, host) and the ones CUDA0 computes from its cache (#133)
    int64_t last_l = -1, n_own = 0, n_local = 0, n_host = 0;
    int64_t n_copied = 0, n_skipped = 0;   // #142: the issuer's host copies and skipped entries (read after its join)
    // #133: split_send's sub-products for split_run (row ranges cut at R within a group; boff into hbounds)
    struct Sub { int grp; int64_t r0, nr, maxr; int q0, n; int64_t boff; };
    std::vector<Sub> subs;
    int64_t nb = 0;
    // #33 STRATA_TIMELINE: the 4070's compute and copy streams and the 5060's relay stream, each on its own clock
    timeline::GpuClock clk_s, clk_c, clk_relay;
    int tl_s = -1, tl_c = -1, tl_relay = -1, tl_in = -1;
    void resolve(bool wait) {   // clk_c is the issuer's: join_issuer resolves it
        if (!timeline::enabled()) return;
        { Dev g(dev); clk_s.resolve(wait); }
        clk_relay.resolve(wait);
    }
    std::vector<void*> dev_bufs;
    struct Dev {   // run the enclosed calls on device d
        int prev = 0;
        explicit Dev(int d) { cudaGetDevice(&prev); cudaSetDevice(d); }
        ~Dev() { cudaSetDevice(prev); }
    };
    void report() {
        if (n_own + n_local + n_host == 0) return;
        std::fprintf(stderr, "strata prefill: expert_split: %lld experts from the 4070's slots, %lld on the 5060 from "
                             "its cache, %lld from host (%lld host copies, %lld skipped: routed only, #142)\n",
                     (long long) n_own, (long long) n_local, (long long) n_host, (long long) n_copied,
                     (long long) n_skipped);
        n_own = n_local = n_host = 0;
        n_copied = n_skipped = 0;
    }
    ~SplitTier() {
        if (dev < 0) return;
        join_issuer();
        report();
        resolve(true);
        stager.reset();
        { Dev g(dev); if (s) cudaStreamSynchronize(s); if (c) cudaStreamSynchronize(c);
          for (void* b : dev_bufs) cudaFree(b);
          for (cudaEvent_t e : {ev_xread, ev_gatesread, ev_meta, ev_bo}) if (e) cudaEventDestroy(e);
          for (size_t i = 0; i < used.size(); ++i) { if (used[i]) cudaEventDestroy(used[i]); if (copied[i]) cudaEventDestroy(copied[i]); }
          for (cudaEvent_t e : used1) if (e) cudaEventDestroy(e);
          if (s) cudaStreamDestroy(s); if (c) cudaStreamDestroy(c);
          if (u) cudaStreamDestroy(u); ctx.reset(); }
        for (cudaEvent_t e : {ev_x, ev_gates, ev_done, ev_q}) if (e) cudaEventDestroy(e);
        for (void* b : {(void*) hx, (void*) hw, (void*) hbo, (void*) hrows,
                        (void*) hslot, (void*) hbounds}) if (b) cudaFreeHost(b);
    }
    /// allocate for chunks of up to T tokens; false (and err) when the 4070 cannot hold it
    bool high = false;   // #35 D7: this lane's streams run at the cards' highest priority
    std::string lane_tag;   // #35 D7: ", lane 2" for the wave's second lane (the timeline keeps them apart)
    bool init(int peer, int64_t tokens, int64_t n_expert, size_t gub, size_t db, size_t max_blob,
              core::ExpertSource* xsrc, std::string& err) {
        cudaGetDevice(&home);
        dev = peer;
        T = tokens;
        blob = SplitSizes::blob_bytes(max_blob);
        grp_gu_bytes = gub;
        grp_d_bytes = db;
        bool ok = true;
        auto h_alloc = [&](size_t n) -> void* {
            void* q = nullptr;
            if (cudaHostAlloc(&q, n, cudaHostAllocPortable) != cudaSuccess) { ok = false; cudaGetLastError(); return nullptr; }
            return q;
        };
        // #35 D4: the cross-card events are waited on by the host (blocking), never by a stream of the other card:
        // such a wait sat in the copy engine's queue and held back every copy behind it (58 ms stalls, tlD4/tlD4b)
        for (cudaEvent_t* e : {&ev_x, &ev_gates, &ev_done})
            ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&ev_q, cudaEventDisableTiming) == cudaSuccess;   // a stream wait: no host sync
        if (!stream_owner) RING = 0;   // lane 2 gathers from lane 1's ring
        const SplitSizes z(T, n_expert, gub, db, blob, RING);
        hbounds_cap = z.bounds_cap;
        hx = (uint8_t*) h_alloc(z.xtok);
        hbo = (float*) h_alloc(z.bo);
        hw = (float*) h_alloc(z.tk);
        hrows = (int32_t*) h_alloc(z.tk);
        hslot = (int32_t*) h_alloc(z.tk);
        hbounds = (int32_t*) h_alloc(z.bounds);
        Dev g(dev);
        size_t f0 = 0, tot = 0;
        cudaMemGetInfo(&f0, &tot);
        const int prio = wave_priority(high);
        for (cudaStream_t* st : {&s, &c, &u}) ok = ok && make_stream(st, prio);
        for (cudaEvent_t* e : {&ev_xread, &ev_gatesread, &ev_meta, &ev_bo})
            ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess;
        used.assign((size_t) RING, nullptr);
        copied.assign((size_t) RING, nullptr);
        used1.assign((size_t) RING, nullptr);
        for (int i = 0; i < RING; ++i) {
            ok = ok && cudaEventCreateWithFlags(&used1[i], cudaEventDisableTiming) == cudaSuccess;
            ok = ok && cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming) == cudaSuccess;
            ok = ok && cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming) == cudaSuccess;
        }
        auto d_alloc = [&](size_t n) -> void* {
            void* q = nullptr;
            if (cudaMalloc(&q, n) != cudaSuccess) { ok = false; cudaGetLastError(); return nullptr; }
            dev_bufs.push_back(q);
            return q;
        };
        xtok = d_alloc(z.xtok);
        xq = d_alloc(z.xq);
        hq = d_alloc(z.hq);
        gu = (float*) d_alloc(z.gu);
        h = (float*) d_alloc(z.h);
        dm = (float*) d_alloc(z.dm);
        bo = (float*) d_alloc(z.bo);
        w = (float*) d_alloc(z.tk);
        rows = (int32_t*) d_alloc(z.tk);
        slot = (int32_t*) d_alloc(z.tk);
        ids = (int32_t*) d_alloc(z.ids);
        bounds = (int32_t*) d_alloc(z.bounds);
        grp_gu = (uint8_t*) d_alloc(z.grp_gu);
        grp_d = (uint8_t*) d_alloc(z.grp_d);
        if (z.ring > 0) ring = (uint8_t*) d_alloc(z.ring);
        if (ok) {
            ctx = std::make_unique<mmq::Context>();
            // APR: this device's sign vector for the folded down projections (the 4070 is current here)
            if (strata::kernels::cpu::hadamard_spec().any())
                had_sh = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
            mmq::iota(ids, R, s);
            cudaStreamSynchronize(s);
            if (timeline::enabled()) {
                tl_s = timeline::lane((std::string("gpu1 compute (prefill split") + lane_tag + ")").c_str());
                tl_in = timeline::lane((std::string("gpu1 inputs (prefill split") + lane_tag + ")").c_str());   // #35 D2
                tl_c = timeline::lane((std::string("gpu1 copy engine (prefill split") + lane_tag + ")").c_str());
                clk_s.anchor(s);
                clk_c.anchor(c);
            }
            if (stream_owner) {
            stager = std::make_unique<Stager>();   // on this device: its events and threads
            stager->xsrc = xsrc;
            ok = stager->init(max_blob, 4);   // 8, 12 and 16 threads measured no faster
            }
        }
        size_t f1 = 0;
        cudaMemGetInfo(&f1, &tot);
        // #208: priced = what Prefill::split_device_bytes books for this lane.  The cudaMemGetInfo delta is not a
        // measurement of this lane: the wave's two lanes initialise concurrently, and on the WDDM display card the
        // figure is a budget, not physical memory (nvidia-smi / NVML is the evidence, #208)
        std::fprintf(stderr, "strata prefill: expert_split (whole layer) on device %d: priced %.0f MiB (cudaMemGetInfo "
                             "delta %.0f MiB, %.0f MiB left in its budget)\n", dev, z.total() / 1048576.0,
                             (f0 - f1) / 1048576.0, f1 / 1048576.0);
        if (ok && timeline::enabled()) {
            tl_relay = timeline::lane((std::string("gpu0 relay (prefill split") + lane_tag + ")").c_str());
        }
        if (!ok) err = "prefill: expert_split could not allocate its 4070 buffers";
        return ok;
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t ev = nullptr;
    void init(size_t count) {
        if (p || force_pageable()) return;
        if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            return;
        }
        n = count;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (cudaEventSynchronize(ev) != cudaSuccess) return false;   // the previous upload is out of the buffer
        std::memcpy(p, src, bytes);
        return cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaEventRecord(ev, s) == cudaSuccess;
    }
    void release() {
        if (ev) cudaEventDestroy(ev);
        if (p) cudaFreeHost(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    uint8_t* bo_wire = nullptr;   // #181 / #183: the 4070's routed partial as it arrives in a narrow format (bf16 / q8)
    BoWire bo_fmt = BoWire::F32;  // the lane's wire (lane_bo_wire at its carve); fp32 crosses into bo itself
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    void* Xtok = nullptr;                    // #34: the chunk's activations, q8_1, one row per token
    float* H = nullptr;
    int64_t mmq_rows = 0;                    // #34: the rows GU / H / Xq / Hq hold (a sub-product's, mmq_rows_cap)
    bool fused_bufs = false;                 // #136: carve sized GU / H / Xq for the fused experts (fused_layout)
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // #34: an MMQ group's products run as sub-products of at most mmq_rows rows: group positions [q0, q1), their
    // first row r0 in the layer's expert order, nr rows, the largest expert's rows, and a 0-based bounds block
    struct MmqSub { size_t q0, q1; int64_t r0, nr, maxr; int32_t off; };
    std::vector<MmqSub> mmq_subs;
    std::vector<size_t> mmq_sub_first;       // per group: its first sub-product (and one past the last group)
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // #42 (upstream fe609ce): the grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then
    // the MMQ bounds.  Kernels (copy_i32) read and write them in place: a cudaMemcpyAsync of them queued behind the
    // expert blobs the copy stream already held, and the GPU idled meanwhile.  STRATA_GROUP_COPY=1: the copies (A/B).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    int32_t* ids_h() { return grp_host ? grp_host : ids_host.data(); }
    int32_t* slot_h() { return grp_host ? grp_host + grp_tk : slot_host.data(); }
    int32_t* src_h() { return grp_host ? grp_host + 2 * grp_tk : src_host.data(); }
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    const int32_t* peer_res = nullptr;       // set_peer_tier: experts owned by another device (#4)
    std::unique_ptr<SplitTier> split;        // #32 S4: the 4070's share of the routed experts
    std::shared_ptr<Prefill::WaveLink> wave; // #35 D7: set_wave (null: one lane reads every chunk)
    int wave_lane = 0;
    bool in_wave = false;                    // run_wave is running this lane (run() alone reads every chunk)
    cudaStream_t relay = nullptr;            // #32 S4: the 5060's side of the split's copies
    std::function<const void*(int32_t)> peer_ptr;
    int peer_dev = -1;
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    int64_t stage_cells = INT64_MAX;         // #122: the cells `stage` holds (INT64_MAX: not streamed, nothing staged)
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
};

namespace {
// the staging pool of a streamed session: one layer's pages up to the request's end `kv_end` (kv_stage_pages; 0 = every
// page), the same sequence in init and bytes_needed; returns the cells it holds (INT64_MAX when not streamed).  #122:
// it used to hold every page of the context - at 262K 264 MiB per wave lane of borrowed expert slots on every request,
// 0.2-0.5 s per Claude Code turn (#106).
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
int64_t take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                   strata::kernels::KvHostPools& st, bool& ok, int64_t kv_end) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return INT64_MAX;
    const int64_t pages = kv_stage_pages(kv_end, q0.n_pages, s.page_size);
    if (stage_own() && o_borrowed.count_only) return pages * s.page_size;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
    return pages * s.page_size;
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace

// #35 D7: the wavefront's hand-off between the two lanes (Prefill::set_wave).  Per chunk: how many layers' attention
// halves are queued (each with an event on the lane's stream) and whether its on_chunk ran.  A lane that fails wakes
// the other.
struct Prefill::WaveLink {
    std::mutex mu;
    std::condition_variable cv;
    int64_t layers = 0;
    std::vector<int64_t> attn;   // per chunk
    std::vector<char> tail;      // per chunk: on_chunk done
    std::vector<cudaEvent_t> ev; // chunk * layers + l
    bool failed = false;
    SplitTier* split_owner = nullptr;   // lane 1's SplitTier once its plan is live (lane 2 consumes its stream)
    SplitTier* wait_split_owner() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || split_owner != nullptr; });
        return failed ? nullptr : split_owner;
    }
    SplitTier* owner_now() { std::lock_guard<std::mutex> lk(mu); return split_owner; }
    static void release(SplitTier* o) {   // a failed wave: the stream's waiters give up (the output is discarded)
        o->aborted.store(true, std::memory_order_release);
        for (auto* a : {&o->consumed, &o->consumed1, &o->issued}) SplitTier::publish(*a, SplitTier::kNever);
    }
    void set_split_owner(SplitTier* o) {
        {
            std::lock_guard<std::mutex> lk(mu);
            split_owner = o;
            if (failed) release(o);
        }
        cv.notify_all();
    }
    ~WaveLink() { for (cudaEvent_t e : ev) if (e) cudaEventDestroy(e); }
    bool wait_attn(int64_t c, int64_t l, cudaStream_t s) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return failed || attn[(size_t) c] > l; });
            if (failed) return false;
        }
        cudaStreamWaitEvent(s, ev[(size_t) (c * layers + l)], 0);   // the same card's stream: no cross-card wait
        return true;
    }
    void publish_attn(int64_t c, int64_t l, cudaStream_t s) {
        cudaEventRecord(ev[(size_t) (c * layers + l)], s);
        { std::lock_guard<std::mutex> lk(mu); attn[(size_t) c] = l + 1; }
        cv.notify_all();
    }
    bool wait_tail(int64_t c) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || tail[(size_t) c] != 0; });
        return !failed;
    }
    void publish_tail(int64_t c) {
        { std::lock_guard<std::mutex> lk(mu); tail[(size_t) c] = 1; }
        cv.notify_all();
    }
    void fail() {
        {
            std::lock_guard<std::mutex> lk(mu);
            failed = true;
            if (split_owner) release(split_owner);
        }
        cv.notify_all();
    }
};
std::shared_ptr<Prefill::WaveLink> Prefill::make_wave_link() { return std::make_shared<WaveLink>(); }
bool Prefill::wave_lane_splits(int64_t chunk) { return wave_lane_ok(wave_lane_chunk(chunk), split_min()); }   // #119
uint64_t Prefill::split_device_bytes(int64_t n_layers, int64_t n_expert, int64_t chunk, bool wave) {   // #208
    if (chunk <= 0 || !split_env_on() || !split_layout_usable()) return 0;
    size_t gub = 0, db = 0;
    split_group_bytes(n_layers, gub, db);
    const size_t blob = SplitSizes::blob_bytes((size_t) MAXBLOB());
    if (!wave) return SplitSizes(chunk, n_expert, gub, db, blob, SplitTier::kRing).total();
    // the wave's two lanes, each with a lane chunk: lane 1 streams for both (a whole layer's ring), lane 2 has none
    const int64_t lane = wave_lane_chunk(chunk);
    return SplitSizes(lane, n_expert, gub, db, blob, SplitTier::kWaveRing).total() + SplitSizes(lane, n_expert, gub, db, blob, 0).total();
}
bool Prefill::run_wave(Prefill& a, Prefill& b, WaveLink& link, const int64_t* tokens, int64_t n, int64_t pos0,
                       int64_t n_layers, std::string& err) {
    wave_reset(link, (n + a.chunk() - 1) / a.chunk(), n_layers);
    int dev = 0;
    cudaGetDevice(&dev);
    std::string err2;
    struct InWave {   // run() uses the link only inside run_wave
        Impl* a; Impl* b;
        ~InWave() { a->in_wave = b->in_wave = false; }
    } in_wave{a.impl_.get(), b.impl_.get()};
    a.impl_->in_wave = b.impl_->in_wave = true;
    auto lane2 = std::async(std::launch::async, [&, dev] {
        cudaSetDevice(dev);
        timeline::name_thread("prompt wave lane 2");
        return b.run(tokens, n, pos0, err2);
    });
    const bool ok1 = a.run(tokens, n, pos0, err);
    const bool ok2 = lane2.get();
    if (!ok2 && (ok1 || err.find("other wave lane") != std::string::npos)) err = err2;
    cudaStreamSynchronize(b.impl_->cs);
    return ok1 && ok2;
}
void Prefill::wave_reset(WaveLink& w, int64_t n_chunks, int64_t n_layers) {
    std::lock_guard<std::mutex> lk(w.mu);
    w.layers = n_layers;
    const size_t need = (size_t) (n_chunks * n_layers);
    while (w.ev.size() < need) {
        cudaEvent_t e = nullptr;
        cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        w.ev.push_back(e);
    }
    w.attn.assign((size_t) n_chunks, 0);
    w.tail.assign((size_t) n_chunks, 0);
    w.failed = false;
    w.split_owner = nullptr;
}
void Prefill::set_wave(std::shared_ptr<WaveLink> link, int lane) {
    impl_->wave = std::move(link);
    impl_->wave_lane = lane;
}

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    // #45 exit-hang probe (also printed by a reset(), which runs the same cleanup)
    const bool tr = std::getenv("STRATA_EXIT_TRACE") != nullptr;
    auto T_ = [&](const char* w) { if (tr) { std::fprintf(stderr, "exit trace: ~Prefill %s\n", w); std::fflush(stderr); } };
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    T_("cs synced");
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    T_("copy synced");
    if (impl_->kv_copy) cudaStreamSynchronize(impl_->kv_copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->hand_done[b]) cudaEventDestroy(impl_->hand_done[b]);
        for (cudaEvent_t& e : impl_->hand_ev[b])
            if (e) cudaEventDestroy(e);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    if (impl_->kv_released) cudaEventDestroy(impl_->kv_released);
    if (impl_->kv_ready) cudaEventDestroy(impl_->kv_ready);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    impl_->split.reset();
    T_("split reset");
    if (impl_->relay) { cudaStreamSynchronize(impl_->relay); cudaStreamDestroy(impl_->relay); }
    T_("relay done");
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) cudaFreeHost(p);
    for (cudaEvent_t e : impl_->cpu_ev)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : impl_->cpu_wall)
        if (e) cudaEventDestroy(e);
    for (void* p : impl_->owned) cudaFree(p);
    T_("owned freed; members next");
}

namespace {
/// #133: whether CUDA0 computes expert e of layer l in a split chunk - it holds it in its cache (a lent slot does not
/// count: its expert streams).  The one rule the stream plans, the layer's grouping and the stager all follow.
template <class Impl>
bool cuda0_owns(const Impl& m, int64_t l, int32_t e) {
    return m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
}
// #181 / #183: the bytes of the 4070's routed partial on the lane's wire
template <class Impl>
size_t partial_bytes(const Impl& m, int64_t T) { return bo_wire_bytes(m.bo_fmt, T); }

/// #32 S4: this MoE layer's routed experts and combine on the 4070 (SplitTier), in two calls (#133): split_send queues
/// the inputs, the gates and the tables, then the caller
/// queues CUDA0's own experts and the shared expert on its compute stream, then split_run dispatches the 4070's (its
/// rows are the ones below `local_first`) -
/// blocking on the host experts, which the 4070's stager copies to pinned buffers as the loop reaches them.  On
/// return the 5060's compute stream only has to wait for ev_done before it reads bo.  `order`: the 4070's experts.
template <class Impl>   // Prefill::Impl (private: deduced, not named)
bool split_send(Impl& m, int64_t l, int64_t T, int64_t chunk_i, const std::vector<int32_t>& order,
                std::string& err) {
    SplitTier& sp = *m.split;
    if (l <= sp.last_l) sp.report();   // a new chunk
    sp.last_l = l;
    const int64_t TK = T * K;
    // 1. the 5060: this layer's inputs to host once the compute stream has made them (and the 4070 has read the
    //    previous layer's)
    const size_t xbytes = mmq::q8_bytes(T, N);
    cudaEventRecord(sp.ev_q, m.cs);
    cudaStreamWaitEvent(m.relay, sp.ev_q, 0);
    {
        timeline::Span ws("split: sync prev reads", l);
        cudaEventSynchronize(sp.ev_xread);    // the 4070 has read the previous layer's activations and gates
        cudaEventSynchronize(sp.ev_gatesread);
    }
    sp.resolve(false);
    // #178: one mark chain, so the event between the two spans is recycled once, after its last use (two span() calls
    // sharing it put it into the free list twice, and record() then handed it to two spans)
    sp.clk_relay.mark(sp.tl_relay, "activations down", m.relay, l);
    cudaMemcpyAsync(sp.hx, m.Xtok, xbytes, cudaMemcpyDeviceToHost, m.relay);
    cudaEventRecord(sp.ev_x, m.relay);
    if (m.wave) m.wave->publish_attn(chunk_i, l, m.cs);   // #35 D7: handed off: the next chunk may take this card
    // the routed sum's gates: needed only at the end, so they cross while the experts run (#35 D1: the shared
    // output and its gate stay on the 5060, which finishes bo itself)
    sp.clk_relay.mark(sp.tl_relay, "gates down", m.relay, l);
    cudaMemcpyAsync(sp.hw, m.w, (size_t) TK * 4, cudaMemcpyDeviceToHost, m.relay);
    cudaEventRecord(sp.ev_gates, m.relay);
    sp.clk_relay.mark(sp.tl_relay, nullptr, m.relay);
    // 2. the host tables (rows by expert, (t, k) -> row) and the sub-products: row ranges cut at R within a group
    std::vector<SplitTier::Sub>& subs = sp.subs;
    subs.clear();
    {
        timeline::Span ws("split: sync prev meta", l);
        cudaEventSynchronize(sp.ev_meta);   // the previous layer's uploads have read hrows / hslot / hbounds
    }
    std::memcpy(sp.hrows, m.src_h(), (size_t) TK * 4);
    std::memcpy(sp.hslot, m.slot_h(), (size_t) TK * 4);
    int64_t& nb = sp.nb;
    nb = 0;
    const int ng = (int) ((order.size() + MMQ_GROUP - 1) / MMQ_GROUP);
    for (int gi = 0; gi < ng; ++gi) {
        const size_t a = (size_t) gi * MMQ_GROUP, e_end = std::min(order.size(), a + MMQ_GROUP);
        const int64_t g0 = m.off[(size_t) order[a]], g1 = m.off[(size_t) order[e_end - 1]] + m.cnt[(size_t) order[e_end - 1]];
        for (int64_t r0 = g0; r0 < g1; r0 += SplitTier::R) {
            const int64_t r1 = std::min(g1, r0 + SplitTier::R);
            SplitTier::Sub sb{gi, r0, r1 - r0, 0, -1, 0, nb};
            for (size_t i = a; i < e_end; ++i) {
                const int64_t e0 = std::max<int64_t>(m.off[(size_t) order[i]], r0);
                const int64_t e1 = std::min<int64_t>(m.off[(size_t) order[i]] + m.cnt[(size_t) order[i]], r1);
                if (e1 <= e0) continue;
                if (sb.q0 < 0) sb.q0 = (int) (i - a);
                if (nb + 2 > sp.hbounds_cap) { err = "prefill: expert_split bounds overflow"; return false; }
                sp.hbounds[nb++] = (int32_t) (e0 - r0);
                sb.maxr = std::max(sb.maxr, e1 - e0);
                ++sb.n;
            }
            sp.hbounds[nb++] = (int32_t) sb.nr;
            subs.push_back(sb);
        }
    }
    return true;
}

template <class Impl>
bool split_run(Impl& m, int64_t l, int64_t T, size_t unit, const std::vector<int32_t>& order, int32_t local_first,
               int mmq_gt, int mmq_dt, size_t gub, size_t db, std::string& err) {
    SplitTier& sp = *m.split;
    SplitTier& xs = *sp.xs;
    const bool lane2 = m.wave && m.wave_lane == 1;
    auto& my_used = lane2 ? xs.used1 : xs.used;
    auto& my_consumed = lane2 ? xs.consumed1 : xs.consumed;
    const size_t us = unit * (size_t) (xs.layers + 1);
    const int64_t TK = T * K;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const auto& f = lay.fmt[(size_t) l];
    const int64_t NE = m.g->n_expert;
    const size_t xbytes = mmq::q8_bytes(T, N);
    using Sub = SplitTier::Sub;
    const std::vector<Sub>& subs = sp.subs;
    const int64_t nb = sp.nb;
    // this layer's entries in the chunk's stream plan: expert -> entry (-1: the 4070 owns it)
    std::vector<int64_t> entry_of((size_t) NE, -1);
    for (size_t k = xs.seq_start[us + (size_t) l]; k < xs.seq_start[us + (size_t) l + 1]; ++k) entry_of[(size_t) xs.seq[k].e] = (int64_t) k;
    for (int32_t e : order) {
        if (entry_of[(size_t) e] < 0) ++sp.n_own;
        else ++sp.n_host;
    }
    SplitTier::Dev g(sp.dev);
    // 3. the 4070: the inputs up
    sp.clk_s.mark(sp.tl_s, "wait inputs", sp.s, l);
    {
        timeline::Span ws("split wait activations", l);
        cudaEventSynchronize(sp.ev_x);   // the 5060's quantize and D2H (host-side: see ev_x's creation)
    }
    sp.clk_s.mark(sp.tl_s, "inputs up", sp.s, l);
    cudaEvent_t u0 = sp.clk_s.record(sp.s);
    cudaMemcpyAsync(sp.xtok, sp.hx, xbytes, cudaMemcpyHostToDevice, sp.s);
    cudaEvent_t u1 = sp.clk_s.record(sp.s);
    sp.clk_s.span(sp.tl_in, "activations up", u0, u1, l);
    cudaEventRecord(sp.ev_xread, sp.s);
    // the gates on their own stream (the previous layer's routed sum has read them: u waits for s's last record)
    cudaStreamWaitEvent(sp.u, sp.ev_bo, 0);   // same card: the previous routed sum has read w
    cudaEventSynchronize(sp.ev_gates);
    cudaMemcpyAsync(sp.w, sp.hw, (size_t) TK * 4, cudaMemcpyHostToDevice, sp.u);
    cudaEventRecord(sp.ev_gatesread, sp.u);
    cudaEvent_t t0 = sp.clk_s.record(sp.s);
    cudaMemcpyAsync(sp.rows, sp.hrows, (size_t) TK * 4, cudaMemcpyHostToDevice, sp.s);
    cudaMemcpyAsync(sp.slot, sp.hslot, (size_t) TK * 4, cudaMemcpyHostToDevice, sp.s);
    cudaMemcpyAsync(sp.bounds, sp.hbounds, (size_t) nb * 4, cudaMemcpyHostToDevice, sp.s);
    sp.clk_s.span(sp.tl_in, "tables up", t0, sp.clk_s.record(sp.s), l);
    cudaEventRecord(sp.ev_meta, sp.s);
    // 4. the experts: each group gathers from the 4070's slots and the ring; a ring entry is released (consumed)
    //    once its group's gather is recorded, and a group whose entries span more than the ring holds gathers what it
    //    has first
    auto wait_issued = [&](size_t k) -> bool {   // false: a failed wave (it publishes `issued` past everything)
        if (xs.issued.load(std::memory_order_acquire) > k) return !xs.aborted.load(std::memory_order_acquire);
        timeline::Span ws("split wait issuer", (int64_t) k, l);
        return SplitTier::wait_above(xs.issued, k, xs.aborted);
    };
    int cur_grp = -1;
    for (const Sub& sb : subs) {
        if (sb.grp != cur_grp) {   // gather the group's experts into the group buffers
            cur_grp = sb.grp;
            const size_t a = (size_t) sb.grp * MMQ_GROUP, e_end = std::min(order.size(), a + MMQ_GROUP);
            const uint8_t* blobs[MMQ_GROUP];
            int64_t ents[MMQ_GROUP];
            size_t p0 = a, pn = 0;   // pending gathers: group positions [p0, p0 + pn)
            int64_t k_first = -1;    // the first ring entry a pending gather reads
            // the pending gathers' last ring entry: the copy stream runs its entries in order, so waiting for its last
            // one covers every earlier one
            int64_t k_wait = -1;
            auto flush = [&]() {
                if (pn == 0) return;
                if (k_wait >= 0) { cudaStreamWaitEvent(sp.s, xs.copied[k_wait % xs.RING], 0); k_wait = -1; }   // same card
                sp.clk_s.mark(sp.tl_s, "gather", sp.s, l, sb.grp);
                // STRATA_SPLIT_NO_GATHER=1 (a timing diagnostic: the products read stale group buffers, the output is
                // garbage): bounds what multiplying straight from the slots and the ring, without this repack, could give
                static const bool no_gather = [] { const char* v = std::getenv("STRATA_SPLIT_NO_GATHER"); return v != nullptr && std::atoi(v) != 0; }();
                if (!no_gather)
                    mmq::gather_native_group(blobs, (int) pn, f.up_off, f.down_off, gub / 2, db, sp.grp_gu + (p0 - a) * gub,
                                             gub, sp.grp_d + (p0 - a) * db, db, sp.s);
                int64_t k_last = -1;
                for (size_t i = 0; i < pn; ++i)
                    if (ents[i] >= 0) { cudaEventRecord(my_used[ents[i] % xs.RING], sp.s); k_last = ents[i]; }
                if (k_last >= 0) SplitTier::publish(my_consumed, (size_t) k_last + 1);
                p0 += pn;
                pn = 0;
                k_first = -1;
            };
            sp.clk_s.mark(sp.tl_s, "wait copies", sp.s, l, sb.grp);
            for (size_t i = a; i < e_end; ++i) {
                const int64_t k = entry_of[(size_t) order[i]];
                if (k >= 0 && k_first >= 0 && k - k_first + 2 > xs.RING) flush();
                if (k < 0) {
                    // not in the stream plan: the 4070's own (#133: the plan and this layer's grouping read the same
                    // cuda0_owns; an expert neither card holds here means the residency moved under the plan)
                    const int32_t ps = m.peer_res[(size_t) l * NE + order[i]];
                    if (ps < 0) { err = "prefill: expert_split: an expert is in neither the 4070's slots nor the plan"; return false; }
                    blobs[pn] = (const uint8_t*) m.peer_ptr(ps);
                } else {
                    if (k_first < 0) k_first = k;
                    // the entries before k that this layer does not route are released now
                    if (pn == 0 || k_first == k) {
                        const size_t c = my_consumed.load(std::memory_order_acquire);
                        if ((size_t) k > c) SplitTier::publish(my_consumed, (size_t) k);
                    }
                    if (!wait_issued((size_t) k)) { err = "prefill: the other wave lane failed"; return false; }
                    k_wait = k;
                    blobs[pn] = xs.ring + (size_t) (k % xs.RING) * xs.blob;
                }
                ents[pn] = k;
                ++pn;
            }
            flush();
            const int gn = (int) (e_end - a);
            cudaMemsetAsync(sp.grp_gu + (size_t) gn * gub, 0, MMQ_TAIL, sp.s);
            cudaMemsetAsync(sp.grp_d + (size_t) gn * db, 0, MMQ_TAIL, sp.s);
        }
        mmq::ExpertRows a;
        a.xtok = sp.xtok; a.xtok_rows = T; a.rows = sp.rows + sb.r0; a.nr = sb.nr; a.max_rows = sb.maxr;
        a.n = sb.n; a.gu = sp.grp_gu + (size_t) sb.q0 * gub; a.gu_type = mmq_gt; a.gu_bytes = gub;
        a.down = sp.grp_d + (size_t) sb.q0 * db; a.down_type = mmq_dt; a.down_bytes = db;
        a.bounds = sp.bounds + sb.boff; a.ids = sp.ids; a.n_embd = N; a.n_ff = FF; a.interleaved = false;
        a.xq = sp.xq; a.gu_out = sp.gu; a.h = sp.h; a.hq = sp.hq; a.dst = sp.dm + sb.r0 * N;
        sp.clk_s.mark(sp.tl_s, "products", sp.s, l, sb.grp);
        // STRATA_SPLIT_NO_PRODUCTS=1 (a timing diagnostic, the output is garbage): the 4070 skips its expert products,
        // which bounds what any faster 4070 expert kernel could give the prompt read
        static const bool no_products = [] { const char* v = std::getenv("STRATA_SPLIT_NO_PRODUCTS"); return v != nullptr && std::atoi(v) != 0; }();
        if (no_products) {
        } else if (f.had_d) {   // APR: folded down weights take H (s * h), with the 4070's copy of the n_ff signs
            mmq::expert_rows_gate_up(*sp.ctx, a, sp.s);
            strata::kernels::hadamard_rows(a.h, a.h, a.nr, (int) FF, f.had_block, sp.had_sh, sp.s);
            mmq::expert_rows_down(*sp.ctx, a, sp.s);
        } else {
            mmq::expert_rows(*sp.ctx, a, sp.s);
        }
    }
    sp.clk_s.mark(sp.tl_s, "wait gates", sp.s, l);
    cudaStreamWaitEvent(sp.s, sp.ev_gatesread, 0);
    sp.clk_s.mark(sp.tl_s, "routed sum", sp.s, l);
    {
        const size_t end = xs.seq_start[us + (size_t) l + 1];
        if (my_consumed.load(std::memory_order_acquire) < end) SplitTier::publish(my_consumed, end);
    }
    // 5. the routed sum of the 4070's rows (below CUDA0's block, #133); the output down to host and up into the 5060's bo
    // #181 / #183: with the lane's receive buffer (m.bo_wire), the partial is written in the narrow format into the
    // front of bo's own fp32 buffer (T*N*4 bytes: bf16 and q8 both fit) and crosses in fewer bytes
    switch (m.bo_fmt) {
        case BoWire::F32: moe_routed_sum(sp.dm, sp.slot, sp.w, sp.bo, T, sp.s, 0, local_first); break;
        case BoWire::BF16: moe_routed_sum_bf16(sp.dm, sp.slot, sp.w, (uint16_t*) sp.bo, T, sp.s, 0, local_first); break;
        case BoWire::Q8: moe_routed_sum_q8(sp.dm, sp.slot, sp.w, (uint8_t*) sp.bo, T, sp.s, 0, local_first); break;
    }
    cudaEventSynchronize(sp.ev_done);   // the 5060 has uploaded the previous layer's output from hbo
    sp.clk_s.mark(sp.tl_s, "output down", sp.s, l);
    cudaMemcpyAsync(sp.hbo, sp.bo, partial_bytes(m, T), cudaMemcpyDeviceToHost, sp.s);
    cudaEventRecord(sp.ev_bo, sp.s);
    (void) cudaStreamQuery(sp.s);
    sp.clk_s.mark(sp.tl_s, nullptr, sp.s);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("prefill: expert_split: ") + cudaGetErrorString(ce); return false; }
    return true;
}

/// #32 S4 / #35 D4: the layer's routed sum up into the 5060's bo, queued once the host has seen the 4070's D2H
/// complete (a 5060 stream waiting on the 4070's event held back the 5060's copy engine).  The caller has queued the
/// shared expert on the 5060 first, so it runs meanwhile; afterwards ev_done marks bo complete.
template <class Impl>
bool split_output_up(Impl& m, int64_t l, int64_t T, std::string& err) {
    SplitTier& sp = *m.split;
    {
        timeline::Span ws("split wait output", l);
        cudaEventSynchronize(sp.ev_bo);
    }
    cudaEvent_t o0 = sp.clk_relay.record(m.relay);
    void* dst = m.bo_fmt != BoWire::F32 ? (void*) m.bo_wire : (void*) m.bo;   // #181 / #183: a narrow wire's own buffer
    cudaMemcpyAsync(dst, sp.hbo, partial_bytes(m, T), cudaMemcpyHostToDevice, m.relay);
    cudaEventRecord(sp.ev_done, m.relay);
    sp.clk_relay.span(sp.tl_relay, "output up", o0, sp.clk_relay.record(m.relay), l);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("prefill: expert_split output: ") + cudaGetErrorString(ce); return false; }
    return true;
}

constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * (2 * ZV), ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
// #34: the MMQ products run one group at a time, so their scratch (the group's q8 activations, gate/up, SwiGLU and its
// q8) needs only a group's rows, not the layer's T*K (0.9 GB at 8K).  A token routes to an expert at most once, so an
// expert has at most T rows; a group with more rows than the cap runs as sub-products that each fit (a row's MMQ result
// does not depend on the rows beside it, xeno_mmq_cross_arch (d)).  The 8K prompt's largest group has 10,426 rows.
inline int64_t mmq_rows_cap(int64_t T) { return std::min<int64_t>(T * K, 2 * T); }
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only (pf_wmma: IQ1_M)
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
// Volta (sm_70): MMQ runs on dp4a there (no int8 tensor cores).  pf_wmma(): the layers MMQ would take, and the IQ1_M
// ones the FP16 path would, run as one launch per expert group on FP16 tensor-core tiles instead
// (strata::kernels::gemm_iq_f16_grouped: each weight superblock dequantized once into shared memory by the FP16 path's
// own formulas, FP16 activations, FP32 sums).  OPT-IN: STRATA_PF_WMMA=1 (the activations are FP16 rather than MMQ's
// q8_1, so the answers differ from the default).  Only when EVERY visible CUDA card is compute capability 7.0 or
// newer: the tiles need tensor cores, and a Volta + Pascal rig (one process, one decision) keeps MMQ.
// xeno (merge 0.2.0): the WMMA products are part of upstream's per-group gather and products (gemm_iq_f16_grouped in its
// `flush`), which the fork's walk (#29 group gather, #34 sub-products, the expert split, the wave) does not have, so
// STRATA_PF_WMMA is ignored here and says so (as STRATA_MMQ_DIRECT in mmq_plan).  Porting it is a follow-up; it would
// also apply to D2x's cards (sm_120 + sm_89 are both cc 7+), so it would need an opt-in A/B there first.
bool pf_wmma() {
    static const bool warned = [] {
        const char* e = std::getenv("STRATA_PF_WMMA");
        if (e != nullptr && e[0] == '1')
            std::fprintf(stderr, "strata: STRATA_PF_WMMA is ignored: the fork's prompt expert walk has no WMMA tile path "
                                 "(merge 0.2.0)\n");
        return true;
    }();
    (void) warned;
    return false;
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.wmma_only.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // APR (xeno): a Hadamard-folded layer runs MMQ like any other where the tree has tiles for its types (the
            // trellis types: only an agention ggml tree, STRATA_MMQ_TQ; elsewhere fits() is false and the FP16 path
            // takes it).  Both MMQ paths rotate: Xtok is quantized from the rotated `mixed` (Xr), which the expert
            // split sends to the 4070 as is, and H is rotated between gate/up and down on either card.
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            if (!mmq::fits(gt, FF2) || !mmq::fits(dt, N)) {
                // pf_wmma: a format dq_dispatch takes (IQ1_M, an IQ4_NL down) rides the MMQ grouping, computed by the WMMA tiles only
                if (pf_wmma() && lay.native && (dt == 42 || dt == 20) && strata::kernels::iq_row_bytes(gt, N) > 0) {
                    p.layer[(size_t) l] = 1;
                    p.wmma_only[(size_t) l] = 1;
                    p.any = true;
                    p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, FF2, N));
                    p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
                    continue;
                }
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && N == 2560 && FF == 640 && fused::native_supported(gt, dt)) { p.fo[(size_t) l] = 1; p.any = true; }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, FF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
        }
        // xeno (merge 0.1.45): upstream's STRATA_MMQ_DIRECT (resident experts read in their cache slots through a
        // pointer-table MMQ) and STRATA_MMQ_GROUP_SORT (full groups in row-count order) live in upstream's expert walk;
        // the fork's walk (#29 group gather, #34 sub-products, the expert split) reads neither, so both are ignored here
        // and say so (Prefill::slot_guard_bytes() stays 0: no slot guard is needed)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        p.group_sort.assign(p.layer.size(), 0);
        if (on && mmq::direct_mode() != 0)
            std::fprintf(stderr, "strata: STRATA_MMQ_DIRECT is ignored: the fork's prompt expert walk gathers every expert "
                                 "(merge 0.1.45)\n");
        if (on && detail::mmq_group_sort_requested())
            std::fprintf(stderr, "strata: STRATA_MMQ_GROUP_SORT is ignored: the fork's prompt expert walk keeps its expert "
                                 "order (merge 0.1.45)\n");
        return p;
    }();
    return plan;
}
// #35 D6 / #113: the split runs per layer - a layer on MMQ hands its routed experts to the peer card, a layer that
// is not runs the chunk on this card (IQ1_M with STRATA_MMQ_IQ1M=0 or without #169's tile).  Before #113 one such
// layer turned the whole split off.
const SplitPlan& the_split_plan() {
    static const SplitPlan p = split_plan(strata::kernels::cpu::expert_layout().native, mmq_plan().layer);
    return p;
}
bool split_layout_usable() { return the_split_plan().usable; }
bool split_layout_full() { return the_split_plan().full; }
bool split_layer(int64_t l) {
    return the_split_plan().usable && l >= 0 && (size_t) l < mmq_plan().layer.size() && mmq_plan().layer[(size_t) l];
}
// the largest gate/up and down matrix of the layers on MMQ (#113: only those run split): a split group slot's size
void split_group_bytes(int64_t n_layers, size_t& gub, size_t& db) {
    const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
    gub = db = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (!split_layer(l)) continue;
        gub = std::max(gub, mmq::matrix_bytes(lay0.fmt[(size_t) l].gu_type, FF2, N));
        db = std::max(db, mmq::matrix_bytes(lay0.fmt[(size_t) l].d_type, N, FF));
    }
}
// the FP16 buffers (Xs, Hh): the FP16 path's, or pf_wmma's activations and down input
bool fp16_bufs(const MmqPlan& mp) { return mp.fallback || pf_wmma(); }
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  `src`: the layout streams experts (Prefill::init got an ExpertSource; without one
// no chunk takes the streamed walk, so no chunk is fused).  The fork's layout gates are fused_ring()'s.
bool fused_layout(size_t T, bool src) {
    return N == 2560 && FF == 640 && src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes, for Tm tokens.
// MMQ's (the fork's): R = mmq_rows_cap(Tm) rows per sub-product (#34), an FP16 fallback layer's GU the layer's rows.
// With `fused` each is also at least what the fused path keeps there (upstream: the grouping tables in GU, int8 H in
// H, per-token int8 activations in Xq).  Upstream shrinks MMQ's share to a last chunk below stream_all_min(); the fork
// keeps MMQ's full size, because a layer the fused kernels do not take (an FP16 fallback layer, IQ1_M; an MMQ format
// they do not cover) runs the whole chunk in these buffers - so the fused layout forgoes P3's smaller buffers here.
struct MoeBufs { size_t gu, h, xq, hq; };
MoeBufs moe_bufs(size_t Tm, int64_t n_expert, bool fused) {
    const MmqPlan& mp = mmq_plan();
    const size_t R = (size_t) mmq_rows_cap((int64_t) Tm);
    // (GU: the FP16 path - a fallback layer - uses the layer's rows)
    MoeBufs b{(mp.fallback ? Tm * K : R) * FF2, R * FF, mmq::q8_bytes((int64_t) R, N), mmq::q8_bytes((int64_t) R, FF)};
    if (fused) {
        b.gu = std::max(b.gu, (fused::group_bytes((int64_t) (Tm * K), (int) n_expert) + 3) / 4);
        b.h = std::max(b.h, (fused::act_bytes((int64_t) (Tm * K), FF) + 3) / 4);
        b.xq = std::max(b.xq, fused::act_bytes((int64_t) Tm, N));
    }
    return b;
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused) {
    const MmqPlan& mp = mmq_plan();
    Alloc a; a.count_only = true; bool ok = true;
    const MoeBufs mb = moe_bufs(T, n_expert, fused);
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * FF, ok);
    a.take<float>(T * FF, ok); a.take<uint16_t>(T * FF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mmq::q8_bytes((int64_t) T, N), ok);
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        // APR: carve's m.Xr - counted here too, or the MoE set outgrows the region carve sizes from this
        if (strata::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return a.used;
}
}

// The first BF16 and the first FP16 GEMM of a process each pay a one-time library / code-object load in hipBLAS (1.2 s and
// 1.0 s on an R9700, hipBLASLt 1.2.0: STRATA_COLD_TRACE), which the first prompt then carries (a 700-token prompt: 5.9 s,
// 3.5 s of it these).  One tiny product of each type, on a handle and stream of its own, moves that cost out of the first
// request; generate.cpp starts it on a thread before the expert arena loads, so it costs no start-up time, and
// Prefill::init waits for it.  The outputs go to scratch buffers of their own, so no later result changes.
// STRATA_PREFILL_WARM=0 turns it off.
void warm_gemm_libraries(int device) {
    static const bool off = [] { const char* e = std::getenv("STRATA_PREFILL_WARM"); return e != nullptr && e[0] == '0'; }();
    if (off) return;
#if defined(STRATA_USE_HIP)
    static std::mutex mu;
    static unsigned done_mask = 0;   // per device: each card loads its own code objects
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done_mask & (1u << device)) return;
    done_mask |= 1u << device;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (prev != device && cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t T = 64, Nn = 64, K = 320;
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    cudaStream_t st = nullptr;
    bool ok = cudaStreamCreate(&st) == cudaSuccess && cudaMalloc((void**) &x, (size_t) T * K * 2) == cudaSuccess &&
              cudaMalloc((void**) &w, (size_t) Nn * K * 2) == cudaSuccess && cudaMalloc((void**) &y, (size_t) T * Nn * 4) == cudaSuccess;
    if (ok) {
        Gemm gm;
        std::string err;
        ok = gm.init((void*) st, T * K, err);
        if (ok) {
            cudaMemsetAsync(x, 0, (size_t) T * K * 2, st);
            cudaMemsetAsync(w, 0, (size_t) Nn * K * 2, st);
            gm.bf16(x, w, y, T, Nn, K);
            gm.f16(x, w, y, T, Nn, K);
            cudaStreamSynchronize(st);
        }
    }
    (void) cudaGetLastError();
    if (x) cudaFree(x);
    if (w) cudaFree(w);
    if (y) cudaFree(y);
    if (st) cudaStreamDestroy(st);
    if (prev != device) cudaSetDevice(prev);
    if (ok)
        std::fprintf(stderr, "strata prefill: warmed the BF16 and FP16 GEMM libraries on GPU %d in %.0f ms (STRATA_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
#else
    (void) device;
#endif
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) src; (void) cache; (void) host_res; (void) stream; (void) borrow;
    (void) borrow_bytes;
    m.T = chunk > 0 ? chunk : 1;
    return strata::metal_engine::window_ensure(g, ss, ss.qsa_states[ss.qsa_primary()].max_cells, err);
#endif
    sync_prefill_geom(g, ss.k);
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.hc != 4 || g.n_expert < 1 || ss.k <= 0 || ss.k > 32) {
        err = "prefill: unsupported geometry"; return false;
    }
    {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].n_embd != N || lay.fmt[l].n_ff != FF) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are " + std::to_string(lay.fmt[l].n_embd) +
                      " x " + std::to_string(lay.fmt[l].n_ff) + ", expected " + std::to_string(N) + " x " + std::to_string(FF);
                return false;
            }
        // xeno (merge 0.1.45): upstream's NVFP4 experts carry per-expert scales (a 16-byte tail: s_gate, s_up, s_down)
        // that its own expert walk applies (grp_tail, swiglu_scaled, row_sd in the combine, the FP16 dequant's scale
        // arguments).  The fork's walk (the #34 sub-products, the #29 group gather, the expert split and the wave) and
        // its FP16 path do not carry them, so an NVFP4 layer would read unscaled weights: refused, not wrong
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].tail_off != 0) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are NVFP4: the fork's prompt path does not "
                      "apply their per-expert scales yet (merge 0.1.45)";
                return false;
            }
        // APR: the sign vectors on this device, once (hadamard_device_signs takes a mutex and, the first time per
        // device, cudaMallocs its copy): run_impl reads m.had_sx / m.had_sh
        m.had_sx.assign(lay.native ? lay.fmt.size() : 0, nullptr);
        m.had_sh.assign(m.had_sx.size(), nullptr);
        for (size_t l = 0; l < m.had_sx.size(); ++l) {
            if (lay.fmt[l].had_gu)
                m.had_sx[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].gu_signs, (int) lay.fmt[l].n_embd);
            if (lay.fmt[l].had_d)
                m.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
        }
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the CPU share's staged-chunk limit, before the ring is sized below (a caller that sizes loans first armed it)
    arm_cpu_share(cpu_pool_ != nullptr);
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && cudaHostAlloc((void**) &m.hand[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (next_ != nullptr && handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](cudaEvent_t& e) { return e != nullptr || cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (STRATA_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        m.stager->xsrc = m.src;   // #11: NVMe-tier experts are read from the pack
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353: ... but a source answers transient() for every blob it copies out of the GGUF, including the ones whose
        // pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).  Those copies are memcpy
        // from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So ask the OS: the SSD
        // profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it cannot tell, keep it).
        if (files && !stv) {
            const char* ev = std::getenv("STRATA_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32) : files ? 32 : std::max(2, std::min(4, hw / 4));
        if (files && std::getenv("STRATA_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        // pp-opt: with files, each thread claims runs of neighbouring blobs and reads them as one request (copy_blobs);
        // STRATA_STAGER_BATCH=1 is the A/B arm (one blob per request, as before)
        {
            const char* bv = std::getenv("STRATA_STAGER_BATCH");
            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {   // #42: the mapped grouping tables (bounds: bounds_dev's size)
        const size_t need = 3 * T * K + (size_t) (4 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess)) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spill = m.borrow_spill;
    o.owned = &m.owned;
    const auto t_alloc = Clock::now();
    if (borrow == nullptr) {
        // its own buffers: one allocation carved like a borrowed region.  One cudaMalloc per buffer (hundreds of
        // stream-all ring slots) took ~2.5 s of TTFT under WDDM (#30, strata-claude-merge-decode ts_B)
        // (upstream a26fcbcd: priced for the MoE layout carve picks - the fused one only with an ExpertSource)
        const uint64_t need = bytes_needed(g, ss, chunk, src != nullptr);
        void* block = nullptr;
        if (cudaMalloc(&block, (size_t) need) != cudaSuccess) {
            err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
            return false;
        }
        m.owned.push_back(block);
        o.base = (uint8_t*) block;
        o.cap = need;
    }
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
        // this stage's device decides, once, here (init runs on the stage's own device): its gr_* kernels write the
        // image its GEMMs read, and set_act_f16 writes that device's symbol
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
        set_act_f16(m.f16_io);
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;   // what reaches FP16's range
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        // the hyper-connection's xn16 straight as the FP16 the tensor-core GEMM reads (its two readers then skip the
        // conversion pass; the same values): STRATA_XN_F16=0 keeps the BF16 image
        static const bool xn_env = [] { const char* e = std::getenv("STRATA_XN_F16"); return e == nullptr || e[0] != '0'; }();
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    if (!carve(T, &o, 0)) {   // #122: the worst case (a relayout sizes the stage for a request's end)
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    std::fprintf(stderr, "strata prefill: chunk %lld, %.0f MiB of device buffers (%s), %d ring slots, laid out in %.0f ms\n",
                 (long long) chunk, (double) o.used / 1048576.0, borrow ? "borrowed" : "own", m.ring, ms_since(t_alloc));
    { int wd = 0; if (cudaGetDevice(&wd) == cudaSuccess) warm_gemm_libraries(wd); else (void) cudaGetLastError(); }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc, int64_t kv_end) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
    m.gated = o.take<float>(T * D, ok); m.inj = o.take<float>(T * HC, ok);
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.  (xeno: the
    // split's routed sum crosses into bo on the relay stream only after the 4070 has read this layer's activations -
    // past gr_broadcast - and m.cs waits for it (ev_done) before the layer's combine, so the next chunk's embedding
    // never meets it.)  bytes_needed still counts bo unless STRATA_EMB_REUSE_ACCOUNT=1 (#1454).
    m.bo = m.emb;
    m.bo_fmt = lane_bo_wire();   // #181 / #183: a narrow wire's receive buffer
    m.bo_wire = m.bo_fmt != BoWire::F32 ? o.take<uint8_t>(bo_wire_bytes(m.bo_fmt, T), ok) : nullptr;
    if (bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        m.fused_bufs = fz;
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz);
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert, fz)});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * (2 * ZV), ok);
        m.q = b.take<float>(T * ZV, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(T * 512, ok);
        m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = fp16_bufs(mp) ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.mmq_rows = mmq_rows_cap((int64_t) T);
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = fp16_bufs(mp) ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * FF, ok); m.sup = c.take<float>(T * FF, ok); m.sh_h = c.take<uint16_t>(T * FF, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xtok = c.take<uint8_t>(mmq::q8_bytes((int64_t) T, N), ok);
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            // APR: the rotated copy of `mixed` that a Hadamard-folded layer quantizes into Xtok (only for such packs;
            // moe_set_bytes counts it in the same place)
            m.Xr = strata::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(FF2 * N, ok); m.dq_d[i] = o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (4 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(ring_cap(T));
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
    m.stage_cells = take_stage(o, ss, s, m.stage, ok, kv_end);
    m.T = (int64_t) T;
    return ok;
}

void Prefill::set_peer_tier(const int32_t* res, std::function<const void*(int32_t)> slot_ptr, int device) {
    impl_->peer_res = res;
    impl_->peer_ptr = std::move(slot_ptr);
    impl_->peer_dev = device;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t kv_end) {
    Impl& m = *impl_;
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o, kv_end)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }
int64_t Prefill::stage_cells() const { return impl_->stage_cells; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) m; (void) mtp; (void) R_rows; (void) next_tokens; (void) n; (void) cell0; (void) err;
    if (why) *why = "the Metal window feeds the draft layer itself";
    return false;
#endif
    const core::OnDevice on_device(m.device);   // the stage's own GPU current (a layer split's drafter: the last stage)
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    static const bool off = [] { const char* v = std::getenv("STRATA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).  xeno #152: on by default, as upstream - with --kv-resident (D2x) the
    // drafter's own pass costs several times this one per chunk; the measurements and the decision are in #152
    static const bool ring_ok = [] { const char* v = std::getenv("STRATA_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off) return decline("STRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and STRATA_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; STRATA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = std::getenv("STRATA_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) cudaStreamSynchronize(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        // #1996: bh is on this stack and tk is refilled every pass: both go up through pinned slots
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, tk.data(), (size_t) nb * 4, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    // xeno (merge 0.1.42): upstream's layer-split help (STRATA_PREFILL_HELP=1, 4175cbcb; 81af1da0's no-P2P peer share
    // rides on it) streams and computes a share of this stage's experts on the next stage's GPU through upstream's
    // PeerPrefill, which the fork's prompt path does not have (merge 0.1.38).  Unset: nothing to do, as upstream.  Set:
    // declined - generate.cpp prints it and the stage reads its prompts alone
    static const bool want = [] { const char* e = std::getenv("STRATA_PREFILL_HELP"); return e != nullptr && std::atoi(e) != 0; }();
    if (helper == nullptr || helper == this || !want) return true;
    err = "the fork's prompt path does not run upstream's layer-split prompt help (STRATA_PREFILL_HELP, merge 0.1.42)";
    return false;
}

bool Prefill::set_peer(core::PeerExperts* peer, int64_t, std::string& err) {
    // xeno (merge 0.1.38): upstream's peer share of the prompt path (PeerPrefill: the peer's rows of each chunk, its
    // ring and compact buffers; 0.1.42: also without P2P, through mapped host memory) is not ported into the fork's
    // prompt path (the expert split #35, the wave, the copy issuer, the expert order #41).  --peer-device keeps its
    // decode tier; the prompt path stays on the primary, as upstream's --peer-prefill-rows 0 (generate.cpp prints why
    // and goes on)
    if (peer == nullptr || !peer->valid()) return true;
    err = "the fork's prompt path does not run upstream's peer share of the prompt (merge 0.1.38)";
    return false;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_split_layout(bool on) { g_split_layout = on; }
bool Prefill::split_layout_full() { return strata::prefill::split_layout_full(); }
bool Prefill::split_wave_ok() { return wave_ok(the_split_plan()); }
std::vector<int> Prefill::split_one_card_layers() { return the_split_plan().one_card; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }

// #122 kv_end (the fork's) and upstream's `src` (a26fcbcd: carve picks the fused MoE layout only with an ExpertSource):
// one count; the bool overload is upstream's four-argument form (prefill.hpp: why)
uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               int64_t kv_end, bool src) {
    sync_prefill_geom(g, ss.k);
    return bytes_needed_impl(g, ss, chunk, kv_end, src);
}

// --prefill-pipe (opt-in; STRATA_PREFILL_PIPE): a layer split reads a prompt as a pipeline - stage s reads chunk c while
// stage s+1 reads chunk c-1. A stage-chunk costs its layers x (b + a C): a fixed part per chunk (b: the pass over the
// layer's experts - dequantized, or streamed over PCIe where they are not in VRAM) and a part per token (a). The prompt
// then takes about sum_i (b + a C_i) + (S - 1) max_i (b + a C_i) for chunks C_i over S stages: few large or uneven
// chunks keep the later stages waiting (a 10.7K prompt in a 7680 and a 3011 chunk over four GP100 dies: the first
// stage carried 24 of 36 s), many small ones pay b again and again. In units of a that is k r + n + (S - 1)(r + C) for
// k chunks of C tokens (the last one the rest) and r = b/a, so the rule tries every chunk count from the fewest the
// buffers allow, each chunk evened out on the 256-token grid and at least 512, and keeps the cheapest - when it beats
// today's split (chunks of `cap`, the last the rest) by 3%. r differs by an order of magnitude between rigs: ~700 tokens
// on four GP100 dies (every expert in VRAM, slow arithmetic), ~5000 on two RTX 3090 Ti (fast arithmetic, part of the
// experts streamed per chunk), and a wrong r costs (1024 on two RTX 4090: 22-36% slower). The engine neither guesses r
// nor learns it from the prompts it serves - that made a prompt's chunks, and so its output bits, depend on how busy
// the PC happened to be: setup's --calibrate measures it once (tools/calibrate.py) and writes `--prefill-pipe <r>`.
// `--prefill-pipe 1` needs no r: STRATA_PREFILL_EQUAL's rule - today's chunk count evened out, only when today's last
// chunk has stream_all_min() tokens or more.  A chunk that size streams every expert its stage does not hold, a shorter
// one only the experts it routes to: a tail of a few tokens is nearly free, and evening it out would add a full pass
// (two RTX 4090, a prompt 25 tokens past 8192: 25% slower).  --calibrate tries it like the other values.
namespace {
double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (STRATA_PREFILL_PIPE, else 0)
double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}
}  // namespace
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
namespace {
// b/a in whole tokens: 0 for none (or NaN), at most 2^20 (llround of an infinity is undefined - `pipe=inf` parses)
int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }
}  // namespace
int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }
// In whole tokens (r rounded): integer sums and a 97/100 test, so a near-tie cannot fall one way in one build and the
// other way in another (the same chunks as the double version for every whole r: an exact 97% is not better).
int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        // `--prefill-pipe 1`: STRATA_PREFILL_EQUAL's rule (#693, generate.cpp equal_chunk) - today's chunk count, evened
        // out on the 256-token grid, only when today's last chunk streams every expert anyway (stream_all_min tokens or
        // more): evening a short tail out would add a full pass over the experts (two RTX 4090: 25% slower)
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "strata prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src) {
    sync_prefill_geom(g, ss.k);
    return bytes_needed_impl(g, ss, chunk, 0, src);
}

// What `init` really allocates when the prompt path owns its buffers (no loan).  xeno #30: init takes them as ONE
// cudaMalloc of bytes_needed (upstream: one per buffer, each rounded up to a 2 MiB page - its count rounded every take),
// so the owned price is that block, rounded up to the allocation's 2 MiB page.
uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    constexpr uint64_t kPage = 2ull << 20;
    return (bytes_needed_impl(g, ss, chunk, 0, src) + kPage - 1) / kPage * kPage;
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    int64_t kv_end, bool src) {
    // the same allocation sequence as `init` (`carve`), counted - with the MoE layout `carve` picks for the same source
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: emb, R, xn (F-1: only in the unfused arm), grs, xn16, lo, lo16, gated, inj,
    // mixed, mixed_bf, mixed_h, bo (aliases emb in carve, #1454: still counted unless STRATA_EMB_REUSE_ACCOUNT=1),
    // bo_wire.  (Upstream gates this corrected count - xn only when unfused, grs counted - on STRATA_RING_BYTES; the
    // fork has counted it so since 0.1.37, and keeps it whatever that switch says: the served loan does not move.)
    f(T * N); f(T * D);
    if (gr_unfused()) f(T * D);   // F-1: xn only in the unfused arm (carve's order)
    f(T * HC);
    o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); f(T * LR); o.take<uint16_t>(T * LR, ok);
    f(T * D); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(T * N);   // bo: aliases emb in carve; still counted unless STRATA_EMB_REUSE_ACCOUNT=1
    if (const BoWire f = lane_bo_wire(); f != BoWire::F32) o.take<uint8_t>(bo_wire_bytes(f, T), ok);   // #181 / #183: bo_wire
    const bool f16_io = prompt_f16();   // the current device's mode (the stage's), as Prefill::init will decide it
    if (bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const uint64_t trunk = o.used, gdn = gdn_set_bytes(T), qsa = qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                   moe = moe_set_bytes(T, g.n_expert, fused_layout(T, src));
    o.take<uint8_t>((size_t) std::max({gdn, qsa, moe}), ok);
    // #38 STRATA_PREFILL_BUFFERS=1: where the prompt path's borrowed bytes go (the shared set is the largest of three)
    static const bool breakdown = [] { const char* v = std::getenv("STRATA_PREFILL_BUFFERS"); return v && std::atoi(v); }();
    struct Report {
        bool on; size_t T; uint64_t trunk, gdn, qsa, moe; const Alloc& o;
        ~Report() {
            if (!on) return;
            auto mib = [](uint64_t b) { return b / 1048576.0; };
            std::fprintf(stderr, "strata prefill: buffers for %zu tokens: trunk %.0f MiB, shared set %.0f MiB (gdn %.0f, "
                                 "qsa %.0f, moe %.0f), the rest %.0f MiB\n", T, mib(trunk), mib(std::max({gdn, qsa, moe})),
                         mib(gdn), mib(qsa), mib(moe), mib(o.used - trunk - std::max({gdn, qsa, moe})));
        }
    } report{breakdown, T, trunk, gdn, qsa, moe, o};
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(FF2 * N, ok); o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (4 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    for (int i = 0; i < ring_slots(ring_cap(T)); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    f(T * N);
    f((size_t) strata::kernels::NG_HC_DIM);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok, kv_end);
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    // (xeno: the ring bytes_needed counts - ring_slots(ring_cap(T)), the split layout's one-card cap included)
    return bytes_needed(g, ss, chunk, src) - (uint64_t) ring_slots(ring_cap((size_t) chunk)) * (uint64_t) MAXBLOB();
}

int64_t Prefill::ring_default_slots() {
    return (int64_t) std::min(pinned_ring_slots(), ring_cap());   // ring_slots' 0.1.39 ring
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    // 0.1.39b (#583, measured on the RTX 5070): giving up ring slots for a bigger chunk paid where 0.1.39's ring held
    // the chunk at 4096 or less (IQ3_XXS 32K prompts +14% to +26%: 4096/384 -> 6656/56) and lost where 0.1.39 already
    // read 6144-token chunks (the Coder: 6144/384 -> 7936/199, 32K -12%).  From kKeepRingChunk on the ring keeps its
    // 0.1.39 size and the scan only looks for a bigger chunk next to it (IQ3_XXS unpinned 6144/96 -> 6912/96: +9%).
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

// the unpinned arm keeps its measured 96 (the PR's rule; the byte budget would have been ~49 slots on IQ3_S)
int64_t Prefill::ring_max_slots() {
    return g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) std::min(96, ring_cap());
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::arm_cpu_share(bool applies, bool by_default) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0 && !g_share_default) {
        g_share_default = true;
        std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks below 1024 tokens (the idle CPU "
                             "takes some of the experts the GPU would stream; answers can differ slightly from 0.1.40.3, "
                             "mean KL ~0.004). STRATA_PREFILL_CPU_SHARE=0 turns it off.\n");
    }
#else
    (void) by_default;
#endif
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
}

bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return 0; }   // xeno (merge 0.1.45): the fork's walk has no STRATA_MMQ_DIRECT

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each synchronized, to show
// which first calls pay a one-time cost (library / code object loads).
struct ColdTrace {
    bool on; int n = 0; std::chrono::steady_clock::time_point t0;
    ColdTrace() { const char* e = std::getenv("STRATA_COLD_TRACE"); on = e != nullptr && e[0] == '1'; }
    bool begin() {
        if (!on || n >= 80) return false;
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(), (long long) T,
                     (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        static uint16_t* scratch = nullptr;
        static int64_t cap = 0;
        if (w->elements > cap) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc((void**) &scratch, (size_t) w->elements * 2) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
    const bool ct = g_cold.begin();
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

}  // namespace

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfWaitHost, kPfSplitSend, kPfTables, kPfHcWrite, kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "wait host", "split send",
                                        "mmq tables", "hc write"};
// "wait host" (#31): marked after the last kernel an expert enqueues, so the time until the next expert's work reaches
// the stream is the GPU idle while the launching thread is elsewhere (a stager or issuer wait, a copy issue); it used
// to land on "dequant", the phase before it.  "hc write" (upstream 0.2.0, aef32e22): the hyper-connection write-back
// (and the next half's norm), which used to be charged to the phase before it.
struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    timeline::GpuClock* clk = nullptr;   // #33: STRATA_TIMELINE - the same marks on the compute lane
    int lane = 0;
    int64_t layer = -1;
    void mark(int phase, cudaStream_t s) {
        if (clk) clk->mark(lane, kPfNames[phase], s, layer);
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (clk) clk->resolve(false);
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    // #35: a lane run on its own (serve: a part the lent wave layout holds but whose lane chunk does not run split)
    // reads every chunk itself.  With the link attached it read every other chunk and planned the 4070's stream for
    // a lane 2 that never ran: the issuer waited for it forever (serve_wave_mixed: 6,000 then 3,500 tokens)
    struct WaveDetach {
        Impl& m;
        std::shared_ptr<WaveLink> held;
        explicit WaveDetach(Impl& i) : m(i) { if (m.wave && !m.in_wave) held = std::move(m.wave); }
        ~WaveDetach() { if (held) m.wave = std::move(held); }
    } wave_detach{m};
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // #122: a streamed chunk stages [0, p0) and appends its cells after them in a pool sized for the request's end;
    // a prompt past it would write into the lent expert slots after the pool - refuse it instead
    if (pos0 + n > m.stage_cells) {
        err = "prefill: the KV staging pool holds " + std::to_string(m.stage_cells) + " cells and this prompt ends at " +
              std::to_string(pos0 + n) + " (lay the prompt path out for the request's end: relayout's kv_end)";
        return false;
    }
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : false;
    }();
    // xeno: never in a wave (#35 D7) - the prefetch of layer l+1's prefix is queued after layer l's attention, before
    // this lane waits for the other lane's chunk to publish layer l+1, whose appends to the host copy it would miss
    const bool kv_prefetch = kv_prefetch_on && !m.wave;
    if (kv_prefetch) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's planned flag.
    // (xeno: upstream's layer split help - set_stage_helper, single_chunk_ - is not ported: the segment's `single` flag
    // only ever chose it)
    (void) forced_single;
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    // xeno #35 D7: a wave lane reads every other chunk of the buffers' size (the lanes' hand-off is keyed by c0 / C).
    // The pipe plans only a layer split's chunks (stage_count() > 1) and the wave never runs on one, so this holds; a
    // forced chunk in a wave is refused rather than read in a different cut than the other lane's
    if (m.wave && C != m.T) {
        err = "prefill: a wave lane reads in the buffers' " + std::to_string((long long) m.T) + "-token chunks, not " +
              std::to_string((long long) C);
        return false;
    }
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    PfTimer pt;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // #33: STRATA_TIMELINE - the compute stream's phases (the marks above) and every expert copy on the copy stream,
    // each on its own clock (the copies are recorded by whichever thread issues them)
    timeline::GpuClock clk_compute, clk_copy;
    const bool lane2 = m.wave && m.wave_lane == 1;   // #35 D7: the wave's second lane on its own timeline lanes
    const int tl_compute = timeline::lane(lane2 ? "gpu0 compute (prefill, lane 2)" : "gpu0 compute (prefill)"),
              tl_copy = timeline::lane(lane2 ? "gpu0 copy engine (prefill, lane 2)" : "gpu0 copy engine (prefill)");
    if (timeline::enabled()) {
        clk_compute.anchor(cs);
        clk_copy.anchor((cudaStream_t) m.copy);
        pt.clk = &clk_compute;
        pt.lane = tl_compute;
    }
    timeline::Span run_span("prefill run", n, pos0);
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("STRATA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ple_batch_bytes(ss.ple.w, false) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, C](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(C, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    // #35 D7: a wave lane reads every other chunk; a failure wakes the other lane
    WaveLink* const wave = m.wave.get();
    const int64_t stride = wave ? 2 * C : C;
    struct WaveFail { WaveLink* w; bool done = false; ~WaveFail() { if (w && !done) w->fail(); } } wave_fail{wave};
    // #35 D7: a wave lane that is done (or fails) no longer holds the shared stream back; the second to finish joins it
    struct WaveStreamDone {
        Impl& m;
        ~WaveStreamDone() {
            if (!m.wave) return;
            // lane 1 owns its plan; lane 2 asks the link for this run's owner (never a pointer from an earlier run)
            SplitTier* x = m.wave_lane == 0 ? m.split.get() : m.wave->owner_now();
            if (m.split) m.split->xs = m.split.get();
            if (!x || !x->plan_live || (m.wave_lane == 1 && x->lanes_expected < 2)) return;
            SplitTier::publish(m.wave_lane == 1 ? x->consumed1 : x->consumed, SplitTier::kNever);
            if (x->lanes_done.fetch_add(1) + 1 == x->lanes_expected) x->join_issuer();
        }
    } wave_stream_done{m};
    if (m.split) m.split->xs = m.split.get();   // #35 D7: a run starts on its own tier (lane 2 attaches below)
    if (hand_in_ == nullptr) stopped_at_ = -1;
    for (int64_t c0 = wave ? m.wave_lane * C : 0; c0 < n; c0 += stride) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        const int64_t chunk_i = c0 / C;   // the chunk's index in the prompt (the wave hand-off's key)
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them).  xeno: never in a wave - the other lane would wait for a chunk
        // this one no longer reads; the read then goes to its end (stopped_at() stays -1)
        if (c0 > 0 && hand_in_ == nullptr && !wave && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (std::getenv("STRATA_TRACE")) { std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = std::min(C, n - c0), p0 = pos0 + c0;
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
        ++stats_.chunks;
        clk_copy.resolve(false);   // the previous chunk's issuer has joined
        timeline::Span chunk_span("prompt chunk", c0, T);
        pt.layer = -1;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        const double tl_embed = timeline::enabled() ? timeline::now_us() : 0;   // (xeno #33)
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_ev_ != nullptr) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs);   // (upstream) a later layer-split stage has R
        if (tl_embed > 0) timeline::complete("embed (host)", tl_embed, timeline::now_us(), c0, T);
        // ---- the PLE rows of the whole chunk, one batched SSD request, read on a thread (see ple_gather).  Only the
        // PLE block at layer 1 reads them, so the chunk waits for them there (ple_take below).  #31: the first chunk's
        // rows used to be read in line here, 672 ms of an 8K prompt with the GPU idle; now they are read while the
        // embeddings and layer 0 run.  Later chunks' rows are read a chunk ahead, as before.
        auto ple_read = [&ple_gather, &ple_next_err](int64_t c, int b) {
            return std::async(std::launch::async, [&ple_gather, &ple_next_err, c, b] {
                strata::aux_cpus::pin_current_thread();   // --aux-cpus (upstream; Linux only)
                timeline::name_thread("ple read-ahead");
                timeline::Span sp("ple read-ahead", c);
                return ple_gather(c, b, ple_next_err);
            });
        };
        if (ple_on && !ple_next.valid()) ple_next = ple_read(c0, ple_buf);
        // STRATA_PREFILL_PLE_AHEAD=0 takes the rows here, before the layers (the A/B: the old in-line read)
        static const bool ple_ahead_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_PLE_AHEAD");
            return v == nullptr || std::atoi(v) != 0;
        }();
        // upstream 0.1.38 (ple_land): taken once per chunk - at layer 1, or at the end of a stage that ends before it
        bool ple_pending = ple_on;
        auto ple_take = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            timeline::Span ple_span("ple rows (host)", c0);
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            if ((m.ple_pageable[ple_buf].empty()
                     ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.cs)) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {   // upstream 0.1.38 (4f7b3e8): checked
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (c0 + stride < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = ple_read(c0 + stride, ple_buf ^ 1);
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);   // since 4935d9b: the wait for the rows, not the whole read
            return true;
        };
        if (ple_on && !ple_ahead_on && !ple_take()) return false;   // A/B: the rows before the layers
        if (wave && c0 > 0) {
            prev[0] = c0 >= 2 ? (int32_t) tokens[c0 - 2] : prev0[1];
            prev[1] = (int32_t) tokens[c0 - 1];
        }
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        {
            timeline::Span steps_span("qsa steps (host)", c0, T);
            for (int64_t t = 0; t < T; ++t)
                strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
            // #1712 (upstream): from a pinned buffer, not the pageable vector
            if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
                err = "prefill: the QSA step records' upload failed";
                return false;
            }
        }

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        // xeno #56: upstream 0.1.30 streams every expert from 1024-token chunks; the split layout (#32/#35) keeps
        // split_min() (#119: STRATA_PREFILL_SPLIT_MIN, default 2048), which its one-card MoE buffers and wave lanes are sized for
        const bool stream_all = m.ring > STAGE && T >= (g_split_layout ? split_min() : stream_all_min()) &&
                                m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined).  xeno (merge 0.1.42): the share's default never
        // applies with the 4070 tier either (a peer tier without the split layout; cpu_share_env covers the split)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked &&
            (cpu_share_explicit() != -2.0 || m.peer_res == nullptr)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        // #32 S4: expert_split for this chunk (MMQ layers of a native pack whose peer tier is set)
        bool split_on = split_env_on() && m.peer_res != nullptr && m.peer_dev >= 0 && m.src != nullptr && split_layout_usable();
        if (split_on && (!m.split || m.split->T < m.T)) {
            m.split.reset();
            std::string se;
            size_t gub = 0, db = 0;
            split_group_bytes(g.n_layers, gub, db);
            auto sp = std::make_unique<SplitTier>();
            if (!m.relay && !make_stream(&m.relay, wave_priority(m.wave && wave_lane_high(m.wave_lane)))) m.relay = nullptr;
            sp->high = m.wave && wave_lane_high(m.wave_lane);
            if (m.wave && m.wave_lane == 1) { sp->lane_tag = ", lane 2"; sp->stream_owner = false; }
            // #35 D7: the stream feeds both lanes' layer.  #188: also when this run is a lane on its own (a short part,
            // WaveDetach holds the link): the tier lives on, so the first request's size used to fix the ring for the
            // whole session (96 slots after a short first part, the issuer 35 % in `split ring full`), and boot priced
            // the wave ring anyway (split_device_bytes)
            if ((m.wave || wave_detach.held) && m.wave_lane == 0) sp->RING = SplitTier::kWaveRing;
            if (m.relay && sp->init(m.peer_dev, m.T, m.g->n_expert, gub, db, (size_t) MAXBLOB(), m.src, se)) {
                if (timeline::enabled()) sp->clk_relay.anchor(m.relay);
                m.split = std::move(sp);
            }
            else std::fprintf(stderr, "strata prefill: expert_split off: %s\n", se.empty() ? "no relay stream" : se.c_str());
        }
        // #115 (scrutiny): a wave lane whose split did not init (the 4070 out of memory) must fail the wave, not run on
        // one card: the other lane waits for its plan (wait_split_owner) or its stream (consumed1) and would hang.
        if (wave && split_on && !m.split) {
            err = "prefill: a wave lane's expert split did not start (see the expert_split line above); restart without "
                  "STRATA_PREFILL_WAVE";
            return false;
        }
        // #133 (scrutiny): a full split keeps only a short one-card ring (ring_cap), so a chunk the split should take but
        // cannot (the 4070 out of memory) would crawl through the per-expert path under the split's name - fail it, as
        // the moe_tokens check did before #133.  A partial split's one-card path holds the chunk and runs it
        if (split_on && !m.split && split_layout_full() && (int64_t) T >= split_min()) {
            err = "prefill: the expert split did not start (see the expert_split line above) and this " +
                  std::to_string(T) + "-token chunk cannot run on one card in the split layout; restart without "
                  "STRATA_PREFILL_EXPERT_SPLIT";
            return false;
        }
        const bool split_base = split_on && m.split != nullptr;   // #35 D7: the wave's lane 1 plans with full chunks
        split_on = split_base && T >= split_min();   // every candidate expert streams: big chunks only
        // peer: a 4070 slot or -1; pack: #11, its job reads the pack (blob is null for that and for a CS-T transient one)
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; int32_t peer; bool pack; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        const double tl_plan = timeline::enabled() ? timeline::now_us() : 0;
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                for (int32_t ei = 0; ei < m.g->n_expert; ++ei) {
                    const int32_t e = expert_at(l, ei, m.g->n_expert);   // #41 gate 2
                    if (cuda0_owns(m, l, e)) continue;
                    if (split_on && split_layer(l)) break;   // #32 S4: the layer's routed experts run on the 4070
                    const int32_t ps = m.peer_res ? m.peer_res[(size_t) l * m.g->n_expert + e] : -1;
                    // CS-T: a transient blob is copied by the source into the stager's buffer (not asked for here)
                    const bool transient = ps < 0 && m.src->transient(l, e);
                    const uint8_t* b = ps >= 0 || transient ? nullptr : m.src->blob_stable(l, e);   // (upstream 667f2eca: DMA'd later)
                    // a null blob is #11's NVMe tier only when the host does not hold the expert (on NVMe, deferred,
                    // GPU-owned: read from the pack, do not admit); from a source that holds it, a failed blob - an
                    // error, as upstream (a pack read there would abort: such a source cannot read the pack)
                    const bool from_pack = ps < 0 && !transient && b == nullptr;
                    if (from_pack && m.src->resident(l, e)) { err = "prefill: expert source has no blob"; return false; }
                    const int tier = ps >= 0 ? 2 : from_pack ? 3 : m.src->pinned(l, e) ? 0 : 1;
                    ++stats_.src_n[tier];
                    stats_.src_bytes[tier] += lay0.blob_bytes(l);
                    int job = -1;
                    if (transient) {
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else if (ps < 0 && (from_pack || !m.src->pinned(l, e))) {
                        job = (int) js.size();
                        js.push_back({b, (size_t) lay0.blob_bytes(l), nullptr, (int32_t) l, e});
                    }
                    seq.push_back({(int32_t) l, e, b, job, ps, from_pack});
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) seq_start[(size_t) l] = seq.size();
            m.stager->start(std::move(js));
        }
        if (tl_plan > 0) timeline::complete("stream plan (host)", tl_plan, timeline::now_us(), (int64_t) seq.size(), c0);
        // #32 S4: the 4070's stream plan, its stager and its issuer for this chunk (joined when the chunk ends)
        struct SplitJoin { SplitTier* sp; ~SplitJoin() { if (sp) sp->join_issuer(); } } split_join{nullptr};
        // #35 D7: in a wave, lane 1 plans the whole prompt at its first chunk (units of two chunks) and lane 2
        // consumes that stream; a lane whose chunk does not run split steps over its share of the unit
        const bool wave_split = wave != nullptr && m.split != nullptr;
        const size_t unit = wave ? (size_t) (chunk_i / 2) : 0;
        if (wave_split && m.wave_lane == 1 && split_base && m.T >= split_min()) {
            // lane 1's first chunk is full (this lane has a chunk), so it planned the stream: consume it
            SplitTier* owner = wave->wait_split_owner();
            if (owner == nullptr) { err = "prefill: the other wave lane failed"; return false; }
            m.split->xs = owner;
        }
        if (wave_split && !split_on && m.split->xs->plan_live) {   // this chunk runs on one card: pass the unit
            SplitTier& x = *m.split->xs;
            const size_t end = x.seq_start[(unit + 1) * (size_t) (x.layers + 1) - 1];
            auto& mine = m.wave_lane == 1 ? x.consumed1 : x.consumed;
            if (mine.load(std::memory_order_acquire) < end) SplitTier::publish(mine, end);
        }
        if (split_on && (!wave || (m.wave_lane == 0 && c0 == 0))) {
            SplitTier& sp = *m.split;
            if (sp.issuer.joinable()) sp.join_issuer();   // a failed run's stream
            sp.xs = &sp;
            sp.layers = g.n_layers;
            // lane 2 consumes the plan when it has a chunk (it then attaches: same condition as this plan's)
            sp.lanes_expected = wave && n > m.T ? 2 : 1;
            sp.aborted.store(false);
            const int64_t n_units = wave ? ((n + m.T - 1) / m.T + 1) / 2 : 1;
            sp.seq.clear();
            sp.seq_start.assign((size_t) (n_units * (g.n_layers + 1)), 0);
            sp.unit_jobs.assign((size_t) n_units, {});
            sp.unit_first.assign((size_t) n_units + 1, 0);
            for (int64_t u = 0; u < n_units; ++u) {
                sp.unit_first[(size_t) u] = sp.seq.size();
                std::vector<Stager::Job>& js4 = sp.unit_jobs[(size_t) u];
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    sp.seq_start[(size_t) (u * (g.n_layers + 1) + l)] = sp.seq.size();
                    if (!split_layer(l)) continue;   // #113: this layer runs here (an empty range there)
                    for (int32_t ei = 0; ei < m.g->n_expert; ++ei) {
                        const int32_t e = expert_at(l, ei, m.g->n_expert);   // #41 gate 2
                        if (m.peer_res[(size_t) l * m.g->n_expert + e] >= 0) continue;   // the 4070's own
                        if (cuda0_owns(m, l, e)) continue;   // #133: CUDA0 computes it from its cache
                        if (m.src->pinned(l, e)) {
                            sp.seq.push_back({(int32_t) l, e, -1, 2});
                        } else {
                            // CS-T: a transient blob is copied by the source (the plan outlives the blob).  Else null is
                            // #11's NVMe tier when the host does not hold the expert - the 4070's stager reads it from
                            // the pack; from a source that holds it, a failed blob (an error, as upstream)
                            const bool transient = m.src->transient(l, e);
                            const uint8_t* b = transient ? nullptr : m.src->blob(l, e);
                            if (!transient && !b && m.src->resident(l, e)) {
                                err = "prefill: expert source has no blob";
                                return false;
                            }
                            sp.seq.push_back({(int32_t) l, e, (int) js4.size(), 3});
                            if (transient) js4.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                            else js4.push_back({b, (size_t) lay0.blob_bytes(l), nullptr, (int32_t) l, e});
                        }
                    }
                }
                sp.seq_start[(size_t) (u * (g.n_layers + 1) + g.n_layers)] = sp.seq.size();
            }
            sp.unit_first[(size_t) n_units] = sp.seq.size();
            sp.routed_only = split_routed_only(T, wave != nullptr, split_routed_max());
            if (sp.routed_only && !sp.arm_skip()) {
                err = "prefill: a routed-only split plan with more than one unit (#142)";
                return false;
            }
            sp.consumed.store(0);
            SplitTier::publish(sp.consumed1, sp.lanes_expected == 2 ? 0 : SplitTier::kNever);
            sp.lanes_done.store(0);
            sp.plan_live = true;
            sp.issued.store(0);
            sp.stager->start(std::move(sp.unit_jobs[0]));
            if (!wave) split_join.sp = &sp;   // a wave's stream is joined by the lane that finishes last (run's end)
            sp.issuer = std::thread([&m, &lay0] {
                SplitTier& t = *m.split;
                cudaSetDevice(t.dev);
                timeline::name_thread("prefill split issuer");
                size_t u = 0;    // the unit being issued (its jobs are the stager's)
                for (size_t k = 0; k < t.seq.size(); ++k) {
                    while (k >= t.unit_first[u + 1]) {   // the next unit: its jobs to the stager
                        t.stager->finish();
                        ++u;
                        t.stager->start(std::move(t.unit_jobs[u]));
                    }
                    // #142: routed past it (never waited for): no slot, no copy
                    if (t.routed_only && t.skip[k].load(std::memory_order_relaxed)) {
                        ++t.n_skipped;
                        if (t.seq[k].kind == 3) t.stager->skip_one(t.seq[k].job);
                        // no wake: the consumer waits only for copied (routed) entries, each published below
                        t.issued.store(k + 1, std::memory_order_release);
                        continue;
                    }
                    if (k >= (size_t) t.RING) {
                        const size_t free_at = k - (size_t) t.RING;   // both lanes must have gathered this slot
                        // #178: a wait for a full ring is a span of its own (it was "(no span)" in a trace)
                        const bool full = t.consumed.load(std::memory_order_acquire) <= free_at ||
                                          t.consumed1.load(std::memory_order_acquire) <= free_at;
                        std::optional<timeline::Span> full_span;
                        if (full) full_span.emplace("split ring full", (int64_t) k, t.seq[k].l);
                        if (!SplitTier::wait_above(t.consumed, free_at, t.stop) ||
                            !SplitTier::wait_above(t.consumed1, free_at, t.stop))
                            return;
                    }
                    if (t.stop.load(std::memory_order_relaxed) || t.aborted.load(std::memory_order_acquire)) return;
                    const SplitTier::Entry& en = t.seq[k];
                    timeline::Span issue_span("split issue host", en.l, en.e);   // #178: its copy's (layer, expert)
                    ++t.n_copied;
                    const int rs = (int) (k % t.RING);
                    const size_t bb = (size_t) lay0.blob_bytes(en.l);
                    uint8_t* dst = t.ring + (size_t) rs * t.blob;
                    cudaStreamWaitEvent(t.c, t.used[rs], 0);   // the group that read this slot has gathered it
                    if (t.lanes_expected == 2) cudaStreamWaitEvent(t.c, t.used1[rs], 0);   // and lane 2's (#35 D7)
                    cudaEvent_t c0 = nullptr;
                    // #259 Step 0, STRATA_SPLIT_NO_COPY=1 (a timing diagnostic: the 4070 computes on stale slots, the output
                    // is garbage): the issuer publishes every entry without its host-to-device copy, which bounds what
                    // copying each expert once per part (layer-major) could give
                    static const bool no_copy = [] { const char* v = std::getenv("STRATA_SPLIT_NO_COPY"); return v != nullptr && std::atoi(v) != 0; }();
                    if (en.kind == 2) {
                        c0 = t.clk_c.record(t.c);
                        if (!no_copy) cudaMemcpyAsync(dst, m.src->blob(en.l, en.e), bb, cudaMemcpyHostToDevice, t.c);
                    } else {
                        const uint8_t* hb = nullptr;
                        {
                            timeline::Span ws("split stager wait", en.job, en.l);
                            hb = t.stager->wait(en.job);
                        }
                        c0 = t.clk_c.record(t.c);
                        if (!no_copy) cudaMemcpyAsync(dst, hb, bb, cudaMemcpyHostToDevice, t.c);
                        t.stager->issued_one(en.job, t.c);
                    }
                    cudaEventRecord(t.copied[rs], t.c);
                    t.clk_c.span(t.tl_c, en.kind == 2 ? "copy pinned" : "copy staged", c0,
                                 t.clk_c.record(t.c), en.l, en.e);
                    SplitTier::publish(t.issued, k + 1);
                }
            });
            if (wave) wave->set_split_owner(&sp);
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_one = [&](size_t i) {
                const StreamEntry& en = seq[i];
                const int sl = (int) (i % (size_t) m.ring);
                const auto th = Clock::now();
                timeline::Span issue_span("copy issue", (int64_t) i, en.l);
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                cudaEvent_t tl0 = nullptr;   // recorded right before the copy: never across a host wait
                const char* tl_name = en.peer >= 0 ? "copy peer" : en.job < 0 ? "copy pinned"
                                                           : en.pack ? "copy nvme" : "copy staged";
                if (en.peer >= 0) {
                    // #4: its only copy is on the 4070 - a peer copy (staged through the host by the driver when
                    // the cards have no P2P path)
                    int self_dev = 0;
                    cudaGetDevice(&self_dev);
                    tl0 = clk_copy.record(m.copy);
                    cudaMemcpyPeerAsync(m.stage_dev[sl], self_dev, m.peer_ptr(en.peer), m.peer_dev, bytes, m.copy);
                    ++stats_.experts_dma;
                } else if (en.job < 0) {
                    tl0 = clk_copy.record(m.copy);
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = nullptr;
                    {
                        timeline::Span wait_span("stager wait", en.job, (int64_t) i);
                        hb = m.stager->wait(en.job);
                    }
                    tl0 = clk_copy.record(m.copy);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                clk_copy.span(tl_copy, tl_name, tl0, clk_copy.record(m.copy), (int64_t) i, en.l);
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
        };
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) issue_one(issued++);
        };
        // #30, a x4 link: the copy queue fills and cudaMemcpyAsync blocks (243 us per expert, 5.0 s of an 8K prompt
        // on the launching thread), which then cannot launch the compute - the GPU idles while the link is busy.
        // STRATA_PREFILL_COPY_THREAD=1: a thread issues the stream's copies instead; entry i is issued once entry
        // i - ring is consumed (its `used` event recorded, published through a_consumed), and the compute thread
        // waits on entry k's `copied` event only once the issuer has recorded it (a_issued > k).
        // (upstream D-5) the issuer thread is on by default; STRATA_PREFILL_ISSUER=0 (or the older
        // STRATA_PREFILL_COPY_THREAD=0) issues in line
        static const bool copy_thread_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            if (v == nullptr) v = std::getenv("STRATA_PREFILL_COPY_THREAD");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool use_issuer = stream_all && copy_thread_on;
        // #29: STRATA_PREFILL_GROUP_GATHER=0 keeps one gather launch per expert (the A/B)
        static const bool group_gather_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::atomic<size_t> a_consumed{0}, a_issued{0};
        std::atomic<bool> issuer_stop{false};
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>& stop;
            std::thread& t;
            ~IssuerJoin() { stop.store(true); if (t.joinable()) t.join(); }
        } issuer_join{issuer_stop, issuer};
        if (use_issuer) {
            int dev = 0;
            cudaGetDevice(&dev);
            issuer = std::thread([&, dev] {
                strata::aux_cpus::pin_current_thread();   // --aux-cpus (upstream; Linux only)
                cudaSetDevice(dev);
                timeline::name_thread("prefill copy issuer");
                for (size_t i = 0; i < seq.size(); ++i) {
                    const double tw = timeline::enabled() ? timeline::now_us() : 0;
                    bool waited = false;
                    while (i >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (issuer_stop.load(std::memory_order_relaxed)) return;
                        waited = true;
                        std::this_thread::yield();
                    }
                    if (waited && tw > 0) timeline::complete("issuer wait ring slot", tw, timeline::now_us(), (int64_t) i);
                    if (issuer_stop.load(std::memory_order_relaxed)) return;
                    issue_one(i);
                    a_issued.store(i + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        const bool threaded_issue = use_issuer;   // upstream's name for the issuer thread being on
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("STRATA_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = cudaStreamSynchronize(m.cs), b = cudaStreamSynchronize(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (l > LB) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", l - 1);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            timeline::Span layer_span("layer (host)", l, c0);
            pt.layer = l;
            const core::LayerView v(*m.wt, l);
            if (wave && chunk_i > 0) {   // #35 D7: chunk c-1's layer-l state (KV, GDN, PLE history) is queued
                timeline::Span ws("wave wait", l, chunk_i);
                if (!wave->wait_attn(chunk_i - 1, l, m.cs)) { err = "prefill: the other wave lane failed"; return false; }
            }
            // this chunk's PLE rows, uploaded (upstream 0.1.38: at the stage's first layer from 1 on); upstream 0.2.0: a
            // wait for the first chunk's rows lands on STRATA_PREFILL_TIMING's "ple" line
            if (l == std::max<int64_t>(LB, 1) && ple_on && ple_ahead_on) {
                pt.mark(kPfPle, cs);
                if (!ple_take()) return false;
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                const uint64_t per_token = ple_batch_bytes(pw, bf16x2(m.f16_io));
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    try {
                        ple_batch_run(m.gemm, m.ple_emb + s0 * N, m.R + s0 * D, ss.ple.hist, pw, m.region, nb,
                                      bf16x2(m.f16_io), m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs, (int) N);
                }
                stats_.ms_ple += ms_since(tp);
            }
            for (int half = 0; half < 2; ++half) {
                // ---- the hyper-connection read of this half (F-2: already normed by the previous half's write)
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                normed = false;
                bool hcd = false;
                bool hdown = false;
                if (wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, m.inj, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                bool upmixed = false;
                if (wu->q8_scale == nullptr && hc_upmix() && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                    }
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                if (!hcd && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo);
                }

                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pt.mark(kPfGdnRec, cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                   ld_y);
                    pt.mark(kPfGdnOut, cs);
                    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                    ++gdn_index;
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), m.cs);
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qsa_index) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: never.
#if defined(STRATA_USE_HIP)
                    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
                    constexpr bool kv_host_dma = false;
#endif
                    const bool host_by_dma = staged && kv_host_dma;
                    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr);
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    split_q(m.Qf, m.q, T, m.cs);
                    rms_rows(m.q, (const float*) wqn->data, T * NH, 256, 256, EPS, m.cs);
                    rope(m.q, T, NH, 256, ZV, p0, strata::kernels::rope_scaling(), m.cs);
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
                    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                    rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("STRATA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = std::getenv("STRATA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                        static const int only = std::getenv("STRATA_QSA_DUMP_LAYER") ? std::atoi(std::getenv("STRATA_QSA_DUMP_LAYER")) : -1;
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (std::getenv("STRATA_QSA_DUMP_STEPS")) {
                                    std::vector<int32_t> sv((size_t) (T * strata::kernels::kStepCount));
                                    cudaMemcpy(sv.data(), m.steps_dev, sv.size() * 4, cudaMemcpyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    if (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.attn, T, m.cs))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
                    pt.mark(kPfQsa, cs);
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                } else {
                    // ======================= MoE =======================
                    if (split_on) cudaStreamWaitEvent(m.cs, m.split->ev_gates, 0);   // #32 S4: last layer's inputs are in host
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("STRATA_DBG_FEAT");
                        static const char* ovr_path = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * 10); o.w.resize((size_t) h[2] * 10);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; w16[i] = (uint16_t) (((*(const uint32_t*) &hw[i]) + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate (#35 D1: in a split layer it runs after the routed experts
                    // are handed to the 4070, overlapping them; the 4070 never needs it)
                    auto shared_expert = [&]() -> bool {
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        return true;
                    };
                    // #32 S4 / #113: a split chunk runs a layer's routed experts on the 4070 when the layer is on MMQ
                    const bool split_l = split_on && split_layer(l);
                    // #789 (upstream, opt-in here: STRATA_PREFILL_STREAM_AHEAD=1): only the router needs to finish before
                    // readback, so a staged chunk queues the shared expert after the routing sync, where it overlaps the
                    // host grouping and the first expert uploads (a split layer already queues it after its hand-off)
                    const bool defer_shared = !stream_all && !split_l && stream_ahead_enabled();
                    if (!split_l && !defer_shared && !shared_expert()) return false;
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h).  Such a layer is never
                    // on MMQ (mmq_plan) nor split (split_layer follows MMQ) nor fused (no trellis types there): it runs
                    // the FP16 path below, which rotates; a CPU share's experts rotate their own (native_quant_act)
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: a format MMQ lacks).
                    // xeno: only into buffers carve sized for it (m.fused_bufs: fused_layout, whose fused_ring() holds
                    // the fork's gates), and never a split chunk.  Upstream: a native layer MMQ has no tile for but the
                    // native fused kernels cover (mmq_plan().fo: gfx11's UD-Q4_K_XL formats, STRATA_PF_FUSED=1) takes them
                    // too.  (Upstream's #954 backstop - an error when a fused layout's layer is not fused - is not taken:
                    // the fork's moe_bufs keep MMQ's full size, so such a layer, a split chunk's included, fits.)
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    const bool fused_ok = m.fused_bufs && (use_mmq || fused_only) && stream_all && !split_l;
                    const bool fused_nat = fused_ok && lay.native && !had_gu && !had_d && fused::native_supported(mmq_gt, mmq_dt);
                    const bool fused_l = (fused_ok && !lay.native) || fused_nat;
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    int32_t local_first = 0;              // #133: a split layer's first row of CUDA0's own experts
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0;
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
                    if (fused_l) {
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts of which at most a
                        // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
                        // the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch fb;
                            fb.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - fb.e0 < fused::kMaxBatch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    fb.blob[e - fb.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    fb.blob[e - fb.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            fb.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fused_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                fused::experts_native(fb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                      m.Dm, m.cs);
                            } else {
                                fused::experts(fb, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            for (size_t kk = k0; kk < k; ++kk) cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        [[maybe_unused]] const bool grp_mapped = m.grp_host != nullptr;   // (upstream's name)
                        // set_cpu_pool (upstream): a small chunk's CPU share.  xeno (merge 0.1.42): never in a split layer
                        // (split_l: the expert split owns its rows' layout and the 4070 its experts)
                        bool cpu_maybe = pool_hold.held && !stream_all && !split_l && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) cudaEventCreate(&e);
                            cpu_set = (int) (i & 1);
                            cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) cudaFreeHost(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                        }
                        {
                            timeline::Span sync_span("router sync", l, (int64_t) consumed);
                            // (the sync also orders this layer's host writes of slot/src/bounds after the previous
                            // layer's kernels that read them)
                            if (m.grp_host) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                            else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routed ids' download failed";   // #1996 (upstream): via a pinned slot
                                return false;
                            }
                            // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                            // work), not the host: the watchdog's report says so (only its text changes)
                            core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                              l, p0);
                            cudaStreamSynchronize(m.cs);
                            core::progress_at("reading the prompt (batched): layer", l, p0);
                        }
                        // 149-prefetch (upstream 0.2.0): the RAM policy's prompt seed (STRATA_RAM_ADAPT2); the ids are on the
                        // host now (grp_host or ids_host); a wave's lane 2 has no callback (lane 0 sets it), so it seeds nothing
                        if (on_routes) on_routes(l, m.ids_h(), T * K);
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const size_t cap = (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert) * N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("STRATA_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        const double tl_fold = timeline::enabled() ? timeline::now_us() : 0;
                        pt.fold();
                        if (tl_fold > 0) timeline::complete("group: timer fold", tl_fold, timeline::now_us(), l);
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        const double tl_group = timeline::enabled() ? timeline::now_us() : 0;
                        const int32_t* ids_h = m.ids_h();
                        int32_t* slot_h = m.slot_h();
                        int32_t* src_h = m.src_h();
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || cuda0_owns(m, l, e)) continue;
                                // xeno #4: an expert whose only copy is on the 4070 has no host blob to read
                                if (m.peer_res && m.peer_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= strata::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // each expert's first row, in expert_at order (#41 gate 2; id order by default); #133: a split
                        // layer's CUDA0-held experts (local_e) as one block after the 4070's
                        std::vector<char> local_e((size_t) m.g->n_expert, 0);
                        {
                            std::vector<int32_t> at((size_t) m.g->n_expert);
                            for (int32_t ei = 0; ei < m.g->n_expert; ++ei) at[(size_t) ei] = expert_at(l, ei, m.g->n_expert);
                            if (split_l)
                                for (int32_t e = 0; e < m.g->n_expert; ++e) local_e[(size_t) e] = cuda0_owns(m, l, e) ? 1 : 0;
                            // set_cpu_pool (upstream): the CPU's experts' rows go last, [T * K - rows_cpu, T * K) - the
                            // second pass of split_row_layout places the experts its `local` vector flags after all the
                            // others (a split layer never has CPU experts, so local_first stays 0 here)
                            if (!on_cpu.empty()) (void) split_row_layout(m.cnt, at, on_cpu, m.off);
                            else local_first = (int32_t) split_row_layout(m.cnt, at, local_e, m.off);
                        }
                        // #32 STRATA_PREFILL_ROUTE_TRACE=<file>: this layer's routing for the 2-GPU simulator
                        // (tests/xeno/perf/prefill_route_sim.py).  One record per MoE layer of a chunk, int32 little-endian:
                        // magic 0x52505453 ('STPR'), pos0 of the chunk, layer, T, K, n_expert, then n_expert rows each
                        // {rows, resident on this card (0/1), owned by the peer card (0/1)}, then the T*K routed ids.
                        if (static const char* rt = std::getenv("STRATA_PREFILL_ROUTE_TRACE"); rt != nullptr) {
                            if (std::FILE* f = std::fopen(rt, "ab")) {
                                const int32_t NE32 = (int32_t) m.g->n_expert;
                                const int32_t hdr[6] = {0x52505453, (int32_t) p0, (int32_t) l, (int32_t) T, (int32_t) K, NE32};
                                std::fwrite(hdr, 4, 6, f);
                                std::vector<int32_t> ex((size_t) NE32 * 3);
                                for (int32_t e = 0; e < NE32; ++e) {
                                    ex[(size_t) e * 3] = m.cnt[(size_t) e];
                                    ex[(size_t) e * 3 + 1] = cuda0_owns(m, l, e);
                                    ex[(size_t) e * 3 + 2] = m.peer_res && m.peer_res[(size_t) l * NE32 + e] >= 0;
                                }
                                std::fwrite(ex.data(), 4, ex.size(), f);
                                std::fwrite(ids_h, 4, (size_t) T * K, f);
                                std::fclose(f);
                            }
                        }
                        if (tl_group > 0) timeline::complete("group: counts", tl_group, timeline::now_us(), l);
                        const double tl_fill = timeline::enabled() ? timeline::now_us() : 0;
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        if (tl_fill > 0) timeline::complete("group: fill", tl_fill, timeline::now_us(), l);
                        // the 5060's own expert walk and combine read them.  A split layer queues them after its inputs
                        // to the 4070 (#35 D5: two pageable uploads here held the 5060's queue ahead of the quantize the
                        // 4070 waits for)
                        auto upload_tables = [&]() -> bool {
                            if (m.grp_host) {   // #42: kernels on the compute stream, not the copy engine
                                copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                                copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                            } else if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||
                                       m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";   // #1996 (upstream): via pinned slots
                                return false;
                            }
                            return true;
                        };
                        if (!split_l && !upload_tables()) return false;
                        // Diagnostics (upstream): STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's
                        // MoE input of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on
                        // real rows
                        static const char* dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        if (dump_moe && !dumped_moe && l == std::atoi(std::getenv("STRATA_DUMP_MOE_LAYER") ? std::getenv("STRATA_DUMP_MOE_LAYER") : "0")) {
                            dumped_moe = true;
                            std::vector<float> x((size_t) (T * N));
                            cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump_moe, "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order;
                        std::vector<int32_t> order_4070;   // #32 S4
                        for (int32_t ei = 0; ei < m.g->n_expert; ++ei) {
                            const int32_t e = expert_at(l, ei, m.g->n_expert);   // #41 gate 2
                            if (m.cnt[(size_t) e] == 0 || (!on_cpu.empty() && on_cpu[(size_t) e])) continue;   // (CPU share)
                            (split_l && !local_e[(size_t) e] ? order_4070 : order).push_back(e);
                        }
                        if (split_l) m.split->xs->mark_routed(l, m.cnt.data());   // #142
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (cudaHostAlloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) cudaFreeHost(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (cudaHostAlloc((void**) &m.cpu_ones, n1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = T * K - rows_cpu;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { cudaEventCreate(&m.cpu_ev[0]); cudaEventCreate(&m.cpu_ev[1]); }
                                cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r)
                                            need[(size_t) src_h[(size_t) m.off[(size_t) e] + (size_t) r]] = 1;
                                for (int64_t t = 0; t < T; ++t)
                                    if (need[(size_t) t] && q2)
                                        strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                    else if (need[(size_t) t])
                                        strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                               m.cpu_nact.data() + (size_t) t * AB);
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    strata::kernels::cpu::ExpertJobMulti j;
                                    j.blob = cpu_blob[(size_t) e];
                                    j.nt = m.cnt[(size_t) e];
                                    for (int r = 0; r < j.nt; ++r) {
                                        const int64_t p = (int64_t) m.off[(size_t) e] + r;
                                        if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                        else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                        j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                    }
                                    m.cpu_jobs.push_back(j);
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        // (xeno, merge 0.2.0: upstream's pf_wmma - a layer's groups on FP16 tensor-core tiles, STRATA_PF_WMMA=1 -
                        // lives in upstream's group gather and products, which the fork's walk replaced; pf_wmma() is false here,
                        // so no layer is wmma_only and the fork's MMQ / FP16 paths below run as before)
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, FF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, FF) : 0;
                        const double tl_pre = timeline::enabled() ? timeline::now_us() : 0;
                        pt.mark(kPfGather, cs);
                        if (tl_pre > 0) timeline::complete("group: mark", tl_pre, timeline::now_us(), l);
                        if (use_mmq) {
                            // step 2b / #34: the chunk's activations as q8_1, once per token (a sub-product gathers its
                            // rows from them: byte-identical to quantizing the gathered rows, xeno_q8_row_gather)
                            {
                                timeline::Span qs("split: quantize enqueue", l);
                                // APR: a folded gate/up takes H (s * x): Xtok from the rotated copy (the 4070's too:
                                // split_send hands it Xtok); `mixed` itself stays for the shared expert and the CPU share
                                const float* xsrc = m.mixed;
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                mmq::quantize(xsrc, nullptr, m.Xtok, mmq_gt, N, N, T, m.cs);
                            }
                            // #259: "gather" is the activations' Hadamard + q8_1 quantize; the 4070's inputs and the
                            // tables follow as phases of their own
                            if (split_l) {   // #133: the 4070's inputs first, then CUDA0's tables for its own experts
                                pt.mark(kPfSplitSend, cs);
                                if (!split_send(m, l, T, chunk_i, order_4070, err)) return false;
                                m.split->n_local += (int64_t) order.size();
                                pt.mark(kPfTables, cs);
                                if (!upload_tables()) return false;
                            } else {
                                pt.mark(kPfTables, cs);
                            }
                            // the layer's rows per expert (absolute), then each group's sub-products: at most mmq_rows
                            // rows each, with a 0-based bounds block that gate/up and down both read
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1);
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) (T * K - rows_cpu);   // (CPU share: its rows are the tail)
                            m.mmq_subs.clear();
                            m.mmq_sub_first.assign(ng + 1, 0);
                            for (size_t g = 0; g < ng; ++g) {
                                m.mmq_sub_first[g] = m.mmq_subs.size();
                                const size_t a = g * MMQ_GROUP, e = std::min(n, a + MMQ_GROUP);
                                for (size_t q0 = a; q0 < e;) {
                                    size_t q1 = q0 + 1;   // one expert always fits: at most T rows, and mmq_rows >= T
                                    while (q1 < e && m.bounds_host[q1 + 1] - m.bounds_host[q0] <= m.mmq_rows) ++q1;
                                    int64_t maxr = 0;
                                    for (size_t i = q0; i < q1; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                    const Impl::MmqSub sub{q0 - a, q1 - a, m.bounds_host[q0],
                                                           m.bounds_host[q1] - m.bounds_host[q0], maxr,
                                                           (int32_t) m.bounds_host.size()};
                                    for (size_t i = q0; i <= q1; ++i)
                                        m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[q0]);
                                    m.mmq_subs.push_back(sub);
                                    q0 = q1;
                                }
                            }
                            m.mmq_sub_first[ng] = m.mmq_subs.size();
                            if (m.grp_host && m.bounds_host.size() <= m.grp_n - 3 * m.grp_tk) {
                                std::memcpy(m.grp_host + 3 * m.grp_tk, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        // #11: the job reads the expert from the pack (stage_one's tier and timeline name: it does not ask
                        // the source for an unpinned blob again)
                        std::vector<char> pack_of(order.size(), 0);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (cuda0_owns(m, l, e)) continue;
                                if (m.peer_res && m.peer_res[(size_t) l * m.g->n_expert + e] >= 0) continue;   // #4: peer copy
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                // null: on NVMe (#11) when the host does not hold it - read from the pack; from a source
                                // that holds it, a failed blob (an error, as upstream)
                                const uint8_t* b = m.src->blob_stable(l, e);   // (upstream: read by a stager thread later)
                                if (!b && m.src->resident(l, e)) { err = "prefill: expert source has no blob"; return false; }
                                pack_of[j] = b == nullptr;
                                js.push_back({b, (size_t) lay.blob_bytes(l), nullptr, (int32_t) l, e});
                            }
                            m.stager->start(std::move(js));
                        }
                        if (tl_group > 0) timeline::complete("host grouping", tl_group, timeline::now_us(), l);
                        timeline::Span launch_span("expert launches", l, (int64_t) order.size());
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = cuda0_owns(m, l, e);
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % STAGE;
                            const auto th = Clock::now();
                            timeline::Span issue_span("copy issue", (int64_t) j, l);
                            cudaEvent_t tl0 = nullptr;
                            const char* tl_name = "copy pinned";
                            const int32_t peer_slot = m.peer_res ? m.peer_res[(size_t) l * NE + e] : -1;
                            // pinned: never transient, and the only blob asked for here - an unpinned one is the stager's
                            // job above (copied by a CS-T source, read from the pack, #11, or a memcpy).  0.1.34 merge:
                            // this asked for every expert before (an unpinned one twice, with the plan's call), so
                            // capacity mode's decayed LFU now scores a routed host expert +1 per layer in a chunk below
                            // stream_all, not +2, and reads() counts one - a confound for a capacity-mode A/B against a
                            // pre-merge engine
                            const bool pinned = peer_slot < 0 && m.src->pinned(l, e);
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;   // (upstream: DMA'd later)
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            const bool from_pack = pack_of[j] != 0;   // #11: on NVMe - read, do not admit
                            const int tier = peer_slot >= 0 ? 2 : from_pack ? 3 : pinned ? 0 : 1;
                            ++stats_.src_n[tier];
                            stats_.src_bytes[tier] += lay.blob_bytes(l);
                            stats_.src_rows[tier] += m.cnt[(size_t) e];
                            if (peer_slot >= 0) {
                                // its only copy is on the 4070: a peer copy (staged through the host by the driver
                                // when the cards have no P2P path) into this slot
                                int self_dev = 0;
                                cudaGetDevice(&self_dev);
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                                tl0 = clk_copy.record(m.copy);
                                tl_name = "copy peer";
                                cudaMemcpyPeerAsync(m.stage_dev[sl], self_dev, m.peer_ptr(peer_slot), m.peer_dev,
                                                    (size_t) lay.blob_bytes(l), m.copy);
                                ++stats_.experts_dma;
                            } else if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                                tl0 = clk_copy.record(m.copy);
                                cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = nullptr;
                                {
                                    timeline::Span wait_span("stager wait", job_of[j], (int64_t) j);
                                    hb = m.stager->wait(job_of[j]);
                                }
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                                tl0 = clk_copy.record(m.copy);
                                tl_name = from_pack ? "copy nvme" : "copy staged";
                                cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            clk_copy.span(tl_copy, tl_name, tl0, clk_copy.record(m.copy), (int64_t) j, l);
                            cudaEventRecord(m.copied[sl], m.copy);   // every branch: the compute stream waits on it
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // an MMQ group's products once its experts are gathered into the group slots; j = its last expert
                        auto mmq_products = [&](size_t j) {
                            const size_t q = j % MMQ_GROUP;
                            // the group's products, per sub-product (#34): its rows' q8 activations, gate/up, swiglu,
                            // H to q8_1, down into the layer's Dm rows
                            const size_t g = (j - q) / MMQ_GROUP;
                            const int ngx = (int) (q + 1);
                            pt.mark(kPfGemmGU, cs);
                            // the zeroed tail after the group's last expert (see MMQ_TAIL; a sub-product that ends earlier
                            // reads into the next expert's finite blocks)
                            cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
                            cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
                            for (size_t si = m.mmq_sub_first[g]; si < m.mmq_sub_first[g + 1]; ++si) {
                                const Impl::MmqSub& sb = m.mmq_subs[si];
                                mmq::ExpertRows a;
                                a.xtok = m.Xtok; a.xtok_rows = T; a.rows = m.src_dev + sb.r0; a.nr = sb.nr;
                                a.max_rows = sb.maxr; a.n = (int) (sb.q1 - sb.q0);
                                a.gu = m.grp_gu + sb.q0 * mmq_gub; a.gu_type = mmq_gt; a.gu_bytes = mmq_gub;
                                a.down = m.grp_d + sb.q0 * mmq_db; a.down_type = mmq_dt; a.down_bytes = mmq_db;
                                a.bounds = m.bounds_dev + sb.off; a.ids = m.ids_identity; a.n_embd = N; a.n_ff = FF;
                                a.interleaved = !lay.native;
                                a.xq = m.Xq; a.gu_out = m.GU; a.h = m.H; a.hq = m.Hq; a.dst = m.Dm + sb.r0 * N;
                                mmq::expert_rows_gate_up(*m.mmq_ctx, a, m.cs);
                                // APR: folded down weights take H (s * h): the sub-product's nr rows of H, in place
                                if (had_d) strata::kernels::hadamard_rows(a.h, a.h, a.nr, (int) FF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::expert_rows_down(*m.mmq_ctx, a, m.cs);
                            }
                            pt.mark(kPfWaitHost, cs);
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                            const int32_t e = order[j];
                            pt.mark(kPfDequant, cs);
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                }
                                if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) {
                                    pt.mark(kPfWaitHost, cs);
                                    return true;
                                }
                                mmq_products(j);
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                // #29: gate/up and down in one launch (byte-identical to the two it replaced)
                                strata::kernels::NativeExpertLayout L =
                                    strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                                L.up_off = f.up_off;
                                L.down_off = f.down_off;
                                strata::kernels::iq_dequant_expert_f16(L, blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * FF2, ne, FF2, N);
                            swiglu_interleaved(m.GU + o0 * FF2, m.Hh + o0 * FF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*FF float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * FF, ne, (int) FF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
                            pt.mark(kPfWaitHost, cs);
                            return true;
                        };
                        if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = STAGE - 1;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep STAGE actual transfers ahead,
                                // rather than STAGE positions in the mixed resident/streamed order.
                                while (staged < order.size() && (stream_ahead ? pending < STAGE : staged <= j + lookahead)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                } else {
                                    pt.mark(kPfWaitCopy, cs);
                                    cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j])) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else if (use_mmq && lay.native && group_gather_on) {
                            // #29, the streamed walk with one gather launch per MMQ group (was: a wait, a gather and a used
                            // record per expert, ~0.17 ms of host per expert).  A routed entry's gather is deferred until the
                            // group ends; its ring slot is released (used recorded, `consumed` published) only then, so the
                            // copy issuer can never overwrite a slot whose blob is not read yet.  The copy stream runs in
                            // entry order: waiting on the group's last streamed copy covers the ones before it.  A group that
                            // would span more entries than the ring holds gathers what it has first (the products still run
                            // per group: the gathers only fill slots).
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            const auto& f = lay.fmt[(size_t) l];
                            const uint8_t* gsrc[MMQ_GROUP];
                            int gslot[MMQ_GROUP];
                            size_t g0 = 0, gn = 0;          // pending gathers: group positions [g0, g0 + gn)
                            size_t k_hold = SIZE_MAX;       // the first entry whose slot a pending gather still reads
                            size_t k_wait = SIZE_MAX;       // the last streamed entry of the pending gathers
                            auto publish = [&](size_t upto) {
                                consumed = upto;
                                if (use_issuer) a_consumed.store(consumed, std::memory_order_release);
                                else issue_until(consumed + (size_t) m.ring);
                            };
                            auto flush_gathers = [&]() {
                                if (gn == 0) return;
                                if (k_wait != SIZE_MAX) {
                                    pt.mark(kPfWaitCopy, cs);
                                    if (use_issuer && a_issued.load(std::memory_order_acquire) <= k_wait) {
                                        timeline::Span wait_span("wait issuer", (int64_t) k_wait, l);
                                        while (a_issued.load(std::memory_order_acquire) <= k_wait) std::this_thread::yield();
                                    }
                                    cudaStreamWaitEvent(m.cs, m.copied[k_wait % (size_t) m.ring], 0);
                                }
                                pt.mark(kPfDequant, cs);
                                mmq::gather_native_group(gsrc, (int) gn, f.up_off, f.down_off, mmq_gub / 2, mmq_db,
                                                         m.grp_gu + g0 * mmq_gub, mmq_gub, m.grp_d + g0 * mmq_db, mmq_db, m.cs);
                                for (size_t i = 0; i < gn; ++i)
                                    if (gslot[i] >= 0) cudaEventRecord(m.used[gslot[i]], m.cs);
                                g0 += gn;
                                gn = 0;
                                k_hold = k_wait = SIZE_MAX;
                                publish(k);
                            };
                            auto release_to = [&](int32_t e_stop) {   // entries the routing did not pick: slot back at once
                                while (k < kend && expert_pos(l, seq[k].e, m.g->n_expert) < expert_pos(l, e_stop, m.g->n_expert)) {
                                    cudaEventRecord(m.used[k % (size_t) m.ring], m.cs);
                                    ++k;
                                    if (k_hold == SIZE_MAX) publish(k);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                const size_t q = j % MMQ_GROUP;
                                if (q == 0) g0 = 0;
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    // the pending gathers hold slots from k_hold on: the issuer can run ring entries past
                                    // it, so this entry's copy exists only while it is within that reach
                                    if (k_hold != SIZE_MAX && k + 2 > k_hold + (size_t) m.ring) flush_gathers();
                                    if (k_hold == SIZE_MAX) k_hold = k;
                                    gsrc[gn] = m.stage_dev[k % (size_t) m.ring];
                                    gslot[gn] = (int) (k % (size_t) m.ring);
                                    k_wait = k;
                                    ++gn;
                                    ++k;
                                } else {
                                    ++stats_.experts_resident;
                                    gsrc[gn] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    gslot[gn] = -1;
                                    ++gn;
                                }
                                if (q + 1 == MMQ_GROUP || j + 1 == order.size()) {
                                    flush_gathers();
                                    mmq_products(j);
                                }
                            }
                            release_to(m.g->n_expert);
                            if (k_hold == SIZE_MAX) publish(k);
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && expert_pos(l, seq[k].e, m.g->n_expert) < expert_pos(l, e_stop, m.g->n_expert)) {
                                    cudaEventRecord(m.used[k % (size_t) m.ring], m.cs);
                                    consumed = ++k;
                                    if (use_issuer) a_consumed.store(consumed, std::memory_order_release);
                                    else issue_until(consumed + (size_t) m.ring);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    pt.mark(kPfWaitCopy, cs);
                                    if (use_issuer && a_issued.load(std::memory_order_acquire) <= k) {
                                        timeline::Span wait_span("wait issuer", (int64_t) k, l);
                                        while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
                                    }
                                    cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    if (!compute(j, m.stage_dev[sl], sl)) return false;
                                    consumed = ++k;
                                    if (use_issuer) a_consumed.store(consumed, std::memory_order_release);
                                    else issue_until(consumed + (size_t) m.ring);
                                } else {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                        // #133: the shared expert joins CUDA0's own on its stream, then the host blocks on the 4070
                        if (split_l && (!shared_expert() ||
                                        !split_run(m, l, T, unit, order_4070, local_first, mmq_gt, mmq_dt, mmq_gub,
                                                   mmq_db, err)))
                            return false;
                        n_order = order.size();
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) cudaEventRecord(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = T * K - rows_cpu;
                        cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs);
                        if (use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (split_l) {
                        if (!split_output_up(m, l, T, err)) return false;
                        cudaStreamWaitEvent(m.cs, m.split->ev_done, 0);   // same card: the 4070's routed sum is in bo
                        // #133: + CUDA0's own experts' routed sum + the shared expert
                        switch (m.bo_fmt) {   // #181 / #183: the wire the partial arrived in
                            case BoWire::F32:
                                moe_split_finish(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, local_first, m.cs);
                                break;
                            case BoWire::BF16:
                                moe_split_finish_bf16(m.Dm, m.slot_dev, m.w, m.shared, m.sg,
                                                      (const uint16_t*) m.bo_wire, m.bo, T, local_first, m.cs);
                                break;
                            case BoWire::Q8:
                                moe_split_finish_q8(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo_wire, m.bo, T,
                                                    local_first, m.cs);
                                break;
                        }
                    } else {
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                    }
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (the CPU share's rows, the last rows_cpu, are never written by the GPU: not checked)
                        const int64_t gu_rows = use_mmq ? m.mmq_rows : T * K - rows_cpu;
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        const int64_t bgu = fused_l ? 0 : bad(m.GU, gu_rows * FF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N);
                        const int64_t bh = m.H && !fused_l ? bad(m.H, m.mmq_rows * FF) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                }
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half (upstream layer split), not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && cvec_fuse() && !gr_unfused() && nl < LE && !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("STRATA_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&rc, (size_t) T * HC * 4);
                        cudaMalloc(&xc, (size_t) T * D * 2);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, m.inj, HC, T, m.cs);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(Rc); cudaFree(rc); cudaFree(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                // #35 D7: chunk c+1 may start layer l - in a split layer only once this chunk's MoE is handed to the
                // 4070 (split_experts), or its trunk occupies this card and delays that hand-off (tlS: 37 ms a layer).
                // #115: a layer of a split chunk that stays on this card (not on MMQ) publishes here
                if (wave && half == 0 && !(split_on && split_layer(l))) wave->publish_attn(chunk_i, l, m.cs);
                if (steered && !cv_fused)   // --control-vector-scaled (S23 STRATA_CVEC_FUSE: applied in the write)
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            }
        }
        if (!ple_take()) return false;   // upstream 0.1.38: a stage that ends before layer 1 - the rows land anyway, the next gather starts
        if (issuer.joinable()) {   // (xeno) issue_one counts the stream's stats itself, on whichever thread issues
            issuer_stop.store(true);
            issuer.join();
        }
        stats_.tokens += T;
        pt.layer = -1;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            next_->hand_in_ = h;
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
            next_->hand_pieces_ = hp;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            cudaStreamSynchronize(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    cudaMemcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            {
                timeline::Span sync_span("chunk tail (sync)", c0, T);   // the GPU finishing the chunk's last layers
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            const auto toc2 = Clock::now();
            if (wave && chunk_i > 0 && !wave->wait_tail(chunk_i - 1)) { err = "prefill: the other wave lane failed"; return false; }
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            timeline::Span on_chunk_span("on_chunk (drafter)", c0, T);
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
        if (wave) wave->publish_tail(chunk_i);
    }
    // Do not drain the successor here (upstream's layer-split pipeline: run() drains it at the prompt's end). This is
    // the overlap: an intermediate stage can return while later GPUs are still processing the previous chunk.
    if (!wave || ((n - 1) / m.T) % 2 == m.wave_lane) {   // #35 D7: the lane that read the last chunk
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
    if (timeline::enabled()) {
        clk_compute.mark(tl_compute, nullptr, cs);
        cudaStreamSynchronize((cudaStream_t) m.copy);
        clk_compute.resolve(true);
        clk_copy.resolve(true);
    }
    {
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    wave_fail.done = true;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#if defined(STRATA_GPU_METAL)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = strata::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
    const bool body_ok = run_impl(tokens, n, pos0, err);

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("STRATA_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}

/// The width of one token's projected PLE key.
static int64_t ple_key_width(const strata::kernels::PleWeights& w) {
    return (int64_t) strata::kernels::NG_HC * w.n_embd;
}

uint64_t ple_batch_bytes(const strata::kernels::PleWeights& w, bool two_part) {
    const int64_t N = w.n_embd, HD = ple_key_width(w);
    return (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (two_part ? 4 : 2) + 4096;
}

void ple_batch_run(Gemm& gemm, const float* emb, float* hidden, float* history, const strata::kernels::PleWeights& w,
                   uint8_t* region, int64_t nb, bool two_part, void* stream) {
    const int64_t N = w.n_embd, HD = ple_key_width(w);
    uint8_t* q = region;
    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
    float* key = carve_f((size_t) nb * HD);
    float* qn = carve_f((size_t) nb * HD);
    float* gated = carve_f((size_t) nb * HD);
    float* val = carve_f((size_t) nb * N);
    float* gate = carve_f((size_t) nb * 4);
    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
    uint16_t* e16_lo = two_part ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
    if (w.key_bf16 != nullptr) {
        to_bf16(emb, e16, nb * N, stream, e16_lo);
        gemm.bf16(e16, w.key_bf16, key, nb, HD, N);
        if (e16_lo) gemm.bf16(e16_lo, w.key_bf16, key, nb, HD, N, 0, 1.0f);
    } else {
        to_f16(emb, e16, nb * N, stream);
        gemm.native(e16, w.key_native_type, w.key_native_data, key, nb, HD, N);
        to_bf16(emb, e16, nb * N, stream, e16_lo);
    }
    gemm.bf16(e16, w.value_bf16, val, nb, N, N);
    if (e16_lo) gemm.bf16(e16_lo, w.value_bf16, val, nb, N, N, 0, 1.0f);
    strata::kernels::native_ple_postops_batch(key, hidden, val, history, w, qn, gated, gate, (int) nb, stream);
}

}  // namespace strata::prefill
