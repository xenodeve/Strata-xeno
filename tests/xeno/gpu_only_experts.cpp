// tests/xeno/gpu_only_experts.cpp - #348 --gpu-only-experts: the verify window's planner (expert_pool_dispatch_multi)
// with ExpertDispatch::gpu_only set gives every missed expert to the GPU as a PCIe-share group (kind 1, copied into
// staging), never to the CPU pool (kind -1), even past the 16 staging slots the default path has; a miss it cannot
// stage (a blob that is not pinned, staging too small) fails the dispatch instead of falling back to the CPU.  The
// same window with the mode off keeps the default path: the PCIe share stops at the staging cap and the rest of the
// misses go to the CPU pool.  CPU only: the plan sink is host memory, nothing is launched on a GPU.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

// a host source whose every blob is the same zero Q8_0 expert (the CPU arm computes it; the GPU arm only takes its
// address); `unpinned` is an expert whose blob is not page-locked
struct FakeSource : strata::core::ExpertSource {
    std::vector<uint8_t> bytes;
    int64_t unpinned = -1;
    int64_t unaliased = -1;   // pinned, but no device alias (the copy-kernel / direct modes cannot read it)
    const uint8_t* blob(int64_t layer, int64_t expert) override { (void) layer; (void) expert; return bytes.data(); }
    bool pinned(int64_t layer, int64_t expert) const override { (void) layer; return expert != unpinned; }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return pinned(layer, expert) && expert != unaliased ? (const uint8_t*) (uintptr_t) (0x100000 + 16 * expert)
                                                            : nullptr;
    }
};

// the verifier's plan block, in host memory (counts | start | dst | tok | ptr | ptr2 | start2)
struct Plan {
    std::vector<int32_t> counts = std::vector<int32_t>(4, 0), start, dst, tok, start2;
    std::vector<unsigned long long> ptr, ptr2;
    strata::core::GpuPlanSink sink;
    int fetched = -1;
    Plan(int64_t cap, int64_t staging_cap)
        : start((size_t) cap + 1), dst((size_t) cap), tok((size_t) cap), start2((size_t) cap + 1), ptr((size_t) cap),
          ptr2((size_t) cap) {
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging = 0x40000000ull;
        sink.staging_cap = staging_cap;
        sink.cap = cap;
        sink.pcie_mode = 0;   // DMA: `fetch` gets the blobs to copy
        sink.ctx = this;
        sink.fetch = [](void* ctx, const uint8_t* const* src, int n, size_t bytes) {
            (void) src; (void) bytes;
            ((Plan*) ctx)->fetched = n;
        };
    }
};

}  // namespace

int main() {
    namespace fs = std::filesystem;
    using namespace strata::kernels::cpu;
    int bad = 0;
    auto expect = [&](bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };

    // a one-layer native Q8_0 pack of 100 experts: only native_experts.txt is read (the source supplies the bytes)
    const fs::path dir = fs::temp_directory_path() /
        ("strata-gpu-only-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(dir);
    constexpr int kExperts = 100, kTok = 8, kK = 10, kResident = 10;
    std::string err;
    NativeFmt f;
    if (!native_fmt(8, 8, H, FF, f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); return 1; }
    { std::ofstream txt(dir / "native_experts.txt"); txt << "0 8 8 0 " << f.bytes << "\n"; }
    if (!expert_layout_load(dir.string(), 1, kExperts, err)) { std::fprintf(stderr, "layout: %s\n", err.c_str()); return 1; }
    std::error_code ec;
    fs::remove_all(dir, ec);

    FakeSource src;
    src.bytes.assign((size_t) f.bytes, 0);
    // experts 0..9 resident in VRAM slots 0..9; every token routes ten different experts: 80 entries, 70 misses
    std::vector<int32_t> host_res(kExperts, -1);
    for (int e = 0; e < kResident; ++e) host_res[(size_t) e] = e;
    int32_t ids[kTok * kK];
    for (int i = 0; i < kTok * kK; ++i) ids[i] = i;   // token t routes t*10 .. t*10+9
    const int kMiss = kTok * kK - kResident;
    std::vector<float> x((size_t) kTok * H, 0.25f), y((size_t) kTok * kK * H, 1.0f);
    ExpertPool pool(1, /*pin=*/false);
    auto dispatch = [&](strata::core::ExpertDispatch& d, Plan& p) {
        d.src = &src;
        d.pool = &pool;
        d.n_expert = kExperts;
        d.layers = 0;
        d.host_res = host_res.data();
        d.cache_base = (const uint8_t*) (uintptr_t) 0x20000000ull;
        d.cache_blob = (int64_t) f.bytes;
        d.plan = &p.sink;
        strata::core::expert_pool_dispatch_multi(d, x.data(), ids, kTok, kK, y.data());
    };

    {   // the mode on: 70 misses, staging sized for the window (80): every miss is a PCIe-share group, none on the CPU
        Plan p(kTok * kK, kTok * kK);
        strata::core::ExpertDispatch d;
        d.gpu_only = true;
        d.pcie_num = 0;   // ignored by the mode (serve and PcieAuto rewrite it per request)
        dispatch(d, p);
        expect(!d.failed, "gpu-only: the window dispatches");
        if (d.failed && d.fail) std::fprintf(stderr, "  (%s)\n", d.fail);
        expect(p.counts[0] == kResident, "gpu-only: the resident experts are the VRAM groups");
        expect(p.counts[2] == kMiss, "gpu-only: every miss is a PCIe-share group");
        expect(p.counts[1] == kTok * kK, "gpu-only: every entry is in the GPU plan");
        expect(p.fetched == kMiss, "gpu-only: every miss is copied into staging");
        expect(d.tier_entries[3] == 0 && d.multi_entries == 0 && d.multi_misses == 0, "gpu-only: nothing on the CPU");
        expect(d.tier_entries[0] == kResident && d.tier_entries[2] == kMiss, "gpu-only: the tier counters");
        expect(d.pcie_experts == kMiss, "gpu-only: the distinct experts copied");
        std::vector<int> seen(kTok * kK, 0);
        for (int i = 0; i < p.counts[1]; ++i) {
            const int32_t r = p.dst[(size_t) i];
            if (r >= 0 && r < kTok * kK) ++seen[(size_t) r];
            if (r >= 0 && r < kTok * kK && p.tok[(size_t) i] != r / kK) { ++bad; std::fprintf(stderr, "FAIL: entry %d's token\n", r); }
        }
        for (int r = 0; r < kTok * kK; ++r)
            if (seen[(size_t) r] != 1) { ++bad; std::fprintf(stderr, "FAIL: entry %d planned %d times\n", r, seen[(size_t) r]); }
        for (int q = 0; q < p.counts[2]; ++q)   // staging slot q, in order
            if (p.ptr2[(size_t) q] != p.sink.staging + (unsigned long long) q * f.bytes) {
                ++bad; std::fprintf(stderr, "FAIL: PCIe group %d is not staging slot %d\n", q, q); break;
            }
    }
    {   // the mode on, a blob that is not pinned: the dispatch fails; no CPU fallback
        Plan p(kTok * kK, kTok * kK);
        strata::core::ExpertDispatch d;
        d.gpu_only = true;
        src.unpinned = 42;
        dispatch(d, p);
        src.unpinned = -1;
        expect(d.failed, "gpu-only: an unpinned miss fails the window");
        expect(d.tier_entries[3] == 0 && d.multi_entries == 0, "gpu-only: the unpinned miss is not computed on the CPU");
    }
    {   // gpu_readable: pinned, and in the copy-kernel / direct modes (pcie_mode 1, 2) a device alias as well
        src.unaliased = 43;
        src.unpinned = 42;
        expect(src.gpu_readable(0, 41, 0) && src.gpu_readable(0, 41, 2), "gpu_readable: a pinned, aliased blob");
        expect(src.gpu_readable(0, 43, 0) && !src.gpu_readable(0, 43, 1) && !src.gpu_readable(0, 43, 2),
               "gpu_readable: no alias is enough for DMA only");
        expect(!src.gpu_readable(0, 42, 0), "gpu_readable: an unpinned blob");
        src.unpinned = -1;
        // the mode on, the copy-kernel mode, a miss without a device alias: fails, no CPU fallback
        Plan p(kTok * kK, kTok * kK);
        p.sink.pcie_mode = 2;
        strata::core::ExpertDispatch d;
        d.gpu_only = true;
        dispatch(d, p);
        src.unaliased = -1;
        expect(d.failed, "gpu-only: an unaliased miss fails the window in the copy-kernel mode");
        expect(d.tier_entries[3] == 0 && d.multi_entries == 0, "gpu-only: the unaliased miss is not computed on the CPU");
    }
    {   // the mode on, staging smaller than the window's misses (the default 16): fails, no CPU fallback
        Plan p(kTok * kK, 16);
        strata::core::ExpertDispatch d;
        d.gpu_only = true;
        dispatch(d, p);
        expect(d.failed, "gpu-only: misses past staging fail the window");
        expect(d.tier_entries[3] == 0 && d.multi_entries == 0, "gpu-only: misses past staging are not computed on the CPU");
    }
    {   // the mode off (the default path): --pcie-frac 1 stops at the 16 staging slots, the other 54 misses go to the CPU
        Plan p(kTok * kK, 16);
        strata::core::ExpertDispatch d;
        d.pcie_num = 256;
        dispatch(d, p);
        expect(!d.failed, "default: the window dispatches");
        if (d.failed && d.fail) std::fprintf(stderr, "  (%s)\n", d.fail);
        expect(p.counts[2] == 16 && p.fetched == 16, "default: the PCIe share stops at the staging cap");
        expect(d.tier_entries[2] == 16 && d.tier_entries[3] == kMiss - 16, "default: the rest of the misses on the CPU");
    }
    if (bad == 0) std::printf("xeno_gpu_only_experts: PASS\n");
    return bad == 0 ? 0 : 1;
}
