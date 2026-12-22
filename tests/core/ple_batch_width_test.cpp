// tests/core/ple_batch_width_test.cpp - #349: the prompt path's batched PLE block (ple_batch_run) gives each token the
// result of ple_block, token by token, at n_embd 2560 (Flash-Next) and 2048 (Qwen4-35B-A3B).  It once laid the keys out
// for 2560 whatever the model, so at 2048 every token after the first read another token's key.
// Each width runs the BF16 key, the same with STRATA_PREFILL_BF16X2's second activation part, and a GGUF Q8_0 key.
// The key weight has spare random rows after the model's own: a projection that asks for too many rows reads those.
// Needs a CUDA device (exits 77 without one).
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

template <class T> T* device(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <class T> T* upload(const std::vector<T>& v) {
    T* p = device<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

std::vector<float> read(const float* p, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost), "read");
    return v;
}

/// The largest |a - b| of any token, relative to that token's largest |b|; `worst` is the token.
double worst_error(const std::vector<float>& a, const std::vector<float>& b, size_t row, size_t& worst) {
    double out = 0;
    for (size_t t = 0; t < b.size() / row; ++t) {
        double diff = 0, top = 1e-6;
        for (size_t i = t * row; i < (t + 1) * row; ++i) {
            diff = std::isfinite(a[i]) && std::isfinite(b[i]) ? std::max(diff, (double) std::fabs(a[i] - b[i])) : 1e9;
            top = std::max(top, (double) std::fabs(b[i]));
        }
        if (diff / top > out) { out = diff / top; worst = t; }
    }
    return out;
}

enum class Key { bf16, bf16_two_part, q8_0 };

/// Q8_0 rows: blocks of 32 values, an FP16 scale then 32 int8.
std::vector<uint8_t> random_q8_0(size_t values, float scale, std::mt19937& rng) {
    std::uniform_int_distribution<int> code(-127, 127);
    const uint16_t h = k::f16_from_f32(scale);
    std::vector<uint8_t> v(values / 32 * 34);
    for (size_t b = 0; b < v.size(); b += 34) {
        std::memcpy(&v[b], &h, 2);
        for (int i = 0; i < 32; ++i) v[b + 2 + i] = (uint8_t) (int8_t) code(rng);
    }
    return v;
}

/// W . x in double precision on the host, W's first `rows` rows.
std::vector<float> project(const std::vector<uint16_t>& W, const float* x, int rows, int cols) {
    std::vector<float> y((size_t) rows);
    for (int o = 0; o < rows; ++o) {
        double sum = 0;
        for (int i = 0; i < cols; ++i) sum += (double) k::f32_from_bf16(W[(size_t) o * cols + i]) * x[i];
        y[(size_t) o] = (float) sum;
    }
    return y;
}

void check(int N, Key kind, cudaStream_t s) {
    const bool two_part = kind == Key::bf16_two_part;
    const int D = k::NG_HC * N, T = 24, KEY_ROWS = std::max(D, (int) k::NG_HC_DIM);
    std::mt19937 rng(349 + N);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto normal = [&](size_t n, float mean, float sd) {
        std::vector<float> v(n);
        for (auto& x : v) x = mean + sd * nd(rng);
        return v;
    };
    auto normal_bf16 = [&](size_t n, float sd) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = k::bf16_from_f32(sd * nd(rng));
        return v;
    };
    k::PleWeights w;
    w.n_embd = N;
    std::vector<uint16_t> key;
    if (kind == Key::q8_0) {
        w.key_native_type = 8;
        w.key_native_data = upload(random_q8_0((size_t) KEY_ROWS * N, 0.0007f, rng));
        w.key_native_q8_1 = device<uint8_t>(k::native_q8_1_bytes(N));
    } else {
        key = normal_bf16((size_t) KEY_ROWS * N, 0.05f);
        w.key_bf16 = upload(key);
    }
    const std::vector<uint16_t> value = normal_bf16((size_t) N * N, 0.05f);
    w.value_bf16 = upload(value);
    w.norm_key = upload(normal(D, 1.f, 0.1f));
    w.norm_query = upload(normal(D, 1.f, 0.1f));
    w.norm_conv = upload(normal(D, 1.f, 0.1f));
    std::vector<uint16_t> taps((size_t) k::PLE_CONV_KERNEL * D);
    for (auto& x : taps) x = k::f16_from_f32(0.3f * nd(rng));
    w.conv1d_f16 = upload(taps);

    std::vector<float> emb((size_t) T * N);
    for (auto& x : emb) {
        x = nd(rng);   // two-part: full FP32 values, so the second part carries something
        if (!two_part) x = k::f32_from_bf16(k::bf16_from_f32(x));   // exact in BF16: only the products' rounding differs
    }
    const std::vector<float> hidden = normal((size_t) T * D, 0.f, 1.f), hist = normal((size_t) k::NG_HIST * D, 0.f, 1.f);
    float* d_emb = upload(emb);

    float *one = upload(hidden), *one_hist = upload(hist), *norm = device<float>(D);
    uint8_t* scratch = device<uint8_t>(k::ple_block_scratch_bytes());
    for (int t = 0; t < T; ++t) {
        k::PleOut out;
        out.normalized = norm;
        out.result = one + (size_t) t * D;
        k::PleWeights one_w = w;
        if (two_part) {   // ple_block rounds the embedding to BF16, two parts do not: give it exact projections
            one_w.pre_key = upload(project(key, &emb[(size_t) t * N], D, N));
            one_w.pre_value = upload(project(value, &emb[(size_t) t * N], N, N));
        }
        k::ple_block(d_emb + (size_t) t * N, one + (size_t) t * D, one_hist, one_w, out, scratch, s);
        k::ple_history_advance(one_hist, norm, s, N);
    }

    float *all = upload(hidden), *all_hist = upload(hist);
    uint8_t* region = device<uint8_t>((size_t) T * strata::prefill::ple_batch_bytes(w, two_part));
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, (int64_t) KEY_ROWS * N, err)) { std::printf("gemm: %s\n", err.c_str()); std::exit(1); }
    // two calls, as a chunk that does not fit the region: the first is shorter than the history
    for (int t0 = 0, nb = 5; t0 < T; t0 += nb, nb = T - t0)
        strata::prefill::ple_batch_run(gemm, d_emb + (size_t) t0 * N, all + (size_t) t0 * D, all_hist, w, region, nb,
                                       two_part, s);
    ck(cudaStreamSynchronize(s), "sync");

    size_t worst = 0;
    const double e = worst_error(read(all, (size_t) T * D), read(one, (size_t) T * D), D, worst);
    size_t unused = 0;
    const double h = worst_error(read(all_hist, hist.size()), read(one_hist, hist.size()), hist.size(), unused);
    // ple_block rounds a Q8_0 key's activations to 8 bits, the batch to FP16
    const double limit = kind == Key::q8_0 ? 5e-2 : 2e-4;
    const bool ok = e < limit && h < limit;
    const char* name = kind == Key::q8_0 ? "Q8_0" : two_part ? "BF16 two-part" : "BF16";
    std::printf("n_embd %d, %s key, %d tokens: result error %.2e (token %zu), history error %.2e: %s\n", N, name, T, e, worst, h,
                ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("no CUDA device: skipped\n"); return 77; }
    k::ple_set_native_postops(true);   // as `--native` runs it
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    for (int n_embd : {2560, 2048})
        for (Key kind : {Key::bf16, Key::bf16_two_part, Key::q8_0}) check(n_embd, kind, s);
    return g_fail ? 1 : 0;
}
