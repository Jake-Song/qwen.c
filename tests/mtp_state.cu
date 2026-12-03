// nvcc -std=c++17 -arch=sm_80 -Isrc tests/mtp_state.cu -o build/test-mtp-state
#include "mtp.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
template <class T>
struct Array {
    T* p;
    size_t n;
    explicit Array(size_t count) : n(count) { check(cudaMallocManaged(&p, n * sizeof(T))); }
    ~Array() { cudaFree(p); }
    Array(const Array&) = delete;
    void same(const Array& other, const char* name) const {
        if (n != other.n || std::memcmp(p, other.p, n * sizeof(T)))
            throw std::runtime_error(name);
    }
};
template <int words>
static void test(int dk, int dv, int taps) {
    using kernels::B;
    constexpr int kh = 2, vh = 4, slots = 5, rows = 18;
    int kw = kh * dk, vw = vh * dv, channels = 2 * kw + vw, kernel = taps + 1, pitch = channels + 7;
    int lengths[slots] = {4, 4, 4, 4, 2};
    int accepted[slots] = {0, 1, 2, 3, 0};
    Array<Segment> all(slots), committed(slots);
    Array<DraftCommit> commits(3);
    Array<float> qk(rows * 2 * kw), state(slots * vw * dk), original(state.n), full(state.n);
    Array<B> proj(rows * pitch), conv(channels * kernel), hist(slots * taps * channels),
        base(hist.n), allhist(hist.n);
    Array<B> vals(rows * channels), canonical(vals.n), every(vals.n), conv_log(12 * channels);
    Array<float2> gates(rows * vh);
    Array<float> log(12 * (kw + vw + vh));
    Array<B> out(rows * vw), expected(out.n);
    std::mt19937 rng(233);
    std::uniform_real_distribution<float> noise(-0.5f, 0.5f);
    for (size_t i = 0; i < qk.n; ++i)
        qk.p[i] = noise(rng);
    for (size_t i = 0; i < state.n; ++i)
        state.p[i] = original.p[i] = full.p[i] = noise(rng);
    for (size_t i = 0; i < hist.n; ++i)
        hist.p[i] = base.p[i] = allhist.p[i] = noise(rng);
    for (size_t i = 0; i < proj.n; ++i)
        proj.p[i] = noise(rng);
    for (size_t i = 0; i < conv.n; ++i)
        conv.p[i] = noise(rng);
    for (size_t i = 0; i < gates.n; ++i)
        gates.p[i] = make_float2(i % 11 ? noise(rng) + 0.5f : 0.f, noise(rng) + 0.5f);
    for (int s = 0, first = 0; s < slots; ++s) {
        all.p[s] = {first, lengths[s], s, s % 2 ? 17 : 0, s < 4 ? s * 3 : -1};
        committed.p[s] = {first, s < 4 ? 1 + accepted[s] : lengths[s], s, all.p[s].position};
        if (accepted[s])
            commits.p[s - 1] = {s, 3 * s, accepted[s]};
        first += lengths[s];
    }
    dim3 cg((channels + 127) / 128, slots), dg((dv + 3) / 4, vh, slots);
    kernels::convolution<true>
        <<<cg, 128>>>(proj.p, conv.p, hist.p, vals.p, all.p, channels, pitch, kernel, conv_log.p);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, allhist.p, every.p, all.p, channels, pitch,
                                      kernel);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, base.p, canonical.p, committed.p, channels,
                                      pitch, kernel);
    kernels::delta_scan<words, true><<<dg, 128>>>(qk.p, vals.p, gates.p, state.p, out.p, all.p, kh,
                                                  vh, dk, dv, channels, log.p);
    kernels::delta_scan<words>
        <<<dg, 128>>>(qk.p, every.p, gates.p, full.p, expected.p, all.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());
    vals.same(every, "tentative convolution values");
    out.same(expected, "tentative DeltaNet outputs");
    kernels::delta_scan<words><<<dg, 128>>>(qk.p, canonical.p, gates.p, original.p, expected.p,
                                            committed.p, kh, vh, dk, dv, channels);
    mtp::commit_state<<<dim3((vw * dk + 255) / 256, 3), 256>>>(state.p, log.p, commits.p, kh, vh,
                                                               dk, dv);
    mtp::commit_history<<<dim3((channels + 255) / 256, 3), 256>>>(hist.p, conv_log.p, commits.p,
                                                                  channels, taps);
    check(cudaDeviceSynchronize());
    state.same(original, "accepted FP32 state");
    hist.same(base, "accepted convolution history");
    std::printf("dk=%d dv=%d taps=%d, prefixes 0..3 bitwise equal\n", dk, dv, taps);
}
int main() {
    try {
        test<4>(128, 32, 3);
        test<8>(192, 17, 2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
