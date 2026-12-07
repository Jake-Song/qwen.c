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
static void test(int dk, int dv, int taps, int depth) {
    using kernels::B;
    using kernels::ConvolutionTile;
    constexpr int kh = 2, vh = 4, slots = 5;
    constexpr int prefill = 2 * ConvolutionTile::width + 1;
    const int rows = 4 * (depth + 1) + prefill, next_journal = 4 * depth;
    int kw = kh * dk, vw = vh * dv, channels = 2 * kw + vw, kernel = taps + 1, pitch = channels + 7;
    int lengths[slots] = {depth + 1, depth + 1, depth + 1, depth + 1, prefill};
    int accepted[slots] = {0, 1, std::max(2, depth / 2), depth, 0};
    Array<Segment> all(slots), committed(slots);
    Array<ConvolutionTile> tiles(slots + 2);
    Array<float> qk(rows * 2 * kw), state(slots * vw * dk), original(state.n), full(state.n);
    Array<B> proj(rows * pitch), conv(channels * kernel), hist(slots * taps * channels),
        base(hist.n), allhist(hist.n);
    Array<B> vals(rows * channels), canonical(vals.n), every(vals.n), conv_log(slots * depth * channels);
    Array<float2> gates(rows * vh);
    Array<float> changes(slots * depth * vw), factors((next_journal + slots) * (kw + vh));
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
        int position = s % 2 || (s == 4 && depth == 8) ? 17 : 0;
        all.p[s] = {first, lengths[s], s, position, s < 4 ? s * depth : -1};
        committed.p[s] = {first, s < 4 ? 1 + accepted[s] : lengths[s], s, all.p[s].position};
        tiles.p[s] = {s, 0, s < 4 ? lengths[s] : ConvolutionTile::width};
        first += lengths[s];
    }
    tiles.p[slots] = {4, ConvolutionTile::width, ConvolutionTile::width};
    tiles.p[slots + 1] = {4, 2 * ConvolutionTile::width, 1};
    dim3 cg((channels + 127) / 128, slots), dg((dv + 3) / 4, vh, slots);
    kernels::convolution<true, true><<<dim3(cg.x, tiles.n), 128>>>(
        proj.p, conv.p, hist.p, vals.p, all.p, channels, pitch, kernel, conv_log.p, depth, tiles.p);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, allhist.p, every.p, all.p, channels, pitch,
                                      kernel);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, base.p, canonical.p, committed.p, channels,
                                      pitch, kernel);
    kernels::delta_scan<words, true><<<dg, 128>>>(qk.p, vals.p, gates.p, state.p, out.p, all.p, kh,
                                                  vh, dk, dv, channels, changes.p, factors.p,
                                                  depth);
    kernels::delta_scan<words>
        <<<dg, 128>>>(qk.p, every.p, gates.p, full.p, expected.p, all.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());
    vals.same(every, "tentative convolution values");
    out.same(expected, "tentative DeltaNet outputs");
    kernels::delta_scan<words><<<dg, 128>>>(qk.p, canonical.p, gates.p, original.p, expected.p,
                                            committed.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());

    for (int s = 0; s < slots; ++s) {
        const int position = committed.p[s].position + committed.p[s].length;
        all.p[s] = {2 * s, 2, s, position, next_journal + s, depth * s, accepted[s]};
        committed.p[s] = {2 * s, 2, s, position};
    }
    kernels::convolution<true>
        <<<cg, 128>>>(proj.p, conv.p, hist.p, vals.p, all.p, channels, pitch, kernel, conv_log.p, depth);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, base.p, canonical.p, committed.p, channels,
                                      pitch, kernel);
    kernels::delta_scan<words, true><<<dg, 128>>>(qk.p, vals.p, gates.p, state.p, out.p, all.p, kh,
                                                  vh, dk, dv, channels, changes.p, factors.p,
                                                  depth);
    kernels::delta_scan<words><<<dg, 128>>>(qk.p, canonical.p, gates.p, original.p, expected.p,
                                            committed.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());
    if (std::memcmp(vals.p, canonical.p, 2 * slots * channels * sizeof(B)))
        throw std::runtime_error("convolution values after replay");
    if (std::memcmp(out.p, expected.p, 2 * slots * vw * sizeof(B)))
        throw std::runtime_error("DeltaNet outputs after replay");

    // Accept the next prefix then decode without writing a new journal (end of generation).
    for (int s = 0; s < slots; ++s) {
        const int position = committed.p[s].position + 2;
        all.p[s] = {s, 1, s, position, -1, next_journal + s, 1};
        committed.p[s] = {s, 1, s, position};
    }
    kernels::convolution<true>
        <<<cg, 128>>>(proj.p, conv.p, hist.p, vals.p, all.p, channels, pitch, kernel, conv_log.p, depth);
    kernels::convolution<<<cg, 128>>>(proj.p, conv.p, base.p, canonical.p, committed.p, channels,
                                      pitch, kernel);
    kernels::delta_scan<words, true><<<dg, 128>>>(qk.p, vals.p, gates.p, state.p, out.p, all.p, kh,
                                                  vh, dk, dv, channels, changes.p, factors.p,
                                                  depth);
    kernels::delta_scan<words><<<dg, 128>>>(qk.p, canonical.p, gates.p, original.p, expected.p,
                                            committed.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());
    state.same(original, "accepted FP32 state");
    hist.same(base, "accepted convolution history");
    std::printf("dk=%d dv=%d taps=%d: accepted prefixes up to %d match bitwise\n", dk, dv, taps,
                depth);
}
int main() {
    try {
        test<4>(128, 32, 3, 3);
        test<4>(128, 32, 3, 8);
        test<8>(192, 17, 2, 3);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
