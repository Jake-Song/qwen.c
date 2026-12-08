// nvcc -std=c++17 -O2 -arch=sm_80 -Isrc tests/delta_chunk.cu -o build/test-delta-chunk
#include "delta_chunk.cuh"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>

static void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

template <class T>
struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p, sizeof(T) * std::max<size_t>(n, 1))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template <class T>
static void compare(const char* name, const T* actual, const T* expected, size_t n,
                    double tolerance) {
    double diff = 0, norm = 0, largest = 0;
    for (size_t i = 0; i < n; ++i) {
        double a = float(actual[i]), b = float(expected[i]);
        if (!std::isfinite(a) || !std::isfinite(b))
            throw std::runtime_error(name);
        diff += (a - b) * (a - b);
        norm += b * b;
        largest = std::max(largest, std::abs(a - b));
    }
    double relative = std::sqrt(diff / std::max(norm, 1e-30));
    std::printf(" %s rel_l2=%.6g max_abs=%.6g", name, relative, largest);
    if (relative > tolerance || largest > 0.01)
        throw std::runtime_error(name);
}

static void run(int dk, int dv, int kh, int vh) {
    constexpr int slots = 8;
    size_t nstate = size_t(slots) * vh * dv * dk;
    Buffer<float> state(nstate), reference(nstate);
    std::mt19937 rng(626);
    std::uniform_real_distribution<float> noise(-1, 1);
    for (size_t i = 0; i < nstate; ++i)
        state.p[i] = reference.p[i] = 0.15f * noise(rng);

    int position[slots] = {7, 0, 0, 17, 0, 3, 0, 0};
    bool first_batch = true;
    for (const auto& lengths : {std::vector<int>(slots, 1),
                                std::vector<int>{1, 63, 64, 65, 129, 192, 137, 964},
                                std::vector<int>{1, 65, 1, 63, 128, 64, 37, 1},
                                std::vector<int>(slots, 1), std::vector<int>(slots, 64)}) {
        if (lengths[1] == 65)
            position[1] = 0; // Reuse a slot with a stale nonzero state.
        Batch batch;
        int n = 0;
        for (int s = 0; s < slots; ++s) {
            batch.segments.push_back({n, lengths[s], s, position[s]});
            position[s] += lengths[s];
            n += lengths[s];
        }
        batch.rows.resize(n);
        int kw = kh * dk, vw = vh * dv, channels = 2 * kw + vw;
        Buffer<float> qk(size_t(n) * 2 * kw);
        Buffer<float2> gates(size_t(n) * vh);
        Buffer<kernels::B> values(size_t(n) * channels), got(size_t(n) * vw), want(size_t(n) * vw);
        for (int r = 0; r < n; ++r) {
            for (int h = 0; h < 2 * kh; ++h) {
                float* vector = qk.p + (size_t(r) * 2 * kh + h) * dk;
                float ss = 1e-6f;
                for (int i = 0; i < dk; ++i) {
                    vector[i] = noise(rng);
                    ss += vector[i] * vector[i];
                }
                float scale = 1 / std::sqrt(ss * (h < kh ? dk : 1));
                for (int i = 0; i < dk; ++i)
                    vector[i] *= scale;
            }
            for (int h = 0; h < vh; ++h) {
                float a = 0.98f + 0.02f * noise(rng), b = 0.5f + 0.5f * noise(rng);
                if (h == 0 && r % 87 == 33)
                    a = 0;
                if (h == 1 && r % 64 < 40)
                    a = 0.0001f;
                if (r % 19 == 0)
                    b = 0;
                gates.p[size_t(r) * vh + h] = make_float2(a, b);
                for (int v = 0; v < dv; ++v)
                    values.p[size_t(r) * channels + 2 * kw + h * dv + v] = noise(rng);
            }
        }
        delta_chunk::Plan plan;
        // Exercise an exhausted workspace as well as arbitrary segment tails.
        plan.build(batch, lengths[1] == 65 ? 2 : n / delta_chunk::width);
        size_t covered = plan.starts.size() * delta_chunk::width;
        for (const auto& s : plan.recurrent)
            covered += s.length;
        if (!plan.runs.empty() && covered != size_t(n))
            throw std::runtime_error("incomplete chunk plan");
        Buffer<Segment> seg(slots), small(slots);
        Buffer<int> starts(plan.starts.size());
        Buffer<delta_chunk::Run> runs(plan.runs.size());
        Buffer<delta_chunk::Factors> factors(plan.starts.size() * vh);
        std::copy(batch.segments.begin(), batch.segments.end(), seg.p);
        std::copy(plan.starts.begin(), plan.starts.end(), starts.p);
        std::copy(plan.runs.begin(), plan.runs.end(), runs.p);
        std::copy(plan.recurrent.begin(), plan.recurrent.end(), small.p);
        auto recurrent = [&](const Segment* s, int count, kernels::B* out, float* cache) {
            if (!count)
                return;
            dim3 grid((dv + 3) / 4, vh, count);
            if (dk <= 128)
                kernels::delta_scan<4><<<grid, 128>>>(qk.p, values.p, gates.p, cache, out, s, kh,
                                                      vh, dk, dv, channels);
            else
                kernels::delta_scan<8><<<grid, 128>>>(qk.p, values.p, gates.p, cache, out, s, kh,
                                                      vh, dk, dv, channels);
        };
        recurrent(seg.p, slots, want.p, reference.p);
        if (!plan.runs.empty()) {
            delta_chunk::forward(plan, runs.p, starts.p, factors.p, qk.p, values.p, gates.p,
                                 state.p, got.p, kh, vh, dk, dv, 0);
            recurrent(small.p, plan.recurrent.size(), got.p, state.p);
        } else if (dk == 128 && dv % 16 == 0 && n == slots) {
            kernels::delta_decode128<<<dim3(dv / 16, vh, slots), 128>>>(
                qk.p, values.p, gates.p, state.p, got.p, seg.p, kh, vh, dv, channels);
        } else {
            recurrent(seg.p, slots, got.p, state.p);
        }
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (first_batch && dk == 128 &&
            (std::memcmp(state.p, reference.p, nstate * sizeof(float)) ||
             std::memcmp(got.p, want.p, size_t(n) * vw * sizeof(kernels::B))))
            throw std::runtime_error("vectorized decode differs from the original reduction");
        first_batch = false;
        std::printf("dk=%d dv=%d kh=%d vh=%d rows=%d chunks=%zu", dk, dv, kh, vh, n,
                    plan.starts.size());
        compare("output", got.p, want.p, size_t(n) * vw, 0.0005);
        compare("state", state.p, reference.p, nstate, 0.000003);
        std::puts("");
    }
}

static void check_head_norms() {
    constexpr int n = 3, kh = 3, vh = 6, width = 128, kw = kh * width, vw = vh * width;
    constexpr int channels = 2 * kw + vw, pitch = channels + vw + 2 * vh;
    Buffer<kernels::B> data(n * channels), proj(n * pitch), expected(n * vw), actual(n * vw);
    Buffer<float> alog(vh), bias(vh), weight(width), qk1(n * 2 * kw), qk2(n * 2 * kw);
    Buffer<float2> gates1(n * vh), gates2(n * vh);
    std::mt19937 rng(127);
    std::uniform_real_distribution<float> noise(-2, 2);
    for (int i = 0; i < n * channels; ++i) data.p[i] = noise(rng);
    for (int i = 0; i < n * pitch; ++i) proj.p[i] = noise(rng);
    for (int i = 0; i < n * vw; ++i) actual.p[i] = expected.p[i] = noise(rng);
    for (int i = 0; i < vh; ++i) {
        alog.p[i] = noise(rng);
        bias.p[i] = noise(rng);
    }
    for (int i = 0; i < width; ++i) weight.p[i] = noise(rng);
    kernels::delta_inputs<<<dim3(n, kh), 256>>>(data.p, proj.p, alog.p, bias.p, qk1.p, gates1.p,
                                                kh, vh, width, vw, channels, pitch);
    kernels::delta_inputs128<<<(n * kh + 3) / 4, 128>>>(data.p, proj.p, alog.p, bias.p, qk2.p,
                                                        gates2.p, n, kh, vh, width, vw, channels, pitch);
    kernels::gated_norm<<<dim3(n, vh), 256>>>(expected.p, proj.p, weight.p, vh, width, pitch,
                                               channels, 1e-6f);
    kernels::gated_norm128<<<(n * vh + 3) / 4, 128>>>(actual.p, proj.p, weight.p, n, vh, pitch,
                                                       channels, 1e-6f);
    check(cudaDeviceSynchronize());
    if (std::memcmp(qk1.p, qk2.p, n * 2 * kw * sizeof(float)) ||
        std::memcmp(gates1.p, gates2.p, n * vh * sizeof(float2)) ||
        std::memcmp(expected.p, actual.p, n * vw * sizeof(kernels::B)))
        throw std::runtime_error("128-wide head normalization changed");
}

int main() {
    try {
        check_head_norms();
        run(32, 32, 2, 4);
        run(128, 128, 2, 4);
        run(256, 48, 2, 2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "delta chunk check failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
