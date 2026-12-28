// Device token routing is independent of BF16 model kernels and also runs on SM75.
#include "token_pipeline.cuh"
#include <cuda_runtime.h>
#include <cassert>
#include <iostream>

static void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read(int n) {
        std::vector<T> out(n);
        check(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

static void exercise(int k) {
    // Reorder slots and cross CUDA block boundaries with variable-length verification runs.
    constexpr int slots = 67;
    const int stride = k + 1, capacity = slots * stride;
    Buffer<int> cache(capacity), ids(capacity);
    Buffer<Sample> samples(capacity);
    Buffer<Row> rows(capacity + 2);
    Buffer<VerifiedToken> results(capacity);
    std::vector<int> table(capacity, -1), targets, expected;
    std::vector<Row> input;
    std::vector<Sample> picks;
    std::vector<int> for_slot(slots);
    for (int slot = slots - 1; slot >= 0; --slot) {
        int length = 1 + slot % stride;
        int accepted = (slot / stride) % length;
        const int first = int(input.size());
        for_slot[slot] = first;
        for (int d = 0; d < length; ++d) {
            int id = 20 * slot + d;
            table[slot * stride + d] = id;
            input.push_back({~d, slot, 100 + d});
            picks.push_back({first + d, 0, 0});
            targets.push_back(id + (d == accepted ? 7 : 1));
            expected.push_back(id);
        }
    }
    const int n = input.size();
    cache.upload(table);
    rows.upload(input);
    samples.upload(picks);
    ids.upload(targets);
    int blocks = (n + 127) / 128;
    token_pipeline::gather<<<blocks, 128>>>(rows.p, n, cache.p, stride, nullptr);
    token_pipeline::publish<<<blocks, 128>>>(n, rows.p, samples.p, ids.p, cache.p, stride, results.p);
    auto verified = results.read(n);
    auto actual = rows.read(n);
    for (int i = 0; i < n; ++i) {
        assert(actual[i].token == expected[i]);
        assert(verified[i].token == targets[i]);
        bool match = i + 1 < n && input[i + 1].slot == input[i].slot &&
                     targets[i] == expected[i + 1];
        assert(verified[i].matched == match);
    }
    auto saved = cache.read(capacity);
    for (int slot = 0; slot < slots; ++slot) {
        int accepted = (slot / stride) % (1 + slot % stride);
        assert(saved[slot * stride] == targets[for_slot[slot] + accepted]);
    }

    // A first draft can mix ordinary prompt IDs with arbitrary target output indices.
    rows.upload({{33, 1, 0}, {~(n - 1), 1, 1}, {~0, slots - 1, 1}});
    token_pipeline::gather<<<1, 128>>>(rows.p, 3, cache.p, stride, ids.p);
    actual = rows.read(3);
    assert(actual[0].token == 33 && actual[1].token == targets.back());
    assert(actual[2].token == targets.front());
    samples.upload({{2, 0, 0}, {1, 0, 0}});
    for (int d = 0; d < k; ++d) {
        ids.upload({123 + d, 42 + d});
        token_pipeline::scatter<<<1, 128>>>(2, rows.p, samples.p, ids.p, cache.p, stride, d);
        rows.upload({{33, 1, 0}, {~(d + 1), 1, 1}, {~(d + 1), slots - 1, 1}});
        token_pipeline::gather<<<1, 128>>>(rows.p, 3, cache.p, stride, nullptr);
        actual = rows.read(3);
        assert(actual[1].token == 42 + d && actual[2].token == 123 + d);
    }
}

int main() {
    for (int depth = 0; depth <= 8; ++depth)
        exercise(depth);
    std::cout << "Device token routing passed for K=0..8\n";
}
