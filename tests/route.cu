// nvcc -std=c++17 -O3 -arch=sm_80 -Isrc tests/route.cu -o build/test-route
#include "kernels.cuh"
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace kernels;

static void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

template <class T>
struct Buffer {
    T* p;
    explicit Buffer(int count) { check(cudaMallocManaged(&p, count * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
};

static void test(int rows) {
    constexpr int experts = 256, k = 8, pitch = 304;
    const int assignments = rows * k;
    Buffer<B> logits(rows * pitch), weights(assignments), reference_weights(assignments);
    Buffer<int> counts(experts), reference_counts(experts), ids(assignments),
        reference_ids(assignments), within(assignments);
    for (int r = 0; r < rows; ++r) {
        for (int e = 0; e < experts; ++e) {
            // Ties, signed zeros and eight winners from the same warp lane.
            const float normal = float(int(mix64(r * experts + e) % 129) - 64) * 0.125f;
            const float score = r % 13 == 0 ? (e % 32 == 3 ? 16 : -16)
                              : r % 11 == 0 ? (e % 2 ? -0.f : 0.f)
                                           : normal;
            logits.p[r * pitch + e] = __float2bfloat16(score);
        }
    }
    auto reference = [&] {
        check(cudaMemset(reference_counts.p, 0, experts * sizeof(int)));
        route<<<rows, 256>>>(logits.p, pitch, experts, k, reference_counts.p, reference_ids.p,
                             within.p, reference_weights.p);
    };
    auto optimized = [&] {
        check(cudaMemset(counts.p, 0, experts * sizeof(int)));
        route_256_top8<<<(rows + 3) / 4, 128>>>(logits.p, pitch, rows, counts.p, ids.p, within.p,
                                               weights.p);
    };
    reference();
    optimized();
    check(cudaDeviceSynchronize());
    if (std::memcmp(ids.p, reference_ids.p, assignments * sizeof(int)) ||
        std::memcmp(weights.p, reference_weights.p, assignments * sizeof(B)) ||
        std::memcmp(counts.p, reference_counts.p, experts * sizeof(int)))
        throw std::runtime_error("warp routing differed from the bitonic routing");

    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    auto time = [&](auto run) {
        constexpr int repeats = 100;
        check(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i)
            run();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        return ms * 1000 / repeats;
    };
    const float before = time(reference), after = time(optimized);
    std::printf("%d rows match bitwise, routing %.2f -> %.2f us\n", rows, before, after);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
}

static void test_tile_offsets() {
    for (int experts : {1, 17, 32, 255, 256, 513}) {
        for (int tile_rows : {16, 32, 64}) {
            for (bool clear : {false, true}) {
                Buffer<int> counts(experts), offsets(experts + 1);
                int expected_total = 0;
                Buffer<int> expected(experts + 1);
                for (int e = 0; e < experts; ++e) {
                    const int c = int(mix64(e * 131 + experts * 17 + tile_rows) % 70);
                    counts.p[e] = e % 3 == 0 ? 0 : c;
                    expected.p[e] = expected_total;
                    expected_total += (counts.p[e] + tile_rows - 1) / tile_rows;
                }
                expected.p[experts] = expected_total;
                std::memset(offsets.p, -1, (experts + 1) * sizeof(int));

                tile_offsets<<<1, 256>>>(counts.p, offsets.p, experts, tile_rows, clear);
                check(cudaDeviceSynchronize());

                if (std::memcmp(offsets.p, expected.p, (experts + 1) * sizeof(int)))
                    throw std::runtime_error("parallel tile_offsets differed from reference");
                if (clear) {
                    for (int e = 0; e < experts; ++e) {
                        if (counts.p[e] != 0)
                            throw std::runtime_error("tile_offsets did not clear counts");
                    }
                }
            }
        }
    }
    std::printf("tile_offsets bitwise checks passed\n");
}

int main() {
    test_tile_offsets();
    for (int rows : {1, 106, 425, 2048})
        test(rows);
}
