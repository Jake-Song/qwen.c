// nvcc -std=c++17 -O2 -arch=sm_80 -Isrc tests/moe_gemm.cu -lcublas -o build/test-moe-gemm
//
// Compares the routed-expert GEMMs, which read the tile count on the GPU, with the cuBLAS batched
// GEMMs and SwiGLU kernel they replace on the same routed tiles, checks that blocks past the
// routed tiles write nothing, and times both.
#include "moe_gemm.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cublas_v2.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace kernels;

static void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}
static void check(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(result));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t n) : n(n) { check(cudaMalloc(&p, sizeof(T) * std::max<size_t>(n, 1))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<T> host() const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void upload(const std::vector<T>& h) {
        check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

__global__ void fill(B* x, size_t n, uint64_t seed, float scale) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x)
        x[i] = bf(scale * (float(mix64(seed + i) >> 40) / float(1 << 24) * 2 - 1));
}

// The pointer table the cuBLAS path built, from offsets on the host.
template <int tile_rows>
static std::vector<void*> pointers(const std::vector<int>& offsets, int experts, B* packed,
                                   B* gateup, B* activated, const B* w1, const B* w2, int hidden,
                                   int mid) {
    const int tiles = offsets[experts];
    std::vector<void*> table(6 * tiles);

    for (int e = 0; e < experts; ++e)
        for (int t = offsets[e]; t < offsets[e + 1]; ++t) {
            size_t row = size_t(t) * tile_rows;
            table[t] = const_cast<B*>(w1) + size_t(e) * 2 * mid * hidden;
            table[tiles + t] = packed + row * hidden;
            table[2 * tiles + t] = gateup + row * 2 * mid;
            table[3 * tiles + t] = const_cast<B*>(w2) + size_t(e) * hidden * mid;
            table[4 * tiles + t] = activated + row * mid;
            table[5 * tiles + t] = packed + row * hidden;
        }

    return table;
}

static double compare(const char* name, const std::vector<B>& actual,
                      const std::vector<B>& expected, size_t rows, size_t width) {
    double diff = 0, norm = 0, largest = 0;
    size_t mismatched = 0;

    for (size_t i = 0; i < rows * width; ++i) {
        double a = __bfloat162float(actual[i]), b = __bfloat162float(expected[i]);

        if (!std::isfinite(a) || !std::isfinite(b))
            throw std::runtime_error(std::string(name) + ": nonfinite");

        diff += (a - b) * (a - b);
        norm += b * b;
        largest = std::max(largest, std::abs(a - b) / std::max(std::abs(b), 1e-3));
        mismatched += a != b;
    }

    double relative = std::sqrt(diff / std::max(norm, 1e-30));
    std::printf("  %s rel_l2=%.3g max_rel=%.3g differing=%.2f%%", name, relative, largest,
                100.0 * mismatched / (rows * width));

    // Both round FP32 sums to BF16; only the summation order differs.
    if (relative > 4e-3)
        throw std::runtime_error(std::string(name) + ": differs from cuBLAS");

    return relative;
}

template <int tile_rows>
static void run(int hidden, int mid, int experts, int top, int rows, std::mt19937& rng,
                cublasHandle_t blas) {
    const int bound = std::min(rows * top, (rows * top + tile_rows - 1) / tile_rows +
                                               experts - 1);
    const size_t packed_rows = size_t(bound) * tile_rows;
    // Skewed routing: a few experts are popular, as in the recorded routing.
    std::vector<double> weight(experts);
    for (int e = 0; e < experts; ++e)
        weight[e] = 1.0 / std::pow(1.0 + e, 0.6);
    std::shuffle(weight.begin(), weight.end(), rng);
    std::vector<int> expert(size_t(rows) * top), counts(experts), within(expert.size());

    for (int r = 0; r < rows; ++r) {
        std::vector<double> w = weight;

        for (int j = 0; j < top; ++j) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            int e = pick(rng);
            w[e] = 0;
            expert[size_t(r) * top + j] = e;
            within[size_t(r) * top + j] = counts[e]++;
        }
    }

    Buffer<B> x(size_t(rows) * hidden), w1(size_t(experts) * 2 * mid * hidden),
        w2(size_t(experts) * hidden * mid), routed_out(size_t(rows) * top * hidden),
        reference_packed(packed_rows * hidden), activated(packed_rows * mid),
        reference_activated(packed_rows * mid), gateup(packed_rows * 2 * mid);
    Buffer<int> d_counts(experts), expert_counts(experts), offsets(experts + 1), ids(expert.size()),
        order(expert.size()), within_buf(expert.size()), tile_to_slot(packed_rows);
    fill<<<1024, 256>>>(x.p, x.n, 1, 1.0f);
    fill<<<1024, 256>>>(w1.p, w1.n, 2, 0.05f);
    fill<<<1024, 256>>>(w2.p, w2.n, 3, 0.05f);
    // Padding rows and tiles past the routed count hold a sentinel that must survive.
    const B sentinel = __float2bfloat16(1234.0f);
    check(cudaMemset(reference_packed.p, 0, reference_packed.n * sizeof(B)));
    std::vector<B> marked(activated.n, sentinel);
    activated.upload(marked);
    reference_activated.upload(marked);
    std::vector<B> out_marked(routed_out.n, sentinel);
    routed_out.upload(out_marked);
    d_counts.upload(counts);
    ids.upload(expert);
    order.upload(within);
    within_buf.upload(within);
    tile_offsets<<<1, 256>>>(d_counts.p, offsets.p, experts, tile_rows, false, expert_counts.p);
    build_slot_map<<<(int(expert.size()) + 255) / 256, 256>>>(
        ids.p, within_buf.p, offsets.p, tile_to_slot.p, int(expert.size()), tile_rows);
    permute<<<rows * top, 128>>>(x.p, reference_packed.p, ids.p, order.p, offsets.p, top, hidden,
                                 tile_rows);
    std::vector<int> host_offsets = offsets.host();
    const int tiles = host_offsets[experts];
    std::printf("hidden %d mid %d experts %d top %d rows %d: %d of %d %d-row tiles\n", hidden, mid,
                experts, top, rows, tiles, bound, tile_rows);

    auto table = pointers<tile_rows>(host_offsets, experts, reference_packed.p, gateup.p,
                          reference_activated.p, w1.p, w2.p, hidden, mid);
    Buffer<void*> d_table(table.size());
    d_table.upload(table);
    void** ptrs = d_table.p;
    const float one = 1, zero = 0;
    auto reference = [&] {
        check(cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * mid, tile_rows, hidden,
                                  &one, ptrs, CUDA_R_16BF, hidden, ptrs + tiles, CUDA_R_16BF,
                                  hidden, &zero, ptrs + 2 * tiles, CUDA_R_16BF, 2 * mid, tiles,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        swiglu<<<(tiles * tile_rows * mid + 255) / 256, 256>>>(
            gateup.p, reference_activated.p, tiles * tile_rows, mid, 2 * mid, 0);
        check(cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, hidden, tile_rows, mid, &one,
                                  ptrs + 3 * tiles, CUDA_R_16BF, mid, ptrs + 4 * tiles,
                                  CUDA_R_16BF, mid, &zero, ptrs + 5 * tiles, CUDA_R_16BF, hidden,
                                  tiles, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    auto fused = [&] {
        moe_gemm::Experts::up<tile_rows>(x.p, w1.p, activated.p, offsets.p, expert_counts.p,
                                         tile_to_slot.p, experts, top, bound, hidden, mid, 0);
        moe_gemm::Experts::down<tile_rows>(activated.p, w2.p, routed_out.p, offsets.p,
                                           expert_counts.p, tile_to_slot.p, experts, top, bound,
                                           hidden, mid, 0);
    };
    reference();
    fused();
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());

    const size_t used = size_t(tiles) * tile_rows;
    auto act = activated.host(), ref_act = reference_activated.host();
    compare("activated", act, ref_act, used, mid);

    for (size_t i = used * mid; i < act.size(); ++i)
        if (__bfloat162float(act[i]) != __bfloat162float(sentinel))
            throw std::runtime_error("a block past the routed tiles wrote its output");

    auto out = routed_out.host(), ref_out = reference_packed.host();
    // The down GEMM's inputs already differ by rounding; compare the rows tokens read.
    std::vector<B> ref_gathered;
    auto final_rows = order.host();

    for (int dst : final_rows) {
        ref_gathered.insert(ref_gathered.end(), ref_out.begin() + size_t(dst) * hidden,
                            ref_out.begin() + size_t(dst + 1) * hidden);
    }

    compare("routed", out, ref_gathered, final_rows.size(), hidden);
    std::printf("\n");

    // Timing: the cuBLAS path also needs the host tile count, which this excludes.
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    auto time = [&](auto&& f) {
        constexpr int reps = 20;
        f();
        check(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i)
            f();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        return 1000.0 * ms / reps;
    };
    const int active = int(std::count_if(counts.begin(), counts.end(), [](int c) { return c; }));
    const double bytes = double(active) * 3 * mid * hidden * sizeof(B);
    double ours = time(fused), theirs = time(reference);
    std::printf("  time: expert_gemm %.1f us (%.0f GB/s of active weights), cuBLAS+swiglu %.1f us "
                "(%.0f GB/s), %d active experts\n",
                ours, bytes / ours / 1e3, theirs, bytes / theirs / 1e3, active);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
}

int main(int argc, char** argv) {
    try {
        moe_gemm::Experts::configure();
        cublasHandle_t blas;
        check(cublasCreate(&blas));
        std::mt19937 rng(0);
        // The tiny validation fixture, then Qwen3.5-35B-A3B at the batch sizes the engine runs:
        // one request, small batches, 106 slots, 106 slots with three drafts, a prefill step.
        run<moe_tile_rows>(64, 64, 8, 2, 5, rng, blas);
        run<moe_tile_rows>(64, 64, 8, 2, 80, rng, blas);
        for (int rows : {1, 8, 32, 80, 106, 424, 2048, 8192}) {
            auto same_routing = rng;
            auto same_routing_64 = rng;
            if (rows <= 2048)
                run<moe_tile_rows>(2048, 512, 256, 8, rows, rng, blas);
            if (rows >= 424)
                run<moe_wide_tile_rows>(2048, 512, 256, 8, rows, same_routing, blas);
            if (rows >= 2048)
                run<moe_prefill_tile_rows>(2048, 512, 256, 8, rows, same_routing_64, blas);
        }
        run<moe_wide_tile_rows>(64, 64, 8, 2, 80, rng, blas);
        run<moe_prefill_tile_rows>(64, 64, 8, 2, 80, rng, blas);
        cublasDestroy(blas);
        std::printf("passed\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "failed: %s\n", e.what());
        return 1;
    }
}
