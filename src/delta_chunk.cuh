#pragma once
#include "engine.hpp"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

namespace delta_chunk {
constexpr int width = 64;

struct Run {
    int first_chunk, count, slot, position;
};

struct Plan {
    std::vector<int> starts;
    std::vector<Run> runs;
    std::vector<Segment> recurrent;

    void build(const Batch& batch, int capacity) {
        starts.clear();
        runs.clear();
        recurrent.clear();
        if (!capacity || batch.rows.size() - batch.decode_rows < width ||
            std::none_of(
                batch.segments.begin(), batch.segments.end(),
                [](const Segment& s) { return s.length >= width; }))
            return;

        for (const auto& s : batch.segments) {
            int count = std::min(s.length / width, capacity - int(starts.size()));
            if (count) {
                runs.push_back({int(starts.size()), count, s.slot, s.position});
                for (int i = 0; i < count; ++i)
                    starts.push_back(s.first + i * width);
            }
            int done = count * width;
            if (done < s.length) {
                Segment tail = s;
                tail.first += done;
                tail.length -= done;
                tail.position += done;
                recurrent.push_back(tail);
            }
        }
    }
};

// One 64-token tile per value head. The triangular solve and the carried state stay in FP32.
struct alignas(32) Factors {
    float solve[width][width], readout[width][width], prefix[width], suffix[width];
};

// One warp computes a 16x16 output tile. Transposed operands are loaded as column-major views.
template <bool transpose_a, bool transpose_b>
__device__ inline void multiply(const float* a, int lda, const float* b, int ldb, int inner,
                                float* c, int ldc, float carry = 0) {
    namespace wmma = nvcuda::wmma;
    using LayoutA = std::conditional_t<transpose_a, wmma::col_major, wmma::row_major>;
    using LayoutB = std::conditional_t<transpose_b, wmma::col_major, wmma::row_major>;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    if (carry == 0) {
        wmma::fill_fragment(acc, 0.0f);
    } else {
        wmma::load_matrix_sync(acc, c, ldc, wmma::mem_row_major);
        for (int i = 0; i < acc.num_elements; ++i)
            acc.x[i] *= carry;
    }
    for (int k = 0; k < inner; k += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, LayoutA> x;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, LayoutB> y;
        wmma::load_matrix_sync(x, a + (transpose_a ? k * lda : k), lda);
        wmma::load_matrix_sync(y, b + (transpose_b ? k : k * ldb), ldb);
        // Retain the discarded mantissa in a second TF32 operand. The cross terms keep
        // recurrent state and near-tied logits close to the FP32 token-by-token update.
        auto xlo = x;
        auto ylo = y;
        for (int i = 0; i < x.num_elements; ++i) {
            x.x[i] = wmma::__float_to_tf32(x.x[i]);
            xlo.x[i] = wmma::__float_to_tf32(xlo.x[i] - x.x[i]);
        }
        for (int i = 0; i < y.num_elements; ++i) {
            y.x[i] = wmma::__float_to_tf32(y.x[i]);
            ylo.x[i] = wmma::__float_to_tf32(ylo.x[i] - y.x[i]);
        }
        wmma::mma_sync(acc, xlo, y, acc);
        wmma::mma_sync(acc, x, ylo, acc);
        wmma::mma_sync(acc, x, y, acc);
    }
    wmma::store_matrix_sync(c, acc, ldc, wmma::mem_row_major);
}

// All chunks are independent here, including chunks of the same request.
// D[i,j] is the product of decay gates after j through i. Forming products directly also
// handles a zero gate or an underflowed prefix without ever dividing by it.
__global__ void prepare(const float* qk, const float2* gates, const int* starts, Factors* factors,
                        int kh, int vh, int dk) {
    __shared__ __align__(32) float lower[width][width], tmp[width][width];
    __shared__ float alpha[width], beta[width];
    int first = starts[blockIdx.x], h = blockIdx.y, tid = threadIdx.x;
    int kw = kh * dk, stride = 2 * kw;
    const float* q = qk + size_t(first) * stride + (h / (vh / kh)) * dk;
    const float* k = q + kw;
    Factors& f = factors[size_t(blockIdx.x) * vh + h];
    if (tid < width) {
        float2 gate = gates[size_t(first + tid) * vh + h];
        alpha[tid] = gate.x;
        beta[tid] = gate.y;
    }
    for (int tile = tid / 32; tile < 16; tile += blockDim.x / 32) {
        int i = tile / 4 * 16, j = tile % 4 * 16;
        if (j <= i) {
            multiply<false, true>(k + i * stride, stride, k + j * stride, stride, dk, &lower[i][j],
                                  width);
            multiply<false, true>(q + i * stride, stride, k + j * stride, stride, dk, &tmp[i][j],
                                  width);
        }
    }
    __syncthreads();
    if (tid < width) {
        int j = tid;
        float decay = 1;
        for (int i = 0; i < width; ++i) {
            if (i > j)
                decay *= alpha[i];
            f.readout[i][j] = i >= j ? decay * tmp[i][j] : 0;
            lower[i][j] = i > j ? beta[i] * decay * lower[i][j] : float(i == j);
            if (j == 0)
                f.prefix[i] = alpha[0] * decay;
        }
        f.suffix[j] = decay;
    }
    __syncthreads();

    // Invert a unit lower triangular matrix by doubling the block size. In each pair of
    // diagonal blocks A,C already inverted, the new lower-left block is -inv(C) B inv(A).
    for (int half = 1; half < width; half *= 2) {
        for (int p = tid; p < width / 2 * half; p += blockDim.x) {
            int base = p / (half * half) * (2 * half);
            int i = base + half + p / half % half, j = base + p % half;
            float sum = 0;
            for (int l = j; l < base + half; ++l)
                sum = fmaf(lower[i][l], lower[l][j], sum);
            tmp[i][j] = sum;
        }
        __syncthreads();
        for (int p = tid; p < width / 2 * half; p += blockDim.x) {
            int base = p / (half * half) * (2 * half);
            int i = base + half + p / half % half, j = base + p % half;
            float sum = 0;
            for (int l = base + half; l <= i; ++l)
                sum = fmaf(lower[i][l], tmp[l][j], sum);
            lower[i][j] = -sum;
        }
        __syncthreads();
    }
    for (int p = tid; p < width * width; p += blockDim.x) {
        int i = p / width, j = p % width;
        f.solve[i][j] = lower[i][j] * beta[j];
    }
}

// Each block owns 16 value columns of one request/head state. A whole chunk's predictions,
// corrections and outputs are matrix products; only the boundary state passes to the next chunk.
__global__ void apply(const float* qk, const __nv_bfloat16* values, float* state,
                      __nv_bfloat16* out, const Run* runs, const int* starts,
                      const Factors* factors, int kh, int vh, int dk, int dv) {
    extern __shared__ __align__(32) float memory[]; // [16, dk], value-major as in the state cache
    __shared__ __align__(32) float rhs[width][16], y[width][16], change[width][16];
    int tid = threadIdx.x, warp = tid / 32, v = blockIdx.x * 16, h = blockIdx.y;
    Run run = runs[blockIdx.z];
    float* cache = state + ((size_t(run.slot) * vh + h) * dv + v) * dk;
    int kw = kh * dk, stride = 2 * kw, channels = stride + vh * dv;
    for (int p = tid; p < 16 * dk; p += blockDim.x)
        memory[p] = run.position ? cache[p] : 0;
    __syncthreads();

    int row = warp * 16;
    for (int chunk = run.first_chunk; chunk < run.first_chunk + run.count; ++chunk) {
        const Factors& f = factors[size_t(chunk) * vh + h];
        int first = starts[chunk];
        const float* q = qk + size_t(first) * stride + (h / (vh / kh)) * dk;
        const float* k = q + kw;
        multiply<false, true>(k + row * stride, stride, memory, dk, dk, rhs[row], 16);
        multiply<false, true>(q + row * stride, stride, memory, dk, dk, y[row], 16);
        __syncthreads();
        for (int p = tid; p < width * 16; p += blockDim.x) {
            int i = p / 16, j = p % 16;
            float value =
                __bfloat162float(values[size_t(first + i) * channels + stride + h * dv + v + j]);
            rhs[i][j] = fmaf(-f.prefix[i], rhs[i][j], value);
            y[i][j] *= f.prefix[i];
        }
        __syncthreads();
        multiply<false, false>(f.solve[row], width, rhs[0], 16, width, change[row], 16);
        __syncthreads();
        multiply<false, false>(f.readout[row], width, change[0], 16, width, y[row], 16, 1);
        __syncthreads();
        for (int p = tid; p < width * 16; p += blockDim.x) {
            int i = p / 16, j = p % 16;
            out[(size_t(first + i) * vh + h) * dv + v + j] = __float2bfloat16_rn(y[i][j]);
            change[i][j] *= f.suffix[i];
        }
        __syncthreads();
        for (int col = warp * 16; col < dk; col += blockDim.x / 32 * 16)
            multiply<true, false>(change[0], 16, k + col, stride, width, memory + col, dk,
                                  f.prefix[width - 1]);
        __syncthreads();
    }
    for (int p = tid; p < 16 * dk; p += blockDim.x)
        cache[p] = memory[p];
}

inline void forward(const Plan& plan, const Run* runs, const int* starts, Factors* factors,
                    const float* qk, const __nv_bfloat16* values, const float2* gates, float* state,
                    __nv_bfloat16* out, int kh, int vh, int dk, int dv, cudaStream_t stream) {
    prepare<<<dim3(plan.starts.size(), vh), 256, 0, stream>>>(qk, gates, starts, factors, kh, vh,
                                                              dk);
    apply<<<dim3(dv / 16, vh, plan.runs.size()), 128, 16 * dk * sizeof(float), stream>>>(
        qk, values, state, out, runs, starts, factors, kh, vh, dk, dv);
}
} // namespace delta_chunk
