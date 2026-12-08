#pragma once
#include "kernels.cuh"
#include <algorithm>

// Routed-expert matrix products over 16- or 32-row tiles of the packed MoE rows, read on the device.
// The grid covers the host's tile bound; blocks past the routed tile count, which tile_offsets
// writes to offsets[experts], return at once. The launch shape therefore depends only on the
// step's row count, so a CUDA graph can replay it while computing only the routed tiles.
//
// Y[tile rows][N] = X[tile rows][K] * W[expert][N][K]^T with BF16 mma.sync and FP32 accumulation.
// A block computes one tile of rows by `cols` output columns. Four warps each own cols / 4
// columns as n8 fragments; K streams through shared memory in 64-wide stages by cp.async.
// For a 32-row tile, reuse each loaded weight fragment across two 16-row MMA fragments.
namespace moe_gemm {
using kernels::B;
using kernels::moe_tile_rows;
using kernels::moe_wide_tile_rows;

constexpr int bk = 64, stages = 4, warps = 4, threads = 32 * warps;

template <int cols, int tile_rows>
constexpr int smem_bytes() {
    return stages * (tile_rows + cols) * bk * int(sizeof(B));
}

__device__ inline void copy16(void* smem, const void* global) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(global));
}
__device__ inline void commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int pending>
__device__ inline void wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(pending));
}
__device__ inline void ldmatrix4(unsigned (&r)[4], const B* smem) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ inline void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// A stage row holds 64 elements as eight 16-byte chunks, XOR-swizzled by row so that the eight
// rows an ldmatrix phase reads fall in distinct banks.
__device__ inline int swizzle(int row, int chunk) {
    return row * bk + ((chunk ^ (row & 7)) << 3);
}

// Store a weight tile in the order in which the block consumes it. The steady-state
// copy to shared memory is contiguous, including when the gate and up rows are paired.
template <int cols, bool swiglu>
__global__ void pack_weights(const B* input, B* output, int k, int n) {
    const int expert = blockIdx.z, column = blockIdx.y * (swiglu ? cols / 2 : cols);
    input += size_t(expert) * (swiglu ? 2 * n : n) * k;
    output += ((size_t(expert) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * cols * bk;
    for (int i = threadIdx.x; i < cols * bk / 8; i += blockDim.x) {
        int row = i / 8, chunk = i % 8, source = column + row;
        if constexpr (swiglu) {
            constexpr int per = cols / warps, half = per / 2;
            source = column + row / per * half + row % half + (row % per >= half ? n : 0);
        }
        const B* src = input + size_t(source) * k + blockIdx.x * bk + 8 * chunk;
        *reinterpret_cast<uint4*>(output + swizzle(row, chunk)) =
            *reinterpret_cast<const uint4*>(src);
    }
}

// With `swiglu`, the block's columns are `cols / 2` gate columns and the matching up columns
// (the second half of each expert's 2 * mid rows), interleaved so that every warp holds both
// halves of its outputs; it writes silu(gate) * up, rounded as the separate swiglu kernel does.
template <int cols, bool swiglu, int tile_rows>
__global__ void __launch_bounds__(threads)
    expert_gemm(const B* x, const B* w, B* y, const int* offsets, int experts, int k, int n) {
    constexpr int row_fragments = tile_rows / 16;
    constexpr int frags = cols / warps / 8; // n8 fragments per warp
    static_assert(cols % (8 * warps) == 0 && (!swiglu || frags % 2 == 0) && frags % 2 == 0);
    // Adjacent blocks traverse one expert's output columns before moving to the next tile.
    const int tile = blockIdx.y + blockIdx.z * gridDim.y;
    const int block_col = blockIdx.x * (swiglu ? cols / 2 : cols);

    if (tile >= offsets[experts])
        return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int owner = offsets[experts + 1 + tile];
    extern __shared__ __align__(128) unsigned char memory[];
    B* sx = reinterpret_cast<B*>(memory);        // [stages][tile_rows][bk]
    B* sw = sx + stages * tile_rows * bk;         // [stages][cols][bk]
    const B* xt = x + size_t(tile) * tile_rows * k;
    const B* we = w + (size_t(owner) * gridDim.x + blockIdx.x) * cols * k;
    constexpr int loads = cols * bk / 8 / threads;

    const int xchunk = tid % 8;
    auto load = [&](int stage, int k0) {
#pragma unroll
        for (int r = 0; r < row_fragments; ++r) {
            const int xrow = tid / 8 + 16 * r;
            copy16(sx + stage * tile_rows * bk + swizzle(xrow, xchunk),
                   xt + size_t(xrow) * k + k0 + xchunk * 8);
        }
        B* dst = sw + stage * cols * bk;

        for (int j = 0; j < loads; ++j) {
            const int offset = (j * threads + tid) * 8;
            copy16(dst + offset, we + k0 * cols + offset);
        }
    };

    float acc[row_fragments][frags][4] = {};
    const int steps = k / bk;

    for (int s = 0; s < stages - 1; ++s) {
        if (s < steps)
            load(s, s * bk);

        commit();
    }

    for (int step = 0; step < steps; ++step) {
        wait<stages - 2>();
        __syncthreads();
        const int next = step + stages - 1;

        if (next < steps)
            load(next % stages, next * bk);

        commit();
        const B* ax = sx + (step % stages) * tile_rows * bk;
        const B* aw = sw + (step % stages) * cols * bk + warp * frags * 8 * bk;

#pragma unroll
        for (int kk = 0; kk < bk / 16; ++kk) {
            unsigned a[row_fragments][4];
#pragma unroll
            for (int r = 0; r < row_fragments; ++r)
                ldmatrix4(a[r], ax + swizzle((lane & 15) + 16 * r, 2 * kk + (lane >> 4)));
#pragma unroll
            for (int f = 0; f < frags; f += 2) {
                unsigned b[4];
                // Matrices: fragment f at k chunks 2kk and 2kk+1, then fragment f + 1.
                const int m = lane >> 3, row = (f + (m >> 1)) * 8 + (lane & 7);
                ldmatrix4(b, aw + swizzle(row, 2 * kk + (m & 1)));
#pragma unroll
                for (int r = 0; r < row_fragments; ++r) {
                    mma(acc[r][f], a[r], b[0], b[1]);
                    mma(acc[r][f + 1], a[r], b[2], b[3]);
                }
            }
        }
    }

    wait<0>();
    const int g = lane >> 2, c2 = 2 * (lane & 3);
#pragma unroll
    for (int r = 0; r < row_fragments; ++r) {
        const size_t row0 = size_t(tile) * tile_rows + 16 * r + g;
        if constexpr (swiglu) {
            const int half = frags / 2;

#pragma unroll
            for (int f = 0; f < half; ++f) {
                const int col = block_col + warp * half * 8 + f * 8 + c2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float out[2];

                    for (int e = 0; e < 2; ++e) {
                        const float gate = kernels::rounded(acc[r][f][2 * h + e]),
                                    up = kernels::rounded(acc[r][f + half][2 * h + e]);
                        out[e] = kernels::rounded(kernels::silu(gate)) * up;
                    }

                    *reinterpret_cast<__nv_bfloat162*>(y + (row0 + 8 * h) * n + col) =
                        __floats2bfloat162_rn(out[0], out[1]);
                }
            }
        } else {
#pragma unroll
            for (int f = 0; f < frags; ++f) {
                const int col = block_col + warp * frags * 8 + f * 8 + c2;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    *reinterpret_cast<__nv_bfloat162*>(y + (row0 + 8 * h) * n + col) =
                        __floats2bfloat162_rn(acc[r][f][2 * h], acc[r][f][2 * h + 1]);
            }
        }
    }
}

// Packed rows [tiles * tile_rows][hidden] -> activated -> packed rows.
// Requires hidden and mid to be multiples of 64.
struct Experts {
    static constexpr int up_cols = 128, down_wide = 128, down_narrow = 64;

    static dim3 grid(int columns, int tiles) {
        const int y = std::min(tiles, 65535);
        return dim3(columns, y, (tiles - 1) / y + 1);
    }
    static bool supports(int hidden, int mid) { return hidden % bk == 0 && mid % 64 == 0; }
    static void pack_up(const B* src, B* dst, int experts, int hidden, int mid) {
        pack_weights<up_cols, true><<<dim3(hidden / bk, mid / (up_cols / 2), experts), threads>>>(
            src, dst, hidden, mid);
    }
    static void pack_down(const B* src, B* dst, int experts, int hidden, int mid) {
        if (hidden % down_wide == 0)
            pack_weights<down_wide, false><<<dim3(mid / bk, hidden / down_wide, experts), threads>>>(
                src, dst, mid, hidden);
        else
            pack_weights<down_narrow, false><<<dim3(mid / bk, hidden / down_narrow, experts), threads>>>(
                src, dst, mid, hidden);
    }
    template <int tile_rows>
    static void configure_tiles() {
        auto set = [](auto kernel, int bytes) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                cudaSuccess)
                throw std::runtime_error("cannot reserve shared memory for the MoE GEMM");
        };
        set(expert_gemm<up_cols, true, tile_rows>, smem_bytes<up_cols, tile_rows>());
        set(expert_gemm<down_wide, false, tile_rows>, smem_bytes<down_wide, tile_rows>());
        set(expert_gemm<down_narrow, false, tile_rows>, smem_bytes<down_narrow, tile_rows>());
    }
    static void configure() {
        configure_tiles<moe_tile_rows>();
        configure_tiles<moe_wide_tile_rows>();
    }
    template <int tile_rows>
    static void up(const B* packed, const B* w, B* activated, const int* offsets, int experts,
                   int tiles, int hidden, int mid, cudaStream_t stream) {
        expert_gemm<up_cols, true, tile_rows>
            <<<grid(mid / (up_cols / 2), tiles), threads, smem_bytes<up_cols, tile_rows>(), stream>>>(
                packed, w, activated, offsets, experts, hidden, mid);
    }
    template <int tile_rows>
    static void down(const B* activated, const B* w, B* packed, const int* offsets, int experts,
                     int tiles, int hidden, int mid, cudaStream_t stream) {
        if (hidden % down_wide == 0)
            expert_gemm<down_wide, false, tile_rows>
                <<<grid(hidden / down_wide, tiles), threads, smem_bytes<down_wide, tile_rows>(), stream>>>(
                    activated, w, packed, offsets, experts, mid, hidden);
        else
            expert_gemm<down_narrow, false, tile_rows>
                <<<grid(hidden / down_narrow, tiles), threads, smem_bytes<down_narrow, tile_rows>(), stream>>>(activated, w, packed, offsets, experts, mid, hidden);
    }
};
} // namespace moe_gemm
