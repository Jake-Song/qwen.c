#pragma once
#include "kernels.cuh"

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
using kernels::moe_prefill_tile_rows;
using kernels::moe_tile_rows;
using kernels::moe_wide_tile_rows;

constexpr int bk = 64, n_warps = 4;

template <int tile_rows>
__host__ __device__ constexpr int m_warps_for() {
    return tile_rows >= 64 ? 2 : 1;
}
template <int tile_rows>
__host__ __device__ constexpr int stages_for() {
    return tile_rows >= 64 ? 3 : 4;
}
template <int tile_rows>
__host__ __device__ constexpr int threads_for() {
    return 32 * m_warps_for<tile_rows>() * n_warps;
}
template <int cols, int tile_rows>
__host__ __device__ constexpr int smem_bytes() {
    return stages_for<tile_rows>() * (tile_rows + cols) * bk * int(sizeof(B));
}

__device__ inline void copy16(void* smem, const void* global) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(global));
}
__device__ inline void copy16_pred(void* smem, const void* global, bool valid) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(s), "l"(global), "r"(valid ? 16 : 0)
                 : "memory");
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

// With `swiglu`, the block's columns are `cols / 2` gate columns and the matching up columns
// (the second half of each expert's 2 * mid rows), interleaved so that every warp holds both
// halves of its outputs; it writes silu(gate) * up, rounded as the separate swiglu kernel does.
// `swiglu == true` gathers unpermuted token rows directly via `tile_to_slot[row] / top` (avoiding
// physical BF16 permute copies); `swiglu == false` scatters valid tile rows directly into token
// slot order `y[tile_to_slot[row]]` as 16B-coalesced `uint4` writes so `combine` reads contiguously.
template <int cols, bool swiglu, int tile_rows>
__global__ void __launch_bounds__(threads_for<tile_rows>())
    expert_gemm(const B* __restrict__ x, const B* __restrict__ w, B* __restrict__ y,
                const int* __restrict__ offsets, const int* __restrict__ expert_counts,
                const int* __restrict__ tile_to_slot, int experts, int top, int k, int n) {
    constexpr int m_warps = m_warps_for<tile_rows>();
    constexpr int stages = stages_for<tile_rows>();
    constexpr int threads = threads_for<tile_rows>();
    constexpr int warp_rows = tile_rows / m_warps;
    constexpr int row_fragments = warp_rows / 16;
    constexpr int frags = cols / n_warps / 8; // n8 fragments per N-warp
    static_assert(cols % (8 * n_warps) == 0 && (!swiglu || frags % 2 == 0) && frags % 2 == 0);
    static_assert(tile_rows % (16 * m_warps) == 0);
    const int tile = blockIdx.x, block_col = blockIdx.y * (swiglu ? cols / 2 : cols);

    if (tile >= offsets[experts])
        return;

    __shared__ int owner;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / n_warps, wn = warp % n_warps;
    const int warp_row0 = wm * warp_rows;

    if (!tid) {
        int lo = 0, hi = experts;

        while (lo < hi) {
            int m = (lo + hi) / 2;

            if (offsets[m + 1] <= tile)
                lo = m + 1;
            else
                hi = m;
        }

        owner = lo;
    }

    __syncthreads();
    const int owner_e = owner;
    const int tile_row0 = tile * tile_rows;
    const int valid_rows = expert_counts[owner_e] - (tile - offsets[owner_e]) * tile_rows;
    extern __shared__ __align__(128) unsigned char memory[];
    B* sx = reinterpret_cast<B*>(memory);        // [stages][tile_rows][bk]
    B* sw = sx + stages * tile_rows * bk;         // [stages][cols][bk]
    const B* we = w + size_t(owner_e) * (swiglu ? 2 * n : n) * k;
    // The weight row behind each shared row this thread loads.
    constexpr int loads = cols * bk / 8 / threads;
    const B* wrow[loads];
    int wsmem[loads];

    for (int j = 0; j < loads; ++j) {
        const int i = tid + j * threads, row = i / 8, chunk = i % 8;
        int global = block_col + row;

        if (swiglu) {
            // Shared rows of N-warp v: gate columns, then the same up columns.
            const int per = cols / n_warps, half = per / 2, v = row / per, r = row % per;
            global = block_col + v * half + r % half + (r >= half ? n : 0);
        }

        wrow[j] = we + size_t(global) * k + chunk * 8;
        wsmem[j] = swizzle(row, chunk);
    }

    constexpr int x_row_stride = threads / 8;
    const int xchunk = tid % 8;
    const B* xrow_ptr[row_fragments];
    bool xrow_valid[row_fragments];
#pragma unroll
    for (int r = 0; r < row_fragments; ++r) {
        const int xrow = tid / 8 + x_row_stride * r;
        const bool valid = xrow < valid_rows;
        xrow_valid[r] = valid;
        if constexpr (swiglu) {
            const int src_row = valid ? tile_to_slot[size_t(tile_row0) + xrow] / top : 0;
            xrow_ptr[r] = x + size_t(src_row) * k + xchunk * 8;
        } else {
            xrow_ptr[r] = x + (size_t(tile_row0) + xrow) * k + xchunk * 8;
        }
    }

    auto load = [&](int stage, int k0) {
#pragma unroll
        for (int r = 0; r < row_fragments; ++r) {
            const int xrow = tid / 8 + x_row_stride * r;
            copy16_pred(sx + stage * tile_rows * bk + swizzle(xrow, xchunk),
                        xrow_ptr[r] + k0, xrow_valid[r]);
        }
        B* dst = sw + stage * cols * bk;

        for (int j = 0; j < loads; ++j)
            copy16(dst + wsmem[j], wrow[j] + k0);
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
        const B* aw = sw + (step % stages) * cols * bk + wn * frags * 8 * bk;

#pragma unroll
        for (int kk = 0; kk < bk / 16; ++kk) {
            unsigned a[row_fragments][4];
#pragma unroll
            for (int r = 0; r < row_fragments; ++r)
                ldmatrix4(a[r], ax + swizzle(warp_row0 + (lane & 15) + 16 * r, 2 * kk + (lane >> 4)));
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
    if constexpr (swiglu) {
        const int half = frags / 2;
#pragma unroll
        for (int r = 0; r < row_fragments; ++r) {
            const size_t row0 = size_t(tile_row0) + warp_row0 + 16 * r + g;
#pragma unroll
            for (int f = 0; f < half; ++f) {
                const int col = block_col + wn * half * 8 + f * 8 + c2;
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
        }
    } else {
        // Stage BF16 output tile in SMEM, then scatter valid rows as coalesced 16B `uint4` writes
        // into `[rows, top, hidden]` slot order.
        __syncthreads();
        B* sout = reinterpret_cast<B*>(memory);
#pragma unroll
        for (int r = 0; r < row_fragments; ++r) {
            const int rbase = warp_row0 + 16 * r + g;
#pragma unroll
            for (int f = 0; f < frags; ++f) {
                const int c_local = wn * frags * 8 + f * 8 + c2;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    *reinterpret_cast<__nv_bfloat162*>(sout + (rbase + 8 * h) * cols + c_local) =
                        __floats2bfloat162_rn(acc[r][f][2 * h], acc[r][f][2 * h + 1]);
            }
        }
        __syncthreads();
        constexpr int chunks_per_row = cols / 8;
        constexpr int rows_per_step = threads / chunks_per_row;
        const int c_idx = tid % chunks_per_row;
        const int r_off = tid / chunks_per_row;
#pragma unroll
        for (int r = r_off; r < tile_rows; r += rows_per_step) {
            if (r < valid_rows) {
                const int slot = tile_to_slot[size_t(tile_row0) + r];
                reinterpret_cast<uint4*>(y + size_t(slot) * n + block_col)[c_idx] =
                    reinterpret_cast<const uint4*>(sout + r * cols)[c_idx];
            }
        }
    }
}

// Token rows [rows][hidden] -> activated [tiles * tile_rows][mid] -> slot-ordered [rows * top][hidden].
// Requires hidden and mid to be multiples of 64.
struct Experts {
    static constexpr int up_cols = 128, down_wide = 128, down_narrow = 64;

    static bool supports(int hidden, int mid) { return hidden % bk == 0 && mid % 64 == 0; }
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
        configure_tiles<moe_prefill_tile_rows>();
    }
    template <int tile_rows>
    static void up(const B* tokens, const B* w, B* activated, const int* offsets,
                   const int* expert_counts, const int* tile_to_slot, int experts, int top,
                   int tiles, int hidden, int mid, cudaStream_t stream) {
        expert_gemm<up_cols, true, tile_rows>
            <<<dim3(tiles, mid / (up_cols / 2)), threads_for<tile_rows>(),
               smem_bytes<up_cols, tile_rows>(), stream>>>(
                tokens, w, activated, offsets, expert_counts, tile_to_slot, experts, top, hidden,
                mid);
    }
    template <int tile_rows>
    static void down(const B* activated, const B* w, B* routed_out, const int* offsets,
                     const int* expert_counts, const int* tile_to_slot, int experts, int top,
                     int tiles, int hidden, int mid, cudaStream_t stream) {
        if (hidden % down_wide == 0)
            expert_gemm<down_wide, false, tile_rows>
                <<<dim3(tiles, hidden / down_wide), threads_for<tile_rows>(),
                   smem_bytes<down_wide, tile_rows>(), stream>>>(
                    activated, w, routed_out, offsets, expert_counts, tile_to_slot, experts, top,
                    mid, hidden);
        else
            expert_gemm<down_narrow, false, tile_rows>
                <<<dim3(tiles, hidden / down_narrow), threads_for<tile_rows>(),
                   smem_bytes<down_narrow, tile_rows>(), stream>>>(
                    activated, w, routed_out, offsets, expert_counts, tile_to_slot, experts, top,
                    mid, hidden);
    }
};
} // namespace moe_gemm
