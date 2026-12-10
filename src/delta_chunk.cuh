#pragma once
#include "engine.hpp"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

namespace delta_chunk {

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

// Generic fallback workspace (used when dk != 128 or dv != 128).
struct alignas(32) Factors {
    float solve[width][width], readout[width][width], prefix[width], suffix[width];
};

// Fast-path SM80 PTX FLA workspace per (chunk, value_head) for dk == 128 && dv == 128:
//   W[64][128] (BF16, 16 KB) + U/Delta[64][128] (BF16, 16 KB) +
//   H_c[128][128] (BF16, 32 KB) + prefix[64] + suffix[64] (FP32, 512 B) = 66,048 B.
struct alignas(32) FlaChunk {
    __nv_bfloat16 w[width * 128];
    __nv_bfloat16 u[width * 128];
    __nv_bfloat16 h[128 * 128];
    float prefix[width];
    float suffix[width];
};

inline bool use_fla_128(int dk, int dv) {
    return dk == 128 && dv == 128;
}

inline size_t chunk_bytes(int dk, int dv) {
    return use_fla_128(dk, dv) ? sizeof(FlaChunk) : sizeof(Factors);
}

namespace ptx {
constexpr int bk = 64;

__device__ inline int swz(int row, int chunk) {
    return row * bk + ((chunk ^ (row & 7)) << 3);
}
__device__ inline int swz_elem(int row, int col) {
    return row * bk + (col ^ ((row & 7) << 3));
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
__device__ inline void ldmatrix4(unsigned (&r)[4], const __nv_bfloat16* smem) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ inline void ldmatrix4_trans(unsigned (&r)[4], const __nv_bfloat16* smem) {
    unsigned s = unsigned(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ inline void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Load [64][128] FP32 matrix (row stride `stride`) into two swizzled [64][64] BF16 SMEM tiles.
__device__ inline void load_fp32_64x128(const float* src, int stride, __nv_bfloat16* lo,
                                        __nv_bfloat16* hi, int tid) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = tid + j * 256;
        const int r = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const float4 v = *reinterpret_cast<const float4*>(src + size_t(r) * stride + c4);
        __nv_bfloat16* dst = (c4 < 64 ? lo : hi) + swz_elem(r, c4 & 63);
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v.x, v.y);
        *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(v.z, v.w);
    }
}
// Async-copy [64][128] BF16 matrix (row stride `stride`) into two swizzled [64][64] SMEM tiles.
__device__ inline void copy_bf16_64x128(const __nv_bfloat16* src, int stride, __nv_bfloat16* lo,
                                        __nv_bfloat16* hi, int tid) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = tid + j * 256;
        const int r = idx >> 3;
        const int ch = idx & 7;
        copy16(lo + swz(r, ch), src + size_t(r) * stride + ch * 8);
        copy16(hi + swz(r, ch), src + size_t(r) * stride + 64 + ch * 8);
    }
}
// Copy [64][128] Q/K tile into two swizzled [64][64] BF16 SMEM tiles.
// BF16 Q/K uses 16B cp.async directly (caller commits/waits); FP32 converts via float4 loads.
template <class QK>
__device__ inline void copy_qk_64x128(const QK* src, int stride, __nv_bfloat16* lo,
                                      __nv_bfloat16* hi, int tid) {
    if constexpr (std::is_same_v<QK, __nv_bfloat16>) {
        copy_bf16_64x128(src, stride, lo, hi, tid);
    } else {
        load_fp32_64x128(src, stride, lo, hi, tid);
    }
}
// Async-copy [64][64] BF16 tile (row stride `stride`) into one swizzled [64][64] SMEM tile.
__device__ inline void copy_bf16_64x64(const __nv_bfloat16* src, int stride, __nv_bfloat16* dst,
                                       int tid) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = tid + j * 256;
        const int r = idx >> 3;
        const int ch = idx & 7;
        copy16(dst + swz(r, ch), src + size_t(r) * stride + ch * 8);
    }
}
__device__ inline int tri_row(int t) {
    constexpr int r[10] = {0, 16, 16, 32, 32, 32, 48, 48, 48, 48};
    return r[t];
}
__device__ inline int tri_col(int t) {
    constexpr int c[10] = {0, 0, 16, 0, 16, 32, 0, 16, 32, 48};
    return c[t];
}
// Accumulate 16x16 tile of A[64][64] @ B[64][64]^T into two m16n8 fragments acc[2][4].
__device__ inline void mma_16x16_nt(float (&acc)[2][4], const __nv_bfloat16* a_smem,
                                    const __nv_bfloat16* b_smem, int r0, int c0, int lane) {
    const int m = lane >> 3, lb = lane & 7;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        unsigned a[4], b[4];
        ldmatrix4(a, a_smem + swz(r0 + (lane & 15), 2 * kk + (lane >> 4)));
        ldmatrix4(b, b_smem + swz(c0 + (m >> 1) * 8 + lb, 2 * kk + (m & 1)));
        mma(acc[0], a, b[0], b[1]);
        mma(acc[1], a, b[2], b[3]);
    }
}
// Accumulate 16x32 tile of A[64][64] @ B[64][64] (both row-major) into acc[4][4].
__device__ inline void mma_16x32_nn(float (&acc)[4][4], const __nv_bfloat16* a_smem,
                                    const __nv_bfloat16* b_smem, int r0, int c0, int lane) {
    const int m = lane >> 3, lb = lane & 7, c0_ch = c0 >> 3;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        unsigned a[4];
        ldmatrix4(a, a_smem + swz(r0 + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
        for (int f = 0; f < 4; f += 2) {
            unsigned b[4];
            ldmatrix4_trans(b, b_smem + swz(16 * kk + (m & 1) * 8 + lb, c0_ch + f + (m >> 1)));
            mma(acc[f], a, b[0], b[1]);
            mma(acc[f + 1], a, b[2], b[3]);
        }
    }
}
// Accumulate 16x32 tile of A[64][64] @ B[64][64]^T into acc[4][4].
__device__ inline void mma_16x32_nt(float (&acc)[4][4], const __nv_bfloat16* a_smem,
                                    const __nv_bfloat16* b_smem, int r0, int c0, int lane) {
    const int m = lane >> 3, lb = lane & 7;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        unsigned a[4];
        ldmatrix4(a, a_smem + swz(r0 + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
        for (int f = 0; f < 4; f += 2) {
            unsigned b[4];
            ldmatrix4(b, b_smem + swz(c0 + (f + (m >> 1)) * 8 + lb, 2 * kk + (m & 1)));
            mma(acc[f], a, b[0], b[1]);
            mma(acc[f + 1], a, b[2], b[3]);
        }
    }
}
} // namespace ptx

// Stage 1 (parallel across all chunks and value heads, dk=128, dv=128):
// K@K^T (PTX mma) -> FP32 division-free triangular inverse -> W = T@(p*K), U = T@V (PTX mma).
template <class QK>
__global__ void __launch_bounds__(256)
    fla_prepare_wu_128(const QK* __restrict__ qk, const __nv_bfloat16* __restrict__ values,
                       const float2* __restrict__ gates, const int* __restrict__ starts,
                       FlaChunk* __restrict__ chunks, int kh, int vh) {
    constexpr int f_ld = width + 4;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* k_lo = reinterpret_cast<__nv_bfloat16*>(smem);               // 8 KB
    auto* k_hi = k_lo + width * ptx::bk;                               // 8 KB
    auto* lower = reinterpret_cast<float(*)[f_ld]>(k_hi + width * ptx::bk); // 17,408 B
    unsigned char* scratch = reinterpret_cast<unsigned char*>(lower + width); // 17,408 B
    auto* tmp_fp32 = reinterpret_cast<float(*)[f_ld]>(scratch);
    auto* t_smem = reinterpret_cast<__nv_bfloat16*>(scratch);          // 8 KB (reuses scratch)
    __shared__ float alpha[width], beta[width], prefix[width], suffix[width];

    const int first = starts[blockIdx.x], h = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kw = kh * 128, stride = 2 * kw, channels = stride + vh * 128;
    const QK* k_base = qk + size_t(first) * stride + kw + (h / (vh / kh)) * 128;
    FlaChunk& out = chunks[size_t(blockIdx.x) * vh + h];

    if (tid < width) {
        const float2 g = gates[size_t(first + tid) * vh + h];
        alpha[tid] = g.x;
        beta[tid] = g.y;
    }

    // 1) Load K[64][128] once (BF16 cp.async or FP32 float4) into swizzled k_lo + k_hi.
    ptx::copy_qk_64x128(k_base, stride, k_lo, k_hi, tid);
    if constexpr (std::is_same_v<QK, __nv_bfloat16>) {
        ptx::commit();
        ptx::wait<0>();
    }
    __syncthreads();

    // 2) Lower-triangular K @ K^T (10 16x16 tiles across 8 warps).
    float acc0[2][4] = {}, acc1[2][4] = {};
    const int r0 = ptx::tri_row(warp), c0 = ptx::tri_col(warp);
    ptx::mma_16x16_nt(acc0, k_lo, k_lo, r0, c0, lane);
    ptx::mma_16x16_nt(acc0, k_hi, k_hi, r0, c0, lane);
    if (warp < 2) {
        const int r1 = ptx::tri_row(warp + 8), c1 = ptx::tri_col(warp + 8);
        ptx::mma_16x16_nt(acc1, k_lo, k_lo, r1, c1, lane);
        ptx::mma_16x16_nt(acc1, k_hi, k_hi, r1, c1, lane);
    }

    const int g = lane >> 2, c2 = 2 * (lane & 3);
    auto store_16x16_f32 = [&](float (&acc)[2][4], int rb, int cb) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            lower[rb + g][cb + f * 8 + c2] = acc[f][0];
            lower[rb + g][cb + f * 8 + c2 + 1] = acc[f][1];
            lower[rb + g + 8][cb + f * 8 + c2] = acc[f][2];
            lower[rb + g + 8][cb + f * 8 + c2 + 1] = acc[f][3];
        }
    };
    store_16x16_f32(acc0, r0, c0);
    if (warp < 2)
        store_16x16_f32(acc1, ptx::tri_row(warp + 8), ptx::tri_col(warp + 8));
    __syncthreads();

    // 3) Unit lower-triangular L and prefix/suffix decay (division-free FP32).
    if (tid < width) {
        const int j = tid;
        float decay = 1.0f;
        for (int i = 0; i < width; ++i) {
            if (i > j)
                decay *= alpha[i];
            lower[i][j] = i > j ? beta[i] * decay * lower[i][j] : float(i == j);
            if (j == 0)
                prefix[i] = alpha[0] * decay;
        }
        suffix[j] = decay;
    }
    __syncthreads();

    if (tid < width) {
        out.prefix[tid] = prefix[tid];
        out.suffix[tid] = suffix[tid];
    }

    // 4) Block-doubling FP32 inversion of unit lower-triangular L (bit-shift indexed, 0 div/mod).
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int half = 1 << s;
        const int mask = half - 1;
        const int total = (width >> 1) << s;
        for (int p = tid; p < total; p += 256) {
            const int base = (p >> (2 * s)) << (s + 1);
            const int i = base + half + ((p >> s) & mask);
            const int j = base + (p & mask);
            float sum = 0.0f;
            for (int l = j; l < base + half; ++l)
                sum = fmaf(lower[i][l], lower[l][j], sum);
            tmp_fp32[i][j] = sum;
        }
        __syncthreads();
        for (int p = tid; p < total; p += 256) {
            const int base = (p >> (2 * s)) << (s + 1);
            const int i = base + half + ((p >> s) & mask);
            const int j = base + (p & mask);
            float sum = 0.0f;
            for (int l = base + half; l <= i; ++l)
                sum = fmaf(lower[i][l], tmp_fp32[l][j], sum);
            lower[i][j] = -sum;
        }
        __syncthreads();
    }

    // 5) Materialize T = lower(L^{-1} * diag(beta)) in swizzled BF16 t_smem, AND scale k_lo/k_hi
    //    in place by prefix[row] so W = T @ (p*K) needs zero extra global reads of K.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = tid + j * 256;
        const int r = idx >> 5;
        const int c = (idx & 31) << 1; // 2 elements per thread
        const float t0 = r >= c ? lower[r][c] * beta[c] : 0.0f;
        const float t1 = r >= (c + 1) ? lower[r][c + 1] * beta[c + 1] : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(t_smem + ptx::swz_elem(r, c)) =
            __floats2bfloat162_rn(t0, t1);

        const float pr = prefix[r];
        auto* plo = reinterpret_cast<__nv_bfloat162*>(k_lo + ptx::swz_elem(r, c));
        const float2 vlo = __bfloat1622float2(*plo);
        *plo = __floats2bfloat162_rn(vlo.x * pr, vlo.y * pr);

        auto* phi = reinterpret_cast<__nv_bfloat162*>(k_hi + ptx::swz_elem(r, c));
        const float2 vhi = __bfloat1622float2(*phi);
        *phi = __floats2bfloat162_rn(vhi.x * pr, vhi.y * pr);
    }
    __syncthreads();

    // 6) W = T @ (p*K): 8 warps arranged 4x2 (each warp computes 16x32 of W_lo and W_hi).
    const int wrow = (warp >> 1) * 16;
    const int wcol = (warp & 1) * 32;
    auto store_16x32_bf16 = [&](float (&acc)[4][4], __nv_bfloat16* dst, int col_offset) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int col = col_offset + wcol + f * 8 + c2;
            *reinterpret_cast<__nv_bfloat162*>(dst + (wrow + g) * 128 + col) =
                __floats2bfloat162_rn(acc[f][0], acc[f][1]);
            *reinterpret_cast<__nv_bfloat162*>(dst + (wrow + g + 8) * 128 + col) =
                __floats2bfloat162_rn(acc[f][2], acc[f][3]);
        }
    };
    {
        float wlo[4][4] = {}, whi[4][4] = {};
        ptx::mma_16x32_nn(wlo, t_smem, k_lo, wrow, wcol, lane);
        ptx::mma_16x32_nn(whi, t_smem, k_hi, wrow, wcol, lane);
        store_16x32_bf16(wlo, out.w, 0);
        store_16x32_bf16(whi, out.w, 64);
    }
    __syncthreads();

    // 7) U = T @ V: async-load V[64][128] (already BF16) into k_lo + k_hi, compute via PTX mma.
    ptx::copy_bf16_64x128(values + size_t(first) * channels + stride + h * 128, channels, k_lo,
                          k_hi, tid);
    ptx::commit();
    ptx::wait<0>();
    __syncthreads();
    {
        float ulo[4][4] = {}, uhi[4][4] = {};
        ptx::mma_16x32_nn(ulo, t_smem, k_lo, wrow, wcol, lane);
        ptx::mma_16x32_nn(uhi, t_smem, k_hi, wrow, wcol, lane);
        store_16x32_bf16(ulo, out.u, 0);
        store_16x32_bf16(uhi, out.u, 64);
    }
}

// Stage 2 (sequential across chunks per request/head, V_TILE=64 -> 64 blocks = 1 wave on A100):
// Keeps FP32 state S[64][128] 100% in registers (32 FP32 regs/thread across 256 threads).
// Double-buffers W and K in separate SMEM tiles so K[chunk] overlaps GEMM 1 and W[chunk+1]
// overlaps GEMM 2 via cp.async.
constexpr int fla_chunk_h_smem =
    7 * width * ptx::bk * int(sizeof(__nv_bfloat16)) + width * int(sizeof(float));

template <class QK>
__global__ void __launch_bounds__(256)
    fla_chunk_h_128(const QK* __restrict__ qk, float* __restrict__ state,
                    const Run* __restrict__ runs, const int* __restrict__ starts,
                    FlaChunk* __restrict__ chunks, int kh, int vh) {
    extern __shared__ __align__(128) unsigned char smem[];
    auto* s_lo = reinterpret_cast<__nv_bfloat16*>(smem); // 8 KB: S[64][0..63]
    auto* s_hi = s_lo + width * ptx::bk;                 // 8 KB: S[64][64..127]
    auto* w_lo = s_hi + width * ptx::bk;                 // 8 KB: W[64][0..63]
    auto* w_hi = w_lo + width * ptx::bk;                 // 8 KB: W[64][64..127]
    auto* k_lo = w_hi + width * ptx::bk;                 // 8 KB: K[64][0..63]
    auto* k_hi = k_lo + width * ptx::bk;                 // 8 KB: K[64][64..127]
    auto* d_smem = k_hi + width * ptx::bk;               // 8 KB: (s*Delta)[64][64]
    auto* suffix = reinterpret_cast<float*>(d_smem + width * ptx::bk); // 256 B

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int v0 = blockIdx.x * 64, h = blockIdx.y;
    const Run run = runs[blockIdx.z];
    if (run.count <= 0)
        return;

    float* cache = state + ((size_t(run.slot) * vh + h) * 128 + v0) * 128;
    const int kw = kh * 128, stride = 2 * kw;
    const int kh_idx = h / (vh / kh);
    const int end_chunk = run.first_chunk + run.count;

    // Prefetch chunk 0's W while loading initial FP32 state S into registers.
    ptx::copy_bf16_64x128(chunks[size_t(run.first_chunk) * vh + h].w, 128, w_lo, w_hi, tid);
    ptx::commit();

    // 8 warps arranged 4(v) x 2(k): each warp owns 16(v) x 64(k) = 8 m16n8 tiles = 32 FP32 regs.
    const int wv = (warp >> 1) * 16;
    const int wk = (warp & 1) * 64;
    __nv_bfloat16* s_tile = (warp & 1) ? s_hi : s_lo;
    __nv_bfloat16* k_tile = (warp & 1) ? k_hi : k_lo;

    float s_reg[8][4];
    if (run.position) {
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const int col = wk + f * 8 + c2;
            const float2 r0 = *reinterpret_cast<const float2*>(cache + (wv + g) * 128 + col);
            const float2 r1 = *reinterpret_cast<const float2*>(cache + (wv + g + 8) * 128 + col);
            s_reg[f][0] = r0.x;
            s_reg[f][1] = r0.y;
            s_reg[f][2] = r1.x;
            s_reg[f][3] = r1.y;
        }
    } else {
#pragma unroll
        for (int f = 0; f < 8; ++f)
            s_reg[f][0] = s_reg[f][1] = s_reg[f][2] = s_reg[f][3] = 0.0f;
    }

    // For GEMM 1 (Delta = U - W@S^T): 8 warps arranged 4(t) x 2(v), each warp owns 16(t) x 32(v).
    const int wt = (warp >> 1) * 16;
    const int wv2 = (warp & 1) * 32;
    const int m = lane >> 3, lb = lane & 7;

    for (int chunk = run.first_chunk; chunk < end_chunk; ++chunk) {
        const int first = starts[chunk];
        const QK* k_base = qk + size_t(first) * stride + kw + kh_idx * 128;
        FlaChunk& ch = chunks[size_t(chunk) * vh + h];

        // 1) Issue K[chunk] async copy into k_lo/k_hi while snapshotting s_reg -> s_lo/s_hi + H_c.
        ptx::copy_qk_64x128(k_base, stride, k_lo, k_hi, tid);
        ptx::commit();
        if (tid < width)
            suffix[tid] = ch.suffix[tid];
        const float decay = ch.prefix[width - 1];

#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const int c_local = f * 8 + c2;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(s_reg[f][0], s_reg[f][1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(s_reg[f][2], s_reg[f][3]);
            *reinterpret_cast<__nv_bfloat162*>(s_tile + ptx::swz_elem(wv + g, c_local)) = p0;
            *reinterpret_cast<__nv_bfloat162*>(s_tile + ptx::swz_elem(wv + g + 8, c_local)) = p1;
            *reinterpret_cast<__nv_bfloat162*>(ch.h + (v0 + wv + g) * 128 + wk + c_local) = p0;
            *reinterpret_cast<__nv_bfloat162*>(ch.h + (v0 + wv + g + 8) * 128 + wk + c_local) = p1;
        }
        // Wait for W[chunk] while K[chunk] stays in flight during GEMM 1.
        ptx::wait<1>();
        __syncthreads();

        // 2) GEMM 1: acc = W @ S^T ([64, 128] @ [128, 64]).
        float acc[4][4] = {};
        ptx::mma_16x32_nt(acc, w_lo, s_lo, wt, wv2, lane);
        ptx::mma_16x32_nt(acc, w_hi, s_hi, wt, wv2, lane);

        // Compute Delta = U - acc, overwrite ch.u in-place, and stage s*Delta in d_smem.
        const float suf0 = suffix[wt + g], suf1 = suffix[wt + g + 8];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int c_local = wv2 + f * 8 + c2;
            auto* pu0 = reinterpret_cast<__nv_bfloat162*>(ch.u + (wt + g) * 128 + v0 + c_local);
            auto* pu1 = reinterpret_cast<__nv_bfloat162*>(ch.u + (wt + g + 8) * 128 + v0 + c_local);
            const float2 u0 = __bfloat1622float2(*pu0);
            const float2 u1 = __bfloat1622float2(*pu1);
            const float d00 = u0.x - acc[f][0], d01 = u0.y - acc[f][1];
            const float d10 = u1.x - acc[f][2], d11 = u1.y - acc[f][3];
            *pu0 = __floats2bfloat162_rn(d00, d01);
            *pu1 = __floats2bfloat162_rn(d10, d11);
            *reinterpret_cast<__nv_bfloat162*>(d_smem + ptx::swz_elem(wt + g, c_local)) =
                __floats2bfloat162_rn(d00 * suf0, d01 * suf0);
            *reinterpret_cast<__nv_bfloat162*>(d_smem + ptx::swz_elem(wt + g + 8, c_local)) =
                __floats2bfloat162_rn(d10 * suf1, d11 * suf1);
        }
        // Wait for K[chunk] arrival and finish all GEMM 1 reads of w_lo/w_hi before prefetching W[chunk+1].
        ptx::wait<0>();
        __syncthreads();

        // 3) Prefetch W[chunk+1] into w_lo/w_hi to overlap with GEMM 2.
        if (chunk + 1 < end_chunk)
            ptx::copy_bf16_64x128(chunks[size_t(chunk + 1) * vh + h].w, 128, w_lo, w_hi, tid);
        ptx::commit();

        // 4) GEMM 2: s_reg = decay * s_reg + (s*Delta)^T @ K directly in registers!
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            s_reg[f][0] *= decay;
            s_reg[f][1] *= decay;
            s_reg[f][2] *= decay;
            s_reg[f][3] *= decay;
        }
        const int wv_ch = wv >> 3;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned a[4];
            ptx::ldmatrix4_trans(a, d_smem + ptx::swz(16 * kk + (m >> 1) * 8 + lb, wv_ch + (m & 1)));
#pragma unroll
            for (int f = 0; f < 8; f += 2) {
                unsigned b[4];
                ptx::ldmatrix4_trans(b, k_tile + ptx::swz(16 * kk + (m & 1) * 8 + lb, f + (m >> 1)));
                ptx::mma(s_reg[f], a, b[0], b[1]);
                ptx::mma(s_reg[f + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    ptx::wait<0>();
    // Write final FP32 state S from registers back to global cache.
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        const int col = wk + f * 8 + c2;
        *reinterpret_cast<float2*>(cache + (wv + g) * 128 + col) =
            make_float2(s_reg[f][0], s_reg[f][1]);
        *reinterpret_cast<float2*>(cache + (wv + g + 8) * 128 + col) =
            make_float2(s_reg[f][2], s_reg[f][3]);
    }
}

// Stage 3 (parallel across all chunks and value heads, dk=128, dv=128):
// R = lower(D * (Q@K^T)), then fused Y = diag(prefix)*(Q@H_c^T) + R@Delta in registers.
template <class QK>
__global__ void __launch_bounds__(256)
    fla_chunk_o_128(const QK* __restrict__ qk, const float2* __restrict__ gates,
                    const int* __restrict__ starts, const FlaChunk* __restrict__ chunks,
                    __nv_bfloat16* __restrict__ out, int kh, int vh) {
    // 40.5 KB total SMEM (< 48 KB).
    __shared__ __align__(128) __nv_bfloat16 q_lo[width * ptx::bk]; // 8 KB: Q[64][0..63]
    __shared__ __align__(128) __nv_bfloat16 q_hi[width * ptx::bk]; // 8 KB: Q[64][64..127]
    __shared__ __align__(128) unsigned char b_raw[2 * width * ptx::bk * sizeof(__nv_bfloat16)]; // 16 KB
    __shared__ __align__(128) __nv_bfloat16 r_smem[width * ptx::bk]; // 8 KB: R[64][64] BF16
    __shared__ float alpha[width], prefix[width];

    auto* b_lo = reinterpret_cast<__nv_bfloat16*>(b_raw);
    auto* b_hi = b_lo + width * ptx::bk;
    auto* r_fp32 = reinterpret_cast<float(*)[width]>(b_raw); // 64*64*4 = 16 KB (reuses b_raw)

    const int first = starts[blockIdx.x], h = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int kw = kh * 128, stride = 2 * kw;
    const QK* q_base = qk + size_t(first) * stride + (h / (vh / kh)) * 128;
    const QK* k_base = q_base + kw;
    const FlaChunk& ch = chunks[size_t(blockIdx.x) * vh + h];

    if (tid < width) {
        alpha[tid] = gates[size_t(first + tid) * vh + h].x;
        prefix[tid] = ch.prefix[tid];
    }

    // 1) Load Q[64][128] into q_lo+q_hi and K[64][128] into b_lo+b_hi.
    ptx::copy_qk_64x128(q_base, stride, q_lo, q_hi, tid);
    ptx::copy_qk_64x128(k_base, stride, b_lo, b_hi, tid);
    if constexpr (std::is_same_v<QK, __nv_bfloat16>) {
        ptx::commit();
        ptx::wait<0>();
    }
    __syncthreads();

    // 2) Lower-triangular Q @ K^T (10 16x16 tiles across 8 warps).
    float acc0[2][4] = {}, acc1[2][4] = {};
    const int r0 = ptx::tri_row(warp), c0 = ptx::tri_col(warp);
    ptx::mma_16x16_nt(acc0, q_lo, b_lo, r0, c0, lane);
    ptx::mma_16x16_nt(acc0, q_hi, b_hi, r0, c0, lane);
    if (warp < 2) {
        const int r1 = ptx::tri_row(warp + 8), c1 = ptx::tri_col(warp + 8);
        ptx::mma_16x16_nt(acc1, q_lo, b_lo, r1, c1, lane);
        ptx::mma_16x16_nt(acc1, q_hi, b_hi, r1, c1, lane);
    }
    __syncthreads();

    auto store_16x16 = [&](float (&acc)[2][4], int rb, int cb) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            r_fp32[rb + g][cb + f * 8 + c2] = acc[f][0];
            r_fp32[rb + g][cb + f * 8 + c2 + 1] = acc[f][1];
            r_fp32[rb + g + 8][cb + f * 8 + c2] = acc[f][2];
            r_fp32[rb + g + 8][cb + f * 8 + c2 + 1] = acc[f][3];
        }
    };
    store_16x16(acc0, r0, c0);
    if (warp < 2)
        store_16x16(acc1, ptx::tri_row(warp + 8), ptx::tri_col(warp + 8));
    __syncthreads();

    // 3) Apply causal decay D[i,j] (i >= j) and stage R in swizzled BF16 r_smem.
    if (tid < width) {
        const int j = tid;
        float decay = 1.0f;
        for (int i = 0; i < width; ++i) {
            if (i > j)
                decay *= alpha[i];
            r_smem[ptx::swz_elem(i, j)] =
                i >= j ? __float2bfloat16_rn(decay * r_fp32[i][j]) : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    // 4) Fused Y = diag(prefix) * (Q @ H_c^T) + R @ Delta in two 64-col halves of dv=128.
    const int wrow = (warp >> 1) * 16;
    const int wcol = (warp & 1) * 32;
    const float pr0 = prefix[wrow + g], pr1 = prefix[wrow + g + 8];

#pragma unroll
    for (int vh_off = 0; vh_off < 128; vh_off += 64) {
        ptx::copy_bf16_64x128(ch.h + vh_off * 128, 128, b_lo, b_hi, tid);
        ptx::commit();
        ptx::wait<0>();
        __syncthreads();

        float y[4][4] = {};
        ptx::mma_16x32_nt(y, q_lo, b_lo, wrow, wcol, lane);
        ptx::mma_16x32_nt(y, q_hi, b_hi, wrow, wcol, lane);
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            y[f][0] *= pr0;
            y[f][1] *= pr0;
            y[f][2] *= pr1;
            y[f][3] *= pr1;
        }
        __syncthreads();

        ptx::copy_bf16_64x64(ch.u + vh_off, 128, b_lo, tid);
        ptx::commit();
        ptx::wait<0>();
        __syncthreads();

        ptx::mma_16x32_nn(y, r_smem, b_lo, wrow, wcol, lane);
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int col = vh_off + wcol + f * 8 + c2;
            *reinterpret_cast<__nv_bfloat162*>(
                out + (size_t(first + wrow + g) * vh + h) * 128 + col) =
                __floats2bfloat162_rn(y[f][0], y[f][1]);
            *reinterpret_cast<__nv_bfloat162*>(
                out + (size_t(first + wrow + g + 8) * vh + h) * 128 + col) =
                __floats2bfloat162_rn(y[f][2], y[f][3]);
        }
        __syncthreads();
    }
}

// --- Generic fallback (arbitrary dk, dv divisible by 16) ---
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

__global__ void apply(const float* qk, const __nv_bfloat16* values, float* state,
                      __nv_bfloat16* out, const Run* runs, const int* starts,
                      const Factors* factors, int kh, int vh, int dk, int dv) {
    extern __shared__ __align__(32) float memory[];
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

constexpr int fla_prepare_smem =
    2 * width * ptx::bk * int(sizeof(__nv_bfloat16)) + 2 * width * (width + 4) * int(sizeof(float));

inline void configure(int dk, int dv) {
    if (use_fla_128(dk, dv)) {
        cudaFuncSetAttribute(fla_prepare_wu_128<__nv_bfloat16>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, fla_prepare_smem);
        cudaFuncSetAttribute(fla_prepare_wu_128<float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, fla_prepare_smem);
        cudaFuncSetAttribute(fla_chunk_h_128<__nv_bfloat16>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, fla_chunk_h_smem);
        cudaFuncSetAttribute(fla_chunk_h_128<float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, fla_chunk_h_smem);
    }
}

template <class QK>
inline void forward_fla_128(const Plan& plan, const Run* runs, const int* starts, void* workspace,
                            const QK* qk, const __nv_bfloat16* values, const float2* gates,
                            float* state, __nv_bfloat16* out, int kh, int vh,
                            cudaStream_t stream = 0) {
    auto* chunks = static_cast<FlaChunk*>(workspace);
    fla_prepare_wu_128<QK><<<dim3(plan.starts.size(), vh), 256, fla_prepare_smem, stream>>>(
        qk, values, gates, starts, chunks, kh, vh);
    fla_chunk_h_128<QK><<<dim3(2, vh, plan.runs.size()), 256, fla_chunk_h_smem, stream>>>(
        qk, state, runs, starts, chunks, kh, vh);
    fla_chunk_o_128<QK><<<dim3(plan.starts.size(), vh), 256, 0, stream>>>(qk, gates, starts, chunks,
                                                                          out, kh, vh);
}

inline void forward(const Plan& plan, const Run* runs, const int* starts, void* workspace,
                    const __nv_bfloat16* qk, const __nv_bfloat16* values, const float2* gates,
                    float* state, __nv_bfloat16* out, int kh, int vh, int dk, int dv,
                    cudaStream_t stream = 0) {
    (void)dk;
    (void)dv;
    forward_fla_128<__nv_bfloat16>(plan, runs, starts, workspace, qk, values, gates, state, out, kh,
                                   vh, stream);
}

inline void forward(const Plan& plan, const Run* runs, const int* starts, void* workspace,
                    const float* qk, const __nv_bfloat16* values, const float2* gates, float* state,
                    __nv_bfloat16* out, int kh, int vh, int dk, int dv, cudaStream_t stream = 0) {
    if (use_fla_128(dk, dv)) {
        forward_fla_128<float>(plan, runs, starts, workspace, qk, values, gates, state, out, kh, vh,
                               stream);
        return;
    }
    auto* factors = static_cast<Factors*>(workspace);
    prepare<<<dim3(plan.starts.size(), vh), 256, 0, stream>>>(qk, gates, starts, factors, kh, vh,
                                                              dk);
    apply<<<dim3(dv / 16, vh, plan.runs.size()), 128, 16 * dk * sizeof(float), stream>>>(
        qk, values, state, out, runs, starts, factors, kh, vh, dk, dv);
}
} // namespace delta_chunk
