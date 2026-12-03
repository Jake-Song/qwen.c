#pragma once
#include <climits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "engine.hpp"

namespace kernels {
using B = __nv_bfloat16;
__device__ inline float f(B x) {
    return __bfloat162float(x);
}
__device__ inline B bf(float x) {
    return __float2bfloat16_rn(x);
}
__device__ inline float rounded(float x) {
    return f(bf(x));
}
__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ inline float silu(float x) {
    return x * sigmoid(x);
}
__device__ inline float warp_sum(float x) {
    for (int s = 16; s; s /= 2)
        x += __shfl_xor_sync(0xffffffff, x, s);

    return x;
}
__device__ inline float block_sum(float x) {
    __shared__ float sums[32];
    x = warp_sum(x);

    if ((threadIdx.x & 31) == 0)
        sums[threadIdx.x / 32] = x;

    __syncthreads();

    if (threadIdx.x < 32) {
        x = warp_sum(threadIdx.x < blockDim.x / 32 ? sums[threadIdx.x] : 0.0f);

        if (!threadIdx.x)
            sums[0] = x;
    }

    __syncthreads();
    return sums[0];
}

__global__ void embed(const Row* rows, const B* table, B* x, int hidden) {
    int row = blockIdx.x;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        x[size_t(row) * hidden + i] = table[size_t(rows[row].token) * hidden + i];
}

__global__ void norm(const B* x, const float* w, B* out, int width, float eps,
                     const Sample* select = nullptr) {
    size_t src = size_t(select ? select[blockIdx.x].row : int(blockIdx.x)) * width;
    float sum = 0;

    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float a = f(x[src + i]);
        sum += a * a;
    }

    float scale = rsqrtf(block_sum(sum) / width + eps);

    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[size_t(blockIdx.x) * width + i] = bf(f(x[src + i]) * scale * (1.0f + w[i]));
}

__global__ void residual(B* x, const B* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        x[i] = bf(f(x[i]) + f(y[i]));
}

__global__ void prepare_attention(const B* proj, const Row* rows, const int* pages, const float* qw,
                                  const float* kw, B* q, B* cache, int heads, int kvh, int d,
                                  int rotary, float theta, float eps, int page_stride) {
    __shared__ float values[256];
    int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    int qwidth = heads * d, kvwidth = kvh * d, pitch = 2 * (qwidth + kvwidth);
    bool key = h >= heads;
    const B* base = proj + size_t(row) * pitch;
    int off = key ? 2 * qwidth + (h - heads) * d : 2 * h * d;
    float val = i < d ? f(base[off + i]) : 0;
    float scale = rsqrtf(block_sum(val * val) / d + eps);

    if (i < d)
        values[i] = rounded(val * scale * (1 + (key ? kw : qw)[i]));

    __syncthreads();

    if (i >= d)
        return;

    Row r = rows[row];
    val = values[i];

    if (i < rotary) {
        int half = rotary / 2, j = i % half;
        float angle = r.pos * powf(theta, -2.0f * j / rotary);
        float s, c;
        sincosf(angle, &s, &c);
        float rot = i < half ? -values[j + half] : values[j];
        val = rounded(val * rounded(c)) + rounded(rot * rounded(s));
    }

    if (!key) {
        q[size_t(row) * qwidth + h * d + i] = bf(val);
        return;
    }

    int page = pages[r.slot * page_stride + r.pos / page_size];
    B* dst =
        cache + (size_t(page) * page_size + r.pos % page_size) * 2 * kvwidth + (h - heads) * d + i;
    *dst = bf(val);
    dst[kvwidth] = base[off + kvwidth + i];
}

__device__ inline unsigned shared_address(const void* p) {
    return unsigned(__cvta_generic_to_shared(p));
}
// Copy 16 bytes to shared memory without waiting; fill zeros instead when `valid` is false.
__device__ inline void copy_async(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_address(dst)),
                 "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}
__device__ inline void commit_async() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
// Wait until at most `Pending` of the most recent groups of copies are still in flight.
template <int Pending>
__device__ inline void wait_async() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
}
// Four 8x8 BF16 matrices; lane l gives the address of row l % 8 of matrix l / 8.
__device__ inline void load_matrices(unsigned* a, const B* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(shared_address(p))
                 : "memory");
}
__device__ inline void load_matrices_transposed(unsigned* a, const B* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(shared_address(p))
                 : "memory");
}
// c += a b for one m16n8k16 tile: BF16 inputs, FP32 accumulation.
__device__ inline void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Transpose an 8x8 BF16 matrix held one pair per lane: lane l holds row l / 4, columns
// 2 (l % 4) and 2 (l % 4) + 1, before and after.
__device__ inline unsigned transpose8x8(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}
__device__ inline unsigned pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}
__device__ inline float2 unpack_bf16(unsigned w) {
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w));
}

// Full attention on tensor cores. A block serves one query tile, one KV head and a range of
// 32-key stages. A query tile is one row, or up to 8 consecutive rows of one sequence (a prefill
// chunk); single-row and multi-row tiles are launched as separate kernels, since a multi-row
// tile needs more registers than two blocks per SM allow. Blocks run split-major, and the engine
// orders tiles longest first, so the shortest blocks finish the launch.
//
// The products are taken transposed, S^T = K Q^T and O^T += V^T P^T, so the 8 columns of each
// m16n8k16 product are the query heads of the group (padded with zero queries) and a single
// token fills every product. While a stage is used, the next ones are copied in with cp.async
// (one ahead for single rows, which run two blocks per SM, and three ahead for multi-row tiles).
//
// With one token, warp w scores the 16 keys w % 2 of each stage and accumulates a quarter of
// the head dimensions; the four warps of a key half compute the same scores, and the two halves
// are merged at the end. With several tokens, warp w serves token w over the whole stage.
// Weights are rounded to BF16 for the PV product, and the softmax sum adds the rounded weights.
// Maxima are kept in log2 units. With several splits per row, each block stores its unnormalized
// output and (maximum, sum) for merge_attention.
struct QueryTile {
    int first, count;
};
constexpr int attention_stage = 32, attention_warps = 8, attention_max_group = 8,
              attention_max_tokens = attention_warps;

// Stage buffers of K and V rows, each padded by 8 values so ldmatrix rows fall in distinct banks.
// The same memory holds the per-warp outputs for the final merge.
template <bool Single>
constexpr int attention_stages = Single ? 2 : 4;
template <int D, bool Single>
__host__ __device__ constexpr int attention_smem_bytes() {
    return attention_stages<Single> * 2 * attention_stage * (D + 8) * int(sizeof(B));
}

template <int D, bool Single>
__device__ inline void attention_tile(unsigned char* smem, const B* q, const Row* rows,
                                      QueryTile tile, const int* pages, const B* cache, int kv,
                                      int kvh, int group, int page_stride, int first, int end) {
    constexpr int T = attention_stage, stride = D + 8, C = D / 8, steps = D / 16, pitch = D + 4;
    constexpr int stages = attention_stages<Single>,
                  outputs = attention_max_tokens * attention_max_group * pitch;
    constexpr int quarters = steps < 4 ? steps : 4, per = steps / quarters;
    // 16-key tiles scored and 16-dimension tiles accumulated by one warp per stage.
    constexpr int key_tiles = Single ? 1 : T / 16, dim_tiles = Single ? per : steps;
    B* buffers = reinterpret_cast<B*>(smem);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r = lane / 4, c = lane % 4;
    const int heads = kvh * group, kvwidth = kvh * D;
    const int token = Single ? 0 : warp, half = Single ? warp % 2 : 0,
              quarter = Single ? warp / 2 : 0, dim0 = quarter * per * 16;
    const bool scores = token < tile.count, accumulates = scores && quarter < quarters;
    const int row = tile.first + min(token, tile.count - 1), pos = rows[row].pos;
    const int slot = rows[tile.first].slot, last = rows[tile.first + tile.count - 1].pos;
    const float scale = rsqrtf(float(D)) * 1.44269504f;

    // B fragments of Q^T: head r of the group, dimensions 16k + 2c, +1 and 16k + 2c + 8, +9.
    unsigned query[steps][2];
    const bool head = scores && r < group;
    const B* own = q + (size_t(row) * heads + kv * group + min(r, group - 1)) * D + 2 * c;

#pragma unroll
    for (int k = 0; k < steps; ++k) {
        query[k][0] = head ? *reinterpret_cast<const unsigned*>(own + 16 * k) : 0u;
        query[k][1] = head ? *reinterpret_cast<const unsigned*>(own + 16 * k + 8) : 0u;
    }

    // Copy stage `index` into buffer `b`. Positions past the tile are zero-filled and never look
    // up the page table.
    auto issue = [&](int index, int b) {
        B* dst = buffers + b * 2 * T * stride;

#pragma unroll
        for (int j = 0; j < 2 * T * C / (32 * attention_warps); ++j) {
            const int i = threadIdx.x + j * 32 * attention_warps;
            const int value = i / (T * C), key = i / C % T, chunk = i % C, at = index * T + key;
            const B* src = cache;

            if (at <= last)
                src += (size_t(pages[slot * page_stride + at / page_size]) * page_size +
                        at % page_size) * 2 * kvwidth + value * kvwidth + kv * D + chunk * 8;

            copy_async(dst + (value * T + key) * stride + chunk * 8, src, at <= last);
        }

        commit_async();
    };

    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, total[2] = {0, 0}, acc[dim_tiles][4] = {};

#pragma unroll
    for (int j = 0; j < stages - 1; ++j)
        if (first + j < end)
            issue(first + j, j);
        else
            commit_async();

    for (int index = first; index < end; ++index) {
        // After the barrier, every warp is done with the buffer used in the previous iteration.
        wait_async<stages - 2>();
        __syncthreads();
        const int ahead = index + stages - 1;

        if (ahead < end)
            issue(ahead, (ahead - first) % stages);
        else
            commit_async();

        const B* keys = buffers + (index - first) % stages * 2 * T * stride;
        const B* values = keys + T * stride;

        if (scores) {
            // A fragments of K: lane l addresses key l % 8 + 8 (l / 8 % 2), dimensions 8 (l / 16).
            const B* kp =
                keys + (half * 16 + lane % 8 + 8 * (lane / 8 % 2)) * stride + 8 * (lane / 16);
            float s[key_tiles][4] = {};

#pragma unroll
            for (int k = 0; k < steps; ++k)
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
                    unsigned a[4];
                    load_matrices(a, kp + t * 16 * stride + 16 * k);
                    mma(s[t], a, query[k][0], query[k][1]);
                }

            // s[t][i] scores key 16t + r + 8 (i / 2) of this warp's keys for head 2c + i % 2.
            float top[2] = {peak[0], peak[1]};
            const int base = index * T + half * 16 + r;

#pragma unroll
            for (int t = 0; t < key_tiles; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[t][i] = base + 16 * t + 8 * (i / 2) <= pos ? s[t][i] * scale : -CUDART_INF_F;
                    top[i % 2] = fmaxf(top[i % 2], s[t][i]);
                }

            float shift[2];

#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int m = 4; m < 32; m *= 2)
                    top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffff, top[h], m));

                // While every key so far is masked, weights and the shrink factor are zero.
                shift[h] = top[h] == -CUDART_INF_F ? 0.0f : top[h];
                const float shrink = exp2f(peak[h] - shift[h]);
                peak[h] = top[h];
                total[h] *= shrink;

#pragma unroll
                for (int t = 0; t < dim_tiles; ++t) {
                    acc[t][h] *= shrink;
                    acc[t][h + 2] *= shrink;
                }
            }

            unsigned weights[key_tiles][2];

#pragma unroll
            for (int t = 0; t < key_tiles; ++t) {
                weights[t][0] = pack_bf16(exp2f(s[t][0] - shift[0]), exp2f(s[t][1] - shift[1]));
                weights[t][1] = pack_bf16(exp2f(s[t][2] - shift[0]), exp2f(s[t][3] - shift[1]));
                const float2 lo = unpack_bf16(weights[t][0]), hi = unpack_bf16(weights[t][1]);
                total[0] += lo.x + hi.x;
                total[1] += lo.y + hi.y;
            }

            if (accumulates) {
                // A fragments of V^T: lane l addresses key l % 8 + 8 (l / 16), dimensions
                // 8 (l / 8 % 2). B fragments of P^T are the transposed 8x8 weight blocks.
                const B* vp = values + (half * 16 + lane % 8 + 8 * (lane / 16)) * stride +
                              8 * (lane / 8 % 2) + dim0;

#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
                    const unsigned b0 = transpose8x8(weights[t][0]),
                                   b1 = transpose8x8(weights[t][1]);

#pragma unroll
                    for (int m = 0; m < dim_tiles; ++m) {
                        unsigned a[4];
                        load_matrices_transposed(a, vp + t * 16 * stride + 16 * m);
                        mma(acc[m], a, b0, b1);
                    }
                }
            }
        }
    }

    // Once every warp is past its last read, the stage buffers hold one output per (part, head):
    // part is the key half with one token, else the token. Copies issued past `end` were empty.
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 4; m < 32; m *= 2)
            total[h] += __shfl_xor_sync(0xffffffff, total[h], m);

    if (!accumulates)
        return;

    const int part = Single ? half : token;
    float* merged = reinterpret_cast<float*>(smem) + part * attention_max_group * pitch;

#pragma unroll
    for (int m = 0; m < dim_tiles; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            merged[(2 * c + i % 2) * pitch + dim0 + 16 * m + r + 8 * (i / 2)] = acc[m][i];

    if (quarter == 0 && r == 0) {
        float2* states = reinterpret_cast<float2*>(reinterpret_cast<float*>(smem) + outputs);
        states[part * attention_max_group + 2 * c] = make_float2(peak[0], total[0]);
        states[part * attention_max_group + 2 * c + 1] = make_float2(peak[1], total[1]);
    }
}

// Grid: (split, KV head, tile).
template <int D, bool Single>
__global__ void __launch_bounds__(32 * attention_warps, Single ? 2 : 1)
    attention(const B* q, const B* proj, const Row* rows, const QueryTile* tiles, const int* pages,
              const B* cache, B* out, float* partial, float2* stats, int kvh, int group,
              int page_stride, int span) {
    constexpr int pitch = D + 4, outputs = attention_max_tokens * attention_max_group * pitch;
    static_assert(D % 32 == 0, "head_dim must be a multiple of 32");
    static_assert(outputs * 4 + attention_max_tokens * attention_max_group * 8 <=
                      attention_smem_bytes<D, Single>(),
                  "merge buffers must fit in the stage buffers");
    extern __shared__ __align__(16) unsigned char smem[];
    const QueryTile tile = tiles[blockIdx.z];
    const int kv = blockIdx.y, heads = kvh * group;
    const int last = rows[tile.first + tile.count - 1].pos;
    const int first = blockIdx.x * span, end = min(first + span, last / attention_stage + 1);

    if (first >= end)
        return;

    attention_tile<D, Single>(smem, q, rows, tile, pages, cache, kv, kvh, group, page_stride,
                              first, end);
    __syncthreads();
    const float* merged = reinterpret_cast<const float*>(smem);
    const float2* states = reinterpret_cast<const float2*>(merged + outputs);
    const int parts = Single ? 2 : 1;

    // Thread i takes dimension i % D, so stores are coalesced.
    for (int i = threadIdx.x; i < tile.count * group * D; i += blockDim.x) {
        const int d = i % D, h = i / D % group, t = i / (D * group), row = tile.first + t;
        const int part = Single ? 0 : t;
        float top = -CUDART_INF_F, sum = 0, value = 0;

        for (int j = 0; j < parts; ++j)
            top = fmaxf(top, states[(part + j) * attention_max_group + h].x);

        // A token of a split tile can have no keys in this range; merge_attention skips it.
        if (top != -CUDART_INF_F)
            for (int j = 0; j < parts; ++j) {
                const float2 st = states[(part + j) * attention_max_group + h];
                const float a = exp2f(st.x - top);
                sum += a * st.y;
                value += a * merged[((part + j) * attention_max_group + h) * pitch + d];
            }

        const int g = kv * group + h;

        if (gridDim.x == 1) {
            const float gate = f(proj[size_t(row) * 2 * (heads + kvh) * D + (2 * g + 1) * D + d]);
            out[(size_t(row) * heads + g) * D + d] =
                bf(rounded(value / sum) * rounded(sigmoid(gate)));
        } else {
            const size_t s = ((size_t(row) * kvh + kv) * gridDim.x + blockIdx.x) * group + h;
            partial[s * D + d] = value;

            if (!d)
                stats[s] = make_float2(top, sum);
        }
    }
}

// Combine the splits of one query head and apply its output gate. Thread i owns dimension i.
__global__ void merge_attention(const float* partial, const float2* stats, const B* proj,
                                const Row* rows, B* out, int kvh, int group, int splits,
                                int span) {
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x, d = blockDim.x;
    const int heads = kvh * group, used = (rows[row].pos / attention_stage + span) / span;
    const size_t first = (size_t(row) * kvh + h / group) * splits * group + h % group;
    float peak = -CUDART_INF_F, total = 0, sum = 0;

    for (int s = 0; s < used; ++s)
        peak = fmaxf(peak, stats[first + s * group].x);

    for (int s = 0; s < used; ++s) {
        float2 st = stats[first + s * group];
        float a = exp2f(st.x - peak);
        total += a * st.y;
        sum += a * partial[(first + s * group) * d + i];
    }

    float gate = f(proj[size_t(row) * 2 * (heads + kvh) * d + (2 * h + 1) * d + i]);
    out[(size_t(row) * heads + h) * d + i] = bf(rounded(sum / total) * rounded(sigmoid(gate)));
}

// Apply the output gate to FlashAttention's BF16 outputs, rounding as merge_attention does.
__global__ void gate_attention(B* out, const B* proj, int heads, int kvh) {
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x, d = blockDim.x;
    const float gate = f(proj[size_t(row) * 2 * (heads + kvh) * d + (2 * h + 1) * d + i]);
    B& value = out[(size_t(row) * heads + h) * d + i];
    value = bf(f(value) * rounded(sigmoid(gate)));
}

template <bool verify = false>
__global__ void convolution(const B* proj, const B* weights, B* history, B* values,
                            const Segment* segments, int channels, int pitch, int kernel,
                            B* journal = nullptr) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= channels)
        return;

    Segment s = segments[blockIdx.y];
    size_t start = size_t(s.slot) * (kernel - 1) * channels + c;
    float window[8];

    for (int k = 0; k < kernel - 1; ++k)
        window[k] = s.position ? f(history[start + k * channels]) : 0;

    for (int t = s.first; t < s.first + s.length; ++t) {
        window[kernel - 1] = f(proj[size_t(t) * pitch + c]);
        float dot = 0;

        for (int k = 0; k < kernel; ++k)
            dot += window[k] * f(weights[c * kernel + k]);

        values[size_t(t) * channels + c] = bf(silu(rounded(dot)));

        for (int k = 0; k < kernel - 1; ++k)
            window[k] = window[k + 1];
        if constexpr (verify) {
            if (s.draft >= 0) {
                if (t == s.first) {
                    for (int k = 0; k < kernel - 1; ++k)
                        history[start + k * channels] = bf(window[k]);
                } else {
                    journal[size_t(s.draft + t - s.first - 1) * channels + c] =
                        proj[size_t(t) * pitch + c];
                }
            }
        }
    }

    if constexpr (verify) {
        if (s.draft >= 0)
            return;
    }
    for (int k = 0; k < kernel - 1; ++k)
        history[start + k * channels] = bf(window[k]);
}

__global__ void delta_inputs(const B* values, const B* proj, const float* alog, const float* bias,
                             float* qk, float2* gates, int kh, int vh, int dk, int vw, int channels,
                             int pitch) {
    int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x, kw = kh * dk;
    const B* v = values + size_t(r) * channels + h * dk;
    float q = i < dk ? f(v[i]) : 0, k = i < dk ? f(v[kw + i]) : 0;
    float qs = rsqrtf(block_sum(q * q) + 1e-6f) * rsqrtf(float(dk));
    __syncthreads();
    float ks = rsqrtf(block_sum(k * k) + 1e-6f);

    if (i < dk) {
        float* dest = qk + size_t(r) * 2 * kw + h * dk;
        dest[i] = q * qs;
        dest[kw + i] = k * ks;
    }

    for (int vhead = h + kh * i; vhead < vh; vhead += kh * blockDim.x) {
        const B* b = proj + size_t(r) * pitch + channels + vw;
        float a = f(b[vh + vhead]) + bias[vhead];
        float softplus = fmaxf(a, 0) + log1pf(expf(-fabsf(a)));
        gates[size_t(r) * vh + vhead] =
            make_float2(expf(-expf(alog[vhead]) * softplus), rounded(sigmoid(f(b[vhead]))));
    }
}

// Keep one value column of S in a warp's registers through a prompt chunk.
// State storage is transposed so consecutive lanes access consecutive keys.
template <int words, bool verify = false>
__global__ void delta_scan(const float* qk, const B* values, const float2* gates, float* state,
                           B* out, const Segment* segments, int kh, int vh, int dk, int dv,
                           int channels, float* journal = nullptr) {
    int lane = threadIdx.x % 32, v = blockIdx.x * 4 + threadIdx.x / 32, h = blockIdx.y;

    if (v >= dv)
        return;

    Segment s = segments[blockIdx.z];
    float* column = state + ((size_t(s.slot) * vh + h) * dv + v) * dk;
    float memory[words];

#pragma unroll
    for (int j = 0; j < words; ++j) {
        int i = lane + 32 * j;
        memory[j] = s.position && i < dk ? column[i] : 0;
    }

    for (int t = s.first; t < s.first + s.length; ++t) {
        int kw = kh * dk;
        const float* q = qk + size_t(t) * 2 * kw + (h / (vh / kh)) * dk;
        float2 gate = gates[size_t(t) * vh + h];
        float keys[words], predicted = 0;

#pragma unroll
        for (int j = 0; j < words; ++j) {
            int i = lane + 32 * j;
            keys[j] = i < dk ? q[kw + i] : 0;
            memory[j] *= gate.x;
            predicted += memory[j] * keys[j];
        }

        float value = f(values[size_t(t) * channels + 2 * kw + h * dv + v]);
        float change = (value - warp_sum(predicted)) * gate.y;
        float y = 0;

#pragma unroll
        for (int j = 0; j < words; ++j) {
            int i = lane + 32 * j;
            memory[j] += change * keys[j];

            if (i < dk)
                y += memory[j] * q[i];
        }

        y = warp_sum(y);

        if (!lane)
            out[(size_t(t) * vh + h) * dv + v] = bf(y);
        if constexpr (verify) {
            if (s.draft >= 0 && t == s.first) {
                // The first input has already been emitted. Only it is unconditionally committed.
                for (int j = 0; j < words; ++j)
                    if (lane + 32 * j < dk)
                        column[lane + 32 * j] = memory[j];
            } else if (s.draft >= 0) {
                float* log = journal + size_t(s.draft + t - s.first - 1) * (kw + vh * dv + vh);
                if (!lane)
                    log[kw + h * dv + v] = change;
                if (!v) {
                    if (!lane)
                        log[kw + vh * dv + h] = gate.x;
                    if (h % (vh / kh) == 0)
                        for (int j = 0; j < words; ++j)
                            if (lane + 32 * j < dk)
                                log[(h / (vh / kh)) * dk + lane + 32 * j] = keys[j];
                }
            }
        }
    }

    if constexpr (verify) {
        if (s.draft >= 0)
            return;
    }

#pragma unroll
    for (int j = 0; j < words; ++j)
        if (lane + 32 * j < dk)
            column[lane + 32 * j] = memory[j];
}

__global__ void gated_norm(B* values, const B* proj, const float* weight, int vh, int dv, int pitch,
                           int channels, float eps) {
    int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    B* v = values + (size_t(r) * vh + h) * dv;
    float x = i < dv ? f(v[i]) : 0;
    float scale = rsqrtf(block_sum(x * x) / dv + eps);

    if (i < dv) {
        float z = f(proj[size_t(r) * pitch + channels + h * dv + i]);
        v[i] = bf(rounded(x * scale) * weight[i] * silu(z));
    }
}

// Sort the router scores within each token and count assignments on-device.
__global__ void route(const B* proj, int pitch, int experts, int top, int* counts, int* expert,
                      int* within, B* weight) {
    __shared__ float score[256];
    __shared__ int ids[256];
    int row = blockIdx.x, i = threadIdx.x;
    score[i] = i < experts ? f(proj[size_t(row) * pitch + i]) : -CUDART_INF_F;
    ids[i] = i;
    __syncthreads();

    for (int width = 2; width <= 256; width *= 2) {
        for (int step = width / 2; step; step /= 2) {
            int j = i ^ step;

            if (j > i) {
                bool better = score[i] > score[j] || (score[i] == score[j] && ids[i] < ids[j]);

                if (better == bool(i & width)) {
                    float val = score[i];
                    score[i] = score[j];
                    score[j] = val;
                    int id = ids[i];
                    ids[i] = ids[j];
                    ids[j] = id;
                }
            }

            __syncthreads();
        }
    }

    if (i < top) {
        float sum = 0;

        for (int j = 0; j < top; ++j)
            sum += expf(score[j] - score[0]);

        int n = row * top + i, id = ids[i];
        weight[n] = bf(expf(score[i] - score[0]) / sum);
        expert[n] = id;
        within[n] = atomicAdd(counts + id, 1);
    }
}

constexpr int moe_tile_rows = 16;

__global__ void tile_offsets(const int* counts, int* offsets, int experts) {
    int total = 0;

    for (int e = 0; e < experts; ++e) {
        offsets[e] = total;
        total += (counts[e] + moe_tile_rows - 1) / moe_tile_rows;
    }

    offsets[experts] = total;
}
__global__ void permute(const B* x, B* packed, const int* ids, int* within, const int* offsets,
                        int top, int hidden) {
    int n = blockIdx.x;
    __shared__ int dst;

    if (!threadIdx.x) {
        dst = offsets[ids[n]] * moe_tile_rows + within[n];
        within[n] = dst;
    }

    __syncthreads();

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        packed[size_t(dst) * hidden + i] = x[size_t(n / top) * hidden + i];
}

// Build both sets of cuBLAS batch pointers without reading route counts on the host.
__global__ void expert_pointers(void** table, int tiles, const int* offsets, int experts, B* packed,
                                B* gateup, B* activated, const B* w1, const B* w2, int hidden,
                                int mid) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tiles)
        return;

    int lo = 0, hi = experts;

    while (lo < hi) {
        int m = (lo + hi) / 2;

        if (offsets[m + 1] <= t)
            lo = m + 1;
        else
            hi = m;
    }

    int e = lo == experts ? 0 : lo;
    size_t row = size_t(t) * moe_tile_rows;
    table[t] = const_cast<B*>(w1) + size_t(e) * 2 * mid * hidden;
    table[tiles + t] = packed + row * hidden;
    table[2 * tiles + t] = gateup + row * 2 * mid;
    table[3 * tiles + t] = const_cast<B*>(w2) + size_t(e) * hidden * mid;
    table[4 * tiles + t] = activated + row * mid;
    table[5 * tiles + t] = packed + row * hidden;
}
__global__ void swiglu(const B* in, B* out, int rows, int mid, int stride, int offset) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    if (ix >= rows * mid)
        return;

    const B* p = in + size_t(ix / mid) * stride + offset + ix % mid;
    out[ix] = bf(rounded(silu(f(p[0]))) * f(p[mid]));
}
__global__ void combine(B* x, const B* packed, const int* order, const B* weights, const B* shared,
                        const B* proj, int pitch, int scalar, int top, int hidden, int n) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    if (ix >= n)
        return;

    int row = ix / hidden, col = ix % hidden;
    float routed = 0;

    for (int j = 0; j < top; ++j) {
        int a = row * top + j;
        routed += rounded(f(weights[a]) * f(packed[size_t(order[a]) * hidden + col]));
    }

    float gate = rounded(sigmoid(f(proj[size_t(row) * pitch + scalar])));
    float mlp = rounded(rounded(routed) + rounded(gate * f(shared[ix])));
    x[ix] = bf(f(x[ix]) + mlp);
}

struct Winner {
    float score;
    int id;
};
__device__ inline Winner best(Winner a, Winner b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}
__device__ inline Winner block_best(Winner x) {
    __shared__ Winner winners[256];
    int i = threadIdx.x;
    winners[i] = x;
    __syncthreads();

    for (int step = 128; step; step /= 2) {
        if (i < step)
            winners[i] = best(winners[i], winners[i + step]);

        __syncthreads();
    }

    return winners[0];
}
__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
constexpr int sample_tile = 1024;
__global__ void sample_tiles(const B* logits, const Sample* samples, Winner* out, int vocab) {
    int r = blockIdx.y;
    Winner win = {-CUDART_INF_F, INT_MAX};
    Sample s = samples[r];

    for (int j = threadIdx.x; j < sample_tile; j += blockDim.x) {
        int id = blockIdx.x * sample_tile + j;

        if (id >= vocab)
            break;

        float score = f(logits[size_t(r) * vocab + id]);

        if (s.temperature > 0) {
            double u = (double(mix64(s.seed + id) >> 12) + 0.5) * 0x1.0p-52;
            score -= s.temperature * logf(float(-log(u)));
        }

        win = best(win, {score, id});
    }

    win = block_best(win);

    if (!threadIdx.x)
        out[size_t(r) * gridDim.x + blockIdx.x] = win;
}
__global__ void sample_final(const Winner* tiles, int* ids, int count) {
    Winner w = {-CUDART_INF_F, INT_MAX};

    for (int i = threadIdx.x; i < count; i += blockDim.x)
        w = best(w, tiles[size_t(blockIdx.x) * count + i]);

    w = block_best(w);

    if (!threadIdx.x)
        ids[blockIdx.x] = w.id;
}
} // namespace kernels
