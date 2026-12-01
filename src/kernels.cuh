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

// Each warp visits a disjoint sequence of keys. Merge its online softmax
// with the other warps using the local maxima and normalization constants.
__global__ void attention(const B* q, const B* proj, const Row* rows, const int* pages,
                          const B* cache, B* out, int heads, int kvh, int d, int page_stride) {
    constexpr int warps = 8;
    __shared__ float partial[warps][258];
    int row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int kvwidth = kvh * d, qwidth = heads * d;
    Row r = rows[row];
    float query[8] = {}, accum[8] = {}, peak = -CUDART_INF_F, sum = 0;

    for (int i = lane; i < d; i += 32)
        query[i / 32] = f(q[size_t(row) * qwidth + h * d + i]);

    for (int pos = warp; pos <= r.pos; pos += warps) {
        int page = pages[r.slot * page_stride + pos / page_size];
        const B* key = cache + (size_t(page) * page_size + pos % page_size) * 2 * kvwidth +
                       h / (heads / kvh) * d;
        float dot = 0;

        for (int i = lane; i < d; i += 32)
            dot += query[i / 32] * f(key[i]);

        dot = warp_sum(dot) * rsqrtf(float(d));
        float next = fmaxf(peak, dot);
        float old = expf(peak - next), weight = expf(dot - next);

        for (int i = lane; i < d; i += 32)
            accum[i / 32] = old * accum[i / 32] + weight * f(key[kvwidth + i]);

        sum = old * sum + weight;
        peak = next;
    }

    for (int i = lane; i < d; i += 32)
        partial[warp][i] = accum[i / 32];

    if (!lane) {
        partial[warp][256] = peak;
        partial[warp][257] = sum;
    }

    __syncthreads();
    int i = threadIdx.x;

    if (i >= d)
        return;

    float maximum = partial[0][256], total = 0, weighted = 0;

    for (int w = 1; w < warps; ++w)
        maximum = fmaxf(maximum, partial[w][256]);

    for (int w = 0; w < warps; ++w) {
        float a = expf(partial[w][256] - maximum);
        weighted += a * partial[w][i];
        total += a * partial[w][257];
    }

    float gate = f(proj[size_t(row) * 2 * (qwidth + kvwidth) + (2 * h + 1) * d + i]);
    out[size_t(row) * qwidth + h * d + i] = bf(rounded(weighted / total) * rounded(sigmoid(gate)));
}

__global__ void convolution(const B* proj, const B* weights, B* history, B* values,
                            const Segment* segments, int channels, int pitch, int kernel) {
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
template <int words>
__global__ void delta_scan(const float* qk, const B* values, const float2* gates, float* state,
                           B* out, const Segment* segments, int kh, int vh, int dk, int dv,
                           int channels) {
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

template <int tile_rows>
__global__ void tile_offsets(const int* counts, int* offsets, int experts) {
    int total = 0;

    for (int e = 0; e < experts; ++e) {
        offsets[e] = total;
        total += (counts[e] + tile_rows - 1) / tile_rows;
    }

    offsets[experts] = total;
}
template <int tile_rows>
__global__ void permute(const B* x, B* packed, const int* ids, int* within, const int* offsets,
                        int top, int hidden) {
    int n = blockIdx.x;
    __shared__ int dst;

    if (!threadIdx.x) {
        dst = offsets[ids[n]] * tile_rows + within[n];
        within[n] = dst;
    }

    __syncthreads();

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        packed[size_t(dst) * hidden + i] = x[size_t(n / top) * hidden + i];
}

// Build both sets of cuBLAS batch pointers without reading route counts on the host.
template <int tile_rows>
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
    size_t row = size_t(t) * tile_rows;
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
