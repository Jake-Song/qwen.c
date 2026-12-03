#pragma once
#include "kernels.cuh"

namespace mtp {
using namespace kernels;

// Fuse RMSNorm(token embedding) and RMSNorm(previous post-norm hidden) into the FC input.
__global__ void inputs(const Row* rows, const int* source, const B* embeddings, const B* hidden,
                       const float* embedding_norm, const float* hidden_norm, B* out, int width,
                       float eps) {
    int r = blockIdx.x;
    bool token = blockIdx.y == 0;
    const B* x =
        token ? embeddings + size_t(rows[r].token) * width : hidden + size_t(source[r]) * width;
    const float* w = token ? embedding_norm : hidden_norm;
    B* dest = out + (2 * size_t(r) + blockIdx.y) * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += f(x[i]) * f(x[i]);
    float scale = rsqrtf(block_sum(sum) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        dest[i] = bf(f(x[i]) * scale * (1 + w[i]));
}

__global__ void gather(const B* hidden, const Sample* samples, B* selected, int width) {
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        selected[size_t(r) * width + i] = hidden[size_t(samples[r].row) * width + i];
}

// Replay only the accepted rank-one updates. Each entry is the exact FP32 key, delta and
// decay used by the target. No inverse or per-token copy of the recurrent matrix is needed.
__global__ void commit_state(float* state, const float* journal, const DraftCommit* commits, int kh,
                             int vh, int dk, int dv) {
    DraftCommit c = commits[blockIdx.y];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vh * dv * dk)
        return;
    int v = i / dk, h = v / dv, kw = kh * dk, stride = kw + vh * dv + vh;
    float* dst = state + size_t(c.slot) * vh * dv * dk + i;
    float x = *dst;
    for (int j = 0; j < c.count; ++j) {
        const float* log = journal + size_t(c.first + j) * stride;
        x *= log[kw + vh * dv + h];
        x = fmaf(log[kw + v], log[h / (vh / kh) * dk + i % dk], x);
    }
    *dst = x;
}

__global__ void commit_history(B* history, const B* journal, const DraftCommit* commits,
                               int channels, int taps) {
    DraftCommit c = commits[blockIdx.y];
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels)
        return;
    B* h = history + size_t(c.slot) * taps * channels + ch;
    for (int k = 0; k < taps; ++k) {
        int src = k + c.count;
        h[k * channels] =
            src < taps ? h[src * channels] : journal[size_t(c.first + src - taps) * channels + ch];
    }
}
} // namespace mtp
