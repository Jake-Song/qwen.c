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

// Only the selected rows can feed another draft token. Other rows have already
// filled their K/V entries and need no MLP continuation.
__global__ void selected_residual(const B* state, const B* branch, const Sample* samples,
                                  B* selected, int width) {
    size_t src = size_t(samples[blockIdx.x].row) * width;
    size_t dst = size_t(blockIdx.x) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        selected[dst + i] = bf(f(state[src + i]) + f(branch[src + i]));
}

__global__ void scatter(const B* selected, const Sample* samples, B* hidden, int width) {
    size_t src = size_t(blockIdx.x) * width;
    size_t dst = size_t(samples[blockIdx.x].row) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        hidden[dst + i] = selected[src + i];
}
} // namespace mtp
