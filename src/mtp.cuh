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

} // namespace mtp
