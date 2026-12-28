#pragma once
#include "engine.hpp"

// Negative row tokens are references, never vocabulary IDs. Decode and draft
// continuations index [slot][anchor, draft1, ...]. The first draft instead
// references the unmodified target samples, including the first rejected row.
namespace token_pipeline {
#ifdef __CUDACC__
#define TOKEN_HD __host__ __device__
#else
#define TOKEN_HD
#endif

TOKEN_HD inline void resolve(Row& row, const int* cache, int stride, const int* target) {
    if (row.token < 0) {
        int index = ~row.token;
        row.token = target ? target[index] : cache[row.slot * stride + index];
    }
}

// Samples of one sequence are consecutive, in verification order. Only their
// first lane publishes the next anchor. A matched EOS ends the sequence on the
// host, so its unused anchor cannot reach another request.
TOKEN_HD inline void verify(int i, int n, const Row* rows, const Sample* samples, const int* ids,
                            int* cache, int stride, VerifiedToken* result) {
    const int slot = rows[samples[i].row].slot;
    if (i && rows[samples[i - 1].row].slot == slot)
        return;
    bool taken = false;
    for (; i < n && rows[samples[i].row].slot == slot; ++i) {
        bool match = i + 1 < n && rows[samples[i + 1].row].slot == slot &&
                     ids[i] == rows[samples[i + 1].row].token;
        result[i] = {ids[i], int(match)};
        if (!taken && !match) {
            cache[slot * stride] = ids[i];
            taken = true;
        }
    }
}

TOKEN_HD inline void save(int i, const Row* rows, const Sample* samples, const int* ids,
                          int* cache, int stride, int depth) {
    cache[rows[samples[i].row].slot * stride + depth + 1] = ids[i];
}
#undef TOKEN_HD

#ifdef __CUDACC__
__global__ void gather(Row* rows, int n, const int* cache, int stride, const int* target) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        resolve(rows[i], cache, stride, target);
}

__global__ void publish(int n, const Row* rows, const Sample* samples, const int* ids,
                        int* cache, int stride, VerifiedToken* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        verify(i, n, rows, samples, ids, cache, stride, result);
}

__global__ void scatter(int n, const Row* rows, const Sample* samples, const int* ids,
                        int* cache, int stride, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        save(i, rows, samples, ids, cache, stride, depth);
}
#endif
} // namespace token_pipeline
