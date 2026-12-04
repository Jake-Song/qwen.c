// nvcc -std=c++17 -O3 -arch=sm_80 -Isrc tests/sampling.cu -o build/test-sampling
#include "kernels.cuh"
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace kernels;

static void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

__global__ void make_logits(B* logits, int vocab, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int token = i % vocab, row = i / vocab;
    const float noise = float(mix64(i) >> 40) * 0x1.0p-24f;
    float scores[] = {0, noise, noise * 10, -18 * noise, -1.0e18f * noise};
    logits[i] = bf(scores[row % 5] + float(token % 29 == 0));
}

int main() {
    constexpr int count = 240, vocab = 248319, tiles = (vocab + sample_tile - 1) / sample_tile;
    B* logits;
    Sample* samples;
    Winner* winners;
    int* output;
    check(cudaMalloc(&logits, size_t(count) * vocab * sizeof(B)));
    check(cudaMallocManaged(&samples, count * sizeof(Sample)));
    check(cudaMalloc(&winners, count * tiles * sizeof(Winner)));
    check(cudaMalloc(&output, count * sizeof(int)));
    constexpr float temperatures[] = {0, .01f, .6f, 1, 5, 1e20f};
    for (int i = 0; i < count; ++i)
        samples[i] = {i, temperatures[i % 6], mix64(i)};
    make_logits<<<(count * vocab + 255) / 256, 256>>>(logits, vocab, count * vocab);
    std::vector<int> reference(count), optimized(count);
    sample_tiles<false><<<dim3(tiles, count), 256>>>(logits, samples, winners, vocab);
    sample_final<<<count, 256>>>(winners, output, tiles);
    check(cudaMemcpy(reference.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost));
    sample_tiles<true><<<dim3(tiles, count), 256>>>(logits, samples, winners, vocab);
    sample_final<<<count, 256>>>(winners, output, tiles);
    check(cudaMemcpy(optimized.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost));
    if (optimized != reference)
        throw std::runtime_error("Gumbel bounds changed sampled tokens");
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    auto time = [&](auto sample) {
        constexpr int repeats = 8;
        check(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i)
            sample();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        return ms / repeats;
    };
    const float before = time([&] {
        sample_tiles<false><<<dim3(tiles, count), 256>>>(logits, samples, winners, vocab);
    });
    const float after = time([&] {
        sample_tiles<true><<<dim3(tiles, count), 256>>>(logits, samples, winners, vocab);
    });
    std::printf("%d full-vocabulary rows matched, sampling tiles %.3f -> %.3f ms\n", count,
                before, after);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(output);
    cudaFree(winners);
    cudaFree(samples);
    cudaFree(logits);
}
