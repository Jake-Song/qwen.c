#pragma once
// FlashAttention checks its CUDA calls and launches with these PyTorch macros; throw as the engine
// does.
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define C10_CUDA_CHECK(EXPR)                                                                       \
    do {                                                                                           \
        const cudaError_t flash_error = (EXPR);                                                    \
        if (flash_error != cudaSuccess)                                                            \
            throw std::runtime_error(std::string("FlashAttention: ") +                             \
                                     cudaGetErrorString(flash_error));                             \
    } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
