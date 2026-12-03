#pragma once
// Stand-ins for the PyTorch headers FlashAttention's forward kernels include, so they build without
// PyTorch. Only dropout reads this state, and the engine never enables dropout.
#include <cstdint>

namespace at {
struct PhiloxCudaState {
    uint64_t seed = 0, offset = 0;
};
} // namespace at
