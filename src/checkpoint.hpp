#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

struct Config {
    int hidden, vocab, heads, kv_heads, head_dim, rotary_dim;
    int key_heads, value_heads, dk, dv, conv;
    int experts, top, intermediate, shared, max_context;
    float eps, theta;
    bool tied;
    int mtp_layers;
    bool mtp_dedicated_embeddings;
    std::vector<bool> full;
    std::vector<int> eos;
    int qwidth() const { return heads * head_dim; }
    int kvwidth() const { return kv_heads * head_dim; }
    int kwidth() const { return key_heads * dk; }
    int vwidth() const { return value_heads * dv; }
    int channels() const { return 2 * kwidth() + vwidth(); }
};

struct Tensor {
    std::filesystem::path file;
    uint64_t offset, bytes;
    bool fp32;
};

struct Checkpoint {
    Config c;
    std::map<std::string, Tensor> tensors;
    uint64_t weight_bytes = 0;
    explicit Checkpoint(const std::filesystem::path& dir, bool load_mtp = false);
};
