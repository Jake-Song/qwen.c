#pragma once
#include "checkpoint.hpp"
#include <array>
#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

constexpr int page_size = 16;
namespace delta_chunk {
constexpr int width = 64;
}

inline size_t gdn_checkpoint_bytes(const Config& c) {
    return size_t(c.value_heads) * c.dk * c.dv * sizeof(float) +
           size_t(c.channels()) * (c.conv - 1) * sizeof(uint16_t);
}

inline int prefix_checkpoint_tokens(const Config& c, int page_group) {
    const int physical = page_size * page_group;
    if (std::find(c.full.begin(), c.full.end(), false) == c.full.end())
        return physical;
    const int alignment = std::lcm(physical, delta_chunk::width);
    const size_t kv_bytes = 2 * size_t(c.kvwidth()) * sizeof(uint16_t);
    const size_t unit = alignment * kv_bytes;
    const size_t bytes = gdn_checkpoint_bytes(c);
    const size_t units = bytes / unit + (bytes % unit != 0);
    if (units > size_t(std::numeric_limits<int>::max() / alignment))
        throw std::runtime_error("GDN checkpoint exceeds the supported token range");
    return alignment * int(units);
}

// Each layer's slice of a pool block holds its FP32 state followed by its BF16 history.
template <class Copy>
void transfer_gdn_layer(int block_id, size_t block_bytes, void* plane, void* state,
                        size_t state_bytes, void* history, size_t history_bytes, bool save,
                        Copy copy) {
    if (state_bytes + history_bytes > block_bytes)
        throw std::logic_error("GDN state exceeds its cache block");
    auto* cached = static_cast<char*>(plane) + size_t(block_id) * block_bytes;
    copy(save ? cached : state, save ? state : cached, state_bytes);
    if (history_bytes) {
        cached += state_bytes;
        copy(save ? cached : history, save ? history : cached, history_bytes);
    }
}
struct Row {
    int token, slot, pos;
};
struct Segment {
    int first, length, slot, position;
    int draft = -1; // Offset of the first tentative successor in the layer journals.
    int accepted_journal = -1, accepted_drafts = 0;
};
struct Sample {
    int row;
    float temperature;
    uint64_t seed;
};
struct VerifiedToken {
    int token, matched;
};
struct Batch {
    std::vector<Row> rows;
    std::vector<Segment> segments;
    std::vector<Sample> samples;
    int decode_rows = 0, draft_rows = 0;
    bool replay_drafts = false;
    bool is_decode80() const { return !draft_rows && decode_rows == 80 && rows.size() == 80; }
};

struct MoeLayerProfile {
    std::vector<int> counts;
    float router_ms, shared_ms;
    // Tile offsets and packing, gate/up GEMM with SwiGLU, down GEMM.
    std::array<float, 3> stage_ms;
};
// GPU time of one step from CUDA events, grouped by layer kind.
// Mixer phases include the input RMSNorm and residual; MoE phases include the post-attention RMSNorm.
struct StepPhases {
    float embed_ms = 0, attention_ms = 0, delta_ms = 0, moe_full_ms = 0, moe_delta_ms = 0,
          head_ms = 0;
    // Host time spent issuing the same span. The GPU cannot wait on launches after the host has
    // finished issuing, so this bounds launch-induced idle time. Profiled steps always run
    // directly, without CUDA graphs.
    float enqueue_ms = 0;
};
// Steps and drafts by how they ran: captured into a new CUDA graph, replayed from one, or issued
// directly; and the graphs held.
struct GraphStats {
    size_t captures = 0, replays = 0, direct = 0, cached = 0;
    // Graphs dropped to make room, and host time capturing and instantiating graphs, during which
    // the GPU has no work from the step being captured.
    size_t evictions = 0;
    double capture_seconds = 0;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;

    // Expand new pool IDs into the kernel page table. A final block may extend past max_context.
    size_t expand_block_pages(std::vector<int>& mapped, const std::vector<int>& blocks,
                              size_t first, int stride) const {
        const size_t width = pages_per_block();
        const size_t start = std::min(first * width, size_t(stride));
        if (first > blocks.size() || blocks.size() > (size_t(stride) + width - 1) / width ||
            (first && mapped.size() != start))
            throw std::logic_error("invalid KV block table extension");
        mapped.resize(std::min(blocks.size() * width, size_t(stride)));
        for (size_t i = first; i < blocks.size(); ++i) {
            if (blocks[i] < 0 || blocks[i] >= block_count())
                throw std::logic_error("invalid KV pool block ID");
            std::iota(mapped.begin() + i * width,
                      mapped.begin() + std::min((i + 1) * width, mapped.size()),
                      blocks[i] * pages_per_block());
        }
        return start;
    }

public:
    // The pool allocates prefix_block_tokens at a time. The attention kernel reads
    // page_group contiguous 16-token pages per table entry (one with the native kernels).
    int slots, pages, page_group, prefix_block_tokens;
    bool prefix_cache;
    int pages_per_block() const { return prefix_block_tokens / page_size; }
    int block_count() const { return pages / pages_per_block(); }
    int blocks_for_tokens(int n) const {
        return n / prefix_block_tokens + (n % prefix_block_tokens != 0);
    }
    bool has_attention;
    int gdn_groups;
    // With FlashAttention, steps without prompt rows and single-row drafts replay CUDA graphs;
    // `cuda_graphs` is how many are kept (0 issues every launch directly).
    Engine(const Checkpoint&, int max_seqs, int max_rows, int max_context, double memory_fraction,
           bool flash_attention = false, bool recurrent_delta = false, int mtp_depth = 0,
           int cuda_graphs = 0, int mixed_graph_buckets = 0, bool prefix_cache = false,
           int kv_blocks = 0);
    ~Engine();
    // first == 0 starts a slot mapping. Later calls append whole group block IDs.
    void map_blocks(int slot, const std::vector<int>& blocks, size_t first = 0);
    void transfer_gdn_state(int slot, int group, int block_id, bool save);
    std::vector<int> step(const Batch&, std::vector<float>* logits,
                          std::vector<MoeLayerProfile>* profile = nullptr,
                          StepPhases* phases = nullptr);
    // One target in flight. Host-only scheduling may run between these calls.
    void launch(const Batch&);
    std::vector<int> collect(std::vector<uint8_t>& matches);
    // A nonnegative depth keeps draft IDs on the device and returns no host IDs.
    std::vector<int> draft(const std::vector<Row>& rows, const std::vector<int>& hidden_rows,
                           const std::vector<Sample>& samples, bool target_hidden,
                           int device_depth = -1);
    size_t used_memory() const;
    GraphStats graph_stats() const;
    GraphStats mixed_graph_stats() const;
};
