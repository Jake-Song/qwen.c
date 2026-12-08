#pragma once
#include "checkpoint.hpp"
#include <array>
#include <memory>

constexpr int page_size = 16;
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

// A snapshot holds the model state after a prompt prefix. The engine owns its storage format.
using PrefixState = std::shared_ptr<unsigned char>;
using PrefixHidden = std::shared_ptr<const std::vector<uint16_t>>;

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    // Request slots and KV pages. A request's pages come in aligned runs of `page_group` pages,
    // which FlashAttention reads as one block of its paged cache (1 with the native kernels).
    int slots, pages, page_group;
    // With FlashAttention, steps without prompt rows and single-row drafts replay CUDA graphs;
    // `cuda_graphs` is how many are kept (0 issues every launch directly).
    Engine(const Checkpoint&, int max_seqs, int max_rows, int max_context, double memory_fraction,
           bool flash_attention = false, bool recurrent_delta = false, int mtp_depth = 0,
           int cuda_graphs = 0, int mixed_graph_buckets = 0);
    ~Engine();
    void map_pages(int slot, const std::vector<int>& pages);
    size_t prefix_bytes(int tokens) const;
    PrefixState save_prefix(int slot, const std::vector<int>& pages, int tokens);
    void restore_prefix(const PrefixState&, int slot, const std::vector<int>& pages, int tokens);
    void copy_prefix(int src_slot, const std::vector<int>& src_pages, int dst_slot,
                     const std::vector<int>& dst_pages, int tokens);
    PrefixHidden prefix_hidden(int row) const;
    std::vector<int> sample_prefixes(const std::vector<PrefixHidden>&, const std::vector<Sample>&,
                                     std::vector<float>* logits);
    std::vector<int> step(const Batch&, std::vector<float>* logits,
                          std::vector<MoeLayerProfile>* profile = nullptr,
                          StepPhases* phases = nullptr);
    std::vector<int> draft(const std::vector<Row>& rows, const std::vector<int>& hidden_rows,
                           const std::vector<Sample>& samples, bool target_hidden);
    size_t used_memory() const;
    GraphStats graph_stats() const;
    GraphStats mixed_graph_stats() const;
};
