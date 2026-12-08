#pragma once
#include "engine.hpp"
#include "json.hpp"
#include <list>

namespace fs = std::filesystem;
using json = nlohmann::json;
constexpr int max_mtp_depth = 8;

struct Options {
    fs::path model, input, metrics, dump;
    int max_waiting = 128, mtp_depth = 0, cuda_graphs = 256, mixed_graph_buckets = 0;
    int seqs = 0; // An omitted slot limit is resolved after the attention and profiling flags.
    int rows = 2048, context = 4096, repeat = 1, prefill_batch_min = 0;
    int prefix_cache_mib = 0, prefix_cache_block_tokens = 1;
    double fraction = .94;
    float temperature = 0;
    uint64_t seed = 0;
    bool serve = false, longest_output_first = false;
    bool inspect = false, ignore_eos = false, warmup = false, profile_moe = false,
         exact_tiles = false, profile_phases = false, flash_attention = false, recurrent_delta = false;
};

inline json graph_counters(const GraphStats& now, const GraphStats& before = {}) {
    return {{"captures", now.captures - before.captures},
            {"replays", now.replays - before.replays},
            {"direct", now.direct - before.direct},
            {"cached", now.cached},
            {"evictions", now.evictions - before.evictions},
            {"capture_seconds", now.capture_seconds - before.capture_seconds}};
}

struct Request {
    json id;
    std::vector<int> prompt, teacher;
    int limit;
    float temperature;
    uint64_t seed;
};
Request parse_request(const json&, const Options&, const Config&);

struct Sequence {
    Request request;
    int index, slot, position = 0;
    std::vector<int> pages, generated;
    double last = 0;
    std::vector<int> drafts;
    int accepted_journal = -1, accepted_drafts = 0;
    int cache_boundary = 0;
    PrefixHidden first_hidden{};
    const char* finish_reason(const Config&, bool ignore_eos) const;
};

using SequenceIterator = std::list<Sequence>::iterator;
struct ScheduledBatch {
    Batch batch;
    std::vector<SequenceIterator> sampled, owners, cached_outputs;
    std::vector<std::pair<SequenceIterator, int>> prefixes;
};

class Scheduler {
    Engine& engine;
    int max_rows, mtp_depth, prefill_batch_min;
    int deferred_prefill_steps = 0;
    // Free slots, and free KV pages in blocks of engine.page_group pages.
    std::vector<int> slots, blocks;
    std::list<Sequence> active;
    struct CachedPrefix {
        std::vector<int> tokens;
        size_t bytes;
        PrefixState state;
        PrefixHidden hidden;
        int slot = -1;
        std::vector<int> pages;
    };
    std::list<CachedPrefix> prefixes;
    size_t cache_budget, cache_used = 0;
    int cache_block;
    int resident_slots = 0, resident_blocks = 0;
    void reuse_prefix(Sequence&);
    std::vector<int> take_pages(int blocks);
    void return_pages(const std::vector<int>&);
    void make_resident(CachedPrefix&, const Sequence&);
    void drop_resident(CachedPrefix&);
    int required_blocks(const Request&) const;
    bool defer_prefill(int decode_rows);

public:
    std::vector<long long> proposed, accepted, eligible;
    long long verification_rounds = 0;
    long long prefix_queries = 0, prefix_hits = 0, prefix_query_tokens = 0, prefix_hit_tokens = 0;
    long long prefix_stores = 0, prefix_evictions = 0, prefix_device_hits = 0;
    Scheduler(Engine&, int max_rows, int mtp_depth, int prefill_batch_min,
              int prefix_cache_mib = 0, int prefix_cache_block_tokens = 1);
    void finish_prefixes(ScheduledBatch&, std::vector<int>&, std::vector<float>* logits);
    json prefix_stats() const {
        return {{"queries", prefix_queries}, {"hits", prefix_hits},
                {"query_tokens", prefix_query_tokens}, {"hit_tokens", prefix_hit_tokens},
                {"stores", prefix_stores}, {"evictions", prefix_evictions},
                {"device_hits", prefix_device_hits}};
    }
    void finish_mtp(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                    const Config&, bool ignore_eos);
    static int required_pages(const Request&);
    bool can_admit(const Request&) const;
    void admit(Request, int index = 0);
    void release(SequenceIterator);
    bool contains(const json& id) const;
    bool cancel(const json& id);
    ScheduledBatch next_batch();
    int free_slots() const { return int(slots.size()) + resident_slots; }
    int free_pages() const { return (int(blocks.size()) + resident_blocks) * engine.page_group; }
    int running() const { return active.size(); }
};

void serve(Engine&, const Config&, const Options&);
