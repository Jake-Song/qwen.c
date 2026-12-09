#pragma once
#include "engine.hpp"
#include "json.hpp"
#include <list>
#include <unordered_map>

namespace fs = std::filesystem;
using json = nlohmann::json;
constexpr int max_mtp_depth = 8;

struct Options {
    fs::path model, input, metrics, dump;
    int max_waiting = 128, mtp_depth = 0, cuda_graphs = 256, mixed_graph_buckets = 0,
        prefix_entries = 0;
    int seqs = 0; // An omitted slot limit is resolved after the attention and profiling flags.
    int rows = 2048, context = 4096, repeat = 1, prefill_batch_min = 0;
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

struct PrefixKey {
    std::shared_ptr<const PrefixKey> parent;
    std::vector<int> tokens;
    bool matches(const std::vector<int>& prompt, int end) const;
};

struct Sequence {
    Request request;
    int index = 0, slot = -1, position = 0;
    std::vector<int> pages, generated;
    double last = 0;
    std::vector<int> drafts;
    int accepted_journal = -1, accepted_drafts = 0;
    int replay_until = 0;
    std::vector<uint64_t> prefix_hashes;
    std::shared_ptr<const PrefixKey> prefix_key;
    int prefill_end() const;
    int input_at(int position) const;
    const char* finish_reason(const Config&, bool ignore_eos) const;
};

using SequenceIterator = std::list<Sequence>::iterator;
struct ScheduledBatch {
    Batch batch;
    std::vector<SequenceIterator> sampled, owners, checkpoints;
};

class Scheduler {
    Engine& engine;
    int max_rows, mtp_depth, prefill_batch_min;
    int deferred_prefill_steps = 0;
    // Free slots, and free KV pages in blocks of engine.page_group pages.
    std::vector<int> slots, blocks;
    // A checkpoint owns the same full physical KV blocks as its source. Its private recurrent
    // state ends immediately before the first row a cache hit will execute.
    struct Prefix {
        int state, length, lookahead;
        uint64_t hash;
        std::shared_ptr<const PrefixKey> key;
        std::vector<int> pages;
    };
    using PrefixIterator = std::list<Prefix>::iterator;
    std::list<Prefix> prefixes; // least recently used first
    std::unordered_multimap<uint64_t, PrefixIterator> prefix_index;
    std::vector<int> block_refs, free_states;
    long long cached_tokens = 0, cache_hits = 0, cache_evictions = 0;
    std::list<Sequence> active, suspended;
    int required_blocks(const Request&) const;
    int map_rows(Sequence&, int position, int count);
    bool defer_prefill(int decode_rows);
    PrefixIterator lookup_prefix(const Sequence&, int length, int lookahead);
    int start_slot(Sequence&);
    void free_slot(Sequence&);
    void resume_waiting();
    void preempt_youngest();
    ScheduledBatch build_batch();
    void release_blocks(const std::vector<int>&);
    void evict(PrefixIterator);
    void save_prefix(Sequence&, int lookahead);
    void finish_mtp(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                    const Config&, bool ignore_eos);

public:
    std::vector<long long> proposed, accepted, eligible;
    long long verification_rounds = 0;
    long long preemptions = 0, recomputed_tokens = 0;
    Scheduler(Engine&, int max_rows, int mtp_depth, int prefill_batch_min);
    void finish_step(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                     const Config&, bool ignore_eos);
    json prefix_stats() const;
    static int required_pages(const Request&);
    bool can_admit(const Request&) const;
    int admit(Request, int index = 0);
    void release(SequenceIterator);
    bool contains(const json& id) const;
    bool cancel(const json& id);
    ScheduledBatch next_batch();
    int free_slots() const { return slots.size(); }
    int free_pages() const { return blocks.size() * engine.page_group; }
    int running() const { return active.size(); }
    int suspended_count() const { return suspended.size(); }
    bool has_work() const { return !active.empty() || !suspended.empty(); }
};

void serve(Engine&, const Config&, const Options&);
