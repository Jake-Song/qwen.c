#pragma once
#include "engine.hpp"
#include "json.hpp"
#include <list>
#include <optional>
#include <unordered_map>

namespace fs = std::filesystem;
using json = nlohmann::json;
constexpr int max_mtp_depth = 8;

struct Options {
    fs::path model, input, metrics, dump;
    int max_waiting = 128, mtp_depth = 0, cuda_graphs = 256, mixed_graph_buckets = 0,
        kv_blocks = 0;
    int seqs = 0; // An omitted slot limit is resolved after the attention and profiling flags.
    int rows = 2048, context = 4096, repeat = 1, prefill_batch_min = 0;
    double fraction = .94;
    float temperature = 0;
    uint64_t seed = 0;
    bool sync_steps = false;
    bool serve = false, longest_output_first = false, prefix_cache = false;
    // Save GDN states at every prompt boundary, not only where a later request can resume.
    bool all_boundaries = false;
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
    uint64_t hash;
    std::vector<int> tokens;
    bool operator==(const PrefixKey&) const;
};

struct Sequence {
    Request request;
    int index = 0, slot = -1, position = 0;
    std::vector<int> blocks, generated;
    double last = 0;
    bool device_anchor = false;
    std::vector<int> drafts;
    int accepted_journal = -1, accepted_drafts = 0;
    int replay_until = 0;
    // Boundary, in blocks, where cached KV outran the cached GDN states at admission.
    int junction = 0;
    std::vector<std::shared_ptr<const PrefixKey>> prefix_keys;
    int prefill_end() const;
    int input_at(int position) const;
    const char* finish_reason(const Config&, bool ignore_eos) const;
};

using SequenceIterator = std::list<Sequence>::iterator;
struct MtpStepTiming {
    double verify_ms = 0;
    double cpu_match_ms = 0;
    double post_draft_ms = 0;
    int emitted = 0;
    std::array<double, max_mtp_depth> draft_ms{};
    std::array<int, max_mtp_depth> draft_rows{};
    std::array<int, max_mtp_depth> draft_seqs{};
    std::array<int, max_mtp_depth> draft_direct{};
    std::array<int, max_mtp_depth> draft_captures{};
};
struct ScheduledBatch {
    Batch batch;
    std::vector<uint8_t> matches;
    std::vector<SequenceIterator> sampled, owners;
    // Prompt chunks and the positions they started from, whose full blocks become cacheable.
    std::vector<std::pair<SequenceIterator, int>> prefills;
};

class Scheduler {
    Engine& engine;
    int max_rows, mtp_depth, prefill_batch_min;
    bool all_boundaries;
    int deferred_prefill_steps = 0;
    std::vector<int> slots;
    struct CacheBlock {
        std::shared_ptr<const PrefixKey> key;
        int group, lookahead, block_id;
    };
    struct CacheGroup {
        using Iterator = std::list<CacheBlock>::iterator;
        std::list<CacheBlock> lru;
        std::unordered_multimap<uint64_t, Iterator> index;
        long long evictions = 0;
        std::optional<Iterator> find(const PrefixKey&, int lookahead = -1) const;
        void touch(Iterator it) { lru.splice(lru.end(), lru, it); }
        void evict(Iterator);
    };
    // Group 0 contains attention intervals. Groups 1 and up contain GDN boundary states.
    std::vector<CacheGroup> groups;
    struct PoolBlock {
        int prev = -1, next = -1, refs = 0;
        std::optional<CacheGroup::Iterator> cached;
    };
    // One pool ID backs one logical group block. Idle IDs share a circular queue with a sentinel.
    const int pool_size;
    std::vector<PoolBlock> pool;
    int free_count = 0, free_unhashed = 0;
    long long cached_tokens = 0, cache_hits = 0;
    std::list<Sequence> active, suspended;
    int required_blocks(const Request&) const;
    int map_rows(Sequence&, int position, int count);
    bool defer_prefill(int decode_rows);
    void enqueue_free(int block);
    void retain_block(int block);
    void release_block(int block);
    void evict_block(int block);
    int allocate_block();
    int start_slot(Sequence&);
    void free_slot(Sequence&);
    void resume_waiting();
    void preempt_youngest();
    bool pipeline;
    std::optional<ScheduledBatch> plan;
    ScheduledBatch build_batch(bool preview = false);
    bool commit_plan();
    bool keeps_state(const Sequence&, int boundary) const;
    int next_checkpoint(const Sequence&) const;
    void save_prefix(Sequence&, int boundary, int lookahead, bool states);
    void finish_mtp(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                    const Config&, bool ignore_eos, MtpStepTiming* timing = nullptr);

public:
    std::vector<long long> proposed, accepted, eligible;
    std::vector<double> draft_seconds;
    std::vector<long long> draft_calls, draft_rows_total, draft_direct, draft_captures,
        draft_replays;
    double cpu_match_seconds = 0, post_draft_seconds = 0;
    long long verification_rounds = 0;
    long long preemptions = 0, recomputed_tokens = 0;
    Scheduler(Engine&, int max_rows, int mtp_depth, int prefill_batch_min,
              bool all_boundaries = false, bool pipeline = false);
    void finish_step(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                     const Config&, bool ignore_eos, MtpStepTiming* timing = nullptr);
    json prefix_stats() const;
    bool fits(const Request& r) const {
        return !engine.has_attention || required_blocks(r) <= pool_size;
    }
    bool can_admit(const Request&) const;
    int admit(Request, int index = 0);
    void release(SequenceIterator);
    bool contains(const json& id) const;
    bool cancel(const json& id);
    ScheduledBatch next_batch();
    void plan_next(const ScheduledBatch& current);
    long long plans_built = 0, plans_used = 0;
    int free_slots() const { return slots.size(); }
    int free_pages() const { return free_unhashed * engine.pages_per_block(); }
    int running() const { return active.size(); }
    int suspended_count() const { return suspended.size(); }
    bool has_work() const { return !active.empty() || !suspended.empty(); }
};

void serve(Engine&, const Config&, const Options&);
