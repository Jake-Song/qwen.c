#pragma once
#include "engine.hpp"
#include "json.hpp"
#include <list>

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Options {
    fs::path model, input, metrics, dump;
    int max_waiting = 128, mtp_depth = 0, cuda_graphs = 256;
    int seqs = 0; // An omitted slot limit is resolved after the attention and profiling flags.
    int rows = 2048, context = 4096, repeat = 1;
    double fraction = .94;
    float temperature = 0;
    uint64_t seed = 0;
    bool serve = false;
    bool inspect = false, ignore_eos = false, warmup = false, profile_moe = false,
         exact_tiles = false, profile_phases = false, flash_attention = false, recurrent_delta = false;
};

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
    const char* finish_reason(const Config&, bool ignore_eos) const;
};

using SequenceIterator = std::list<Sequence>::iterator;
struct ScheduledBatch {
    Batch batch;
    std::vector<SequenceIterator> sampled, owners;
};

class Scheduler {
    Engine& engine;
    int max_rows, mtp_depth;
    // Free slots, and free KV pages in blocks of engine.page_group pages.
    std::vector<int> slots, blocks;
    std::list<Sequence> active;
    int required_blocks(const Request&) const;

public:
    std::array<long long, 3> proposed{}, accepted{}, eligible{};
    long long verification_rounds = 0;
    Scheduler(Engine&, int max_rows, int mtp_depth = 0);
    void finish_mtp(ScheduledBatch&, std::vector<int>& tokens, std::vector<float>* logits,
                    const Config&, bool ignore_eos);
    static int required_pages(const Request&);
    bool can_admit(const Request&) const;
    void admit(Request, int index = 0);
    void release(SequenceIterator);
    bool contains(const json& id) const;
    bool cancel(const json& id);
    ScheduledBatch next_batch();
    int free_slots() const { return slots.size(); }
    int free_pages() const { return blocks.size() * engine.page_group; }
    int running() const { return active.size(); }
};

void serve(Engine&, const Config&, const Options&);
