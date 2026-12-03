#pragma once
#include "engine.hpp"
#include "json.hpp"
#include <list>

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Options {
    fs::path model, input, metrics, dump;
    int max_waiting = 128;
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
    const char* finish_reason(const Config&, bool ignore_eos) const;
};

using SequenceIterator = std::list<Sequence>::iterator;
struct ScheduledBatch {
    Batch batch;
    std::vector<SequenceIterator> sampled;
};

class Scheduler {
    Engine& engine;
    int max_rows;
    // Free slots, and free KV pages in blocks of engine.page_group pages.
    std::vector<int> slots, blocks;
    std::list<Sequence> active;
    int required_blocks(const Request&) const;

public:
    Scheduler(Engine&, int max_rows);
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
