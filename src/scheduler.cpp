#include "scheduler.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <numeric>
#ifdef QWEN_NVTX
#include <nvtx3/nvToolsExt.h>
namespace {
struct NvtxScope {
    explicit NvtxScope(const char* name) { nvtxRangePushA(name); }
    ~NvtxScope() { nvtxRangePop(); }
};
} // namespace
#define QWEN_NVTX_SCOPE(name) NvtxScope _nvtx_scope_##__LINE__(name)
#else
#define QWEN_NVTX_SCOPE(name) ((void)0)
#endif

static std::vector<int> tokens(const json& arr, int vocab) {
    if (!arr.is_array())
        throw std::runtime_error("token IDs must be an array");

    std::vector<int> ids;

    for (const auto& j : arr) {
        if (!j.is_number_unsigned() || j.get<uint64_t>() >= uint64_t(vocab))
            throw std::runtime_error("token outside vocabulary");

        ids.push_back(j.get<int>());
    }

    return ids;
}
Request parse_request(const json& j, const Options& o, const Config& c) {
    Request r{};
    r.id = j.at("id");

    if (!r.id.is_string() && !r.id.is_number_integer())
        throw std::runtime_error("id must be a string or integer");

    r.prompt = tokens(j.at("input_ids"), c.vocab);
    const auto& gen = j.at("max_new_tokens");

    if (r.prompt.empty() || !gen.is_number_unsigned() ||
        gen.get<uint64_t>() > uint64_t(o.context) ||
        r.prompt.size() + gen.get<uint64_t>() > uint64_t(o.context))
        throw std::runtime_error("empty prompt or request exceeds context limit");

    r.limit = gen.get<int>();
    if (j.contains("temperature") && !j["temperature"].is_number())
        throw std::runtime_error("invalid temperature");
    r.temperature = j.value("temperature", o.temperature);

    if (!(r.temperature >= 0) || !std::isfinite(r.temperature))
        throw std::runtime_error("invalid temperature");
    if (j.contains("seed") && !j["seed"].is_number_unsigned())
        throw std::runtime_error("invalid seed");

    r.seed = j.value("seed", o.seed);

    // HTTP clients receive a fresh request ID on each call. An explicit online seed is reproducible.
    if (!o.serve || !j.contains("seed")) {
        for (unsigned char ch : r.id.dump())
            r.seed = (r.seed ^ ch) * 1099511628211ULL;
    }

    if (j.contains("teacher_ids")) {
        r.teacher = tokens(j.at("teacher_ids"), c.vocab);

        if (o.dump.empty() || int(r.teacher.size()) != r.limit)
            throw std::runtime_error("teacher_ids requires --dump-logits and one ID per output");
    }
    return r;
}

// The last emitted token is the anchor for the next decode. Rebuild only the inputs before it.
int Sequence::prefill_end() const {
    return int(request.prompt.size()) + std::max(0, int(generated.size()) - 1);
}

int Sequence::input_at(int pos) const {
    const int prompt = request.prompt.size();
    if (pos < prompt)
        return request.prompt[pos];
    return (request.teacher.empty() ? generated : request.teacher)[pos - prompt];
}

bool PrefixKey::operator==(const PrefixKey& other) const {
    auto a = this, b = &other;
    while (a != b) {
        if (!a || !b || a->hash != b->hash || a->tokens != b->tokens)
            return false;
        a = a->parent.get();
        b = b->parent.get();
    }
    return true;
}

const char* Sequence::finish_reason(const Config& c, bool ignore_eos) const {
    if (!ignore_eos && std::find(c.eos.begin(), c.eos.end(), generated.back()) != c.eos.end())
        return "eos";

    if (int(generated.size()) == request.limit)
        return "length";

    return nullptr;
}

Scheduler::Scheduler(Engine& engine, int max_rows, int mtp_depth, int prefill_batch_min,
                     bool all_boundaries, bool pipeline)
    : engine(engine), max_rows(max_rows), mtp_depth(mtp_depth),
      prefill_batch_min(prefill_batch_min), all_boundaries(all_boundaries), slots(engine.slots),
      groups(1 + engine.gdn_groups),
      pool_size(engine.block_count()), pool(pool_size + 1),
      pipeline(pipeline), proposed(std::max(3, mtp_depth)), accepted(proposed.size()),
      eligible(proposed.size()),
      draft_seconds(proposed.size()), draft_calls(proposed.size()),
      draft_rows_total(proposed.size()), draft_direct(proposed.size()),
      draft_captures(proposed.size()), draft_replays(proposed.size()) {
    std::iota(slots.rbegin(), slots.rend(), 0);
    pool[pool_size].prev = pool[pool_size].next = pool_size;
    for (int id = pool_size - 1; id >= 0; --id)
        enqueue_free(id);
}

int Scheduler::required_blocks(const Request& r) const {
    return engine.blocks_for_tokens(int(r.prompt.size()) + r.limit - 1);
}

std::optional<Scheduler::CacheGroup::Iterator> Scheduler::CacheGroup::find(const PrefixKey& key,
                                                                           int lookahead) const {
    const auto range = index.equal_range(key.hash);
    for (auto entry = range.first; entry != range.second; ++entry) {
        auto it = entry->second;
        if ((lookahead < 0 || it->lookahead == lookahead) && *it->key == key)
            return it;
    }
    return std::nullopt;
}

void Scheduler::CacheGroup::evict(Iterator it) {
    const auto range = index.equal_range(it->key->hash);
    auto entry =
        std::find_if(range.first, range.second, [&](const auto& e) { return e.second == it; });
    assert(entry != range.second);
    index.erase(entry);
    lru.erase(it);
    ++evictions;
}

void Scheduler::enqueue_free(int id) {
    auto& block = pool[id];
    assert(!block.refs && block.prev == -1 && block.next == -1);
    block.next = block.cached ? pool_size : pool[pool_size].next;
    block.prev = pool[block.next].prev;
    pool[block.prev].next = id;
    pool[block.next].prev = id;
    ++free_count;
    free_unhashed += !block.cached;
}

void Scheduler::retain_block(int id) {
    auto& block = pool[id];
    if (block.refs++ > 0)
        return;
    assert(block.prev >= 0 && block.next >= 0);
    pool[block.prev].next = block.next;
    pool[block.next].prev = block.prev;
    block.prev = block.next = -1;
    --free_count;
    free_unhashed -= !block.cached;
}

void Scheduler::release_block(int id) {
    assert(pool[id].refs > 0);
    if (--pool[id].refs == 0)
        enqueue_free(id);
}

void Scheduler::evict_block(int id) {
    auto it = *pool[id].cached;
    pool[id].cached.reset();
    groups[it->group].evict(it);
}

int Scheduler::allocate_block() {
    assert(free_count > 0);
    const int id = pool[pool_size].next;
    retain_block(id);
    if (pool[id].cached)
        evict_block(id);
    return id;
}

int Scheduler::map_rows(Sequence& s, int position, int count) {
    if (!engine.has_attention)
        return count;
    const int needed = engine.blocks_for_tokens(position + count);
    const size_t first = s.blocks.size();
    while (int(s.blocks.size()) < needed && free_count)
        s.blocks.push_back(allocate_block());
    if (s.blocks.size() > first)
        engine.map_blocks(s.slot, s.blocks, first);
    return int(s.blocks.size()) >= needed
               ? count
               : int(s.blocks.size()) * engine.prefix_block_tokens - position;
}

bool Scheduler::can_admit(const Request& r) const {
    if (!suspended.empty() || slots.empty())
        return false;
    if (!engine.has_attention)
        return true;
    return fits(r) && (free_count > 0 || active.empty() || !groups[0].lru.empty());
}

int Scheduler::start_slot(Sequence& s) {
    s.slot = slots.back();
    slots.pop_back();
    const int block = engine.prefix_block_tokens;
    // A new request must execute its last prompt row. A resumed decode already has that output.
    const int prompt = s.request.prompt.size();
    const int last = prompt - int(s.generated.empty());
    int limit = std::min(int(s.prefix_keys.size()), last / block);
    s.junction = 0;
    std::vector<CacheGroup::Iterator> attention, states;
    if (engine.has_attention) {
        for (int i = 0; i < limit; ++i) {
            const int guard = mtp_depth ? s.input_at((i + 1) * block) : -1;
            auto hit = groups[0].find(*s.prefix_keys[i], guard);
            if (!hit)
                break;
            attention.push_back(*hit);
        }
        limit = int(attention.size());
    }
    for (int i = limit; i > 0; --i) {
        states.clear();
        for (int g = 1; g <= engine.gdn_groups; ++g) {
            auto hit = groups[g].find(*s.prefix_keys[i - 1]);
            if (!hit)
                break;
            states.push_back(*hit);
        }
        if (int(states.size()) != engine.gdn_groups)
            continue;
        s.position = i * block;
        if (engine.has_attention) {
            s.blocks.reserve(i);
            for (int j = 0; j < i; ++j) {
                auto hit = attention[j];
                retain_block(hit->block_id);
                s.blocks.push_back(hit->block_id);
                groups[0].touch(hit);
            }
            engine.map_blocks(s.slot, s.blocks);
        }
        for (int g = 0; g < engine.gdn_groups; ++g) {
            const int id = states[g]->block_id;
            retain_block(id);
            engine.transfer_gdn_state(s.slot, g, id, false);
            release_block(id);
            groups[g + 1].touch(states[g]);
        }
        break;
    }
    // Cached KV reaching past the deepest cached GDN state marks a prefix that another request
    // already shares. Pin its state so the next request with that prefix can resume there.
    if (s.generated.empty() && limit > s.position / block)
        s.junction = limit;
    return s.position;
}

int Scheduler::admit(Request r, int index) {
    plan.reset();
    auto& s = active.emplace_back();
    s.request = std::move(r);
    s.index = index;
    if (engine.prefix_cache) {
        const auto& prompt = s.request.prompt;
        const size_t block = engine.prefix_block_tokens;
        uint64_t hash = 14695981039346656037ULL;
        for (size_t end = block; end <= prompt.size(); end += block) {
            for (size_t j = end - block; j < end; ++j)
                hash = (hash ^ uint32_t(prompt[j])) * 1099511628211ULL;
            PrefixKey key{s.prefix_keys.empty() ? nullptr : s.prefix_keys.back(),
                          hash,
                          {prompt.begin() + end - block, prompt.begin() + end}};
            std::shared_ptr<const PrefixKey> existing;
            for (auto& group : groups) {
                if (auto hit = group.find(key)) {
                    existing = (*hit)->key;
                    break;
                }
            }
            s.prefix_keys.push_back(existing ? existing
                                             : std::make_shared<PrefixKey>(std::move(key)));
        }
    }
    const int position = start_slot(s);
    cached_tokens += position;
    cache_hits += position != 0;
    return position;
}

void Scheduler::free_slot(Sequence& s) {
    // A request returns its deepest blocks first in each tier. Individual prepends
    // already reverse the unhashed IDs; append cached IDs in reverse explicitly.
    for (int id : s.blocks)
        if (!pool[id].cached)
            release_block(id);
    for (auto it = s.blocks.rbegin(); it != s.blocks.rend(); ++it)
        if (pool[*it].cached)
            release_block(*it);
    s.blocks.clear();
    slots.push_back(s.slot);
    s.slot = -1;
}

void Scheduler::release(SequenceIterator it) {
    plan.reset();
    free_slot(*it);
    active.erase(it);
}

void Scheduler::preempt_youngest() {
    auto it = std::prev(active.end());
    free_slot(*it);
    it->device_anchor = false;
    it->replay_until = std::max(it->replay_until, it->position);
    it->position = 0;
    it->accepted_journal = -1;
    it->accepted_drafts = 0;
    it->drafts.clear();
    // Victims come off the back, so putting each at the front preserves their admission order.
    suspended.splice(suspended.begin(), active, it);
    ++preemptions;
}

void Scheduler::resume_waiting() {
    if (suspended.empty())
        return;
    // Do not spend the pages just reclaimed on the same replay. Admit suspended work first
    // once its full context fits alongside the remaining residents, or immediately when alone.
    long long budget = pool_size;
    for (const auto& s : active)
        budget -= required_blocks(s.request);
    while (!suspended.empty() && !slots.empty()) {
        auto it = suspended.begin();
        const int claim = required_blocks(it->request);
        if (claim > budget)
            break;
        budget -= claim;
        start_slot(*it);
        active.splice(active.end(), suspended, it);
    }
}

// Like vLLM's default sparse retention (prefix_cache_retention_interval=0), keep a GDN state only
// where a later request can resume: the deepest boundary a resend of this prompt reaches, and a
// junction found at admission. The aligned prompt end is saved after sampling, as before. KV
// blocks are cached at every boundary either way.
bool Scheduler::keeps_state(const Sequence& s, int boundary) const {
    const int replay = (int(s.request.prompt.size()) - 1) / engine.prefix_block_tokens;
    return all_boundaries || boundary == replay || boundary == s.junction;
}

// The next prompt position, before the prompt end, at which a GDN state is saved, or 0.
int Scheduler::next_checkpoint(const Sequence& s) const {
    const int block = engine.prefix_block_tokens;
    const int prompt = s.request.prompt.size();
    for (int boundary = s.position / block + 1; boundary * block < prompt; ++boundary)
        if (keeps_state(s, boundary))
            return boundary * block;
    return 0;
}

void Scheduler::save_prefix(Sequence& s, int boundary, int lookahead, bool states) {
    const int first = engine.has_attention ? 0 : 1;
    const int end = states ? int(groups.size()) : 1;
    const auto& key = s.prefix_keys[--boundary];
    // Hold the matching siblings while filling gaps, including groups later in the loop.
    // Only the attention interval depends on the shifted MTP token.
    const int guard = mtp_depth ? lookahead : -1;
    std::vector<std::optional<CacheGroup::Iterator>> saved(groups.size());
    for (int g = first; g < end; ++g) {
        saved[g] = groups[g].find(*key, g == 0 ? guard : -1);
        if (saved[g]) {
            retain_block((*saved[g])->block_id);
            groups[g].touch(*saved[g]);
        }
    }
    for (int g = first; g < end; ++g) {
        if (saved[g])
            continue;
        auto& group = groups[g];
        int id;
        if (g == 0) {
            id = s.blocks[boundary];
            retain_block(id);
        } else {
            // Every idle block, cached or not, sits in the one free queue. Allocation takes
            // the least recently released one, whichever group it held.
            if (!free_count)
                continue;
            id = allocate_block();
            engine.transfer_gdn_state(s.slot, g - 1, id, true);
        }
        group.lru.push_back({key, g, g == 0 ? guard : -1, id});
        auto it = std::prev(group.lru.end());
        group.index.emplace(key->hash, it);
        assert(pool[id].refs > 0 && !pool[id].cached);
        pool[id].cached = it;
        saved[g] = it;
    }
    for (const auto& hit : saved)
        if (hit)
            release_block((*hit)->block_id);
}

json Scheduler::prefix_stats() const {
    std::vector<size_t> gdn_blocks;
    std::vector<long long> gdn_evictions;
    long long evictions = groups[0].evictions;
    for (size_t g = 1; g < groups.size(); ++g) {
        gdn_blocks.push_back(groups[g].lru.size());
        gdn_evictions.push_back(groups[g].evictions);
        evictions += groups[g].evictions;
    }
    // Keep the worker's "entries" gauge in units of reusable prefix boundaries.
    // A resident tail alone does not imply that its attention ancestors survived.
    size_t entries = 0;
    std::unordered_map<const PrefixKey*, bool> ancestors_cached;
    std::vector<const PrefixKey*> path;
    for (const auto& item : groups[engine.gdn_groups ? 1 : 0].lru) {
        bool complete = true;
        for (size_t g = 2; complete && g < groups.size(); ++g)
            complete = groups[g].find(*item.key).has_value();
        if (engine.has_attention && complete) {
            complete = groups[0].find(*item.key).has_value();
            path.clear();
            for (auto key = item.key.get(); complete && key->parent; key = key->parent.get()) {
                if (auto known = ancestors_cached.find(key); known != ancestors_cached.end()) {
                    complete = known->second;
                    break;
                }
                path.push_back(key);
                const int guard = mtp_depth ? key->tokens.front() : -1;
                complete = groups[0].find(*key->parent, guard).has_value();
            }
            for (auto key : path)
                ancestors_cached.emplace(key, complete);
        }
        entries += complete;
    }
    return {{"pool_blocks", pool_size},
            {"retention", all_boundaries ? "all" : "sparse"},
            {"block_tokens", engine.prefix_block_tokens},
            {"entries", entries},
            {"hits", cache_hits},
            {"cached_tokens", cached_tokens},
            {"evictions", evictions},
            {"attention_blocks", groups[0].lru.size()},
            {"gdn_blocks", gdn_blocks},
            {"attention_evictions", groups[0].evictions},
            {"gdn_evictions", gdn_evictions}};
}

bool Scheduler::contains(const json& id) const {
    const auto matches = [&](const Sequence& s) { return s.request.id == id; };
    return std::any_of(active.begin(), active.end(), matches) ||
           std::any_of(suspended.begin(), suspended.end(), matches);
}

bool Scheduler::cancel(const json& id) {
    const auto matches = [&](const Sequence& s) { return s.request.id == id; };
    auto it = std::find_if(active.begin(), active.end(), matches);
    if (it != active.end()) {
        release(it);
        return true;
    }
    it = std::find_if(suspended.begin(), suspended.end(), matches);
    if (it == suspended.end())
        return false;
    suspended.erase(it);
    return true;
}

static Sample output_sample(const Request& r, int row, size_t index) {
    return {row, r.temperature, r.seed + 0x9e3779b97f4a7c15ULL * (index + 1)};
}

bool Scheduler::defer_prefill(int decode_rows) {
    constexpr int max_delay = 2;
    if (!prefill_batch_min || !decode_rows || deferred_prefill_steps == max_delay) {
        deferred_prefill_steps = 0;
        return false;
    }

    const int threshold = std::min(prefill_batch_min, max_rows - decode_rows);
    int prompts = 0;
    for (const auto& sequence : active) {
        prompts += std::max(0, sequence.prefill_end() - sequence.position);
        if (prompts >= threshold)
            break;
    }
    if (prompts > 0 && prompts < threshold) {
        ++deferred_prefill_steps;
        return true;
    }
    deferred_prefill_steps = 0;
    return false;
}

// The current step already advanced positions by its prefill length or one
// anchor. Build the next layout assuming one emitted token per sampled slot.
// Never reserve pages, advance positions or change deferral state in preview.
void Scheduler::plan_next(const ScheduledBatch& current) {
    plan.reset();
    if (!pipeline || !suspended.empty() || current.batch.segments.size() != active.size())
        return;
    for (const auto& s : active) {
        if (s.replay_until > s.position || (prefill_batch_min && s.position < s.prefill_end()) ||
            (s.position >= s.prefill_end() && int(s.generated.size()) + 1 >= s.request.limit))
            return;
    }
    plan = build_batch(true);
    ++plans_built;
}

// Admissions, cancellation and EOS discard the plan via admit/release. Validate
// every segment before mutating the pool. Clipping or pressure uses the normal
// scheduler, including its preemption policy.
bool Scheduler::commit_plan() {
    auto& b = plan->batch;
    int available = free_count;
    for (size_t i = 0; i < b.segments.size(); ++i) {
        const auto& seg = b.segments[i];
        const auto& s = *plan->owners[i];
        if (seg.first < b.decode_rows) {
            const int actual = std::min({1 + int(s.drafts.size()), max_rows - seg.first,
                                         s.request.limit - int(s.generated.size())});
            if (!s.device_anchor || actual != seg.length)
                return false;
        }
        if (engine.has_attention) {
            int needed = engine.blocks_for_tokens(s.position + seg.length);
            available -= std::max(0, needed - int(s.blocks.size()));
            if (available < 0)
                return false;
        }
    }
    b.replay_drafts = false;
    for (size_t i = 0; i < b.segments.size(); ++i) {
        auto& seg = b.segments[i];
        auto& s = *plan->owners[i];
        map_rows(s, s.position, seg.length);
        if (seg.first >= b.decode_rows) {
            s.position += seg.length;
            continue;
        }
        // A rejection changes the accepted prefix, absolute positions, RNG
        // indices and which of the two GDN journal ranges may be overwritten.
        const int base = 2 * mtp_depth * s.slot;
        seg.accepted_journal = s.accepted_journal;
        seg.accepted_drafts = s.accepted_drafts;
        b.replay_drafts |= s.accepted_drafts > 0;
        if (seg.length > 1)
            seg.draft = base + (s.accepted_journal == base ? mtp_depth : 0);
        if (seg.position != s.position) {
            seg.position = s.position;
            for (int j = 0; j < seg.length; ++j) {
                int row = seg.first + j;
                b.rows[row].pos = s.position + j;
                b.samples[row] = output_sample(s.request, row, s.generated.size() + j);
            }
        }
        ++s.position;
    }
    deferred_prefill_steps = 0;
    return true;
}

ScheduledBatch Scheduler::next_batch() {
    if (plan) {
        if (commit_plan()) {
            ++plans_used;
            auto step = std::move(*plan);
            plan.reset();
            return step;
        }
        plan.reset();
    }
    resume_waiting();
    for (;;) {
        auto step = build_batch();
        if (!step.batch.rows.empty() || active.empty())
            return step;
        // A lone validated request fits the whole pool. With multiple blocked streams, no
        // row or journal has been scheduled yet, so releasing a slot here is safe.
        if (active.size() == 1)
            throw std::logic_error("a single request cannot progress in the KV pool");
        preempt_youngest();
    }
}

ScheduledBatch Scheduler::build_batch(bool preview) {
    ScheduledBatch step;
    auto& b = step.batch;
    for (bool decode : {true, false}) {
        // A partially filled mixed batch rereads the model weights. While decode can
        // make progress, wait for more prompt rows, bounded by two scheduling steps.
        if (!preview && !decode && defer_prefill(b.decode_rows))
            break;
        for (auto it = active.begin(); it != active.end(); ++it) {
            if (int(b.rows.size()) == max_rows)
                break;

            const int end = it->prefill_end();
            if (decode != ((preview || !it->generated.empty()) && it->position >= end))
                continue;

            const auto& r = it->request;
            int first = b.rows.size();
            int prompt = r.prompt.size();
            const int generated = int(it->generated.size()) + int(preview && decode);
            const int drafts = preview ? mtp_depth : int(it->drafts.size());
            int n = decode ? std::min({1 + drafts, max_rows - first, r.limit - generated})
                           : std::min(max_rows - first, end - it->position);
            // A chunk stops where a GDN state is saved. KV blocks it crosses are cached after it.
            const bool caching = it->generated.empty() && engine.prefix_cache && !decode;
            if (caching)
                if (const int checkpoint = next_checkpoint(*it))
                    n = std::min(n, checkpoint - it->position);
            if (!preview)
                n = map_rows(*it, it->position, n);
            if (!n)
                continue;
            if (caching)
                step.prefills.emplace_back(it, it->position);
            // Each slot has two journal ranges. Replay the accepted prefix from the previous
            // step while writing tentative updates to the other range. If the request does not
            // fit in this step, its journal is kept until it is scheduled again.
            const int base = 2 * mtp_depth * it->slot;
            const int journal = decode && n > 1
                                    ? base + (it->accepted_journal == base ? mtp_depth : 0)
                                    : -1;
            b.replay_drafts |= it->accepted_drafts > 0;
            b.segments.push_back({first, n, it->slot, it->position, journal, it->accepted_journal,
                                  it->accepted_drafts});
            if (mtp_depth || preview)
                step.owners.push_back(it);
            if (decode) {
                const bool device = preview || it->device_anchor;
                int anchor = device ? ~0 : it->input_at(it->position);
                for (int j = 0; j < n; ++j) {
                    int token = device ? ~j : (j ? it->drafts[j - 1] : anchor);
                    b.rows.push_back({token, it->slot, it->position + j});
                    b.samples.push_back(output_sample(r, first + j, generated + j));
                    step.sampled.push_back(it);
                }
                b.decode_rows += n;
                b.draft_rows += n - 1;
                if (!preview)
                    ++it->position;
            } else {
                if (!preview)
                    recomputed_tokens += std::clamp(it->replay_until - it->position, 0, n);
                for (int j = 0; j < n; ++j)
                    b.rows.push_back({it->input_at(it->position + j), it->slot, it->position + j});
                int after = it->position + n;
                if (!preview)
                    it->position = after;
                if (it->generated.empty() && after == prompt) {
                    b.samples.push_back(output_sample(r, first + n - 1, 0));
                    step.sampled.push_back(it);
                }
            }
        }
    }

    return step;
}

void Scheduler::finish_step(ScheduledBatch& step, std::vector<int>& tokens,
                            std::vector<float>* logits, const Config& c, bool ignore_eos,
                            MtpStepTiming* timing) {
    finish_mtp(step, tokens, logits, c, ignore_eos, timing);
    if (pipeline)
        for (auto it : step.sampled)
            it->device_anchor = true;
    const auto prefix_start = std::chrono::steady_clock::now();
    const int block = engine.prefix_block_tokens;
    for (auto [it, start] : step.prefills) {
        const auto& prompt = it->request.prompt;
        for (int b = start / block + 1; b * block <= it->position && b * block < int(prompt.size());
             ++b)
            save_prefix(*it, b, prompt[b * block],
                        b * block == it->position && keeps_state(*it, b));
    }
    if (engine.prefix_cache) {
        // An aligned end is also reusable by longer prompts. The draft head paired the last
        // target hidden row with the first sampled token, which becomes its lookahead guard.
        for (size_t i = 0; i < step.sampled.size(); ++i) {
            auto& s = *step.sampled[i];
            if (s.generated.empty() && s.position % block == 0)
                save_prefix(s, s.position / block, tokens[i], true);
        }
    }
    if (mtp_depth) {
        const double prefix_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - prefix_start).count();
        post_draft_seconds += prefix_sec;
        if (timing)
            timing->post_draft_ms += prefix_sec * 1000.0;
    }
}

void Scheduler::finish_mtp(ScheduledBatch& step, std::vector<int>& tokens,
                           std::vector<float>* logits, const Config& c, bool ignore_eos,
                           MtpStepTiming* timing) {
    if (!mtp_depth)
        return;
    using Clock = std::chrono::steady_clock;
    const auto match_start = Clock::now();
    QWEN_NVTX_SCOPE("finish_mtp");
    struct DraftRequest {
        SequenceIterator it;
        int depth, output_index;
    };
    std::vector<DraftRequest> next;
    std::vector<Row> rows;
    std::vector<int> source, keep;
    std::vector<Sample> selections;
    int sample = 0;
    for (size_t i = 0; i < step.batch.segments.size(); ++i) {
        auto it = step.owners[i];
        const Segment& s = step.batch.segments[i];
        const auto& r = it->request;
        bool decode = s.first < step.batch.decode_rows;
        int count =
            decode ? s.length : int(it->generated.empty() && it->position == int(r.prompt.size()));
        bool eos = false;
        int emitted = 0;
        if (s.draft >= 0) {
            ++verification_rounds;
            for (int j = 0; j < count - 1; ++j)
                ++proposed[j];
        }
        for (int j = 0; j < count; ++j) {
            int token = tokens[sample + j];
            keep.push_back(sample + j);
            ++emitted;
            eos = !ignore_eos && std::find(c.eos.begin(), c.eos.end(), token) != c.eos.end();
            if (j + 1 < count) {
                ++eligible[j];
                if (pipeline ? !step.matches.at(sample + j) : token != it->drafts[j])
                    break;
                ++accepted[j];
            }
            if (eos)
                break;
        }
        it->accepted_drafts = decode ? emitted - 1 : 0;
        it->accepted_journal = it->accepted_drafts ? s.draft : -1;
        it->position += it->accepted_drafts;
        it->drafts.clear();
        int out_index = int(it->generated.size()) + emitted;
        int depth = std::min(mtp_depth, r.limit - out_index - 1);
        const bool propose = !eos && depth > 0 && r.teacher.empty();
        // Cached KV blocks include the draft head's rows. The last prompt chunk crosses a
        // block boundary when sparse retention does not cut it there.
        const int block = engine.prefix_block_tokens;
        const bool cache_draft_kv =
            engine.prefix_cache && !decode &&
            (!emitted || it->position % block == 0 ||
             (s.position + s.length - 1) / block > s.position / block);
        if (propose || cache_draft_kv) {
            // Pair each confirmed hidden h[t] with the *next* real token. This also fills
            // the draft head's own KV cache across partial and mixed prompt batches.
            int confirmed = decode ? emitted : s.length;
            for (int j = 0; j < confirmed; ++j) {
                int pos = s.position + j;
                int shifted;
                if (!decode && pos + 1 < int(r.prompt.size() + it->generated.size()))
                    shifted = it->input_at(pos + 1);
                else {
                    const int index = sample + (decode ? j : 0);
                    shifted = pipeline ? ~index : tokens[index];
                }
                rows.push_back({shifted, s.slot, pos});
                source.push_back(s.first + j);
            }
            if (emitted && propose) {
                // The first draft reads the last confirmed hidden row. Each subsequent draft
                // writes one new KV position, possibly across a group block boundary.
                depth = map_rows(*it, it->position - 1, depth);
                selections.push_back(output_sample(r, int(rows.size()) - 1, out_index));
                next.push_back({it, depth, out_index});
            }
        }
        sample += count;
    }
    const double match_sec = std::chrono::duration<double>(Clock::now() - match_start).count();
    cpu_match_seconds += match_sec;
    if (timing) {
        timing->cpu_match_ms += match_sec * 1000.0;
        timing->emitted = int(keep.size());
    }
    for (int d = 0; !rows.empty(); ++d) {
        const GraphStats g0 = engine.graph_stats();
        const auto draft_start = Clock::now();
        std::vector<int> ids;
        {
#ifdef QWEN_NVTX
            static constexpr std::array<const char*, max_mtp_depth> names = {
                "draft[0]", "draft[1]", "draft[2]", "draft[3]",
                "draft[4]", "draft[5]", "draft[6]", "draft[7]"};
            QWEN_NVTX_SCOPE(d < max_mtp_depth ? names[d] : "draft[n]");
#endif
            ids = engine.draft(rows, source, selections, d == 0, pipeline ? d : -1);
        }
        const auto draft_end = Clock::now();
        const GraphStats g1 = engine.graph_stats();
        const double draft_sec = std::chrono::duration<double>(draft_end - draft_start).count();
        const long long cap_delta = static_cast<long long>(g1.captures - g0.captures);
        const long long rep_delta = static_cast<long long>(g1.replays - g0.replays);
        const long long dir_delta = (cap_delta == 0 && rep_delta == 0) ? 1 : 0;
        if (d < int(draft_seconds.size())) {
            draft_seconds[d] += draft_sec;
            ++draft_calls[d];
            draft_rows_total[d] += int(rows.size());
            draft_direct[d] += dir_delta;
            draft_captures[d] += cap_delta;
            draft_replays[d] += rep_delta;
        }
        if (timing && d < max_mtp_depth) {
            timing->draft_ms[d] = draft_sec * 1000.0;
            timing->draft_rows[d] = int(rows.size());
            timing->draft_seqs[d] = int(selections.size());
            timing->draft_direct[d] = int(dir_delta);
            timing->draft_captures[d] = int(cap_delta);
        }
        std::vector<Row> more;
        std::vector<int> indices;
        std::vector<Sample> pick;
        std::vector<DraftRequest> continuing;
        for (size_t i = 0; i < next.size(); ++i) {
            auto entry = next[i];
            int token = pipeline ? ~(d + 1) : ids.at(i);
            entry.it->drafts.push_back(token);
            if (d + 1 == entry.depth)
                continue;
            int last = selections[i].row;
            more.push_back({token, entry.it->slot, rows[last].pos + 1});
            indices.push_back(last);
            pick.push_back(
                output_sample(entry.it->request, int(more.size()) - 1, entry.output_index + d + 1));
            continuing.push_back(entry);
        }
        rows.swap(more);
        source.swap(indices);
        selections.swap(pick);
        next.swap(continuing);
        const double prep_sec = std::chrono::duration<double>(Clock::now() - draft_end).count();
        cpu_match_seconds += prep_sec;
        if (timing)
            timing->cpu_match_ms += prep_sec * 1000.0;
    }
    const auto post_start = Clock::now();
    // Discard target samples beyond the first rejection before emitting or releasing any slot.
    for (size_t i = 0; i < keep.size(); ++i) {
        size_t j = keep[i];
        if (i != j) {
            tokens[i] = tokens[j];
            step.sampled[i] = step.sampled[j];
            if (logits)
                std::copy_n(logits->data() + j * c.vocab, c.vocab, logits->data() + i * c.vocab);
        }
    }
    tokens.resize(keep.size());
    step.sampled.resize(keep.size());
    if (logits)
        logits->resize(keep.size() * c.vocab);
    const double post_sec = std::chrono::duration<double>(Clock::now() - post_start).count();
    post_draft_seconds += post_sec;
    if (timing)
        timing->post_draft_ms += post_sec * 1000.0;
}
