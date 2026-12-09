#include "scheduler.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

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

bool PrefixKey::matches(const std::vector<int>& prompt, int end) const {
    for (auto node = this; node; node = node->parent.get()) {
        end -= int(node->tokens.size());
        if (end < 0 || !std::equal(node->tokens.begin(), node->tokens.end(), prompt.begin() + end))
            return false;
    }
    return end == 0;
}

const char* Sequence::finish_reason(const Config& c, bool ignore_eos) const {
    if (!ignore_eos && std::find(c.eos.begin(), c.eos.end(), generated.back()) != c.eos.end())
        return "eos";

    if (int(generated.size()) == request.limit)
        return "length";

    return nullptr;
}

Scheduler::Scheduler(Engine& engine, int max_rows, int mtp_depth, int prefill_batch_min)
    : engine(engine), max_rows(max_rows), mtp_depth(mtp_depth),
      prefill_batch_min(prefill_batch_min), slots(engine.slots),
      blocks(engine.pages / engine.page_group), block_refs(blocks.size()),
      free_states(engine.prefix_entries), proposed(std::max(3, mtp_depth)),
      accepted(proposed.size()), eligible(proposed.size()) {
    std::iota(slots.rbegin(), slots.rend(), 0);
    std::iota(blocks.rbegin(), blocks.rend(), 0);
    std::iota(free_states.rbegin(), free_states.rend(), engine.slots);
}

int Scheduler::required_pages(const Request& r) {
    int length = int(r.prompt.size()) + r.limit - 1;
    return (length + page_size - 1) / page_size;
}

int Scheduler::required_blocks(const Request& r) const {
    return (required_pages(r) + engine.page_group - 1) / engine.page_group;
}

Scheduler::PrefixIterator Scheduler::lookup_prefix(const Sequence& s, int length, int lookahead) {
    const auto hash = s.prefix_hashes[length / engine.prefix_block_tokens - 1];
    const auto range = prefix_index.equal_range(hash);
    for (auto entry = range.first; entry != range.second; ++entry) {
        auto it = entry->second;
        if (it->length == length && (!mtp_depth || it->lookahead == lookahead) &&
            it->key->matches(s.request.prompt, length))
            return it;
    }
    return prefixes.end();
}

void Scheduler::release_blocks(const std::vector<int>& pages) {
    for (size_t i = 0; i < pages.size(); i += engine.page_group) {
        const int block = pages[i] / engine.page_group;
        if (--block_refs[block] == 0)
            blocks.push_back(block);
    }
}

void Scheduler::evict(PrefixIterator it) {
    const auto range = prefix_index.equal_range(it->hash);
    auto entry =
        std::find_if(range.first, range.second, [&](const auto& e) { return e.second == it; });
    prefix_index.erase(entry);
    release_blocks(it->pages);
    free_states.push_back(it->state);
    prefixes.erase(it);
    ++cache_evictions;
}

int Scheduler::map_rows(Sequence& s, int position, int count) {
    const int group = engine.page_group, block_tokens = page_size * group;
    const int held = int(s.pages.size()) / group;
    const int needed = (position + count + block_tokens - 1) / block_tokens - held;
    if (needed <= 0)
        return count;

    while (int(blocks.size()) < needed && !prefixes.empty())
        evict(prefixes.begin());
    const int extra = std::min(needed, int(blocks.size()));
    if (extra) {
        const size_t first = s.pages.size();
        for (int b = 0; b < extra; ++b) {
            const int block = blocks.back();
            blocks.pop_back();
            ++block_refs[block];
            for (int i = 0; i < group; ++i)
                s.pages.push_back(block * group + i);
        }
        engine.map_pages(s.slot, s.pages, first);
    }
    return std::min(count, (held + extra) * block_tokens - position);
}

bool Scheduler::can_admit(const Request& r) const {
    return suspended.empty() && !slots.empty() && required_blocks(r) <= int(block_refs.size()) &&
           (!blocks.empty() || !prefixes.empty() || active.empty());
}

int Scheduler::start_slot(Sequence& s) {
    s.slot = slots.back();
    slots.pop_back();
    const int block = engine.prefix_block_tokens;
    // A new request must execute its last prompt row. A resumed decode already has that output.
    const int prompt = s.request.prompt.size();
    const int last = prompt - int(s.generated.empty());
    for (int i = std::min(int(s.prefix_hashes.size()), last / block); i > 0; --i) {
        const int length = i * block;
        auto match = lookup_prefix(s, length, s.input_at(length));
        if (match == prefixes.end())
            continue;
        s.position = length;
        s.pages = match->pages;
        s.prefix_key = match->key;
        for (size_t j = 0; j < s.pages.size(); j += engine.page_group)
            ++block_refs[s.pages[j] / engine.page_group];
        engine.map_pages(s.slot, s.pages);
        engine.copy_prefix_state(match->state, s.slot);
        prefixes.splice(prefixes.end(), prefixes, match);
        break;
    }
    return s.position;
}

int Scheduler::admit(Request r, int index) {
    auto& s = active.emplace_back();
    s.request = std::move(r);
    s.index = index;
    if (engine.prefix_entries) {
        const auto& prompt = s.request.prompt;
        const size_t block = engine.prefix_block_tokens;
        uint64_t hash = 14695981039346656037ULL;
        for (size_t end = block; end <= prompt.size(); end += block) {
            // Fold each complete block's token IDs into its parent's hash. A hit also checks
            // the original tokens and, when MTP is enabled, the draft KV lookahead.
            for (size_t j = end - block; j < end; ++j)
                hash = (hash ^ uint32_t(prompt[j])) * 1099511628211ULL;
            s.prefix_hashes.push_back(hash);
        }
    }
    const int position = start_slot(s);
    cached_tokens += position;
    cache_hits += position != 0;
    return position;
}

void Scheduler::free_slot(Sequence& s) {
    release_blocks(s.pages);
    s.pages.clear();
    slots.push_back(s.slot);
    s.slot = -1;
}

void Scheduler::release(SequenceIterator it) {
    free_slot(*it);
    active.erase(it);
}

void Scheduler::preempt_youngest() {
    auto it = std::prev(active.end());
    free_slot(*it);
    it->replay_until = std::max(it->replay_until, it->position);
    it->position = 0;
    it->accepted_journal = -1;
    it->accepted_drafts = 0;
    it->drafts.clear();
    it->prefix_key.reset();
    // Victims come off the back, so putting each at the front preserves their admission order.
    suspended.splice(suspended.begin(), active, it);
    ++preemptions;
}

void Scheduler::resume_waiting() {
    if (suspended.empty())
        return;
    // Do not spend the pages just reclaimed on the same replay. Admit suspended work first
    // once its full context fits alongside the remaining residents, or immediately when alone.
    long long budget = block_refs.size();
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

void Scheduler::save_prefix(Sequence& s, int lookahead) {
    const int block = engine.prefix_block_tokens;
    auto existing = lookup_prefix(s, s.position, lookahead);
    if (existing != prefixes.end()) {
        s.prefix_key = existing->key;
        prefixes.splice(prefixes.end(), prefixes, existing);
        return;
    }
    if (free_states.empty())
        evict(prefixes.begin());
    const int state = free_states.back();
    free_states.pop_back();
    const int pages = s.position / page_size;
    const auto end = s.request.prompt.begin() + s.position;
    s.prefix_key = std::make_shared<PrefixKey>(PrefixKey{s.prefix_key, {end - block, end}});
    const auto hash = s.prefix_hashes[s.position / block - 1];
    engine.copy_prefix_state(s.slot, state);
    prefixes.push_back({state,
                        s.position,
                        lookahead,
                        hash,
                        s.prefix_key,
                        {s.pages.begin(), s.pages.begin() + pages}});
    prefix_index.emplace(hash, std::prev(prefixes.end()));
    for (int i = 0; i < pages; i += engine.page_group)
        ++block_refs[s.pages[i] / engine.page_group];
}

json Scheduler::prefix_stats() const {
    return {{"capacity", engine.prefix_entries}, {"block_tokens", engine.prefix_block_tokens},
            {"entries", prefixes.size()},        {"hits", cache_hits},
            {"cached_tokens", cached_tokens},    {"evictions", cache_evictions}};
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

ScheduledBatch Scheduler::next_batch() {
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

ScheduledBatch Scheduler::build_batch() {
    ScheduledBatch step;
    auto& b = step.batch;
    for (bool decode : {true, false}) {
        // A partially filled mixed batch rereads the model weights. While decode can
        // make progress, wait for more prompt rows, bounded by two scheduling steps.
        if (!decode && defer_prefill(b.decode_rows))
            break;
        for (auto it = active.begin(); it != active.end(); ++it) {
            if (int(b.rows.size()) == max_rows)
                break;

            const int end = it->prefill_end();
            if (decode != (!it->generated.empty() && it->position >= end))
                continue;

            const auto& r = it->request;
            int first = b.rows.size();
            int prompt = r.prompt.size();
            int n = decode ? std::min({1 + int(it->drafts.size()), max_rows - first,
                                       r.limit - int(it->generated.size())})
                           : std::min(max_rows - first, end - it->position);
            int checkpoint = 0;
            if (it->generated.empty() && engine.prefix_entries) {
                const int block = engine.prefix_block_tokens;
                const int distance = block - it->position % block;
                if (distance < prompt - it->position) {
                    checkpoint = it->position + distance;
                    n = std::min(n, distance);
                }
            }
            n = map_rows(*it, it->position, n);
            if (!n)
                continue;
            if (it->position + n == checkpoint)
                step.checkpoints.push_back(it);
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
            if (mtp_depth)
                step.owners.push_back(it);
            if (decode) {
                int anchor = it->input_at(it->position);
                for (int j = 0; j < n; ++j) {
                    b.rows.push_back({j ? it->drafts[j - 1] : anchor, it->slot, it->position + j});
                    b.samples.push_back(output_sample(r, first + j, it->generated.size() + j));
                    step.sampled.push_back(it);
                }
                b.decode_rows += n;
                b.draft_rows += n - 1;
                ++it->position;
            } else {
                recomputed_tokens += std::clamp(it->replay_until - it->position, 0, n);
                for (int j = 0; j < n; ++j)
                    b.rows.push_back({it->input_at(it->position + j), it->slot, it->position + j});
                it->position += n;
                if (it->generated.empty() && it->position == prompt) {
                    b.samples.push_back(output_sample(r, first + n - 1, 0));
                    step.sampled.push_back(it);
                }
            }
        }
    }

    return step;
}

void Scheduler::finish_step(ScheduledBatch& step, std::vector<int>& tokens,
                            std::vector<float>* logits, const Config& c, bool ignore_eos) {
    finish_mtp(step, tokens, logits, c, ignore_eos);
    for (auto it : step.checkpoints)
        save_prefix(*it, it->request.prompt[it->position]);
    if (engine.prefix_entries) {
        // An aligned end is also reusable by longer prompts. The draft head paired the last
        // target hidden row with the first sampled token, which becomes its lookahead guard.
        const int block = engine.prefix_block_tokens;
        for (size_t i = 0; i < step.sampled.size(); ++i) {
            auto& s = *step.sampled[i];
            if (s.generated.empty() && s.position % block == 0)
                save_prefix(s, tokens[i]);
        }
    }
}

void Scheduler::finish_mtp(ScheduledBatch& step, std::vector<int>& tokens,
                           std::vector<float>* logits, const Config& c, bool ignore_eos) {
    if (!mtp_depth)
        return;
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
                if (token != it->drafts[j])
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
        const bool cache_draft_kv = engine.prefix_entries && !decode &&
                                    (!emitted || it->position % engine.prefix_block_tokens == 0);
        if (propose || cache_draft_kv) {
            // Pair each confirmed hidden h[t] with the *next* real token. This also fills
            // the draft head's own KV cache across partial and mixed prompt batches.
            int confirmed = decode ? emitted : s.length;
            for (int j = 0; j < confirmed; ++j) {
                int pos = s.position + j;
                int shifted = decode ? tokens[sample + j]
                                     : (pos + 1 < int(r.prompt.size() + it->generated.size())
                                            ? it->input_at(pos + 1)
                                            : tokens[sample]);
                rows.push_back({shifted, s.slot, pos});
                source.push_back(s.first + j);
            }
            if (emitted && propose) {
                // The first draft reads the last confirmed hidden row. Each subsequent draft
                // writes one new KV position, possibly across a physical block boundary.
                depth = map_rows(*it, it->position - 1, depth);
                selections.push_back(output_sample(r, int(rows.size()) - 1, out_index));
                next.push_back({it, depth, out_index});
            }
        }
        sample += count;
    }
    for (int d = 0; !rows.empty(); ++d) {
        auto ids = engine.draft(rows, source, selections, d == 0);
        std::vector<Row> more;
        std::vector<int> indices;
        std::vector<Sample> pick;
        std::vector<DraftRequest> continuing;
        for (size_t i = 0; i < ids.size(); ++i) {
            auto entry = next[i];
            entry.it->drafts.push_back(ids[i]);
            if (d + 1 == entry.depth)
                continue;
            int last = selections[i].row;
            more.push_back({ids[i], entry.it->slot, rows[last].pos + 1});
            indices.push_back(last);
            pick.push_back(
                output_sample(entry.it->request, int(more.size()) - 1, entry.output_index + d + 1));
            continuing.push_back(entry);
        }
        rows.swap(more);
        source.swap(indices);
        selections.swap(pick);
        next.swap(continuing);
    }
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
}
