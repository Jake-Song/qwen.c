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

Scheduler::PrefixIterator Scheduler::find_prefix(const Request& r) {
    auto best = prefixes.end();
    for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
        // Leave at least one row to compute the logits for this request's first output.
        if (it->length >= int(r.prompt.size()) ||
            (best != prefixes.end() && it->length <= best->length))
            continue;
        if (mtp_depth && it->lookahead != r.prompt[it->length])
            continue;
        if (std::equal(it->key.begin(), it->key.end(), r.prompt.begin()))
            best = it;
    }
    return best;
}

void Scheduler::release_blocks(const std::vector<int>& pages) {
    for (size_t i = 0; i < pages.size(); i += engine.page_group) {
        const int block = pages[i] / engine.page_group;
        if (--block_refs[block] == 0)
            blocks.push_back(block);
    }
}

void Scheduler::evict(PrefixIterator it) {
    release_blocks(it->pages);
    free_states.push_back(it->state);
    prefixes.erase(it);
    ++cache_evictions;
}

bool Scheduler::can_admit(const Request& r) {
    if (slots.empty())
        return false;
    int needed = required_blocks(r);
    if (needed <= int(blocks.size()))
        return true;
    auto match = find_prefix(r);
    if (match != prefixes.end())
        needed -= int(match->pages.size()) / engine.page_group;
    // Reclaim cache-only pages before queueing. Even an evicted prefix's pages remain pinned
    // while a reader is active. Keep the candidate whose pages this request will use.
    while (needed > int(blocks.size())) {
        auto victim = prefixes.begin();
        if (victim == match && victim != prefixes.end())
            ++victim;
        if (victim == prefixes.end())
            return false;
        evict(victim);
    }
    return true;
}

int Scheduler::admit(Request r, int index) {
    const int needed = required_blocks(r), group = engine.page_group;
    const int slot = slots.back();
    std::vector<int> reserved;
    reserved.reserve(needed * group);
    auto match = find_prefix(r);
    int position = 0;
    if (match != prefixes.end()) {
        position = match->length;
        reserved = match->pages;
        for (size_t i = 0; i < reserved.size(); i += group)
            ++block_refs[reserved[i] / group];
        prefixes.splice(prefixes.end(), prefixes, match);
        cached_tokens += position;
        ++cache_hits;
    }

    const int private_blocks = needed - int(reserved.size()) / group;
    for (auto it = blocks.end() - private_blocks; it != blocks.end(); ++it) {
        ++block_refs[*it];
        for (int i = 0; i < group; ++i)
            reserved.push_back(*it * group + i);
    }
    blocks.resize(blocks.size() - private_blocks);
    engine.map_pages(slot, reserved);
    if (position)
        engine.copy_prefix_state(match->state, slot);
    active.push_back({std::move(r), index, slot, position, std::move(reserved), {}, 0, {}});
    slots.pop_back();
    return position;
}

void Scheduler::release(SequenceIterator it) {
    slots.push_back(it->slot);
    release_blocks(it->pages);
    active.erase(it);
}

void Scheduler::save_prefix(const Sequence& s, int lookahead) {
    // Draft KV at position p uses hidden[p] and embedding[token[p+1]]. Match that extra token,
    // even though the next target step still starts at s.position.
    const auto& prompt = s.request.prompt;
    for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
        if (it->length == s.position && (!mtp_depth || it->lookahead == lookahead) &&
            std::equal(it->key.begin(), it->key.end(), prompt.begin())) {
            prefixes.splice(prefixes.end(), prefixes, it);
            return;
        }
    }
    if (free_states.empty())
        evict(prefixes.begin());
    const int state = free_states.back();
    free_states.pop_back();
    const int pages = s.position / page_size;
    engine.copy_prefix_state(s.slot, state);
    prefixes.push_back({state,
                        s.position,
                        lookahead,
                        {prompt.begin(), prompt.begin() + s.position},
                        {s.pages.begin(), s.pages.begin() + pages}});
    for (int i = 0; i < pages; i += engine.page_group)
        ++block_refs[s.pages[i] / engine.page_group];
}

json Scheduler::prefix_stats() const {
    return {{"capacity", engine.prefix_entries},
            {"entries", prefixes.size()},
            {"hits", cache_hits},
            {"cached_tokens", cached_tokens},
            {"evictions", cache_evictions}};
}

bool Scheduler::contains(const json& id) const {
    return std::any_of(active.begin(), active.end(),
                       [&](const Sequence& s) { return s.request.id == id; });
}

bool Scheduler::cancel(const json& id) {
    auto it = std::find_if(active.begin(), active.end(),
                           [&](const Sequence& s) { return s.request.id == id; });
    if (it == active.end())
        return false;
    release(it);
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
        if (sequence.generated.empty())
            prompts += int(sequence.request.prompt.size()) - sequence.position;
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
    ScheduledBatch step;
    auto& b = step.batch;
    // Requests have at least one generated ID exactly when they have reached decode.
    // Sampling happens after both passes, so a request finishing prefill is visited once.
    for (bool decode : {true, false}) {
        // A partially filled mixed batch rereads the model weights. While decode can
        // make progress, wait for more prompt rows, bounded by two scheduling steps.
        if (!decode && defer_prefill(b.decode_rows))
            break;
        for (auto it = active.begin(); it != active.end(); ++it) {
            if (int(b.rows.size()) == max_rows)
                break;

            const bool has_output = !it->generated.empty();
            if (decode != has_output)
                continue;

            const auto& r = it->request;
            int first = b.rows.size();
            int prompt = r.prompt.size();
            int n = decode ? std::min({1 + int(it->drafts.size()), max_rows - first,
                                       r.limit - int(it->generated.size())})
                           : std::min(max_rows - first, prompt - it->position);
            if (!decode && engine.prefix_entries) {
                const int block = page_size * engine.page_group;
                const int tail = (prompt - 1) / block * block;
                if (it->position < tail) {
                    // Keep the first block, periodic checkpoints, and the final complete block
                    // before the sampling row. Never share a block that subsequent rows can write.
                    const int stride = std::max(1024, block);
                    const int next =
                        it->position < block ? block : (it->position / stride + 1) * stride;
                    const int boundary = std::min(next, tail);
                    n = std::min(n, boundary - it->position);
                    if (it->position + n == boundary)
                        step.checkpoints.push_back(it);
                }
            }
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
                int anchor =
                    r.teacher.empty() ? it->generated.back() : r.teacher[it->generated.size() - 1];
                for (int j = 0; j < n; ++j) {
                    b.rows.push_back({j ? it->drafts[j - 1] : anchor, it->slot, it->position + j});
                    b.samples.push_back(output_sample(r, first + j, it->generated.size() + j));
                    step.sampled.push_back(it);
                }
                b.decode_rows += n;
                b.draft_rows += n - 1;
                ++it->position;
            } else {
                for (int j = 0; j < n; ++j)
                    b.rows.push_back({r.prompt[it->position + j], it->slot, it->position + j});
                it->position += n;
                if (it->position == prompt) {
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
        const int block = page_size * engine.page_group;
        for (size_t i = 0; i < step.sampled.size(); ++i) {
            const auto& s = *step.sampled[i];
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
        bool decode = !it->generated.empty();
        int count = decode ? s.length : int(it->position == int(r.prompt.size()));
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
        const bool cache_draft_kv =
            engine.prefix_entries && !decode &&
            (!emitted || it->position % (page_size * engine.page_group) == 0);
        if (propose || cache_draft_kv) {
            // Pair each confirmed hidden h[t] with the *next* real token. This also fills
            // the draft head's own KV cache across partial and mixed prompt batches.
            int confirmed = decode ? emitted : s.length;
            for (int j = 0; j < confirmed; ++j) {
                int pos = s.position + j;
                int shifted =
                    decode ? tokens[sample + j]
                           : (pos + 1 < int(r.prompt.size()) ? r.prompt[pos + 1] : tokens[sample]);
                rows.push_back({shifted, s.slot, pos});
                source.push_back(s.first + j);
            }
            if (emitted && propose) {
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
