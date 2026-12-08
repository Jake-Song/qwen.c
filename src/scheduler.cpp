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

Scheduler::Scheduler(Engine& engine, int max_rows, int mtp_depth, int prefill_batch_min,
                     int prefix_cache_mib, int prefix_cache_block_tokens)
    : engine(engine), max_rows(max_rows), mtp_depth(mtp_depth), prefill_batch_min(prefill_batch_min),
      slots(engine.slots),
      blocks(engine.pages / engine.page_group), cache_budget(size_t(prefix_cache_mib) << 20),
      cache_block(prefix_cache_block_tokens), proposed(std::max(3, mtp_depth)),
      accepted(proposed.size()), eligible(proposed.size()) {
    std::iota(slots.rbegin(), slots.rend(), 0);
    std::iota(blocks.rbegin(), blocks.rend(), 0);
}

int Scheduler::required_pages(const Request& r) {
    int length = int(r.prompt.size()) + r.limit - 1;
    return (length + page_size - 1) / page_size;
}

int Scheduler::required_blocks(const Request& r) const {
    return (required_pages(r) + engine.page_group - 1) / engine.page_group;
}

bool Scheduler::can_admit(const Request& r) const {
    return free_slots() && required_blocks(r) <= int(blocks.size()) + resident_blocks;
}

std::vector<int> Scheduler::take_pages(int needed) {
    const int group = engine.page_group;
    std::vector<int> reserved;
    reserved.reserve(size_t(needed) * group);
    for (auto it = blocks.end() - needed; it != blocks.end(); ++it)
        for (int i = 0; i < group; ++i)
            reserved.push_back(*it * group + i);

    blocks.resize(blocks.size() - needed);
    return reserved;
}

void Scheduler::return_pages(const std::vector<int>& pages) {
    for (size_t i = 0; i < pages.size(); i += engine.page_group)
        blocks.push_back(pages[i] / engine.page_group);
}

void Scheduler::make_resident(CachedPrefix& entry, const Sequence& seq) {
    const int block = page_size * engine.page_group;
    const int needed = (int(entry.tokens.size()) + block - 1) / block;
    if (slots.empty() || needed > int(blocks.size()))
        return;
    entry.pages = take_pages(needed);
    entry.slot = slots.back();
    slots.pop_back();
    engine.copy_prefix(seq.slot, seq.pages, entry.slot, entry.pages, int(entry.tokens.size()));
    ++resident_slots;
    resident_blocks += needed;
}

void Scheduler::drop_resident(CachedPrefix& entry) {
    if (entry.slot < 0)
        return;
    slots.push_back(entry.slot);
    return_pages(entry.pages);
    --resident_slots;
    resident_blocks -= int(entry.pages.size()) / engine.page_group;
    entry.pages.clear();
    entry.slot = -1;
}

void Scheduler::admit(Request r, int index) {
    const int needed = required_blocks(r);
    if (!can_admit(r))
        throw std::logic_error("insufficient request slots or KV pages for admission");
    // Snapshots can occupy idle slots and pages. Live requests reclaim them in LRU order.
    for (auto it = prefixes.rbegin(); slots.empty() || needed > int(blocks.size()); ++it)
        drop_resident(*it);
    const int slot = slots.back();
    slots.pop_back();
    auto reserved = take_pages(needed);
    engine.map_pages(slot, reserved);
    active.push_back({std::move(r), index, slot, 0, std::move(reserved), {}, 0, {}});
    if (cache_budget)
        reuse_prefix(active.back());
}

void Scheduler::reuse_prefix(Sequence& seq) {
    const auto& prompt = seq.request.prompt;
    ++prefix_queries;
    prefix_query_tokens += prompt.size();
    const int boundary = int(prompt.size()) / cache_block * cache_block;
    if (!boundary)
        return;
    if (engine.prefix_bytes(boundary) <= cache_budget)
        seq.cache_boundary = boundary;
    auto best = prefixes.end();
    for (auto it = prefixes.begin(); it != prefixes.end(); ++it) {
        if (it->tokens.size() <= size_t(boundary) &&
            (best == prefixes.end() || it->tokens.size() > best->tokens.size()) &&
            std::equal(it->tokens.begin(), it->tokens.end(), prompt.begin())) {
            best = it;
            if (int(best->tokens.size()) == boundary)
                break;
        }
    }
    if (best == prefixes.end())
        return;
    seq.position = int(best->tokens.size());
    if (best->slot >= 0) {
        engine.copy_prefix(best->slot, best->pages, seq.slot, seq.pages, seq.position);
        ++prefix_device_hits;
    } else {
        engine.restore_prefix(best->state, seq.slot, seq.pages, seq.position);
        make_resident(*best, seq);
    }
    if (seq.position == seq.cache_boundary)
        seq.cache_boundary = 0;
    if (seq.position == int(prompt.size()))
        seq.first_hidden = best->hidden;
    ++prefix_hits;
    prefix_hit_tokens += seq.position;
    prefixes.splice(prefixes.begin(), prefixes, best);
}

static Sample output_sample(const Request& r, int row, size_t index) {
    return {row, r.temperature, r.seed + 0x9e3779b97f4a7c15ULL * (index + 1)};
}

void Scheduler::finish_prefixes(ScheduledBatch& step, std::vector<int>& tokens_out,
                                std::vector<float>* logits) {
    for (const auto& [seq, row] : step.prefixes) {
        const int length = seq->position;
        const auto& tokens = seq->request.prompt;
        auto found = std::find_if(prefixes.begin(), prefixes.end(), [&](const CachedPrefix& entry) {
            return int(entry.tokens.size()) == length &&
                   std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin());
        });
        if (found != prefixes.end()) {
            prefixes.splice(prefixes.begin(), prefixes, found);
            continue;
        }
        const size_t bytes = engine.prefix_bytes(length);
        while (bytes > cache_budget - cache_used) {
            drop_resident(prefixes.back());
            cache_used -= prefixes.back().bytes;
            prefixes.pop_back();
            ++prefix_evictions;
        }
        auto state = engine.save_prefix(seq->slot, seq->pages, length);
        if (state) {
            prefixes.push_front({{tokens.begin(), tokens.begin() + length}, bytes, std::move(state),
                                 engine.prefix_hidden(row), -1, {}});
            make_resident(prefixes.front(), *seq);
            cache_used += bytes;
            ++prefix_stores;
        }
    }
    if (step.cached_outputs.empty())
        return;
    std::vector<PrefixHidden> hidden;
    std::vector<Sample> samples;
    for (auto seq : step.cached_outputs) {
        samples.push_back(output_sample(seq->request, int(hidden.size()), 0));
        hidden.push_back(std::move(seq->first_hidden));
        step.sampled.push_back(seq);
    }
    std::vector<float> extra_logits;
    auto ids = engine.sample_prefixes(hidden, samples, logits ? &extra_logits : nullptr);
    tokens_out.insert(tokens_out.end(), ids.begin(), ids.end());
    if (logits)
        logits->insert(logits->end(), extra_logits.begin(), extra_logits.end());
}

void Scheduler::release(SequenceIterator it) {
    slots.push_back(it->slot);
    return_pages(it->pages);

    active.erase(it);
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

bool Scheduler::defer_prefill(int decode_rows) {
    constexpr int max_delay = 2;
    if (!prefill_batch_min || !decode_rows || deferred_prefill_steps == max_delay) {
        deferred_prefill_steps = 0;
        return false;
    }

    const int threshold = std::min(prefill_batch_min, max_rows - decode_rows);
    int prompts = 0;
    for (const auto& sequence : active) {
        if (sequence.generated.empty()) {
            int remaining = int(sequence.request.prompt.size()) - sequence.position;
            if (cache_budget && sequence.position && remaining == 1) {
                deferred_prefill_steps = 0;
                return false;
            }
            prompts += remaining;
        }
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
    for (auto it = active.begin(); it != active.end() && int(step.cached_outputs.size()) < max_rows; ++it)
        if (it->first_hidden)
            step.cached_outputs.push_back(it);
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
            if (decode != has_output || it->first_hidden)
                continue;

            const auto& r = it->request;
            int first = b.rows.size();
            int prompt = r.prompt.size();
            int n = decode ? std::min({1 + int(it->drafts.size()), max_rows - first,
                                       r.limit - int(it->generated.size())})
                           : std::min(max_rows - first, prompt - it->position);
            if (!decode && it->cache_boundary)
                n = std::min(n, it->cache_boundary - it->position);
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
                if (it->cache_boundary && it->position == it->cache_boundary) {
                    step.prefixes.emplace_back(it, first + n - 1);
                    it->cache_boundary = 0;
                }
                if (it->position == prompt) {
                    b.samples.push_back(output_sample(r, first + n - 1, 0));
                    step.sampled.push_back(it);
                }
            }
        }
    }

    return step;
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
        if (!eos && depth > 0 && r.teacher.empty()) {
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
            if (emitted) {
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
