// Link in place of engine.cu and checkpoint.cpp to exercise the real CLI and scheduler on CPU.
#include "engine.hpp"
#include "token_pipeline.cuh"
#include <future>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <unistd.h>

constexpr int fixture_vocab = 7;

Checkpoint::Checkpoint(const std::filesystem::path&, bool) : c{} {
    c.vocab = fixture_vocab;
    c.eos = {5};
    c.max_context = 16384;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.key_heads = 16;
    c.value_heads = 32;
    c.dk = c.dv = 128;
    c.conv = 4;
    c.full = {false, false, false, true};
}

struct Engine::Impl {
    int max_rows, context, stride;
    std::vector<int> cache, target;
    std::vector<VerifiedToken> results;
    std::future<void> pending;
    std::vector<int> positions, journals, tentative;
    std::vector<std::vector<int>> mapped_pages;
    std::vector<uint64_t> state, kv;
    std::vector<uint64_t> row_states; // Outputs of the GDN-only test model.
    std::vector<int> target_tokens, shifted_tokens;
    size_t offset(int slot, int pos) const {
        return mapped_pages.at(slot).at(pos / page_size) * page_size + pos % page_size;
    }
};

Engine::Engine(const Checkpoint& model, int max_seqs, int max_rows, int context, double fraction,
               bool flash, bool, int mtp_depth, int, int, bool prefix, int kv_blocks)
    : impl(std::make_unique<Impl>()), slots(max_seqs), page_group(flash ? 4 : 1),
      prefix_block_tokens(prefix_checkpoint_tokens(model.c, page_group)), prefix_cache(prefix) {
    const int full = std::count(model.c.full.begin(), model.c.full.end(), true);
    const int linear = int(model.c.full.size()) - full;
    has_attention = full || mtp_depth;
    gdn_groups = (linear + std::max(1, full) - 1) / std::max(1, full);
    const int per_request = blocks_for_tokens(context);
    const int live = has_attention ? std::max(per_request, int(slots * per_request * fraction)) : 0;
    // Without a block cap, the fixture's spare memory after the live requests is one
    // boundary of GDN states, the least the real engine accepts with the prefix cache.
    const int blocks = kv_blocks ? kv_blocks : live + prefix * gdn_groups;
    if (blocks < (has_attention ? per_request : 0) + prefix * gdn_groups)
        throw std::runtime_error("--kv-blocks cannot hold one request");
    pages = blocks * pages_per_block();
    impl->max_rows = max_rows;
    impl->stride = mtp_depth + 1;
    impl->cache.assign(size_t(slots) * impl->stride, -1);
    impl->context = context;
    if (!has_attention)
        impl->row_states.resize(size_t(slots) * context);
    impl->positions.resize(slots);
    impl->state.resize(slots);
    impl->kv.resize(pages * page_size);
    impl->target_tokens.resize(impl->kv.size(), -1);
    impl->shifted_tokens.resize(impl->kv.size(), -1);
    impl->mapped_pages.resize(slots);
    impl->journals.resize(slots, -1);
    impl->tentative.resize(slots);
}

Engine::~Engine() {
    if (impl->pending.valid())
        impl->pending.wait();
}

void Engine::map_blocks(int slot, const std::vector<int>& blocks, size_t first) {
    auto& mapped = impl->mapped_pages.at(slot);
    if (first == 0) {
        impl->positions.at(slot) = 0;
        impl->state.at(slot) = 0;
        impl->journals.at(slot) = -1;
        impl->tentative.at(slot) = 0;
    }
    const int tile = page_size * page_group;
    const int stride = ((impl->context + tile - 1) / tile) * page_group;
    expand_block_pages(mapped, blocks, first, stride);
}

void Engine::transfer_gdn_state(int slot, int group, int block_id, bool save) {
    auto* data = &impl->kv.at(size_t(block_id) * prefix_block_tokens);
    if (save) {
        data[0] = impl->state.at(slot);
        data[1] = impl->positions.at(slot);
        data[2] = group;
    } else {
        if (int(data[2]) != group || (group && (impl->state.at(slot) != data[0] ||
                                                impl->positions.at(slot) != int(data[1]))))
            throw std::runtime_error("GDN cache groups disagree at the restored boundary");
        impl->state.at(slot) = data[0];
        impl->positions.at(slot) = int(data[1]);
    }
}

size_t Engine::used_memory() const {
    return 0;
}

GraphStats Engine::graph_stats() const {
    return {};
}
GraphStats Engine::mixed_graph_stats() const {
    return {};
}

std::vector<int> Engine::step(const Batch& batch, std::vector<float>* logits,
                              std::vector<MoeLayerProfile>*, StepPhases*) {
    if (batch.rows.empty() || int(batch.rows.size()) > impl->max_rows)
        throw std::runtime_error("scheduler exceeded the step budget");

    auto kv = [&](int slot, int position) -> uint64_t& {
        if (!has_attention)
            return impl->row_states.at(size_t(slot) * impl->context + position);
        return impl->kv.at(impl->offset(slot, position));
    };
    for (const auto& s : batch.segments) {
        if (!s.accepted_drafts)
            continue;
        if (!batch.replay_drafts || s.accepted_journal != impl->journals.at(s.slot) ||
            s.accepted_journal == s.draft || s.accepted_drafts > impl->tentative.at(s.slot))
            throw std::runtime_error("invalid accepted draft journal");
        impl->positions.at(s.slot) += s.accepted_drafts;
        impl->state.at(s.slot) = kv(s.slot, impl->positions.at(s.slot) - 1);
    }
    for (const auto& row : batch.rows) {
        auto& position = impl->positions.at(row.slot);
        auto& state = impl->state.at(row.slot);
        if ((!has_attention && !row.pos) || !gdn_groups) {
            position = row.pos;
            state = row.pos ? kv(row.slot, row.pos - 1) : 0;
        }
        if (row.pos != position++)
            throw std::runtime_error("invalid token position or KV reservation");
        if (has_attention && row.pos && kv(row.slot, row.pos - 1) != state)
            throw std::runtime_error("recurrent state and shared KV do not match");
        state = state * 131 + row.token + 1;
        kv(row.slot, row.pos) = state;
        if (has_attention)
            impl->target_tokens.at(impl->offset(row.slot, row.pos)) = row.token;
    }

    for (const auto& s : batch.segments) {
        impl->journals.at(s.slot) = s.draft;
        impl->tentative.at(s.slot) = s.draft >= 0 ? s.length - 1 : 0;
        impl->positions.at(s.slot) -= impl->tentative.at(s.slot);
        impl->state.at(s.slot) = kv(s.slot, impl->positions.at(s.slot) - 1);
    }

    // The short prompt (1) generates three UTF-8 bytes (2..4) and EOS (5).
    // The long prompt (6) repeats until the scheduler cancels it or hits its output limit.
    std::vector<int> output;
    for (const auto& sample : batch.samples) {
        const auto& row = batch.rows.at(sample.row);
        const auto state = kv(row.slot, row.pos);
        output.push_back(sample.temperature ? int((state ^ sample.seed) % fixture_vocab)
                                            : std::min(6, row.token + 1));
        if (logits)
            for (int v = 0; v < fixture_vocab; ++v)
                logits->push_back(float((state >> (8 * v)) & 255));
    }

    if (const char* gate = std::getenv("QWEN_TEST_FAIL_STEP_FD")) {
        char signal;
        if (read(std::stoi(gate), &signal, 1) != 1)
            throw std::runtime_error("test gate closed");
        throw std::runtime_error("test step failure");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    return output;
}

void Engine::launch(const Batch& batch) {
    // Run the same slot-routing helpers as the CUDA kernels against the CPU fixture.
    impl->pending = std::async(std::launch::async, [this, b = Batch(batch)]() mutable {
        auto& e = *impl;
        for (auto& row : b.rows)
            token_pipeline::resolve(row, e.cache.data(), e.stride, nullptr);
        e.target = step(b, nullptr);
        e.results.resize(e.target.size());
        for (int i = 0; i < int(e.target.size()); ++i)
            token_pipeline::verify(i, e.target.size(), b.rows.data(), b.samples.data(),
                                   e.target.data(), e.cache.data(), e.stride, e.results.data());
    });
}

std::vector<int> Engine::collect(std::vector<uint8_t>& matches) {
    impl->pending.get();
    matches.clear();
    for (auto result : impl->results)
        matches.push_back(result.matched);
    return impl->target;
}

std::vector<int> Engine::draft(const std::vector<Row>& input, const std::vector<int>&,
                               const std::vector<Sample>& samples, bool from_target,
                               int device_depth) {
    auto rows = input;
    if (device_depth >= 0)
        for (auto& row : rows)
            token_pipeline::resolve(row, impl->cache.data(), impl->stride,
                                    from_target ? impl->target.data() : nullptr);
    for (const auto& r : rows) {
        const auto at = impl->offset(r.slot, r.pos);
        if (from_target && r.pos &&
            impl->shifted_tokens.at(impl->offset(r.slot, r.pos - 1)) != impl->target_tokens.at(at))
            throw std::runtime_error("draft KV does not match the confirmed token history");
        impl->shifted_tokens.at(at) = r.token;
    }
    std::vector<int> result;
    for (const auto& pick : samples) {
        const auto& r = rows.at(pick.row);
        int correct = r.token == 6 ? 6 : r.token + 1;
        result.push_back((r.pos + r.slot) % 5 == 0 ? 1 : correct);
    }
    if (device_depth >= 0) {
        for (int i = 0; i < int(samples.size()); ++i)
            token_pipeline::save(i, rows.data(), samples.data(), result.data(),
                                 impl->cache.data(), impl->stride, device_depth);
        return {};
    }
    return result;
}
