// Link in place of engine.cu and checkpoint.cpp to exercise the real CLI and scheduler on CPU.
#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>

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
    c.full = {false, true};
}

struct Engine::Impl {
    int max_rows;
    std::vector<int> positions, journals, tentative;
    std::vector<std::vector<int>> mapped_pages;
    std::vector<uint64_t> state, kv;
    std::vector<int> target_tokens, shifted_tokens;
    size_t offset(int slot, int pos) const {
        return mapped_pages.at(slot).at(pos / page_size) * page_size + pos % page_size;
    }
};

Engine::Engine(const Checkpoint& model, int max_seqs, int max_rows, int context, double fraction,
               bool flash, bool, int, int, int, int entries)
    : impl(std::make_unique<Impl>()), slots(max_seqs), page_group(flash ? 4 : 1),
      prefix_entries(entries), prefix_block_tokens(prefix_checkpoint_tokens(model.c, page_group)) {
    const int block = page_size * page_group;
    const int blocks = slots * ((context + block - 1) / block);
    pages = std::max(1, int(blocks * fraction)) * page_group;
    impl->max_rows = max_rows;
    impl->positions.resize(slots + entries);
    impl->state.resize(slots + entries);
    impl->kv.resize(pages * page_size);
    impl->target_tokens.resize(impl->kv.size(), -1);
    impl->shifted_tokens.resize(impl->kv.size(), -1);
    impl->mapped_pages.resize(slots);
    impl->journals.resize(slots, -1);
    impl->tentative.resize(slots);
}

Engine::~Engine() = default;

void Engine::map_pages(int slot, const std::vector<int>& allocated, size_t first) {
    auto& mapped = impl->mapped_pages.at(slot);
    if (first == 0) {
        impl->positions.at(slot) = 0;
        impl->state.at(slot) = 0;
        impl->journals.at(slot) = -1;
        impl->tentative.at(slot) = 0;
        mapped.clear();
    }
    if (mapped.size() != first || first > allocated.size() || allocated.size() % page_group ||
        first % page_group || !std::equal(mapped.begin(), mapped.end(), allocated.begin()))
        throw std::runtime_error("invalid KV mapping extension");
    for (size_t i = first; i < allocated.size(); ++i) {
        int page = allocated[i];
        if (page < 0 || page >= pages || page % page_group != int(i % page_group) ||
            (i % page_group && page != allocated[i - 1] + 1))
            throw std::runtime_error("invalid physical KV block");
        mapped.push_back(page);
    }
}

void Engine::copy_prefix_state(int from, int to) {
    impl->positions.at(to) = impl->positions.at(from);
    impl->state.at(to) = impl->state.at(from);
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
        if (row.pos != position++)
            throw std::runtime_error("invalid token position or KV reservation");
        auto& state = impl->state.at(row.slot);
        if (row.pos && kv(row.slot, row.pos - 1) != state)
            throw std::runtime_error("recurrent state and shared KV do not match");
        state = state * 131 + row.token + 1;
        kv(row.slot, row.pos) = state;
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

    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    return output;
}

std::vector<int> Engine::draft(const std::vector<Row>& rows, const std::vector<int>&,
                               const std::vector<Sample>& samples, bool from_target) {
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
    return result;
}
