// Link in place of engine.cu and checkpoint.cpp to exercise the real CLI and scheduler on CPU.
#include "engine.hpp"
#include <chrono>
#include <stdexcept>
#include <thread>

Checkpoint::Checkpoint(const std::filesystem::path&, bool) : c{} {
    c.max_context = 256;
    c.vocab = 7;
    c.eos = {5};
}

struct Engine::Impl {
    int max_rows;
    std::vector<int> positions, journals, tentative;
    std::vector<std::vector<int>> mapped_pages;
    std::vector<uint64_t> state, kv;
};

Engine::Engine(const Checkpoint&, int max_seqs, int max_rows, int context, double, bool, bool, int,
               int, int, int entries)
    : impl(std::make_unique<Impl>()), slots(max_seqs),
      pages(slots * ((context + page_size - 1) / page_size)), page_group(1),
      prefix_entries(entries) {
    impl->max_rows = max_rows;
    impl->positions.resize(slots + entries);
    impl->state.resize(slots + entries);
    impl->kv.resize(pages * page_size);
    impl->mapped_pages.resize(slots);
    impl->journals.resize(slots, -1);
    impl->tentative.resize(slots);
}

Engine::~Engine() = default;

void Engine::map_pages(int slot, const std::vector<int>& allocated) {
    impl->positions.at(slot) = 0;
    impl->state.at(slot) = 0;
    impl->mapped_pages.at(slot) = allocated;
    impl->journals.at(slot) = -1;
    impl->tentative.at(slot) = 0;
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

std::vector<int> Engine::step(const Batch& batch, std::vector<float>*,
                              std::vector<MoeLayerProfile>*, StepPhases*) {
    if (batch.rows.empty() || int(batch.rows.size()) > impl->max_rows)
        throw std::runtime_error("scheduler exceeded the step budget");

    auto kv = [&](int slot, int position) -> uint64_t& {
        return impl->kv.at(impl->mapped_pages.at(slot).at(position / page_size) * page_size +
                           position % page_size);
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
        int token = batch.rows.at(sample.row).token;
        output.push_back(token == 6 ? 6 : token + 1);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    return output;
}

std::vector<int> Engine::draft(const std::vector<Row>& rows, const std::vector<int>&,
                               const std::vector<Sample>& samples, bool) {
    std::vector<int> result;
    for (const auto& pick : samples) {
        const auto& r = rows.at(pick.row);
        int correct = r.token == 6 ? 6 : r.token + 1;
        result.push_back((r.pos + r.slot) % 5 == 0 ? 1 : correct);
    }
    return result;
}
