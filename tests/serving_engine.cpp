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
    std::vector<int> positions, mapped_pages, journals, tentative;
    std::vector<Row> last_rows;
};

Engine::Engine(const Checkpoint&, int max_seqs, int max_rows, int context, double, bool, bool, int,
               int, int)
    : impl(std::make_unique<Impl>()), slots(max_seqs),
      pages(slots * ((context + page_size - 1) / page_size)), page_group(1) {
    impl->max_rows = max_rows;
    impl->positions.resize(slots);
    impl->mapped_pages.resize(slots);
    impl->journals.resize(slots, -1);
    impl->tentative.resize(slots);
}

Engine::~Engine() = default;

size_t Engine::prefix_bytes(int tokens) const {
    // Model a fixed recurrent-state cost and a token-dependent KV cost.
    return (1U << 18) + size_t(tokens) * sizeof(int);
}

PrefixState Engine::save_prefix(int slot, const std::vector<int>&, int tokens) {
    if (impl->positions.at(slot) != tokens)
        throw std::runtime_error("invalid prompt snapshot");
    return PrefixState(reinterpret_cast<unsigned char*>(new int(tokens)),
                       [](unsigned char* p) { delete reinterpret_cast<int*>(p); });
}

void Engine::restore_prefix(const PrefixState& state, int slot, const std::vector<int>&, int tokens) {
    if (*reinterpret_cast<const int*>(state.get()) != tokens)
        throw std::runtime_error("invalid prompt restore");
    impl->positions.at(slot) = tokens;
}

void Engine::copy_prefix(int src, const std::vector<int>&, int dst, const std::vector<int>&,
                         int tokens) {
    if (impl->positions.at(src) != tokens)
        throw std::runtime_error("invalid resident prompt snapshot");
    impl->positions.at(dst) = tokens;
}

PrefixHidden Engine::prefix_hidden(int row) const {
    return std::make_shared<std::vector<uint16_t>>(1, impl->last_rows.at(row).token);
}

std::vector<int> Engine::sample_prefixes(const std::vector<PrefixHidden>& hidden,
                                          const std::vector<Sample>&, std::vector<float>*) {
    if (int(hidden.size()) > impl->max_rows)
        throw std::runtime_error("cached samples exceeded the step budget");
    std::vector<int> output;
    for (const auto& h : hidden)
        output.push_back(h->front() == 6 ? 6 : h->front() + 1);
    return output;
}

void Engine::map_pages(int slot, const std::vector<int>& allocated) {
    impl->positions.at(slot) = 0;
    impl->mapped_pages.at(slot) = allocated.size();
    impl->journals.at(slot) = -1;
    impl->tentative.at(slot) = 0;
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
    impl->last_rows = batch.rows;
    if (batch.rows.empty())
        return {};
    if (int(batch.rows.size()) > impl->max_rows)
        throw std::runtime_error("scheduler exceeded the step budget");

    for (const auto& s : batch.segments) {
        if (!s.accepted_drafts)
            continue;
        if (!batch.replay_drafts || s.accepted_journal != impl->journals.at(s.slot) ||
            s.accepted_journal == s.draft || s.accepted_drafts > impl->tentative.at(s.slot))
            throw std::runtime_error("invalid accepted draft journal");
        impl->positions.at(s.slot) += s.accepted_drafts;
    }
    for (const auto& row : batch.rows) {
        auto& position = impl->positions.at(row.slot);
        if (row.pos != position++ || row.pos >= impl->mapped_pages.at(row.slot) * page_size)
            throw std::runtime_error("invalid token position or KV reservation");
    }

    for (const auto& s : batch.segments) {
        impl->journals.at(s.slot) = s.draft;
        impl->tentative.at(s.slot) = s.draft >= 0 ? s.length - 1 : 0;
        impl->positions.at(s.slot) -= impl->tentative.at(s.slot);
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
