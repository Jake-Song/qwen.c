// CPU-only stream source for the real scheduler and JSONL worker. No model files or CUDA.
#include "engine.hpp"
#include <chrono>
#include <cstdlib>
#include <thread>

Checkpoint::Checkpoint(const std::filesystem::path& path, bool) : c{} {
    if (path != "cpu-stream")
        throw std::invalid_argument("only --model cpu-stream is supported");
    c.vocab = 248320;
    c.max_context = 32768;
}

struct Engine::Impl {
    std::chrono::steady_clock::time_point ready;
    size_t count;
};
Engine::Engine(const Checkpoint&, int n, int, int context, double, bool, bool, int, int, int,
               bool cache, int)
    : impl(std::make_unique<Impl>()), slots(n), page_group(4), prefix_block_tokens(1088),
      prefix_cache(false), has_attention(true), gdn_groups(3) {
    if (cache)
        throw std::invalid_argument("no cache in CPU replay");
    pages = n * blocks_for_tokens(context) * pages_per_block();
}
Engine::~Engine() = default;
void Engine::map_blocks(int, const std::vector<int>&, size_t) {}
void Engine::transfer_gdn_state(int, int, int, bool) {
    throw std::logic_error("unexpected cache transfer");
}
size_t Engine::used_memory() const { return 0; }
GraphStats Engine::graph_stats() const { return {}; }
GraphStats Engine::mixed_graph_stats() const { return {}; }

// Each token decodes to a complete text fragment. K=3 stresses the largest possible bursts.
void Engine::launch(const Batch& batch) {
    static const int ms = std::stoi(std::getenv("S789_MS") ? std::getenv("S789_MS") : "1");
    impl->ready = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    impl->count = batch.samples.size();
}

std::vector<int> Engine::collect(std::vector<uint8_t>& matches) {
    std::this_thread::sleep_until(impl->ready);
    matches.assign(impl->count, 1); // Every proposed ID equals the mock target.
    return std::vector<int>(impl->count, 12345);
}

std::vector<int> Engine::step(const Batch& batch, std::vector<float>*,
                              std::vector<MoeLayerProfile>*, StepPhases*) {
    launch(batch);
    std::vector<uint8_t> matches;
    return collect(matches);
}
std::vector<int> Engine::draft(const std::vector<Row>&, const std::vector<int>&,
                               const std::vector<Sample>& samples, bool, int device_depth) {
    if (device_depth >= 0)
        return {};
    return std::vector<int>(samples.size(), 12345);
}
