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

struct Engine::Impl {};
Engine::Engine(const Checkpoint&, int n, int, int context, double, bool, bool, int, int, int,
               bool cache, int)
    : slots(n), page_group(4), prefix_block_tokens(1088), prefix_cache(false),
      has_attention(true), gdn_groups(3) {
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
std::vector<int> Engine::step(const Batch& batch, std::vector<float>*,
                              std::vector<MoeLayerProfile>*, StepPhases*) {
    static const int ms = std::stoi(std::getenv("S789_MS") ? std::getenv("S789_MS") : "1");
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    return std::vector<int>(batch.samples.size(), 12345);
}
std::vector<int> Engine::draft(const std::vector<Row>&, const std::vector<int>&,
                               const std::vector<Sample>& samples, bool) {
    return std::vector<int>(samples.size(), 12345);
}
