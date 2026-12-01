#pragma once
#include "checkpoint.hpp"
#include <array>
#include <memory>

constexpr int page_size = 16;
struct Row { int token, slot, pos; };
struct Segment { int first, length, slot, position; };
struct Sample { int row; float temperature; uint64_t seed; };
struct Batch {
    std::vector<Row> rows;
    std::vector<Segment> segments;
    std::vector<Sample> samples;
    int decode_rows=0;
    bool is_decode80() const { return decode_rows==80 && rows.size()==80; }
};

constexpr int default_decode_tile=16;
struct MoeLayerProfile {
    std::vector<int> counts;
    float router_ms,shared_ms;
    bool eight_first;
    // Packing, gate/up GEMM, SwiGLU, down GEMM.
    std::array<float,4> tile8_ms,tile16_ms;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    int slots, pages;
    Engine(const Checkpoint&, int max_seqs, int max_rows, int max_context, double memory_fraction,
           int decode_tile=default_decode_tile);
    ~Engine();
    void map_pages(int slot, const std::vector<int>& pages);
    std::vector<int> step(const Batch&, std::vector<float>* logits,
                          std::vector<MoeLayerProfile>* profile=nullptr, bool eight_first=false);
    size_t used_memory() const;
};
