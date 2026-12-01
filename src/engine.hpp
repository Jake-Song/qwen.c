#pragma once
#include "checkpoint.hpp"
#include <memory>

constexpr int page_size = 16;
struct Row { int token, slot, pos; };
struct Segment { int first, length, slot, position; };
struct Sample { int row; float temperature; uint64_t seed; };
struct Batch {
    std::vector<Row> rows;
    std::vector<Segment> segments;
    std::vector<Sample> samples;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    int slots, pages;
    Engine(const Checkpoint&, int max_seqs, int max_rows, int max_context, double memory_fraction);
    ~Engine();
    void map_pages(int slot, const std::vector<int>& pages);
    std::vector<int> step(const Batch&, std::vector<float>* logits);
    size_t used_memory() const;
};
