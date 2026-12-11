#pragma once
#include "engine.hpp"
#include <chrono>
#include <future>

namespace startup {
struct PoolSize {
    int slots, pages;
};

struct PoolLimits {
    size_t slot_bytes, page_bytes;
    int block_pages, request_blocks, gdn_groups;

    // max_blocks > 0 caps the pool, as tests and fixed-size comparisons need. Otherwise the
    // pool stops at every slot's full context without the prefix cache, and with it takes
    // the remaining memory: cached blocks age out of the one shared free queue.
    PoolSize fit(size_t available, int slots, bool prefix_cache, int max_blocks = 0) const {
        const size_t block_bytes = block_pages * page_bytes;
        const size_t one_request = request_blocks * block_bytes;
        const size_t boundary_blocks = prefix_cache ? gdn_groups : 0;
        if (max_blocks && size_t(max_blocks) < request_blocks + boundary_blocks)
            throw std::runtime_error("--kv-blocks " + std::to_string(max_blocks) +
                                     " cannot hold one request at the configured context" +
                                     (boundary_blocks ? " and one GDN boundary" : ""));
        if (available < one_request + slot_bytes)
            throw std::runtime_error(
                "insufficient VRAM for one request at the configured context limit");
        if (slot_bytes) {
            const size_t minimum_cache = boundary_blocks * block_bytes;
            if (minimum_cache > available - one_request - slot_bytes)
                throw std::runtime_error(
                    "insufficient VRAM for a request and the GDN cache groups");
            slots = std::min<size_t>(slots, (available - one_request - minimum_cache) / slot_bytes);
        }
        if (!block_bytes)
            return {slots, 0};
        size_t blocks = std::min((available - slots * slot_bytes) / block_bytes,
                                 size_t(std::numeric_limits<int>::max() / block_pages));
        if (!prefix_cache)
            blocks = std::min(blocks, size_t(slots) * request_blocks);
        if (max_blocks)
            blocks = std::min(blocks, size_t(max_blocks));
        return {slots, int(blocks * block_pages)};
    }
};

// Keep short decode/verification segments first and fill longer prefills at the back.
inline Batch dummy_batch(int max_rows, int slots, int context, int block_tokens, int blocks,
                         bool has_attention, int mtp_depth, int vocab) {
    const int seqs = std::min(max_rows, has_attention ? std::min(slots, blocks) : slots);
    const int per_seq = std::min({1 + mtp_depth, max_rows / seqs, context, block_tokens});
    std::vector<int> lengths(seqs, per_seq);
    lengths.front() = 1;
    int extra_rows = max_rows - std::accumulate(lengths.begin(), lengths.end(), 0);
    int extra_blocks = blocks - seqs;
    for (int i = seqs - 1; i >= 0 && extra_rows > 0; --i) {
        int length = std::min(context, lengths[i] + extra_rows);
        if (has_attention) {
            length = std::min<int64_t>(length, (int64_t(extra_blocks) + 1) * block_tokens);
            extra_blocks -= (length - 1) / block_tokens;
        }
        extra_rows -= length - lengths[i];
        lengths[i] = length;
    }
    Batch batch;
    for (int slot = 0; slot < seqs; ++slot) {
        const int first = batch.rows.size(), length = lengths[slot];
        const bool decode = length <= 1 + mtp_depth;
        const int drafts = decode ? length - 1 : 0;
        batch.segments.push_back({first, length, slot, 0, drafts ? 2 * slot * mtp_depth : -1});
        batch.decode_rows += decode ? length : 0;
        batch.draft_rows += drafts;
        for (int pos = 0; pos < length; ++pos)
            batch.rows.push_back({(first + pos) % vocab, slot, pos});
    }
    const int rows = batch.rows.size();
    const int outputs = std::min(rows, seqs * (1 + mtp_depth));
    for (int i = rows - outputs; i < rows; ++i)
        batch.samples.push_back({i, 0, 0});
    return batch;
}

// The forward must finish on the device before it returns. Only the drop below
// the post-forward reading is transient; resident allocations are already in that reading.
template <class ReadFree, class Forward>
size_t measure_transient(ReadFree read_free, Forward forward) {
    const size_t initial = read_free();
    std::promise<void> started, finished;
    auto ready = started.get_future();
    auto minimum = std::async(std::launch::async, [&, stop = finished.get_future()] {
        size_t low = initial;
        started.set_value();
        do {
            low = std::min(low, read_free());
        } while (stop.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready);
        return low;
    });
    size_t after;
    try {
        ready.get();
        forward();
        after = read_free();
    } catch (...) {
        finished.set_value();
        throw;
    }
    finished.set_value();
    return after - std::min(after, minimum.get());
}

inline size_t available_bytes(size_t free, size_t reserved, size_t transient = 0) {
    const size_t usable = free - std::min(free, reserved);
    return usable - std::min(usable, transient);
}
} // namespace startup
