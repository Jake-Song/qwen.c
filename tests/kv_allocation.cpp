// Exercise individual scheduling steps with the same CPU engine as the CLI and worker tests.
#include "scheduler.hpp"
#include "startup_profile.hpp"
#include <atomic>
#include <cassert>
#include <cstring>
#include <iostream>
#include <numeric>
#include <tuple>

static Request request(int id, int prompt, int limit) {
    return {id, std::vector<int>(prompt, 6), {}, limit, 0, 0};
}

static int finish(Scheduler& scheduler, Engine& engine, const Config& c, ScheduledBatch& step) {
    auto tokens = engine.step(step.batch, nullptr);
    scheduler.finish_step(step, tokens, nullptr, c, false);
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto it = step.sampled[i];
        assert(tokens[i] == 6);
        it->generated.push_back(tokens[i]);
        if (it->finish_reason(c, false))
            scheduler.release(it);
    }
    return int(tokens.size());
}

static int drain(Scheduler& scheduler, Engine& engine, const Config& c) {
    int outputs = 0;
    while (scheduler.has_work()) {
        auto step = scheduler.next_batch();
        outputs += finish(scheduler, engine, c, step);
    }
    return outputs;
}

static void check_startup_memory() {
    // Model a disposable 100-byte cache, a persistent 200-byte forward allocation and
    // a transient 200-byte allocation that has already disappeared at the final reading.
    std::atomic<size_t> free{900};
    std::promise<void> observed;
    auto saw_peak = observed.get_future();
    std::atomic<bool> signalled{false};
    auto read_free = [&] {
        const size_t bytes = free.load();
        if (bytes == 500 && !signalled.exchange(true))
            observed.set_value();
        return bytes;
    };
    const size_t transient = startup::measure_transient(read_free, [&] {
        free.store(500);
        assert(saw_peak.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
        free.store(700);
    });
    assert(transient == 200);
    const auto available = startup::available_bytes(800, 100, transient);
    assert(available == 500 && startup::available_bytes(50, 40, 20) == 0);
    const startup::PoolLimits limits{100, 10, 5, 2, 1};
    auto pool = limits.fit(available, 2, true);
    assert(pool.slots == 2 && pool.pages == 30);
    pool = limits.fit(250, 2, true);
    assert(pool.slots == 1 && pool.pages == 15);
    // The prefix cache takes the memory beyond two full-context requests; without it the
    // pool stops there. A block cap applies to both.
    pool = limits.fit(1000, 2, true);
    assert(pool.slots == 2 && pool.pages == 80);
    assert(limits.fit(1000, 2, false).pages == 20);
    assert(limits.fit(1000, 2, true, 5).pages == 25 && limits.fit(1000, 2, false, 2).pages == 10);
    const std::tuple<size_t, bool, int> rejected_cases[] = {
        {249, true, 0}, {1000, true, 2}, {1000, false, 1}};
    for (auto [bytes, prefix, blocks] : rejected_cases) {
        bool rejected = false;
        try {
            limits.fit(bytes, 2, prefix, blocks);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        assert(rejected);
    }
}

static void check_startup_batch() {
    const auto mixed = startup::dummy_batch(4096, 116, 4096, 1088, 512, true, 3, 7);
    assert(mixed.rows.size() == 4096 && mixed.segments.size() == 116 &&
           mixed.samples.size() == 464);
    assert(mixed.segments.front().length == 1 && mixed.segments.back().length == 3639);
    assert(mixed.decode_rows == 457 && mixed.draft_rows == 342);
    for (const auto& s : mixed.segments) {
        if (s.draft >= 0)
            assert(s.length == 4 && s.draft == 6 * s.slot);
        for (int j = 0; j < s.length; ++j) {
            const auto& row = mixed.rows.at(s.first + j);
            assert(row.slot == s.slot && row.pos == j && row.token >= 0 && row.token < 7);
        }
    }
    for (const auto& pick : mixed.samples)
        assert(pick.row >= 0 && size_t(pick.row) < mixed.rows.size());
    const auto limited = startup::dummy_batch(4096, 116, 2048, 1088, 2, true, 0, 7);
    assert(limited.segments.size() == 2 && limited.rows.size() == 2176);
    const auto recurrent = startup::dummy_batch(8, 2, 3, 1088, 0, false, 0, 7);
    assert(recurrent.segments.size() == 2 && recurrent.rows.size() == 6);
}

static void check_growth(const Checkpoint& model, bool flash) {
    const int block = 1088;
    Engine engine(model, 1, block, block + 3, 1.0, flash);
    Scheduler scheduler(engine, block, 0, 0);
    assert(engine.prefix_block_tokens == block && engine.pages_per_block() == 68);
    assert(engine.block_count() == 2);
    auto r = request(0, block - 1, 4);
    assert(scheduler.can_admit(r));
    scheduler.admit(r);
    assert(scheduler.free_pages() == engine.pages);
    auto prefill = scheduler.next_batch();
    const auto first = prefill.sampled.front()->blocks;
    assert(first.size() == 1 && scheduler.free_pages() == engine.pages_per_block());
    assert(finish(scheduler, engine, model.c, prefill) == 1);
    auto decode = scheduler.next_batch();
    assert(decode.batch.rows.front().pos == block - 1 && decode.sampled.front()->blocks == first);
    assert(scheduler.free_pages() == engine.pages_per_block());
    assert(finish(scheduler, engine, model.c, decode) == 1);
    auto next = scheduler.next_batch();
    const auto& ids = next.sampled.front()->blocks;
    assert(next.batch.rows.front().pos == block && ids.size() == 2);
    assert(ids[0] == first[0] && ids[1] != ids[0] && scheduler.free_pages() == 0);
    assert(finish(scheduler, engine, model.c, next) == 1);
    assert(scheduler.cancel(0) && scheduler.free_pages() == engine.pages);
}

static void check_free_queue(Checkpoint model, bool flash) {
    model.c.full = {true};
    const int block = flash ? 64 : 16;
    Engine engine(model, 2, 2 * block, 2 * block, 1, flash, false, 0, 0, 0, true);
    Scheduler scheduler(engine, 2 * block, 0, 0);
    auto prefix = [&](int tag, int length) {
        auto r = request(tag, length, 1);
        r.prompt.front() = tag;
        return r;
    };
    auto run = [&](int tag, int length, int cached) {
        assert(scheduler.admit(prefix(tag, length)) == cached);
        auto step = scheduler.next_batch();
        assert(step.sampled.size() == 1);
        const int id = step.sampled.front()->blocks.front();
        assert(finish(scheduler, engine, model.c, step) == 1);
        return id;
    };

    assert(scheduler.admit(prefix(5, 1)) == 0);
    assert(scheduler.admit(prefix(6, 1)) == 0);
    auto pair = scheduler.next_batch();
    assert(pair.sampled.size() == 2);
    const int last_returned = pair.sampled[1]->blocks.front();
    assert(last_returned != pair.sampled[0]->blocks.front());
    assert(finish(scheduler, engine, model.c, pair) == 2);
    assert(run(6, 1, 0) == last_returned);

    const int a = run(0, block, 0);
    const int b = run(1, block, 0);
    const int c = run(2, block, 0);
    // The one unhashed unit returns to the front, ahead of all three cached units.
    const int blank = run(6, 1, 0);
    assert(run(6, 1, 0) == blank);
    // Hit B in the middle and release it at the back. Filling the blank leaves A, C, B, D.
    assert(run(1, block + 1, block) == b);
    assert(run(3, block, 0) == blank);
    assert(scheduler.free_pages() == 0 && scheduler.prefix_stats()["evictions"] == 0);
    assert(run(4, block, 0) == a);
    assert(run(5, block, 0) == c);
    assert(scheduler.prefix_stats()["attention_evictions"] == 2);
    for (int tag : {0, 2}) {
        assert(scheduler.admit(prefix(tag, block + 1)) == 0);
        assert(scheduler.cancel(tag));
    }
    assert(scheduler.admit(prefix(1, block + 1)) == block);
    assert(scheduler.cancel(1));
}

static void check_request_free_order(Checkpoint model, bool flash) {
    model.c.full = {true};
    const int block = flash ? 64 : 16;
    Engine engine(model, 1, 2 * block, 3 * block, 1, flash, false, 0, 0, 0, true);
    Scheduler scheduler(engine, 2 * block, 0, 0);
    scheduler.admit(request(0, 2 * block + 1, 1));
    drain(scheduler, engine, model.c);
    // This request returned hashed A and A+B together with one unhashed tail.
    // New allocations take the tail first, then A+B. The common ancestor A survives.
    for (int tag : {0, 1}) {
        auto other = request(tag, block, 1);
        other.prompt.front() = tag;
        scheduler.admit(std::move(other));
        drain(scheduler, engine, model.c);
        assert(scheduler.prefix_stats()["attention_evictions"] == tag);
    }
    assert(scheduler.admit(request(2, 2 * block + 1, 1)) == block);
    assert(scheduler.cancel(2));
}

static void check_pressure(Checkpoint model, bool flash, int depth) {
    // A small recurrent state gives both kernels a 64-token group and keeps long decode tests short.
    model.c.key_heads = model.c.value_heads = 1;
    model.c.dk = model.c.dv = 16;
    const int block = prefix_checkpoint_tokens(model.c, flash ? 4 : 1);
    assert(block == 64);
    Engine engine(model, 2, 6 * block, 4 * block, 0.5, flash, false, depth);
    Scheduler scheduler(engine, 6 * block, depth, 0);
    // Both streams occupy two blocks and need a third to finish. The newer stream has already
    // emitted tokens when it loses its slot, including its speculative journal when MTP is on.
    for (bool cancel : {false, true}) {
        const auto before = scheduler.preemptions;
        for (int id : {0, 1}) {
            auto r = request(id, block, block + 2);
            assert(scheduler.can_admit(r));
            scheduler.admit(r);
        }
        int outputs = 0;
        while (scheduler.preemptions == before) {
            auto step = scheduler.next_batch();
            assert(!step.batch.rows.empty());
            if (scheduler.suspended_count()) {
                assert(scheduler.suspended_count() == 1 && scheduler.free_slots() == 1);
                assert(scheduler.contains(1) && !scheduler.can_admit(request(2, 1, 1)));
                if (cancel) {
                    assert(scheduler.cancel(1));
                    assert(!scheduler.contains(1) && !scheduler.cancel(1));
                }
            }
            outputs += finish(scheduler, engine, model.c, step);
        }
        outputs += drain(scheduler, engine, model.c);
        assert(scheduler.preemptions == before + 1 && scheduler.free_slots() == 2);
        if (!cancel)
            assert(outputs == 2 * (block + 2) && scheduler.recomputed_tokens > 0);
        assert(scheduler.free_pages() == engine.pages);
    }
    if (depth) {
        const int accepted =
            std::accumulate(scheduler.accepted.begin(), scheduler.accepted.end(), 0);
        const int proposed =
            std::accumulate(scheduler.proposed.begin(), scheduler.proposed.end(), 0);
        assert(accepted > 0 && accepted < proposed);
    }

    scheduler.admit(request(2, 2 * block, block + 2));
    scheduler.admit(request(3, 3 * block + 1, 1));
    auto clipped = scheduler.next_batch();
    assert(clipped.batch.segments.size() == 2 && clipped.batch.segments[1].length == 2 * block);
    finish(scheduler, engine, model.c, clipped);
    assert(scheduler.cancel(2));
    auto tail = scheduler.next_batch();
    assert(tail.batch.rows.front().pos == 2 * block && int(tail.batch.rows.size()) == block + 1);
    assert(finish(scheduler, engine, model.c, tail) == 1);
    assert(scheduler.free_pages() == engine.pages);

    // Force a preemption while the younger request is still processing its prompt.
    const auto preemptions = scheduler.preemptions;
    const auto recomputed = scheduler.recomputed_tokens;
    scheduler.admit(request(4, block, block + 2));
    auto start = scheduler.next_batch();
    assert(finish(scheduler, engine, model.c, start) == 1);
    scheduler.admit(request(5, 3 * block + 1, 1));
    auto mixed = scheduler.next_batch();
    assert(mixed.batch.segments.size() == 2 && mixed.batch.segments[1].length == 2 * block);
    int outputs = finish(scheduler, engine, model.c, mixed);
    outputs += drain(scheduler, engine, model.c);
    assert(outputs == block + 2 && scheduler.preemptions == preemptions + 1);
    assert(scheduler.recomputed_tokens == recomputed + 2 * block);
    assert(scheduler.free_pages() == engine.pages);
}

static void check_shared(const Checkpoint& model, bool flash, int depth) {
    const int block = flash ? 64 : 16;
    const int checkpoint = prefix_checkpoint_tokens(model.c, block / page_size);
    assert(checkpoint == 1088 && gdn_checkpoint_bytes(model.c) == 2146304);
    const int context = 2 * checkpoint + 2 * block;
    Engine engine(model, 2, context, context, 0.5, flash, false, depth, 0, 0, true);
    Scheduler scheduler(engine, context, depth, 0, true);
    scheduler.admit(request(0, 2 * checkpoint + 1, 1));
    drain(scheduler, engine, model.c);
    auto stats = scheduler.prefix_stats();
    assert(stats["attention_blocks"] == 2 && stats["attention_evictions"] == 0);
    assert(stats["gdn_blocks"] == json({1, 1, 1}) && stats["gdn_evictions"] == json({1, 1, 1}));
    // A's KV survives its GDN state. An A-only match misses, while A+B can fork.
    assert(scheduler.admit(request(4, checkpoint + 1, 1)) == 0);
    assert(scheduler.cancel(4));
    for (int id : {1, 2}) {
        auto r = request(id, 2 * checkpoint + 1, block);
        assert(scheduler.can_admit(r) && scheduler.admit(r) == 2 * checkpoint);
    }
    assert(scheduler.prefix_stats()["evictions"] == stats["evictions"]);
    auto pair = scheduler.next_batch();
    assert(pair.sampled.size() == 2 && scheduler.free_pages() == 0);
    const auto& left = pair.sampled[0]->blocks;
    const auto& right = pair.sampled[1]->blocks;
    assert(left.size() == 3 && right.size() == 3);
    assert(left[0] == right[0] && left[1] == right[1] && left[2] != right[2]);
    // The second private tail takes a whole idle GDN block while both KV intervals are pinned.
    stats = scheduler.prefix_stats();
    assert(stats["gdn_evictions"] == json({2, 1, 1}) && stats["attention_evictions"] == 0);
    finish(scheduler, engine, model.c, pair);
    assert(scheduler.cancel(1));
    drain(scheduler, engine, model.c);
    // This unrelated stream fits in a returned private tail.
    auto r = request(3, 2, 2 * block);
    r.prompt.front() = 1;
    assert(scheduler.can_admit(r) && scheduler.admit(r) == 0);
    auto first = scheduler.next_batch();
    finish(scheduler, engine, model.c, first);
    drain(scheduler, engine, model.c);
    stats = scheduler.prefix_stats();
    assert(stats["entries"] == 0 && stats["attention_blocks"] == 2);
    assert(stats["gdn_blocks"] == json({0, 1, 1}) && stats["gdn_evictions"] == json({2, 1, 1}));
    assert(stats["attention_evictions"] == 0);
    assert(scheduler.free_pages() == engine.pages - 4 * checkpoint / page_size);
    // Both KV intervals survive. B can no longer resume without its evicted GDN group.
    assert(scheduler.admit(request(5, 2 * checkpoint + 1, 1)) == 0);
    assert(scheduler.cancel(5));
}

static void check_partial_gdn(const Checkpoint& model, bool flash, int depth) {
    const int block = flash ? 64 : 16;
    const int boundary = prefix_checkpoint_tokens(model.c, block / page_size);
    const int context = 2 * boundary + 2 * block;
    // Three live blocks and room for two boundaries of the three GDN groups.
    Engine engine(model, 2, context, context, 0.5, flash, false, depth, 0, 0, true, 9);
    Scheduler scheduler(engine, context, depth, 0, true);
    scheduler.admit(request(0, 2 * boundary + 1, 1));
    drain(scheduler, engine, model.c);

    // Readers pin the attention pages and touch A's GDN more recently than B's.
    // One more live KV allocation now takes the pages of just B's oldest GDN group.
    assert(scheduler.admit(request(1, 2 * boundary + 1, 1)) == 2 * boundary);
    assert(scheduler.admit(request(2, boundary + 2 * block, 1)) == boundary);
    drain(scheduler, engine, model.c);
    const auto stats = scheduler.prefix_stats();
    assert(stats["entries"] == 1 && stats["attention_blocks"] == 2);
    assert(stats["gdn_blocks"] == json({1, 2, 2}) && stats["gdn_evictions"] == json({1, 0, 0}));
    assert(scheduler.admit(request(3, 2 * boundary + 1, 1)) == boundary);
    drain(scheduler, engine, model.c);
    assert(scheduler.admit(request(4, 2 * boundary + 1, 1)) == 2 * boundary);
    drain(scheduler, engine, model.c);
}

static void check_mtp_guard(const Checkpoint& model, bool flash) {
    const int boundary = prefix_checkpoint_tokens(model.c, flash ? 4 : 1);
    Engine engine(model, 1, boundary + 1, 3 * boundary, 1, flash, false, 3, 0, 0, true);
    Scheduler scheduler(engine, boundary + 1, 3, 0);
    for (int i = 0; i < 4; ++i) {
        auto r = request(i, boundary + 1, 1);
        r.prompt.back() = 5 + i % 2;
        assert(scheduler.admit(std::move(r)) == (i < 2 ? 0 : boundary));
        drain(scheduler, engine, model.c);
    }
    // Two shifted-token KV variants use exactly the same three GDN states.
    auto stats = scheduler.prefix_stats();
    assert(stats["attention_blocks"] == 2 && stats["gdn_blocks"] == json({1, 1, 1}));
    assert(stats["entries"] == 1 && stats["evictions"] == 0);
}

static void check_uncapped(const Checkpoint& model, bool flash) {
    // Five live blocks and four boundaries of three GDN groups. Without a per-group limit,
    // the states at every boundary of one prompt stay until the pool needs their blocks.
    const int boundary = prefix_checkpoint_tokens(model.c, flash ? 4 : 1);
    Engine engine(model, 1, boundary + 1, 4 * boundary + 2, 1, flash, false, 0, 0, 0, true, 17);
    Scheduler scheduler(engine, boundary + 1, 0, 0, true);
    assert(engine.block_count() == 17 && scheduler.prefix_stats()["pool_blocks"] == 17);
    scheduler.admit(request(0, 4 * boundary + 1, 1));
    drain(scheduler, engine, model.c);
    auto stats = scheduler.prefix_stats();
    assert(stats["entries"] == 4 && stats["attention_blocks"] == 4);
    assert(stats["gdn_blocks"] == json({4, 4, 4}) && stats["evictions"] == 0);
    for (int depth = 1; depth <= 4; ++depth) {
        assert(scheduler.admit(request(depth, depth * boundary + 1, 1)) == depth * boundary);
        drain(scheduler, engine, model.c);
    }
    assert(scheduler.prefix_stats()["evictions"] == 0);
    // A longer unrelated prompt needs four blocks beyond the one idle tail, which come from
    // the least recently released cached blocks of any group.
    auto other = request(5, 4 * boundary + 1, 1);
    other.prompt.front() = 1;
    assert(scheduler.admit(std::move(other)) == 0);
    drain(scheduler, engine, model.c);
    stats = scheduler.prefix_stats();
    assert(stats["evictions"] > 0 && scheduler.free_pages() <= engine.pages);
}

static void check_sparse(const Checkpoint& model, bool flash, int depth) {
    // The default retention caches KV at every boundary but a GDN state only where a later
    // request can resume: a resend's deepest boundary, and a junction found at admission.
    const int boundary = prefix_checkpoint_tokens(model.c, flash ? 4 : 1);
    const int prompt = 4 * boundary + 1;
    Engine engine(model, 1, prompt, prompt, 1, flash, false, depth, 0, 0, true, 40);
    Scheduler scheduler(engine, prompt, depth, 0);
    assert(scheduler.prefix_stats()["retention"] == "sparse");
    scheduler.admit(request(0, prompt, 1));
    // Nothing cuts the prompt before its last boundary.
    auto first = scheduler.next_batch();
    assert(int(first.batch.rows.size()) == 4 * boundary);
    finish(scheduler, engine, model.c, first);
    drain(scheduler, engine, model.c);
    auto stats = scheduler.prefix_stats();
    assert(stats["attention_blocks"] == 4 && stats["gdn_blocks"] == json({1, 1, 1}));
    assert(stats["entries"] == 1 && stats["evictions"] == 0);
    // A shorter prompt shares two KV blocks but no GDN state, so it starts cold and pins
    // the junction. A third prompt with the same two blocks then resumes there.
    auto branch = [&](int id, int token) {
        auto r = request(id, 3 * boundary + 1, 1);
        r.prompt[2 * boundary + 1] = token; // Past the MTP guard token of the second block.
        return r;
    };
    assert(scheduler.admit(branch(1, 1)) == 0);
    auto cut = scheduler.next_batch();
    assert(int(cut.batch.rows.size()) == 2 * boundary);
    finish(scheduler, engine, model.c, cut);
    drain(scheduler, engine, model.c);
    stats = scheduler.prefix_stats();
    assert(stats["attention_blocks"] == 5 && stats["gdn_blocks"] == json({3, 3, 3}));
    assert(scheduler.admit(branch(2, 2)) == 2 * boundary);
    drain(scheduler, engine, model.c);
    // The resend reaches the first prompt's deepest boundary.
    assert(scheduler.admit(request(3, prompt, 1)) == 4 * boundary);
    drain(scheduler, engine, model.c);
    assert(scheduler.prefix_stats()["evictions"] == 0);
}

static void check_single_type(Checkpoint model, bool full) {
    model.c.full = {full, full};
    const int boundary = prefix_checkpoint_tokens(model.c, 1);
    Engine engine(model, 1, boundary + 1, 2 * boundary, 1, false, false, 0, 0, 0, true);
    Scheduler scheduler(engine, boundary + 1, 0, 0);
    for (int i = 0; i < 2; ++i) {
        auto r = request(i, boundary + 1, 1);
        assert(scheduler.can_admit(r) && scheduler.admit(std::move(r)) == i * boundary);
        drain(scheduler, engine, model.c);
    }
    const auto stats = scheduler.prefix_stats();
    assert(stats["entries"] == 1 && stats["attention_blocks"] == int(full));
    assert(stats["gdn_blocks"] == (full ? json::array() : json({1, 1})));
}

static void check_gdn_block() {
    constexpr size_t block_bytes = 32;
    constexpr int id = 1;
    for (size_t state : {13, 16, 21, 32}) {
        const size_t history = state == 32 ? 0 : 7;
        std::vector<unsigned char> pool(3 * block_bytes, 255), matrix(state), conv(history);
        std::iota(matrix.begin(), matrix.end(), 0);
        std::iota(conv.begin(), conv.end(), 100);
        transfer_gdn_layer(id, block_bytes, pool.data(), matrix.data(), state, conv.data(), history,
                           true, std::memcpy);
        for (size_t i = 0; i < pool.size(); ++i) {
            const size_t offset = i % block_bytes;
            int expected = 255;
            if (i / block_bytes == id && offset < state)
                expected = int(offset);
            else if (i / block_bytes == id && offset < state + history)
                expected = 100 + int(offset - state);
            assert(pool[i] == expected);
        }
        std::vector<unsigned char> restored(state), tail(history);
        transfer_gdn_layer(id, block_bytes, pool.data(), restored.data(), state, tail.data(),
                           history, false, std::memcpy);
        assert(restored == matrix && tail == conv);
    }
}

int main() {
    Checkpoint model("fixture");
    check_startup_memory();
    check_startup_batch();
    check_gdn_block();
    check_single_type(model, false);
    check_single_type(model, true);
    for (bool flash : {false, true}) {
        check_growth(model, flash);
        check_free_queue(model, flash);
        check_request_free_order(model, flash);
        check_mtp_guard(model, flash);
        check_uncapped(model, flash);
        for (int depth : {0, 3})
            check_sparse(model, flash, depth);
        for (int depth : {0, 3}) {
            check_pressure(model, flash, depth);
            check_shared(model, flash, depth);
            check_partial_gdn(model, flash, depth);
        }
    }
    std::cout << "KV allocation, pressure and shared-prefix checks passed\n";
}
