// Exercise individual scheduling steps with the same CPU engine as the CLI and worker tests.
#include "scheduler.hpp"
#include <cassert>
#include <iostream>
#include <numeric>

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

static void check_growth(const Checkpoint& model, bool flash) {
    const int block = flash ? 64 : 16;
    Engine engine(model, 1, 2 * block, 2 * block + 1024, 1.0, flash);
    Scheduler scheduler(engine, 2 * block, 0, 0);
    auto r = request(0, 2 * block, 1024);
    assert(scheduler.can_admit(r));
    scheduler.admit(r);
    assert(scheduler.free_pages() == engine.pages);
    auto prefill = scheduler.next_batch();
    assert(scheduler.free_pages() == engine.pages - 2 * engine.page_group);
    assert(finish(scheduler, engine, model.c, prefill) == 1);
    auto decode = scheduler.next_batch();
    assert(scheduler.free_pages() == engine.pages - 3 * engine.page_group);
    assert(finish(scheduler, engine, model.c, decode) == 1);
    assert(scheduler.cancel(0) && scheduler.free_pages() == engine.pages);
}

static void check_pressure(const Checkpoint& model, bool flash, int depth) {
    const int block = flash ? 64 : 16;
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
    Engine engine(model, 2, context, context, 0.5, flash, false, depth, 0, 0, 1);
    Scheduler scheduler(engine, context, depth, 0);
    scheduler.admit(request(0, 2 * checkpoint + 1, 1));
    drain(scheduler, engine, model.c);
    // The ancestor checkpoint was evicted, but its descendant still identifies the full prefix.
    for (int id : {1, 2}) {
        auto r = request(id, 2 * checkpoint + 1, block);
        assert(scheduler.can_admit(r) && scheduler.admit(r) == 2 * checkpoint);
    }
    auto pair = scheduler.next_batch();
    assert(pair.sampled.size() == 2 && scheduler.free_pages() == 0);
    finish(scheduler, engine, model.c, pair);
    assert(scheduler.cancel(1));
    drain(scheduler, engine, model.c);
    // This unrelated stream needs a third block during decode. The cached prefix stays until then.
    auto r = request(3, 2, 2 * block);
    r.prompt.front() = 1;
    assert(scheduler.can_admit(r) && scheduler.admit(r) == 0);
    auto first = scheduler.next_batch();
    finish(scheduler, engine, model.c, first);
    assert(scheduler.prefix_stats()["entries"] == 1);
    drain(scheduler, engine, model.c);
    assert(scheduler.prefix_stats()["entries"] == 0 && scheduler.free_pages() == engine.pages);
}

int main() {
    Checkpoint model("fixture");
    for (bool flash : {false, true}) {
        check_growth(model, flash);
        for (int depth : {0, 3}) {
            check_pressure(model, flash, depth);
            check_shared(model, flash, depth);
        }
    }
    std::cout << "KV allocation, pressure and shared-prefix checks passed\n";
}
