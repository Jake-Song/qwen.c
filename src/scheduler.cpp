#include "scheduler.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

static std::vector<int> tokens(const json& arr, int vocab) {
    if (!arr.is_array())
        throw std::runtime_error("token IDs must be an array");

    std::vector<int> ids;

    for (const auto& j : arr) {
        if (!j.is_number_unsigned() || j.get<uint64_t>() >= uint64_t(vocab))
            throw std::runtime_error("token outside vocabulary");

        ids.push_back(j.get<int>());
    }

    return ids;
}
Request parse_request(const json& j, const Options& o, const Config& c) {
    Request r{};
    r.id = j.at("id");

    if (!r.id.is_string() && !r.id.is_number_integer())
        throw std::runtime_error("id must be a string or integer");

    r.prompt = tokens(j.at("input_ids"), c.vocab);
    const auto& gen = j.at("max_new_tokens");

    if (r.prompt.empty() || !gen.is_number_unsigned() ||
        gen.get<uint64_t>() > uint64_t(o.context) ||
        r.prompt.size() + gen.get<uint64_t>() > uint64_t(o.context))
        throw std::runtime_error("empty prompt or request exceeds context limit");

    r.limit = gen.get<int>();
    if (j.contains("temperature") && !j["temperature"].is_number())
        throw std::runtime_error("invalid temperature");
    r.temperature = j.value("temperature", o.temperature);

    if (!(r.temperature >= 0) || !std::isfinite(r.temperature))
        throw std::runtime_error("invalid temperature");
    if (j.contains("seed") && !j["seed"].is_number_unsigned())
        throw std::runtime_error("invalid seed");

    r.seed = j.value("seed", o.seed);

    // HTTP clients receive a fresh request ID on each call. An explicit online seed is reproducible.
    if (!o.serve || !j.contains("seed")) {
        for (unsigned char ch : r.id.dump())
            r.seed = (r.seed ^ ch) * 1099511628211ULL;
    }

    if (j.contains("teacher_ids")) {
        r.teacher = tokens(j.at("teacher_ids"), c.vocab);

        if (o.dump.empty() || int(r.teacher.size()) != r.limit)
            throw std::runtime_error("teacher_ids requires --dump-logits and one ID per output");
    }
    return r;
}

const char* Sequence::finish_reason(const Config& c, bool ignore_eos) const {
    if (!ignore_eos && std::find(c.eos.begin(), c.eos.end(), generated.back()) != c.eos.end())
        return "eos";

    if (int(generated.size()) == request.limit)
        return "length";

    return nullptr;
}

Scheduler::Scheduler(Engine& engine, int max_rows)
    : engine(engine), max_rows(max_rows), slots(engine.slots),
      blocks(engine.pages / engine.page_group) {
    std::iota(slots.rbegin(), slots.rend(), 0);
    std::iota(blocks.rbegin(), blocks.rend(), 0);
}

int Scheduler::required_pages(const Request& r) {
    int length = int(r.prompt.size()) + r.limit - 1;
    return (length + page_size - 1) / page_size;
}

int Scheduler::required_blocks(const Request& r) const {
    return (required_pages(r) + engine.page_group - 1) / engine.page_group;
}

bool Scheduler::can_admit(const Request& r) const {
    return !slots.empty() && required_blocks(r) <= int(blocks.size());
}

void Scheduler::admit(Request r, int index) {
    const int needed = required_blocks(r), group = engine.page_group;
    const int slot = slots.back();
    std::vector<int> reserved;

    for (auto it = blocks.end() - needed; it != blocks.end(); ++it)
        for (int i = 0; i < group; ++i)
            reserved.push_back(*it * group + i);

    engine.map_pages(slot, reserved);
    active.push_back({std::move(r), index, slot, 0, std::move(reserved), {}});
    slots.pop_back();
    blocks.resize(blocks.size() - needed);
}

void Scheduler::release(SequenceIterator it) {
    slots.push_back(it->slot);

    for (size_t i = 0; i < it->pages.size(); i += engine.page_group)
        blocks.push_back(it->pages[i] / engine.page_group);

    active.erase(it);
}

bool Scheduler::contains(const json& id) const {
    return std::any_of(active.begin(), active.end(),
                       [&](const Sequence& s) { return s.request.id == id; });
}

bool Scheduler::cancel(const json& id) {
    auto it = std::find_if(active.begin(), active.end(),
                           [&](const Sequence& s) { return s.request.id == id; });
    if (it == active.end())
        return false;
    release(it);
    return true;
}

ScheduledBatch Scheduler::next_batch() {
    ScheduledBatch step;
    auto& b = step.batch;
    // Requests have at least one generated ID exactly when they have reached decode.
    // Sampling happens after both passes, so a request finishing prefill is visited once.
    for (bool decode : {true, false}) {
        for (auto it = active.begin(); it != active.end(); ++it) {
            if (int(b.rows.size()) == max_rows)
                break;

            const bool has_output = !it->generated.empty();
            if (decode != has_output)
                continue;

            const auto& r = it->request;
            int first = b.rows.size();
            int prompt = r.prompt.size();
            int n = decode ? 1 : std::min(max_rows - first, prompt - it->position);
            b.segments.push_back({first, n, it->slot, it->position});

            if (decode) {
                int token =
                    r.teacher.empty() ? it->generated.back() : r.teacher[it->generated.size() - 1];
                b.rows.push_back({token, it->slot, it->position});
                ++b.decode_rows;
            } else {
                for (int j = 0; j < n; ++j)
                    b.rows.push_back({r.prompt[it->position + j], it->slot, it->position + j});
            }

            it->position += n;
            if (it->position >= prompt) {
                uint64_t seed = r.seed + 0x9e3779b97f4a7c15ULL * (it->generated.size() + 1);
                b.samples.push_back({first + n - 1, r.temperature, seed});
                step.sampled.push_back(it);
            }
        }
    }

    return step;
}
