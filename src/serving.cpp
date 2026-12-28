#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <deque>
#include <iostream>
#include <poll.h>
#include <system_error>
#include <unistd.h>

namespace {
void emit(const json& event) {
    std::cout << event.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
}
void error(const json& id, const char* code, const std::string& message) {
    emit({{"type", "error"}, {"id", id}, {"code", code}, {"message", message}});
}
void finish(const json& id, const char* reason) {
    emit({{"type", "finish"}, {"id", id}, {"reason", reason}});
}

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// Cumulative counters for the stats reply. Engine time covers the forward step and MTP drafts.
// Host time is the rest of a busy serving loop, while the GPU waits for the next step.
struct Counters {
    static constexpr std::array<const char*, 3> kinds = {"decode", "mixed", "prefill"};
    std::array<long long, kinds.size()> steps{};
    std::array<double, kinds.size()> engine_seconds{};
    long long decode_rows = 0, draft_rows = 0, prefill_rows = 0, output_tokens = 0;
    // Choosing the batch and admitting waiting requests; writing token events to the API,
    // including time blocked on a full pipe; reading and handling API commands.
    double schedule_seconds = 0, output_seconds = 0, input_seconds = 0;
};

class Worker {
    struct Waiting {
        Request request;
        Clock::time_point queued_at;
        bool report_queue_time;
    };
    Engine& engine;
    const Config& config;
    const Options& options;
    Scheduler scheduler;
    std::deque<Waiting> waiting;
    Counters counters;

    json stats(const json& id) const {
        json steps = json::object(), engine_seconds = json::object();
        for (size_t i = 0; i < Counters::kinds.size(); ++i) {
            steps[Counters::kinds[i]] = counters.steps[i];
            engine_seconds[Counters::kinds[i]] = counters.engine_seconds[i];
        }
        return {{"type", "stats"},
                {"id", id},
                {"waiting", waiting.size() + scheduler.suspended_count()},
                {"suspended", scheduler.suspended_count()},
                {"running", scheduler.running()},
                {"preemptions", scheduler.preemptions},
                {"recomputed_tokens", scheduler.recomputed_tokens},
                {"free_pages", scheduler.free_pages()},
                {"free_slots", scheduler.free_slots()},
                {"steps", std::move(steps)},
                {"engine_seconds", std::move(engine_seconds)},
                {"rows",
                 {{"decode", counters.decode_rows - counters.draft_rows},
                  {"draft", counters.draft_rows},
                  {"prefill", counters.prefill_rows}}},
                {"output_tokens", counters.output_tokens},
                {"prefix_cache", scheduler.prefix_stats()},
                {"host_seconds",
                 {{"schedule", counters.schedule_seconds},
                  {"output", counters.output_seconds},
                  {"input", counters.input_seconds}}},
                {"mtp",
                 {{"depth", options.mtp_depth},
                  {"verification_rounds", scheduler.verification_rounds},
                  {"proposed_by_depth", scheduler.proposed},
                  {"eligible_by_depth", scheduler.eligible},
                  {"accepted_by_depth", scheduler.accepted},
                  {"cpu_match_seconds", scheduler.cpu_match_seconds},
                  {"post_draft_seconds", scheduler.post_draft_seconds},
                  {"draft_seconds_by_depth", scheduler.draft_seconds},
                  {"draft_direct_by_depth", scheduler.draft_direct}}},
                {"cuda_graphs", graph_counters(engine.graph_stats())},
                {"mixed_cuda_graphs", graph_counters(engine.mixed_graph_stats())},
                {"mixed_graph_buckets", options.mixed_graph_buckets}};
    }

    void admit_waiting() {
        while (!waiting.empty() && scheduler.can_admit(waiting.front().request)) {
            auto& next = waiting.front();
            auto id = next.request.id;
            std::chrono::duration<double> elapsed = Clock::now() - next.queued_at;
            int cached = scheduler.admit(std::move(next.request));
            if (next.report_queue_time) {
                emit({{"type", "admitted"},
                      {"id", id},
                      {"cached_tokens", cached},
                      {"queue_seconds", elapsed.count()}});
            }
            waiting.pop_front();
        }
    }

public:
    Worker(Engine& engine, const Config& config, const Options& options)
        : engine(engine), config(config), options(options),
          scheduler(engine, options.rows, options.mtp_depth, options.prefill_batch_min,
                    options.all_boundaries) {}
    bool idle() const { return !scheduler.has_work(); }
    void add_input_time(double seconds) { counters.input_seconds += seconds; }

    void command(const std::string& line) {
        if (line.find_first_not_of(" \t\r") == std::string::npos)
            return;

        json id = nullptr;
        // Only protocol/validation errors are recoverable. A failed GPU admission or step
        // terminates the worker so the gateway can fail every outstanding request.
        try {
            auto command = json::parse(line);
            id = command.at("id");

            if (!id.is_string() || id.get_ref<const std::string&>().empty())
                throw std::runtime_error("id must be a nonempty string");

            const auto op = command.at("op").get<std::string>();
            if (op == "stats") {
                emit(stats(id));
                return;
            }

            auto pending = std::find_if(waiting.begin(), waiting.end(),
                                        [&](const Waiting& w) { return w.request.id == id; });
            if (op == "cancel") {
                if (pending != waiting.end())
                    waiting.erase(pending);
                else if (!scheduler.cancel(id))
                    return; // Late disconnect after a finish.
                finish(id, "cancelled");
            } else if (op == "submit") {
                if (pending != waiting.end() || scheduler.contains(id))
                    throw std::runtime_error("duplicate id");

                auto r = parse_request(command, options, config);
                if (r.limit && !scheduler.fits(r))
                    throw std::runtime_error("request exceeds the entire KV pool");

                if (r.limit &&
                    int(waiting.size()) + scheduler.suspended_count() >= options.max_waiting) {
                    error(id, "queue_full", "worker waiting queue is full");
                    return;
                }

                bool report = command.value("report_queue_time", false);
                emit({{"type", "accepted"}, {"id", id}});
                if (r.limit)
                    waiting.push_back({std::move(r), Clock::now(), report});
                else
                    finish(id, "length");
            } else {
                throw std::runtime_error("unknown op");
            }
        } catch (const json::exception& ex) {
            error(id, "invalid_request", ex.what());
            return;
        } catch (const std::runtime_error& ex) {
            error(id, "invalid_request", ex.what());
            return;
        }

        admit_waiting();
    }

    void step() {
        auto start = Clock::now();
        auto step = scheduler.next_batch();
        const Batch& b = step.batch;
        const int prefill_rows = int(b.rows.size()) - b.decode_rows;
        const size_t kind = !prefill_rows ? 0 : b.decode_rows ? 1 : 2;
        ++counters.steps[kind];
        counters.decode_rows += b.decode_rows;
        counters.draft_rows += b.draft_rows;
        counters.prefill_rows += prefill_rows;
        auto engine_start = Clock::now();
        counters.schedule_seconds += seconds(start, engine_start);

        auto tokens = engine.step(b, nullptr);
        scheduler.finish_step(step, tokens, nullptr, config, options.ignore_eos);
        auto output_start = Clock::now();
        counters.engine_seconds[kind] += seconds(engine_start, output_start);

        counters.output_tokens += tokens.size();
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto it = step.sampled[i];
            it->generated.push_back(tokens[i]);
            const auto& id = it->request.id;
            emit({{"type", "token"}, {"id", id}, {"token", tokens[i]}});
            if (const char* reason = it->finish_reason(config, options.ignore_eos)) {
                finish(id, reason);
                scheduler.release(it);
            }
        }
        auto admit_start = Clock::now();
        admit_waiting();
        auto flush_start = Clock::now();
#ifdef QWEN_CPU_STREAM_PROBE
        // A trailing marker measures how long the receiver takes to drain this step.
        emit({{"type", "step"}, {"t", seconds(Clock::time_point{}, flush_start)}});
#endif
        std::cout.flush();
        counters.output_seconds +=
            seconds(output_start, admit_start) + seconds(flush_start, Clock::now());
        counters.schedule_seconds += seconds(admit_start, flush_start);
    }
};

// Drain a bounded burst of queued input between GPU steps. Only the first poll on an
// idle worker may block, even if a command is fragmented or the last job was cancelled.
class Input {
    std::string partial;
    size_t line_limit;
    bool discarding = false;

public:
    bool eof = false;
    explicit Input(int context) : line_limit(16 * size_t(context) + 65536) {}
    void receive(Worker& worker) {
        constexpr int max_reads = 4; // At most 256 KiB, even under continuous input.
        constexpr auto budget = std::chrono::milliseconds(3);
        const auto deadline = Clock::now() + budget;
        for (int i = 0; i < max_reads; ++i) {
            if (!read_chunk(worker, i == 0 && worker.idle() ? -1 : 0))
                break;
            // Finish parsing each chunk before checking this soft time limit.
            if (Clock::now() >= deadline)
                break;
        }
    }

private:
    bool read_chunk(Worker& worker, int timeout) {
        pollfd fd{STDIN_FILENO, POLLIN, 0};
        int ready = poll(&fd, 1, timeout);
        if (ready < 0) {
            if (errno == EINTR)
                return false;
            throw std::system_error(errno, std::generic_category(), "poll stdin");
        }
        if (!ready)
            return false;

        char data[65536];
        ssize_t count = read(fd.fd, data, sizeof(data));
        if (count < 0) {
            if (errno == EINTR)
                return false;
            throw std::system_error(errno, std::generic_category(), "read stdin");
        }
        if (!count) {
            eof = true;
            if (!discarding)
                worker.command(partial);
            return false;
        }

        const char* end = data + count;
        for (const char* p = data; p != end;) {
            const char* nl = std::find(p, end, '\n');
            if (!discarding && partial.size() + size_t(nl - p) > line_limit) {
                error(nullptr, "invalid_request", "worker command exceeds line limit");
                partial.clear();
                discarding = true;
            }
            if (!discarding)
                partial.append(p, nl);
            if (nl == end)
                break;

            if (!discarding)
                worker.command(partial);
            partial.clear();
            discarding = false;
            p = nl + 1;
        }
        return true;
    }
};
} // namespace

void serve(Engine& engine, const Config& config, const Options& options) {
    Worker worker(engine, config, options);
    Input input(options.context);
    emit({{"type", "ready"},
          {"slots", engine.slots},
          {"pages", engine.pages},
          {"prefix_block_tokens", engine.prefix_block_tokens},
          {"max_context", options.context}});
    std::cout.flush();
    while (!input.eof || !worker.idle()) {
        if (!input.eof) {
            // An idle worker blocks in poll until a command arrives; only busy reads delay a step.
            const bool busy = !worker.idle();
            auto start = Clock::now();
            input.receive(worker);
            std::cout.flush();
            if (busy)
                worker.add_input_time(seconds(start, Clock::now()));
        }
        if (!worker.idle())
            worker.step();
    }
}
