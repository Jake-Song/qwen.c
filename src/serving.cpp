#include "scheduler.hpp"
#include "spsc_queue.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <deque>
#include <exception>
#include <iostream>
#include <poll.h>
#include <sys/eventfd.h>
#include <system_error>
#include <thread>
#include <variant>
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
    // including time blocked on a full pipe; applying parsed commands on this thread.
    double schedule_seconds = 0, output_seconds = 0, input_seconds = 0;
};

struct Submit {
    Request request;
    bool report_queue_time;
};
struct Cancel {
    json id;
};
struct Stats {
    json id;
};
struct Invalid {
    json id;
    std::string message;
};
using Command = std::variant<Submit, Cancel, Stats, Invalid>;

// Only inspect immutable configuration here. Admission depends on live scheduler state.
Command parse_command(const std::string& line, const Options& options, const Config& config) {
    json id = nullptr;
    try {
        auto command = json::parse(line);
        id = command.at("id");
        if (!id.is_string() || id.get_ref<const std::string&>().empty())
            return Invalid{id, "id must be a nonempty string"};

        const auto op = command.at("op").get<std::string>();
        if (op == "stats")
            return Stats{std::move(id)};
        if (op == "cancel")
            return Cancel{std::move(id)};
        if (op == "submit")
            return Submit{parse_request(command, options, config),
                          command.value("report_queue_time", false)};
        return Invalid{id, "unknown op"};
    } catch (const json::exception& ex) {
        return Invalid{id, ex.what()};
    } catch (const std::runtime_error& ex) {
        return Invalid{id, ex.what()};
    }
}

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

    void apply(const Stats& cmd) { emit(stats(cmd.id)); }
    void apply(const Invalid& cmd) { error(cmd.id, "invalid_request", cmd.message); }

    void apply(const Cancel& cmd) {
        auto pending = std::find_if(waiting.begin(), waiting.end(),
                                    [&](const Waiting& w) { return w.request.id == cmd.id; });
        if (pending != waiting.end())
            waiting.erase(pending);
        else if (!scheduler.cancel(cmd.id))
            return; // Late disconnect after a finish.
        finish(cmd.id, "cancelled");
        admit_waiting();
    }

    void apply(Submit&& cmd) {
        auto& r = cmd.request;
        if (scheduler.contains(r.id) ||
            std::any_of(waiting.begin(), waiting.end(),
                        [&](const Waiting& w) { return w.request.id == r.id; })) {
            error(r.id, "invalid_request", "duplicate id");
            return;
        }
        if (r.limit && !scheduler.fits(r)) {
            error(r.id, "invalid_request", "request exceeds the entire KV pool");
            return;
        }
        if (r.limit && int(waiting.size()) + scheduler.suspended_count() >= options.max_waiting) {
            error(r.id, "queue_full", "worker waiting queue is full");
            return;
        }

        emit({{"type", "accepted"}, {"id", r.id}});
        if (r.limit)
            waiting.push_back({std::move(r), Clock::now(), cmd.report_queue_time});
        else
            finish(r.id, "length");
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

// Publish complete lines from the same read together, without waiting for more input.
// A long prompt can span any number of reads. No parser work runs on the engine thread.
class Input {
    static constexpr size_t max_commands = 16;
    using Commands = std::vector<Command>;
    SpscQueue<Commands, 16> queue;
    const Options& options;
    const Config& config;
    int stop_fd;
    std::thread reader;
    std::exception_ptr failure;
    Commands current;
    size_t next = 0;

    void read_commands() {
        const size_t line_limit = 16 * size_t(options.context) + 65536;
        std::string partial;
        bool discarding = false;
        pollfd fds[] = {{STDIN_FILENO, POLLIN, 0}, {stop_fd, POLLIN, 0}};
        for (;;) {
            if (poll(fds, 2, -1) < 0) {
                if (errno == EINTR)
                    continue;
                throw std::system_error(errno, std::generic_category(), "poll stdin");
            }
            if (fds[1].revents)
                return;

            char data[65536];
            ssize_t count = read(STDIN_FILENO, data, sizeof(data));
            if (count < 0) {
                if (errno == EINTR)
                    continue;
                throw std::system_error(errno, std::generic_category(), "read stdin");
            }
            // Treat EOF as a final delimiter for a command without a trailing newline.
            if (!count)
                data[0] = '\n';
            const char* end = data + (count ? count : 1);
            Commands batch;
            for (const char* p = data; p != end;) {
                const char* nl = std::find(p, end, '\n');
                if (!discarding && partial.size() + size_t(nl - p) > line_limit) {
                    batch.emplace_back(Invalid{nullptr, "worker command exceeds line limit"});
                    partial.clear();
                    discarding = true;
                }
                if (!discarding)
                    partial.append(p, nl);
                if (nl != end) {
                    if (!discarding && partial.find_first_not_of(" \t\r") != std::string::npos)
                        batch.push_back(parse_command(partial, options, config));
                    partial.clear();
                    discarding = false;
                }
                if (batch.size() == max_commands) {
                    if (!queue.push(std::move(batch)))
                        return;
                    batch.clear();
                }
                if (nl == end)
                    break;
                p = nl + 1;
            }
            if (!batch.empty() && !queue.push(std::move(batch)))
                return;
            if (!count)
                break;
        }
        queue.push({}); // Empty batch marks EOF, in order after every parsed command.
    }

public:
    bool eof = false;
    Input(const Options& options, const Config& config)
        : options(options), config(config), stop_fd(eventfd(0, EFD_CLOEXEC)) {
        if (stop_fd < 0)
            throw std::system_error(errno, std::generic_category(), "eventfd");
        try {
            reader = std::thread([this] {
                try {
                    read_commands();
                } catch (...) {
                    failure = std::current_exception();
                    queue.push({});
                }
            });
        } catch (...) {
            close(stop_fd);
            throw;
        }
    }

    ~Input() {
        // A failed engine step must also interrupt a full queue or a silent stdin.
        queue.stop_producer();
        while (eventfd_write(stop_fd, 1) < 0 && errno == EINTR) {}
        reader.join();
        close(stop_fd);
    }

    void receive(Worker& worker) {
        for (size_t i = 0; i < max_commands; ++i) {
            if (next == current.size()) {
                auto batch = queue.pop(i == 0 && worker.idle());
                if (!batch)
                    return;
                if (batch->empty()) {
                    if (failure)
                        std::rethrow_exception(failure);
                    eof = true;
                    return;
                }
                current = std::move(*batch);
                next = 0;
            }
            std::visit([&](auto&& cmd) { worker.apply(std::move(cmd)); },
                       std::move(current[next++]));
        }
    }
};
} // namespace

void serve(Engine& engine, const Config& config, const Options& options) {
    Worker worker(engine, config, options);
    Input input(options, config);
    emit({{"type", "ready"},
          {"slots", engine.slots},
          {"pages", engine.pages},
          {"prefix_block_tokens", engine.prefix_block_tokens},
          {"max_context", options.context}});
    std::cout.flush();
    while (!input.eof || !worker.idle()) {
        if (!input.eof) {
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
