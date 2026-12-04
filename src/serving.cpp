#include "scheduler.hpp"
#include <algorithm>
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

class Worker {
    using Clock = std::chrono::steady_clock;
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

    void admit_waiting() {
        while (!waiting.empty() && scheduler.can_admit(waiting.front().request)) {
            auto& next = waiting.front();
            if (next.report_queue_time) {
                std::chrono::duration<double> elapsed = Clock::now() - next.queued_at;
                emit({{"type", "admitted"},
                      {"id", next.request.id},
                      {"queue_seconds", elapsed.count()}});
            }
            scheduler.admit(std::move(next.request));
            waiting.pop_front();
        }
    }

public:
    Worker(Engine& engine, const Config& config, const Options& options)
        : engine(engine), config(config), options(options),
          scheduler(engine, options.rows, options.mtp_depth, options.prefill_batch_min) {}
    bool idle() const { return scheduler.running() == 0; }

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
                emit({{"type", "stats"},
                      {"id", id},
                      {"waiting", waiting.size()},
                      {"running", scheduler.running()},
                      {"free_pages", scheduler.free_pages()},
                      {"free_slots", scheduler.free_slots()}});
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
                if (r.limit && Scheduler::required_pages(r) > engine.pages)
                    throw std::runtime_error("request exceeds the entire KV pool");

                if (r.limit && int(waiting.size()) >= options.max_waiting) {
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
        auto step = scheduler.next_batch();
        auto tokens = engine.step(step.batch, nullptr);
        scheduler.finish_mtp(step, tokens, nullptr, config, options.ignore_eos);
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
        admit_waiting();
    }
};

// Read at most one chunk per GPU step. A fragmented command never stalls active decodes,
// and a continuous stream of new commands cannot monopolize the scheduler.
class Input {
    std::string partial;
    size_t line_limit;
    bool discarding = false;

public:
    bool eof = false;
    explicit Input(int context) : line_limit(16 * size_t(context) + 65536) {}
    void receive(Worker& worker) {
        pollfd fd{STDIN_FILENO, POLLIN, 0};
        int ready = poll(&fd, 1, worker.idle() ? -1 : 0);
        if (ready < 0) {
            if (errno == EINTR)
                return;
            throw std::system_error(errno, std::generic_category(), "poll stdin");
        }
        if (!ready)
            return;

        char data[65536];
        ssize_t count = read(fd.fd, data, sizeof(data));
        if (count < 0) {
            if (errno == EINTR)
                return;
            throw std::system_error(errno, std::generic_category(), "read stdin");
        }
        if (!count) {
            eof = true;
            if (!discarding)
                worker.command(partial);
            return;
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
    }
};
} // namespace

void serve(Engine& engine, const Config& config, const Options& options) {
    Worker worker(engine, config, options);
    Input input(options.context);
    emit({{"type", "ready"},
          {"slots", engine.slots},
          {"pages", engine.pages},
          {"max_context", options.context}});
    std::cout.flush();
    while (!input.eof || !worker.idle()) {
        if (!input.eof) {
            input.receive(worker);
            std::cout.flush();
        }
        if (!worker.idle()) {
            worker.step();
            std::cout.flush();
        }
    }
}
