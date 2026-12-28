#pragma once
#include "json.hpp"
#include "spsc_queue.hpp"
#include <cerrno>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <variant>

namespace serving {
class Wakeup {
    int fd = eventfd(0, EFD_CLOEXEC);

public:
    Wakeup() {
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    Wakeup(const Wakeup&) = delete;
    Wakeup& operator=(const Wakeup&) = delete;
    ~Wakeup() { close(fd); }
    int get() const { return fd; }
    void signal() {
        while (eventfd_write(fd, 1) < 0 && errno == EINTR) {}
    }
};

// The engine thread owns pending. Once published, the writer owns every ID and
// payload, including the stats snapshot. No scheduler iterator crosses the queue.
class Output {
    using json = nlohmann::json;
    struct Token {
        std::string id;
        int value;
    };
    struct Accepted {
        std::string id;
    };
    struct Admitted {
        std::string id;
        int cached;
        double elapsed;
    };
    struct Finish {
        std::string id;
        const char* reason; // String literal.
    };
    struct Error {
        json id;
        const char* code;
        std::string message;
    };
    using Events = std::vector<std::variant<Token, Accepted, Admitted, Finish, Error, json>>;
    Events pending;
    SpscQueue<Events, 16> queue;
    Wakeup stop;
    std::exception_ptr failure;
    std::thread writer;

    static void append(std::string& buf, const json& event) {
        buf += event.dump(-1, ' ', false, json::error_handler_t::replace);
    }
    static void append(std::string& buf, Token& event) {
        // Keep the hot path free of JSON maps. Let the JSON library escape arbitrary IDs.
        buf += "{\"id\":";
        buf += json(std::move(event.id)).dump();
        buf += ",\"token\":";
        buf += std::to_string(event.value);
        buf += ",\"type\":\"token\"}";
    }
    static void append(std::string& buf, const Accepted& event) {
        append(buf, json{{"type", "accepted"}, {"id", event.id}});
    }
    static void append(std::string& buf, const Admitted& event) {
        append(buf, json{{"type", "admitted"},
                         {"id", event.id},
                         {"cached_tokens", event.cached},
                         {"queue_seconds", event.elapsed}});
    }
    static void append(std::string& buf, const Finish& event) {
        append(buf, json{{"type", "finish"}, {"id", event.id}, {"reason", event.reason}});
    }
    static void append(std::string& buf, const Error& event) {
        append(buf, json{{"type", "error"},
                         {"id", event.id},
                         {"code", event.code},
                         {"message", event.message}});
    }

    // An engine failure must be able to interrupt a full stdout pipe.
    class NonblockingStdout {
        int flags = fcntl(STDOUT_FILENO, F_GETFL);

    public:
        NonblockingStdout() {
            if (flags < 0 || fcntl(STDOUT_FILENO, F_SETFL, flags | O_NONBLOCK) < 0)
                throw std::system_error(errno, std::generic_category(), "configure stdout");
        }
        ~NonblockingStdout() { fcntl(STDOUT_FILENO, F_SETFL, flags); }
    };

    bool write_all(const std::string& buf) {
        size_t offset = 0;
        while (offset < buf.size()) {
            auto n = write(STDOUT_FILENO, buf.data() + offset, buf.size() - offset);
            if (n > 0) {
                offset += n;
                continue;
            }
            if (n < 0 && errno == EINTR)
                continue;
            if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK))
                throw std::system_error(n == 0 ? EIO : errno, std::generic_category(),
                                        "write stdout");
            pollfd fds[] = {{STDOUT_FILENO, POLLOUT, 0}, {stop.get(), POLLIN, 0}};
            if (poll(fds, 2, -1) < 0) {
                if (errno == EINTR)
                    continue;
                throw std::system_error(errno, std::generic_category(), "poll stdout");
            }
            if (fds[1].revents)
                return false;
        }
        return true;
    }

    void run() {
        // Deliver broken pipes as EPIPE on this thread, without changing process signal policy.
        sigset_t mask;
        sigemptyset(&mask);
        sigaddset(&mask, SIGPIPE);
        if (int rc = pthread_sigmask(SIG_BLOCK, &mask, nullptr))
            throw std::system_error(rc, std::generic_category(), "block SIGPIPE");
        NonblockingStdout stdout_mode;
        std::string buf;
        while (auto events = queue.pop(true)) {
            if (events->empty())
                return; // Ordered drain marker.
            buf.clear();
            for (auto& event : *events) {
                std::visit([&](auto& item) { append(buf, item); }, event);
                buf += '\n';
            }
            if (!write_all(buf))
                return;
        }
    }

public:
    explicit Output(std::function<void()> wake_input)
        : writer([this, wake = std::move(wake_input)] {
              try {
                  run();
              } catch (...) {
                  failure = std::current_exception();
                  queue.cancel();
                  wake();
              }
          }) {}

    ~Output() {
        if (writer.joinable()) {
            queue.cancel();
            stop.signal();
            writer.join();
        }
    }

    void snapshot(json event) { pending.emplace_back(std::move(event)); }
    void token(const json& id, int value) {
        pending.emplace_back(Token{id.get_ref<const std::string&>(), value});
    }
    void accepted(const json& id) {
        pending.emplace_back(Accepted{id.get_ref<const std::string&>()});
    }
    void admitted(const json& id, int cached, double elapsed) {
        pending.emplace_back(Admitted{id.get_ref<const std::string&>(), cached, elapsed});
    }
    void finish(const json& id, const char* reason) {
        pending.emplace_back(Finish{id.get_ref<const std::string&>(), reason});
    }
    void error(const json& id, const char* code, const std::string& message) {
        pending.emplace_back(Error{id, code, message});
    }

    void flush() {
        if (queue.cancelled() || (!pending.empty() && !queue.push(std::move(pending))))
            std::rethrow_exception(failure);
        pending.clear();
    }

    void drain() {
        flush();
        queue.push({});
        writer.join();
        if (failure)
            std::rethrow_exception(failure);
    }
};
} // namespace serving
