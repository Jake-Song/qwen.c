#pragma once
#include <array>
#include <atomic>
#include <cerrno>
#include <optional>
#include <semaphore.h>
#include <system_error>
#include <utility>

// One producer owns the write cursor, one consumer owns the read cursor.
// POSIX counting semaphores publish initialized slots and return them for reuse.
// Only the producer can wait for space. The consumer waits only when idle.
template <class T, size_t Capacity>
class SpscQueue {
    static_assert(Capacity > 0);

    class Semaphore {
        sem_t value;

    public:
        explicit Semaphore(unsigned count) {
            if (sem_init(&value, 0, count) < 0)
                throw std::system_error(errno, std::generic_category(), "sem_init");
        }
        ~Semaphore() { sem_destroy(&value); }
        Semaphore(const Semaphore&) = delete;
        Semaphore& operator=(const Semaphore&) = delete;

        bool take(bool wait) {
            while ((wait ? sem_wait(&value) : sem_trywait(&value)) < 0) {
                if (errno == EINTR)
                    continue;
                if (!wait && errno == EAGAIN)
                    return false;
                throw std::system_error(errno, std::generic_category(), "queue wait");
            }
            return true;
        }
        void post() { sem_post(&value); }
    };

    std::array<T, Capacity> slots{};
    alignas(64) size_t write = 0;
    Semaphore space{Capacity};
    alignas(64) size_t read = 0;
    Semaphore ready{0};
    std::atomic<bool> stopped{false};

public:
    bool push(T&& item) {
        if (stopped.load())
            return false;
        space.take(true);
        if (stopped.load())
            return false;
        slots[write] = std::move(item);
        write = (write + 1) % Capacity;
        ready.post();
        return true;
    }

    std::optional<T> pop(bool wait) {
        if (stopped.load() || !ready.take(wait) || stopped.load())
            return std::nullopt;
        auto item = std::move(slots[read]);
        read = (read + 1) % Capacity;
        space.post();
        return item;
    }

    bool cancelled() const { return stopped.load(); }

    // Exceptional shutdown from either side. Wake a waiter without publishing a fake slot.
    void cancel() {
        if (!stopped.exchange(true)) {
            space.post();
            ready.post();
        }
    }
};
