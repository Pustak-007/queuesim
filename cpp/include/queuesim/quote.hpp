// A simple strategy in C++ for the throughput benchmark: one post-only order on each side at the
// best price of its own view of the book (built from the messages it received), moved by cancel and
// replace when that best price changes. Its twin in Python is queuesim.generate.QuoteAtTouch; both must
// send the same orders, which the benchmark checks.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "queuesim/engine.hpp"

namespace queuesim {

class QuoteAtTouch {
public:
    QuoteAtTouch(std::int64_t tick, std::int64_t size)
        : tick_(tick), size_(size), levels_(static_cast<std::size_t>(ONE / tick)) {
        view_[0].assign(levels_, 0);
        view_[1].assign(levels_, 0);
    }

    void on(Engine& e, const Message& m) {
        if (m.kind == MARKET) {
            if (m.f[0] == SETTLE) {
                done_ = true;
            } else if (m.f[0] == LEVEL) {
                set(m.f[1], m.f[2], m.f[3]);
            } else {
                const std::int64_t passive = 1 - m.f[1];
                const std::int64_t left = at(passive, m.f[2]) - m.f[3];
                set(passive, m.f[2], left > 0 ? left : 0);
            }
        } else if (m.kind == FILL || m.kind == CANCELED || m.kind == REJECT || m.kind == CANCEL_REJECT) {
            for (Live& o : live_) {
                if (!o.on || o.id != m.f[0]) continue;
                if (m.kind == FILL) {
                    o.remaining -= m.f[2];
                    if (o.remaining == 0) o.on = false;
                } else if (m.kind != CANCEL_REJECT) {
                    o.on = false;
                }
            }
        }
        if (m.kind != MARKET || done_) return;  // acts only on market data, and not after settlement
        for (std::int64_t side : {std::int64_t{BID}, std::int64_t{ASK}}) {
            const std::int64_t target = best_[static_cast<std::size_t>(side)];
            if (target == 0) continue;
            Live& o = live_[static_cast<std::size_t>(side)];
            if (!o.on) {
                e.place(next_id_, side, target, size_, true);
                o = {true, next_id_++, target, size_, false};
            } else if (o.price != target && !o.cancelling) {
                e.cancel(o.id);
                o.cancelling = true;
            }
        }
    }

private:
    struct Live {
        bool on = false;
        std::int64_t id = 0, price = 0, remaining = 0;
        bool cancelling = false;
    };

    std::int64_t& at(std::int64_t side, std::int64_t price) {
        return view_[static_cast<std::size_t>(side)][static_cast<std::size_t>(price / tick_)];
    }

    void set(std::int64_t side, std::int64_t price, std::int64_t size) {
        at(side, price) = size;
        auto& b = best_[static_cast<std::size_t>(side)];
        if (size > 0) {
            if (b == 0 || !at_least_as_good(side, b, price)) b = price;
            return;
        }
        if (b != price) return;
        const auto& d = view_[static_cast<std::size_t>(side)];
        b = 0;
        const auto start = static_cast<std::size_t>(price / tick_);
        if (side == BID) {
            for (std::size_t i = start; i-- > 1;)
                if (d[i] > 0) { b = static_cast<std::int64_t>(i) * tick_; break; }
        } else {
            for (std::size_t i = start + 1; i < levels_; ++i)
                if (d[i] > 0) { b = static_cast<std::int64_t>(i) * tick_; break; }
        }
    }

    std::int64_t tick_, size_;
    std::size_t levels_;
    std::array<std::vector<std::int64_t>, 2> view_;
    std::array<std::int64_t, 2> best_{0, 0};
    std::array<Live, 2> live_{};
    std::int64_t next_id_ = 1;
    bool done_ = false;
};

}  // namespace queuesim
