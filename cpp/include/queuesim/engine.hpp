// queuesim engine: one binary contract, the other traders' level-2 book, own orders with queue
// positions, latencies, fees and settlement. The rules are in docs/engine.md; the reference
// implementation is src/queuesim/reference.py and this file must give the same messages.
//
// Integers only: time in ns, prices in millionths of a dollar, sizes in lots of 0.01 share, cash in
// 1e-8 dollars (price times size), rates in millionths. No exceptions: errors are status codes.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <unordered_set>
#include <vector>

namespace queuesim {

__extension__ typedef __int128 i128;  // fee products reach 1e25

inline constexpr std::int64_t ONE = 1'000'000;
inline constexpr std::int64_t FEE_STEP = 1'000;
inline constexpr int BID = 0, ASK = 1;
inline constexpr std::int64_t LEVEL = 0, TRADE = 1, SETTLE = 2;
inline constexpr int PESSIMISTIC = 0, PRO_RATA = 1, OPTIMISTIC = 2;
inline constexpr std::int64_t MARKET = 0, ACK = 1, REJECT = 2, FILL = 3, CANCELED = 4,
                              CANCEL_REJECT = 5, TIMER = 6;
enum Reason : std::int64_t {
    CLOSED = 1, BAD_SIDE, BAD_PRICE, BAD_SIZE, DUPLICATE_ID, SELF_CROSS, WOULD_TAKE
};
enum WhyCanceled : std::int64_t { ASKED = 0, TOOK = 1, CROSSED = 2, SETTLED = 3 };

struct Config {
    std::int64_t tick = 1'000;
    std::int64_t feed_latency = 0;
    std::int64_t order_latency = 0;
    std::int64_t cancel_latency = 0;
    int queue_model = PESSIMISTIC;
    std::int64_t fee_rate = 0;
    std::int64_t rebate_rate = 0;
};

struct Event {  // (time, kind, side, price, size); for SETTLE the size is the outcome
    std::int64_t time, kind, side, price, size;
};

struct Message {  // what reaches the strategy: (time, kind, five fields)
    std::int64_t time, kind;
    std::array<std::int64_t, 5> f;
};

struct Account {
    std::int64_t cash = 0, position = 0, fees = 0, rebates = 0;
    std::int64_t others_cash = 0, others_position = 0, venue_cash = 0;
};

struct Order {
    std::int64_t id, side, price, remaining, ahead;
};

inline std::int64_t taker_fee(std::int64_t rate, std::int64_t price, std::int64_t size) {
    const i128 exact = static_cast<i128>(rate) * price * (ONE - price) * size;
    const i128 step = static_cast<i128>(1'000'000'000'000'000);  // 1e15
    return static_cast<std::int64_t>((exact + step - 1) / step) * FEE_STEP;
}

inline std::int64_t maker_rebate(std::int64_t rate, std::int64_t rebate_rate, std::int64_t price,
                                 std::int64_t size) {
    return static_cast<std::int64_t>(static_cast<i128>(rebate_rate) *
                                     taker_fee(rate, price, size) / ONE);
}

// Index of the first bad event, or -1. Same checks as spec.check_events.
inline std::int64_t first_bad_event(const Config& c, const std::vector<Event>& events) {
    std::int64_t last = 0;
    const auto n = static_cast<std::int64_t>(events.size());
    for (std::int64_t i = 0; i < n; ++i) {
        const Event& e = events[static_cast<std::size_t>(i)];
        if (e.time < last) return i;
        last = e.time;
        if (e.kind == SETTLE) {
            if (e.side != 0 || e.price != 0 || (e.size != 0 && e.size != 1) || i != n - 1) return i;
            continue;
        }
        if ((e.kind != LEVEL && e.kind != TRADE) || (e.side != BID && e.side != ASK)) return i;
        if (e.price <= 0 || e.price >= ONE || e.price % c.tick != 0) return i;
        if (e.size < 0 || (e.kind == TRADE && e.size == 0)) return i;
    }
    return -1;
}

inline bool config_ok(const Config& c) {
    return c.tick > 0 && c.tick < ONE && ONE % c.tick == 0 && c.feed_latency >= 0 &&
           c.order_latency >= 0 && c.cancel_latency >= 0 && c.queue_model >= PESSIMISTIC &&
           c.queue_model <= OPTIMISTIC && c.fee_rate >= 0 && c.fee_rate <= ONE &&
           c.rebate_rate >= 0 && c.rebate_rate <= ONE;
}

// Is `price` at least as good as `than` for an order resting on `side`?
inline bool at_least_as_good(std::int64_t side, std::int64_t price, std::int64_t than) {
    return side == BID ? price >= than : price <= than;
}

class Engine {
public:
    // The caller checks config_ok and first_bad_event first (the Python wrapper does).
    Engine(const Config& config, std::vector<Event> events)
        : c_(config), events_(std::move(events)),
          levels_(static_cast<std::size_t>(ONE / config.tick)) {}

    std::int64_t now() const { return now_; }
    bool clock_went_back() const { return went_back_; }
    const Account& account() const { return acc_; }
    const std::vector<Order>& orders() const { return orders_; }
    std::int64_t depth(int side, std::int64_t price) const {
        if (price <= 0 || price >= ONE || price % c_.tick != 0) return 0;
        return get(side, price);
    }

    void place(std::int64_t id, std::int64_t side, std::int64_t price, std::int64_t size,
               bool post_only) {
        push({now_ + c_.order_latency, ARRIVAL, ++seq_, 0, {0, id, side, price, size, post_only ? 1 : 0}});
    }
    void cancel(std::int64_t id) {
        push({now_ + c_.cancel_latency, ARRIVAL, ++seq_, 0, {1, id, 0, 0, 0, 0}});
    }
    bool timer(std::int64_t at, std::int64_t id) {
        if (at < now_) return false;
        push({at, TIMER_CLASS, ++seq_, 0, {TIMER, id, 0, 0, 0, 0}});
        return true;
    }

    // Runs the venue until the next message reaches the strategy. False when nothing is left.
    bool next(Message& out) {
        for (;;) {
            const bool have_market = cursor_ < events_.size();
            const bool have_feed = fed_ < cursor_;
            if (!have_market && !have_feed && heap_.empty()) return false;
            // The three sources, each in order; take the smallest key.
            Key best{INT64_MAX, 9, 0, 0};
            int from = -1;
            if (have_market) {
                const Key k{events_[cursor_].time, MARKET_CLASS, static_cast<std::int64_t>(cursor_), 0};
                if (k < best) best = k, from = 0;
            }
            if (have_feed) {
                const Key k{events_[fed_].time + c_.feed_latency, DELIVERY,
                            static_cast<std::int64_t>(fed_), 0};
                if (k < best) best = k, from = 1;
            }
            if (!heap_.empty() && heap_.top().key() < best) best = heap_.top().key(), from = 2;
            if (best.time < clock_) went_back_ = true;  // must never happen; the fuzz test checks
            clock_ = best.time;
            if (from == 0) {
                market(cursor_);
                ++cursor_;
            } else if (from == 1) {
                const Event& e = events_[fed_++];
                out = {best.time, MARKET, {e.kind, e.side, e.price, e.size, 0}};
                now_ = best.time;
                return true;
            } else {
                const Item item = heap_.top();
                heap_.pop();
                if (item.cls == ARRIVAL) {
                    arrival(item.time, item.number, item.payload);
                } else {
                    now_ = item.time;
                    out = {item.time, item.payload[0],
                           {item.payload[1], item.payload[2], item.payload[3], item.payload[4],
                            item.payload[5]}};
                    return true;
                }
            }
        }
    }

private:
    static constexpr std::int64_t MARKET_CLASS = 0, ARRIVAL = 1, DELIVERY = 2, TIMER_CLASS = 3;
    static constexpr std::int64_t ARRIVAL_ORIGIN = std::int64_t{1} << 40;

    struct Key {
        std::int64_t time, cls, number, part;
        bool operator<(const Key& o) const {
            if (time != o.time) return time < o.time;
            if (cls != o.cls) return cls < o.cls;
            if (number != o.number) return number < o.number;
            return part < o.part;
        }
    };
    struct Item {
        std::int64_t time, cls, number, part;
        std::array<std::int64_t, 6> payload;
        Key key() const { return {time, cls, number, part}; }
    };
    struct Later {
        bool operator()(const Item& a, const Item& b) const { return b.key() < a.key(); }
    };

    void push(const Item& item) { heap_.push(item); }

    std::int64_t send(std::int64_t time, std::int64_t origin, std::int64_t part,
                      std::array<std::int64_t, 6> message) {
        push({time + c_.feed_latency, DELIVERY, origin, part, message});
        return part + 1;
    }

    std::size_t index(std::int64_t price) const { return static_cast<std::size_t>(price / c_.tick); }
    // The others' depth at a level. The arrays (one slot per tick: 2 x 1e6 with a tick of 1) are
    // made at the first level with a size, so a stream of trades alone, as in the no-book setups,
    // needs none: 1,500 engines at once once took 24 GB on Linux.
    std::int64_t get(std::int64_t side, std::int64_t price) const {
        const auto& d = depth_[static_cast<std::size_t>(side)];
        return d.empty() ? 0 : d[index(price)];
    }

    // Best price of the others on a side, 0 if empty. Kept up to date by set_depth.
    std::int64_t best(std::int64_t side) const { return best_[static_cast<std::size_t>(side)]; }

    void set_depth(std::int64_t side, std::int64_t price, std::int64_t size) {
        if (depth_[0].empty()) {
            if (size == 0) return;  // all levels are empty and stay so; best_ is 0 on both sides
            depth_[0].assign(levels_, 0);
            depth_[1].assign(levels_, 0);
        }
        depth_[static_cast<std::size_t>(side)][index(price)] = size;
        auto& b = best_[static_cast<std::size_t>(side)];
        if (size > 0) {
            if (b == 0 || !at_least_as_good(side, b, price)) b = price;  // empty or strictly better
            return;
        }
        if (b != price) return;
        // The best level emptied: look for the next one.
        const auto& d = depth_[static_cast<std::size_t>(side)];
        b = 0;
        if (side == BID) {
            for (std::size_t i = index(price); i-- > 1;)
                if (d[i] > 0) { b = static_cast<std::int64_t>(i) * c_.tick; break; }
        } else {
            for (std::size_t i = index(price) + 1; i < levels_; ++i)
                if (d[i] > 0) { b = static_cast<std::int64_t>(i) * c_.tick; break; }
        }
    }

    // Others at a level now hold `size`; less than before without a trade means cancels.
    void set_level(std::int64_t side, std::int64_t price, std::int64_t size) {
        const std::int64_t old = get(side, price);
        if (size < old) {
            const std::int64_t gone = old - size;
            for (Order& o : orders_) {
                if (o.side != side || o.price != price) continue;
                if (c_.queue_model == PESSIMISTIC) {
                    o.ahead = std::min(o.ahead, size);
                } else if (c_.queue_model == PRO_RATA) {
                    const auto share = static_cast<std::int64_t>(static_cast<i128>(o.ahead) * gone / old);
                    o.ahead = std::min(o.ahead - share, size);
                } else {
                    o.ahead = std::max<std::int64_t>(0, o.ahead - gone);
                }
            }
        }
        if (size != old) set_depth(side, price, size);
    }

    std::int64_t fill(std::int64_t time, std::int64_t origin, std::int64_t part, Order& o,
                      std::int64_t price, std::int64_t size, bool maker) {
        const std::int64_t paid = o.side == BID ? price * size : -price * size;
        const std::int64_t got = o.side == BID ? size : -size;
        const std::int64_t fee_of_taker = taker_fee(c_.fee_rate, price, size);
        std::int64_t net_fee;
        if (maker) {
            const std::int64_t rebate = maker_rebate(c_.fee_rate, c_.rebate_rate, price, size);
            acc_.cash += rebate - paid;
            acc_.rebates += rebate;
            acc_.others_cash += paid - fee_of_taker;
            acc_.venue_cash += fee_of_taker - rebate;
            net_fee = -rebate;
        } else {
            acc_.cash -= paid + fee_of_taker;
            acc_.fees += fee_of_taker;
            acc_.others_cash += paid;
            acc_.venue_cash += fee_of_taker;
            net_fee = fee_of_taker;
        }
        acc_.position += got;
        acc_.others_position -= got;
        o.remaining -= size;
        return send(time, origin, part, {FILL, o.id, price, size, net_fee, maker ? 1 : 0});
    }

    // Own resting orders of a side: best price first, then by arrival. Indices into orders_.
    void in_priority(std::int64_t side, std::vector<std::size_t>& out) const {
        out.clear();
        for (std::size_t i = 0; i < orders_.size(); ++i)
            if (orders_[i].side == side) out.push_back(i);
        std::stable_sort(out.begin(), out.end(), [&](std::size_t a, std::size_t b) {
            const auto pa = orders_[a].price, pb = orders_[b].price;
            return side == BID ? pa > pb : pa < pb;
        });
    }

    void drop_done() {
        std::erase_if(orders_, [](const Order& o) { return o.remaining <= 0; });
    }

    // Others' depth on `side` at prices that cross an own order at `price` on the other side.
    std::int64_t crossing_depth(std::int64_t side, std::int64_t price) const {
        const auto& d = depth_[static_cast<std::size_t>(side)];
        std::int64_t sum = 0;
        if (d.empty()) return 0;
        if (side == ASK) {
            for (std::size_t i = 1; i <= index(price) && i < levels_; ++i) sum += d[i];
        } else {
            for (std::size_t i = index(price); i < levels_; ++i) sum += d[i];
        }
        return sum;
    }

    std::int64_t cross(std::int64_t time, std::int64_t origin, std::int64_t part) {
        for (std::int64_t side : {std::int64_t{BID}, std::int64_t{ASK}}) {
            const std::int64_t other = 1 - side;
            const std::int64_t b = best(other);
            bool any = false;
            for (const Order& o : orders_)
                if (o.side == side && b != 0 && at_least_as_good(side, o.price, b)) any = true;
            if (!any) continue;
            in_priority(side, scratch_);
            std::int64_t taken = 0;
            for (std::size_t i : scratch_) {
                Order& o = orders_[i];
                const std::int64_t crossing = crossing_depth(other, o.price);
                if (crossing == 0) continue;
                const std::int64_t size = std::min(o.remaining, std::max<std::int64_t>(0, crossing - taken));
                if (size > 0) {
                    part = fill(time, origin, part, o, o.price, size, true);
                    taken += size;
                }
                if (o.remaining > 0) {
                    part = send(time, origin, part, {CANCELED, o.id, o.remaining, CROSSED, 0, 0});
                    o.remaining = 0;
                }
            }
            drop_done();
        }
        return part;
    }

    void market(std::size_t number) {
        const Event& e = events_[number];
        const auto origin = static_cast<std::int64_t>(number);
        std::int64_t part = 1;  // part 0 is the market message itself, sent by the feed cursor
        if (e.kind == LEVEL) {
            set_level(e.side, e.price, e.size);
            if (e.size > 0) {  // the newer message wins
                const std::int64_t other = 1 - e.side;
                while (best(other) != 0 && at_least_as_good(e.side, e.price, best(other)))
                    set_level(other, best(other), 0);
            }
            if (!orders_.empty()) cross(e.time, origin, part);
        } else if (e.kind == TRADE) {
            const std::int64_t passive = 1 - e.side;
            const std::int64_t left = get(passive, e.price) - e.size;
            set_depth(passive, e.price, left > 0 ? left : 0);
            bool any = false;
            for (const Order& o : orders_)
                if (o.side == passive && at_least_as_good(passive, o.price, e.price)) any = true;
            if (!any) return;
            in_priority(passive, scratch_);
            std::int64_t taken = 0;
            for (std::size_t i : scratch_) {
                Order& o = orders_[i];
                if (!at_least_as_good(passive, o.price, e.price)) continue;
                const std::int64_t in_front = o.price == e.price ? o.ahead : 0;
                const std::int64_t size =
                    std::min(o.remaining, std::max<std::int64_t>(0, e.size - in_front - taken));
                if (size > 0) {
                    part = fill(e.time, origin, part, o, o.price, size, true);
                    taken += size;
                }
            }
            for (Order& o : orders_)
                if (o.side == passive && at_least_as_good(passive, o.price, e.price))
                    o.ahead = std::max<std::int64_t>(0, o.ahead - e.size);
            drop_done();
        } else {  // SETTLE
            for (const Order& o : orders_)
                part = send(e.time, origin, part, {CANCELED, o.id, o.remaining, SETTLED, 0, 0});
            orders_.clear();
            acc_.cash += acc_.position * e.size * ONE;
            acc_.others_cash += acc_.others_position * e.size * ONE;
            acc_.position = acc_.others_position = 0;
            settled_ = true;
        }
    }

    std::int64_t check(std::int64_t id, std::int64_t side, std::int64_t price, std::int64_t size,
                       std::int64_t post_only) const {
        if (settled_) return CLOSED;
        if (side != BID && side != ASK) return BAD_SIDE;
        if (price <= 0 || price >= ONE || price % c_.tick != 0) return BAD_PRICE;
        if (size <= 0) return BAD_SIZE;
        if (ids_.contains(id)) return DUPLICATE_ID;
        for (const Order& o : orders_)
            if (o.side == 1 - side && at_least_as_good(side, price, o.price)) return SELF_CROSS;
        const std::int64_t b = best(1 - side);
        if (post_only && b != 0 && at_least_as_good(side, price, b)) return WOULD_TAKE;
        return 0;
    }

    void arrival(std::int64_t time, std::int64_t number, const std::array<std::int64_t, 6>& m) {
        const std::int64_t origin = ARRIVAL_ORIGIN + number;
        const std::int64_t id = m[1];
        if (m[0] == 1) {
            for (std::size_t i = 0; i < orders_.size(); ++i) {
                if (orders_[i].id != id) continue;
                send(time, origin, 0, {CANCELED, id, orders_[i].remaining, ASKED, 0, 0});
                orders_.erase(orders_.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
            send(time, origin, 0, {CANCEL_REJECT, id, 0, 0, 0, 0});
            return;
        }
        const std::int64_t side = m[2], price = m[3], size = m[4], post_only = m[5];
        const std::int64_t reason = check(id, side, price, size, post_only);
        ids_.insert(id);
        if (reason != 0) {
            send(time, origin, 0, {REJECT, id, reason, 0, 0, 0});
            return;
        }
        std::int64_t part = send(time, origin, 0, {ACK, id, side, price, size, post_only});
        Order o{id, side, price, size, 0};
        const std::int64_t other = 1 - side;
        if (best(other) != 0 && at_least_as_good(side, price, best(other))) {
            while (o.remaining > 0 && best(other) != 0 && at_least_as_good(side, price, best(other))) {
                const std::int64_t level = best(other);
                const std::int64_t take = std::min(o.remaining, get(other, level));
                set_depth(other, level, get(other, level) - take);
                part = fill(time, origin, part, o, level, take, false);
            }
            if (o.remaining > 0) send(time, origin, part, {CANCELED, id, o.remaining, TOOK, 0, 0});
            return;
        }
        o.ahead = get(side, price);
        orders_.push_back(o);
    }

    Config c_;
    std::vector<Event> events_;
    std::size_t levels_;
    std::array<std::vector<std::int64_t>, 2> depth_;
    std::array<std::int64_t, 2> best_{0, 0};
    std::vector<Order> orders_;
    std::unordered_set<std::int64_t> ids_;  // ids of all orders that reached the venue
    std::vector<std::size_t> scratch_;
    std::priority_queue<Item, std::vector<Item>, Later> heap_;
    std::size_t cursor_ = 0;  // next market event for the venue
    std::size_t fed_ = 0;     // next market event for the strategy's feed
    std::int64_t seq_ = 0;
    std::int64_t now_ = 0;
    std::int64_t clock_ = 0;  // time of the last internal event
    bool went_back_ = false;
    bool settled_ = false;
    Account acc_;
};

}  // namespace queuesim
