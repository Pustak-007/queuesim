// Random streams and a random reacting strategy against the engine, under the address and
// undefined-behaviour sanitizers and without exceptions. Checks the invariants of docs/engine.md
// after every message, with sizes large enough to reach the 128-bit fee arithmetic.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "queuesim/engine.hpp"

using namespace queuesim;

namespace {

struct Rng {  // xorshift64*, fixed seeds: the same run every time
    std::uint64_t s;
    std::uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    std::int64_t below(std::int64_t n) { return static_cast<std::int64_t>(next() % static_cast<std::uint64_t>(n)); }
};

int failures = 0;
std::map<std::int64_t, std::int64_t> reached;  // message kind (and reason) -> count
void check(bool ok, const char* what, std::uint64_t seed) {
    if (!ok && failures++ < 20) std::printf("seed %llu: %s\n", static_cast<unsigned long long>(seed), what);
}

std::vector<Event> stream(Rng& r, std::int64_t tick, std::int64_t n, std::int64_t big) {
    std::vector<Event> out;
    std::int64_t t = 0;
    const std::int64_t levels = ONE / tick;
    std::int64_t mid = (1 + r.below(levels - 1)) * tick;
    for (std::int64_t i = 0; i < n; ++i) {
        t += r.below(4);
        if (r.below(10) == 0) mid = std::min(ONE - tick, std::max(tick, mid + (r.below(7) - 3) * tick));
        const std::int64_t side = r.below(2);
        std::int64_t price = mid + (side == BID ? -1 : 1) * r.below(4) * tick;
        price = std::min(ONE - tick, std::max(tick, price));
        if (r.below(4) == 0)
            out.push_back({t, TRADE, side, price, 1 + r.below(big)});
        else
            out.push_back({t, LEVEL, side, price, r.below(3) == 0 ? 0 : r.below(big)});
    }
    if (r.below(2)) out.push_back({t + r.below(3), SETTLE, 0, 0, r.below(2)});
    return out;
}

void run(std::uint64_t seed, std::uint64_t& hash) {
    Rng r{seed * 0x9E3779B97F4A7C15ULL + 1};
    Config c;
    // ticks of 0.001 and 0.01 as on the venue, and a coarse one; finer ticks only make the scan
    // below slow (it looks at every level after every message)
    const std::int64_t ticks[] = {1'000, 10'000, 10'000, 250'000};
    c.tick = ticks[r.below(4)];
    c.feed_latency = r.below(4);
    c.order_latency = r.below(4);
    c.cancel_latency = r.below(4);
    c.queue_model = static_cast<int>(r.below(3));
    c.fee_rate = r.below(2) ? r.below(ONE + 1) : 0;
    c.rebate_rate = r.below(ONE + 1);
    const std::int64_t big = r.below(3) == 0 ? 1'000'000'000 : 50;
    auto events = stream(r, c.tick, r.below(400), big);
    check(config_ok(c), "config", seed);
    check(first_bad_event(c, events) == -1, "generated stream refused", seed);
    Engine e(c, events);
    Message m{};
    std::map<std::int64_t, std::int64_t> ahead, remaining;
    std::int64_t last = 0, id = 1;
    while (e.next(m)) {
        for (std::int64_t v : {m.time, m.kind, m.f[0], m.f[1], m.f[2], m.f[3], m.f[4]}) {
            hash ^= static_cast<std::uint64_t>(v);
            hash *= 1099511628211ULL;
        }
        ++reached[m.kind * 10 + (m.kind == FILL ? m.f[4] : m.kind == CANCELED ? m.f[2] : m.kind == REJECT ? m.f[1] : 0)];
        check(m.time >= last && e.now() == m.time, "clock", seed);
        last = m.time;
        const Account& a = e.account();
        check(a.cash + a.others_cash + a.venue_cash == 0, "cash not conserved", seed);
        check(a.position + a.others_position == 0, "shares not conserved", seed);
        check(a.fees >= 0 && a.rebates >= 0 && a.venue_cash >= 0, "fees", seed);
        std::int64_t best_bid = 0, best_ask = 0;
        for (std::int64_t p = c.tick; p < ONE; p += c.tick) {
            if (e.depth(BID, p) > 0) best_bid = p;
            if (best_ask == 0 && e.depth(ASK, p) > 0) best_ask = p;
            check(e.depth(BID, p) >= 0 && e.depth(ASK, p) >= 0, "negative depth", seed);
        }
        check(best_bid == 0 || best_ask == 0 || best_bid < best_ask, "others' book crossed", seed);
        for (const Order& o : e.orders()) {
            check(o.ahead >= 0 && o.ahead <= e.depth(static_cast<int>(o.side), o.price), "ahead", seed);
            check(!ahead.contains(o.id) || o.ahead <= ahead[o.id], "queue position grew", seed);
            check(o.remaining > 0 && (!remaining.contains(o.id) || o.remaining <= remaining[o.id]),
                  "remaining", seed);
            ahead[o.id] = o.ahead;
            remaining[o.id] = o.remaining;
            if (o.side == BID) check(best_ask == 0 || o.price < best_ask, "own bid crossed", seed);
            if (o.side == ASK) check(best_bid == 0 || o.price > best_bid, "own ask crossed", seed);
        }
        // react: place near the market, cancel, set timers; sometimes nonsense
        const std::int64_t roll = r.below(10);
        if (roll < 3) {
            const std::int64_t side = r.below(2);
            std::int64_t price = (side == BID ? best_bid : best_ask);
            if (price == 0) price = (1 + r.below(ONE / c.tick - 1)) * c.tick;
            price += (r.below(3) - 1) * c.tick;
            if (r.below(20) == 0) price += 1;  // off the tick
            e.place(r.below(30) == 0 ? id - 1 : id, side, price, r.below(20) == 0 ? 0 : 1 + r.below(big),
                    r.below(3) == 0);
            ++id;
        } else if (roll < 5 && id > 1) {
            e.cancel(1 + r.below(id));
        } else if (roll == 5) {
            check(e.timer(e.now() + r.below(3), 0), "timer", seed);
            check(!e.timer(e.now() - 1, 0) || e.now() == 0, "timer in the past accepted", seed);
        }
    }
    check(!e.clock_went_back(), "internal clock went back", seed);
}

}  // namespace

int main() {
    const std::uint64_t runs = 1'500;
    std::uint64_t first = 1469598103934665603ULL, second = first;
    for (std::uint64_t s = 0; s < runs; ++s) run(s, first);
    for (std::uint64_t s = 0; s < runs; ++s) run(s, second);
    check(first == second, "same seeds gave different bytes", 0);
    // what the runs reached: maker and taker fills, every way to be cancelled, every refusal but BAD_SIDE
    for (std::int64_t k : {FILL * 10, FILL * 10 + 1, CANCELED * 10 + ASKED, CANCELED * 10 + TOOK,
                           CANCELED * 10 + CROSSED, CANCELED * 10 + SETTLED, REJECT * 10 + CLOSED,
                           REJECT * 10 + BAD_PRICE, REJECT * 10 + BAD_SIZE, REJECT * 10 + DUPLICATE_ID,
                           REJECT * 10 + SELF_CROSS, REJECT * 10 + WOULD_TAKE, CANCEL_REJECT * 10, TIMER * 10})
        check(reached[k] >= 100, "a rule was reached fewer than 100 times", static_cast<std::uint64_t>(k));
    std::printf("%llu runs twice, hash %016llx, %d failures\n", static_cast<unsigned long long>(runs),
                static_cast<unsigned long long>(first), failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
