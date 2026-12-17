// Python module queuesim._core. Use queuesim.Engine, which checks its input first.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "queuesim/engine.hpp"
#include "queuesim/quote.hpp"

namespace py = pybind11;
using namespace queuesim;

namespace {

std::vector<Event> to_events(const py::array_t<std::int64_t, py::array::c_style>& a) {
    if (a.ndim() != 2 || a.shape(1) != 5) throw std::invalid_argument("events: shape (n, 5)");
    auto r = a.unchecked<2>();
    std::vector<Event> out(static_cast<std::size_t>(r.shape(0)));
    for (py::ssize_t i = 0; i < r.shape(0); ++i)
        out[static_cast<std::size_t>(i)] = {r(i, 0), r(i, 1), r(i, 2), r(i, 3), r(i, 4)};
    return out;
}

py::tuple to_tuple(const Message& m) {
    return py::make_tuple(m.time, m.kind, m.f[0], m.f[1], m.f[2], m.f[3], m.f[4]);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ engine. Use queuesim.Engine instead of this module.";

    py::class_<Config>(m, "Config")
        .def(py::init<>())
        .def_readwrite("tick", &Config::tick)
        .def_readwrite("feed_latency", &Config::feed_latency)
        .def_readwrite("order_latency", &Config::order_latency)
        .def_readwrite("cancel_latency", &Config::cancel_latency)
        .def_readwrite("queue_model", &Config::queue_model)
        .def_readwrite("fee_rate", &Config::fee_rate)
        .def_readwrite("rebate_rate", &Config::rebate_rate);

    m.def("config_ok", &config_ok);
    m.def("first_bad_event", [](const Config& c, const py::array_t<std::int64_t, py::array::c_style>& a) {
        return first_bad_event(c, to_events(a));
    });
    m.def("taker_fee", &taker_fee);
    m.def("maker_rebate", &maker_rebate);

    py::class_<Engine>(m, "Engine")
        .def(py::init([](const Config& c, const py::array_t<std::int64_t, py::array::c_style>& a) {
            auto events = to_events(a);
            if (!config_ok(c)) throw std::invalid_argument("bad config");
            if (first_bad_event(c, events) >= 0) throw std::invalid_argument("bad event");
            return Engine(c, std::move(events));
        }))
        .def("next",
             [](Engine& e) -> py::object {
                 Message msg{};
                 if (!e.next(msg)) return py::none();
                 return to_tuple(msg);
             })
        .def("place", &Engine::place, py::arg("order_id"), py::arg("side"), py::arg("price"),
             py::arg("size"), py::arg("post_only") = false)
        .def("cancel", &Engine::cancel)
        .def("timer",
             [](Engine& e, std::int64_t at, std::int64_t id) {
                 if (!e.timer(at, id)) throw std::invalid_argument("a timer in the past");
             })
        .def("run",
             [](Engine& e) {
                 // Every message to a strategy that does nothing: (count, FNV-1a of the bytes).
                 Message msg{};
                 std::uint64_t h = 1469598103934665603ULL;
                 std::int64_t n = 0;
                 auto eat = [&](std::int64_t v) {
                     auto u = static_cast<std::uint64_t>(v);
                     for (int i = 0; i < 8; ++i) {
                         h ^= (u >> (8 * i)) & 0xffU;
                         h *= 1099511628211ULL;
                     }
                 };
                 {
                     py::gil_scoped_release release;
                     while (e.next(msg)) {
                         ++n;
                         eat(msg.time);
                         eat(msg.kind);
                         for (auto v : msg.f) eat(v);
                     }
                 }
                 return py::make_tuple(n, h);
             })
        .def(
            "run_quoting",
            [](Engine& e, std::int64_t tick, std::int64_t size, bool collect) {
                // The C++ twin of generate.QuoteAtTouch drives the engine to the end. Returns
                // (messages, FNV-1a hash) and, with `collect`, all messages as an (n, 7) array.
                QuoteAtTouch strategy(tick, size);
                std::vector<Message> kept;
                Message msg{};
                std::uint64_t h = 1469598103934665603ULL;
                std::int64_t n = 0;
                {
                    py::gil_scoped_release release;
                    while (e.next(msg)) {
                        ++n;
                        for (std::int64_t v : {msg.time, msg.kind, msg.f[0], msg.f[1], msg.f[2], msg.f[3], msg.f[4]}) {
                            auto u = static_cast<std::uint64_t>(v);
                            for (int i = 0; i < 8; ++i) {
                                h ^= (u >> (8 * i)) & 0xffU;
                                h *= 1099511628211ULL;
                            }
                        }
                        if (collect) kept.push_back(msg);
                        strategy.on(e, msg);
                    }
                }
                py::array_t<std::int64_t> out({static_cast<py::ssize_t>(kept.size()), py::ssize_t{7}});
                auto w = out.mutable_unchecked<2>();
                for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(kept.size()); ++i) {
                    const Message& k = kept[static_cast<std::size_t>(i)];
                    w(i, 0) = k.time;
                    w(i, 1) = k.kind;
                    for (py::ssize_t j = 0; j < 5; ++j) w(i, 2 + j) = k.f[static_cast<std::size_t>(j)];
                }
                return py::make_tuple(n, h, out);
            },
            py::arg("tick"), py::arg("size"), py::arg("collect") = false)
        .def_property_readonly("now", &Engine::now)
        .def_property_readonly("clock_went_back", &Engine::clock_went_back)
        .def("orders",
             [](const Engine& e) {
                 py::list out;
                 for (const Order& o : e.orders())
                     out.append(py::make_tuple(o.id, o.side, o.price, o.remaining, o.ahead));
                 return out;
             })
        .def("depth", &Engine::depth)
        .def("account", [](const Engine& e) {
            const Account& a = e.account();
            return py::make_tuple(a.cash, a.position, a.fees, a.rebates, a.others_cash,
                                  a.others_position, a.venue_cash);
        });
}
