// Minimal host stand-in for Vitis HLS hls::stream, so tb.cpp + top.cpp build with plain g++
// (`make -C fpga/jacobi_cordic/hls host-csim`). Vitis HLS uses its own header instead.
#pragma once
#include <deque>
#include <stdexcept>
namespace hls {
template <typename T> class stream {
    std::deque<T> q;
public:
    void write(const T &x) { q.push_back(x); }
    T read() { if (q.empty()) throw std::runtime_error("read from empty hls::stream"); T x = q.front(); q.pop_front(); return x; }
    bool empty() const { return q.empty(); }
};
}
