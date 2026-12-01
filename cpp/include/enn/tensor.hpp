#pragma once
// A minimal [channels x length] float tensor for 1D signals.
// Row-major: element (c, i) lives at data[c * length + i].
#include <cstddef>
#include <vector>

namespace enn {

struct Tensor {
    std::size_t channels = 0;
    std::size_t length = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(std::size_t c, std::size_t l, float fill = 0.0f) : channels(c), length(l), data(c * l, fill) {}

    float& operator()(std::size_t c, std::size_t i) { return data[c * length + i]; }
    float operator()(std::size_t c, std::size_t i) const { return data[c * length + i]; }
    std::size_t size() const { return data.size(); }
};

}  // namespace enn
