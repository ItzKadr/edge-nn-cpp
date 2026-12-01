#include "enn/layers.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace enn {

// ---------------- Conv1d ----------------
Conv1d::Conv1d(std::size_t in_ch, std::size_t out_ch, std::size_t kernel, std::size_t pad,
               std::vector<float> weight, std::vector<float> bias)
    : in_(in_ch), out_(out_ch), k_(kernel), pad_(pad), weight_(std::move(weight)), bias_(std::move(bias)) {
    if (k_ == 0) throw std::invalid_argument("Conv1d: kernel must be > 0");
    if (weight_.size() != out_ * in_ * k_) throw std::invalid_argument("Conv1d: weight size mismatch");
    if (bias_.size() != out_) throw std::invalid_argument("Conv1d: bias size mismatch");
}

Tensor Conv1d::forward(const Tensor& x) const {
    if (x.channels != in_) throw std::invalid_argument("Conv1d: input channels mismatch");
    if (x.length + 2 * pad_ < k_) throw std::invalid_argument("Conv1d: input shorter than kernel");
    const std::size_t L = x.length;
    const std::size_t Lout = L + 2 * pad_ - k_ + 1;
    Tensor y(out_, Lout);
    for (std::size_t o = 0; o < out_; ++o) {
        const float* w_o = &weight_[o * in_ * k_];
        for (std::size_t j = 0; j < Lout; ++j) {
            float acc = bias_[o];
            for (std::size_t c = 0; c < in_; ++c) {
                const float* w = w_o + c * k_;
                for (std::size_t t = 0; t < k_; ++t) {
                    // input index j + t - pad; skip the zero padding instead of materialising it
                    const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(j + t) - static_cast<std::ptrdiff_t>(pad_);
                    if (idx >= 0 && idx < static_cast<std::ptrdiff_t>(L)) acc += w[t] * x(c, static_cast<std::size_t>(idx));
                }
            }
            y(o, j) = acc;
        }
    }
    return y;
}

std::string Conv1d::describe() const {
    std::ostringstream s;
    s << "Conv1d(" << in_ << "->" << out_ << ", k=" << k_ << ", pad=" << pad_ << ")";
    return s.str();
}

// ---------------- ReLU ----------------
Tensor ReLU::forward(const Tensor& x) const {
    Tensor y = x;
    for (float& v : y.data) v = std::max(v, 0.0f);
    return y;
}

// ---------------- MaxPool1d ----------------
MaxPool1d::MaxPool1d(std::size_t kernel) : k_(kernel) {
    if (k_ == 0) throw std::invalid_argument("MaxPool1d: kernel must be > 0");
}

Tensor MaxPool1d::forward(const Tensor& x) const {
    const std::size_t Lout = x.length / k_;   // floor, like PyTorch with stride == kernel
    Tensor y(x.channels, Lout);
    for (std::size_t c = 0; c < x.channels; ++c)
        for (std::size_t j = 0; j < Lout; ++j) {
            float m = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < k_; ++t) m = std::max(m, x(c, j * k_ + t));
            y(c, j) = m;
        }
    return y;
}

std::string MaxPool1d::describe() const { return "MaxPool1d(k=" + std::to_string(k_) + ")"; }

// ---------------- GlobalAvgPool ----------------
Tensor GlobalAvgPool::forward(const Tensor& x) const {
    if (x.length == 0) throw std::invalid_argument("GlobalAvgPool: empty input");
    Tensor y(x.channels, 1);
    for (std::size_t c = 0; c < x.channels; ++c) {
        double s = 0.0;
        for (std::size_t i = 0; i < x.length; ++i) s += x(c, i);
        y(c, 0) = static_cast<float>(s / static_cast<double>(x.length));
    }
    return y;
}

// ---------------- Linear ----------------
Linear::Linear(std::size_t in_f, std::size_t out_f, std::vector<float> weight, std::vector<float> bias)
    : in_(in_f), out_(out_f), weight_(std::move(weight)), bias_(std::move(bias)) {
    if (weight_.size() != out_ * in_) throw std::invalid_argument("Linear: weight size mismatch");
    if (bias_.size() != out_) throw std::invalid_argument("Linear: bias size mismatch");
}

Tensor Linear::forward(const Tensor& x) const {
    if (x.size() != in_) throw std::invalid_argument("Linear: input size mismatch");
    Tensor y(out_, 1);
    for (std::size_t o = 0; o < out_; ++o) {
        float acc = bias_[o];
        const float* w = &weight_[o * in_];
        for (std::size_t i = 0; i < in_; ++i) acc += w[i] * x.data[i];
        y(o, 0) = acc;
    }
    return y;
}

std::string Linear::describe() const {
    std::ostringstream s;
    s << "Linear(" << in_ << "->" << out_ << ")";
    return s.str();
}

}  // namespace enn
