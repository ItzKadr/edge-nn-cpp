#include "enn/quant.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace enn {

std::int8_t quantize_value(float x, float scale) {
    const float q = std::nearbyint(x / scale);   // round half to even, like PyTorch
    return static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
}

QuantizedTensor quantize_per_channel(const std::vector<float>& w, std::size_t channels) {
    if (channels == 0 || w.size() % channels != 0) throw std::invalid_argument("quantize_per_channel: bad shape");
    const std::size_t per = w.size() / channels;
    QuantizedTensor q;
    q.values.resize(w.size());
    q.scales.resize(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        float maxabs = 0.0f;
        for (std::size_t i = 0; i < per; ++i) maxabs = std::max(maxabs, std::fabs(w[c * per + i]));
        const float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;   // all-zero channel: any scale works
        q.scales[c] = scale;
        for (std::size_t i = 0; i < per; ++i) q.values[c * per + i] = quantize_value(w[c * per + i], scale);
    }
    return q;
}

float activation_scale(std::vector<float> abs_values, CalibMethod method) {
    if (abs_values.empty()) return 1.0f;
    float range = 0.0f;
    switch (method) {
        case CalibMethod::MaxAbs:
            range = *std::max_element(abs_values.begin(), abs_values.end());
            break;
        case CalibMethod::Percentile:
            // TODO: clip the range at the 99.99th percentile of abs_values instead of the max.
            // Hint: std::nth_element finds the k-th smallest value in O(n) without a full sort.
            // Until this is written, Percentile falls back to MaxAbs.
            range = *std::max_element(abs_values.begin(), abs_values.end());
            break;
    }
    return range > 0.0f ? range / 127.0f : 1.0f;
}

// ---------------- QConv1d ----------------
QConv1d::QConv1d(const Conv1d& fp, float input_scale)
    : in_(fp.in_ch()), out_(fp.out_ch()), k_(fp.kernel()), pad_(fp.pad()),
      wq_(quantize_per_channel(fp.weight(), fp.out_ch())), bias_(fp.bias()), in_scale_(input_scale) {}

Tensor QConv1d::forward(const Tensor& x) const {
    if (x.channels != in_) throw std::invalid_argument("QConv1d: input channels mismatch");
    const std::size_t L = x.length;
    const std::size_t Lout = L + 2 * pad_ - k_ + 1;

    std::vector<std::int8_t> xq(x.size());   // quantize the input once
    for (std::size_t i = 0; i < x.size(); ++i) xq[i] = quantize_value(x.data[i], in_scale_);

    Tensor y(out_, Lout);
    for (std::size_t o = 0; o < out_; ++o) {
        const std::int8_t* w_o = &wq_.values[o * in_ * k_];
        const float rescale = in_scale_ * wq_.scales[o];
        for (std::size_t j = 0; j < Lout; ++j) {
            std::int32_t acc = 0;   // int8*int8 products summed in int32 cannot overflow here
            for (std::size_t c = 0; c < in_; ++c) {
                const std::int8_t* w = w_o + c * k_;
                const std::int8_t* xc = &xq[c * L];
                for (std::size_t t = 0; t < k_; ++t) {
                    const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(j + t) - static_cast<std::ptrdiff_t>(pad_);
                    if (idx >= 0 && idx < static_cast<std::ptrdiff_t>(L))
                        acc += static_cast<std::int32_t>(w[t]) * static_cast<std::int32_t>(xc[idx]);
                }
            }
            y(o, j) = static_cast<float>(acc) * rescale + bias_[o];
        }
    }
    return y;
}

std::string QConv1d::describe() const {
    std::ostringstream s;
    s << "QConv1d[int8](" << in_ << "->" << out_ << ", k=" << k_ << ", pad=" << pad_ << ", s_in=" << in_scale_ << ")";
    return s.str();
}

std::size_t QConv1d::size_bytes() const {
    return wq_.values.size() * sizeof(std::int8_t) + wq_.scales.size() * sizeof(float) + bias_.size() * sizeof(float);
}

// ---------------- QLinear ----------------
QLinear::QLinear(const Linear& fp, float input_scale)
    : in_(fp.in_features()), out_(fp.out_features()),
      wq_(quantize_per_channel(fp.weight(), fp.out_features())), bias_(fp.bias()), in_scale_(input_scale) {}

Tensor QLinear::forward(const Tensor& x) const {
    if (x.size() != in_) throw std::invalid_argument("QLinear: input size mismatch");
    std::vector<std::int8_t> xq(in_);
    for (std::size_t i = 0; i < in_; ++i) xq[i] = quantize_value(x.data[i], in_scale_);
    Tensor y(out_, 1);
    for (std::size_t o = 0; o < out_; ++o) {
        std::int32_t acc = 0;
        const std::int8_t* w = &wq_.values[o * in_];
        for (std::size_t i = 0; i < in_; ++i) acc += static_cast<std::int32_t>(w[i]) * static_cast<std::int32_t>(xq[i]);
        y(o, 0) = static_cast<float>(acc) * in_scale_ * wq_.scales[o] + bias_[o];
    }
    return y;
}

std::string QLinear::describe() const {
    std::ostringstream s;
    s << "QLinear[int8](" << in_ << "->" << out_ << ", s_in=" << in_scale_ << ")";
    return s.str();
}

std::size_t QLinear::size_bytes() const {
    return wq_.values.size() * sizeof(std::int8_t) + wq_.scales.size() * sizeof(float) + bias_.size() * sizeof(float);
}

// ---------------- whole-model quantization ----------------
Model quantize_int8(const Model& fp32, const std::vector<Tensor>& calibration, CalibMethod method) {
    if (calibration.empty()) throw std::invalid_argument("quantize_int8: empty calibration set");
    const auto& layers = fp32.layers();

    // 1. Collect |input| of every weight layer over the calibration set.
    std::vector<std::vector<float>> seen(layers.size());
    for (const Tensor& sample : calibration) {
        Tensor h = sample;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const LayerType t = layers[i]->type();
            if (t == LayerType::Conv1d || t == LayerType::Linear)
                for (float v : h.data) seen[i].push_back(std::fabs(v));
            h = layers[i]->forward(h);
        }
    }

    // 2. Rebuild the network, swapping weight layers for INT8 versions.
    std::vector<std::unique_ptr<Layer>> out;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (const auto* conv = dynamic_cast<const Conv1d*>(layers[i].get()))
            out.push_back(std::make_unique<QConv1d>(*conv, activation_scale(std::move(seen[i]), method)));
        else if (const auto* lin = dynamic_cast<const Linear*>(layers[i].get()))
            out.push_back(std::make_unique<QLinear>(*lin, activation_scale(std::move(seen[i]), method)));
        else
            out.push_back(layers[i]->clone());
    }
    return Model(fp32.input_channels(), fp32.input_length(), std::move(out));
}

}  // namespace enn
