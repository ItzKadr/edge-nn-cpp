#pragma once
// Post-training INT8 quantization, the same scheme NPUs (RKNN, Ethos-U) and TensorRT INT8 use:
//   * weights: symmetric, per output channel, int8 in [-127, 127]
//   * activations: symmetric, per tensor, scale fixed in advance from a calibration set (static)
//   * accumulation in int32, then rescale to float and add the float bias
// Between layers we go back to float ("fake-quant" boundary). Real NPUs requantize int32 -> int8
// with a fixed-point multiplier instead; the arithmetic inside each layer is identical.
#include <cstdint>
#include <vector>

#include "enn/layers.hpp"
#include "enn/model.hpp"

namespace enn {

enum class CalibMethod { MaxAbs, Percentile };

struct QuantizedTensor {
    std::vector<std::int8_t> values;
    std::vector<float> scales;   // one per output channel
};

// Per-channel symmetric quantization of a [channels x per_channel] weight matrix.
QuantizedTensor quantize_per_channel(const std::vector<float>& w, std::size_t channels);

// Symmetric quantization of one value: round(x / scale), clamped to [-127, 127].
std::int8_t quantize_value(float x, float scale);

// Chooses the activation scale for one layer input from |x| values seen on the calibration set.
float activation_scale(std::vector<float> abs_values, CalibMethod method);

class QConv1d : public Layer {
public:
    QConv1d(const Conv1d& fp, float input_scale);
    Tensor forward(const Tensor& x) const override;
    LayerType type() const override { return LayerType::Conv1d; }
    std::string describe() const override;
    std::size_t num_params() const override { return wq_.values.size() + bias_.size(); }
    std::size_t size_bytes() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<QConv1d>(*this); }

private:
    std::size_t in_, out_, k_, pad_;
    QuantizedTensor wq_;
    std::vector<float> bias_;
    float in_scale_;
};

class QLinear : public Layer {
public:
    QLinear(const Linear& fp, float input_scale);
    Tensor forward(const Tensor& x) const override;
    LayerType type() const override { return LayerType::Linear; }
    std::string describe() const override;
    std::size_t num_params() const override { return wq_.values.size() + bias_.size(); }
    std::size_t size_bytes() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<QLinear>(*this); }

private:
    std::size_t in_, out_;
    QuantizedTensor wq_;
    std::vector<float> bias_;
    float in_scale_;
};

// Runs `calibration` through the fp32 model, records input ranges of every Conv1d/Linear,
// and returns a new model where those layers are replaced by their INT8 versions.
Model quantize_int8(const Model& fp32, const std::vector<Tensor>& calibration,
                    CalibMethod method = CalibMethod::MaxAbs);

}  // namespace enn
