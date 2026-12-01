#pragma once
// Layer hierarchy of the engine. Every layer is immutable after construction:
// forward() is const, so one model can be shared by several threads.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "enn/tensor.hpp"

namespace enn {

// Numbers match the `type` field of the .enn file (see src/export.py).
enum class LayerType : std::uint32_t { Conv1d = 1, ReLU = 2, MaxPool1d = 3, GlobalAvgPool = 4, Linear = 5 };

class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor forward(const Tensor& x) const = 0;
    virtual LayerType type() const = 0;
    virtual std::string describe() const = 0;
    virtual std::size_t num_params() const { return 0; }
    virtual std::size_t size_bytes() const { return 0; }   // storage of weights on the device
    virtual std::unique_ptr<Layer> clone() const = 0;
};

class Conv1d : public Layer {
public:
    Conv1d(std::size_t in_ch, std::size_t out_ch, std::size_t kernel, std::size_t pad,
           std::vector<float> weight, std::vector<float> bias);
    Tensor forward(const Tensor& x) const override;
    LayerType type() const override { return LayerType::Conv1d; }
    std::string describe() const override;
    std::size_t num_params() const override { return weight_.size() + bias_.size(); }
    std::size_t size_bytes() const override { return num_params() * sizeof(float); }
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Conv1d>(*this); }

    std::size_t in_ch() const { return in_; }
    std::size_t out_ch() const { return out_; }
    std::size_t kernel() const { return k_; }
    std::size_t pad() const { return pad_; }
    const std::vector<float>& weight() const { return weight_; }   // [out][in][k]
    const std::vector<float>& bias() const { return bias_; }

private:
    std::size_t in_, out_, k_, pad_;
    std::vector<float> weight_, bias_;
};

class ReLU : public Layer {
public:
    Tensor forward(const Tensor& x) const override;
    LayerType type() const override { return LayerType::ReLU; }
    std::string describe() const override { return "ReLU"; }
    std::unique_ptr<Layer> clone() const override { return std::make_unique<ReLU>(*this); }
};

class MaxPool1d : public Layer {
public:
    explicit MaxPool1d(std::size_t kernel);
    Tensor forward(const Tensor& x) const override;
    LayerType type() const override { return LayerType::MaxPool1d; }
    std::string describe() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<MaxPool1d>(*this); }

private:
    std::size_t k_;
};

class GlobalAvgPool : public Layer {
public:
    Tensor forward(const Tensor& x) const override;   // [C, L] -> [C, 1]
    LayerType type() const override { return LayerType::GlobalAvgPool; }
    std::string describe() const override { return "GlobalAvgPool"; }
    std::unique_ptr<Layer> clone() const override { return std::make_unique<GlobalAvgPool>(*this); }
};

class Linear : public Layer {
public:
    Linear(std::size_t in_f, std::size_t out_f, std::vector<float> weight, std::vector<float> bias);
    Tensor forward(const Tensor& x) const override;   // flattens x, returns [out, 1]
    LayerType type() const override { return LayerType::Linear; }
    std::string describe() const override;
    std::size_t num_params() const override { return weight_.size() + bias_.size(); }
    std::size_t size_bytes() const override { return num_params() * sizeof(float); }
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Linear>(*this); }

    std::size_t in_features() const { return in_; }
    std::size_t out_features() const { return out_; }
    const std::vector<float>& weight() const { return weight_; }   // [out][in]
    const std::vector<float>& bias() const { return bias_; }

private:
    std::size_t in_, out_;
    std::vector<float> weight_, bias_;
};

}  // namespace enn
