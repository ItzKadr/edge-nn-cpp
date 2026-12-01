#pragma once
// A sequential network: an ordered list of layers owned through unique_ptr.
#include <memory>
#include <string>
#include <vector>

#include "enn/layers.hpp"
#include "enn/tensor.hpp"

namespace enn {

struct Prediction {
    int label = -1;
    std::vector<float> probs;   // softmax over logits
};

class Model {
public:
    Model() = default;
    Model(std::size_t in_ch, std::size_t in_len, std::vector<std::unique_ptr<Layer>> layers);

    // Movable but not copyable (layers are owned); use clone() for an explicit deep copy.
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model clone() const;

    static Model load(const std::string& path);   // reads the .enn format, throws on error

    Tensor forward(const Tensor& x) const;          // logits as [classes, 1]
    Prediction predict(const Tensor& x) const;

    std::size_t input_channels() const { return in_ch_; }
    std::size_t input_length() const { return in_len_; }
    const std::vector<std::unique_ptr<Layer>>& layers() const { return layers_; }
    std::size_t num_params() const;
    std::size_t size_bytes() const;
    std::string summary() const;

private:
    std::size_t in_ch_ = 0, in_len_ = 0;
    std::vector<std::unique_ptr<Layer>> layers_;
};

std::vector<float> softmax(const std::vector<float>& logits);
int argmax(const std::vector<float>& v);

}  // namespace enn
