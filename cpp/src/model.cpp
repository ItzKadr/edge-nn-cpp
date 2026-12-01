#include "enn/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace enn {

namespace {

// Reads little-endian primitives from a binary file and fails loudly on truncation.
class BinaryReader {
public:
    explicit BinaryReader(const std::string& path) : in_(path, std::ios::binary), path_(path) {
        if (!in_) throw std::runtime_error("cannot open " + path);
        const std::uint16_t probe = 1;
        if (*reinterpret_cast<const std::uint8_t*>(&probe) != 1)
            throw std::runtime_error("big-endian hosts are not supported");   // format is little-endian
    }
    void magic(const char (&expected)[5]) {
        char m[4];
        raw(m, 4);
        if (std::memcmp(m, expected, 4) != 0) throw std::runtime_error(path_ + ": bad magic, expected " + expected);
    }
    std::uint32_t u32() { std::uint32_t v; raw(&v, sizeof v); return v; }
    std::vector<float> floats(std::size_t n) {
        std::vector<float> v(n);
        raw(v.data(), n * sizeof(float));
        for (float f : v)
            if (!std::isfinite(f)) throw std::runtime_error(path_ + ": non-finite weight");
        return v;
    }
    bool at_end() { return in_.peek() == std::char_traits<char>::eof(); }

private:
    void raw(void* dst, std::size_t n) {
        in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (static_cast<std::size_t>(in_.gcount()) != n) throw std::runtime_error(path_ + ": unexpected end of file");
    }
    std::ifstream in_;
    std::string path_;
};

}  // namespace

Model::Model(std::size_t in_ch, std::size_t in_len, std::vector<std::unique_ptr<Layer>> layers)
    : in_ch_(in_ch), in_len_(in_len), layers_(std::move(layers)) {}

Model Model::clone() const {
    std::vector<std::unique_ptr<Layer>> copy;
    copy.reserve(layers_.size());
    for (const auto& l : layers_) copy.push_back(l->clone());
    return Model(in_ch_, in_len_, std::move(copy));
}

Model Model::load(const std::string& path) {
    BinaryReader r(path);
    r.magic("ENN1");
    const std::uint32_t version = r.u32();
    if (version != 1) throw std::runtime_error(path + ": unsupported version " + std::to_string(version));
    const std::uint32_t in_ch = r.u32(), in_len = r.u32(), n = r.u32();
    if (n == 0 || n > 1024) throw std::runtime_error(path + ": implausible layer count");

    std::vector<std::unique_ptr<Layer>> layers;
    for (std::uint32_t i = 0; i < n; ++i) {
        switch (static_cast<LayerType>(r.u32())) {
            case LayerType::Conv1d: {
                const std::uint32_t ci = r.u32(), co = r.u32(), k = r.u32(), pad = r.u32();
                auto w = r.floats(std::size_t(co) * ci * k);
                auto b = r.floats(co);
                layers.push_back(std::make_unique<Conv1d>(ci, co, k, pad, std::move(w), std::move(b)));
                break;
            }
            case LayerType::ReLU: layers.push_back(std::make_unique<ReLU>()); break;
            case LayerType::MaxPool1d: layers.push_back(std::make_unique<MaxPool1d>(r.u32())); break;
            case LayerType::GlobalAvgPool: layers.push_back(std::make_unique<GlobalAvgPool>()); break;
            case LayerType::Linear: {
                const std::uint32_t fi = r.u32(), fo = r.u32();
                auto w = r.floats(std::size_t(fo) * fi);
                auto b = r.floats(fo);
                layers.push_back(std::make_unique<Linear>(fi, fo, std::move(w), std::move(b)));
                break;
            }
            default: throw std::runtime_error(path + ": unknown layer type in layer " + std::to_string(i));
        }
    }
    if (!r.at_end()) throw std::runtime_error(path + ": trailing bytes after last layer");
    return Model(in_ch, in_len, std::move(layers));
}

Tensor Model::forward(const Tensor& x) const {
    if (x.channels != in_ch_ || x.length != in_len_)
        throw std::invalid_argument("Model: expected input [" + std::to_string(in_ch_) + "x" +
                                    std::to_string(in_len_) + "]");
    Tensor h = x;
    for (const auto& layer : layers_) h = layer->forward(h);
    return h;
}

Prediction Model::predict(const Tensor& x) const {
    Prediction p;
    p.probs = softmax(forward(x).data);
    p.label = argmax(p.probs);
    return p;
}

std::size_t Model::num_params() const {
    std::size_t n = 0;
    for (const auto& l : layers_) n += l->num_params();
    return n;
}

std::size_t Model::size_bytes() const {
    std::size_t n = 0;
    for (const auto& l : layers_) n += l->size_bytes();
    return n;
}

std::string Model::summary() const {
    std::ostringstream s;
    s << "input [" << in_ch_ << " x " << in_len_ << "]\n";
    for (std::size_t i = 0; i < layers_.size(); ++i)
        s << "  " << std::setw(2) << i << "  " << std::left << std::setw(34) << layers_[i]->describe() << std::right
          << std::setw(6) << layers_[i]->num_params() << " params\n";
    s << "total " << num_params() << " params, " << size_bytes() << " bytes of weights";
    return s.str();
}

std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) return {};
    const float m = *std::max_element(logits.begin(), logits.end());   // subtract max for stability
    std::vector<float> p(logits.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        p[i] = std::exp(logits[i] - m);
        sum += p[i];
    }
    for (float& v : p) v = static_cast<float>(v / sum);
    return p;
}

int argmax(const std::vector<float>& v) {
    return v.empty() ? -1 : static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

}  // namespace enn
