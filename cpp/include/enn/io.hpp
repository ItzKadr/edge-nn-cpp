#pragma once
// Readers for the files train.py writes next to model.enn.
#include <string>
#include <vector>

#include "enn/tensor.hpp"

namespace enn {

struct Dataset {
    std::vector<Tensor> x;   // each [1 x length]
    std::vector<int> y;
};

struct Reference {
    std::size_t n = 0, classes = 0;
    std::vector<float> logits;   // n * classes, row-major
};

Dataset load_testset(const std::string& path);      // "ENTS" file
Reference load_reference(const std::string& path);  // "ENRF" file

}  // namespace enn
