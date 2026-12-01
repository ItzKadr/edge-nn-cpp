#pragma once
// C++ port of src/data.py::make_signal: synthetic vibration window of a rotating machine.
// Same formulas and parameter ranges; the random streams differ (std::mt19937 vs NumPy PCG64),
// so individual signals differ but their distribution is the same.
#include <array>
#include <optional>
#include <random>
#include <string>

#include "enn/tensor.hpp"

namespace enn {

inline constexpr std::size_t kSignalLength = 256;
inline constexpr double kSampleRate = 1024.0;
inline const std::array<std::string, 4> kClassNames = {"normal", "imbalance", "misalignment", "bearing_fault"};

// label in [0, 3]; noise = fixed noise std, or nullopt to draw it from the training range.
Tensor make_signal(int label, std::mt19937& rng, std::optional<float> noise = std::nullopt);

}  // namespace enn
