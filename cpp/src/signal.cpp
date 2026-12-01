#include "enn/signal.hpp"

#include <cmath>
#include <stdexcept>

namespace enn {

Tensor make_signal(int label, std::mt19937& rng, std::optional<float> noise) {
    if (label < 0 || label > 3) throw std::invalid_argument("make_signal: label must be 0..3");
    constexpr double kTwoPi = 6.283185307179586;
    auto uni = [&rng](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };

    const double fr = uni(20.0, 30.0);                       // shaft speed, Hz
    const double ph1 = uni(0.0, kTwoPi), ph2 = uni(0.0, kTwoPi), ph3 = uni(0.0, kTwoPi);
    const double sigma = noise ? static_cast<double>(*noise) : uni(0.3, 1.0);
    const double gain = uni(0.7, 1.3);                       // unknown sensor sensitivity

    double a1 = uni(0.8, 1.5), a2 = uni(0.1, 0.4), a3 = 0.0;
    if (label == 1) {
        a1 = uni(1.4, 2.4);                                  // imbalance: strong 1x
    } else if (label == 2) {
        a2 = uni(0.5, 1.1);                                  // misalignment: strong 2x and 3x
        a3 = uni(0.1, 0.4);
    }

    Tensor x(1, kSignalLength);
    for (std::size_t i = 0; i < kSignalLength; ++i) {
        const double t = static_cast<double>(i) / kSampleRate;
        x(0, i) = static_cast<float>(a1 * std::sin(kTwoPi * fr * t + ph1) + a2 * std::sin(kTwoPi * 2 * fr * t + ph2) +
                                     a3 * std::sin(kTwoPi * 3 * fr * t + ph3));
    }

    if (label == 3) {                                        // bearing fault: decaying impacts
        const double k = uni(3.0, 5.0), fres = uni(250.0, 350.0), amp = uni(0.6, 1.6);
        const double decay = 60.0, period = 1.0 / (k * fr);
        const double t_end = static_cast<double>(kSignalLength - 1) / kSampleRate;
        for (double t0 = uni(0.0, period); t0 < t_end; t0 += period)
            for (std::size_t i = 0; i < kSignalLength; ++i) {
                const double dt = static_cast<double>(i) / kSampleRate - t0;
                if (dt >= 0) x(0, i) += static_cast<float>(amp * std::exp(-decay * dt) * std::sin(kTwoPi * fres * dt));
            }
    }

    // normal_distribution requires stddev > 0, so a noise slider at 0 must skip it.
    std::normal_distribution<double> gauss(0.0, sigma > 0.0 ? sigma : 1.0);
    for (float& v : x.data) v = static_cast<float>(gain * v + (sigma > 0.0 ? gauss(rng) : 0.0));
    return x;
}

}  // namespace enn
