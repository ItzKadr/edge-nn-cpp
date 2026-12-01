// Unit and integration tests for the engine. Self-contained (no GoogleTest download):
// each TEST is a function; CHECK records failures; main() runs everything and returns non-zero
// if anything failed, which is what CTest looks at.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "enn/io.hpp"
#include "enn/model.hpp"
#include "enn/quant.hpp"
#include "enn/signal.hpp"

#ifndef ENN_ARTIFACTS_DIR
#define ENN_ARTIFACTS_DIR "../artifacts"
#endif

namespace {

int g_failed = 0;
std::vector<std::pair<std::string, std::function<void()>>>& registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> r;
    return r;
}
struct Register {
    Register(const char* name, std::function<void()> fn) { registry().emplace_back(name, std::move(fn)); }
};

#define TEST(name)                                     \
    void name();                                       \
    const Register reg_##name(#name, name);            \
    void name()

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            ++g_failed;                                                                   \
            std::cerr << "  FAILED " << __FILE__ << ":" << __LINE__ << "  " #cond "\n";  \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

const std::string kArt = ENN_ARTIFACTS_DIR;

enn::Tensor row(std::vector<float> v) {
    enn::Tensor t(1, v.size());
    t.data = std::move(v);
    return t;
}

// ---------------- single layers, values computed by hand ----------------

TEST(conv1d_matches_hand_computation) {
    // y[j] = x[j-1]*1 + x[j]*0 + x[j+1]*(-1), zero padding at both ends
    enn::Conv1d conv(1, 1, 3, 1, {1.0f, 0.0f, -1.0f}, {0.0f});
    const auto y = conv.forward(row({1, 2, 3, 4, 5}));
    const std::vector<float> expected{-2, -2, -2, -2, 4};
    CHECK(y.length == 5);
    for (std::size_t i = 0; i < expected.size(); ++i) CHECK_NEAR(y.data[i], expected[i], 1e-6f);
}

TEST(conv1d_bias_and_two_channels) {
    // 2 input channels, kernel 1: y = 2*x0 - x1 + 0.5
    enn::Conv1d conv(2, 1, 1, 0, {2.0f, -1.0f}, {0.5f});
    enn::Tensor x(2, 2);
    x.data = {1, 2, 10, 20};   // channel 0 = [1,2], channel 1 = [10,20]
    const auto y = conv.forward(x);
    CHECK_NEAR(y(0, 0), 2 * 1 - 10 + 0.5f, 1e-6f);
    CHECK_NEAR(y(0, 1), 2 * 2 - 20 + 0.5f, 1e-6f);
}

TEST(relu_maxpool_gap_linear) {
    const auto r = enn::ReLU().forward(row({-1, 0, 2}));
    CHECK(r.data == std::vector<float>({0, 0, 2}));

    const auto p = enn::MaxPool1d(2).forward(row({1, 3, 2, 5, 4, 0, 9}));   // last element dropped
    CHECK(p.data == std::vector<float>({3, 5, 4}));

    enn::Tensor x(2, 2);
    x.data = {1, 3, -2, 2};
    const auto g = enn::GlobalAvgPool().forward(x);
    CHECK_NEAR(g(0, 0), 2.0f, 1e-6f);
    CHECK_NEAR(g(1, 0), 0.0f, 1e-6f);

    enn::Linear lin(2, 2, {1, 2, 3, 4}, {0.5f, -1.0f});
    const auto y = lin.forward(row({1, 1}));
    CHECK_NEAR(y(0, 0), 3.5f, 1e-6f);
    CHECK_NEAR(y(1, 0), 6.0f, 1e-6f);
}

TEST(softmax_is_stable_and_normalised) {
    const auto p = enn::softmax({1000.0f, 1000.0f});   // naive exp() would overflow
    CHECK_NEAR(p[0], 0.5f, 1e-6f);
    CHECK_NEAR(p[0] + p[1], 1.0f, 1e-6f);
    CHECK(enn::argmax({0.1f, 0.7f, 0.2f}) == 1);
}

TEST(bad_shapes_throw) {
    bool threw = false;
    try {
        enn::Conv1d(1, 2, 3, 0, {1, 2, 3}, {0, 0});   // needs 6 weights
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

// ---------------- quantization ----------------

TEST(per_channel_quantization_error_is_bounded) {
    std::mt19937 rng(3);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> w(4 * 50);
    for (auto& v : w) v = g(rng);
    w[0] = 40.0f;   // an outlier in channel 0 must not hurt the other channels
    const auto q = enn::quantize_per_channel(w, 4);
    for (std::size_t c = 0; c < 4; ++c)
        for (std::size_t i = 0; i < 50; ++i) {
            const float back = q.values[c * 50 + i] * q.scales[c];
            CHECK(std::fabs(back - w[c * 50 + i]) <= q.scales[c] * 0.5f + 1e-6f);
        }
    CHECK(q.scales[0] > 10 * q.scales[1]);
}

TEST(quantize_value_clamps_and_rounds) {
    CHECK(enn::quantize_value(1000.0f, 1.0f) == 127);
    CHECK(enn::quantize_value(-1000.0f, 1.0f) == -127);
    CHECK(enn::quantize_value(2.4f, 1.0f) == 2);
    CHECK(enn::quantize_value(-2.6f, 1.0f) == -3);
}

// ---------------- signal generator ----------------

TEST(generator_is_deterministic_per_seed) {
    std::mt19937 a(5), b(5);
    const auto x = enn::make_signal(3, a), y = enn::make_signal(3, b);
    CHECK(x.length == enn::kSignalLength);
    CHECK(x.data == y.data);
    std::mt19937 c(5);
    const auto z = enn::make_signal(3, c, 0.0f);   // zero noise must not crash
    CHECK(z.length == enn::kSignalLength);
}

// ---------------- integration with artifacts from train.py ----------------

TEST(loader_rejects_garbage) {
    const std::string path = "enn_test_garbage.bin";
    {
        std::ofstream f(path, std::ios::binary);
        f << "NOPE and some bytes";
    }
    bool threw = false;
    try {
        (void)enn::Model::load(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::remove(path.c_str());
    CHECK(threw);
}

TEST(fp32_engine_matches_pytorch_logits) {
    const auto m = enn::Model::load(kArt + "/model.enn");
    const auto d = enn::load_testset(kArt + "/testset.bin");
    const auto ref = enn::load_reference(kArt + "/reference.bin");
    CHECK(ref.classes == 4);
    float worst = 0.0f;
    for (std::size_t i = 0; i < ref.n; ++i) {
        const auto out = m.forward(d.x[i]);
        for (std::size_t k = 0; k < ref.classes; ++k)
            worst = std::max(worst, std::fabs(out.data[k] - ref.logits[i * ref.classes + k]));
    }
    std::cout << "    max |C++ - PyTorch| over " << ref.n << " windows = " << worst << '\n';
    CHECK(worst < 1e-4f);
}

TEST(int8_keeps_accuracy_and_shrinks_weights) {
    const auto m = enn::Model::load(kArt + "/model.enn");
    const auto d = enn::load_testset(kArt + "/testset.bin");
    std::mt19937 rng(7);
    std::vector<enn::Tensor> calib;
    for (int i = 0; i < 200; ++i) calib.push_back(enn::make_signal(i % 4, rng));
    const auto q = enn::quantize_int8(m, calib);

    double ok_f = 0, ok_q = 0, agree = 0;
    for (std::size_t i = 0; i < d.x.size(); ++i) {
        const int pf = enn::argmax(m.forward(d.x[i]).data);
        const int pq = enn::argmax(q.forward(d.x[i]).data);
        ok_f += (pf == d.y[i]);
        ok_q += (pq == d.y[i]);
        agree += (pf == pq);
    }
    const double n = static_cast<double>(d.x.size());
    std::cout << "    fp32 acc " << ok_f / n << ", int8 acc " << ok_q / n << ", agreement " << agree / n << '\n';
    CHECK(ok_f / n > 0.80);
    CHECK(ok_q / n > ok_f / n - 0.015);   // at most 1.5 points lost
    CHECK(agree / n > 0.96);
    CHECK(q.size_bytes() * 2 < m.size_bytes());
}

}  // namespace

int main() {
    for (const auto& [name, fn] : registry()) {
        std::cout << "[ RUN  ] " << name << '\n';
        const int before = g_failed;
        try {
            fn();
        } catch (const std::exception& e) {
            ++g_failed;
            std::cerr << "  EXCEPTION " << e.what() << '\n';
        }
        std::cout << (g_failed == before ? "[  OK  ] " : "[ FAIL ] ") << name << '\n';
    }
    std::cout << (g_failed ? "SOME TESTS FAILED" : "ALL TESTS PASSED") << " (" << registry().size() << " tests)\n";
    return g_failed ? 1 : 0;
}
