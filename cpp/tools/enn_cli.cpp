// enn_cli: command-line front end of the engine.
//
//   enn_cli info  <model.enn>
//   enn_cli eval  <model.enn> <testset.bin> [--calib maxabs|percentile] [--calib-n 200]
//   enn_cli bench <model.enn> [--iters 5000]
//   enn_cli gen   <model.enn> <class 0..3> [--noise 0.5] [--seed 42]
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "enn/io.hpp"
#include "enn/model.hpp"
#include "enn/quant.hpp"
#include "enn/signal.hpp"

namespace {

using Args = std::map<std::string, std::string>;

Args parse_flags(int argc, char** argv, int first) {
    Args a;
    for (int i = first; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
        a[k.substr(2)] = argv[i + 1];
    }
    return a;
}

std::string flag(const Args& a, const std::string& k, const std::string& def) {
    auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

// Calibration set = synthetic signals from the C++ generator, never the test set (no leakage).
std::vector<enn::Tensor> calibration_set(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<enn::Tensor> v;
    for (std::size_t i = 0; i < n; ++i) v.push_back(enn::make_signal(static_cast<int>(i % 4), rng));
    return v;
}

enn::CalibMethod parse_calib(const std::string& s) {
    if (s == "maxabs") return enn::CalibMethod::MaxAbs;
    if (s == "percentile") return enn::CalibMethod::Percentile;
    throw std::runtime_error("--calib must be maxabs or percentile");
}

struct EvalResult {
    double accuracy = 0;
    std::vector<int> pred;
};

EvalResult evaluate(const enn::Model& m, const enn::Dataset& d) {
    EvalResult r;
    std::size_t ok = 0;
    for (std::size_t i = 0; i < d.x.size(); ++i) {
        const int p = enn::argmax(m.forward(d.x[i]).data);
        r.pred.push_back(p);
        ok += (p == d.y[i]);
    }
    r.accuracy = d.x.empty() ? 0.0 : static_cast<double>(ok) / static_cast<double>(d.x.size());
    return r;
}

void print_confusion(const enn::Dataset& d, const std::vector<int>& pred) {
    int cm[4][4] = {};
    for (std::size_t i = 0; i < pred.size(); ++i) ++cm[d.y[i]][pred[i]];
    std::cout << "  confusion (rows = true, cols = predicted)\n  " << std::setw(15) << "";
    for (const auto& n : enn::kClassNames) std::cout << std::setw(14) << n;
    std::cout << '\n';
    for (int t = 0; t < 4; ++t) {
        std::cout << "  " << std::setw(15) << enn::kClassNames[t];
        for (int p = 0; p < 4; ++p) std::cout << std::setw(14) << cm[t][p];
        std::cout << '\n';
    }
}

struct Latency {
    double mean_us, p50_us, p99_us;
};

Latency bench(const enn::Model& m, const enn::Tensor& x, int iters) {
    for (int i = 0; i < 100; ++i) (void)m.forward(x);   // warm-up: caches, allocator
    std::vector<double> t(static_cast<std::size_t>(iters));
    for (auto& v : t) {
        const auto a = std::chrono::steady_clock::now();
        const auto out = m.forward(x);
        const auto b = std::chrono::steady_clock::now();
        if (out.data.empty()) std::abort();   // keep the call observable for the optimiser
        v = std::chrono::duration<double, std::micro>(b - a).count();
    }
    std::sort(t.begin(), t.end());
    const double mean = std::accumulate(t.begin(), t.end(), 0.0) / static_cast<double>(t.size());
    return {mean, t[t.size() / 2], t[std::min(t.size() - 1, t.size() * 99 / 100)]};
}

int cmd_info(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("usage: enn_cli info <model.enn>");
    const auto m = enn::Model::load(argv[2]);
    std::cout << "FP32 model\n" << m.summary() << "\n\n";
    const auto q = enn::quantize_int8(m, calibration_set(200, 7));
    std::cout << "INT8 model (calibrated on 200 synthetic windows)\n" << q.summary() << '\n';
    return 0;
}

int cmd_eval(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("usage: enn_cli eval <model.enn> <testset.bin> [--calib maxabs|percentile]");
    const auto flags = parse_flags(argc, argv, 4);
    const auto m = enn::Model::load(argv[2]);
    const auto d = enn::load_testset(argv[3]);
    const auto method = parse_calib(flag(flags, "calib", "maxabs"));
    const auto calib_n = static_cast<std::size_t>(std::stoul(flag(flags, "calib-n", "200")));
    const auto q = enn::quantize_int8(m, calibration_set(calib_n, 7), method);

    const auto rf = evaluate(m, d);
    const auto rq = evaluate(q, d);
    std::size_t agree = 0;
    for (std::size_t i = 0; i < rf.pred.size(); ++i) agree += (rf.pred[i] == rq.pred[i]);

    std::cout << std::fixed << std::setprecision(4) << "test windows      " << d.x.size() << '\n'
              << "FP32 accuracy     " << rf.accuracy << '\n'
              << "INT8 accuracy     " << rq.accuracy << "  (calib=" << flag(flags, "calib", "maxabs") << ")\n"
              << "FP32/INT8 agree   " << static_cast<double>(agree) / static_cast<double>(rf.pred.size()) << '\n';
    print_confusion(d, rf.pred);
    return 0;
}

int cmd_bench(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error("usage: enn_cli bench <model.enn> [--iters N]");
    const auto flags = parse_flags(argc, argv, 3);
    const int iters = std::stoi(flag(flags, "iters", "5000"));
    const auto m = enn::Model::load(argv[2]);
    const auto q = enn::quantize_int8(m, calibration_set(200, 7));
    std::mt19937 rng(1);
    const auto x = enn::make_signal(3, rng);

    const auto lf = bench(m, x, iters), lq = bench(q, x, iters);
    std::cout << std::fixed << std::setprecision(1) << "single-thread latency per window, " << iters << " runs\n"
              << "        mean us   p50 us   p99 us   weights bytes\n"
              << "FP32  " << std::setw(9) << lf.mean_us << std::setw(9) << lf.p50_us << std::setw(9) << lf.p99_us
              << std::setw(16) << m.size_bytes() << '\n'
              << "INT8  " << std::setw(9) << lq.mean_us << std::setw(9) << lq.p50_us << std::setw(9) << lq.p99_us
              << std::setw(16) << q.size_bytes() << '\n';
    return 0;
}

int cmd_gen(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("usage: enn_cli gen <model.enn> <class 0..3> [--noise x] [--seed n]");
    const auto flags = parse_flags(argc, argv, 4);
    const int label = std::stoi(argv[3]);
    std::mt19937 rng(static_cast<unsigned>(std::stoul(flag(flags, "seed", "42"))));
    std::optional<float> noise;
    if (flags.count("noise")) noise = std::stof(flags.at("noise"));
    const auto m = enn::Model::load(argv[2]);
    const auto x = enn::make_signal(label, rng, noise);
    const auto p = m.predict(x);
    std::cout << "true: " << enn::kClassNames.at(static_cast<std::size_t>(label))
              << "   predicted: " << enn::kClassNames.at(static_cast<std::size_t>(p.label)) << '\n';
    for (std::size_t i = 0; i < p.probs.size(); ++i)
        std::cout << "  " << std::setw(14) << enn::kClassNames[i] << "  " << std::fixed << std::setprecision(3) << p.probs[i]
                  << "  " << std::string(static_cast<std::size_t>(p.probs[i] * 40), '#') << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string cmd = argc > 1 ? argv[1] : "";
        if (cmd == "info") return cmd_info(argc, argv);
        if (cmd == "eval") return cmd_eval(argc, argv);
        if (cmd == "bench") return cmd_bench(argc, argv);
        if (cmd == "gen") return cmd_gen(argc, argv);
        std::cerr << "usage: enn_cli info|eval|bench|gen ...\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
