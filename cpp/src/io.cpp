#include "enn/io.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace enn {

namespace {

std::ifstream open_checked(const std::string& path, const char* magic) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char m[4];
    in.read(m, 4);
    if (!in || std::memcmp(m, magic, 4) != 0) throw std::runtime_error(path + ": bad magic, expected " + magic);
    return in;
}

template <typename T>
void read_into(std::ifstream& in, T* dst, std::size_t count, const std::string& path) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) throw std::runtime_error(path + ": unexpected end of file");
}

}  // namespace

Dataset load_testset(const std::string& path) {
    auto in = open_checked(path, "ENTS");
    std::uint32_t hdr[2];
    read_into(in, hdr, 2, path);
    const std::size_t n = hdr[0], len = hdr[1];
    Dataset d;
    d.x.reserve(n);
    d.y.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t label;
        read_into(in, &label, 1, path);
        Tensor t(1, len);
        read_into(in, t.data.data(), len, path);
        d.y.push_back(label);
        d.x.push_back(std::move(t));
    }
    return d;
}

Reference load_reference(const std::string& path) {
    auto in = open_checked(path, "ENRF");
    std::uint32_t hdr[2];
    read_into(in, hdr, 2, path);
    Reference r;
    r.n = hdr[0];
    r.classes = hdr[1];
    r.logits.resize(r.n * r.classes);
    read_into(in, r.logits.data(), r.logits.size(), path);
    return r;
}

}  // namespace enn
