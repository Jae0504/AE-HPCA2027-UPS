#pragma once

// Readers follow graph_filter_exp/hnswlib/io_utils.h and the copied HNSW
// saveIndex format, with length checks and bounded query loading added.
#include "overlay.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

namespace overlay_only {
namespace fs = std::filesystem;
static_assert(sizeof(std::size_t) == 8, "Existing index/overlay files require a 64-bit build");

inline std::ifstream open_input(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open input: " + path.string());
    return in;
}

inline void read_bytes(std::istream& in, void* data, std::size_t bytes, const fs::path& path) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("Truncated input: " + path.string());
}

template<class T>
T read_scalar(std::istream& in, const fs::path& path) {
    T value{};
    read_bytes(in, &value, sizeof(value), path);
    return value;
}

struct VecInfo {
    std::size_t rows;
    std::size_t dim;
};

inline VecInfo inspect_vecs(const fs::path& path, std::size_t item_bytes) {
    auto in = open_input(path);
    const auto dim = read_scalar<std::int32_t>(in, path);
    if (dim <= 0 || dim > 1000000) throw std::runtime_error("Invalid vecs dimension: " + path.string());
    const auto bytes = fs::file_size(path);
    const std::size_t record_bytes = 4 + static_cast<std::size_t>(dim) * item_bytes;
    if (bytes % record_bytes != 0) throw std::runtime_error("Invalid vecs length: " + path.string());
    return {bytes / record_bytes, static_cast<std::size_t>(dim)};
}

template<class T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::vector<T> values;
    const T* row(std::size_t i) const { return values.data() + i * dim; }
};

template<class T>
Matrix<T> read_vecs(const fs::path& path, std::size_t limit = 0) {
    const auto info = inspect_vecs(path, sizeof(T));
    Matrix<T> result;
    result.rows = limit ? std::min(limit, info.rows) : info.rows;
    result.dim = info.dim;
    if (result.rows > std::numeric_limits<std::size_t>::max() / result.dim)
        throw std::runtime_error("vecs allocation overflow: " + path.string());
    result.values.resize(result.rows * result.dim);
    auto in = open_input(path);
    for (std::size_t i = 0; i < result.rows; ++i) {
        if (read_scalar<std::int32_t>(in, path) != static_cast<std::int32_t>(result.dim))
            throw std::runtime_error("Inconsistent vecs dimensions: " + path.string());
        read_bytes(in, result.values.data() + i * result.dim, result.dim * sizeof(T), path);
    }
    return result;
}

inline Matrix<float> read_queries(const fs::path& path, const std::string& format, std::size_t limit) {
    Matrix<float> result;
    if (format == "bvecs") {
        const auto bytes = read_vecs<std::uint8_t>(path, limit);
        result.rows = bytes.rows;
        result.dim = bytes.dim;
        result.values.assign(bytes.values.begin(), bytes.values.end());
    } else if (format == "fvecs") {
        result = read_vecs<float>(path, limit);
    } else {
        throw std::runtime_error("query_format must be fvecs or bvecs");
    }
    for (float v : result.values) {
        if (!std::isfinite(v)) throw std::runtime_error("Query contains NaN/Inf: " + path.string());
    }
    return result;
}

struct GraphInfo {
    std::uint64_t offset_level0, capacity, nodes, stride, label_offset, data_offset;
    std::int32_t max_level;
    std::uint32_t entry_point;
    std::uint64_t max_m, max_m0, m;
    double mult;
    std::uint64_t ef_construction;
    std::size_t vector_bytes() const { return label_offset - data_offset; }
};

inline GraphInfo inspect_graph(const fs::path& path) {
    auto in = open_input(path);
    GraphInfo h{};
    h.offset_level0 = read_scalar<std::uint64_t>(in, path);
    h.capacity = read_scalar<std::uint64_t>(in, path);
    h.nodes = read_scalar<std::uint64_t>(in, path);
    h.stride = read_scalar<std::uint64_t>(in, path);
    h.label_offset = read_scalar<std::uint64_t>(in, path);
    h.data_offset = read_scalar<std::uint64_t>(in, path);
    h.max_level = read_scalar<std::int32_t>(in, path);
    h.entry_point = read_scalar<std::uint32_t>(in, path);
    h.max_m = read_scalar<std::uint64_t>(in, path);
    h.max_m0 = read_scalar<std::uint64_t>(in, path);
    h.m = read_scalar<std::uint64_t>(in, path);
    h.mult = read_scalar<double>(in, path);
    h.ef_construction = read_scalar<std::uint64_t>(in, path);
    const auto bytes = fs::file_size(path);
    if (!h.nodes || h.nodes > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        h.capacity < h.nodes || h.entry_point >= h.nodes || h.max_level < 0 ||
        h.stride < 12 || h.stride > bytes || h.label_offset > h.stride - 8 ||
        h.data_offset >= h.label_offset ||
        h.nodes > (bytes - 96) / (h.stride + 4) || !h.m || !h.max_m || !h.max_m0) {
        throw std::runtime_error("Invalid/empty HNSW index header: " + path.string());
    }
    return h;
}

inline void inspect_overlay(const fs::path& path, std::size_t bytes_per_node, std::size_t nodes) {
    auto in = open_input(path);
    const auto count = read_scalar<std::uint64_t>(in, path);
    if (!count || count != nodes) {
        throw std::runtime_error("Overlay node count " + std::to_string(count) +
            " does not match graph " + std::to_string(nodes) + ": " + path.string());
    }
    if (count > (std::numeric_limits<std::uint64_t>::max() - 8) / bytes_per_node ||
        fs::file_size(path) != 8 + count * bytes_per_node) {
        throw std::runtime_error("Invalid overlay file length: " + path.string());
    }
}

inline RawOverlay read_overlay(const fs::path& fid_path, const fs::path& tb_path, std::size_t nodes) {
    inspect_overlay(fid_path, 1, nodes);
    inspect_overlay(tb_path, 32, nodes);
    RawOverlay overlay;
    overlay.fid.resize(nodes);
    overlay.tb.resize(nodes);
    auto fid_in = open_input(fid_path);
    auto tb_in = open_input(tb_path);
    fid_in.seekg(8);
    tb_in.seekg(8);
    read_bytes(fid_in, overlay.fid.data(), nodes, fid_path);
    read_bytes(tb_in, overlay.tb.data(), nodes * 32, tb_path);
    return overlay;
}

inline std::string csv_field(const std::string& value) {
    std::string out = "\"";
    for (char c : value) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + '"';
}

}  // namespace overlay_only
