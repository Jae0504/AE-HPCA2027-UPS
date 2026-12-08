// HPCA 2027 UPS artifact: FID/TB builder.
// Source: HPCA_revision/experiments/h_m_sensitivity/vendor (the most recent builder), with
//   * --hop-limit H: maximum level-0 hops of the isolated-PMN BFS (stage 3, search_leaf_path_4).
//     The original search runs until it finds a connection; the default H is so large that it
//     never binds, which keeps that behaviour.
//   * output in the format the experiments read: uint8 FID per node and a 256-bit TB per node
//     (kMaxFilterBits = 256, so at most 256 filter IDs per attribute).
//   * hop_limit and merge_depth recorded in manifest.json and build_fid_tb.log.
#include <cstddef>
constexpr int kDefaultHopLimit = 1000000000;  // effectively unbounded
int sensitivity_h = kDefaultHopLimit;          // read by search_leaf_path_4 (post_proc.h)

#include "include/hnswlib.h"
#include "include/globals.h"
#include "include/post_proc.h"
#include "include/io_utils.h"
#include "include/json.hpp"

#include <algorithm>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

// Global variables defined for headers that rely on globals.h
std::vector<FilterIdType> filter_ids;
std::vector<FilterBitset> connector_bits;
std::vector<std::uint8_t> reordered_connector_bits;
std::vector<std::vector<std::uint8_t>> parsed_connector_bits;
std::vector<std::vector<std::uint8_t>> parsed_filter_ids;
std::vector<std::vector<std::uint8_t>> parsed_connector_bits_m1;
std::vector<std::vector<std::uint8_t>> parsed_connector_bits_m2;
std::vector<std::vector<std::uint8_t>> parsed_filter_ids_m1;
std::vector<std::vector<std::uint8_t>> parsed_filter_ids_m2;
bool and_flag = false;
bool ena_algorithm = true;
bool ena_cnt_distcal = false;
int nElements = 0;
int nFilters = static_cast<int>(kMaxFilterBits);
int nThreads = 64;
int cnt_distcal_lv0 = 0;
int cnt_distcal_upper = 0;
std::vector<int> target_filter_ids;
std::vector<int> target_filter_ids_m1;
std::vector<int> target_filter_ids_m2;
std::ofstream RunResultFile;
std::string dataset_type;
int isolated_connection_factor = 1;
int steiner_factor = 1;
int ep_factor = 5;
int merge_depth = 10;   // BFS depth limit for progressive cluster merging (stage 4.5)
float break_factor = 1.0f;
unsigned long long iaa_cpu_cycles = 0;
std::vector<std::vector<uint8_t>> compressed_filter_ids;
std::vector<std::vector<uint8_t>> compressed_filter_ids_m1;
std::vector<std::vector<uint8_t>> compressed_filter_ids_m2;
std::vector<int> ids_list;
std::vector<float> ids_dist_list;
std::size_t group_chunk_size = 0;
std::unordered_set<int> unique_ids_list;
std::vector<int> group_bit_visited_list;
std::vector<int> group_bit_decompression_plan;
std::vector<uint8_t> new_connector_bits;

namespace {

const std::vector<std::string> kLaionKeys = {
    "NSFW",
    "similarity",
    "original_width",
    "original_height"
};

const std::unordered_set<std::string> kHnmExcludedKeys = {
    "detail_desc",
    "prod_name"
};

struct Args {
    std::string dataset_type;
    std::string benchmark;
    std::string graph_path;
    std::string base_path;
    std::string payload_path;
    std::string filters_path;
    std::string out_dir = "../../dataset/fid_tb";

    int threads = 64;
    int nfilters = static_cast<int>(kMaxFilterBits);
    int steiner_factor = 1;
    int ep_factor = 5;
    int isolated_connection_factor = 1;
    int merge_depth = 10;
    int hop_limit = kDefaultHopLimit;

    // Optional explicit dataset shape — skips reading --base when both are set.
    int explicit_dim = 0;
    int explicit_n   = 0;

    // If non-empty, only build TB connector bits for these filter IDs.
    // All other buckets get zeroed TB bits (FID assignment is unaffected).
    std::unordered_set<int> only_filter_ids;

    // If true, skip HNSW index loading and TB computation entirely.
    // Only FID files are written. Incompatible with --only-filter-ids.
    bool fid_only = false;
};

struct DatasetInfo {
    int base_num = 0;
    int base_dim = 0;
};

struct AttributeData {
    std::string key;
    std::vector<std::string> values;
};

struct EncodedAttribute {
    std::string key;
    std::vector<FilterIdType> fid;
    std::string encoding;
    bool numeric = false;
    size_t unique_non_missing = 0;
    size_t missing_count = 0;
    double min_value = 0.0;
    double max_value = 0.0;
    int used_bins = 0;
    std::map<std::string, int> category_map;
};

std::string trim_copy(const std::string& in) {
    size_t start = 0;
    while (start < in.size() && std::isspace(static_cast<unsigned char>(in[start]))) {
        ++start;
    }
    size_t end = in.size();
    while (end > start && std::isspace(static_cast<unsigned char>(in[end - 1]))) {
        --end;
    }
    return in.substr(start, end - start);
}

std::string strip_outer_quotes(const std::string& in) {
    if (in.size() >= 2) {
        if ((in.front() == '"' && in.back() == '"') ||
            (in.front() == '\'' && in.back() == '\'')) {
            return in.substr(1, in.size() - 2);
        }
    }
    return in;
}

std::string sanitize_key_for_filename(const std::string& key) {
    std::string out;
    out.reserve(key.size());
    for (char c : key) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = "attr";
    }
    return out;
}

void ensure_readable_file(const std::string& path, const std::string& flag_name) {
    if (path.empty()) {
        throw std::runtime_error("Missing required argument: " + flag_name);
    }
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        throw std::runtime_error("File does not exist: " + path);
    }
}

void usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " --dataset-type <sift|laion|hnm>"
        << " --benchmark <name>"
        << " --graph <path>"
        << " --base <path>"
        << " [--payload <path>]"
        << " [--filters <path>]"
        << " [--out-dir ../../dataset/fid_tb]"
        << " [--threads 64]"
        << " [--nfilters " << kMaxFilterBits << "]"
        << " [--steiner-factor 1]"
        << " [--ep-factor 5]"
        << " [--isolated-connection-factor 1]"
        << " [--merge-depth 10]"
        << "  # BFS depth limit for progressive cluster merging (stage 4.5); 0 = skip\n"
        << " [--hop-limit " << kDefaultHopLimit << "]"
        << "  # max level-0 hops from an isolated PMN to a PMN (stage 3); default: unbounded\n"
        << " [--only-filter-ids 2,99]"
        << "  # build TB only for listed IDs; others get zero bits\n"
        << " [--fid-only]"
        << "  # skip HNSW loading and TB entirely; write FID files only\n"
        << " [--dim 128 --n 1000000000]"
        << "  # supply dim/N directly; omit --base when both are given\n";
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string cur = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + flag);
            }
            ++i;
            return argv[i];
        };

        if (cur == "--dataset-type") {
            args.dataset_type = require_value(cur);
        } else if (cur == "--benchmark") {
            args.benchmark = require_value(cur);
        } else if (cur == "--graph") {
            args.graph_path = require_value(cur);
        } else if (cur == "--base") {
            args.base_path = require_value(cur);
        } else if (cur == "--payload") {
            args.payload_path = require_value(cur);
        } else if (cur == "--filters") {
            args.filters_path = require_value(cur);
        } else if (cur == "--out-dir") {
            args.out_dir = require_value(cur);
        } else if (cur == "--threads") {
            args.threads = std::stoi(require_value(cur));
        } else if (cur == "--nfilters") {
            args.nfilters = std::stoi(require_value(cur));
        } else if (cur == "--steiner-factor") {
            args.steiner_factor = std::stoi(require_value(cur));
        } else if (cur == "--ep-factor") {
            args.ep_factor = std::stoi(require_value(cur));
        } else if (cur == "--isolated-connection-factor") {
            args.isolated_connection_factor = std::stoi(require_value(cur));
        } else if (cur == "--merge-depth") {
            args.merge_depth = std::stoi(require_value(cur));
        } else if (cur == "--hop-limit") {
            args.hop_limit = std::stoi(require_value(cur));
        } else if (cur == "--only-filter-ids") {
            const std::string ids_str = require_value(cur);
            std::istringstream ss(ids_str);
            std::string token;
            while (std::getline(ss, token, ',')) {
                const int id = std::stoi(token);
                args.only_filter_ids.insert(id);
            }
        } else if (cur == "--fid-only") {
            args.fid_only = true;
        } else if (cur == "--dim") {
            args.explicit_dim = std::stoi(require_value(cur));
        } else if (cur == "--n") {
            args.explicit_n = std::stoi(require_value(cur));
        } else if (cur == "-h" || cur == "--help") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + cur);
        }
    }

    if (args.dataset_type != "sift" && args.dataset_type != "laion" && args.dataset_type != "hnm") {
        throw std::runtime_error("--dataset-type must be one of: sift, laion, hnm");
    }

    if (args.benchmark.empty()) {
        throw std::runtime_error("--benchmark is required");
    }
    if (!args.fid_only) {
        ensure_readable_file(args.graph_path, "--graph");
    }
    const bool has_explicit_shape = (args.explicit_dim > 0 && args.explicit_n > 0);
    if (!has_explicit_shape) {
        ensure_readable_file(args.base_path, "--base");
    } else if (!args.base_path.empty()) {
        ensure_readable_file(args.base_path, "--base");
    }

    if ((args.dataset_type == "laion" || args.dataset_type == "hnm") && args.payload_path.empty()) {
        throw std::runtime_error("--payload is required for laion/hnm");
    }
    if (!args.payload_path.empty()) {
        ensure_readable_file(args.payload_path, "--payload");
    }
    if (!args.filters_path.empty()) {
        ensure_readable_file(args.filters_path, "--filters");
    }

    if (args.threads <= 0) {
        throw std::runtime_error("--threads must be > 0");
    }
    if (args.nfilters <= 0 || args.nfilters > static_cast<int>(kMaxFilterBits)) {
        throw std::runtime_error(
            "--nfilters must be in [1, " + std::to_string(kMaxFilterBits) + "]");
    }
    if (args.hop_limit < 1 || args.merge_depth < 0) {
        throw std::runtime_error("--hop-limit must be >= 1 and --merge-depth >= 0");
    }
    if (args.steiner_factor < 0 || args.ep_factor < 0 || args.isolated_connection_factor < 0) {
        throw std::runtime_error("--steiner-factor, --ep-factor, --isolated-connection-factor must be >= 0");
    }
    for (int id : args.only_filter_ids) {
        if (id < 0 || id >= args.nfilters) {
            throw std::runtime_error("--only-filter-ids contains id " + std::to_string(id) +
                                     " which is outside [0, nfilters=" + std::to_string(args.nfilters) + ")");
        }
    }
    if (args.fid_only && !args.only_filter_ids.empty()) {
        throw std::runtime_error("--fid-only and --only-filter-ids are mutually exclusive");
    }

    return args;
}

DatasetInfo read_base_info(const std::string& base_path) {
    std::ifstream in(base_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open base vectors: " + base_path);
    }

    int32_t dim_i32 = 0;
    if (!in.read(reinterpret_cast<char*>(&dim_i32), sizeof(int32_t))) {
        throw std::runtime_error("Failed to read vector dimension from: " + base_path);
    }
    if (dim_i32 <= 0) {
        throw std::runtime_error("Invalid vector dimension in base file: " + base_path);
    }

    const bool is_bvecs =
        (base_path.size() >= 6 && base_path.substr(base_path.size() - 6) == ".bvecs");
    const uint64_t payload_bytes_per_dim = is_bvecs ? sizeof(uint8_t) : sizeof(float);
    const uint64_t bytes_per_vector =
        sizeof(int32_t) + static_cast<uint64_t>(dim_i32) * payload_bytes_per_dim;

    std::error_code ec;
    const uintmax_t raw_file_size = fs::file_size(base_path, ec);
    if (ec) {
        throw std::runtime_error("Failed to stat base file: " + base_path);
    }

    const uint64_t file_size = static_cast<uint64_t>(raw_file_size);
    if (file_size < bytes_per_vector || (file_size % bytes_per_vector) != 0) {
        throw std::runtime_error("Base file size is not aligned to vector records: " + base_path);
    }

    const uint64_t num_vectors_u64 = file_size / bytes_per_vector;
    if (num_vectors_u64 == 0 || num_vectors_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Vector count is out of supported range for: " + base_path);
    }

    return DatasetInfo{static_cast<int>(num_vectors_u64), dim_i32};
}

std::vector<json> read_jsonl_rows(const std::string& payload_path, size_t limit_rows) {
    std::ifstream in(payload_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open payload: " + payload_path);
    }

    std::vector<json> rows;
    rows.reserve(limit_rows);

    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        ++line_no;
        try {
            rows.push_back(json::parse(line));
            if (rows.size() >= limit_rows) {
                break;
            }
        } catch (...) {
            // Keep row position alignment by storing null row for malformed lines.
            rows.push_back(json::object());
            if (rows.size() >= limit_rows) {
                break;
            }
        }
    }

    if (rows.size() < limit_rows) {
        std::ostringstream oss;
        oss << "Payload rows (" << rows.size() << ") are fewer than base vectors (" << limit_rows << ")";
        throw std::runtime_error(oss.str());
    }

    return rows;
}

std::unordered_map<std::string, std::vector<std::string>> parse_filters_json(
    const std::string& filters_path) {
    std::unordered_map<std::string, std::vector<std::string>> value_map;
    if (filters_path.empty()) {
        return value_map;
    }

    std::ifstream in(filters_path);
    if (!in.is_open()) {
        return value_map;
    }

    json j;
    try {
        in >> j;
    } catch (...) {
        return value_map;
    }

    if (!j.is_array()) {
        return value_map;
    }

    for (const auto& item : j) {
        if (!item.is_object() || !item.contains("name") || !item.contains("values")) {
            continue;
        }
        if (!item["name"].is_string() || !item["values"].is_array()) {
            continue;
        }

        const std::string name = item["name"].get<std::string>();
        std::vector<std::string> values;
        for (const auto& v : item["values"]) {
            if (v.is_string()) {
                values.push_back(v.get<std::string>());
            } else {
                values.push_back(v.dump());
            }
        }
        value_map[name] = std::move(values);
    }

    return value_map;
}

std::string json_value_to_string(const json& row, const std::string& key, bool* missing) {
    if (!row.is_object() || !row.contains(key) || row[key].is_null()) {
        if (missing) {
            *missing = true;
        }
        return "";
    }

    const json& v = row[key];
    if (missing) {
        *missing = false;
    }

    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<long long>());
    }
    if (v.is_number_unsigned()) {
        return std::to_string(v.get<unsigned long long>());
    }
    if (v.is_number_float()) {
        std::ostringstream oss;
        oss << std::setprecision(17) << v.get<double>();
        return oss.str();
    }
    return v.dump();
}

std::vector<AttributeData> build_laion_attributes(const std::vector<json>& rows) {
    std::vector<AttributeData> attrs;
    attrs.reserve(kLaionKeys.size());

    for (const auto& key : kLaionKeys) {
        AttributeData attr;
        attr.key = key;
        attr.values.reserve(rows.size());
        for (const auto& row : rows) {
            bool missing = false;
            attr.values.push_back(json_value_to_string(row, key, &missing));
        }
        attrs.push_back(std::move(attr));
    }
    return attrs;
}

std::vector<AttributeData> build_hnm_attributes(const std::vector<json>& rows) {
    std::set<std::string> keys;
    for (const auto& row : rows) {
        if (!row.is_object()) {
            continue;
        }
        for (auto it = row.begin(); it != row.end(); ++it) {
            if (kHnmExcludedKeys.count(it.key()) == 0) {
                keys.insert(it.key());
            }
        }
    }

    std::vector<AttributeData> attrs;
    attrs.reserve(keys.size());
    for (const auto& key : keys) {
        AttributeData attr;
        attr.key = key;
        attr.values.reserve(rows.size());
        for (const auto& row : rows) {
            bool missing = false;
            attr.values.push_back(json_value_to_string(row, key, &missing));
        }
        attrs.push_back(std::move(attr));
    }
    return attrs;
}

bool parse_double_strict(const std::string& s, double* out) {
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        return false;
    }
    if (out) {
        *out = v;
    }
    return true;
}

EncodedAttribute encode_attribute(
    const AttributeData& attr,
    int nfilters_local,
    const std::unordered_map<std::string, std::vector<std::string>>& filter_value_map) {
    EncodedAttribute out;
    out.key = attr.key;
    out.fid.resize(attr.values.size(), static_cast<FilterIdType>(0));

    size_t missing_count = 0;
    std::vector<double> numeric_values(attr.values.size(), 0.0);
    bool all_numeric = true;
    std::set<std::string> unique_values;

    for (size_t i = 0; i < attr.values.size(); ++i) {
        std::string v = trim_copy(strip_outer_quotes(attr.values[i]));
        if (v.empty()) {
            ++missing_count;
            continue;
        }

        unique_values.insert(v);
        double d = 0.0;
        if (!parse_double_strict(v, &d)) {
            all_numeric = false;
        } else {
            numeric_values[i] = d;
        }
    }

    out.missing_count = missing_count;
    out.unique_non_missing = unique_values.size();

    // Reserve one bucket for missing values.
    const int missing_bucket = nfilters_local - 1;
    const int usable_bins = std::max(1, missing_bucket);

    // Prefer categorical mapping when unique values fit in available bins.
    if (unique_values.size() <= static_cast<size_t>(usable_bins)) {
        out.encoding = "categorical_sorted";
        out.numeric = false;

        auto map_it = filter_value_map.find(attr.key);
        if (map_it != filter_value_map.end() && !map_it->second.empty()) {
            int next = 0;
            for (const auto& raw_value : map_it->second) {
                const std::string norm = trim_copy(strip_outer_quotes(raw_value));
                if (norm.empty()) {
                    continue;
                }
                if (out.category_map.find(norm) == out.category_map.end() && next < usable_bins) {
                    out.category_map[norm] = next++;
                }
            }
            for (const auto& v : unique_values) {
                if (out.category_map.find(v) == out.category_map.end() && next < usable_bins) {
                    out.category_map[v] = next++;
                }
            }
        } else {
            int idx = 0;
            for (const auto& v : unique_values) {
                out.category_map[v] = idx++;
            }
        }

        for (size_t i = 0; i < attr.values.size(); ++i) {
            std::string v = trim_copy(strip_outer_quotes(attr.values[i]));
            if (v.empty()) {
                out.fid[i] = static_cast<FilterIdType>(missing_bucket);
                continue;
            }
            auto it = out.category_map.find(v);
            if (it == out.category_map.end()) {
                out.fid[i] = static_cast<FilterIdType>(missing_bucket);
            } else {
                out.fid[i] = static_cast<FilterIdType>(it->second);
            }
        }

        out.used_bins = static_cast<int>(out.category_map.size()) + (missing_count > 0 ? 1 : 0);
        return out;
    }

    // Numeric quantization fallback when cardinality is high.
    out.encoding = "numeric_minmax_quantized";
    out.numeric = true;

    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < attr.values.size(); ++i) {
        std::string v = trim_copy(strip_outer_quotes(attr.values[i]));
        if (v.empty()) {
            continue;
        }
        double d = 0.0;
        if (!parse_double_strict(v, &d)) {
            continue;
        }
        min_v = std::min(min_v, d);
        max_v = std::max(max_v, d);
    }

    if (!std::isfinite(min_v) || !std::isfinite(max_v) || max_v <= min_v) {
        // Degenerate case: map all present values to zero and missing to reserved bucket.
        min_v = 0.0;
        max_v = 0.0;
        for (size_t i = 0; i < attr.values.size(); ++i) {
            std::string v = trim_copy(strip_outer_quotes(attr.values[i]));
            out.fid[i] = v.empty() ? static_cast<FilterIdType>(missing_bucket) : static_cast<FilterIdType>(0);
        }
        out.used_bins = 1 + (missing_count > 0 ? 1 : 0);
        out.min_value = min_v;
        out.max_value = max_v;
        return out;
    }

    const double range = max_v - min_v;
    const int bins = usable_bins;
    for (size_t i = 0; i < attr.values.size(); ++i) {
        std::string v = trim_copy(strip_outer_quotes(attr.values[i]));
        if (v.empty()) {
            out.fid[i] = static_cast<FilterIdType>(missing_bucket);
            continue;
        }
        double d = 0.0;
        if (!parse_double_strict(v, &d)) {
            out.fid[i] = static_cast<FilterIdType>(missing_bucket);
            continue;
        }

        int bucket = 0;
        if (range > 0.0) {
            const double normalized = (d - min_v) / range;
            int idx = static_cast<int>(normalized * bins);
            if (idx < 0) {
                idx = 0;
            }
            if (idx >= bins) {
                idx = bins - 1;
            }
            bucket = idx;
        }
        out.fid[i] = static_cast<FilterIdType>(bucket);
    }

    out.min_value = min_v;
    out.max_value = max_v;
    out.used_bins = bins + (missing_count > 0 ? 1 : 0);
    return out;
}

void apply_sift_synthetic_id_bucket_encoding(
    EncodedAttribute* encoded,
    size_t row_count,
    int nfilters_local) {
    if (encoded == nullptr) {
        throw std::runtime_error("Null encoded attribute for sift synthetic_id_bucket override");
    }
    if (nfilters_local <= 0 || nfilters_local > static_cast<int>(kMaxFilterBits)) {
        throw std::runtime_error(
            "nfilters must be in [1, " + std::to_string(kMaxFilterBits) +
            "] for sift synthetic_id_bucket override");
    }

    encoded->fid.assign(row_count, static_cast<FilterIdType>(0));

    const size_t base_per_bucket = row_count / static_cast<size_t>(nfilters_local);
    for (int bucket = 0; bucket < nfilters_local - 1; ++bucket) {
        const size_t start = static_cast<size_t>(bucket) * base_per_bucket;
        const size_t end = std::min(row_count, static_cast<size_t>(bucket + 1) * base_per_bucket);
        for (size_t i = start; i < end; ++i) {
            encoded->fid[i] = static_cast<FilterIdType>(bucket);
        }
    }

    const size_t last_start = static_cast<size_t>(nfilters_local - 1) * base_per_bucket;
    for (size_t i = last_start; i < row_count; ++i) {
        encoded->fid[i] = static_cast<FilterIdType>(nfilters_local - 1);
    }

    encoded->encoding = "categorical_sorted";
    encoded->numeric = false;
    encoded->missing_count = 0;
    encoded->category_map.clear();
    for (int bucket = 0; bucket < nfilters_local; ++bucket) {
        encoded->category_map[std::to_string(bucket)] = bucket;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(nfilters_local), 0);
    size_t unique_count = 0;
    for (FilterIdType bucket : encoded->fid) {
        const size_t idx = static_cast<size_t>(bucket);
        if (idx < seen.size() && seen[idx] == 0) {
            seen[idx] = 1;
            ++unique_count;
        }
    }
    encoded->unique_non_missing = unique_count;
    encoded->used_bins = static_cast<int>(unique_count);
    encoded->min_value = 0.0;
    encoded->max_value = static_cast<double>(std::max(0, nfilters_local - 1));
}

void clear_unused_tb_bits(std::vector<FilterBitset>* tb, int nfilters_local) {
    if (tb == nullptr) {
        throw std::runtime_error("Null TB pointer for clearing unused bits");
    }
    if (nfilters_local < 0 || nfilters_local > static_cast<int>(kMaxFilterBits)) {
        throw std::runtime_error(
            "nfilters must be in [0, " + std::to_string(kMaxFilterBits) + "] while clearing TB bits");
    }
    if (nfilters_local >= static_cast<int>(kMaxFilterBits)) {
        return;
    }

    for (FilterBitset& node_bits : *tb) {
        for (int bit = nfilters_local; bit < static_cast<int>(kMaxFilterBits); ++bit) {
            node_bits.reset(static_cast<size_t>(bit));
        }
    }
}

std::vector<FilterBitset> build_tb_for_attribute(
    hnswlib::HierarchicalNSW<float>* index,
    const std::vector<FilterIdType>& fid_values,
    int nfilters_local,
    int base_dim,
    int steiner_factor_local,
    int ep_factor_local,
    float random_rate,
    const std::unordered_set<int>& only_filter_ids = {}) {
    // post_proc utilities still read these globals directly.
    filter_ids = fid_values;

    if (fid_values.size() != static_cast<size_t>(nElements)) {
        std::ostringstream oss;
        oss << "FID length (" << fid_values.size() << ") does not match nElements (" << nElements << ")";
        throw std::runtime_error(oss.str());
    }

    using Clock = std::chrono::steady_clock;
    auto elapsed_s = [](Clock::time_point t0) {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };

    std::vector<FilterBitset> local_connector_bits(nElements);

    std::cout << "[TB] stage 1/6: analyze_graph_connections (" << nElements << " nodes)..." << std::flush;
    auto t0 = Clock::now();
    std::vector<FilterBitset> connections = analyze_graph_connections(index, fid_values);
    std::cout << " done (" << elapsed_s(t0) << "s)\n";

    std::vector<int> group_counts(nfilters_local, 0);
    for (FilterIdType g : fid_values) {
        if (static_cast<size_t>(g) < group_counts.size()) {
            ++group_counts[static_cast<size_t>(g)];
        }
    }

    // Build active group list for progress reporting.
    std::vector<int> active_groups;
    for (int g = 0; g < nfilters_local; ++g) {
        if (group_counts[g] > 0 && (only_filter_ids.empty() || only_filter_ids.count(g) > 0)) {
            active_groups.push_back(g);
        }
    }
    std::cout << "[TB] " << active_groups.size() << " active group(s) to process: [";
    for (size_t i = 0; i < active_groups.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << active_groups[i];
    }
    std::cout << "]\n";

    int group_progress = 0;
    for (int group_id : active_groups) {
        ++group_progress;
        const std::string gpfx = "[group " + std::to_string(group_progress) + "/" +
                                  std::to_string(active_groups.size()) + " id=" +
                                  std::to_string(group_id) + "]";

        std::cout << gpfx << " stage 2/6: leaf_search..." << std::flush;
        t0 = Clock::now();
        auto isolated_points = leaf_search(index, static_cast<size_t>(group_id), fid_values);
        std::cout << " done (" << elapsed_s(t0) << "s), " << isolated_points.size() << " isolated points\n";

        std::cout << gpfx << " stage 3/6: search_leaf_path_4..." << std::flush;
        t0 = Clock::now();
        auto paths = search_leaf_path_4(index, isolated_points, connections, fid_values, static_cast<size_t>(group_id));
        std::cout << " done (" << elapsed_s(t0) << "s), " << paths.size() << " paths\n";

        local_connector_bits = connection_bit_generator(local_connector_bits, paths, static_cast<size_t>(group_id), random_rate);

        std::vector<int> node_indices;
        node_indices.reserve(group_counts[group_id]);
        for (int i = 0; i < nElements; ++i) {
            if (fid_values[i] == static_cast<FilterIdType>(group_id)) {
                local_connector_bits[i].set(group_id);
                node_indices.push_back(i);
            }
        }

        // Keep global connector_bits aligned for helper routines that rely on globals.
        connector_bits = local_connector_bits;

        std::cout << gpfx << " stage 4/6: find_num_cluster (" << node_indices.size() << " nodes)..." << std::flush;
        t0 = Clock::now();
        std::vector<std::vector<int>> cluster_node_info = find_num_cluster(index, node_indices, static_cast<size_t>(group_id));
        std::cout << " done (" << elapsed_s(t0) << "s), " << cluster_node_info.size() << " cluster(s)\n";

        // ── ADDITIONAL STAGE 4.5: Progressive Cluster Merging ────────────
        // Greedily merges disconnected clusters by BFS-ing from each
        // cluster's representative node up to --merge-depth hops.
        // Runs in a loop until convergence.  Skipped when merge_depth == 0.
        if (merge_depth > 0 && cluster_node_info.size() > 1) {
            std::cout << gpfx << " stage 4.5: progressive_cluster_merge"
                      << " (depth=" << merge_depth << ")...\n";
            t0 = Clock::now();
            cluster_node_info = merge_clusters_progressive(
                index, cluster_node_info, local_connector_bits,
                fid_values, static_cast<size_t>(group_id), merge_depth);
            std::cout << gpfx << " stage 4.5 done (" << elapsed_s(t0) << "s), "
                      << cluster_node_info.size() << " cluster(s) remaining\n";
        } else {
            std::cout << gpfx << " stage 4.5 done (0s), "
                      << cluster_node_info.size() << " cluster(s) remaining";
            if (merge_depth <= 0) {
                std::cout << " (merge_depth=0 skipped)\n";
            } else {
                std::cout << " (single cluster)\n";
            }
        }
        // ─────────────────────────────────────────────────────────────────

        std::cout << gpfx << " stage 5/6: steiner_tree";
        if (cluster_node_info.size() > 1) {
            std::vector<int> terminal_nodes = getTerminalNodes(cluster_node_info, steiner_factor_local);
            std::cout << " (" << terminal_nodes.size() << " terminals)..." << std::flush;
            t0 = Clock::now();
            std::vector<int> connected_path = get_steiner_tree(index, base_dim, terminal_nodes,
                                                               1); // deterministic native MST tie order; construction is not timed QPS
            std::cout << " done (" << elapsed_s(t0) << "s), " << connected_path.size() << " nodes added\n";
            for (int node : connected_path) {
                local_connector_bits[node].set(group_id);
            }
        } else {
            std::cout << " skipped (single cluster)\n";
        }

        if (!cluster_node_info.empty()) {
            std::cout << gpfx << " stage 6/6: EP collection + findConnectorPathsFromEPs..." << std::flush;
            t0 = Clock::now();
            // Flag nodes that exist at level 1, then compact — avoids mutex on a hot push_back.
            std::vector<uint8_t> is_ep(static_cast<size_t>(nElements), 0);
            ParallelFor(0, static_cast<size_t>(nElements), static_cast<size_t>(nThreads),
                        [&](size_t internal_id, size_t /*thread_id*/) {
                auto* linklist = index->get_linklist_at_level(static_cast<tableint>(internal_id), 1);
                if (linklist != nullptr) {
                    is_ep[internal_id] = 1;
                }
            });
            std::vector<int> ep_ids;
            ep_ids.reserve(nElements / 8);
            for (int internal_id = 0; internal_id < nElements; ++internal_id) {
                if (is_ep[static_cast<size_t>(internal_id)]) {
                    ep_ids.push_back(internal_id);
                }
            }
            std::vector<std::vector<int>> connector_paths_from_eps =
                findConnectorPathsFromEPs(index, ep_ids, static_cast<size_t>(group_id), ep_factor_local);
            for (const auto& path : connector_paths_from_eps) {
                for (int node : path) {
                    local_connector_bits[node].set(group_id);
                }
            }
            std::cout << " done (" << elapsed_s(t0) << "s), "
                      << ep_ids.size() << " EPs, " << connector_paths_from_eps.size() << " paths\n";
        } else {
            std::cout << gpfx << " stage 6/6: EP paths skipped (no clusters)\n";
        }

        const int remaining = static_cast<int>(active_groups.size()) - group_progress;
        std::cout << gpfx << " complete — " << group_progress << "/"
                  << active_groups.size() << " groups done, " << remaining << " remaining\n";
    }

    return local_connector_bits;
}

void write_manifest(
    const fs::path& manifest_path,
    const Args& args,
    const DatasetInfo& ds,
    const std::vector<EncodedAttribute>& attrs,
    const std::vector<std::string>& fid_files,
    const std::vector<std::string>& tb_files) {
    json j;
    j["dataset_type"] = args.dataset_type;
    j["benchmark"] = args.benchmark;
    j["graph_path"] = args.graph_path;
    j["base_path"] = args.base_path;
    j["payload_path"] = args.payload_path;
    j["filters_path"] = args.filters_path;
    j["n_elements"] = ds.base_num;
    j["dimension"] = ds.base_dim;
    j["threads"] = args.threads;
    j["nfilters"] = args.nfilters;
    j["steiner_factor"] = args.steiner_factor;
    j["ep_factor"] = args.ep_factor;
    j["isolated_connection_factor"] = args.isolated_connection_factor;
    j["hop_limit"] = args.hop_limit;
    j["merge_depth"] = args.merge_depth;

    j["attributes"] = json::array();
    for (size_t i = 0; i < attrs.size(); ++i) {
        const auto& a = attrs[i];
        json item;
        item["key"] = a.key;
        item["encoding"] = a.encoding;
        item["numeric"] = a.numeric;
        item["unique_non_missing"] = a.unique_non_missing;
        item["missing_count"] = a.missing_count;
        item["used_bins"] = a.used_bins;
        item["fid_file"] = fid_files[i];
        item["tb_file"] = tb_files[i];
        if (a.numeric) {
            item["min_value"] = a.min_value;
            item["max_value"] = a.max_value;
        }
        if (!a.category_map.empty()) {
            json cat;
            for (const auto& kv : a.category_map) {
                cat[kv.first] = kv.second;
            }
            item["category_map"] = cat;
        }
        j["attributes"].push_back(std::move(item));
    }

    std::ofstream out(manifest_path);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to write manifest: " + manifest_path.string());
    }
    out << std::setw(2) << j << "\n";
}

void write_log(
    const fs::path& log_path,
    const Args& args,
    const DatasetInfo& ds,
    const std::vector<EncodedAttribute>& attrs,
    const std::vector<std::string>& fid_files,
    const std::vector<std::string>& tb_files) {
    std::ofstream out(log_path);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to write log: " + log_path.string());
    }

    out << "build_FID_TB log\n";
    out << "dataset_type: " << args.dataset_type << "\n";
    out << "benchmark: " << args.benchmark << "\n";
    out << "nElements: " << ds.base_num << "\n";
    out << "base_dim: " << ds.base_dim << "\n";
    out << "threads: " << args.threads << "\n";
    out << "nfilters: " << args.nfilters << "\n";
    out << "steiner_factor: " << args.steiner_factor << "\n";
    out << "ep_factor: " << args.ep_factor << "\n";
    out << "isolated_connection_factor: " << args.isolated_connection_factor << "\n";
    out << "hop_limit: " << args.hop_limit << "\n";
    out << "merge_depth: " << args.merge_depth << "\n";
    if (!args.only_filter_ids.empty()) {
        out << "only_filter_ids:";
        for (int id : args.only_filter_ids) { out << " " << id; }
        out << "\n";
    }
    out << "\n";

    out << "attributes_used: " << attrs.size() << "\n";
    for (size_t i = 0; i < attrs.size(); ++i) {
        const auto& a = attrs[i];
        out << "- key: " << a.key << "\n";
        out << "  encoding: " << a.encoding << "\n";
        out << "  unique_non_missing: " << a.unique_non_missing << "\n";
        out << "  missing_count: " << a.missing_count << "\n";
        out << "  used_bins: " << a.used_bins << "\n";
        if (a.numeric) {
            out << "  min: " << a.min_value << "\n";
            out << "  max: " << a.max_value << "\n";
        }
        out << "  fid: " << fid_files[i] << "\n";
        out << "  tb: " << tb_files[i] << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);

        dataset_type = args.dataset_type;
        nThreads = args.threads;
        nFilters = args.nfilters;
        steiner_factor = args.steiner_factor;
        ep_factor = args.ep_factor;
        isolated_connection_factor = args.isolated_connection_factor;
        merge_depth = args.merge_depth;
        sensitivity_h = args.hop_limit;

        DatasetInfo ds;
        if (args.explicit_dim > 0 && args.explicit_n > 0) {
            ds.base_dim = args.explicit_dim;
            ds.base_num = args.explicit_n;
        } else {
            ds = read_base_info(args.base_path);
        }

        hnswlib::HierarchicalNSW<float>* index = nullptr;
        if (!args.fid_only) {
            hnswlib::L2Space space(ds.base_dim);
            index = new hnswlib::HierarchicalNSW<float>(&space, args.graph_path);
            const size_t index_count = index->getCurrentElementCount();
            if (index_count == 0) {
                delete index;
                throw std::runtime_error("Graph contains zero elements");
            }
            if (index_count != static_cast<size_t>(ds.base_num)) {
                delete index;
                std::ostringstream oss;
                oss << "Base vector count (" << ds.base_num
                    << ") does not match graph element count (" << index_count << ")";
                throw std::runtime_error(oss.str());
            }
            if (index_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
                delete index;
                throw std::runtime_error("Graph element count exceeds supported int range");
            }
            nElements = static_cast<int>(index_count);
        } else {
            std::cout << "[fid-only] skipping HNSW index load\n";
            nElements = ds.base_num;
        }

        if (!args.only_filter_ids.empty()) {
            std::cout << "only-filter-ids active: building TB for buckets {";
            bool first = true;
            for (int id : args.only_filter_ids) {
                if (!first) { std::cout << ", "; }
                std::cout << id;
                first = false;
            }
            std::cout << "} only; all other buckets get zero TB bits." << std::endl;
        }

        std::vector<AttributeData> attributes;
        std::unordered_map<std::string, std::vector<std::string>> filter_value_map =
            parse_filters_json(args.filters_path);

        if (args.dataset_type == "sift") {
            AttributeData attr;
            attr.key = "synthetic_id_bucket";
            attributes.push_back(std::move(attr));
        } else if (args.dataset_type == "laion") {
            std::vector<json> rows = read_jsonl_rows(args.payload_path, static_cast<size_t>(ds.base_num));
            attributes = build_laion_attributes(rows);
        } else {
            std::vector<json> rows = read_jsonl_rows(args.payload_path, static_cast<size_t>(ds.base_num));
            attributes = build_hnm_attributes(rows);
        }

        if (attributes.empty()) {
            throw std::runtime_error("No attributes selected for FID/TB generation");
        }

        fs::path benchmark_dir = fs::path(args.out_dir) / args.benchmark;
        fs::create_directories(benchmark_dir);

        std::vector<EncodedAttribute> encoded_attrs;
        encoded_attrs.reserve(attributes.size());

        std::vector<std::string> fid_files;
        std::vector<std::string> tb_files;
        fid_files.reserve(attributes.size());
        tb_files.reserve(attributes.size());

        using Clock = std::chrono::steady_clock;
        auto elapsed_s = [](Clock::time_point t0) {
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };

        const int n_attrs = static_cast<int>(attributes.size());
        std::cout << "[main] " << n_attrs << " attribute(s) to process\n";

        int attr_idx = 0;
        for (const auto& attr : attributes) {
            ++attr_idx;
            std::cout << "\n[attr " << attr_idx << "/" << n_attrs << "] " << attr.key << "\n";

            std::cout << "[attr " << attr_idx << "/" << n_attrs << "] encoding FID..." << std::flush;
            auto t_attr = Clock::now();
            EncodedAttribute encoded;
            if (args.dataset_type == "sift" && attr.key == "synthetic_id_bucket") {
                encoded.key = attr.key;
                apply_sift_synthetic_id_bucket_encoding(
                    &encoded,
                    static_cast<size_t>(nElements),
                    args.nfilters);
            } else {
                encoded = encode_attribute(attr, args.nfilters, filter_value_map);
            }
            std::cout << " done (" << elapsed_s(t_attr) << "s)\n";

            const std::string safe_key = sanitize_key_for_filename(attr.key);
            const std::string fid_name = args.benchmark + "_" + safe_key + "_fid.bin";
            const std::string tb_name = args.benchmark + "_" + safe_key + "_tb.bin";
            const fs::path fid_path = benchmark_dir / fid_name;
            const fs::path tb_path = benchmark_dir / tb_name;

            // Experiments read one uint8 per node; nfilters <= 256 keeps every ID in range.
            saveIDs_uint8(std::vector<uint8_t>(encoded.fid.begin(), encoded.fid.end()),
                          fid_path.string(), args.nfilters);

            if (!args.fid_only) {
                std::cout << "[attr " << attr_idx << "/" << n_attrs << "] building TB...\n";
                auto t_tb = Clock::now();
                std::vector<FilterBitset> tb = build_tb_for_attribute(
                    index,
                    encoded.fid,
                    args.nfilters,
                    ds.base_dim,
                    args.steiner_factor,
                    args.ep_factor,
                    0.0f,
                    args.only_filter_ids);
                std::cout << "[attr " << attr_idx << "/" << n_attrs << "] TB done (" << elapsed_s(t_tb) << "s)\n";
                clear_unused_tb_bits(&tb, args.nfilters);
                saveBitsets256(tb, tb_path.string());
                tb_files.push_back(tb_name);
            } else {
                std::cout << "[attr " << attr_idx << "/" << n_attrs << "] skipping TB (--fid-only)\n";
            }

            encoded_attrs.push_back(std::move(encoded));
            fid_files.push_back(fid_name);

            std::cout << "[attr " << attr_idx << "/" << n_attrs << "] saved FID/TB for '"
                      << attr.key << "' (attr total: " << elapsed_s(t_attr) << "s) — "
                      << (n_attrs - attr_idx) << " attribute(s) remaining\n";
        }

        write_manifest(benchmark_dir / "manifest.json", args, ds, encoded_attrs, fid_files, tb_files);
        write_log(benchmark_dir / "build_fid_tb.log", args, ds, encoded_attrs, fid_files, tb_files);

        delete index;

        std::cout << "Done. Outputs under: " << benchmark_dir.string() << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
