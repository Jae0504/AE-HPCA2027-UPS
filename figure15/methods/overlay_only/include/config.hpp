#pragma once

#include "io.hpp"
#include "../hnswlib/json.hpp"
#include <chrono>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

namespace overlay_only {
using Json = nlohmann::json;

inline Json predicate_leaves(const Json& condition) {
    return condition.contains("predicates") ? condition.at("predicates") : Json::array({condition});
}

inline std::vector<std::string> split(const std::string& value) {
    std::vector<std::string> result;
    std::istringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) throw std::runtime_error("Empty item in list: " + value);
        result.push_back(item);
    }
    if (result.empty() || value.back() == ',') throw std::runtime_error("Empty list item");
    return result;
}

inline std::size_t integer(const std::string& value) {
    std::size_t end = 0;
    if (value.empty() || value.front() == '-') throw std::runtime_error("Expected unsigned integer: " + value);
    auto result = std::stoull(value, &end);
    if (end != value.size()) throw std::runtime_error("Expected unsigned integer: " + value);
    return result;
}

struct Options {
    Json config;
    fs::path config_path;
    fs::path output;
    bool check = false;
};

inline void help() {
    std::cout << "Usage: overlay_search --config configs/DATASET.json [options]\n"
        "  --check                  Validate input headers without loading the graph\n"
        "  --ef 10,20,50,100        Sweep efSearch (>= k unless allow_ef_below_k)\n"
        "  --k 10 --queries 1000    Top-k and query prefix (0 means all queries)\n"
        "  --threads 1 --repeats 3  Search threads and timed repetitions\n"
        "  --warmup 100             Warmup query count per condition/ef\n"
        "  --conditions NAME,...   Select configured conditions\n"
        "  --output results/x.csv  CSV and effective configuration (new files only)\n";
}

inline Options parse_options(int argc, char** argv) {
    std::map<std::string, std::string> args;
    Options options;
    const std::set<std::string> known = {"--config", "--ef", "--k", "--queries", "--threads",
        "--repeats", "--warmup", "--conditions", "--output"};
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--check") { options.check = true; continue; }
        if (!known.count(key) || i + 1 == argc) throw std::runtime_error("Unknown option or missing value: " + key);
        if (args.count(key)) throw std::runtime_error("Duplicate option: " + key);
        args[key] = argv[++i];
    }
    if (!args.count("--config")) throw std::runtime_error("--config is required");
    options.config_path = fs::absolute(args.at("--config"));
    auto input = open_input(options.config_path);
    input >> options.config;
    auto& c = options.config;
    for (const auto& pair : std::vector<std::pair<std::string, std::string>>{
            {"--k", "k"}, {"--queries", "num_queries"}, {"--threads", "threads"},
            {"--repeats", "repeats"}, {"--warmup", "warmup_queries"}}) {
        if (args.count(pair.first)) c[pair.second] = integer(args.at(pair.first));
    }
    if (args.count("--ef")) {
        c["ef_search"] = Json::array();
        for (const auto& item : split(args.at("--ef"))) c["ef_search"].push_back(integer(item));
        for (auto& condition : c.at("conditions")) condition.erase("ef_search");
    }
    if (args.count("--conditions")) {
        auto names = split(args.at("--conditions"));
        std::set<std::string> pending(names.begin(), names.end());
        Json selected = Json::array();
        for (const auto& condition : c.at("conditions")) {
            if (pending.erase(condition.at("name").get<std::string>())) selected.push_back(condition);
        }
        if (!pending.empty()) throw std::runtime_error("Unknown condition: " + *pending.begin());
        c["conditions"] = std::move(selected);
    }
    auto resolve = [&](Json& path) {
        fs::path p = path.get<std::string>();
        if (p.empty()) throw std::runtime_error("An input path is empty");
        if (p.is_relative()) p = options.config_path.parent_path() / p;
        path = p.lexically_normal().string();
    };
    resolve(c.at("graph"));
    resolve(c.at("queries"));
    if (!c.at("overlays").is_object() || c.at("overlays").empty()) throw std::runtime_error("overlays must be a nonempty object");
    for (auto& overlay : c.at("overlays").items()) {
        if (overlay.key().empty()) throw std::runtime_error("Overlay names must be nonempty");
        resolve(overlay.value().at("fid"));
        resolve(overlay.value().at("tb"));
        if (overlay.value().contains("numeric")) resolve(overlay.value().at("numeric").at("payload"));
    }
    std::set<std::string> names;
    for (auto& condition : c.at("conditions")) {
        condition["ground_truth_mode"] = condition.value("ground_truth_mode", std::string("file"));
        if (condition.at("ground_truth_mode") == "file") resolve(condition.at("ground_truth"));
        else if (condition.at("ground_truth_mode") != "compute")
            throw std::runtime_error("ground_truth_mode must be file or compute");
        condition["ground_truth_source"] = condition.value("ground_truth_source", std::string("overlay_internal_id"));
        if (condition.at("ground_truth_source") == "payload_by_label") {
            if (condition.at("ground_truth_mode") != "compute")
                throw std::runtime_error("payload_by_label requires computed ground truth");
            resolve(condition.at("ground_truth_payload"));
        } else if (condition.at("ground_truth_source") != "overlay_internal_id") {
            throw std::runtime_error("Unknown ground_truth_source");
        }
        const auto name = condition.at("name").get<std::string>();
        if (name.empty() || !names.insert(name).second) throw std::runtime_error("Condition names must be unique and nonempty");
        if (condition.contains("predicates")) {
            if (condition.value("op", std::string()) != "and" && condition.value("op", std::string()) != "or")
                throw std::runtime_error("Compound conditions require op: and or or");
            if (!condition.at("predicates").is_array() || condition.at("predicates").size() < 2)
                throw std::runtime_error("Compound conditions require at least two predicates");
        }
        for (const auto& leaf : predicate_leaves(condition)) {
            if (condition.at("ground_truth_source") == "payload_by_label" &&
                (!leaf.contains("field") || !leaf.contains("equals")))
                throw std::runtime_error("Payload ground truth requires field and equals on each predicate");
            if (leaf.contains("predicates")) throw std::runtime_error("Nested compound predicates are not supported");
            const auto overlay_name = leaf.at("overlay").get<std::string>();
            if (!c.at("overlays").contains(overlay_name)) throw std::runtime_error("Unknown overlay in condition " + name);
            RawOverlay selection;
            selection.select(leaf.at("groups").get<std::vector<int>>());
            if (leaf.contains("range")) {
                const auto& range = leaf.at("range");
                if (!range.is_array() || range.size() != 2 || !range[0].is_number_integer() ||
                    !range[1].is_number_integer() || range[0].get<std::int64_t>() < 0 ||
                    range[1].get<std::int64_t>() < range[0].get<std::int64_t>() ||
                    range[1].get<std::uint64_t>() >= std::numeric_limits<std::uint32_t>::max())
                    throw std::runtime_error("range must contain two inclusive uint32 bounds (excluding missing-value sentinel)");
                if (!c.at("overlays").at(overlay_name).contains("numeric"))
                    throw std::runtime_error("Numeric range requires numeric payload metadata");
            }
        }
    }
    if (names.empty()) throw std::runtime_error("No conditions configured");
    for (const auto& key : {"k", "threads", "repeats", "num_queries", "warmup_queries"}) {
        if (!c.at(key).is_number_integer() || c.at(key).get<std::int64_t>() < 0)
            throw std::runtime_error(std::string(key) + " must be a nonnegative integer");
    }
    if (!c.at("k").get<std::size_t>() || !c.at("threads").get<std::size_t>() || !c.at("repeats").get<std::size_t>())
        throw std::runtime_error("k, threads, repeats must be positive");
    c["allow_ef_below_k"] = c.value("allow_ef_below_k", false);
    const auto validate_efs = [&](const Json& values) {
        if (!values.is_array() || values.empty()) throw std::runtime_error("ef_search must be a nonempty list");
        for (const auto& ef : values) {
            const auto minimum = c.at("allow_ef_below_k").get<bool>() ? 1 : c.at("k").get<std::int64_t>();
            if (!ef.is_number_integer() || ef.get<std::int64_t>() < minimum)
                throw std::runtime_error("Each efSearch must be positive and >= k unless allow_ef_below_k is true");
        }
    };
    validate_efs(c.at("ef_search"));
    for (const auto& condition : c.at("conditions")) {
        if (condition.contains("ef_search")) validate_efs(condition.at("ef_search"));
    }
    c["search_stop_mode"] = c.value("search_stop_mode", std::string("distance_bound"));
    if (c.at("search_stop_mode") != "distance_bound" && c.at("search_stop_mode") != "result_count")
        throw std::runtime_error("search_stop_mode must be distance_bound or result_count");
    c["tb_only_traversal"] = c.value("tb_only_traversal", false);
    c["timing_mode"] = c.value("timing_mode", std::string("batch"));
    if (c.at("timing_mode") != "batch" && c.at("timing_mode") != "compass_per_query")
        throw std::runtime_error("timing_mode must be batch or compass_per_query");
    if (c.at("timing_mode") == "compass_per_query" && c.at("threads") != 1)
        throw std::runtime_error("compass_per_query timing requires threads=1");
    c["index_load_mode"] = c.value("index_load_mode", std::string("standard"));
    if (c.at("index_load_mode") != "standard" && c.at("index_load_mode") != "mmap_readonly")
        throw std::runtime_error("index_load_mode must be standard or mmap_readonly");
    const auto format = c.at("query_format").get<std::string>();
    if (format != "bvecs" && format != "fvecs") throw std::runtime_error("query_format must be bvecs or fvecs");
    c["vector_type"] = c.value("vector_type", std::string("float32"));
    const auto vector_type = c.at("vector_type").get<std::string>();
    if (vector_type != "float32" && vector_type != "uint8") throw std::runtime_error("vector_type must be float32 or uint8");
    if (vector_type == "uint8" && format != "bvecs") throw std::runtime_error("uint8 indexes require bvecs queries");
    if (c.at("dataset").get<std::string>().empty()) throw std::runtime_error("dataset must be nonempty");
    if (args.count("--output")) options.output = args.at("--output");
    else options.output = fs::path("results") / (c.at("dataset").get<std::string>() + "_" +
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".csv");
    return options;
}

}  // namespace overlay_only
