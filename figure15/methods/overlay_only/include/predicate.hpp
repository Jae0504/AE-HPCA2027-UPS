#pragma once

#include "config.hpp"

namespace overlay_only {

// This is only the exact-recall oracle, never a search/traversal bitmap. HNM's
// COMPASS oracle looks up metadata by external graph label, whereas its raw
// search overlays are indexed by internal ID. Preserve that distinction.
inline std::vector<bool> load_gt_payload_matches(const Json& condition, std::size_t nodes) {
    const auto path = condition.at("ground_truth_payload").get<std::string>();
    auto input = open_input(path);
    const auto leaves = predicate_leaves(condition);
    const bool conjunction = condition.value("op", std::string("and")) == "and";
    std::vector<bool> matches;
    matches.reserve(nodes);
    std::string line;
    while (std::getline(input, line)) {
        if (matches.size() >= nodes) throw std::runtime_error("Too many ground-truth payload rows");
        const auto row = Json::parse(line);
        bool result = conjunction;
        for (const auto& leaf : leaves) {
            const auto field = leaf.at("field").get<std::string>();
            const bool match = row.contains(field) && row.at(field) == leaf.at("equals");
            result = conjunction ? result && match : result || match;
        }
        matches.push_back(result);
    }
    if (matches.size() != nodes) throw std::runtime_error("Ground-truth payload row count differs from graph");
    return matches;
}

inline int quantized_group(double value, const Json& numeric) {
    const double low = numeric.at("min_value").get<double>();
    const double high = numeric.at("max_value").get<double>();
    const int bins = numeric.at("bins").get<int>();
    if (!std::isfinite(low) || !std::isfinite(high) || high < low || bins < 1 || bins > 255)
        throw std::runtime_error("Invalid numeric quantization metadata");
    if (low == high) return 0;
    const double scaled = (value - low) / (high - low) * bins;
    return static_cast<int>(std::max(0.0, std::min(static_cast<double>(bins - 1), scaled)));
}

inline RawOverlay load_leaf(const Json& c, const Json& leaf, std::size_t nodes) {
    const auto& paths = c.at("overlays").at(leaf.at("overlay").get<std::string>());
    auto overlay = read_overlay(paths.at("fid").get<std::string>(), paths.at("tb").get<std::string>(), nodes);
    overlay.select(leaf.at("groups").get<std::vector<int>>());
    if (!leaf.contains("range")) return overlay;

    overlay.predicate = RawOverlay::Predicate::numeric_range;
    overlay.range_low = leaf.at("range")[0].get<std::uint32_t>();
    overlay.range_high = leaf.at("range")[1].get<std::uint32_t>();
    const auto& numeric = paths.at("numeric");
    const auto first = quantized_group(overlay.range_low, numeric);
    const auto last = quantized_group(overlay.range_high, numeric);
    for (int group = 0; group < 256; ++group) {
        if (overlay.selected[group] != (group >= first && group <= last))
            throw std::runtime_error("Range traversal groups disagree with numeric quantization");
    }
    const auto path = numeric.at("payload").get<std::string>();
    const auto field = numeric.at("field").get<std::string>();
    auto input = open_input(path);
    std::string line;
    overlay.numeric_values.reserve(nodes);
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        const auto id = overlay.numeric_values.size();
        if (id >= nodes) throw std::runtime_error("Too many payload rows: " + path);
        const auto row = Json::parse(line);
        std::uint32_t value = std::numeric_limits<std::uint32_t>::max();
        int group = 255;
        if (row.contains(field) && !row.at(field).is_null()) {
            if (!row.at(field).is_number()) throw std::runtime_error("Non-numeric payload field: " + field);
            const double number = row.at(field).get<double>();
            if (!std::isfinite(number) || number < 0 || number >= value || std::floor(number) != number)
                throw std::runtime_error("Numeric payload is not a supported uint32 value: " + field);
            value = static_cast<std::uint32_t>(number);
            group = quantized_group(number, numeric);
        }
        // Verify row ordering and the paired FID/manifest before benchmarking.
        if (overlay.fid[id] != group)
            throw std::runtime_error("Payload/FID quantization mismatch at internal ID " + std::to_string(id));
        overlay.numeric_values.push_back(value);
    }
    if (overlay.numeric_values.size() != nodes) throw std::runtime_error("Payload row count differs from graph: " + path);
    return overlay;
}

inline RawOverlay load_condition(const Json& c, const Json& condition, std::size_t nodes) {
    RawOverlay overlay;
    if (condition.contains("predicates")) {
        overlay.predicate = condition.at("op") == "and" ? RawOverlay::Predicate::conjunction : RawOverlay::Predicate::disjunction;
        for (const auto& leaf : condition.at("predicates")) overlay.leaves.push_back(load_leaf(c, leaf, nodes));
    } else {
        overlay = load_leaf(c, condition, nodes);
    }
    overlay.stop_on_ef_count = c.at("search_stop_mode") == "result_count";
    overlay.allow_ef_below_k = c.at("allow_ef_below_k").get<bool>();
    overlay.tb_only_traversal = c.at("tb_only_traversal").get<bool>();
    return overlay;
}

}  // namespace overlay_only
