#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace overlay_only {

// Original on-disk formats: uint64 node_count followed by N uint8 FIDs,
// or N rows of 32 bytes (256 traversal bits). Both use HNSW internal IDs.
// No compression, transposition, or per-query decompression is performed.
struct RawOverlay {
    enum class Predicate { categorical, numeric_range, conjunction, disjunction };
    std::vector<std::uint8_t> fid;
    std::vector<std::array<std::uint8_t, 32>> tb;
    std::array<bool, 256> selected{};
    std::vector<std::pair<std::uint8_t, std::uint8_t>> byte_masks;
    bool stop_on_ef_count = false;
    bool allow_ef_below_k = false;
    bool tb_only_traversal = false;
    Predicate predicate = Predicate::categorical;
    std::vector<RawOverlay> leaves;
    // Numeric range results use original uint32 values, not quantized FIDs.
    std::vector<std::uint32_t> numeric_values;
    std::uint32_t range_low = 0, range_high = 0;

    void select(const std::vector<int>& groups) {
        if (groups.empty()) throw std::runtime_error("A condition must select at least one FID");
        selected.fill(false);
        std::array<std::uint8_t, 32> masks{};
        for (int g : groups) {
            if (g < 0 || g > 255) throw std::runtime_error("FID must be in [0, 255]");
            selected[g] = true;
            masks[g / 8] |= static_cast<std::uint8_t>(1u << (g % 8));
        }
        byte_masks.clear();
        for (std::size_t b = 0; b < masks.size(); ++b) {
            if (masks[b]) byte_masks.emplace_back(b, masks[b]);
        }
    }

    bool matches(std::size_t internal_id) const {
        if (predicate == Predicate::numeric_range) {
            const auto value = numeric_values[internal_id];
            return value >= range_low && value <= range_high;
        }
        if (predicate == Predicate::conjunction) {
            for (const auto& leaf : leaves) if (!leaf.matches(internal_id)) return false;
            return true;
        }
        if (predicate == Predicate::disjunction) {
            for (const auto& leaf : leaves) if (leaf.matches(internal_id)) return true;
            return false;
        }
        return selected[fid[internal_id]];
    }

    bool tb_matches(std::size_t internal_id) const {
        // COMPASS combines traversal permissions with OR even for AND results.
        for (const auto& leaf : leaves) if (leaf.tb_matches(internal_id)) return true;
        for (const auto& mask : byte_masks) {
            if (tb[internal_id][mask.first] & mask.second) return true;
        }
        return false;
    }

    bool can_traverse(std::size_t internal_id) const {
        if (!tb_only_traversal && matches(internal_id)) return true;
        return tb_matches(internal_id);
    }

    std::size_t bytes() const {
        std::size_t total = fid.size() + tb.size() * 32 + numeric_values.size() * sizeof(std::uint32_t);
        for (const auto& leaf : leaves) total += leaf.bytes();
        return total;
    }
};

}  // namespace overlay_only
