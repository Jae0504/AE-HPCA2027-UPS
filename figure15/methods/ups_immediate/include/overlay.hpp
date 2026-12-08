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
    std::vector<std::uint8_t> fid;
    std::vector<std::array<std::uint8_t, 32>> tb;
    std::array<bool, 256> selected{};
    std::vector<std::pair<std::uint8_t, std::uint8_t>> byte_masks;
    bool stop_on_ef_count = false;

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
        return selected[fid[internal_id]];
    }

    bool can_traverse(std::size_t internal_id) const {
        if (matches(internal_id)) return true;
        for (const auto& mask : byte_masks) {
            if (tb[internal_id][mask.first] & mask.second) return true;
        }
        return false;
    }
};

}  // namespace overlay_only
