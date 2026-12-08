#ifndef FILTER_SEARCH_EXAMPLES_ENERGY_UTILS_H_
#define FILTER_SEARCH_EXAMPLES_ENERGY_UTILS_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace filter_search_energy {

struct PackageEnergyZone {
    std::filesystem::path zone_path;
    std::filesystem::path energy_uj_path;
    std::filesystem::path max_energy_range_uj_path;
    std::string name;
};

struct PackageEnergyValue {
    uint64_t energy_uj = 0;
    uint64_t max_energy_range_uj = 0;
};

struct PackageEnergySnapshot {
    std::vector<PackageEnergyValue> values;
};

namespace detail {

inline bool starts_with(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() &&
        std::equal(prefix.begin(), prefix.end(), value.begin());
}

inline std::string trim_copy(std::string value) {
    auto is_space = [](unsigned char ch) {
        return ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t' || ch == '\f' || ch == '\v';
    };

    while (!value.empty() && is_space(static_cast<unsigned char>(value.front()))) {
        value.erase(value.begin());
    }
    while (!value.empty() && is_space(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
    }
    return value;
}

inline bool read_text_file(
    const std::filesystem::path& path,
    std::string* out,
    std::string* error) {
    std::ifstream in(path);
    if (!in.is_open()) {
        if (error != nullptr) {
            *error = "failed to open " + path.string();
        }
        return false;
    }

    std::string value;
    std::getline(in, value, '\0');
    if (!in.good() && !in.eof()) {
        if (error != nullptr) {
            *error = "failed to read " + path.string();
        }
        return false;
    }

    if (out != nullptr) {
        *out = trim_copy(value);
    }
    return true;
}

inline bool read_u64_file(
    const std::filesystem::path& path,
    uint64_t* out,
    std::string* error) {
    std::ifstream in(path);
    if (!in.is_open()) {
        if (error != nullptr) {
            *error = "failed to open " + path.string();
        }
        return false;
    }

    unsigned long long value = 0;
    in >> value;
    if (!in) {
        if (error != nullptr) {
            *error = "failed to parse integer from " + path.string();
        }
        return false;
    }

    if (out != nullptr) {
        *out = static_cast<uint64_t>(value);
    }
    return true;
}

}  // namespace detail

class PackageEnergyMeter {
public:
    static PackageEnergyMeter CreateForPackages() {
        PackageEnergyMeter meter;
        meter.discover();
        return meter;
    }

    bool available() const {
        return !zones_.empty();
    }

    const std::string& status() const {
        return status_;
    }

    bool try_read(
        PackageEnergySnapshot* snapshot,
        std::string* error = nullptr) const {
        if (snapshot == nullptr) {
            if (error != nullptr) {
                *error = "PackageEnergySnapshot pointer is null";
            }
            return false;
        }

        snapshot->values.clear();
        if (!available()) {
            if (error != nullptr) {
                *error = status_;
            }
            return false;
        }

        snapshot->values.reserve(zones_.size());
        for (const PackageEnergyZone& zone : zones_) {
            PackageEnergyValue value;
            if (!detail::read_u64_file(zone.energy_uj_path, &value.energy_uj, error)) {
                snapshot->values.clear();
                return false;
            }
            if (!detail::read_u64_file(
                    zone.max_energy_range_uj_path,
                    &value.max_energy_range_uj,
                    error)) {
                snapshot->values.clear();
                return false;
            }
            snapshot->values.push_back(value);
        }
        return true;
    }

    static double delta_joules(
        const PackageEnergySnapshot& before,
        const PackageEnergySnapshot& after) {
        const size_t count = std::min(before.values.size(), after.values.size());
        uint64_t total_uj = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t b = before.values[i].energy_uj;
            const uint64_t a = after.values[i].energy_uj;
            const uint64_t max_range = before.values[i].max_energy_range_uj;

            if (a >= b) {
                total_uj += (a - b);
            } else {
                total_uj += (max_range - b) + a;
            }
        }
        return static_cast<double>(total_uj) / 1'000'000.0;
    }

private:
    void discover() {
        static const std::array<std::filesystem::path, 2> kBases = {
            std::filesystem::path("/sys/class/powercap"),
            std::filesystem::path("/sys/devices/virtual/powercap"),
        };

        std::unordered_set<std::string> seen;
        std::error_code ec;
        for (const std::filesystem::path& base : kBases) {
            ec.clear();
            if (!std::filesystem::exists(base, ec) || ec) {
                continue;
            }

            std::filesystem::recursive_directory_iterator it(base, ec);
            const std::filesystem::recursive_directory_iterator end;
            while (!ec && it != end) {
                const std::filesystem::path path = it->path();
                if (path.filename() == "energy_uj") {
                    const std::filesystem::path zone = path.parent_path();
                    const std::filesystem::path name_path = zone / "name";
                    const std::filesystem::path max_path = zone / "max_energy_range_uj";

                    std::string name;
                    std::string read_error;
                    if (!std::filesystem::exists(name_path) ||
                        !std::filesystem::exists(max_path) ||
                        !detail::read_text_file(name_path, &name, &read_error) ||
                        !detail::starts_with(name, "package-")) {
                        it.increment(ec);
                        continue;
                    }

                    std::string key = zone.string();
                    std::error_code canonical_ec;
                    const std::filesystem::path canonical_zone =
                        std::filesystem::weakly_canonical(zone, canonical_ec);
                    if (!canonical_ec) {
                        key = canonical_zone.string();
                    }

                    if (seen.insert(key).second) {
                        PackageEnergyZone rapl_zone;
                        rapl_zone.zone_path = zone;
                        rapl_zone.energy_uj_path = path;
                        rapl_zone.max_energy_range_uj_path = max_path;
                        rapl_zone.name = name;
                        zones_.push_back(std::move(rapl_zone));
                    }
                }
                it.increment(ec);
            }
        }

        std::sort(
            zones_.begin(),
            zones_.end(),
            [](const PackageEnergyZone& lhs, const PackageEnergyZone& rhs) {
                if (lhs.name != rhs.name) {
                    return lhs.name < rhs.name;
                }
                return lhs.zone_path.string() < rhs.zone_path.string();
            });

        if (zones_.empty()) {
            status_ = "unavailable: no package RAPL zones found";
        } else {
            status_ = "available";
        }
    }

    std::vector<PackageEnergyZone> zones_;
    std::string status_ = "unavailable: energy meter not initialized";
};

}  // namespace filter_search_energy

#endif  // FILTER_SEARCH_EXAMPLES_ENERGY_UTILS_H_
