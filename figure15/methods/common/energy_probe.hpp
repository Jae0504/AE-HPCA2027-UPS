#pragma once
// CPU package energy of each timed search call (Table 5).
//
// Compiled in only with -DENERGY_PROBE (table5/ builds); otherwise both macros are no-ops and
// the Figure 15 binaries are unchanged. ENERGY_PROBE_BEGIN() goes right before the harness's
// search-start timestamp and ENERGY_PROBE_END() right after its search-end timestamp, so the
// window is the native search call only: cache reset, the final async drain, GT/recall and output
// stay outside.
//
// Each BEGIN/END pair appends one line "<energy_uj> <window_ns>" to the file named by
// $ENERGY_PROBE_OUT. Energy is the sum over all RAPL package domains
// (/sys/class/powercap/intel-rapl:*/energy_uj with name package-N), with counter wrap handled by
// max_energy_range_uj; DRAM is not added and idle power is not subtracted. energy_uj is root-only
// by default: table5/run_all.sh makes it readable for the run and restores it on exit.
#ifdef ENERGY_PROBE
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace energy_probe {

class Probe {
public:
    static Probe& get() {
        static Probe probe;
        return probe;
    }
    void begin() {
        if (active_) fail("nested BEGIN");
        active_ = true;
        start_ns_ = now_ns();
        read(&before_);
    }
    void end() {
        read(&after_);
        const uint64_t ns = now_ns() - start_ns_;
        if (!active_) fail("END without BEGIN");
        active_ = false;
        uint64_t uj = 0;
        for (size_t i = 0; i < domains_.size(); ++i) {
            const uint64_t b = before_[i], a = after_[i];
            uj += a >= b ? a - b : a + domains_[i].range_uj - b;  // one counter wrap
        }
        std::fprintf(out_, "%llu %llu\n", static_cast<unsigned long long>(uj),
                     static_cast<unsigned long long>(ns));
        std::fflush(out_);
    }
    ~Probe() {
        for (const auto& d : domains_) ::close(d.fd);
        if (out_) std::fclose(out_);
    }

private:
    struct Domain { int fd; uint64_t range_uj; };
    std::vector<Domain> domains_;
    std::vector<uint64_t> before_, after_;
    std::FILE* out_ = nullptr;
    uint64_t start_ns_ = 0;
    bool active_ = false;

    [[noreturn]] static void fail(const std::string& message) {
        std::fprintf(stderr, "energy_probe: %s\n", message.c_str());
        std::exit(3);
    }
    static uint64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static std::string first_line(const std::filesystem::path& p) {
        std::ifstream in(p);
        std::string s;
        std::getline(in, s);
        return s;
    }
    Probe() {
        const char* path = std::getenv("ENERGY_PROBE_OUT");
        if (!path || !*path) fail("ENERGY_PROBE_OUT is not set");
        for (const auto& item : std::filesystem::directory_iterator("/sys/class/powercap")) {
            const auto name = first_line(item.path() / "name");
            if (name.rfind("package-", 0) != 0) continue;
            const auto energy = (item.path() / "energy_uj").string();
            const int fd = ::open(energy.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) fail("cannot open " + energy + ": " + std::strerror(errno) +
                             " (table5/run_all.sh makes it readable)");
            domains_.push_back({fd, std::stoull(first_line(item.path() / "max_energy_range_uj"))});
        }
        if (domains_.empty()) fail("no RAPL package domain under /sys/class/powercap");
        before_.resize(domains_.size());
        after_.resize(domains_.size());
        out_ = std::fopen(path, "a");
        if (!out_) fail(std::string("cannot open ") + path);
    }
    void read(std::vector<uint64_t>* values) {
        char buf[32];
        for (size_t i = 0; i < domains_.size(); ++i) {
            const ssize_t n = ::pread(domains_[i].fd, buf, sizeof(buf) - 1, 0);
            if (n <= 0) fail("RAPL read failed");
            buf[n] = '\0';
            (*values)[i] = std::strtoull(buf, nullptr, 10);
        }
    }
};

}  // namespace energy_probe

#define ENERGY_PROBE_BEGIN() ::energy_probe::Probe::get().begin()
#define ENERGY_PROBE_END() ::energy_probe::Probe::get().end()
#else
#define ENERGY_PROBE_BEGIN() ((void)0)
#define ENERGY_PROBE_END() ((void)0)
#endif
