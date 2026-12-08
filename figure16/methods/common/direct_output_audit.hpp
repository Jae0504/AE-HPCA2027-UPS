#pragma once

// Enabled only in validation builds. Production query timing has no audit work.
#ifdef UPS_DIRECT_OUTPUT_AUDIT
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>

namespace ups_direct_output {
struct Binding { uintptr_t begin; size_t capacity; };
struct Audit {
    std::unordered_map<qpl_job*, Binding> live;
    uint64_t fid = 0, tb = 0, completed = 0, bytes = 0;
    ~Audit() {
        std::fprintf(stderr,
            "UPS_DIRECT_OUTPUT_AUDIT {\"fid_jobs\":%llu,\"tb_jobs\":%llu,"
            "\"completed\":%llu,\"output_bytes\":%llu,\"pending\":%zu}\n",
            (unsigned long long)fid, (unsigned long long)tb,
            (unsigned long long)completed, (unsigned long long)bytes, live.size());
    }
};
inline Audit& audit() { static Audit value; return value; }
inline void bind(qpl_job* job, uint8_t* destination, size_t capacity,
                 const uint8_t* scratch, bool fid) {
    auto& a = audit();
    if (!destination || !capacity || destination == scratch || a.live.count(job))
        throw std::runtime_error("Invalid/reused direct IAA output binding");
    const uintptr_t begin = reinterpret_cast<uintptr_t>(destination);
    for (const auto& item : a.live) {
        const auto& b = item.second;
        if (begin < b.begin + b.capacity && b.begin < begin + capacity)
            throw std::runtime_error("Concurrent IAA output buffers overlap");
    }
    a.live.emplace(job, Binding{begin, capacity});
    if (fid) ++a.fid; else ++a.tb;
}
inline void complete(qpl_job* job) {
    auto& a = audit();
    auto it = a.live.find(job);
    if (it == a.live.end() || job->total_out > it->second.capacity)
        throw std::runtime_error("Invalid direct IAA output completion");
    ++a.completed;
    a.bytes += job->total_out;
    a.live.erase(it);
}
}
#define UPS_DIRECT_BIND(job, destination, capacity, scratch, fid) \
    ::ups_direct_output::bind(job, destination, capacity, scratch, fid)
#define UPS_DIRECT_COMPLETE(job) ::ups_direct_output::complete(job)
#else
#define UPS_DIRECT_BIND(...) ((void)0)
#define UPS_DIRECT_COMPLETE(...) ((void)0)
#endif
