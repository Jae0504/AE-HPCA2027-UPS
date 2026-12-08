#pragma once
// Audit builds intercept the real QPL calls. Production builds omit all audit
// state and hooks; the expansion wait itself is identical in both builds.
#ifdef UPS_SYNC_AUDIT
#include <qpl/qpl.h>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
namespace ups_audit {
inline int phase = 0;
inline uint64_t expansions = 0, submits = 0, waits = 0;
inline std::unordered_set<qpl_job*> pending;
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline void reset() {
    require(phase == 0 && pending.empty(), "Audit reset with pending FID");
    expansions = submits = waits = 0;
}
inline void begin_expansion() {
    require(phase == 0 && pending.empty(), "FID carried between expansions");
    phase = 1; ++expansions;
}
inline void begin_distance() {
    require(phase == 1, "Unexpected distance stage"); phase = 2;
}
inline void begin_wait() {
    require(phase == 2, "Wait preceded distance stage"); phase = 3;
}
inline void end_expansion() {
    require(phase == 3 && pending.empty(), "Unwaited FID at expansion end");
    phase = 0;
}
inline qpl_status submit(qpl_job* j) {
    const bool fid = (j->op == qpl_op_scan_eq || j->op == qpl_op_scan_range);
    if (fid) require(phase == 1, "FID submitted outside expansion submit stage");
    auto status = ::qpl_submit_job(j);
    if (fid && status == QPL_STS_OK) {
        require(pending.insert(j).second, "FID job reused before wait"); ++submits;
    }
    return status;
}
inline qpl_status wait(qpl_job* j) {
    const bool fid = (j->op == qpl_op_scan_eq || j->op == qpl_op_scan_range);
    if (fid) require(phase == 3 && pending.count(j), "FID wait not after distance");
    auto status = ::qpl_wait_job(j);
    if (fid && status == QPL_STS_OK) { pending.erase(j); ++waits; }
    return status;
}
inline qpl_status check(qpl_job* j) {
    require(!pending.count(j), "FID polled instead of expansion qpl_wait_job");
    return ::qpl_check_job(j);
}
}
#define qpl_submit_job ups_audit::submit
#define qpl_wait_job ups_audit::wait
#define qpl_check_job ups_audit::check
#define UPS_AUDIT(...) do { __VA_ARGS__; } while (false)
#else
#define UPS_AUDIT(...) do {} while (false)
#endif
