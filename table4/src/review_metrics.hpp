#pragma once
#include <functional>

// All timestamps are host observations on one steady-clock time base.
// Accepted -> done includes WQ residence, hardware work and observation delay.
namespace review_metrics {
inline uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
struct Job {
    int query = -1, predicate = -1;
    uint32_t operation = 0;
    uint64_t requested = 0, accepted = 0, done = 0;
    uint64_t busy_retry_ns = 0, retries = 0;
    uint64_t compressed_bytes = 0, output_capacity = 0, output_bytes = 0;
};
struct Worker {
    int query = -1, predicate = -1;
    uint64_t shared_wait_ns = 0, shared_waits = 0, ready_hits = 0, owners = 0;
    uint64_t first_query_ns = 0, last_query_ns = 0;
    std::vector<Job> jobs;
    Worker() { jobs.reserve(256); }
};
inline thread_local Worker* active = nullptr;

template<class Prepare>
inline void execute(qpl_job* job, Prepare&& prepare, uint64_t& retries) {
    Job event;
    if (active) { event.query = active->query; event.predicate = active->predicate; }
    event.requested = now_ns();
    const uint64_t deadline = event.requested + 10000000000ULL;
    qpl_status status;
    do {
        prepare(job);
        event.operation = job->op;
        event.compressed_bytes = job->available_in;
        event.output_capacity = job->available_out;
        uint64_t attempt = now_ns();
        status = qpl_submit_job(job);
        if (status == QPL_STS_QUEUES_ARE_BUSY_ERR) {
            ++retries; ++event.retries;
            std::this_thread::yield();
            event.busy_retry_ns += now_ns() - attempt;
        }
    } while (status == QPL_STS_QUEUES_ARE_BUSY_ERR && now_ns() < deadline);
    if (status != QPL_STS_OK)
        throw std::runtime_error("Hardware submit failed: " + std::to_string(status));
    event.accepted = now_ns();
    status = qpl_wait_job(job);
    event.done = now_ns();
    if (status != QPL_STS_OK)
        throw std::runtime_error("Hardware completion failed: status=" + std::to_string(status) +
                                 " op=" + std::to_string(event.operation) +
                                 " input_bytes=" + std::to_string(event.compressed_bytes) +
                                 " output_capacity=" + std::to_string(event.output_capacity));
    event.output_bytes = job->total_out;
    if (active) {
        if (active->jobs.size() == active->jobs.capacity())
            throw std::runtime_error("Preallocated job trace capacity exceeded");
        active->jobs.push_back(event);
    }
}

inline void wait_ready(std::atomic<uint8_t>& state) {
    uint8_t s = state.load(std::memory_order_acquire);
    if (s == 2) return;
    const uint64_t begin = now_ns();
    while ((s = state.load(std::memory_order_acquire)) == 1) {
        // Same blocking ownership protocol as the original cooperative cache.
    }
    if (active) { active->shared_wait_ns += now_ns() - begin; ++active->shared_waits; }
    if (s != 2) throw std::runtime_error("Shared IAA block owner failed");
}

struct Activity {
    uint64_t window_ns = 0, pending_union_ns = 0, pending_sum_ns = 0;
    uint64_t max_pending = 0, busy_retry_ns = 0, submit_ns = 0;
    uint64_t input_bytes = 0, output_bytes = 0, jobs = 0;
};
inline Activity activity(const std::vector<Worker>& workers) {
    Activity out;
    uint64_t begin = UINT64_MAX, end = 0;
    std::vector<std::pair<uint64_t, int>> endpoints;
    for (const auto& worker : workers) {
        begin = std::min(begin, worker.first_query_ns);
        end = std::max(end, worker.last_query_ns);
        for (const auto& job : worker.jobs) {
            endpoints.emplace_back(job.accepted, 1); endpoints.emplace_back(job.done, -1);
            out.pending_sum_ns += job.done - job.accepted;
            out.busy_retry_ns += job.busy_retry_ns;
            out.submit_ns += job.accepted - job.requested;
            out.input_bytes += job.compressed_bytes; out.output_bytes += job.output_bytes; ++out.jobs;
        }
    }
    if (end < begin) throw std::runtime_error("Invalid active search window");
    out.window_ns = end - begin;
    std::sort(endpoints.begin(), endpoints.end());
    uint64_t previous = begin;
    int pending = 0;
    for (auto [point, delta] : endpoints) {
        if (point < begin || point > end) throw std::runtime_error("IAA event outside search window");
        if (pending) out.pending_union_ns += point - previous;
        pending += delta;
        if (pending < 0) throw std::runtime_error("Invalid IAA event ordering");
        out.max_pending = std::max(out.max_pending, static_cast<uint64_t>(pending)); previous = point;
    }
    if (pending || out.pending_union_ns > out.window_ns) throw std::runtime_error("Unbalanced IAA trace");
    return out;
}
}
