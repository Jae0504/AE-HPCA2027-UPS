#pragma once
// Exclusive host wall-time accounting for the unchanged asynchronous search.
// IAA completion wait is a host-observed latency proxy, not device service time.
#include <qpl/qpl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace decomposition {
using Clock = std::chrono::steady_clock;
enum class Category : size_t { Graph, IaaWait, Issue, Sync, Other, Count };
enum class Reason : size_t { Immediate, Deferred, Submission, SafetyDrain, Count };
enum class Operation : size_t { Submit, Poll, Wait, Count };
constexpr const char* reason_names[] = {"immediate", "deferred_fid", "submission_backpressure", "safety_drain"};
constexpr const char* operation_names[] = {"submit", "poll", "wait"};
constexpr size_t kCategories = static_cast<size_t>(Category::Count);
constexpr uint32_t kNoJob = std::numeric_limits<uint32_t>::max();
struct Collector;
inline thread_local Collector *active = nullptr;

struct JobEvent {
    uint32_t slot = 0;
    uint32_t operation = 0;
    uint32_t flags = 0;
    uint32_t input_bytes = 0;
    uint32_t output_capacity = 0;
    uint32_t output_bytes = 0;
    uint64_t submit_begin_ns = 0;
    uint64_t accepted_ns = 0;
    uint64_t observed_done_ns = 0;
    uint64_t last_not_ready_ns = 0;
    bool done = false;
    const char *kind = "unknown";
    const char *observed_via = "";
    const char *observed_reason = "";
};

struct Collector {
    std::ofstream queries, jobs_csv, calls_csv;
    std::array<uint64_t, kCategories> ns{}, pending_ns{};
    std::vector<uint32_t> slot_job;
    std::vector<JobEvent> jobs;
    Clock::time_point origin{}, last{};
    Category current = Category::Other;
    const char *job_kind = "unknown";
    size_t qid = 0, pending = 0, maximum_pending = 0;
    uint64_t total_ns = 0, category_transitions = 0, qpl_wait_calls = 0, qpl_poll_calls = 0;
    uint64_t queue_wait_calls = 0;
    unsigned queue_depth = 0;
    unsigned deferred_depth = 0, submission_depth = 0;
    bool safety_draining = false;
    uint64_t safety_drain_ns = 0, safety_drain_start_ns = 0, safety_pending_at_start = 0;
    struct Calls { uint64_t count = 0, ns = 0, ready = 0, not_ready = 0; };
    std::array<std::array<Calls, 3>, 4> calls{};
    bool enabled = false, timed = false;

    explicit Collector(const std::string &prefix, size_t slot_count = 128, size_t job_capacity = 8192) {
        if (prefix.empty()) return;
        queries.open(prefix + ".queries.csv"); jobs_csv.open(prefix + ".jobs.csv");
        calls_csv.open(prefix + ".calls.csv");
        if (!queries || !jobs_csv || !calls_csv) throw std::runtime_error("Cannot open decomposition output");
        queries << "query_id,total_search_ns,graph_ns,iaa_completion_wait_ns,job_issue_wq_ns,sync_cpu_ns,other_ns,"
                   "pending_during_graph_ns,pending_during_iaa_wait_ns,pending_during_issue_ns,"
                   "pending_during_sync_ns,pending_during_other_ns,jobs_submitted,max_pending,"
                   "qpl_wait_calls,qpl_poll_calls,queue_wait_calls,category_transitions,tail_observation_ns,"
                   "safety_drain_ns,safety_pending_at_start\n";
        jobs_csv << "query_id,job_id,slot,kind,operation,flags,input_bytes,output_capacity,output_bytes,"
                    "submit_begin_ns,accepted_ns,observed_done_ns,last_not_ready_ns,observed_via,"
                    "accepted_to_observed_ns,completion_after_search,observed_reason\n";
        calls_csv << "query_id,reason,operation,calls,api_ns,ready,not_ready,timed_bucket\n";
        // Reserve outside the measured query. Failing on overflow avoids timed reallocation.
        jobs.reserve(job_capacity); slot_job.assign(slot_count, kNoJob); enabled = true;
    }

    uint64_t relative(Clock::time_point point) const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(point - origin).count());
    }

    void charge(Clock::time_point point) {
        if (!timed) return;
        if (point < last) throw std::runtime_error("Non-monotonic decomposition clock");
        const uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(point - last).count();
        const size_t category = static_cast<size_t>(current);
        ns[category] += elapsed;
        if (pending) pending_ns[category] += elapsed;
        last = point;
    }

    void begin(size_t query, Clock::time_point start) {
        if (!enabled) return;
        if (pending || active) throw std::runtime_error("Previous query was not drained");
        qid = query; origin = last = start; current = Category::Other;
        ns.fill(0); pending_ns.fill(0); std::fill(slot_job.begin(), slot_job.end(), kNoJob); jobs.clear();
        maximum_pending = 0; total_ns = category_transitions = 0;
        qpl_wait_calls = qpl_poll_calls = queue_wait_calls = 0;
        queue_depth = deferred_depth = submission_depth = 0;
        safety_draining = false; safety_drain_ns = safety_drain_start_ns = safety_pending_at_start = 0;
        calls = {}; job_kind = "unknown"; timed = true; active = this;
    }

    void finish(Clock::time_point end) {
        if (!enabled) return;
        if (current != Category::Other || queue_depth || deferred_depth || submission_depth)
            throw std::runtime_error("Unbalanced decomposition scopes");
        charge(end); total_ns = relative(end); timed = false;
        if (std::accumulate(ns.begin(), ns.end(), uint64_t(0)) != total_ns)
            throw std::runtime_error("Exclusive category times do not sum to query time");
        // Keep the recorder active through the ORIGINAL, untimed final ring drain.
        // Those completions are diagnostic only and cannot enter the stacked bar.
    }

    Reason reason() const {
        if (safety_draining || !timed) return Reason::SafetyDrain;
        if (queue_depth || submission_depth) return Reason::Submission;
        if (deferred_depth) return Reason::Deferred;
        return Reason::Immediate;
    }
    static Category category(Reason why) {
        if (why == Reason::Submission) return Category::Issue;
        if (why == Reason::Deferred) return Category::Sync;
        if (why == Reason::SafetyDrain) return Category::Other;
        return Category::IaaWait;
    }
    void called(Reason why, Operation op, Clock::time_point before, Clock::time_point after, qpl_status status) {
        auto& c = calls[static_cast<size_t>(why)][static_cast<size_t>(op)];
        ++c.count; c.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(after-before).count();
        c.ready += status == QPL_STS_OK; c.not_ready += status == QPL_STS_BEING_PROCESSED;
    }
    void begin_safety_drain(Clock::time_point point) {
        if (!enabled) return;
        if (timed || safety_draining) throw std::runtime_error("Invalid safety drain boundary");
        safety_draining = true; safety_drain_start_ns = relative(point); safety_pending_at_start = pending;
    }
    void end_safety_drain(Clock::time_point point) {
        if (!enabled) return;
        if (!safety_draining || pending) throw std::runtime_error("Incomplete safety drain");
        safety_drain_ns = relative(point)-safety_drain_start_ns; safety_draining = false;
    }

    void submitted(size_t slot, qpl_job *job, Clock::time_point before, Clock::time_point accepted) {
        if (slot >= slot_job.size() || slot_job[slot] != kNoJob || jobs.size() == jobs.capacity())
            throw std::runtime_error("Invalid/reused trace slot or trace capacity exceeded");
        charge(accepted);
        JobEvent event;
        event.slot = slot; event.operation = job->op; event.flags = job->flags;
        event.input_bytes = job->available_in; event.output_capacity = job->available_out;
        event.submit_begin_ns = relative(before); event.accepted_ns = relative(accepted);
        event.kind = job_kind;
        slot_job[slot] = jobs.size(); jobs.push_back(event);
        ++pending; maximum_pending = std::max(maximum_pending, pending);
    }

    void observed(size_t slot, qpl_job *job, qpl_status status, Clock::time_point point, const char *via) {
        if (slot >= slot_job.size()) throw std::runtime_error("Invalid trace slot");
        const uint32_t which = slot_job[slot];
        if (which == kNoJob) return;
        JobEvent &event = jobs[which];
        if (status == QPL_STS_OK) {
            charge(point);
            event.observed_done_ns = relative(point); event.observed_via = via;
            event.observed_reason = reason_names[static_cast<size_t>(reason())];
            event.output_bytes = job->total_out; event.done = true;
            slot_job[slot] = kNoJob;
            if (!pending) throw std::runtime_error("Invalid pending job counter");
            --pending;
        } else if (status == QPL_STS_BEING_PROCESSED) {
            event.last_not_ready_ns = relative(point);
        }
    }

    void write_query() {
        if (!enabled) return;
        if (timed || pending) throw std::runtime_error("Incomplete query decomposition");
        uint64_t latest = total_ns;
        for (const JobEvent &job : jobs) {
            if (!job.done || job.observed_done_ns < job.accepted_ns)
                throw std::runtime_error("Incomplete job observation");
            latest = std::max(latest, job.observed_done_ns);
        }
        active = nullptr;
        queries << qid << ',' << total_ns;
        for (const auto value : ns) queries << ',' << value;
        for (const auto value : pending_ns) queries << ',' << value;
        queries << ',' << jobs.size() << ',' << maximum_pending << ',' << qpl_wait_calls << ',' << qpl_poll_calls
                << ',' << queue_wait_calls << ',' << category_transitions << ',' << latest - total_ns
                << ',' << safety_drain_ns << ',' << safety_pending_at_start << '\n';
        for (size_t i = 0; i < jobs.size(); ++i) {
            const auto &j = jobs[i];
            jobs_csv << qid << ',' << i << ',' << j.slot << ',' << j.kind << ',' << j.operation << ',' << j.flags
                     << ',' << j.input_bytes << ',' << j.output_capacity << ',' << j.output_bytes
                     << ',' << j.submit_begin_ns << ',' << j.accepted_ns << ',' << j.observed_done_ns
                     << ',' << j.last_not_ready_ns << ',' << j.observed_via
                     << ',' << j.observed_done_ns - j.accepted_ns << ',' << (j.observed_done_ns > total_ns)
                     << ',' << j.observed_reason << '\n';
        }
        for (size_t r=0;r<4;++r) for (size_t op=0;op<3;++op) {
            const auto& c=calls[r][op];
            const char* bucket = r==3 ? "excluded" : (op==0 || r==2 ? "c" : (r==1 ? "d" : "b"));
            calls_csv << qid << ',' << reason_names[r] << ',' << operation_names[op] << ',' << c.count
                      << ',' << c.ns << ',' << c.ready << ',' << c.not_ready << ',' << bucket << '\n';
        }
        if (!queries || !jobs_csv || !calls_csv) throw std::runtime_error("Decomposition output write failed");
    }
};

class Scope {
    Collector *collector_ = nullptr;
    Category previous_ = Category::Other;
public:
    explicit Scope(Category category) {
        if (!active || !active->timed || active->current == category) return;
        collector_ = active; previous_ = collector_->current;
        collector_->charge(Clock::now()); collector_->current = category;
        ++collector_->category_transitions;
    }
    ~Scope() {
        if (!collector_) return;
        collector_->charge(Clock::now()); collector_->current = previous_;
        ++collector_->category_transitions;
    }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
};

class JobKind {
    Collector *collector_ = nullptr;
    const char *previous_ = "unknown";
public:
    explicit JobKind(const char *kind) {
        collector_ = active;
        if (collector_) { previous_ = collector_->job_kind; collector_->job_kind = kind; }
    }
    ~JobKind() { if (collector_) collector_->job_kind = previous_; }
};

// Reason contexts do not introduce waits or change traversal. Submission has
// priority when an existing deferred gate must make room for a new descriptor.
class Deferred {
    Collector* c_ = active;
public:
    Deferred() { if(c_) ++c_->deferred_depth; }
    ~Deferred() { if(c_) --c_->deferred_depth; }
};
class Submission {
    Collector* c_ = active;
public:
    Submission() { if(c_) ++c_->submission_depth; }
    ~Submission() { if(c_) --c_->submission_depth; }
};
class WaitScope {
    Scope scope_;
public:
    WaitScope() : scope_(active ? Collector::category(active->reason()) : Category::Other) {}
};

class QueueBackpressure {
    Collector *collector_ = nullptr;
public:
    QueueBackpressure() {
        collector_ = active;
        if (collector_) { ++collector_->queue_depth; ++collector_->queue_wait_calls; }
    }
    ~QueueBackpressure() { if (collector_) --collector_->queue_depth; }
};

inline qpl_status submit(qpl_job *job, size_t slot) {
    if (!active) return qpl_submit_job(job);
    Scope scope(Category::Issue);
    const auto before = Clock::now();
    const qpl_status status = qpl_submit_job(job);
    const auto accepted = Clock::now();
    active->called(Reason::Submission, Operation::Submit, before, accepted, status);
    if (status == QPL_STS_OK) active->submitted(slot, job, before, accepted);
    return status;
}

inline qpl_status poll(qpl_job *job, size_t slot) {
    if (!active) return qpl_check_job(job);
    const Reason why = active->reason();
    Scope scope(Collector::category(why)); ++active->qpl_poll_calls;
    const auto before = Clock::now();
    const qpl_status status = qpl_check_job(job);
    const auto after = Clock::now();
    active->called(why, Operation::Poll, before, after, status);
    active->observed(slot, job, status, after, "poll");
    return status;
}

inline qpl_status wait(qpl_job *job, size_t slot) {
    if (!active) return qpl_wait_job(job);
    const Reason why = active->reason();
    Scope scope(Collector::category(why));
    ++active->qpl_wait_calls;
    const auto before = Clock::now();
    const qpl_status status = qpl_wait_job(job);
    const auto after = Clock::now();
    active->called(why, Operation::Wait, before, after, status);
    active->observed(slot, job, status, after, "wait");
    return status;
}
}

#define DECOMP_JOIN_(a, b) a##b
#define DECOMP_JOIN(a, b) DECOMP_JOIN_(a, b)
#define DECOMP_SCOPE(category) decomposition::Scope DECOMP_JOIN(decomp_scope_, __LINE__)(decomposition::Category::category)
#define DECOMP_KIND(kind) decomposition::JobKind DECOMP_JOIN(decomp_kind_, __LINE__)(kind)
