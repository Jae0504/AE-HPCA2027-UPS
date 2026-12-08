#pragma once

// Predicate-dependent FID outputs; TB remains the shared predicate-independent
// decoded representation used by the common traversal. This is a concurrent
// on-demand cache experiment, not the native single-query asynchronous scheduler.
struct FidOutputKey {
    uint64_t data_generation = 0, epoch = 0;
    uint32_t attribute = 0, block = 0;
    uint32_t operation = qpl_op_scan_eq, input_bit_width = 8;
    uint32_t output_bit_width = qpl_ow_nom, equality_bucket = 0;
    bool operator==(const FidOutputKey&) const = default;
};
struct FidOutput {
    FidOutputKey key;
    // Native single-query code also reserves raw_len bytes for scan output.
    // Capacity and actual packed output length are reported separately.
    std::vector<uint8_t> bytes;
    std::atomic<uint8_t> state{0}; // EMPTY=0, INFLIGHT=1, READY=2, FAILED=3
    uint32_t produced = 0;
    bool byte_per_element = false;
    explicit FidOutput(size_t capacity) : bytes(capacity) {}
};
struct UpsOutputs {
    const ReapV3Engine& storage;
    std::vector<std::vector<std::unique_ptr<FidOutput>>> entries;
    uint64_t data_generation = 1, epoch = 0;
    // The barrier/join protocol is enforced by run_batch. Readers hold a batch
    // lease; reset/invalidation cannot occur until all readers have joined.
    std::atomic<size_t> readers{0};
    uint64_t reserved_bytes = 0;
    explicit UpsOutputs(const ReapV3Engine& input, size_t scopes) : storage(input), entries(scopes) {
        for (auto& scope : entries) {
            for (size_t bid = 0; bid < storage.fid_num_blocks; ++bid) {
                size_t bytes = storage.fid_compressed->raw_block_sizes[bid];
                scope.push_back(std::make_unique<FidOutput>(bytes)); reserved_bytes += bytes;
            }
        }
    }
    void reset(const std::vector<Predicate>& predicates, int unique, bool private_scopes) {
        if (readers.load(std::memory_order_acquire)) throw std::runtime_error("Cannot invalidate outputs with active readers");
        for (const auto& scope : entries) for (const auto& entry : scope)
            if (entry->state.load(std::memory_order_acquire) == 1)
                throw std::runtime_error("Cannot invalidate a pending DMA destination");
        ++epoch;
        for (size_t scope = 0; scope < entries.size(); ++scope) {
            int pid = private_scopes ? scope % unique : scope;
            if (pid >= unique || predicates[pid].buckets.count() != 1)
                throw std::runtime_error("UPS scan requires one equality bucket per predicate");
            uint32_t bucket = 0;
            while (!predicates[pid].buckets.test(bucket)) ++bucket;
            for (size_t bid = 0; bid < entries[scope].size(); ++bid) {
                auto& entry = *entries[scope][bid];
                if (entry.state.load(std::memory_order_acquire) == 1)
                    throw std::runtime_error("Cannot invalidate a pending DMA destination");
                entry.key = {data_generation, epoch, 0, static_cast<uint32_t>(bid),
                             qpl_op_scan_eq, 8, qpl_ow_nom, bucket};
                entry.produced = 0; entry.byte_per_element = false;
                // Old bytes can remain: no read is allowed until this epoch's
                // complete output is published with a release store.
                entry.state.store(0, std::memory_order_release);
            }
        }
    }
    void acquire() { readers.fetch_add(1, std::memory_order_acq_rel); }
    void release() { readers.fetch_sub(1, std::memory_order_acq_rel); }
    uint64_t ready_output_bytes() const {
        uint64_t value = 0;
        for (const auto& scope : entries) for (const auto& entry : scope)
            if (entry->state.load(std::memory_order_acquire) == 2) value += entry->produced;
        return value;
    }
    size_t ready_blocks() const {
        size_t value = 0;
        for (const auto& scope : entries) for (const auto& entry : scope)
            value += entry->state.load(std::memory_order_acquire) == 2;
        return value;
    }
};

struct UpsView {
    ReapV3Engine& shared;
    UpsOutputs& outputs;
    size_t scope;
    const Predicate& pred;
    compass_iaa_filter::detail::QplJobHandle* scan;
    compass_iaa_filter::detail::QplJobHandle* decomp;
    uint64_t& retries;
    uint32_t bucket = 0;
    UpsView(ReapV3Engine& s, UpsOutputs& o, size_t slot, const Predicate& p,
            compass_iaa_filter::detail::QplJobHandle* scan_job,
            compass_iaa_filter::detail::QplJobHandle* decompress_job, uint64_t& retry)
        : shared(s), outputs(o), scope(slot), pred(p), scan(scan_job), decomp(decompress_job), retries(retry) {
        if (pred.buckets.count() != 1) throw std::runtime_error("Only equality scan is configured");
        while (!pred.buckets.test(bucket)) ++bucket;
    }
    bool fid(size_t nid) {
        const size_t bid = nid / shared.fid_block_size;
        auto& entry = *outputs.entries.at(scope).at(bid);
        const FidOutputKey wanted{outputs.data_generation, outputs.epoch, 0, static_cast<uint32_t>(bid),
                                  qpl_op_scan_eq, 8, qpl_ow_nom, bucket};
        if (!(entry.key == wanted)) throw std::runtime_error("Predicate/data-generation FID output key mismatch");
        uint8_t state = entry.state.load(std::memory_order_acquire);
        if (state == 0) {
            uint8_t expected = 0;
            if (entry.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
                if (review_metrics::active) ++review_metrics::active->owners;
                try {
                    const auto& storage = *shared.fid_compressed;
                    const uint32_t raw_len = storage.raw_block_sizes[bid];
                    review_metrics::execute(scan->job(), [&](qpl_job* job) {
                        job->op = qpl_op_scan_eq;
                        job->next_in_ptr = const_cast<uint8_t*>(storage.compressed_blocks[bid].data());
                        job->available_in = static_cast<uint32_t>(storage.compressed_blocks[bid].size());
                        job->next_out_ptr = entry.bytes.data(); job->available_out = entry.bytes.size();
                        job->src1_bit_width = 8; job->out_bit_width = qpl_ow_nom;
                        job->param_low = bucket; job->num_input_elements = raw_len;
                        job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DECOMPRESS_ENABLE;
                    }, retries);
                    const size_t produced = scan->job()->total_out;
                    if (produced != (raw_len + 7) / 8 && produced != raw_len)
                        throw std::runtime_error("Unexpected predicate scan output format");
                    entry.produced = produced; entry.byte_per_element = produced >= raw_len;
                    entry.state.store(2, std::memory_order_release);
                } catch (...) {
                    entry.state.store(3, std::memory_order_release); throw;
                }
            } else review_metrics::wait_ready(entry.state);
        } else if (state != 2) review_metrics::wait_ready(entry.state);
        else if (review_metrics::active) ++review_metrics::active->ready_hits;
        size_t local = nid - bid * shared.fid_block_size;
        return entry.byte_per_element ? entry.bytes[local] != 0 : ((entry.bytes[local / 8] >> (local % 8)) & 1) != 0;
    }
    bool allow_traversal(size_t nid) {
        if (fid(nid)) return true;
        const size_t base = nid * kTbBytesPerNode;
        for (size_t bid = base / shared.tb_block_size; bid <= (base + kTbBytesPerNode - 1) / shared.tb_block_size; ++bid)
            ensure_checked(shared.tb_raw, shared.tb_block_state[bid], *shared.tb_compressed,
                           bid, shared.tb_block_size, decomp, retries);
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if (shared.tb_raw[base + i] & pred.mask[i]) return true;
        return false;
    }
    bool allow_result(size_t nid) { return fid(nid); }
};
