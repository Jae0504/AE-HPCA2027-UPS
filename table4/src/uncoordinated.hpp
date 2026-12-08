#pragma once

// One instance per worker. Compressed input is shared and read-only; decoded
// bytes and readiness flags are owned by that worker and reset before each run.
struct LocalOverlay {
    std::vector<uint8_t> fid_raw, tb_raw, fid_ready, tb_ready;

    explicit LocalOverlay(const ReapV3Engine& source)
        : fid_raw(source.fid_compressed->raw_size),
          tb_raw(source.tb_compressed->raw_size),
          fid_ready(source.fid_num_blocks, 0), tb_ready(source.tb_num_blocks, 0) {}

    void reset() {
        std::fill(fid_ready.begin(), fid_ready.end(), 0);
        std::fill(tb_ready.begin(), tb_ready.end(), 0);
    }
};

// Same QPL operation, block boundaries, flags, checks and retry policy as
// ensure_checked, with no shared state, CAS, or inter-worker waiting.
inline void ensure_local(std::vector<uint8_t>& raw, uint8_t& ready,
                         const compass_iaa_filter::detail::IaaBlockStorage& storage,
                         size_t bid, size_t bsize,
                         compass_iaa_filter::detail::QplJobHandle* decomp,
                         uint64_t& retries) {
    if (ready) return;
    auto* job = decomp->job();
    auto deadline = Clock::now() + std::chrono::seconds(10);
    qpl_status status;
    do {
        job->op = qpl_op_decompress;
        job->next_in_ptr = const_cast<uint8_t*>(storage.compressed_blocks[bid].data());
        job->available_in = static_cast<uint32_t>(storage.compressed_blocks[bid].size());
        job->next_out_ptr = raw.data() + bid * bsize;
        job->available_out = static_cast<uint32_t>(storage.raw_block_sizes[bid]);
        job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST;
        status = qpl_execute_job(job);
        if (status == QPL_STS_QUEUES_ARE_BUSY_ERR) {
            ++retries;
            std::this_thread::yield();
        }
    } while (status == QPL_STS_QUEUES_ARE_BUSY_ERR && Clock::now() < deadline);
    if (status != QPL_STS_OK || job->total_out != storage.raw_block_sizes[bid])
        throw std::runtime_error("Thread-local IAA decompression failed: status=" + std::to_string(status));
    ready = 1;
}

struct UncoordinatedView {
    LocalOverlay& local;
    const ReapV3Engine& storage;
    const Predicate& pred;
    compass_iaa_filter::detail::QplJobHandle* decomp;
    uint64_t& retries;

    bool allow_traversal(size_t nid) {
        size_t fid_bid = nid / storage.fid_block_size;
        ensure_local(local.fid_raw, local.fid_ready[fid_bid], *storage.fid_compressed,
                     fid_bid, storage.fid_block_size, decomp, retries);
        if (pred.buckets.test(local.fid_raw[nid])) return true;
        size_t base = nid * kTbBytesPerNode;
        size_t first = base / storage.tb_block_size;
        size_t last = (base + kTbBytesPerNode - 1) / storage.tb_block_size;
        for (size_t bid = first; bid <= last; ++bid)
            ensure_local(local.tb_raw, local.tb_ready[bid], *storage.tb_compressed,
                         bid, storage.tb_block_size, decomp, retries);
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if ((local.tb_raw[base + i] & pred.mask[i]) != 0) return true;
        return false;
    }
    bool allow_result(size_t nid) const {
        return pred.buckets.test(local.fid_raw[nid]);
    }
};
