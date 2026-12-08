// Figure 13: CPU distance and IAA/LZ4 latency for one expansion batch.
// Adapted from COMPASS roofline_dynamic_wait_bench.cpp and the sibling
// roofline_distance_calcualtion_decompresison/profile.cpp.
// Commands: ./profile distance --help; ./profile decomp --help.
// IAA measurements are hardware-only. --engine-count labels the configuration;
// run_profile.sh manages explicit reconfiguration between engine counts.

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <immintrin.h>
#include <lz4.h>
#include <qpl/qpl.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

namespace fs = std::filesystem;

using Clock = std::chrono::steady_clock;

static uint64_t elapsed_ns(Clock::time_point t0, Clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

static uint64_t median_ns(std::vector<uint64_t>& v) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            if (!cur.empty()) {
                out.push_back(std::stoi(cur));
                cur.clear();
            }
            continue;
        }
        if (!std::isspace(static_cast<unsigned char>(c))) {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(std::stoi(cur));
    }
    return out;
}

static std::vector<size_t> parse_size_list(const std::string& s) {
    std::vector<size_t> out;
    for (int v : parse_int_list(s)) {
        if (v <= 0) {
            throw std::runtime_error("chunk size must be > 0");
        }
        out.push_back(static_cast<size_t>(v));
    }
    return out;
}

static void flush_buf(const void* ptr, size_t len) {
    const char* p = reinterpret_cast<const char*>(ptr);
    for (size_t off = 0; off < len; off += 64) {
        _mm_clflush(p + off);
    }
}

static void pin_cpu_core(int core) {
    if (core == -1) return;
    if (core < 0 || core >= CPU_SETSIZE) throw std::runtime_error("invalid CPU core");
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core, &cpuset);
    if (sched_setaffinity(0, sizeof(cpuset), &cpuset) != 0) {
        std::cerr << "[WARN] sched_setaffinity failed for core=" << core << "\n";
    }
}

static void bind_numa_node(int node) {
    if (node < 0 || node > 63) {
        return;
    }
    unsigned long nodemask = (1UL << static_cast<unsigned long>(node));
    (void)syscall(
        SYS_set_mempolicy,
        MPOL_BIND,
        &nodemask,
        static_cast<unsigned long>(sizeof(nodemask) * 8));
}

struct QplJob {
    std::unique_ptr<uint8_t[]> storage;
    qpl_job* job = nullptr;
    int numa_node = -1;

    QplJob() = default;
    QplJob(const QplJob&) = delete;
    QplJob& operator=(const QplJob&) = delete;
    QplJob(QplJob&& other) noexcept
        : storage(std::move(other.storage)), job(other.job), numa_node(other.numa_node) {
        other.job = nullptr;
    }

    QplJob& operator=(QplJob&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        if (job != nullptr) {
            (void)qpl_fini_job(job);
        }
        storage = std::move(other.storage);
        job = other.job;
        numa_node = other.numa_node;
        other.job = nullptr;
        return *this;
    }

    ~QplJob() {
        if (job != nullptr) {
            (void)qpl_fini_job(job);
        }
    }

    void init(qpl_path_t path, int node = -1) {
        numa_node = node;
        uint32_t size = 0;
        qpl_status s = qpl_get_job_size(path, &size);
        if (s != QPL_STS_OK) {
            throw std::runtime_error("qpl_get_job_size failed");
        }
        storage = std::make_unique<uint8_t[]>(size);
        job = reinterpret_cast<qpl_job*>(storage.get());
        s = qpl_init_job(path, job);
        if (s != QPL_STS_OK) {
            throw std::runtime_error("IAA initialization failed (QPL status " + std::to_string(s) + "). Configure accessible IAA work queues before running decomp.");
        }
        job->numa_id = numa_node;
    }

    void reinit(qpl_path_t path) {
        qpl_status s = qpl_init_job(path, job);
        if (s != QPL_STS_OK) {
            throw std::runtime_error("qpl_init_job reinit failed");
        }
        job->numa_id = numa_node;
    }
};

static std::vector<uint8_t> iaa_compress(const std::vector<uint8_t>& in, QplJob& cjob) {
    constexpr uint32_t kOutCap = 2u * 1024u * 1024u;
    std::vector<uint8_t> out(kOutCap);
    qpl_job* j = cjob.job;
    j->op = qpl_op_compress;
    j->level = qpl_default_level;
    j->next_in_ptr = const_cast<uint8_t*>(in.data());
    j->available_in = static_cast<uint32_t>(in.size());
    j->next_out_ptr = out.data();
    j->available_out = kOutCap;
    j->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DYNAMIC_HUFFMAN | QPL_FLAG_OMIT_VERIFY;
    qpl_status s = qpl_execute_job(j);
    if (s != QPL_STS_OK) {
        throw std::runtime_error("qpl compress failed");
    }
    out.resize(j->total_out);
    cjob.reinit(qpl_path_hardware);
    return out;
}

static std::vector<std::vector<uint8_t>> synthetic_chunks(
    size_t chunk_size,
    int pool,
    uint32_t seed) {
    std::mt19937 rng(seed);

    // Build a Zipf-like alphabet of 16 distinct values with skewed frequencies.
    // This mimics real FID data where a few bucket IDs dominate (e.g., popular
    // categories), giving a realistic compression ratio for both DEFLATE and LZ4.
    constexpr int N_SYMBOLS = 16;
    uint8_t alphabet[N_SYMBOLS];
    {
        std::uniform_int_distribution<int> val_dist(0, 255);
        for (int k = 0; k < N_SYMBOLS; ++k) {
            alphabet[k] = static_cast<uint8_t>(val_dist(rng));
        }
    }
    // Zipf weights: w(k) = 1/(k+1), so symbol 0 is ~16x more frequent than symbol 15.
    double cum[N_SYMBOLS];
    double total = 0.0;
    for (int k = 0; k < N_SYMBOLS; ++k) {
        total += 1.0 / static_cast<double>(k + 1);
        cum[k] = total;
    }
    for (int k = 0; k < N_SYMBOLS; ++k) {
        cum[k] /= total;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<std::vector<uint8_t>> chunks(static_cast<size_t>(pool),
                                              std::vector<uint8_t>(chunk_size));
    for (int i = 0; i < pool; ++i) {
        auto& c = chunks[static_cast<size_t>(i)];
        for (size_t j = 0; j < chunk_size; ++j) {
            const double r = u01(rng);
            int idx = 0;
            while (idx < N_SYMBOLS - 1 && r > cum[idx]) {
                ++idx;
            }
            c[j] = alphabet[idx];
        }
        // Guarantee at least one element matches the scan_eq target (value 1)
        std::uniform_int_distribution<size_t> pos_dist(0, chunk_size - 1);
        c[pos_dist(rng)] = 1;
    }
    return chunks;
}

struct Args {
    std::string out_csv = "./out/decomp_latency.csv";
    int engine_count = 8;
    bool append = false;
    int warmup = 10;
    int iters = 50;
    int pool_size = 128;
    int cpu_core = 8;
    int numa_node = 0;
    std::vector<size_t> chunk_sizes = {32768};
    std::vector<int> n_list = {1, 2, 4, 8, 16, 32};
};

static Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string cur = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            ++i;
            return argv[i];
        };

        if (cur == "--out-csv") {
            args.out_csv = need(cur);
        } else if (cur == "--engine-count") {
            args.engine_count = std::stoi(need(cur));
        } else if (cur == "--append") {
            args.append = true;
        } else if (cur == "--warmup") {
            args.warmup = std::stoi(need(cur));
        } else if (cur == "--iters") {
            args.iters = std::stoi(need(cur));
        } else if (cur == "--pool-size") {
            args.pool_size = std::stoi(need(cur));
        } else if (cur == "--cpu-core") {
            args.cpu_core = std::stoi(need(cur));
        } else if (cur == "--numa-node") {
            args.numa_node = std::stoi(need(cur));
        } else if (cur == "--chunk-sizes") {
            args.chunk_sizes = parse_size_list(need(cur));
        } else if (cur == "--n-list") {
            args.n_list = parse_int_list(need(cur));
        } else if (cur == "--synthetic") {
            // Compatibility flag: Figure 13 always uses the reference synthetic metadata.
        } else if (cur == "-h" || cur == "--help") {
            std::cout
                << "Usage: " << argv[0] << " [--out-csv PATH] [--engine-count N] [--append]"
                << " [--warmup N] [--iters N] [--pool-size N] [--cpu-core N] [--numa-node N]"
                << " [--chunk-sizes csv] [--n-list csv] [--synthetic]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown arg: " + cur);
        }
    }
    if (args.warmup < 0 || args.iters <= 0 || args.pool_size <= 0 ||
        args.warmup > std::numeric_limits<int>::max() - args.iters)
        throw std::runtime_error("warmup must be >= 0; iters and pool-size must be > 0");
    if (args.engine_count != 1 && args.engine_count != 2 && args.engine_count != 4 && args.engine_count != 8)
        throw std::runtime_error("engine-count must be 1, 2, 4, or 8 (engines per IAA device)");
    if (args.n_list.empty() || args.chunk_sizes.empty())
        throw std::runtime_error("n-list and chunk-sizes must not be empty");
    for (int n : args.n_list)
        if (n <= 0 || n > args.pool_size) throw std::runtime_error("n-list must be within [1, pool-size]");
    for (size_t size : args.chunk_sizes)
        if (size > 1024 * 1024) throw std::runtime_error("chunk size must not exceed 1 MiB");
    if (args.cpu_core < -1 || args.cpu_core >= CPU_SETSIZE || args.numa_node < -1 || args.numa_node > 63)
        throw std::runtime_error("invalid CPU core or NUMA node; use -1 to disable binding");
    return args;
}

struct Lz4Pack {
    std::vector<std::vector<char>> compressed;
    std::vector<std::vector<char>> output;
};

struct IaaPack {
    std::vector<std::vector<uint8_t>> compressed;
    std::vector<std::vector<uint8_t>> output;
    std::vector<QplJob> jobs;
};

static Lz4Pack prepare_lz4(
    const std::vector<std::vector<uint8_t>>& chunks,
    size_t chunk_size) {
    Lz4Pack out;
    out.compressed.resize(chunks.size());
    out.output.assign(chunks.size(), std::vector<char>(chunk_size, 0));

    for (size_t i = 0; i < chunks.size(); ++i) {
        const int bound = LZ4_compressBound(static_cast<int>(chunk_size));
        out.compressed[i].resize(static_cast<size_t>(bound));
        const int n = LZ4_compress_default(
            reinterpret_cast<const char*>(chunks[i].data()),
            out.compressed[i].data(),
            static_cast<int>(chunk_size),
            bound);
        if (n <= 0) {
            throw std::runtime_error("LZ4_compress_default failed");
        }
        out.compressed[i].resize(static_cast<size_t>(n));
    }
    return out;
}

static IaaPack prepare_iaa(
    const std::vector<std::vector<uint8_t>>& chunks,
    size_t chunk_size,
    QplJob& compressor,
    int max_jobs) {
    IaaPack out;
    out.compressed.resize(chunks.size());
    const size_t out_bytes = (chunk_size + 7) / 8;
    out.output.assign(static_cast<size_t>(max_jobs), std::vector<uint8_t>(out_bytes, 0));
    out.jobs.resize(static_cast<size_t>(max_jobs));

    for (size_t i = 0; i < chunks.size(); ++i) {
        out.compressed[i] = iaa_compress(chunks[i], compressor);
    }
    for (int i = 0; i < max_jobs; ++i) {
        out.jobs[static_cast<size_t>(i)].init(qpl_path_hardware, compressor.numa_node);
    }
    return out;
}

static void configure_scan_job(
    qpl_job* job,
    uint8_t* in_ptr,
    uint32_t in_size_uncompressed,
    uint32_t compressed_size,
    uint8_t* out_ptr,
    uint32_t out_size) {
    job->op = qpl_op_scan_eq;
    job->src1_bit_width = 8;
    job->out_bit_width = qpl_ow_nom;
    job->param_low = 1;
    job->num_input_elements = in_size_uncompressed;
    job->next_in_ptr = in_ptr;
    job->available_in = compressed_size;
    job->next_out_ptr = out_ptr;
    job->available_out = out_size;
    job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DECOMPRESS_ENABLE;
}

static int run_decompression(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);

        pin_cpu_core(args.cpu_core);
        bind_numa_node(args.numa_node);

        // Require real IAA hardware before opening any output file.
        QplJob compressor;
        compressor.init(qpl_path_hardware, args.numa_node);

        fs::path out_path(args.out_csv);
        if (!out_path.parent_path().empty()) {
            fs::create_directories(out_path.parent_path());
        }

        const bool write_header = !args.append || !fs::exists(out_path);
        std::ofstream csv(args.out_csv, args.append ? std::ios::app : std::ios::trunc);
        if (!csv.is_open()) {
            throw std::runtime_error("failed to open out csv: " + args.out_csv);
        }
        if (write_header) {
            csv << "dim,engine_count,chunk_size_bytes,n_nodes,iaa_submit_ns_median,iaa_wait_ns_median,iaa_check_ns_median,lz4_decompress_ns_median,iaa_check_overhead_ns_median\n";
        }

        // The reference CSV uses dim=0: one synthetic decompression sweep
        // shared by the 128D, 512D, and 2048D distance panels.
        struct DimRun {
            int dim;
            std::function<std::vector<std::vector<uint8_t>>(size_t)> make_chunks;
        };
        std::vector<DimRun> runs = {{0, [&](size_t chunk_size) {
            return synthetic_chunks(chunk_size, args.pool_size, static_cast<uint32_t>(42 + chunk_size));
        }}};

        for (auto& run : runs) {
            const int out_dim = run.dim;

            for (size_t chunk_size : args.chunk_sizes) {
                std::cout << "  chunk_size=" << chunk_size << " bytes\n";
                auto chunks = run.make_chunks(chunk_size);
                auto lz4 = prepare_lz4(chunks, chunk_size);
                auto iaa = prepare_iaa(chunks, chunk_size, compressor, *std::max_element(args.n_list.begin(), args.n_list.end()));

                for (int n_jobs : args.n_list) {
                    if (n_jobs <= 0 || n_jobs > static_cast<int>(chunks.size())) {
                        throw std::runtime_error("invalid n_jobs for pool size");
                    }

                    const int total_iters = args.warmup + args.iters;
                    std::mt19937 rng(static_cast<uint32_t>(123 + out_dim + n_jobs + chunk_size));
                    std::uniform_int_distribution<int> pick(0, args.pool_size - 1);
                    std::vector<std::vector<int>> picks(static_cast<size_t>(total_iters), std::vector<int>(static_cast<size_t>(n_jobs), 0));
                    for (int t = 0; t < total_iters; ++t) {
                        for (int i = 0; i < n_jobs; ++i) {
                            picks[static_cast<size_t>(t)][static_cast<size_t>(i)] = pick(rng);
                        }
                    }

                    auto run_iaa_wait_once = [&](const std::vector<int>& idx, uint64_t& submit_ns, uint64_t& wait_ns) {
                        const size_t out_bytes = (chunk_size + 7) / 8;
                        for (int i = 0; i < n_jobs; ++i) {
                            const int id = idx[static_cast<size_t>(i)];
                            QplJob& jh = iaa.jobs[static_cast<size_t>(i)];
                            jh.reinit(qpl_path_hardware);
                            std::fill(iaa.output[static_cast<size_t>(i)].begin(), iaa.output[static_cast<size_t>(i)].end(), 0);
                            configure_scan_job(
                                jh.job,
                                iaa.compressed[static_cast<size_t>(id)].data(),
                                static_cast<uint32_t>(chunk_size),
                                static_cast<uint32_t>(iaa.compressed[static_cast<size_t>(id)].size()),
                                iaa.output[static_cast<size_t>(i)].data(),
                                static_cast<uint32_t>(out_bytes));
                            flush_buf(iaa.compressed[static_cast<size_t>(id)].data(), iaa.compressed[static_cast<size_t>(id)].size());
                        }
                        _mm_mfence();

                        const auto t0 = Clock::now();
                        for (int i = 0; i < n_jobs; ++i) {
                            qpl_status s = qpl_submit_job(iaa.jobs[static_cast<size_t>(i)].job);
                            if (s != QPL_STS_OK) {
                                throw std::runtime_error("qpl_submit_job failed in wait run");
                            }
                        }
                        const auto t1 = Clock::now();
                        for (int i = 0; i < n_jobs; ++i) {
                            qpl_status s = qpl_wait_job(iaa.jobs[static_cast<size_t>(i)].job);
                            if (s != QPL_STS_OK) {
                                throw std::runtime_error("qpl_wait_job failed in wait run");
                            }
                        }
                        const auto t2 = Clock::now();
                        submit_ns = elapsed_ns(t0, t1);
                        wait_ns = elapsed_ns(t1, t2);
                    };

                    auto run_iaa_check_once = [&](const std::vector<int>& idx, uint64_t& check_ns) {
                        const size_t out_bytes = (chunk_size + 7) / 8;
                        for (int i = 0; i < n_jobs; ++i) {
                            const int id = idx[static_cast<size_t>(i)];
                            QplJob& jh = iaa.jobs[static_cast<size_t>(i)];
                            jh.reinit(qpl_path_hardware);
                            std::fill(iaa.output[static_cast<size_t>(i)].begin(), iaa.output[static_cast<size_t>(i)].end(), 0);
                            configure_scan_job(
                                jh.job,
                                iaa.compressed[static_cast<size_t>(id)].data(),
                                static_cast<uint32_t>(chunk_size),
                                static_cast<uint32_t>(iaa.compressed[static_cast<size_t>(id)].size()),
                                iaa.output[static_cast<size_t>(i)].data(),
                                static_cast<uint32_t>(out_bytes));
                            flush_buf(iaa.compressed[static_cast<size_t>(id)].data(), iaa.compressed[static_cast<size_t>(id)].size());
                        }
                        _mm_mfence();

                        for (int i = 0; i < n_jobs; ++i) {
                            qpl_status s = qpl_submit_job(iaa.jobs[static_cast<size_t>(i)].job);
                            if (s != QPL_STS_OK) {
                                throw std::runtime_error("qpl_submit_job failed in check run");
                            }
                        }

                        std::vector<uint8_t> done(static_cast<size_t>(n_jobs), 0);
                        int remaining = n_jobs;
                        const auto t0 = Clock::now();
                        while (remaining > 0) {
                            for (int i = 0; i < n_jobs; ++i) {
                                if (done[static_cast<size_t>(i)] != 0) {
                                    continue;
                                }
                                qpl_status s = qpl_check_job(iaa.jobs[static_cast<size_t>(i)].job);
                                if (s == QPL_STS_OK) {
                                    done[static_cast<size_t>(i)] = 1;
                                    --remaining;
                                } else if (s == QPL_STS_BEING_PROCESSED) {
                                    continue;
                                } else {
                                    throw std::runtime_error("qpl_check_job failed in check run");
                                }
                            }
                        }
                        const auto t1 = Clock::now();
                        check_ns = elapsed_ns(t0, t1);
                    };

                    auto run_iaa_check_overhead_once = [&](const std::vector<int>& idx, uint64_t& check_overhead_ns) {
                        const size_t out_bytes = (chunk_size + 7) / 8;
                        for (int i = 0; i < n_jobs; ++i) {
                            const int id = idx[static_cast<size_t>(i)];
                            QplJob& jh = iaa.jobs[static_cast<size_t>(i)];
                            jh.reinit(qpl_path_hardware);
                            std::fill(iaa.output[static_cast<size_t>(i)].begin(), iaa.output[static_cast<size_t>(i)].end(), 0);
                            configure_scan_job(
                                jh.job,
                                iaa.compressed[static_cast<size_t>(id)].data(),
                                static_cast<uint32_t>(chunk_size),
                                static_cast<uint32_t>(iaa.compressed[static_cast<size_t>(id)].size()),
                                iaa.output[static_cast<size_t>(i)].data(),
                                static_cast<uint32_t>(out_bytes));
                            flush_buf(iaa.compressed[static_cast<size_t>(id)].data(), iaa.compressed[static_cast<size_t>(id)].size());
                        }
                        _mm_mfence();

                        for (int i = 0; i < n_jobs; ++i) {
                            qpl_status s = qpl_submit_job(iaa.jobs[static_cast<size_t>(i)].job);
                            if (s != QPL_STS_OK) {
                                throw std::runtime_error("qpl_submit_job failed in check overhead run");
                            }
                        }

                        // Single pass of qpl_check_job — just measure the call overhead
                        const auto t0 = Clock::now();
                        for (int i = 0; i < n_jobs; ++i) {
                            (void)qpl_check_job(iaa.jobs[static_cast<size_t>(i)].job);
                        }
                        const auto t1 = Clock::now();
                        check_overhead_ns = elapsed_ns(t0, t1);

                        // Clean up: wait for all jobs to actually finish
                        for (int i = 0; i < n_jobs; ++i) {
                            qpl_status s = qpl_wait_job(iaa.jobs[static_cast<size_t>(i)].job);
                            if (s != QPL_STS_OK) {
                                throw std::runtime_error("qpl_wait_job failed in check overhead cleanup");
                            }
                        }
                    };

                    auto run_lz4_once = [&](const std::vector<int>& idx, uint64_t& decomp_ns) {
                        for (int i = 0; i < n_jobs; ++i) {
                            const int id = idx[static_cast<size_t>(i)];
                            flush_buf(
                                lz4.compressed[static_cast<size_t>(id)].data(),
                                lz4.compressed[static_cast<size_t>(id)].size());
                            flush_buf(
                                lz4.output[static_cast<size_t>(id)].data(),
                                lz4.output[static_cast<size_t>(id)].size());
                        }
                        _mm_mfence();

                        const auto t0 = Clock::now();
                        for (int i = 0; i < n_jobs; ++i) {
                            const int id = idx[static_cast<size_t>(i)];
                            const int n = LZ4_decompress_safe(
                                lz4.compressed[static_cast<size_t>(id)].data(),
                                lz4.output[static_cast<size_t>(id)].data(),
                                static_cast<int>(lz4.compressed[static_cast<size_t>(id)].size()),
                                static_cast<int>(chunk_size));
                            if (n != static_cast<int>(chunk_size)) {
                                throw std::runtime_error("LZ4_decompress_safe returned an unexpected size");
                            }
                        }
                        const auto t1 = Clock::now();
                        decomp_ns = elapsed_ns(t0, t1);
                    };

                    for (int w = 0; w < args.warmup; ++w) {
                        uint64_t submit_ns = 0;
                        uint64_t wait_ns = 0;
                        uint64_t check_ns = 0;
                        uint64_t lz4_ns = 0;
                        uint64_t check_overhead_ns = 0;
                        run_iaa_wait_once(picks[static_cast<size_t>(w)], submit_ns, wait_ns);
                        run_iaa_check_once(picks[static_cast<size_t>(w)], check_ns);
                        run_iaa_check_overhead_once(picks[static_cast<size_t>(w)], check_overhead_ns);
                        run_lz4_once(picks[static_cast<size_t>(w)], lz4_ns);
                    }

                    std::vector<uint64_t> submit_vals;
                    std::vector<uint64_t> wait_vals;
                    std::vector<uint64_t> check_vals;
                    std::vector<uint64_t> lz4_vals;
                    std::vector<uint64_t> check_overhead_vals;
                    submit_vals.reserve(static_cast<size_t>(args.iters));
                    wait_vals.reserve(static_cast<size_t>(args.iters));
                    check_vals.reserve(static_cast<size_t>(args.iters));
                    lz4_vals.reserve(static_cast<size_t>(args.iters));
                    check_overhead_vals.reserve(static_cast<size_t>(args.iters));

                    for (int it = 0; it < args.iters; ++it) {
                        const auto& idx = picks[static_cast<size_t>(args.warmup + it)];
                        uint64_t submit_ns = 0;
                        uint64_t wait_ns = 0;
                        uint64_t check_ns = 0;
                        uint64_t lz4_ns = 0;
                        uint64_t check_overhead_ns = 0;
                        run_iaa_wait_once(idx, submit_ns, wait_ns);
                        run_iaa_check_once(idx, check_ns);
                        run_iaa_check_overhead_once(idx, check_overhead_ns);
                        run_lz4_once(idx, lz4_ns);
                        submit_vals.push_back(submit_ns);
                        wait_vals.push_back(wait_ns);
                        check_vals.push_back(check_ns);
                        lz4_vals.push_back(lz4_ns);
                        check_overhead_vals.push_back(check_overhead_ns);
                    }

                    const uint64_t submit_med = median_ns(submit_vals);
                    const uint64_t wait_med = median_ns(wait_vals);
                    const uint64_t check_med = median_ns(check_vals);
                    const uint64_t lz4_med = median_ns(lz4_vals);
                    const uint64_t check_overhead_med = median_ns(check_overhead_vals);

                    csv
                        << out_dim << ','
                        << args.engine_count << ','
                        << chunk_size << ','
                        << n_jobs << ','
                        << submit_med << ','
                        << wait_med << ','
                        << check_med << ','
                        << lz4_med << ','
                        << check_overhead_med << '\n';

                    std::cout
                        << "    n=" << n_jobs
                        << " submit=" << submit_med
                        << " wait=" << wait_med
                        << " check=" << check_med
                        << " check_overhead=" << check_overhead_med
                        << " lz4=" << lz4_med
                        << "\n";
                }
            }
        }

        csv.flush();
        if (!csv) throw std::runtime_error("failed writing decompression CSV");
        std::cout << "[DONE] wrote " << args.out_csv << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

// Distance measurements retain the original pool of 32 dataset vectors,
// seed 42, random sampling with replacement, and cache flushing before timing.
struct DistanceArgs {
    std::string base_file;
    std::string out_csv = "out/results_dist.csv";
    int dim = 0;
    int warmup = 10;
    int iters = 50;
    int cpu_core = 8;
    int numa_node = 0;
    bool append = false;
    std::vector<int> n_list = {1, 2, 4, 8, 16, 32};
};

static DistanceArgs parse_distance_args(int argc, char** argv) {
    DistanceArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + flag);
            return argv[i];
        };
        if (flag == "--base-file") args.base_file = value();
        else if (flag == "--dim") args.dim = std::stoi(value());
        else if (flag == "--out-csv") args.out_csv = value();
        else if (flag == "--warmup") args.warmup = std::stoi(value());
        else if (flag == "--iters") args.iters = std::stoi(value());
        else if (flag == "--cpu-core") args.cpu_core = std::stoi(value());
        else if (flag == "--numa-node") args.numa_node = std::stoi(value());
        else if (flag == "--n-list") args.n_list = parse_int_list(value());
        else if (flag == "--append") args.append = true;
        else if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: profile distance --base-file FILE --dim 128|512|2048\n"
                      << "  [--out-csv FILE] [--append] [--warmup 10] [--iters 50]\n"
                      << "  [--cpu-core 8] [--numa-node 0] [--n-list 1,2,4,8,16,32]\n";
            std::exit(0);
        } else throw std::runtime_error("unknown distance option: " + flag);
    }
    if (args.base_file.empty() || (args.dim != 128 && args.dim != 512 && args.dim != 2048))
        throw std::runtime_error("distance requires --base-file and --dim 128, 512, or 2048");
    if (args.warmup < 0 || args.iters <= 0 || args.warmup > std::numeric_limits<int>::max() - args.iters)
        throw std::runtime_error("warmup must be >= 0 and iters must be > 0");
    if (args.cpu_core < -1 || args.cpu_core >= CPU_SETSIZE || args.numa_node < -1 || args.numa_node > 63)
        throw std::runtime_error("invalid CPU core or NUMA node; use -1 to disable binding");
    if (args.n_list.empty()) throw std::runtime_error("n-list must not be empty");
    for (int n : args.n_list)
        if (n < 1 || n > 32) throw std::runtime_error("distance n-list must be within [1, 32]");
    return args;
}

static std::vector<float> load_base_vectors(const std::string& path, int dim) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open base vectors: " + path);
    const auto size = input.tellg();
    const size_t record_bytes = sizeof(int32_t) + static_cast<size_t>(dim) * sizeof(float);
    if (size < 0 || static_cast<uint64_t>(size) % record_bytes != 0)
        throw std::runtime_error("invalid/truncated fvecs file or unexpected dimension: " + path);
    const size_t count = static_cast<size_t>(size) / record_bytes;
    if (count < 2 || count > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("base file must contain 2..INT_MAX vectors: " + path);
    input.seekg(0);
    std::vector<float> data(count * static_cast<size_t>(dim));
    for (size_t row = 0; row < count; ++row) {
        int32_t actual_dim = 0;
        if (!input.read(reinterpret_cast<char*>(&actual_dim), sizeof(actual_dim)) || actual_dim != dim)
            throw std::runtime_error("fvecs dimension does not match --dim: " + path);
        if (!input.read(reinterpret_cast<char*>(data.data() + row * dim), dim * sizeof(float)))
            throw std::runtime_error("truncated fvecs payload: " + path);
    }
    return data;
}

// Distance is measured with SCALAR code (no SSE/AVX auto-vectorization), matching
// the original Figure 13 distance numbers. The rest of the file keeps the
// Makefile's -Ofast -march=native flags.
__attribute__((noinline, optimize("no-tree-vectorize", "no-fast-math")))
static float l2_sq(const float* __restrict__ a, const float* __restrict__ b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float delta = a[i] - b[i];
        sum += delta * delta;
    }
    return sum;
}

static int run_distance(int argc, char** argv) {
    const DistanceArgs args = parse_distance_args(argc, argv);
    pin_cpu_core(args.cpu_core);
    bind_numa_node(args.numa_node);
    const auto vectors = load_base_vectors(args.base_file, args.dim);
    const int count = static_cast<int>(vectors.size() / args.dim);
    const float* query = vectors.data();
    constexpr int pool_size = 32;
    std::mt19937 pool_rng(42);
    std::uniform_int_distribution<int> dataset_idx(1, count - 1);
    std::vector<const float*> pool(pool_size);
    for (auto& vector : pool)
        vector = vectors.data() + static_cast<size_t>(dataset_idx(pool_rng)) * args.dim;

    const fs::path output(args.out_csv);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    const bool header = !args.append || !fs::exists(output) || fs::file_size(output) == 0;
    std::ofstream csv(output, args.append ? std::ios::app : std::ios::trunc);
    if (!csv) throw std::runtime_error("cannot write distance CSV: " + output.string());
    if (header) csv << "dim,n_nodes,latency_ns_median\n";

    for (int n : args.n_list) {
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> pool_idx(0, pool_size - 1);
        std::vector<std::vector<int>> picks(args.warmup + args.iters, std::vector<int>(n));
        for (auto& batch : picks)
            for (int& index : batch) index = pool_idx(rng);
        volatile float sink = 0.0f;
        for (int w = 0; w < args.warmup; ++w)
            for (int index : picks[w]) sink += l2_sq(query, pool[index], args.dim);
        std::vector<uint64_t> times(args.iters);
        for (int it = 0; it < args.iters; ++it) {
            const auto& indices = picks[args.warmup + it];
            for (int index : indices) flush_buf(pool[index], args.dim * sizeof(float));
            _mm_mfence();
            const auto start = Clock::now();
            for (int index : indices) sink += l2_sq(query, pool[index], args.dim);
            const auto finish = Clock::now();
            times[it] = elapsed_ns(start, finish);
        }
        const uint64_t median = median_ns(times);
        csv << args.dim << ',' << n << ',' << median << '\n';
        std::cout << "dim=" << args.dim << " n=" << n << " distance=" << median << " ns\n";
    }
    csv.flush();
    if (!csv) throw std::runtime_error("failed writing distance CSV");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
            std::cout << "Usage: " << argv[0] << " distance|decomp|check-iaa [options]\n"
                      << "Use 'distance --help' or 'decomp --help' for measurement options.\n";
            return argc < 2 ? 1 : 0;
        }
        const std::string mode = argv[1];
        if (mode == "distance") return run_distance(argc - 1, argv + 1);
        if (mode == "decomp") return run_decompression(argc - 1, argv + 1);
        if (mode == "check-iaa") {
            QplJob job;
            job.init(qpl_path_hardware);
            std::cout << "IAA hardware path is available.\n";
            return 0;
        }
        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
