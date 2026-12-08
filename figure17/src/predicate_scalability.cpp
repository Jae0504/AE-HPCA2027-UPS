// Extend the copied benchmark without changing its original source.
// Figure 17 copy (from HPCA_revision/experiments/predicate_scalability): two changes, marked
// "Figure 17": queries need not divide evenly over threads (thread t takes t, t+T, ...; the
// original multi-thread run used 100 queries/run), and results.csv reports the configured
// selectivity instead of a fixed 1%.
#define main upstream_final_experiment_main
#include "final_experiment_v2.cpp"
#undef main

#include <barrier>
#include <cmath>
#include <exception>
#include <map>
#include <pthread.h>
#include <sched.h>
#include "search_predicate.hpp"

using Clock = std::chrono::steady_clock;
using Result = std::vector<std::pair<float, hnswlib::labeltype>>;

struct Predicate {
    std::string expression;
    std::bitset<kMaxBuckets> buckets;
    std::array<uint8_t, kTbBytesPerNode> mask{};
    size_t matches = 0;
};

struct RawView {
    const OverlayOnlyEngine& raw;
    const Predicate& pred;

    bool allow_traversal(size_t nid) const {
        if (pred.buckets.test(raw.fid_raw[nid])) return true;
        const size_t base = nid * kTbBytesPerNode;
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if ((raw.tb_raw[base + i] & pred.mask[i]) != 0) return true;
        return false;
    }
    bool allow_result(size_t nid) const {
        return pred.buckets.test(raw.fid_raw[nid]);
    }
};

// Same block ownership protocol as the original, with checked QPL completion.
// A failed owner publishes FAILED so peers cannot spin indefinitely on its block.
void ensure_checked(std::vector<uint8_t>& raw, std::atomic<uint8_t>& state,
                    const compass_iaa_filter::detail::IaaBlockStorage& storage,
                    size_t bid, size_t bsize,
                    compass_iaa_filter::detail::QplJobHandle* decomp,
                    uint64_t& retries) {
    auto s = state.load(std::memory_order_acquire);
    if (s == 2) return;
    if (s == 0) {
        uint8_t expected = 0;
        if (state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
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
            if (status != QPL_STS_OK || job->total_out != storage.raw_block_sizes[bid]) {
                state.store(3, std::memory_order_release);
                throw std::runtime_error("IAA decompression failed: status=" + std::to_string(status));
            }
            state.store(2, std::memory_order_release);
            return;
        }
    }
    while ((s = state.load(std::memory_order_acquire)) == 1) {}
    if (s != 2) throw std::runtime_error("Shared decompression block failed");
}

struct CooperativeView {
    UpsEngine& shared;
    const Predicate& pred;
    compass_iaa_filter::detail::QplJobHandle* decomp;
    uint64_t& retries;

    bool allow_traversal(size_t nid) {
        size_t fid_bid = nid / shared.fid_block_size;
        ensure_checked(shared.fid_raw, shared.fid_block_state[fid_bid],
                       *shared.fid_compressed, fid_bid, shared.fid_block_size, decomp, retries);
        if (pred.buckets.test(shared.fid_raw[nid])) return true;
        size_t base = nid * kTbBytesPerNode;
        size_t first = base / shared.tb_block_size;
        size_t last = (base + kTbBytesPerNode - 1) / shared.tb_block_size;
        for (size_t bid = first; bid <= last; ++bid)
            ensure_checked(shared.tb_raw, shared.tb_block_state[bid],
                           *shared.tb_compressed, bid, shared.tb_block_size, decomp, retries);
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if ((shared.tb_raw[base + i] & pred.mask[i]) != 0) return true;
        return false;
    }
    bool allow_result(size_t nid) const {
        return pred.buckets.test(shared.fid_raw[nid]);
    }
};

#include "uncoordinated.hpp"

enum class SearchMode { OverlayOnly, Cooperative, Uncoordinated };

SearchMode parse_mode(const std::string& method) {
    if (method == "overlay_only") return SearchMode::OverlayOnly;
    if (method == "ups_cooperative") return SearchMode::Cooperative;
    if (method == "ups_uncoordinated") return SearchMode::Uncoordinated;
    throw std::runtime_error("Unknown method: " + method);
}

void pin_cpu(int cpu) {
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(cpu, &cpus);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
    if (rc) throw std::runtime_error("CPU affinity failed: " + std::to_string(rc));
}

struct Reference {
    Result result;
    double recall = 0;
};
using References = std::map<std::pair<int, int>, Reference>;

bool same_labels(const Result& lhs, const Result& rhs) {
    if (lhs.size() != rhs.size()) return false;
    for (size_t i = 0; i < lhs.size(); ++i)
        if (lhs[i].second != rhs[i].second) return false;
    return true;
}

struct Sample {
    int tid = 0, qid = 0, pid = 0;
    int64_t latency_ns = 0;
};
struct WorkerResult {
    std::vector<Sample> samples;
    std::exception_ptr error;
    uint64_t mismatches = 0, retries = 0;
};
struct Batch {
    double seconds = 0;
    std::vector<Sample> samples;
    uint64_t mismatches = 0, retries = 0;
    size_t fid_blocks = 0, tb_blocks = 0;
};

Batch run_batch(SearchMode mode, int unique_count, const json& cfg,
                const hnswlib::HierarchicalNSW<float>& index,
                const OverlayOnlyEngine& raw, UpsEngine& shared,
                std::vector<LocalOverlay>& local_overlays,
                const std::vector<Predicate>& predicates,
                const std::vector<float>& queries, size_t dim,
                const References& refs) {
    int nt = cfg.at("threads"), nq = cfg.at("num_queries");
    int k = cfg.at("k"), ef = cfg.at("ef");
    if (mode == SearchMode::Cooperative) shared.reset_states();
    if (mode == SearchMode::Uncoordinated)
        for (auto& local : local_overlays) local.reset();
    std::vector<WorkerResult> workers(nt);
    for (auto& worker : workers) worker.samples.reserve(nq / nt + 1);  // Figure 17: uneven split
    std::barrier gate(nt);
    auto t0 = Clock::now();
    std::vector<std::thread> threads;
    for (int tid = 0; tid < nt; ++tid) {
        threads.emplace_back([&, tid] {
            auto& worker = workers[tid];
            bool reached_gate = false;
            try {
                pin_cpu(cfg.at("cpu_ids").at(tid).get<int>());
                auto job = mode != SearchMode::OverlayOnly ? compass_iaa_filter::detail::make_hardware_job("worker") : nullptr;
                int pid = tid % unique_count;
                RawView raw_view{raw, predicates[pid]};
                CooperativeView coop_view{shared, predicates[pid], job.get(), worker.retries};
                reached_gate = true;
                gate.arrive_and_wait();
                auto search_queries = [&](auto& engine) {
                  for (int qid = tid; qid < nq; qid += nt) {
                    const auto& reference = refs.at({pid, qid});
                    const float* query = queries.data() + qid * dim;
                    auto begin = Clock::now();
                    auto result = search_predicate(index, query, k, ef, engine);
                    auto end = Clock::now();
                    worker.samples.push_back({tid, qid, pid,
                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()});
                    if (!same_labels(result, reference.result)) ++worker.mismatches;
                  }
                };
                if (mode == SearchMode::OverlayOnly) search_queries(raw_view);
                else if (mode == SearchMode::Cooperative) search_queries(coop_view);
                else {
                    UncoordinatedView local_view{local_overlays.at(tid), shared, predicates[pid], job.get(), worker.retries};
                    search_queries(local_view);
                }
            } catch (...) {
                worker.error = std::current_exception();
                if (!reached_gate) gate.arrive_and_drop();
            }
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = Clock::now();
    Batch batch;
    batch.seconds = std::chrono::duration<double>(t1 - t0).count();
    for (const auto& worker : workers) {
        if (worker.error) std::rethrow_exception(worker.error);
        batch.samples.insert(batch.samples.end(), worker.samples.begin(), worker.samples.end());
        batch.mismatches += worker.mismatches;
        batch.retries += worker.retries;
    }
    if (batch.samples.size() != static_cast<size_t>(nq) || batch.mismatches)
        throw std::runtime_error("Concurrent query count or result mismatch");
    if (mode == SearchMode::Cooperative) {
        for (size_t i = 0; i < shared.fid_num_blocks; ++i)
            batch.fid_blocks += shared.fid_block_state[i].load() == 2;
        for (size_t i = 0; i < shared.tb_num_blocks; ++i)
            batch.tb_blocks += shared.tb_block_state[i].load() == 2;
    } else if (mode == SearchMode::Uncoordinated) {
        for (const auto& local : local_overlays) {
            batch.fid_blocks += std::count(local.fid_ready.begin(), local.fid_ready.end(), 1);
            batch.tb_blocks += std::count(local.tb_ready.begin(), local.tb_ready.end(), 1);
        }
    }
    return batch;
}

double percentile_us(std::vector<int64_t> sorted, double quantile) {
    if (sorted.empty()) throw std::runtime_error("Empty latency samples");
    std::sort(sorted.begin(), sorted.end());
    size_t rank = static_cast<size_t>(std::ceil(quantile * sorted.size()));
    return sorted.at(std::max<size_t>(1, rank) - 1) / 1000.0;
}

struct Aggregate {
    double seconds = 0, batch_qps_sum = 0;
    uint64_t retries = 0, fid_blocks = 0, tb_blocks = 0;
    std::vector<int64_t> latencies;
};

int run_experiment(const fs::path& config_path, const fs::path& output) {
    if (fs::exists(output)) throw std::runtime_error("Output directory already exists");
    std::ifstream config_stream(config_path);
    json cfg; config_stream >> cfg;
    const int nt = cfg.at("threads"), nq = cfg.at("num_queries");
    const int k = cfg.at("k"), ef = cfg.at("ef");
    const int warmup = cfg.at("warmup"), runs = cfg.at("runs");
    const auto counts = cfg.at("unique_predicate_counts").get<std::vector<int>>();
    const auto methods = cfg.at("methods").get<std::vector<std::string>>();
    std::vector<SearchMode> modes;
    for (const auto& method : methods) modes.push_back(parse_mode(method));
    if (methods.empty() || std::unordered_set<std::string>(methods.begin(), methods.end()).size() != methods.size())
        throw std::runtime_error("Missing or duplicate methods");
    bool include_uncoordinated = std::find(modes.begin(), modes.end(), SearchMode::Uncoordinated) != modes.end();
    if (include_uncoordinated && cfg.value("uncoordinated_cache_scope", "") != "run")
        throw std::runtime_error("Uncoordinated cache scope must be explicitly set to run");
    if (nt <= 0 || nq <= 0 || runs <= 0  /* Figure 17: no nq % nt */ || warmup < 0 || k <= 0 || ef < k)
        throw std::runtime_error("Invalid benchmark configuration");
    for (int p : counts)
        if (p <= 0 || p > static_cast<int>(cfg.at("predicates").size()) || nt % p)
            throw std::runtime_error("Predicates must divide thread count");
    if (cfg.at("cpu_ids").size() != static_cast<size_t>(nt))
        throw std::runtime_error("CPU count mismatch");
    fs::create_directories(output);
    std::ofstream(output / "config.json") << cfg.dump(2) << '\n';

    auto qdata = filter_search_io::read_fvecs(cfg.at("query").get<std::string>());
    if (nq > qdata.num) throw std::runtime_error("Insufficient queries");
    const size_t dim = qdata.dim;
    std::ifstream manifest_stream(cfg.at("fidtb_manifest").get<std::string>());
    json manifest; manifest_stream >> manifest;
    fs::path base_dir = fs::path(cfg.at("fidtb_manifest").get<std::string>()).parent_path();
    json attribute;
    for (const auto& candidate : manifest.at("attributes"))
        if (candidate.at("key") == cfg.at("attribute")) attribute = candidate;
    if (attribute.is_null()) throw std::runtime_error("Attribute not found");
    auto resolve = [&](const std::string& key) {
        fs::path path = attribute.at(key).get<std::string>();
        return path.is_absolute() ? path : base_dir / path;
    };
    size_t fc = 0, tc = 0;
    OverlayOnlyEngine raw;
    raw.fid_raw = compass_iaa_filter::detail::read_payload_with_size_header(resolve("fid_file"), &fc, 1);
    raw.tb_raw = compass_iaa_filter::detail::read_payload_with_size_header(resolve("tb_file"), &tc, kTbBytesPerNode);
    if (fc != tc || fc != manifest.at("n_elements").get<size_t>())
        throw std::runtime_error("FID/TB/manifest count mismatch");

    std::vector<Predicate> predicates;
    json predicate_report = json::array();
    for (const auto& spec : cfg.at("predicates")) {
        Predicate pred;
        pred.expression = spec.at("expression").get<std::string>();
        filter_expr::Expression parsed(pred.expression);
        auto fields = parsed.referenced_fields();
        if (fields.size() != 1 || !fields.count(cfg.at("attribute").get<std::string>()))
            throw std::runtime_error("This experiment supports one shared attribute");
        for (const auto& [value, bucket] : attribute.at("category_map").items()) {
            auto accessor = [&](const std::string& field) -> std::optional<std::string_view> {
                return field == cfg.at("attribute").get<std::string>() ? std::optional<std::string_view>(value) : std::nullopt;
            };
            if (parsed.evaluate(accessor)) pred.buckets.set(bucket.get<size_t>());
        }
        if (pred.buckets.none()) throw std::runtime_error("Empty predicate");
        pred.mask = compass_iaa_filter::detail::to_mask_bytes(pred.buckets);
        for (uint8_t value : raw.fid_raw) pred.matches += pred.buckets.test(value);
        if (pred.matches != spec.at("expected_match_count").get<size_t>())
            throw std::runtime_error("Unexpected predicate selectivity");
        for (const auto& previous : predicates)
            if (previous.buckets == pred.buckets) throw std::runtime_error("Duplicate predicate");
        predicate_report.push_back({{"id",predicates.size()}, {"expression",pred.expression},
                                    {"matches",pred.matches}, {"selectivity_pct",100.0 * pred.matches / fc}});
        predicates.push_back(std::move(pred));
    }
    std::ofstream(output / "predicates.json") << predicate_report.dump(2) << '\n';

    auto compressor = compass_iaa_filter::detail::make_hardware_job("compress");
    const size_t fid_bs = compass_iaa_filter::kDefaultFidBlockSizeBytes;
    const size_t tb_bs = compass_iaa_filter::kDefaultTbBlockSizeBytes;
    auto fid_comp = compass_iaa_filter::detail::compress_to_iaa_blocks(raw.fid_raw, fid_bs, compressor.get());
    auto tb_comp = compass_iaa_filter::detail::compress_to_iaa_blocks(raw.tb_raw, tb_bs, compressor.get());
    compressor.reset();
    UpsEngine shared;
    shared.fid_compressed = &fid_comp; shared.fid_block_size = fid_bs;
    shared.fid_num_blocks = fid_comp.block_count(); shared.fid_raw.resize(fid_comp.raw_size);
    shared.fid_block_state = std::make_unique<std::atomic<uint8_t>[]>(shared.fid_num_blocks);
    shared.tb_compressed = &tb_comp; shared.tb_block_size = tb_bs;
    shared.tb_num_blocks = tb_comp.block_count(); shared.tb_raw.resize(tb_comp.raw_size);
    shared.tb_block_state = std::make_unique<std::atomic<uint8_t>[]>(shared.tb_num_blocks);
    shared.reset_states();

    // Allocate/first-touch decoded destinations outside measurement, just as
    // for the cooperative buffer. Only readiness flags reset between runs.
    std::vector<LocalOverlay> local_overlays;
    if (include_uncoordinated) {
        local_overlays.reserve(nt);
        for (int tid = 0; tid < nt; ++tid) local_overlays.emplace_back(shared);
        for (int i = 0; i < nt; ++i)
            for (int j = 0; j < i; ++j)
                if (local_overlays[i].fid_raw.data() == local_overlays[j].fid_raw.data() ||
                    local_overlays[i].tb_raw.data() == local_overlays[j].tb_raw.data())
                    throw std::runtime_error("Uncoordinated destinations must not alias");
    }

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, cfg.at("graph").get<std::string>());
    if (index.getCurrentElementCount() != fc) throw std::runtime_error("Graph/FID count mismatch");
    index.setEf(ef);
    std::cout << "Loaded SIFT1M: nodes=" << fc << " dim=" << dim << " threads=" << nt
              << " queries/run=" << nq << " ef=" << ef << "\n" << std::flush;

    // Validate against the original traversal and exact filtered ground truth.
    References refs;
    std::ofstream recall_file(output / "reference_recall.csv");
    recall_file << "predicate_id,query_id,recall,k,result_count\n";
    pin_cpu(cfg.at("cpu_ids").at(0).get<int>());
    auto verify_job = compass_iaa_filter::detail::make_hardware_job("verify");
    uint64_t verify_retries = 0;
    for (int unique : counts) {
        for (int qid = 0; qid < nq; ++qid) {
            int pid = (qid % nt) % unique;
            if (refs.count({pid,qid})) continue;
            const auto& pred = predicates[pid];
            const float* query = qdata.values.data() + qid * dim;
            RawView view{raw,pred};
            CooperativeView coop{shared,pred,verify_job.get(),verify_retries};
            auto result = search_predicate(index, query, k, ef, view);
            raw.allowed_buckets = pred.buckets; raw.allowed_mask = pred.mask;
            auto original = search_ol(index, query, k, ef, raw);
            auto compressed = search_predicate(index, query, k, ef, coop);
            if (!same_labels(result,original) || !same_labels(result,compressed))
                throw std::runtime_error("Original/new/cooperative traversal mismatch");
            if (include_uncoordinated) {
                // A cold private cache checks the independent path for every
                // distinct reference pair; normal runs retain it for 4 queries.
                auto& local = local_overlays[0];
                local.reset();
                UncoordinatedView independent{local,shared,pred,verify_job.get(),verify_retries};
                auto uncoordinated = search_predicate(index, query, k, ef, independent);
                if (!same_labels(result, uncoordinated))
                    throw std::runtime_error("Uncoordinated traversal mismatch");
                for (size_t bid = 0; bid < local.fid_ready.size(); ++bid) {
                    if (!local.fid_ready[bid]) continue;
                    size_t begin = bid * fid_bs, end = begin + fid_comp.raw_block_sizes[bid];
                    if (!std::equal(local.fid_raw.begin()+begin,local.fid_raw.begin()+end,raw.fid_raw.begin()+begin))
                        throw std::runtime_error("Private FID decode mismatch");
                }
                for (size_t bid = 0; bid < local.tb_ready.size(); ++bid) {
                    if (!local.tb_ready[bid]) continue;
                    size_t begin = bid * tb_bs, end = begin + tb_comp.raw_block_sizes[bid];
                    if (!std::equal(local.tb_raw.begin()+begin,local.tb_raw.begin()+end,raw.tb_raw.begin()+begin))
                        throw std::runtime_error("Private TB decode mismatch");
                }
            }
            std::priority_queue<std::pair<float,hnswlib::labeltype>> heap;
            for (size_t nid = 0; nid < fc; ++nid) {
                if (!view.allow_result(nid)) continue;
                float distance = index.fstdistfunc_(query,index.getDataByInternalId(nid),index.dist_func_param_);
                if (heap.size() < static_cast<size_t>(k)) heap.emplace(distance,index.getExternalLabel(nid));
                else if (distance < heap.top().first) {
                    heap.pop(); heap.emplace(distance,index.getExternalLabel(nid));
                }
            }
            std::vector<hnswlib::labeltype> gt(heap.size());
            size_t pos = gt.size();
            while (!heap.empty()) { gt[--pos] = heap.top().second; heap.pop(); }
            double recall = compute_recall(gt,result,k);
            recall_file << pid << ',' << qid << ',' << recall << ',' << k << ',' << result.size() << '\n';
            refs.emplace(std::make_pair(pid,qid),Reference{std::move(result),recall});
        }
        std::cout << "Validated predicates=" << unique << " reference_pairs=" << refs.size() << '\n' << std::flush;
    }
    // Only READY blocks have been touched. Compare each complete decoded block.
    for (size_t bid = 0; bid < shared.fid_num_blocks; ++bid) {
        if (shared.fid_block_state[bid].load() != 2) continue;
        size_t begin = bid * fid_bs, end = begin + fid_comp.raw_block_sizes[bid];
        if (!std::equal(shared.fid_raw.begin()+begin, shared.fid_raw.begin()+end, raw.fid_raw.begin()+begin))
            throw std::runtime_error("Decoded FID differs from original");
    }
    for (size_t bid = 0; bid < shared.tb_num_blocks; ++bid) {
        if (shared.tb_block_state[bid].load() != 2) continue;
        size_t begin = bid * tb_bs, end = begin + tb_comp.raw_block_sizes[bid];
        if (!std::equal(shared.tb_raw.begin()+begin, shared.tb_raw.begin()+end, raw.tb_raw.begin()+begin))
            throw std::runtime_error("Decoded TB differs from original");
    }
    verify_job.reset();
    recall_file.close();

    std::ofstream results(output / "results.csv");
    results << "dataset,selectivity_pct,threads,unique_predicates,method,k,ef,queries_per_run,warmup_runs,measurement_runs,measured_queries,total_seconds,throughput_qps,mean_batch_qps,p50_us,p99_us,recall,iaa_queue_retries,mean_fid_blocks,mean_tb_blocks,label_mismatches\n";
    std::ofstream batches(output / "batches.csv");
    batches << "unique_predicates,method,run,queries,wall_seconds,qps,fid_blocks,tb_blocks,iaa_queue_retries\n";
    std::ofstream samples(output / "query_latencies.csv");
    samples << "unique_predicates,method,run,thread_id,predicate_id,query_id,latency_ns\n";
    results << std::setprecision(12); batches << std::setprecision(12);

    for (int unique : counts) {
        for (int run = 0; run < warmup; ++run) {
            for (auto mode : modes)
                run_batch(mode,unique,cfg,index,raw,shared,local_overlays,predicates,qdata.values,dim,refs);
        }
        std::vector<Aggregate> aggregates(methods.size());
        for (int run = 0; run < runs; ++run) {
            for (size_t order = 0; order < methods.size(); ++order) {
                size_t position = (run + order) % methods.size();
                const auto& method = methods[position];
                auto batch = run_batch(modes[position],unique,cfg,index,raw,shared,local_overlays,predicates,qdata.values,dim,refs);
                auto& aggregate = aggregates[position];
                aggregate.seconds += batch.seconds;
                aggregate.batch_qps_sum += nq / batch.seconds;
                aggregate.retries += batch.retries;
                aggregate.fid_blocks += batch.fid_blocks;
                aggregate.tb_blocks += batch.tb_blocks;
                batches << unique << ',' << method << ',' << run << ',' << nq << ',' << batch.seconds << ','
                        << nq/batch.seconds << ',' << batch.fid_blocks << ',' << batch.tb_blocks << ',' << batch.retries << '\n';
                for (const auto& sample : batch.samples) {
                    aggregate.latencies.push_back(sample.latency_ns);
                    samples << unique << ',' << method << ',' << run << ',' << sample.tid << ',' << sample.pid
                            << ',' << sample.qid << ',' << sample.latency_ns << '\n';
                }
            }
        }
        double recall = 0;
        for (int qid = 0; qid < nq; ++qid) recall += refs.at({(qid % nt) % unique,qid}).recall;
        recall /= nq;
        for (size_t position = 0; position < methods.size(); ++position) {
            auto& a = aggregates[position];
            const auto& method = methods[position];
            double throughput = a.latencies.size()/a.seconds;
            double p50 = percentile_us(a.latencies,0.50), p99 = percentile_us(a.latencies,0.99);
            results << "sift1m," << cfg.value("selectivity_pct", 1.0) /* Figure 17 */ << ',' << nt << ',' << unique << ',' << method << ',' << k << ',' << ef << ','
                    << nq << ',' << warmup << ',' << runs << ',' << a.latencies.size() << ',' << a.seconds << ','
                    << throughput << ',' << a.batch_qps_sum/runs << ',' << p50 << ',' << p99 << ',' << recall << ','
                    << a.retries << ',' << double(a.fid_blocks)/runs << ',' << double(a.tb_blocks)/runs << ",0\n";
            std::cout << "P=" << unique << ' ' << method << " QPS=" << throughput << " p50_us=" << p50
                      << " p99_us=" << p99 << " recall=" << recall << '\n' << std::flush;
        }
        results.flush(); batches.flush(); samples.flush();
    }
    json validation = {{"original_traversal_matches",true}, {"decoded_payloads_match",true},
                       {"concurrent_label_mismatches",0}, {"reference_pairs",refs.size()},
                       {"query_latency_definition","search start to completed result; no external queue wait"},
                       {"throughput_definition","queries / batch wall time, including thread creation, job initialization, barrier and join"},
                       {"percentile_definition","nearest rank over pooled measured query latencies"},
                       {"shared_state_scope","cooperative: attribute, across all predicates; reset before each run"},
                       {"methods",methods},
                       {"uncoordinated_cache_scope",include_uncoordinated ? "thread-private; reset before each run" : "not measured"},
                       {"uncoordinated_private_payloads_verified",include_uncoordinated},
                       {"uncoordinated_private_buffers_non_aliasing",include_uncoordinated},
                       {"uncoordinated_destination_bytes",include_uncoordinated ? nt*(fid_comp.raw_size+tb_comp.raw_size) : 0},
                       {"fid_block_bytes",fid_bs}, {"tb_block_bytes",tb_bs}};
    std::ofstream(output / "validation.json") << validation.dump(2) << '\n';
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            if (percentile_us({1000,2000,3000,4000},0.50) != 2.0 ||
                percentile_us({1000,2000,3000,4000},0.99) != 4.0)
                throw std::runtime_error("Percentile self-test failed");
            std::cout << "Percentile self-test passed\n";
            return 0;
        }
        if (argc != 3) throw std::runtime_error("Usage: predicate_scalability CONFIG.json NEW_OUTPUT_DIR");
        return run_experiment(argv[1],argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
