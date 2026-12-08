#pragma once

void verify_scan_bytes(const UpsOutputs& outputs, const OverlayOnlyEngine& raw) {
    for (const auto& scope : outputs.entries) {
        for (size_t bid = 0; bid < scope.size(); ++bid) {
            const auto& entry = *scope[bid];
            if (entry.state.load(std::memory_order_acquire) != 2) continue;
            size_t start = bid * outputs.storage.fid_block_size;
            size_t length = outputs.storage.fid_compressed->raw_block_sizes[bid];
            for (size_t i = 0; i < length; ++i) {
                bool match = entry.byte_per_element ? entry.bytes[i] != 0 : ((entry.bytes[i/8] >> (i%8)) & 1) != 0;
                if (match != (raw.fid_raw[start+i] == entry.key.equality_bucket))
                    throw std::runtime_error("Predicate-dependent FID output byte mismatch");
            }
        }
    }
}

json check_invalidation(ReapV3Engine& shared, const OverlayOnlyEngine& raw,
                        const std::vector<Predicate>& predicates) {
    UpsOutputs output(shared, 1);
    auto job = compass_iaa_filter::detail::make_hardware_job("invalidation validation");
    uint64_t retries = 0;
    output.reset(predicates, 1, false);
    UpsView first(shared, output, 0, predicates[0], job.get(), nullptr, retries);
    for (size_t i = 0; i < raw.fid_raw.size(); i += shared.fid_block_size) first.fid(i);
    verify_scan_bytes(output, raw);
    auto must_reject = [](auto&& operation) {
        bool rejected = false;
        try { operation(); } catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Unsafe FID reuse was not rejected");
    };
    UpsView wrong(shared, output, 0, predicates[1], job.get(), nullptr, retries);
    must_reject([&] { wrong.fid(0); });
    output.acquire(); must_reject([&] { output.reset(predicates, 1, false); }); output.release();
    auto changed = predicates; std::swap(changed[0], changed[1]);
    output.reset(changed, 1, false);
    UpsView second(shared, output, 0, changed[0], job.get(), nullptr, retries);
    for (size_t i = 0; i < raw.fid_raw.size(); i += shared.fid_block_size) second.fid(i);
    verify_scan_bytes(output, raw);
    ++output.data_generation;
    must_reject([&] { second.fid(0); });
    output.reset(changed, 1, false); second.fid(0); verify_scan_bytes(output, raw);
    output.entries[0][0]->state.store(3, std::memory_order_release);
    must_reject([&] { second.fid(0); });
    output.reset(predicates, 1, false); first.fid(0); verify_scan_bytes(output, raw);
    output.entries[0][0]->state.store(1, std::memory_order_release);
    must_reject([&] { output.reset(predicates, 1, false); });
    output.entries[0][0]->state.store(0, std::memory_order_release);
    return {{"predicate_key_mismatch_rejected",true}, {"generation_mismatch_rejected",true},
            {"active_reader_invalidation_rejected",true}, {"inflight_invalidation_rejected",true},
            {"failed_owner_rejected",true}, {"changed_predicate_recomputed_and_verified",true},
            {"epoch_reset_prevents_stale_byte_reads",true}};
}

// Generated verbatim setup from the original benchmark: source paths come from
// config, compressed blocks and baseline buffers keep the original geometry.
#include "review_setup.inc"
    pin_cpu(cfg.at("cpu_ids").at(0).get<int>());
    using Gold = std::map<std::pair<int,int>, std::vector<hnswlib::labeltype>>;
    Gold gold;
    for (int unique : counts) {
        for (int qid = 0; qid < nq; ++qid) {
            int pid = (qid % nt) % unique;
            if (gold.count({pid,qid})) continue;
            const auto& pred = predicates[pid];
            const float* query = qdata.values.data() + qid * dim;
            std::priority_queue<std::pair<float,hnswlib::labeltype>> heap;
            for (size_t nid = 0; nid < fc; ++nid) {
                if (!pred.buckets.test(raw.fid_raw[nid])) continue;
                float d = index.fstdistfunc_(query, index.getDataByInternalId(nid), index.dist_func_param_);
                auto item = std::make_pair(d, index.getExternalLabel(nid));
                if (heap.size() < size_t(k)) heap.push(item);
                else if (item < heap.top()) { heap.pop(); heap.push(item); }
            }
            std::vector<hnswlib::labeltype> ids(heap.size());
            size_t at = ids.size();
            while (!heap.empty()) { ids[--at] = heap.top().second; heap.pop(); }
            gold.emplace(std::make_pair(pid,qid), std::move(ids));
        }
    }
    std::ofstream gt_file(output / "ground_truth.csv");
    gt_file << "predicate_id,query_id,rank,external_id\n";
    for (const auto& [key, ids] : gold)
        for (size_t i = 0; i < ids.size(); ++i) gt_file << key.first << ',' << key.second << ',' << i << ',' << ids[i] << '\n';
    gt_file.close();
    std::cout << "Independent filtered exact GT pairs=" << gold.size() << '\n' << std::flush;

    std::ofstream tuning(output / "ef_search_tuning.csv");
    tuning << "unique_predicates,efSearch,recall_at_10\n"; tuning << std::setprecision(17);
    std::map<int,References> reference_by_count;
    std::map<int,int> selected_ef;
    json selection = json::array();
    const double minimum = cfg.value("recall_min",0.955), maximum = cfg.value("recall_max",0.970);
    for (int unique : counts) {
        std::map<int,double> measured;
        auto evaluate = [&](int value) {
            if (measured.count(value)) return measured.at(value);
            double recall = 0;
            for (int qid = 0; qid < nq; ++qid) {
                int pid = (qid % nt) % unique;
                RawView view{raw,predicates[pid]};
                auto result = search_predicate(index,qdata.values.data()+qid*dim,k,value,view);
                recall += compute_recall(gold.at({pid,qid}),result,k);
            }
            recall /= nq; measured[value] = recall;
            tuning << unique << ',' << value << ',' << recall << '\n'; tuning.flush();
            return recall;
        };
        for (int value : {10,16,24,32,48,64,96,128,192,300}) evaluate(value);
        const double target = (minimum+maximum)/2;
        int lower = 10, upper = 300;
        for (const auto& [value,recall] : measured) {
            if (recall < target) lower = value;
            else { upper = value; break; }
        }
        if (upper < lower) std::swap(upper,lower);
        for (int value = lower; value <= upper; ++value) evaluate(value);
        int chosen = -1; double error = 2;
        for (const auto& [value,recall] : measured) {
            if (recall >= minimum && recall <= maximum && std::abs(recall-target) < error) {
                error = std::abs(recall-target); chosen = value;
            }
        }
        if (chosen < 0) throw std::runtime_error("No efSearch within approved recall interval for P="+std::to_string(unique));
        selected_ef[unique] = chosen;
        for (int qid = 0; qid < nq; ++qid) {
            int pid = (qid % nt) % unique;
            RawView view{raw,predicates[pid]};
            auto result = search_predicate(index,qdata.values.data()+qid*dim,k,chosen,view);
            raw.allowed_buckets = predicates[pid].buckets; raw.allowed_mask = predicates[pid].mask;
            auto original = search_ol(index,qdata.values.data()+qid*dim,k,chosen,raw);
            if (!same_labels(result,original)) throw std::runtime_error("Original traversal mismatch");
            auto recall = compute_recall(gold.at({pid,qid}),result,k);
            reference_by_count[unique].emplace(std::make_pair(pid,qid),Reference{std::move(result),recall});
        }
        selection.push_back({{"unique_predicates",unique},{"efSearch",chosen},{"recall_at_10",measured[chosen]}});
        std::cout << "SELECTED P=" << unique << " ef=" << chosen << " recall=" << measured[chosen] << '\n' << std::flush;
    }
    tuning.close();
    std::ofstream(output / "selection.json") << selection.dump(2) << '\n';
    if (cfg.value("tune_only",false)) return 0;
    auto safety = check_invalidation(shared,raw,predicates);
    std::cout << "Predicate output key/invalidation checks passed\n" << std::flush;
    std::ofstream(output / "invalidation_validation.json") << safety.dump(2) << '\n';

    std::ofstream reference_file(output / "reference_results.csv");
    reference_file << "unique_predicates,predicate_id,query_id,rank,external_id,recall_at_10\n";
    reference_file << std::setprecision(17);
    for (const auto& [unique,refs] : reference_by_count)
        for (const auto& [pair,ref] : refs)
            for (size_t rank = 0; rank < ref.result.size(); ++rank)
                reference_file << unique << ',' << pair.first << ',' << pair.second << ',' << rank << ','
                               << ref.result[rank].second << ',' << ref.recall << '\n';
    reference_file.close();
    std::ofstream batches(output / "batches.csv"), queries(output / "query_latencies.csv"), jobs(output / "jobs.csv");
    batches << "unique_predicates,method,run,efSearch,queries,wall_seconds,qps,recall_at_10,fid_blocks,tb_blocks,iaa_queue_retries,"
               "search_window_ns,pending_union_ns,pending_sum_ns,max_pending,submission_ns,busy_retry_ns,compressed_input_bytes,"
               "produced_output_bytes,hardware_jobs,shared_wait_ns,shared_waits,ready_hits,"
               "fid_output_reserved_bytes,tb_output_reserved_bytes,fid_output_valid_bytes,tb_output_valid_bytes,cache_state_bytes\n";
    queries << "unique_predicates,method,run,thread_id,predicate_id,query_id,latency_ns,topk_ids\n";
    jobs << "unique_predicates,method,run,thread_id,predicate_id,query_id,operation,requested_ns,accepted_ns,done_ns,"
            "busy_retry_ns,retries,compressed_bytes,output_capacity,output_bytes\n";
    batches << std::setprecision(17);
    uint64_t measured_queries = 0, validated_scan_bytes = 0;
    for (int unique : counts) {
        json current = cfg; current["ef"] = selected_ef.at(unique);
        const auto& refs = reference_by_count.at(unique);
        UpsOutputs ups_shared(shared, unique), ups_private(shared, nt);
        auto outputs_for = [&](SearchMode mode) -> UpsOutputs* {
            if (mode == SearchMode::UpsShared) return &ups_shared;
            if (mode == SearchMode::UpsPrivate) return &ups_private;
            return nullptr;
        };
        // One checked concurrent run before warmups, including every decoded
        // predicate-dependent output byte. Final runs still check all top-k IDs.
        for (auto mode : modes) {
            auto* outputs = outputs_for(mode);
            std::cout << "Concurrent validation P=" << unique << " mode=" << static_cast<int>(mode) << '\n' << std::flush;
            run_batch(mode,unique,current,index,raw,shared,local_overlays,predicates,qdata.values,dim,refs,outputs);
            if (outputs) { verify_scan_bytes(*outputs,raw); validated_scan_bytes += outputs->reserved_bytes; }
        }
        for (int warm = 0; warm < warmup; ++warm)
            for (auto mode : modes)
                run_batch(mode,unique,current,index,raw,shared,local_overlays,predicates,qdata.values,dim,refs,outputs_for(mode));
        for (int repeat = 0; repeat < runs; ++repeat) {
            for (size_t offset = 0; offset < modes.size(); ++offset) {
                size_t mi = (repeat+offset) % modes.size(); auto mode = modes[mi]; const auto& method = methods[mi];
                auto* ups = outputs_for(mode);
                auto batch = run_batch(mode,unique,current,index,raw,shared,local_overlays,predicates,qdata.values,dim,refs,ups);
                const auto& activity = batch.activity;
                uint64_t waits = 0, wait_ns = 0, hits = 0;
                for (size_t tid = 0; tid < batch.telemetry.size(); ++tid) {
                    const auto& worker = batch.telemetry[tid];
                    waits += worker.shared_waits; wait_ns += worker.shared_wait_ns; hits += worker.ready_hits;
                    for (const auto& j : worker.jobs)
                        jobs << unique << ',' << method << ',' << repeat << ',' << tid << ',' << j.predicate << ',' << j.query << ','
                             << j.operation << ',' << j.requested << ',' << j.accepted << ',' << j.done << ',' << j.busy_retry_ns << ','
                             << j.retries << ',' << j.compressed_bytes << ',' << j.output_capacity << ',' << j.output_bytes << '\n';
                }
                uint64_t fid_reserved = 0, tb_reserved = 0, states = 0, fid_valid = 0, tb_valid = 0;
                if (ups) {
                    fid_reserved = ups->reserved_bytes; tb_reserved = tb_comp.raw_size; fid_valid = batch.fid_output_bytes;
                    states = ups->entries.size()*shared.fid_num_blocks*sizeof(FidOutput) + shared.tb_num_blocks*sizeof(std::atomic<uint8_t>);
                } else if (mode != SearchMode::OverlayOnly) {
                    size_t scopes = mode == SearchMode::Cooperative ? 1 : nt;
                    fid_reserved = scopes*fid_comp.raw_size; tb_reserved = scopes*tb_comp.raw_size;
                    states = scopes*(shared.fid_num_blocks+shared.tb_num_blocks);
                    if (mode == SearchMode::Cooperative) {
                        for (size_t bid = 0; bid < shared.fid_num_blocks; ++bid)
                            if (shared.fid_block_state[bid].load() == 2) fid_valid += fid_comp.raw_block_sizes[bid];
                    } else {
                        for (const auto& local : local_overlays) {
                            for (size_t bid = 0; bid < shared.fid_num_blocks; ++bid)
                                if (local.fid_ready[bid]) fid_valid += fid_comp.raw_block_sizes[bid];
                            for (size_t bid = 0; bid < shared.tb_num_blocks; ++bid)
                                if (local.tb_ready[bid]) tb_valid += tb_comp.raw_block_sizes[bid];
                        }
                    }
                }
                if (ups || mode == SearchMode::Cooperative)
                    for (size_t bid = 0; bid < shared.tb_num_blocks; ++bid)
                        if (shared.tb_block_state[bid].load() == 2) tb_valid += tb_comp.raw_block_sizes[bid];
                double recall = 0; for (const auto& [_,ref] : refs) recall += ref.recall; recall /= nq;
                batches << unique << ',' << method << ',' << repeat << ',' << selected_ef[unique] << ',' << nq << ','
                        << batch.seconds << ',' << nq/batch.seconds << ',' << recall << ',' << batch.fid_blocks << ','
                        << batch.tb_blocks << ',' << batch.retries << ',' << activity.window_ns << ',' << activity.pending_union_ns << ','
                        << activity.pending_sum_ns << ',' << activity.max_pending << ',' << activity.submit_ns << ',' << activity.busy_retry_ns << ','
                        << activity.input_bytes << ',' << activity.output_bytes << ',' << activity.jobs << ',' << wait_ns << ',' << waits << ','
                        << hits << ',' << fid_reserved << ',' << tb_reserved << ',' << fid_valid << ',' << tb_valid << ',' << states << '\n';
                for (const auto& s : batch.samples) {
                    queries << unique << ',' << method << ',' << repeat << ',' << s.tid << ',' << s.pid << ',' << s.qid << ',' << s.latency_ns << ',';
                    for (size_t rank = 0; rank < s.ids.size(); ++rank) queries << (rank ? ";" : "") << s.ids[rank];
                    queries << '\n';
                }
                measured_queries += batch.samples.size();
            }
            if ((repeat+1)%20 == 0 || repeat+1 == runs)
                std::cout << "P=" << unique << " completed " << repeat+1 << '/' << runs << " repeats for " << modes.size() << " methods\n" << std::flush;
        }
        batches.flush(); queries.flush(); jobs.flush();
    }
    json validation = {{"all_checks_passed",true},{"concurrent_label_mismatches",0},
        {"measured_queries",measured_queries},{"original_traversal_matches",true},
        {"predicate_dependent_fid_outputs_verified",true},{"scan_reserved_bytes_validated",validated_scan_bytes},
        {"cache_safety",safety},{"fid_block_bytes",fid_bs},{"tb_block_bytes",tb_bs},
        {"tb_output_scope","raw TB shared across predicates for UPS variants"},
        {"ups_scheduler","existing common on-demand traversal; one synchronous outstanding job per worker"},
        {"utilization_definition","host observed accepted-to-completion interval union / active search window; not engine busy percentage"},
        {"queue_definition","QPL busy retries, host retry duration, and observed outstanding requests; not internal WQ residence"}};
    std::ofstream(output / "validation.json") << validation.dump(2) << '\n';
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: predicate_scalability_review CONFIG.json NEW_OUTPUT_DIR");
        return run_review_experiment(argv[1],argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n'; return 1;
    }
}
