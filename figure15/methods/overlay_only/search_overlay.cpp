#include "energy_probe.hpp"
// Standalone runner adapted from graph_filter_exp/examples/cpp/search_alg.cpp.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <unordered_set>
#include "include/predicate.hpp"
#include "hnswlib/hnswlib.h"
#include "hnswlib/parallel_utils.h"

using namespace overlay_only;
template<class Distance>
using Index = hnswlib::HierarchicalNSW<Distance>;

static bool check_inputs(const Json& c) {
    bool ok = true;
    GraphInfo graph{};
    VecInfo queries{};
    auto check = [&](const std::string& name, auto fn) {
        try { fn(); std::cout << "OK: " << name << '\n'; }
        catch (const std::exception& e) { ok = false; std::cerr << "ERROR: " << name << ": " << e.what() << '\n'; }
    };
    check("graph", [&] {
        graph = inspect_graph(c.at("graph").get<std::string>());
        const auto expected = c.value("expected_nodes", std::size_t{0});
        if (expected && graph.nodes != expected) throw std::runtime_error("Graph differs from expected_nodes");
    });
    check("queries", [&] {
        queries = inspect_vecs(c.at("queries").get<std::string>(), c.at("query_format") == "bvecs" ? 1 : 4);
        const std::size_t width = c.at("vector_type") == "uint8" ? 1 : 4;
        if (graph.nodes && queries.dim * width != graph.vector_bytes()) throw std::runtime_error("Query/index dimensions or vector_type differ");
        if (width == 1 && queries.dim > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 65025)
            throw std::runtime_error("uint8 L2 distance would overflow int");
    });
    const auto nodes = graph.nodes ? graph.nodes : c.value("expected_nodes", std::size_t{0});
    std::set<std::string> overlays;
    for (const auto& condition : c.at("conditions"))
        for (const auto& leaf : predicate_leaves(condition)) overlays.insert(leaf.at("overlay").get<std::string>());
    for (const auto& name : overlays) {
        const auto& paths = c.at("overlays").at(name);
        check("FID " + name, [&] { inspect_overlay(paths.at("fid").get<std::string>(), 1, nodes); });
        check("TB " + name, [&] { inspect_overlay(paths.at("tb").get<std::string>(), 32, nodes); });
        if (paths.contains("numeric"))
            check("payload " + name, [&] { open_input(paths.at("numeric").at("payload").get<std::string>()); });
    }
    for (const auto& condition : c.at("conditions")) {
        if (condition.at("ground_truth_source") == "payload_by_label")
            check("GT payload " + condition.at("name").get<std::string>(), [&] {
                open_input(condition.at("ground_truth_payload").get<std::string>());
            });
        if (condition.at("ground_truth_mode") == "compute") continue;
        check("GT " + condition.at("name").get<std::string>(), [&] {
            const auto gt = inspect_vecs(condition.at("ground_truth").get<std::string>(), 4);
            const auto limit = c.at("num_queries").get<std::size_t>();
            const auto n = limit ? std::min(limit, queries.rows) : queries.rows;
            if (gt.rows < n || gt.dim < c.at("k").get<std::size_t>())
                throw std::runtime_error("Ground truth has too few rows or neighbors");
        });
    }
    return ok;
}

// Same exact L2 oracle and tie handling as COMPASS build_enns_heap. This
// candidate list is used only for recall; traversal reads the raw arrays.
template<class Distance, class Value>
static std::unordered_set<hnswlib::labeltype> compute_gt_query(
        const Index<Distance>& index, const Value* query, std::size_t k,
        const std::vector<hnswlib::tableint>& candidates) {
    std::priority_queue<std::pair<Distance, hnswlib::labeltype>> heap;
    for (auto id : candidates) {
        const auto distance = index.fstdistfunc_(query, index.getDataByInternalId(id), index.dist_func_param_);
        if (heap.size() < k) heap.emplace(distance, index.getExternalLabel(id));
        else if (distance < heap.top().first) {
            heap.pop();
            heap.emplace(distance, index.getExternalLabel(id));
        }
    }
    std::unordered_set<hnswlib::labeltype> result;
    while (!heap.empty()) { result.insert(heap.top().second); heap.pop(); }
    if (result.empty()) throw std::runtime_error("Empty ground truth");
    return result;
}

template<class Distance, class Value>
static std::vector<std::pair<Distance, hnswlib::labeltype>> search_sorted(
        const Index<Distance>& index, const Value* query, std::size_t k) {
    auto heap = index.searchKnn(query, k);
    std::vector<std::pair<Distance, hnswlib::labeltype>> result(heap.size());
    auto position = result.size();
    while (!heap.empty()) { result[--position] = heap.top(); heap.pop(); }
    return result;
}

// Validate label space and filter agreement before recording a benchmark. This
// catches accidental FID/GT pairing (e.g. a one-group FID with 256-group GT).
template<class Distance>
static std::vector<std::unordered_set<hnswlib::labeltype>> prepare_gt(
        const Matrix<std::int32_t>& gt, const Index<Distance>& index, const RawOverlay& overlay,
        std::size_t queries, std::size_t k) {
    std::vector<std::unordered_set<hnswlib::labeltype>> expected(queries);
    for (std::size_t q = 0; q < queries; ++q) {
        for (std::size_t j = 0; j < k; ++j) {
            const auto label = gt.row(q)[j];
            if (label < 0) continue;  // -1 padding for predicates with < k points
            hnswlib::tableint internal = 0;
            if (!index.findInternalLabel(static_cast<hnswlib::labeltype>(label), internal) || !overlay.matches(internal) || index.isMarkedDeleted(internal))
                throw std::runtime_error("GT label " + std::to_string(label) + " (query " + std::to_string(q) +
                    ") does not satisfy this graph/FID condition; check paired inputs and internal-ID ordering");
            if (!expected[q].insert(label).second) throw std::runtime_error("Duplicate label in top-k ground truth");
        }
        if (expected[q].empty()) throw std::runtime_error("Empty ground truth for query " + std::to_string(q));
    }
    return expected;
}

template<class Distance, class Value>
static int run_index(Options options, const Matrix<Value>& queries, hnswlib::SpaceInterface<Distance>& space) {
    auto& c = options.config;
    fs::path sidecar = options.output.string() + ".config.json";
    const bool compass_timing = c.at("timing_mode") == "compass_per_query";
    const fs::path per_query_path = options.output.string() + ".queries.csv";
    if (fs::exists(options.output) || fs::exists(sidecar) || (compass_timing && fs::exists(per_query_path)))
        throw std::runtime_error("Output already exists; choose a new --output path");
    if (!options.output.parent_path().empty()) fs::create_directories(options.output.parent_path());

    const auto graph_info = inspect_graph(c.at("graph").get<std::string>());
    std::cout << "Loading graph: " << c.at("graph") << "; nodes=" << graph_info.nodes << "; dim=" << queries.dim << std::endl;
    // The graph already holds base vectors; do not read base.fvecs/bigann_base.
    Index<Distance> index(&space);
    if (c.at("index_load_mode") == "mmap_readonly")
        index.loadIndexReadOnly(c.at("graph").get<std::string>(), &space);
    else
        index.loadIndex(c.at("graph").get<std::string>(), &space, graph_info.nodes);
    const auto k = c.at("k").get<std::size_t>();
    const auto threads = c.at("threads").get<std::size_t>();
    const auto repeats = c.at("repeats").get<std::size_t>();
    const auto warmup = std::min(queries.rows, c.at("warmup_queries").get<std::size_t>());
    c["actual_warmup_queries_per_ef"] = warmup;
    c["timing_description"] = compass_timing ?
        "Sum of individual search latencies including sorted result conversion; exact GT after each search, outside timer" :
        "Wall time of the complete parallel search batch";
    // Initialize a visited array for every search thread outside the timer.
    std::vector<hnswlib::VisitedList*> visited;
    for (std::size_t t = 0; t < threads; ++t) visited.push_back(index.visited_list_pool_->getFreeVisitedList());
    for (auto* list : visited) index.visited_list_pool_->releaseVisitedList(list);
    c["actual_num_queries"] = queries.rows;
    c["actual_graph_nodes"] = graph_info.nodes;
    c["actual_graph_m"] = graph_info.m;
    c["actual_graph_ef_construction"] = graph_info.ef_construction;
    c["mode"] = "raw_fid_tb_row_major";
    c["entry_point_policy"] = "traversal_only_as_in_source_overlay";
    c["run_status"] = "running";
    c["source_config"] = options.config_path.string();
    c["compiler"] = __VERSION__;
    c["build_time"] = std::string(__DATE__) + " " + __TIME__;
#if defined(USE_AVX512)
    c["compiled_simd"] = "AVX512";
#elif defined(USE_AVX)
    c["compiled_simd"] = "AVX";
#elif defined(USE_SSE)
    c["compiled_simd"] = "SSE";
#else
    c["compiled_simd"] = "scalar";
#endif
    {
        std::ofstream out(sidecar);
        if (!out) throw std::runtime_error("Cannot write effective configuration");
        out << c.dump(2) << '\n';
    }
    std::ofstream csv(options.output);
    if (!csv) throw std::runtime_error("Cannot open CSV output");
    csv << "dataset,condition,overlay,groups,k,ef_search,threads,queries,repeat,seconds,qps,recall,mean_results,overlay_bytes\n";
    csv << std::setprecision(12);
    std::ofstream per_query;
    if (compass_timing) {
        per_query.open(per_query_path);
        if (!per_query) throw std::runtime_error("Cannot write per-query audit");
        per_query << "condition,ef_search,repeat,query_id,search_ns,recall,result_labels,exact_labels\n" << std::setprecision(12);
    }
    RawOverlay overlay;
    std::string loaded_overlay;
    // Conditions sharing an overlay reuse the same N FIDs and N*32 TB bytes.
    for (auto& condition : c.at("conditions")) {
        const auto name = condition.at("name").get<std::string>();
        const bool simple = !condition.contains("predicates") && !condition.contains("range");
        const auto overlay_name = condition.contains("predicates") ? condition.at("predicates").dump() : condition.at("overlay").get<std::string>();
        if (!simple || overlay_name != loaded_overlay) {
            index.setOverlay(nullptr);
            overlay = RawOverlay{};  // free the previous attribute before loading another
            std::cout << "Loading raw FID/TB: " << overlay_name << std::endl;
            overlay = load_condition(c, condition, graph_info.nodes);
            loaded_overlay = simple ? overlay_name : std::string();
        }
        if (simple) overlay.select(condition.at("groups").get<std::vector<int>>());
        std::size_t match_count = 0;
        std::size_t matched_fid_without_tb = 0;
        const bool payload_gt = condition.at("ground_truth_source") == "payload_by_label";
        const auto payload_matches = payload_gt ? load_gt_payload_matches(condition, graph_info.nodes) : std::vector<bool>{};
        std::size_t search_gt_membership_differences = 0;
        std::vector<hnswlib::tableint> filtered_candidates;
        for (std::size_t i = 0; i < graph_info.nodes; ++i) {
            const bool search_match = overlay.matches(i);
            const bool gt_match = payload_gt ? payload_matches.at(index.getExternalLabel(i)) : search_match;
            if (gt_match && !index.isMarkedDeleted(i)) filtered_candidates.push_back(i);
            search_gt_membership_differences += search_match != gt_match;
            if (!search_match) continue;
            ++match_count;
            if (overlay.stop_on_ef_count || overlay.tb_only_traversal)
                matched_fid_without_tb += !overlay.tb_matches(i);
        }
        if (overlay.stop_on_ef_count || overlay.tb_only_traversal) {
            condition["matched_fid_without_tb"] = matched_fid_without_tb;
            if (matched_fid_without_tb)
                throw std::runtime_error("Original COMPASS uses TB-only traversal; selected FID nodes without TB bits would change its semantics");
        }
        condition["actual_match_count"] = match_count;
        condition["actual_ground_truth_match_count"] = filtered_candidates.size();
        condition["search_gt_membership_differences"] = search_gt_membership_differences;
        condition["actual_selectivity"] = static_cast<double>(match_count) / graph_info.nodes;
        condition["overlay_bytes"] = overlay.bytes();
        if (condition.contains("expected_match_count") && match_count != condition.at("expected_match_count").get<std::size_t>())
            throw std::runtime_error("Actual matching node count differs from the configured condition");
        if (condition.contains("selectivity") && match_count != static_cast<std::size_t>(
                std::llround(condition.at("selectivity").get<double>() * graph_info.nodes)))
            throw std::runtime_error("Actual FID selectivity differs from the configured condition");
        std::cout << name << " matching nodes=" << match_count << '/' << graph_info.nodes << std::endl;
        index.setOverlay(&overlay);
        const bool compute_gt = condition.at("ground_truth_mode") == "compute";
        std::vector<std::unordered_set<hnswlib::labeltype>> expected(queries.rows);
        if (!compute_gt) {
            const auto gt = read_vecs<std::int32_t>(condition.at("ground_truth").get<std::string>(), queries.rows);
            expected = prepare_gt(gt, index, overlay, queries.rows, k);
        } else if (!compass_timing) {
            for (std::size_t q = 0; q < queries.rows; ++q)
                expected[q] = compute_gt_query(index, queries.row(q), k, filtered_candidates);
        }
        const auto missing = std::numeric_limits<hnswlib::labeltype>::max();
        if (queries.rows > std::numeric_limits<std::size_t>::max() / k) throw std::runtime_error("Result size overflow");
        std::vector<hnswlib::labeltype> results(queries.rows * k, missing);
        for (auto ef : condition.value("ef_search", c.at("ef_search")).get<std::vector<std::size_t>>()) {
            index.setEf(ef);
            ParallelFor(0, warmup, threads, [&](std::size_t q, std::size_t) {
                if (compass_timing) (void)search_sorted(index, queries.row(q), k);
                else (void)index.searchKnn(queries.row(q), k);
            });
            for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
                std::fill(results.begin(), results.end(), missing);
                double seconds = 0;
                std::vector<std::uint64_t> search_ns(queries.rows);
                if (compass_timing) {
                    for (std::size_t q = 0; q < queries.rows; ++q) {
                        ENERGY_PROBE_BEGIN();
                        const auto begin = std::chrono::steady_clock::now();
                        const auto found = search_sorted(index, queries.row(q), k);
                        const auto end = std::chrono::steady_clock::now();
                        ENERGY_PROBE_END();
                        search_ns[q] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
                        seconds += static_cast<double>(search_ns[q]) * 1e-9;
                        // Preserve COMPASS cache-touch order: exact scan follows
                        // each timed query, before the next measured search.
                        if (compute_gt) expected[q] = compute_gt_query(index, queries.row(q), k, filtered_candidates);
                        for (std::size_t j = 0; j < found.size(); ++j) results[q * k + j] = found[j].second;
                    }
                } else {
                    const auto begin = std::chrono::steady_clock::now();
                    ParallelFor(0, queries.rows, threads, [&](std::size_t q, std::size_t) {
                        auto found = index.searchKnn(queries.row(q), k);
                        std::size_t j = 0;
                        while (!found.empty()) {
                            results[q * k + j++] = found.top().second;
                            found.pop();
                        }
                    });
                    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                }
                if (seconds <= 0) throw std::runtime_error("Invalid measured duration");
                double recall = 0;
                std::size_t returned = 0;
                for (std::size_t q = 0; q < queries.rows; ++q) {
                    std::size_t hits = 0;
                    std::vector<hnswlib::labeltype> labels;
                    for (std::size_t j = 0; j < k; ++j) {
                        const auto label = results[q * k + j];
                        if (label == missing) continue;
                        ++returned;
                        labels.push_back(label);
                        hnswlib::tableint internal = 0;
                        if (!index.findInternalLabel(label, internal) || !overlay.matches(internal))
                            throw std::runtime_error("Search returned a label outside the requested FID condition");
                        hits += expected[q].count(label);
                    }
                    recall += static_cast<double>(hits) / expected[q].size();
                    if (compass_timing) {
                        std::vector<hnswlib::labeltype> exact(expected[q].begin(), expected[q].end());
                        std::sort(exact.begin(), exact.end());
                        per_query << csv_field(name) << ',' << ef << ',' << repeat << ',' << q << ',' << search_ns[q]
                            << ',' << static_cast<double>(hits) / expected[q].size() << ',' << csv_field(Json(labels).dump())
                            << ',' << csv_field(Json(exact).dump()) << '\n';
                    }
                }
                recall /= queries.rows;
                csv << csv_field(c.at("dataset").get<std::string>()) << ',' << csv_field(name) << ',' << csv_field(overlay_name)
                    << ',' << csv_field(condition.contains("predicates") ? condition.at("predicates").dump() : condition.at("groups").dump())
                    << ',' << k << ',' << ef << ',' << threads << ',' << queries.rows
                    << ',' << repeat << ',' << seconds << ',' << queries.rows / seconds << ',' << recall
                    << ',' << static_cast<double>(returned) / queries.rows << ',' << overlay.bytes() << '\n';
                csv.flush();
                std::cout << name << " ef=" << ef << " repeat=" << repeat << " QPS=" << queries.rows / seconds
                    << " recall@" << k << '=' << recall << std::endl;
            }
        }
    }
    index.setOverlay(nullptr);
    c["run_status"] = "complete";
    {
        std::ofstream out(sidecar);
        if (!out) throw std::runtime_error("Cannot finalize effective configuration");
        out << c.dump(2) << '\n';
    }
    std::cout << "Saved " << options.output << '\n';
    return 0;
}

static int run(Options options) {
    const auto& c = options.config;
    if (!check_inputs(c)) return 2;
    if (options.check) return 0;
    const auto limit = c.at("num_queries").get<std::size_t>();
    const auto path = c.at("queries").get<std::string>();
    if (c.at("vector_type") == "uint8") {
        const auto queries = read_vecs<std::uint8_t>(path, limit);
        hnswlib::L2SpaceI space(queries.dim);
        return run_index<int>(std::move(options), queries, space);
    }
    const auto queries = read_queries(path, c.at("query_format").get<std::string>(), limit);
    hnswlib::L2Space space(queries.dim);
    return run_index<float>(std::move(options), queries, space);
}

int main(int argc, char** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) { help(); return argc == 1 ? 1 : 0; }
        return run(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
