#include "decomposition.h"
#include "../../../hnswlib/filter_search_hnswlib/hnswlib.h"
#include "../../../hnswlib/filter_search_iaa/compass_iaa_filter.h"

#include "../energy_utils.h"
#include "../filter_expr.h"
#include "../io_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using filter_search_io::DenseVectors;
using filter_search_io::IndexFileInfo;
using filter_search_io::MetadataTable;
using filter_search_io::VecFileInfo;

namespace {

constexpr bool kMeasureInSearchStats = true;


struct Args {
    std::string dataset_type;
    std::string graph_path;
    std::string query_path;
    std::string filter_expression;
    std::string fidtb_manifest;

    int k = 0;
    int ef = -1;
    int num_queries = -1;
    size_t fid_block_size_bytes = compass_iaa_filter::kDefaultFidBlockSizeBytes;
    size_t tb_block_size_bytes = compass_iaa_filter::kDefaultTbBlockSizeBytes;

    // Metadata source for ENNS ground-truth filtering.
    std::string payload_jsonl;
    std::string metadata_csv;
    std::string id_column = "id";

    std::string topk_out;
    std::string per_query_out;
    std::string summary_out;
    std::string decomposition_out;
};

struct FilteredCandidate {
    hnswlib::tableint internal_id = 0;
    hnswlib::labeltype label = 0;
};

struct QueryMetrics {
    size_t qid = 0;
    double recall_at_k = 0.0;
    size_t enns_size = 0;
    size_t anns_size = 0;
    uint64_t filter_time_ns = 0;
    uint64_t search_time_ns = 0;

    uint64_t iaa_decompress_time_ns = 0;
    uint64_t fid_blocks_decompressed = 0;
    uint64_t tb_blocks_decompressed = 0;
    uint64_t fid_cache_hits = 0;
    uint64_t tb_cache_hits = 0;
    uint64_t tb_predicate_blocks_touched = 0;
    uint64_t tb_predicate_output_bytes = 0;
};

struct RunStats {
    size_t query_count = 0;

    uint64_t search_loop_time_ns = 0;
    uint64_t filter_eval_calls = 0;
    uint64_t filter_eval_time_ns = 0;

    uint64_t filter_time_total_ns = 0;
    uint64_t search_time_total_ns = 0;
    double search_energy_joules = 0.0;
    size_t energy_queries_measured = 0;
    size_t energy_read_failures = 0;
    std::string energy_measurement_status = "unavailable";
    std::string energy_measurement_detail;

    uint64_t iaa_decompress_time_ns = 0;
    uint64_t fid_blocks_decompressed = 0;
    uint64_t tb_blocks_decompressed = 0;
    uint64_t fid_cache_hits = 0;
    uint64_t tb_cache_hits = 0;
    uint64_t tb_predicate_blocks_touched = 0;
    uint64_t tb_predicate_output_bytes = 0;
    uint64_t fid_bytes_decompressed = 0;
    uint64_t tb_bytes_decompressed = 0;
    uint64_t fid_ready_candidates = 0;
    uint64_t deferred_retry_rounds = 0;
    uint64_t fid_jobs_submitted = 0;
    uint64_t tb_jobs_submitted = 0;
    uint64_t job_poll_calls = 0;
    uint64_t job_poll_ready = 0;
    uint64_t job_wait_calls = 0;
    uint64_t deferred_max_pending = 0;
    uint64_t tb_prefetch_wait_ns = 0;
    uint64_t frontier_empty_wait_ns = 0;
    uint64_t early_stop_wait_ns = 0;
    uint64_t deferred_drain_wait_ns = 0;
    uint64_t tb_submit_time_ns = 0;
    uint64_t tb_wait_time_ns = 0;
    uint64_t fid_submit_time_ns = 0;
    uint64_t fid_wait_time_ns = 0;

    size_t returned_results = 0;
    size_t selectivity_count = 0;
    size_t total_elements = 0;
    double selectivity_ratio = 0.0;

    double recall_sum = 0.0;
    double average_recall_at_k = 0.0;
    size_t queries_with_enns_lt_k = 0;
    std::string execution_mode = "async_multi_eq";

    uint64_t upper_layer_time_ns = 0;
    uint64_t fid_decomp_expansions = 0;
    uint64_t dist_calc_fid_expan_ns = 0;

    std::vector<QueryMetrics> per_query_metrics;
};

struct SearchCallStats {
    uint64_t filter_eval_calls = 0;
    uint64_t filter_eval_time_ns = 0;
    compass_iaa_filter::QueryDecompressionMetrics decomp;
    uint64_t fid_ready_candidates = 0;
    uint64_t deferred_retry_rounds = 0;
    uint64_t fid_jobs_submitted = 0;
    uint64_t tb_jobs_submitted = 0;
    uint64_t job_poll_calls = 0;
    uint64_t job_poll_ready = 0;
    uint64_t job_wait_calls = 0;
    uint64_t deferred_max_pending = 0;
    uint64_t tb_predicate_blocks_touched = 0;
    uint64_t tb_predicate_output_bytes = 0;
    uint64_t tb_prefetch_wait_ns = 0;
    uint64_t frontier_empty_wait_ns = 0;
    uint64_t early_stop_wait_ns = 0;
    uint64_t deferred_drain_wait_ns = 0;
    uint64_t tb_submit_time_ns = 0;
    uint64_t tb_wait_time_ns = 0;
    uint64_t fid_submit_time_ns = 0;
    uint64_t fid_wait_time_ns = 0;
    uint64_t upper_layer_time_ns = 0;
    uint64_t fid_decomp_expansions = 0;
    uint64_t dist_calc_fid_expan_ns = 0;
};

void usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " --dataset-type <sift|sift1m|sift1b|laion|hnm>"
        << " --graph <path>"
        << " --query <path(.fvecs|.bvecs)>"
        << " --k <int>"
        << " --filter \"<expression>\""
        << " --fidtb-manifest <path>"
        << " [--ef <int>]"
        << " [--payload-jsonl <path>]"
        << " [--metadata-csv <path>]"
        << " [--id-column id]"
        << " [--num-queries <int>]"
        << " [--max-queries <int>]"  // Backward-compatible alias.
        << " [--fid-block-size-bytes <int>]"
        << " [--tb-block-size-bytes <int>]"
        << " [--topk-out <path>]"
        << " [--per-query-out <path>]"
        << " [--summary-out <path>]\n";
}

void ensure_readable_file(const std::string& path, const std::string& flag_name) {
    if (path.empty()) {
        throw std::runtime_error("Missing required argument: " + flag_name);
    }
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        throw std::runtime_error("File does not exist: " + path);
    }
}

Args parse_args(int argc, char** argv) {
    Args args;

    for (int i = 1; i < argc; ++i) {
        const std::string cur = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + flag);
            }
            ++i;
            return argv[i];
        };

        if (cur == "--decomposition-out") {
            args.decomposition_out = require_value(cur);
        } else if (cur == "--dataset-type") {
            args.dataset_type = require_value(cur);
        } else if (cur == "--graph") {
            args.graph_path = require_value(cur);
        } else if (cur == "--query") {
            args.query_path = require_value(cur);
        } else if (cur == "--k") {
            args.k = std::stoi(require_value(cur));
        } else if (cur == "--ef") {
            args.ef = std::stoi(require_value(cur));
        } else if (cur == "--filter") {
            args.filter_expression = require_value(cur);
        } else if (cur == "--fidtb-manifest") {
            args.fidtb_manifest = require_value(cur);
        } else if (cur == "--payload-jsonl") {
            args.payload_jsonl = require_value(cur);
        } else if (cur == "--metadata-csv") {
            args.metadata_csv = require_value(cur);
        } else if (cur == "--id-column") {
            args.id_column = require_value(cur);
        } else if (cur == "--num-queries" || cur == "--max-queries") {
            args.num_queries = std::stoi(require_value(cur));
        } else if (cur == "--fid-block-size-bytes") {
            args.fid_block_size_bytes = static_cast<size_t>(std::stoull(require_value(cur)));
        } else if (cur == "--tb-block-size-bytes") {
            args.tb_block_size_bytes = static_cast<size_t>(std::stoull(require_value(cur)));
        } else if (cur == "--topk-out") {
            args.topk_out = require_value(cur);
        } else if (cur == "--per-query-out") {
            args.per_query_out = require_value(cur);
        } else if (cur == "--summary-out") {
            args.summary_out = require_value(cur);
        } else if (cur == "-h" || cur == "--help") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + cur);
        }
    }

    if (args.dataset_type != "sift" &&
        args.dataset_type != "sift1m" &&
        args.dataset_type != "sift1b" &&
        args.dataset_type != "laion" &&
        args.dataset_type != "hnm") {
        throw std::runtime_error("--dataset-type must be one of: sift, sift1m, sift1b, laion, hnm");
    }

    ensure_readable_file(args.graph_path, "--graph");
    ensure_readable_file(args.query_path, "--query");
    ensure_readable_file(args.fidtb_manifest, "--fidtb-manifest");

    const bool graph_bin = filter_search_io::ends_with(args.graph_path, ".bin");
    const bool graph_index = filter_search_io::ends_with(args.graph_path, ".index");
    if (!graph_bin && !graph_index) {
        throw std::runtime_error("--graph must end with .bin or .index");
    }

    if (args.k <= 0) {
        throw std::runtime_error("--k must be > 0");
    }
    if (args.filter_expression.empty()) {
        throw std::runtime_error("--filter is required");
    }
    if (args.num_queries == 0) {
        throw std::runtime_error("--num-queries/--max-queries must be > 0 when provided");
    }
    if (args.fid_block_size_bytes == 0 || args.tb_block_size_bytes == 0) {
        throw std::runtime_error("--fid-block-size-bytes and --tb-block-size-bytes must be > 0");
    }

    const bool query_fvec = filter_search_io::ends_with(args.query_path, ".fvecs");
    const bool query_bvec = filter_search_io::ends_with(args.query_path, ".bvecs");
    if (!query_fvec && !query_bvec) {
        throw std::runtime_error("--query must end with .fvecs or .bvecs");
    }

    const bool is_sift_family =
        (args.dataset_type == "sift" || args.dataset_type == "sift1m" || args.dataset_type == "sift1b");
    if (is_sift_family) {
        ensure_readable_file(args.metadata_csv, "--metadata-csv");
    } else {
        ensure_readable_file(args.payload_jsonl, "--payload-jsonl");
    }

    if (args.ef <= 0) {
        args.ef = std::max(100, args.k);
    }
    if (args.id_column.empty()) {
        args.id_column = "id";
    }

    return args;
}

template <typename DistT>
using Pair = std::pair<DistT, hnswlib::tableint>;

template <typename DistT>
using CandidateQueue = std::priority_queue<
    Pair<DistT>,
    std::vector<Pair<DistT>>,
    typename hnswlib::HierarchicalNSW<DistT>::CompareByFirst>;

struct EqPredicateSpec {
    std::string field;
    filter_expr::Literal literal;
};

struct MultiEqLeafRuntime {
    std::string field;
    bool impossible = false;
    uint8_t target_bucket = 0;
    size_t tb_bytes_per_bucket = 0;
    compass_iaa_filter::detail::IaaBlockStorage fid_storage;
    compass_iaa_filter::detail::IaaBlockStorage tb_storage;
};

struct MultiEqNodeRuntime {
    enum class Kind {
        Logical,
        Leaf
    };
    Kind kind = Kind::Leaf;
    filter_expr::LogicalOp logical_op = filter_expr::LogicalOp::And;
    size_t leaf_index = 0;
    std::unique_ptr<MultiEqNodeRuntime> left;
    std::unique_ptr<MultiEqNodeRuntime> right;
};

struct AsyncMultiEqRuntime {
    bool enabled = true;
    size_t n_elements = 0;
    filter_expr::LogicalOp logical_op = filter_expr::LogicalOp::And;
    std::string left_field;
    std::string right_field;
    std::vector<MultiEqLeafRuntime> leaves;
    std::unique_ptr<MultiEqNodeRuntime> root;
};

struct FidScanBlock {
    std::vector<uint8_t> matches;
    uint32_t input_elements = 0;
    uint32_t produced_bytes = 0;
    bool byte_per_element = false;
};

struct LeafQueryCache {
    std::vector<uint8_t> tb_query_mask;
    uint8_t tb_query_mask_ready = 0;
    uint32_t tb_jobs_pending = 0;
    uint64_t tb_predicate_blocks_touched = 0;
    uint64_t tb_predicate_output_bytes = 0;
    std::vector<FidScanBlock> fid_blocks;
    std::vector<uint8_t> fid_state;
};

struct AsyncMultiEqQueryCache {
    std::vector<LeafQueryCache> leaves;
};

int derive_usable_bins(int nfilters, int used_bins) {
    int usable_bins = used_bins;
    if (usable_bins <= 0) {
        usable_bins = std::max(1, nfilters - 1);
    }
    usable_bins = std::min(usable_bins, std::max(1, nfilters - 1));
    return usable_bins;
}

int bucket_from_numeric(
    int usable_bins,
    double min_value,
    double max_value,
    double rhs) {
    if (usable_bins <= 1 || max_value <= min_value) {
        return 0;
    }
    const double scale = static_cast<double>(usable_bins - 1) / (max_value - min_value);
    int bucket = static_cast<int>(std::floor((rhs - min_value) * scale));
    if (bucket < 0) {
        bucket = 0;
    }
    if (bucket >= usable_bins) {
        bucket = usable_bins - 1;
    }
    return bucket;
}

uint64_t safe_size_t_to_u64(size_t value) {
    return static_cast<uint64_t>(value);
}

size_t tb_bytes_per_bucket(size_t n_elements) {
    return (n_elements + 7u) / 8u;
}

std::vector<uint8_t> reorder_tb_node_major_to_bucket_major(
    const std::vector<uint8_t>& tb_node_major,
    size_t n_elements) {
    const size_t expected_bytes = n_elements * compass_iaa_filter::kTbBytesPerNode;
    if (tb_node_major.size() != expected_bytes) {
        throw std::runtime_error("TB raw payload size mismatch while reordering to bucket-major");
    }

    const size_t bytes_per_bucket = tb_bytes_per_bucket(n_elements);
    std::vector<uint8_t> tb_bucket_major(
        bytes_per_bucket * compass_iaa_filter::kMaxBuckets,
        static_cast<uint8_t>(0));

    for (size_t node_id = 0; node_id < n_elements; ++node_id) {
        const size_t src_base = node_id * compass_iaa_filter::kTbBytesPerNode;
        const size_t dst_byte = node_id / 8;
        const uint8_t dst_bit = static_cast<uint8_t>(1u << (node_id % 8));
        for (size_t byte_idx = 0; byte_idx < compass_iaa_filter::kTbBytesPerNode; ++byte_idx) {
            const uint8_t bits = tb_node_major[src_base + byte_idx];
            if (bits == 0) {
                continue;
            }
            for (size_t bit = 0; bit < 8; ++bit) {
                if ((bits & static_cast<uint8_t>(1u << bit)) == 0) {
                    continue;
                }
                const size_t bucket = byte_idx * 8 + bit;
                const size_t out_offset = bucket * bytes_per_bucket + dst_byte;
                tb_bucket_major[out_offset] |= dst_bit;
            }
        }
    }
    return tb_bucket_major;
}

struct ParsedTwoLeafExactExpression {
    filter_expr::LogicalOp logical_op = filter_expr::LogicalOp::And;
    EqPredicateSpec left;
    EqPredicateSpec right;
};

std::string logical_op_name(filter_expr::LogicalOp op) {
    return (op == filter_expr::LogicalOp::And) ? "AND" : "OR";
}

EqPredicateSpec parse_eq_leaf_or_throw(const filter_expr::Node* node) {
    if (node == nullptr ||
        node->kind != filter_expr::Node::Kind::Compare ||
        node->compare_op != filter_expr::CompareOp::Eq) {
        throw std::runtime_error(
            "multiple_exact_match requires equality leaves only: <field1> == <value1> "
            "AND/OR <field2> == <value2>");
    }
    EqPredicateSpec out;
    out.field = node->field;
    out.literal = node->literal;
    return out;
}

ParsedTwoLeafExactExpression parse_two_leaf_exact_expression(const std::string& expression) {
    std::vector<filter_expr::detail::Token> tokens = filter_expr::detail::tokenize(expression);
    filter_expr::detail::Parser parser(std::move(tokens));
    std::unique_ptr<filter_expr::Node> root = parser.parse();
    if (root == nullptr) {
        throw std::runtime_error("Filter expression is empty");
    }
    if (root->kind != filter_expr::Node::Kind::Logical ||
        (root->logical_op != filter_expr::LogicalOp::And &&
         root->logical_op != filter_expr::LogicalOp::Or)) {
        throw std::runtime_error(
            "multiple_exact_match requires top-level AND/OR between two equality leaves");
    }
    EqPredicateSpec left = parse_eq_leaf_or_throw(root->left.get());
    EqPredicateSpec right = parse_eq_leaf_or_throw(root->right.get());
    if (left.field == right.field) {
        throw std::runtime_error(
            "multiple_exact_match requires two different attribute fields");
    }

    ParsedTwoLeafExactExpression out;
    out.logical_op = root->logical_op;
    out.left = std::move(left);
    out.right = std::move(right);
    return out;
}

AsyncMultiEqRuntime build_async_multi_eq_runtime(
    const Args& args,
    const compass_iaa_filter::CompassIaaFilterEngine& engine) {
    AsyncMultiEqRuntime runtime;

    const compass_iaa_filter::ManifestData& manifest = engine.manifest();
    const int nfilters = manifest.nfilters;
    if (nfilters <= 0 || nfilters > static_cast<int>(compass_iaa_filter::kMaxBuckets)) {
        throw std::runtime_error("Manifest nfilters is out of range for async multiple-em runtime");
    }

    runtime.n_elements = manifest.n_elements;
    std::unordered_map<std::string, const compass_iaa_filter::ManifestAttribute*> attr_by_key;
    for (const auto& attr : manifest.attributes) {
        attr_by_key[attr.key] = &attr;
    }

    std::unique_ptr<compass_iaa_filter::detail::QplJobHandle> compressor =
        compass_iaa_filter::detail::make_hardware_job("async multi-eq runtime compressor");

    auto build_leaf_runtime = [&](const EqPredicateSpec& spec) -> MultiEqLeafRuntime {
        MultiEqLeafRuntime leaf;
        leaf.field = spec.field;

        auto attr_it = attr_by_key.find(spec.field);
        if (attr_it == attr_by_key.end()) {
            throw std::runtime_error("Field not found in manifest for async multiple-em: " + spec.field);
        }

        const compass_iaa_filter::ManifestAttribute& attr = *attr_it->second;
        const int usable_bins = derive_usable_bins(nfilters, attr.used_bins);
        if (usable_bins <= 0) {
            throw std::runtime_error("Invalid usable_bins for field: " + spec.field);
        }

        int target_bucket = -1;
        if (attr.numeric) {
            if (attr.encoding != "numeric_minmax_quantized") {
                throw std::runtime_error(
                    "Numeric field is not numeric_minmax_quantized in async multiple-em: " + spec.field);
            }
            double rhs = 0.0;
            if (spec.literal.is_number) {
                rhs = spec.literal.number;
            } else if (!filter_expr::detail::try_parse_double(spec.literal.text, &rhs)) {
                throw std::runtime_error("Numeric equality literal is not numeric: " + spec.literal.text);
            }
            target_bucket = bucket_from_numeric(usable_bins, attr.min_value, attr.max_value, rhs);
        } else {
            auto bucket_it = attr.category_map.find(spec.literal.text);
            if (bucket_it == attr.category_map.end()) {
                leaf.impossible = true;
                return leaf;
            }
            target_bucket = bucket_it->second;
        }

        if (target_bucket < 0 ||
            target_bucket >= usable_bins ||
            target_bucket >= static_cast<int>(compass_iaa_filter::kMaxBuckets)) {
            leaf.impossible = true;
            return leaf;
        }

        size_t fid_count = 0;
        std::vector<uint8_t> fid_raw = compass_iaa_filter::detail::read_payload_with_size_header(
            attr.fid_file,
            &fid_count,
            sizeof(uint8_t));
        if (fid_count != manifest.n_elements) {
            throw std::runtime_error(
                "FID element count mismatch while building async runtime for field '" + attr.key + "'");
        }

        size_t tb_count = 0;
        std::vector<uint8_t> tb_raw = compass_iaa_filter::detail::read_payload_with_size_header(
            attr.tb_file,
            &tb_count,
            compass_iaa_filter::kTbBytesPerNode);
        if (tb_count != manifest.n_elements) {
            throw std::runtime_error(
                "TB element count mismatch while building async runtime for field '" + attr.key + "'");
        }
        const std::vector<uint8_t> tb_bucket_major =
            reorder_tb_node_major_to_bucket_major(tb_raw, manifest.n_elements);

        leaf.target_bucket = static_cast<uint8_t>(target_bucket);
        leaf.tb_bytes_per_bucket = tb_bytes_per_bucket(manifest.n_elements);
        leaf.fid_storage = compass_iaa_filter::detail::compress_to_iaa_blocks(
            fid_raw,
            args.fid_block_size_bytes,
            compressor.get());
        leaf.tb_storage = compass_iaa_filter::detail::compress_to_iaa_blocks(
            tb_bucket_major,
            args.tb_block_size_bytes,
            compressor.get());
        return leaf;
    };

    const ParsedTwoLeafExactExpression parsed =
        parse_two_leaf_exact_expression(args.filter_expression);
    runtime.logical_op = parsed.logical_op;
    runtime.left_field = parsed.left.field;
    runtime.right_field = parsed.right.field;
    runtime.leaves.reserve(2);
    runtime.leaves.push_back(build_leaf_runtime(parsed.left));
    runtime.leaves.push_back(build_leaf_runtime(parsed.right));

    auto root = std::make_unique<MultiEqNodeRuntime>();
    root->kind = MultiEqNodeRuntime::Kind::Logical;
    root->logical_op = parsed.logical_op;
    root->left = std::make_unique<MultiEqNodeRuntime>();
    root->left->kind = MultiEqNodeRuntime::Kind::Leaf;
    root->left->leaf_index = 0;
    root->right = std::make_unique<MultiEqNodeRuntime>();
    root->right->kind = MultiEqNodeRuntime::Kind::Leaf;
    root->right->leaf_index = 1;
    runtime.root = std::move(root);
    return runtime;
}

class AsyncJobRing {
public:
    AsyncJobRing(
        size_t queue_size = 128,
        size_t wait_batch = 64,
        size_t slot_output_capacity = 0)
        : queue_size_(queue_size),
          wait_batch_(wait_batch),
          slot_output_capacity_(slot_output_capacity) {
        if (queue_size_ == 0 || wait_batch_ == 0 || wait_batch_ > queue_size_) {
            throw std::runtime_error("Invalid AsyncJobRing configuration");
        }

        uint32_t job_size = 0;
        qpl_status status = qpl_get_job_size(qpl_path_hardware, &job_size);
        if (status != QPL_STS_OK) {
            throw std::runtime_error("AsyncJobRing: qpl_get_job_size failed");
        }

        slots_.resize(queue_size_);
        for (size_t i = 0; i < queue_size_; ++i) {
            slots_[i].job_storage = std::make_unique<uint8_t[]>(job_size);
            slots_[i].job = reinterpret_cast<qpl_job*>(slots_[i].job_storage.get());
            status = qpl_init_job(qpl_path_hardware, slots_[i].job);
            if (status != QPL_STS_OK) {
                throw std::runtime_error("AsyncJobRing: qpl_init_job failed");
            }
            if (slot_output_capacity_ > 0) {
                slots_[i].output.resize(slot_output_capacity_);
            }
            free_slots_.push_back(i);
        }
    }

    ~AsyncJobRing() {
        for (Slot& slot : slots_) {
            if (slot.job != nullptr) {
                (void)qpl_fini_job(slot.job);
            }
        }
    }

    template <typename SetupFn, typename CompleteFn>
    void submit(size_t output_capacity, SetupFn&& setup_fn, CompleteFn&& complete_fn) {
    decomposition::Submission decomp_submission;
    DECOMP_SCOPE(Issue);
        ensure_free_slot();

        const size_t slot_id = free_slots_.front();
        free_slots_.pop_front();

        Slot& slot = slots_[slot_id];
        if (slot.output.size() < output_capacity) {
            if (slot_output_capacity_ > 0) {
                throw std::runtime_error(
                    "AsyncJobRing preallocated output buffer is smaller than requested output");
            }
            slot.output.resize(output_capacity);
        }

        setup_fn(slot.job, slot.output);
        const qpl_status submit_status = decomposition::submit(slot.job, slot_id);
        if (submit_status != QPL_STS_OK) {
            throw std::runtime_error(
                "AsyncJobRing: qpl_submit_job failed with status " +
                std::to_string(static_cast<int>(submit_status)));
        }

        slot.complete = std::forward<CompleteFn>(complete_fn);
        pending_slots_.push_back(slot_id);

        if (pending_slots_.size() >= queue_size_) {
            decomposition::QueueBackpressure decomp_queue_wait;
            wait_oldest(wait_batch_);
        }
    }

    void flush() {
    decomposition::WaitScope decomp_wait_scope;
        wait_oldest(pending_slots_.size());
    }

    void wait_one() {
    decomposition::WaitScope decomp_wait_scope;
        wait_oldest(1);
    }

    bool has_pending() const {
        return !pending_slots_.empty();
    }

    size_t poll_ready_jobs() {
    decomposition::WaitScope decomp_wait_scope;
        size_t completed = 0;
        const size_t pending_count = pending_slots_.size();
        for (size_t i = 0; i < pending_count; ++i) {
            const size_t slot_id = pending_slots_.front();
            pending_slots_.pop_front();
            Slot& slot = slots_[slot_id];

            const qpl_status status = decomposition::poll(slot.job, slot_id);
            if (status == QPL_STS_OK) {
                complete_slot(slot_id);
                ++completed;
            } else if (status == QPL_STS_BEING_PROCESSED) {
                pending_slots_.push_back(slot_id);
            } else {
                throw std::runtime_error(
                    "AsyncJobRing: qpl_check_job failed with status " +
                    std::to_string(static_cast<int>(status)));
            }
        }
        return completed;
    }

private:
    struct Slot {
        std::unique_ptr<uint8_t[]> job_storage;
        qpl_job* job = nullptr;
        std::vector<uint8_t> output;
        std::function<void(qpl_job*, std::vector<uint8_t>&, uint64_t)> complete;
    };

    void ensure_free_slot() {
    decomposition::Submission decomp_submission;
        DECOMP_SCOPE(Issue);
        if (!free_slots_.empty()) {
            return;
        }
        decomposition::QueueBackpressure decomp_queue_wait;
        wait_oldest(wait_batch_);
        if (free_slots_.empty()) {
            throw std::runtime_error("AsyncJobRing internal error: no free slots after wait");
        }
    }

    void wait_oldest(size_t count) {
        const size_t wait_count = std::min(count, pending_slots_.size());
        for (size_t i = 0; i < wait_count; ++i) {
            const size_t slot_id = pending_slots_.front();
            pending_slots_.pop_front();
            Slot& slot = slots_[slot_id];

            const qpl_status wait_status = decomposition::wait(slot.job, slot_id);
            if (wait_status != QPL_STS_OK) {
                throw std::runtime_error(
                    "AsyncJobRing: qpl_wait_job failed with status " +
                    std::to_string(static_cast<int>(wait_status)));
            }
            complete_slot(slot_id);
        }
    }

    void complete_slot(size_t slot_id) {
        Slot& slot = slots_[slot_id];
        if (slot.complete) {
            DECOMP_SCOPE(Other);
            slot.complete(slot.job, slot.output, 0);
        }
        slot.complete = nullptr;
        free_slots_.push_back(slot_id);
    }

    size_t queue_size_ = 128;
    size_t wait_batch_ = 64;
    size_t slot_output_capacity_ = 0;
    std::vector<Slot> slots_;
    std::deque<size_t> free_slots_;
    std::deque<size_t> pending_slots_;
};

constexpr uint8_t kBlockNotRequested = 0;
constexpr uint8_t kBlockInflight = 1;
constexpr uint8_t kBlockReady = 2;

AsyncMultiEqQueryCache make_preallocated_query_cache(const AsyncMultiEqRuntime& runtime) {
    AsyncMultiEqQueryCache cache;
    cache.leaves.resize(runtime.leaves.size());
    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        LeafQueryCache& leaf_cache = cache.leaves[leaf_idx];
        if (leaf.impossible) {
            continue;
        }
        leaf_cache.tb_query_mask.assign(leaf.tb_bytes_per_bucket, 0);
        leaf_cache.tb_query_mask_ready = 0;
        leaf_cache.tb_jobs_pending = 0;
        leaf_cache.tb_predicate_blocks_touched = 0;
        leaf_cache.tb_predicate_output_bytes = 0;

        const size_t fid_blocks = leaf.fid_storage.block_count();
        leaf_cache.fid_blocks.resize(fid_blocks);
        leaf_cache.fid_state.assign(fid_blocks, kBlockNotRequested);
        for (size_t block_id = 0; block_id < fid_blocks; ++block_id) {
            FidScanBlock& block = leaf_cache.fid_blocks[block_id];
            block.input_elements = leaf.fid_storage.raw_block_sizes[block_id];
            block.matches.assign(block.input_elements, 0);
            block.produced_bytes = 0;
            block.byte_per_element = false;
        }
    }
    return cache;
}

size_t max_ring_output_capacity(const AsyncMultiEqRuntime& runtime) {
    size_t max_capacity = 0;
    for (const MultiEqLeafRuntime& leaf : runtime.leaves) {
        max_capacity = std::max(max_capacity, leaf.tb_bytes_per_bucket);
        for (uint32_t raw_len : leaf.fid_storage.raw_block_sizes) {
            max_capacity = std::max(max_capacity, static_cast<size_t>(raw_len));
        }
    }
    return std::max<size_t>(1, max_capacity);
}

void reset_preallocated_query_cache(
    const AsyncMultiEqRuntime& runtime,
    AsyncMultiEqQueryCache* cache) {
    if (cache == nullptr) {
        throw std::runtime_error("reset_preallocated_query_cache received null cache");
    }
    if (cache->leaves.size() != runtime.leaves.size()) {
        throw std::runtime_error("reset_preallocated_query_cache leaf count mismatch");
    }
    for (size_t leaf_idx = 0; leaf_idx < cache->leaves.size(); ++leaf_idx) {
        LeafQueryCache& leaf_cache = cache->leaves[leaf_idx];
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        if (!leaf.impossible) {
            if (leaf_cache.tb_query_mask.size() != leaf.tb_bytes_per_bucket) {
                throw std::runtime_error("TB query mask preallocation mismatch");
            }
            std::fill(leaf_cache.tb_query_mask.begin(), leaf_cache.tb_query_mask.end(), static_cast<uint8_t>(0));
        }
        leaf_cache.tb_query_mask_ready = 0;
        leaf_cache.tb_jobs_pending = 0;
        leaf_cache.tb_predicate_blocks_touched = 0;
        leaf_cache.tb_predicate_output_bytes = 0;
        std::fill(leaf_cache.fid_state.begin(), leaf_cache.fid_state.end(), kBlockNotRequested);
        for (FidScanBlock& block : leaf_cache.fid_blocks) {
            block.produced_bytes = 0;
            block.byte_per_element = false;
        }
    }
}

uint64_t submit_tb_prefetch_jobs(
    AsyncJobRing* ring,
    const AsyncMultiEqRuntime& runtime,
    AsyncMultiEqQueryCache* cache,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    decomposition::Submission decomp_submission;
    DECOMP_SCOPE(Issue);
    DECOMP_KIND("TB");
    if (ring == nullptr || cache == nullptr) {
        throw std::runtime_error("TB prefetch received null pointer");
    }
    uint64_t submitted_jobs = 0;
    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        if (leaf.impossible) {
            continue;
        }
        LeafQueryCache& leaf_cache = cache->leaves[leaf_idx];
        if (leaf_cache.tb_query_mask.size() != leaf.tb_bytes_per_bucket) {
            throw std::runtime_error("TB query mask size mismatch");
        }

        std::fill(
            leaf_cache.tb_query_mask.begin(),
            leaf_cache.tb_query_mask.end(),
            static_cast<uint8_t>(0));
        leaf_cache.tb_query_mask_ready = 0;
        leaf_cache.tb_jobs_pending = 0;
        leaf_cache.tb_predicate_blocks_touched = 0;
        leaf_cache.tb_predicate_output_bytes = 0;

        if (leaf.tb_storage.block_size == 0 || leaf.tb_bytes_per_bucket == 0) {
            leaf_cache.tb_query_mask_ready = 1;
            continue;
        }

        const size_t bucket_start = static_cast<size_t>(leaf.target_bucket) * leaf.tb_bytes_per_bucket;
        const size_t bucket_end = bucket_start + leaf.tb_bytes_per_bucket;
        if (bucket_start >= leaf.tb_storage.raw_size || bucket_end > leaf.tb_storage.raw_size) {
            throw std::runtime_error("TB bucket range is outside of reordered TB storage");
        }

        const size_t start_block = bucket_start / leaf.tb_storage.block_size;
        const size_t end_block = (bucket_end - 1) / leaf.tb_storage.block_size;
        std::vector<uint8_t> touched(leaf.tb_storage.block_count(), static_cast<uint8_t>(0));
        for (size_t block_id = start_block; block_id <= end_block; ++block_id) {
            if (block_id >= leaf.tb_storage.block_count()) {
                throw std::runtime_error("TB block id out of range during extract prefetch");
            }
            touched[block_id] = 1;
        }

        for (size_t block_id = start_block; block_id <= end_block; ++block_id) {
            const uint32_t raw_len = leaf.tb_storage.raw_block_sizes[block_id];
            if (raw_len == 0) {
                continue;
            }

            const size_t block_base = block_id * leaf.tb_storage.block_size;
            const size_t segment_start = std::max(bucket_start, block_base);
            const size_t segment_end = std::min(bucket_end, block_base + static_cast<size_t>(raw_len));
            if (segment_end <= segment_start) {
                continue;
            }

            const uint32_t local_lo = static_cast<uint32_t>(segment_start - block_base);
            const uint32_t local_hi = static_cast<uint32_t>(segment_end - block_base - 1);
            const size_t segment_len = static_cast<size_t>(local_hi - local_lo + 1u);
            const size_t dst_offset = segment_start - bucket_start;

            ++leaf_cache.tb_jobs_pending;
            leaf_cache.tb_predicate_output_bytes += safe_size_t_to_u64(segment_len);
            if (touched[block_id] != 0) {
                ++leaf_cache.tb_predicate_blocks_touched;
                touched[block_id] = 0;
            }

            ring->submit(
                segment_len,
                [&, leaf_idx, block_id, raw_len, local_lo, local_hi, segment_len, dst_offset](qpl_job* job, std::vector<uint8_t>& /*out*/) {
                    job->op = qpl_op_extract;
                    job->next_in_ptr = const_cast<uint8_t*>(
                        runtime.leaves[leaf_idx].tb_storage.compressed_blocks[block_id].data());
                    job->available_in = static_cast<uint32_t>(
                        runtime.leaves[leaf_idx].tb_storage.compressed_blocks[block_id].size());
                    job->next_out_ptr = cache->leaves[leaf_idx].tb_query_mask.data() + dst_offset;
                    job->available_out = static_cast<uint32_t>(segment_len);
                    job->src1_bit_width = 8;
                    job->out_bit_width = qpl_ow_nom;
                    job->param_low = local_lo;
                    job->param_high = local_hi;
                    job->num_input_elements = raw_len;
                    job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DECOMPRESS_ENABLE;
                },
                [cache, metrics, leaf_idx, dst_offset, segment_len](
                    qpl_job* job,
                    std::vector<uint8_t>& /*out*/,
                    uint64_t elapsed_ns) {
                    LeafQueryCache& complete_cache = cache->leaves[leaf_idx];
                    const size_t produced = static_cast<size_t>(job->total_out);
                    if (produced != segment_len ||
                        dst_offset + produced > complete_cache.tb_query_mask.size()) {
                        throw std::runtime_error("Unexpected TB extract output size from IAA");
                    }
                    // Each predicate leaf owns its final mask; IAA filled this segment.
                    if (complete_cache.tb_jobs_pending == 0) {
                        throw std::runtime_error("TB extract completion observed with zero pending jobs");
                    }
                    --complete_cache.tb_jobs_pending;
                    if (complete_cache.tb_jobs_pending == 0) {
                        complete_cache.tb_query_mask_ready = 1;
                    }

                    if (metrics != nullptr) {
                        metrics->iaa_decompress_time_ns += elapsed_ns;
                        ++metrics->tb_blocks_decompressed;
                        metrics->tb_bytes_decompressed += static_cast<uint64_t>(segment_len);
                    }
                });
            ++submitted_jobs;
        }

        if (leaf_cache.tb_jobs_pending == 0) {
            leaf_cache.tb_query_mask_ready = 1;
        }
    }
    return submitted_jobs;
}

uint64_t submit_fid_scan_jobs(
    AsyncJobRing* ring,
    const AsyncMultiEqRuntime& runtime,
    const std::vector<std::vector<size_t>>& blocks_by_leaf,
    AsyncMultiEqQueryCache* cache,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    decomposition::Submission decomp_submission;
    DECOMP_SCOPE(Issue);
    DECOMP_KIND("FID");
    if (ring == nullptr || cache == nullptr) {
        throw std::runtime_error("FID async scan received null pointer");
    }
    if (blocks_by_leaf.size() != runtime.leaves.size()) {
        throw std::runtime_error("FID async scan block list does not match leaf count");
    }
    uint64_t submitted_jobs = 0;

    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        if (leaf.impossible) {
            continue;
        }
        LeafQueryCache& leaf_cache = cache->leaves[leaf_idx];
        if (leaf_cache.fid_blocks.size() != leaf.fid_storage.block_count() ||
            leaf_cache.fid_state.size() != leaf.fid_storage.block_count()) {
            throw std::runtime_error("FID query cache is not preallocated for all blocks");
        }

        for (size_t block_id : blocks_by_leaf[leaf_idx]) {
            if (block_id >= leaf.fid_storage.block_count()) {
                continue;
            }
            uint8_t& state = leaf_cache.fid_state[block_id];
            if (state != kBlockNotRequested) {
                continue;
            }

            const uint32_t raw_len = leaf.fid_storage.raw_block_sizes[block_id];
            FidScanBlock& preallocated = leaf_cache.fid_blocks[block_id];
            if (preallocated.matches.size() < static_cast<size_t>(raw_len)) {
                throw std::runtime_error("FID preallocated block is smaller than raw block size");
            }
            if (raw_len == 0) {
                preallocated.produced_bytes = 0;
                preallocated.byte_per_element = false;
                state = kBlockReady;
                continue;
            }

            state = kBlockInflight;
            ring->submit(
                static_cast<size_t>(raw_len),
                [&, leaf_idx, block_id, raw_len](qpl_job* job, std::vector<uint8_t>& out) {
                    job->op = qpl_op_scan_eq;
                    job->next_in_ptr = const_cast<uint8_t*>(
                        runtime.leaves[leaf_idx].fid_storage.compressed_blocks[block_id].data());
                    job->available_in = static_cast<uint32_t>(
                        runtime.leaves[leaf_idx].fid_storage.compressed_blocks[block_id].size());
                    job->next_out_ptr = out.data();
                    job->available_out = raw_len;
                    job->src1_bit_width = 8;
                    job->out_bit_width = qpl_ow_nom;
                    job->param_low = runtime.leaves[leaf_idx].target_bucket;
                    job->num_input_elements = raw_len;
                    job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DECOMPRESS_ENABLE;
                },
                [cache, metrics, leaf_idx, block_id, raw_len](
                    qpl_job* job,
                    std::vector<uint8_t>& out,
                    uint64_t elapsed_ns) {
                    LeafQueryCache& complete_cache = cache->leaves[leaf_idx];
                    FidScanBlock& block = complete_cache.fid_blocks[block_id];
                    const size_t produced = static_cast<size_t>(job->total_out);
                    if (produced > block.matches.size()) {
                        throw std::runtime_error("IAA FID scan output exceeded preallocated buffer");
                    }
                    std::copy(
                        out.begin(),
                        out.begin() + produced,
                        block.matches.begin());
                    block.input_elements = raw_len;
                    block.produced_bytes = static_cast<uint32_t>(produced);

                    const size_t bitpacked_bytes = (static_cast<size_t>(raw_len) + 7u) / 8u;
                    if (produced >= static_cast<size_t>(raw_len)) {
                        block.byte_per_element = true;
                    } else if (produced >= bitpacked_bytes) {
                        block.byte_per_element = false;
                    } else {
                        throw std::runtime_error("IAA FID scan produced fewer bytes than bit-packed minimum");
                    }

                    complete_cache.fid_state[block_id] = kBlockReady;
                    if (metrics != nullptr) {
                        metrics->iaa_decompress_time_ns += elapsed_ns;
                        ++metrics->fid_blocks_decompressed;
                        metrics->fid_bytes_decompressed += static_cast<uint64_t>(raw_len);
                    }
                });
            ++submitted_jobs;
        }
    }
    return submitted_jobs;
}

bool tb_match_node(
    const MultiEqLeafRuntime& leaf,
    LeafQueryCache* cache,
    size_t node_id,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    if (cache == nullptr || leaf.tb_bytes_per_bucket == 0) {
        return false;
    }
    if (cache->tb_query_mask_ready == 0) {
        return false;
    }
    const size_t byte_idx = node_id / 8;
    const uint8_t bit = static_cast<uint8_t>(1u << (node_id % 8));
    if (byte_idx >= cache->tb_query_mask.size()) {
        return false;
    }
    if (metrics != nullptr) {
        ++metrics->tb_cache_hits;
    }
    return (cache->tb_query_mask[byte_idx] & bit) != 0;
}

bool fid_match_node(
    const MultiEqLeafRuntime& leaf,
    LeafQueryCache* cache,
    size_t node_id,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    if (cache == nullptr || leaf.fid_storage.block_size == 0) {
        return false;
    }

    const size_t block_id = node_id / leaf.fid_storage.block_size;
    const size_t in_block = node_id % leaf.fid_storage.block_size;
    if (block_id >= cache->fid_blocks.size() ||
        block_id >= cache->fid_state.size() ||
        cache->fid_state[block_id] != kBlockReady) {
        return false;
    }
    if (metrics != nullptr) {
        ++metrics->fid_cache_hits;
    }

    const FidScanBlock& block = cache->fid_blocks[block_id];
    if (block.byte_per_element) {
        return in_block < static_cast<size_t>(block.produced_bytes) && block.matches[in_block] != 0;
    }

    const size_t byte_idx = in_block / 8;
    if (byte_idx >= static_cast<size_t>(block.produced_bytes)) {
        return false;
    }
    return ((block.matches[byte_idx] >> (in_block % 8)) & 1u) != 0;
}

bool traversal_leaf_match(
    const MultiEqLeafRuntime& leaf,
    LeafQueryCache* cache,
    size_t candidate_id,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    if (leaf.impossible) {
        return false;
    }
    // TB-only traversal gate: no FID fallback during frontier expansion.
    return tb_match_node(leaf, cache, candidate_id, metrics);
}

bool result_leaf_match(
    const MultiEqLeafRuntime& leaf,
    LeafQueryCache* cache,
    size_t candidate_id,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    if (leaf.impossible) {
        return false;
    }
    return fid_match_node(leaf, cache, candidate_id, metrics);
}

bool result_leaf_ready(
    const MultiEqLeafRuntime& leaf,
    const LeafQueryCache* cache,
    size_t candidate_id) {
    if (leaf.impossible) {
        return true;
    }
    if (cache == nullptr || leaf.fid_storage.block_size == 0) {
        return true;
    }
    const size_t block_id = candidate_id / leaf.fid_storage.block_size;
    if (block_id >= cache->fid_state.size()) {
        return true;
    }
    return cache->fid_state[block_id] == kBlockReady;
}

struct TwoLeafResultDecision {
    bool decided = false;
    bool allowed = false;
};

TwoLeafResultDecision evaluate_result_two_leaf_nonblocking(
    size_t candidate_id,
    const AsyncMultiEqRuntime& runtime,
    AsyncMultiEqQueryCache* cache,
    compass_iaa_filter::QueryDecompressionMetrics* metrics) {
    if (cache == nullptr || runtime.leaves.size() != 2 || cache->leaves.size() != runtime.leaves.size()) {
        return TwoLeafResultDecision{};
    }

    if (runtime.logical_op == filter_expr::LogicalOp::And) {
        const bool left_ready = result_leaf_ready(runtime.leaves[0], &cache->leaves[0], candidate_id);
        const bool left = result_leaf_match(
            runtime.leaves[0],
            &cache->leaves[0],
            candidate_id,
            metrics);
        if (left_ready && !left) {
            return TwoLeafResultDecision{true, false};
        }

        const bool right_ready = result_leaf_ready(runtime.leaves[1], &cache->leaves[1], candidate_id);
        const bool right = result_leaf_match(
            runtime.leaves[1],
            &cache->leaves[1],
            candidate_id,
            metrics);
        if (right_ready && !right) {
            return TwoLeafResultDecision{true, false};
        }
        if (!left_ready || !right_ready) {
            return TwoLeafResultDecision{false, false};
        }
        return TwoLeafResultDecision{true, left && right};
    }

    const bool left_ready = result_leaf_ready(runtime.leaves[0], &cache->leaves[0], candidate_id);
    const bool left = result_leaf_match(
        runtime.leaves[0],
        &cache->leaves[0],
        candidate_id,
        metrics);
    if (left_ready && left) {
        return TwoLeafResultDecision{true, true};
    }

    const bool right_ready = result_leaf_ready(runtime.leaves[1], &cache->leaves[1], candidate_id);
    const bool right = result_leaf_match(
        runtime.leaves[1],
        &cache->leaves[1],
        candidate_id,
        metrics);
    if (right_ready && right) {
        return TwoLeafResultDecision{true, true};
    }
    if (!left_ready || !right_ready) {
        return TwoLeafResultDecision{false, false};
    }
    return TwoLeafResultDecision{true, false};
}

template <typename DistT, typename QueryT>
std::vector<std::pair<DistT, hnswlib::labeltype>> search_with_compass_filter(
    const hnswlib::HierarchicalNSW<DistT>& index,
    const QueryT* query_data,
    size_t k,
    size_t ef,
    const compass_iaa_filter::CompassIaaFilterEngine& engine,
    compass_iaa_filter::QueryBlockCache* cache,
    SearchCallStats* call_stats) {
    std::vector<std::pair<DistT, hnswlib::labeltype>> result;
    if (index.cur_element_count == 0) {
        return result;
    }

    hnswlib::tableint curr_obj = index.enterpoint_node_;
    if (static_cast<int>(curr_obj) == -1) {
        return result;
    }

    DistT curdist = index.fstdistfunc_(query_data, index.getDataByInternalId(curr_obj), index.dist_func_param_);

    for (int level = index.maxlevel_; level > 0; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int* data = reinterpret_cast<unsigned int*>(index.get_linklist(curr_obj, level));
            const int size = index.getListCount(data);
            auto* datal = reinterpret_cast<hnswlib::tableint*>(data + 1);

            for (int i = 0; i < size; ++i) {
                const hnswlib::tableint cand = datal[i];
                if (cand >= index.cur_element_count) {
                    throw std::runtime_error("Corrupted graph link while traversing upper layers");
                }

                const DistT d = index.fstdistfunc_(query_data, index.getDataByInternalId(cand), index.dist_func_param_);
                if (d < curdist) {
                    curdist = d;
                    curr_obj = cand;
                    changed = true;
                }
            }
        }
    }

    hnswlib::VisitedList* vl = index.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type* visited = vl->mass;
    const hnswlib::vl_type tag = vl->curV;

    CandidateQueue<DistT> top_candidates;
    CandidateQueue<DistT> candidate_set;

    {
        const DistT dist = index.fstdistfunc_(query_data, index.getDataByInternalId(curr_obj), index.dist_func_param_);
        candidate_set.emplace(-dist, curr_obj);
    }

    visited[curr_obj] = tag;
    DistT lower_bound = std::numeric_limits<DistT>::max();

    auto timed_eval = [&](bool traversal_mode, size_t node_id) -> bool {
        bool allowed = false;
        if (traversal_mode) {
            allowed = engine.allow_traversal(node_id, cache, (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
        } else {
            allowed = engine.allow_result(node_id, cache, (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
        }
        if (kMeasureInSearchStats) ++call_stats->filter_eval_calls;
        return allowed;
    };

    while (!candidate_set.empty()) {
        const Pair<DistT> current = candidate_set.top();
        const DistT candidate_dist = -current.first;

        if (candidate_dist > lower_bound && top_candidates.size() >= ef) {
            break;
        }
        candidate_set.pop();

        const hnswlib::tableint current_node_id = current.second;
        int* data = reinterpret_cast<int*>(index.get_linklist0(current_node_id));
        const size_t size = index.getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));

        for (size_t j = 1; j <= size; ++j) {
            const hnswlib::tableint candidate_id = static_cast<hnswlib::tableint>(*(data + j));
            if (candidate_id >= index.cur_element_count) {
                throw std::runtime_error("Corrupted graph link while traversing level-0");
            }
            if (visited[candidate_id] == tag) {
                continue;
            }
            visited[candidate_id] = tag;

            if (!timed_eval(true, static_cast<size_t>(candidate_id))) {
                continue;
            }

            const DistT dist = index.fstdistfunc_(
                query_data,
                index.getDataByInternalId(candidate_id),
                index.dist_func_param_);

            if (top_candidates.size() < ef || lower_bound > dist) {
                candidate_set.emplace(-dist, candidate_id);

                if (!index.isMarkedDeleted(candidate_id) &&
                    timed_eval(false, static_cast<size_t>(candidate_id))) {
                    top_candidates.emplace(dist, candidate_id);
                }

                while (top_candidates.size() > ef) {
                    top_candidates.pop();
                }
                if (!top_candidates.empty()) {
                    lower_bound = top_candidates.top().first;
                }
            }
        }
    }

    while (top_candidates.size() > k) {
        top_candidates.pop();
    }

    size_t sz = top_candidates.size();
    result.resize(sz);
    while (!top_candidates.empty()) {
        const Pair<DistT> item = top_candidates.top();
        top_candidates.pop();
        result[--sz] = std::make_pair(item.first, index.getExternalLabel(item.second));
    }

    index.visited_list_pool_->releaseVisitedList(vl);
    return result;
}

template <typename DistT, typename QueryT>
std::vector<std::pair<DistT, hnswlib::labeltype>> search_with_async_multi_eq_filter(
    const hnswlib::HierarchicalNSW<DistT>& index,
    const QueryT* query_data,
    size_t k,
    size_t ef,
    const AsyncMultiEqRuntime& runtime,
    AsyncMultiEqQueryCache* cache,
    AsyncJobRing* ring,
    SearchCallStats* call_stats) {
    DECOMP_SCOPE(Graph);
    std::vector<std::pair<DistT, hnswlib::labeltype>> result;
    if (index.cur_element_count == 0) {
        return result;
    }
    if (cache == nullptr || ring == nullptr) {
        throw std::runtime_error("Async multi-eq search received null cache/ring");
    }
    if (runtime.leaves.size() != 2 || cache->leaves.size() != runtime.leaves.size()) {
        throw std::runtime_error("Async multi-eq search expects two preallocated leaves");
    }

    if (runtime.n_elements != index.cur_element_count) {
        throw std::runtime_error("Async runtime element count does not match index");
    }
    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        if (leaf.impossible) {
            continue;
        }
        const LeafQueryCache& leaf_cache = cache->leaves[leaf_idx];
        if (leaf_cache.tb_query_mask.size() != leaf.tb_bytes_per_bucket ||
            leaf_cache.fid_blocks.size() != leaf.fid_storage.block_count() ||
            leaf_cache.fid_state.size() != leaf.fid_storage.block_count()) {
            throw std::runtime_error("Async multi-eq query cache must be fully preallocated");
        }
    }

    SearchCallStats local_stats;
    if (call_stats == nullptr) {
        call_stats = &local_stats;
    }

    hnswlib::tableint curr_obj = index.enterpoint_node_;
    if (static_cast<int>(curr_obj) == -1) {
        return result;
    }

    DistT curdist = index.fstdistfunc_(query_data, index.getDataByInternalId(curr_obj), index.dist_func_param_);

    // Stage 0: warm up per-query TB cache for both leaves.
    // TB is used as a permissive traversal prefilter before exact result gating.
    ring->flush();
    const auto tb_submit_start = std::chrono::steady_clock::now();
    const uint64_t tb_jobs_submitted = submit_tb_prefetch_jobs(
        ring,
        runtime,
        cache,
        (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
    if (kMeasureInSearchStats) call_stats->tb_jobs_submitted += tb_jobs_submitted;
    if (kMeasureInSearchStats) call_stats->tb_submit_time_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - tb_submit_start).count());

    // Stage 1: upper-layer greedy descent (standard HNSW, no base-layer filtering yet).
    const auto upper_layer_start = std::chrono::steady_clock::now();
    for (int level = index.maxlevel_; level > 0; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int* data = reinterpret_cast<unsigned int*>(index.get_linklist(curr_obj, level));
            const int size = index.getListCount(data);
            auto* datal = reinterpret_cast<hnswlib::tableint*>(data + 1);

            for (int i = 0; i < size; ++i) {
                const hnswlib::tableint cand = datal[i];
                if (cand >= index.cur_element_count) {
                    throw std::runtime_error("Corrupted graph link while traversing upper layers");
                }

                const DistT d = index.fstdistfunc_(query_data, index.getDataByInternalId(cand), index.dist_func_param_);
                if (d < curdist) {
                    curdist = d;
                    curr_obj = cand;
                    changed = true;
                }
            }
        }
    }
    if (kMeasureInSearchStats) call_stats->upper_layer_time_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - upper_layer_start).count());

    {
    DECOMP_SCOPE(IaaWait);
    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
        if (leaf.impossible) {
            continue;
        }
        LeafQueryCache& leaf_cache = cache->leaves[leaf_idx];
        while (leaf_cache.tb_query_mask_ready == 0) {
            if (!ring->has_pending()) {
                throw std::runtime_error("TB query mask is not ready and no pending async jobs exist");
            }
            if (kMeasureInSearchStats) ++call_stats->job_wait_calls;
            const auto wait_start = std::chrono::steady_clock::now();
            ring->wait_one();
            const uint64_t wait_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wait_start).count());
            if (kMeasureInSearchStats) call_stats->tb_prefetch_wait_ns += wait_ns;
            if (kMeasureInSearchStats) call_stats->tb_wait_time_ns += wait_ns;
        }
        if (kMeasureInSearchStats) call_stats->tb_predicate_blocks_touched += leaf_cache.tb_predicate_blocks_touched;
        if (kMeasureInSearchStats) call_stats->tb_predicate_output_bytes += leaf_cache.tb_predicate_output_bytes;
    }

    }
    hnswlib::VisitedList* vl = index.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type* visited = vl->mass;
    const hnswlib::vl_type tag = vl->curV;

    struct FrontierCandidate {
        hnswlib::tableint candidate_id = 0;
        DistT dist{};
        bool deleted = false;
    };

    CandidateQueue<DistT> top_candidates;
    CandidateQueue<DistT> candidate_set;
    {
        const DistT dist = index.fstdistfunc_(query_data, index.getDataByInternalId(curr_obj), index.dist_func_param_);
        candidate_set.emplace(-dist, curr_obj);
    }

    visited[curr_obj] = tag;
    DistT lower_bound = std::numeric_limits<DistT>::max();
    std::vector<hnswlib::tableint> neighbor_ids;
    neighbor_ids.reserve(index.maxM0_);
    std::vector<FrontierCandidate> frontier_candidates;
    frontier_candidates.reserve(index.maxM0_);
    std::vector<FrontierCandidate> temp_result_buffer;
    temp_result_buffer.reserve(index.maxM0_ * 2);
    std::vector<FrontierCandidate> next_temp_result_buffer;
    next_temp_result_buffer.reserve(index.maxM0_ * 2);
    std::vector<std::vector<size_t>> blocks_by_leaf(runtime.leaves.size());
    std::vector<std::vector<uint8_t>> pending_fid_block_marks(runtime.leaves.size());
    for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
        pending_fid_block_marks[leaf_idx].assign(cache->leaves[leaf_idx].fid_state.size(), 0);
    }

    auto poll_ready_jobs = [&]() -> uint64_t {
        decomposition::Deferred decomp_deferred;
        DECOMP_SCOPE(Sync);
        if (!ring->has_pending()) {
            return 0;
        }
        if (kMeasureInSearchStats) ++call_stats->job_poll_calls;
        const uint64_t completed = static_cast<uint64_t>(ring->poll_ready_jobs());
        if (kMeasureInSearchStats) call_stats->job_poll_ready += completed;
        return completed;
    };

    auto wait_one_job = [&]() {
        decomposition::Deferred decomp_deferred;
        DECOMP_SCOPE(Sync);
        if (kMeasureInSearchStats) ++call_stats->job_wait_calls;
        ring->wait_one();
    };

    auto push_result_candidate_if_allowed = [&](const FrontierCandidate& entry) {
        DECOMP_SCOPE(Graph);
        if (entry.deleted) {
            return;
        }
        top_candidates.emplace(entry.dist, entry.candidate_id);
        while (top_candidates.size() > ef) {
            top_candidates.pop();
        }
        if (!top_candidates.empty()) {
            lower_bound = top_candidates.top().first;
        }
    };

    auto evaluate_result_entry = [&](const FrontierCandidate& entry) -> TwoLeafResultDecision {
        if (entry.deleted) {
            return TwoLeafResultDecision{true, false};
        }
        const TwoLeafResultDecision decision = evaluate_result_two_leaf_nonblocking(
            static_cast<size_t>(entry.candidate_id),
            runtime,
            cache,
            (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
        if (kMeasureInSearchStats) ++call_stats->filter_eval_calls;
        return decision;
    };

    auto retry_temp_buffer_once = [&]() {
        decomposition::Deferred decomp_deferred;
        DECOMP_SCOPE(Sync);
        if (temp_result_buffer.empty()) {
            return;
        }
        if (kMeasureInSearchStats) ++call_stats->deferred_retry_rounds;
        next_temp_result_buffer.clear();
        for (const FrontierCandidate& entry : temp_result_buffer) {
            const TwoLeafResultDecision decision = evaluate_result_entry(entry);
            if (!decision.decided) {
                next_temp_result_buffer.push_back(entry);
                continue;
            }
            if (!entry.deleted) {
                if (kMeasureInSearchStats) ++call_stats->fid_ready_candidates;
            }
            if (decision.allowed) {
                push_result_candidate_if_allowed(entry);
            }
        }
        temp_result_buffer.swap(next_temp_result_buffer);
    };

    // Stage 2: base-layer best-first expansion with async per-leaf FID scan scheduling.
    while (true) {
        // Stage 2a: progress async jobs and retry deferred result checks.
        const uint64_t ready_jobs = poll_ready_jobs();
        if (!temp_result_buffer.empty() &&
            (ready_jobs > 0 || !ring->has_pending())) {
            retry_temp_buffer_once();
        }

        if (candidate_set.empty()) {
            if (temp_result_buffer.empty()) {
                if (!ring->has_pending()) {
                    break;
                }
                wait_one_job();
                continue;
            }
            if (ring->has_pending()) {
                wait_one_job();
                continue;
            }
            retry_temp_buffer_once();
            if (!temp_result_buffer.empty()) {
                throw std::runtime_error(
                    "Deferred multi-exact result entries remain without pending async jobs");
            }
            break;
        }

        const Pair<DistT> current = candidate_set.top();
        const DistT candidate_dist = -current.first;
        if (candidate_dist > lower_bound && top_candidates.size() >= ef) {
            if (temp_result_buffer.empty() && !ring->has_pending()) {
                break;
            }
            if (ring->has_pending()) {
                wait_one_job();
                continue;
            }
            retry_temp_buffer_once();
            if (!temp_result_buffer.empty()) {
                throw std::runtime_error(
                    "Deferred multi-exact result entries remain after early-stop without pending jobs");
            }
            break;
        }
        candidate_set.pop();

        const hnswlib::tableint current_node_id = current.second;
        int* data = reinterpret_cast<int*>(index.get_linklist0(current_node_id));
        const size_t size = index.getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));

        neighbor_ids.clear();
        frontier_candidates.clear();
        for (std::vector<size_t>& leaf_blocks : blocks_by_leaf) {
            leaf_blocks.clear();
        }
        for (std::vector<uint8_t>& block_marks : pending_fid_block_marks) {
            std::fill(block_marks.begin(), block_marks.end(), 0);
        }

        // Stage 2b: gather unvisited neighbors, apply traversal gate, and collect missing FID blocks.
        for (size_t j = 1; j <= size; ++j) {
            const hnswlib::tableint candidate_id = static_cast<hnswlib::tableint>(*(data + j));
            if (candidate_id >= index.cur_element_count) {
                throw std::runtime_error("Corrupted graph link while traversing level-0");
            }
            if (visited[candidate_id] == tag) {
                continue;
            }
            visited[candidate_id] = tag;

            const size_t node_id = static_cast<size_t>(candidate_id);
            const bool traversal_left = traversal_leaf_match(
                runtime.leaves[0],
                &cache->leaves[0],
                node_id,
                (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
            const bool traversal_allowed =
                traversal_left ||
                traversal_leaf_match(
                    runtime.leaves[1],
                    &cache->leaves[1],
                    node_id,
                    (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
            if (kMeasureInSearchStats) ++call_stats->filter_eval_calls;
            if (!traversal_allowed) {
                continue;
            }

            neighbor_ids.push_back(candidate_id);
            FrontierCandidate entry;
            entry.candidate_id = candidate_id;
            entry.deleted = index.isMarkedDeleted(candidate_id);
            frontier_candidates.push_back(entry);

            for (size_t leaf_idx = 0; leaf_idx < runtime.leaves.size(); ++leaf_idx) {
                const MultiEqLeafRuntime& leaf = runtime.leaves[leaf_idx];
                if (leaf.impossible || leaf.fid_storage.block_size == 0) {
                    continue;
                }
                const size_t block_id = static_cast<size_t>(candidate_id) / leaf.fid_storage.block_size;
                if (block_id < cache->leaves[leaf_idx].fid_state.size() &&
                    cache->leaves[leaf_idx].fid_state[block_id] == kBlockNotRequested &&
                    block_id < pending_fid_block_marks[leaf_idx].size() &&
                    pending_fid_block_marks[leaf_idx][block_id] == 0) {
                    pending_fid_block_marks[leaf_idx][block_id] = 1;
                    blocks_by_leaf[leaf_idx].push_back(block_id);
                }
            }
        }

        // Stage 3: submit async FID scans for this expansion (non-blocking).
        const auto fid_submit_start = std::chrono::steady_clock::now();
        const uint64_t fid_jobs_submitted = submit_fid_scan_jobs(
            ring,
            runtime,
            blocks_by_leaf,
            cache,
            (kMeasureInSearchStats ? &call_stats->decomp : nullptr));
        if (kMeasureInSearchStats) {
            call_stats->fid_jobs_submitted += fid_jobs_submitted;
            call_stats->fid_submit_time_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - fid_submit_start).count());
        }
        const bool had_fid_jobs = (fid_jobs_submitted > 0);
        if (had_fid_jobs) {
            ++call_stats->fid_decomp_expansions;
        }

        // Stage 4: compute distances for traversal-passed neighbors.
        const auto dist_start = std::chrono::steady_clock::now();
        for (FrontierCandidate& entry : frontier_candidates) {
            entry.dist = index.fstdistfunc_(
                query_data,
                index.getDataByInternalId(entry.candidate_id),
                index.dist_func_param_);
        }
        if (had_fid_jobs) {
            call_stats->dist_calc_fid_expan_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - dist_start).count());
        }

        // Stage 5: update frontier immediately, defer result checks until FID becomes ready.
        for (const FrontierCandidate& entry : frontier_candidates) {
            const bool consider = (top_candidates.size() < ef || lower_bound > entry.dist);
            if (!consider) {
                continue;
            }

            candidate_set.emplace(-entry.dist, entry.candidate_id);
            const TwoLeafResultDecision decision = evaluate_result_entry(entry);
            if (!decision.decided) {
                temp_result_buffer.push_back(entry);
                if (kMeasureInSearchStats) {
                    call_stats->deferred_max_pending =
                        std::max<uint64_t>(
                            call_stats->deferred_max_pending,
                            static_cast<uint64_t>(temp_result_buffer.size()));
                }
                continue;
            }
            if (!entry.deleted) {
                if (kMeasureInSearchStats) ++call_stats->fid_ready_candidates;
            }
            if (decision.allowed) {
                push_result_candidate_if_allowed(entry);
            }
        }

        // Stage 6: non-blocking completion check and deferred-result retry.
        const uint64_t ready_jobs_after = poll_ready_jobs();
        if (!temp_result_buffer.empty() &&
            (ready_jobs_after > 0 || !ring->has_pending())) {
            retry_temp_buffer_once();
        }

        // Keep pruning effective: if no accepted result exists yet, wait for at least one
        // FID completion to avoid over-expanding candidate_set with lower_bound=inf.
        if (top_candidates.empty() && !temp_result_buffer.empty() && ring->has_pending()) {
            wait_one_job();
            poll_ready_jobs();
            retry_temp_buffer_once();
        }
    }

    // Drain any tail async completions needed for deferred entries.
    while (!temp_result_buffer.empty() && ring->has_pending()) {
        wait_one_job();
        retry_temp_buffer_once();
    }
    retry_temp_buffer_once();
    if (!temp_result_buffer.empty()) {
        throw std::runtime_error(
            "Deferred multi-exact result entries remain after async drain");
    }

    // Stage 6: trim to top-k and emit results in ascending distance order.
    while (top_candidates.size() > k) {
        top_candidates.pop();
    }

    size_t sz = top_candidates.size();
    result.resize(sz);
    while (!top_candidates.empty()) {
        const Pair<DistT> item = top_candidates.top();
        top_candidates.pop();
        result[--sz] = std::make_pair(item.first, index.getExternalLabel(item.second));
    }

    index.visited_list_pool_->releaseVisitedList(vl);
    return result;
}

template <typename DistT, typename QueryT>
std::priority_queue<std::pair<DistT, hnswlib::labeltype>> build_enns_heap(
    const hnswlib::HierarchicalNSW<DistT>& index,
    const QueryT* qptr,
    size_t k,
    const std::vector<FilteredCandidate>& filtered_candidates) {
    std::priority_queue<std::pair<DistT, hnswlib::labeltype>> heap;
    for (const FilteredCandidate& candidate : filtered_candidates) {
        const char* data_ptr = index.getDataByInternalId(candidate.internal_id);
        const DistT dist = index.fstdistfunc_(qptr, data_ptr, index.dist_func_param_);

        if (heap.size() < k) {
            heap.emplace(dist, candidate.label);
        } else if (dist < heap.top().first) {
            heap.pop();
            heap.emplace(dist, candidate.label);
        }
    }
    return heap;
}

bool metadata_matches_filter(
    hnswlib::labeltype label,
    const MetadataTable& metadata,
    const filter_expr::Expression& expr) {
    auto row_it = metadata.rows.find(static_cast<size_t>(label));
    if (row_it == metadata.rows.end()) {
        return false;
    }
    const auto& row = row_it->second;
    auto accessor = [&](const std::string& field) -> std::optional<std::string_view> {
        auto it = row.find(field);
        if (it == row.end()) {
            return std::nullopt;
        }
        return std::string_view(it->second);
    };
    return expr.evaluate(accessor);
}

template <typename DistT, typename SpaceT, typename QueryT>
RunStats run_search_typed(
    const Args& args,
    int dim,
    const DenseVectors<QueryT>& queries,
    const compass_iaa_filter::CompassIaaFilterEngine& engine,
    const MetadataTable& metadata,
    const filter_expr::Expression& expr,
    const AsyncMultiEqRuntime* async_runtime) {
    SpaceT space(static_cast<size_t>(dim));
    hnswlib::HierarchicalNSW<DistT> index(&space, args.graph_path);
    index.setEf(static_cast<size_t>(args.ef));

    if (engine.num_elements() != index.getCurrentElementCount()) {
        throw std::runtime_error(
            "FID/TB manifest n_elements does not match graph element count: manifest=" +
            std::to_string(engine.num_elements()) +
            ", graph=" + std::to_string(index.getCurrentElementCount()));
    }

    if (async_runtime == nullptr || !async_runtime->enabled) {
        throw std::runtime_error("Async multiple-em runtime is not initialized");
    }

    RunStats stats;
    stats.execution_mode = "async_multi_eq";
    const filter_search_energy::PackageEnergyMeter energy_meter =
        filter_search_energy::PackageEnergyMeter::CreateForPackages();
    stats.energy_measurement_status =
        energy_meter.available() ? "available" : "unavailable";
    if (!energy_meter.available()) {
        stats.energy_measurement_detail = energy_meter.status();
    }
    auto note_energy_read_failure = [&](const std::string& message) {
        ++stats.energy_read_failures;
        if (stats.energy_measurement_status == "available") {
            stats.energy_measurement_status = "partial";
        }
        if (stats.energy_measurement_detail.empty()) {
            stats.energy_measurement_detail = message;
        }
    };
    const size_t total_elements = index.getCurrentElementCount();

    std::vector<FilteredCandidate> filtered_candidates;
    filtered_candidates.reserve(total_elements);
    for (size_t internal = 0; internal < total_elements; ++internal) {
        const hnswlib::tableint iid = static_cast<hnswlib::tableint>(internal);
        const hnswlib::labeltype label = index.getExternalLabel(iid);
        if (metadata_matches_filter(label, metadata, expr)) {
            filtered_candidates.push_back(FilteredCandidate{iid, label});
        }
    }

    stats.total_elements = total_elements;
    stats.selectivity_count = filtered_candidates.size();
    if (total_elements > 0) {
        stats.selectivity_ratio =
            static_cast<double>(stats.selectivity_count) / static_cast<double>(total_elements);
    }

    size_t query_count = static_cast<size_t>(queries.num);
    if (args.num_queries > 0) {
        query_count = std::min(query_count, static_cast<size_t>(args.num_queries));
    }
    if (query_count == 0) {
        throw std::runtime_error("No query vectors available after applying --num-queries/--max-queries");
    }

    std::ofstream topk_out;
    if (!args.topk_out.empty()) {
        fs::path out_path(args.topk_out);
        if (!out_path.parent_path().empty()) {
            fs::create_directories(out_path.parent_path());
        }
        topk_out.open(args.topk_out);
        if (!topk_out.is_open()) {
            throw std::runtime_error("Failed to open --topk-out: " + args.topk_out);
        }
        topk_out << "query_id\tresults(id:dist,...)\n";
    }

    std::ofstream per_query_out;
    if (!args.per_query_out.empty()) {
        fs::path out_path(args.per_query_out);
        if (!out_path.parent_path().empty()) {
            fs::create_directories(out_path.parent_path());
        }
        per_query_out.open(args.per_query_out);
        if (!per_query_out.is_open()) {
            throw std::runtime_error("Failed to open --per-query-out: " + args.per_query_out);
        }
        per_query_out
            << "query_id,recall_at_k,enns_size,anns_size,filter_time_ms,search_time_ms,"
            << "lz4_decompress_time_ms,iaa_decompress_time_ms,fid_blocks_decompressed,tb_blocks_decompressed,"
            << "fid_cache_hits,tb_cache_hits,tb_predicate_blocks_touched,tb_predicate_output_bytes\n";
    }

    const bool capture_per_query = per_query_out.is_open();
    if (capture_per_query) {
        stats.per_query_metrics.reserve(query_count);
    }

    AsyncMultiEqQueryCache query_cache = make_preallocated_query_cache(*async_runtime);
    AsyncJobRing async_ring(128, 64, max_ring_output_capacity(*async_runtime));

    // Untimed warm-up to prefault/touch async paths before measured queries.
    if (query_count > 0) {
        const QueryT* warmup_qptr = queries.values.data();
        SearchCallStats warmup_stats;
        reset_preallocated_query_cache(*async_runtime, &query_cache);
        (void)search_with_async_multi_eq_filter<DistT, QueryT>(
            index,
            warmup_qptr,
            static_cast<size_t>(args.k),
            static_cast<size_t>(args.ef),
            *async_runtime,
            &query_cache,
            &async_ring,
            &warmup_stats);
        async_ring.flush();
    }

    decomposition::Collector decomposition_recorder(args.decomposition_out);
    size_t returned_results = 0;

    for (size_t qid = 0; qid < query_count; ++qid) {
        const QueryT* qptr = queries.values.data() + qid * static_cast<size_t>(queries.dim);

        SearchCallStats call_stats;
        reset_preallocated_query_cache(*async_runtime, &query_cache);
        filter_search_energy::PackageEnergySnapshot energy_before;
        filter_search_energy::PackageEnergySnapshot energy_after;
        bool have_energy_before = false;
        if (energy_meter.available()) {
            std::string energy_error;
            have_energy_before = energy_meter.try_read(&energy_before, &energy_error);
            if (!have_energy_before) {
                note_energy_read_failure(energy_error);
            }
        }

        const auto search_start = std::chrono::steady_clock::now();
        decomposition_recorder.begin(qid, search_start);
        std::vector<std::pair<DistT, hnswlib::labeltype>> result =
            search_with_async_multi_eq_filter<DistT, QueryT>(
                index,
                qptr,
                static_cast<size_t>(args.k),
                static_cast<size_t>(args.ef),
                *async_runtime,
                &query_cache,
                &async_ring,
                &call_stats);
        const auto search_end = std::chrono::steady_clock::now();
        decomposition_recorder.finish(search_end);
        if (have_energy_before) {
            std::string energy_error;
            if (energy_meter.try_read(&energy_after, &energy_error)) {
                stats.search_energy_joules +=
                    filter_search_energy::PackageEnergyMeter::delta_joules(
                        energy_before,
                        energy_after);
                ++stats.energy_queries_measured;
            } else {
                note_energy_read_failure(energy_error);
            }
        }

        const uint64_t query_search_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(search_end - search_start).count());
        // Preserve the native, excluded final drain boundary.
        decomposition_recorder.begin_safety_drain(std::chrono::steady_clock::now());
        async_ring.flush();
        decomposition_recorder.end_safety_drain(std::chrono::steady_clock::now());

        decomposition_recorder.write_query();

        std::priority_queue<std::pair<DistT, hnswlib::labeltype>> enns_heap =
            build_enns_heap(index, qptr, static_cast<size_t>(args.k), filtered_candidates);

        std::unordered_set<hnswlib::labeltype> enns_labels;
        enns_labels.reserve(enns_heap.size() * 2 + 1);
        while (!enns_heap.empty()) {
            enns_labels.insert(enns_heap.top().second);
            enns_heap.pop();
        }

        std::unordered_set<hnswlib::labeltype> anns_labels;
        anns_labels.reserve(result.size() * 2 + 1);
        for (const auto& item : result) {
            anns_labels.insert(item.second);
        }

        size_t overlap = 0;
        for (hnswlib::labeltype label : enns_labels) {
            if (anns_labels.find(label) != anns_labels.end()) {
                ++overlap;
            }
        }

        const size_t enns_size = enns_labels.size();
        if (enns_size < static_cast<size_t>(args.k)) {
            ++stats.queries_with_enns_lt_k;
        }

        double recall = 0.0;
        if (enns_size == 0) {
            recall = result.empty() ? 1.0 : 0.0;
        } else {
            const size_t denom = std::min(static_cast<size_t>(args.k), enns_size);
            recall = static_cast<double>(overlap) / static_cast<double>(denom);
        }

        stats.recall_sum += recall;
        stats.filter_eval_calls += call_stats.filter_eval_calls;
        stats.filter_eval_time_ns += call_stats.filter_eval_time_ns;
        stats.filter_time_total_ns += call_stats.filter_eval_time_ns;
        stats.search_time_total_ns += query_search_ns;
        stats.search_loop_time_ns += query_search_ns;

        stats.iaa_decompress_time_ns += call_stats.decomp.iaa_decompress_time_ns;
        stats.fid_blocks_decompressed += call_stats.decomp.fid_blocks_decompressed;
        stats.tb_blocks_decompressed += call_stats.decomp.tb_blocks_decompressed;
        stats.fid_cache_hits += call_stats.decomp.fid_cache_hits;
        stats.tb_cache_hits += call_stats.decomp.tb_cache_hits;
        stats.tb_predicate_blocks_touched += call_stats.tb_predicate_blocks_touched;
        stats.tb_predicate_output_bytes += call_stats.tb_predicate_output_bytes;
        stats.fid_bytes_decompressed += call_stats.decomp.fid_bytes_decompressed;
        stats.tb_bytes_decompressed += call_stats.decomp.tb_bytes_decompressed;
        stats.fid_ready_candidates += call_stats.fid_ready_candidates;
        stats.deferred_retry_rounds += call_stats.deferred_retry_rounds;
        stats.fid_jobs_submitted += call_stats.fid_jobs_submitted;
        stats.tb_jobs_submitted += call_stats.tb_jobs_submitted;
        stats.job_poll_calls += call_stats.job_poll_calls;
        stats.job_poll_ready += call_stats.job_poll_ready;
        stats.job_wait_calls += call_stats.job_wait_calls;
        stats.deferred_max_pending =
            std::max(stats.deferred_max_pending, call_stats.deferred_max_pending);
        stats.tb_prefetch_wait_ns += call_stats.tb_prefetch_wait_ns;
        stats.frontier_empty_wait_ns += call_stats.frontier_empty_wait_ns;
        stats.early_stop_wait_ns += call_stats.early_stop_wait_ns;
        stats.deferred_drain_wait_ns += call_stats.deferred_drain_wait_ns;
        stats.tb_submit_time_ns += call_stats.tb_submit_time_ns;
        stats.tb_wait_time_ns += call_stats.tb_wait_time_ns;
        stats.fid_submit_time_ns += call_stats.fid_submit_time_ns;
        stats.fid_wait_time_ns += call_stats.fid_wait_time_ns;
        stats.upper_layer_time_ns += call_stats.upper_layer_time_ns;
        stats.fid_decomp_expansions += call_stats.fid_decomp_expansions;
        stats.dist_calc_fid_expan_ns += call_stats.dist_calc_fid_expan_ns;

        returned_results += result.size();

        if (topk_out.is_open()) {
            topk_out << qid << '\t';
            for (size_t i = 0; i < result.size(); ++i) {
                if (i > 0) {
                    topk_out << ',';
                }
                topk_out << result[i].second << ':' << static_cast<double>(result[i].first);
            }
            topk_out << '\n';
        }

        if (capture_per_query) {
            QueryMetrics m;
            m.qid = qid;
            m.recall_at_k = recall;
            m.enns_size = enns_size;
            m.anns_size = result.size();
            m.filter_time_ns = call_stats.filter_eval_time_ns;
            m.search_time_ns = query_search_ns;

            m.iaa_decompress_time_ns = call_stats.decomp.iaa_decompress_time_ns;
            m.fid_blocks_decompressed = call_stats.decomp.fid_blocks_decompressed;
            m.tb_blocks_decompressed = call_stats.decomp.tb_blocks_decompressed;
            m.fid_cache_hits = call_stats.decomp.fid_cache_hits;
            m.tb_cache_hits = call_stats.decomp.tb_cache_hits;
            m.tb_predicate_blocks_touched = call_stats.tb_predicate_blocks_touched;
            m.tb_predicate_output_bytes = call_stats.tb_predicate_output_bytes;
            stats.per_query_metrics.push_back(m);

            per_query_out
                << qid << ','
                << std::fixed << std::setprecision(6) << recall << ','
                << enns_size << ','
                << result.size() << ','
                << std::setprecision(6) << (static_cast<double>(call_stats.filter_eval_time_ns) / 1e6) << ','
                << std::setprecision(6) << (static_cast<double>(query_search_ns) / 1e6) << ','
                << std::setprecision(6) << (static_cast<double>(call_stats.decomp.iaa_decompress_time_ns) / 1e6) << ','
                << std::setprecision(6) << (static_cast<double>(call_stats.decomp.iaa_decompress_time_ns) / 1e6) << ','
                << call_stats.decomp.fid_blocks_decompressed << ','
                << call_stats.decomp.tb_blocks_decompressed << ','
                << call_stats.decomp.fid_cache_hits << ','
                << call_stats.decomp.tb_cache_hits << ','
                << call_stats.tb_predicate_blocks_touched << ','
                << call_stats.tb_predicate_output_bytes
                << '\n';
        }
    }

    stats.query_count = query_count;
    stats.returned_results = returned_results;
    stats.average_recall_at_k =
        (query_count > 0) ? (stats.recall_sum / static_cast<double>(query_count)) : 0.0;
    return stats;
}

std::string build_summary(
    const Args& args,
    const VecFileInfo& query_info,
    const IndexFileInfo& index_info,
    const std::string& index_vector_type,
    size_t index_dim,
    const MetadataTable& metadata,
    const filter_expr::Expression& expr,
    const RunStats& stats,
    const AsyncMultiEqRuntime& runtime) {
    const double loop_ms = static_cast<double>(stats.search_loop_time_ns) / 1e6;
    const double avg_query_ms =
        (stats.query_count > 0) ? (loop_ms / static_cast<double>(stats.query_count)) : 0.0;
    const double filter_ms = static_cast<double>(stats.filter_eval_time_ns) / 1e6;
    const double avg_filter_ns =
        (stats.filter_eval_calls > 0)
            ? (static_cast<double>(stats.filter_eval_time_ns) / static_cast<double>(stats.filter_eval_calls))
            : 0.0;
    const double avg_filter_per_query_ms =
        (stats.query_count > 0)
            ? (static_cast<double>(stats.filter_time_total_ns) / 1e6 / static_cast<double>(stats.query_count))
            : 0.0;
    const double avg_search_per_query_ms =
        (stats.query_count > 0)
            ? (static_cast<double>(stats.search_time_total_ns) / 1e6 / static_cast<double>(stats.query_count))
            : 0.0;

    const double decomp_ms = static_cast<double>(stats.iaa_decompress_time_ns) / 1e6;
    const double avg_decomp_per_query_ms =
        (stats.query_count > 0)
            ? (decomp_ms / static_cast<double>(stats.query_count))
            : 0.0;
    const double qps =
        (stats.search_loop_time_ns > 0)
            ? (static_cast<double>(stats.query_count) * 1e9 / static_cast<double>(stats.search_loop_time_ns))
            : 0.0;
    const double avg_power_watts =
        (stats.search_time_total_ns > 0)
            ? (stats.search_energy_joules * 1e9 /
                static_cast<double>(stats.search_time_total_ns))
            : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "compass_search_w_iaa summary\n";
    oss << "dataset_type: " << args.dataset_type << "\n";
    oss << "query_path: " << args.query_path << "\n";
    oss << "graph_path: " << args.graph_path << "\n";
    oss << "fidtb_manifest: " << args.fidtb_manifest << "\n";
    oss << "fid_block_size_bytes: " << args.fid_block_size_bytes << "\n";
    oss << "tb_block_size_bytes: " << args.tb_block_size_bytes << "\n";
    oss << "index_elements: " << index_info.cur_element_count << "\n";
    oss << "index_dimension: " << index_dim << "\n";
    oss << "index_vector_type: " << index_vector_type << "\n";
    oss << "query_num: " << query_info.num << ", query_dim: " << query_info.dim << "\n";
    oss << "queries_requested: "
        << (args.num_queries > 0 ? std::to_string(args.num_queries) : std::string("all")) << "\n";
    oss << "k: " << args.k << ", ef: " << args.ef << "\n";
    oss << "filter: " << expr.source() << "\n";
    oss << "execution_mode: " << stats.execution_mode << "\n";
    oss << "multi_exact_fields: " << runtime.left_field << "," << runtime.right_field << "\n";
    oss << "multi_exact_operator: " << logical_op_name(runtime.logical_op) << "\n";
    if (runtime.leaves.size() >= 2) {
        const std::string left_bucket =
            runtime.leaves[0].impossible
                ? std::string("NA")
                : std::to_string(static_cast<int>(runtime.leaves[0].target_bucket));
        const std::string right_bucket =
            runtime.leaves[1].impossible
                ? std::string("NA")
                : std::to_string(static_cast<int>(runtime.leaves[1].target_bucket));
        oss << "multi_exact_bucket_ids: " << left_bucket << "," << right_bucket << "\n";
        oss << "multi_exact_field_buckets: "
            << runtime.left_field << ":" << left_bucket << ","
            << runtime.right_field << ":" << right_bucket << "\n";
    }
    oss << "traversal_rule: leaf_or\n";
    oss << "result_rule: predicate_op\n";

    // Keep legacy metadata_* keys for script compatibility.
    oss << "metadata_total_labels: " << metadata.total_labels << "\n";
    oss << "metadata_populated_labels: " << metadata.populated_rows << "\n";
    oss << "metadata_missing_labels: " << metadata.missing_rows << "\n";
    oss << "metadata_invalid_rows: " << metadata.invalid_rows << "\n";
    oss << "metadata_dropped_rows: " << metadata.dropped_rows << "\n";

    oss << "selectivity_count: " << stats.selectivity_count << "\n";
    oss << "selectivity_ratio: " << stats.selectivity_ratio << "\n";
    oss << "queries_executed: " << stats.query_count << "\n";
    oss << "results_returned_total: " << stats.returned_results << "\n";
    oss << "average_recall_at_k: " << stats.average_recall_at_k << "\n";
    oss << "queries_with_enns_lt_k: " << stats.queries_with_enns_lt_k << "\n";

    oss << "search_loop_time_ms: " << loop_ms << "\n";
    oss << "avg_query_time_ms: " << avg_query_ms << "\n";
    oss << "qps: " << qps << "\n";
    oss << "energy_measurement_status: " << stats.energy_measurement_status << "\n";
    if (!stats.energy_measurement_detail.empty()) {
        oss << "energy_measurement_detail: " << stats.energy_measurement_detail << "\n";
    }
    oss << "energy_queries_measured: " << stats.energy_queries_measured << "\n";
    oss << "energy_read_failures: " << stats.energy_read_failures << "\n";
    oss << "search_energy_joules: " << stats.search_energy_joules << "\n";
    oss << "average_power_watts: " << avg_power_watts << "\n";

    oss << "filter_eval_calls: " << stats.filter_eval_calls << "\n";
    oss << "filter_eval_time_ms: " << filter_ms << "\n";
    oss << "avg_filter_eval_ns: " << avg_filter_ns << "\n";
    oss << "avg_filter_time_per_query_ms: " << avg_filter_per_query_ms << "\n";
    oss << "avg_search_time_per_query_ms: " << avg_search_per_query_ms << "\n";

    // Keep the legacy key for compatibility with scripts that parse previous output.
    oss << "lz4_decompress_time_ms: " << decomp_ms << "\n";
    oss << "iaa_decompress_time_ms: " << decomp_ms << "\n";
    oss << "avg_decompress_time_per_query_ms: " << avg_decomp_per_query_ms << "\n";
    oss << "fid_blocks_decompressed: " << stats.fid_blocks_decompressed << "\n";
    oss << "tb_blocks_decompressed: " << stats.tb_blocks_decompressed << "\n";
    oss << "fid_cache_hits: " << stats.fid_cache_hits << "\n";
    oss << "tb_cache_hits: " << stats.tb_cache_hits << "\n";
    oss << "fid_bytes_decompressed: " << stats.fid_bytes_decompressed << "\n";
    oss << "tb_bytes_decompressed: " << stats.tb_bytes_decompressed << "\n";
    oss << "tb_predicate_blocks_touched: " << stats.tb_predicate_blocks_touched << "\n";
    oss << "tb_predicate_output_bytes: " << stats.tb_predicate_output_bytes << "\n";
    oss << "async_tb_jobs_submitted: " << stats.tb_jobs_submitted << "\n";
    oss << "async_fid_jobs_submitted: " << stats.fid_jobs_submitted << "\n";
    oss << "async_job_poll_calls: " << stats.job_poll_calls << "\n";
    oss << "async_job_poll_ready: " << stats.job_poll_ready << "\n";
    oss << "async_job_wait_calls: " << stats.job_wait_calls << "\n";
    oss << "async_fid_ready_candidates: " << stats.fid_ready_candidates << "\n";
    oss << "async_deferred_retry_rounds: " << stats.deferred_retry_rounds << "\n";
    oss << "async_deferred_max_pending: " << stats.deferred_max_pending << "\n";
    oss << "async_wait_tb_prefetch_ms: "
        << (static_cast<double>(stats.tb_prefetch_wait_ns) / 1e6) << "\n";
    oss << "async_wait_frontier_empty_ms: "
        << (static_cast<double>(stats.frontier_empty_wait_ns) / 1e6) << "\n";
    oss << "async_wait_early_stop_ms: "
        << (static_cast<double>(stats.early_stop_wait_ns) / 1e6) << "\n";
    oss << "async_wait_deferred_drain_ms: "
        << (static_cast<double>(stats.deferred_drain_wait_ns) / 1e6) << "\n";
    oss << "async_time_tb_submit_ms: "
        << (static_cast<double>(stats.tb_submit_time_ns) / 1e6) << "\n";
    oss << "async_time_tb_wait_ms: "
        << (static_cast<double>(stats.tb_wait_time_ns) / 1e6) << "\n";
    oss << "async_time_fid_submit_ms: "
        << (static_cast<double>(stats.fid_submit_time_ns) / 1e6) << "\n";
    oss << "async_time_fid_wait_ms: "
        << (static_cast<double>(stats.fid_wait_time_ns) / 1e6) << "\n";
    oss << "upper_layer_time_ms: " << (static_cast<double>(stats.upper_layer_time_ns) / 1e6) << "\n";
    oss << "avg_upper_layer_time_per_query_us: "
        << (stats.query_count > 0 ? static_cast<double>(stats.upper_layer_time_ns) / 1e3 / static_cast<double>(stats.query_count) : 0.0) << "\n";
    oss << "fid_decomp_expansions: " << stats.fid_decomp_expansions << "\n";
    oss << "dist_calc_fid_expan_time_ms: " << (static_cast<double>(stats.dist_calc_fid_expan_ns) / 1e6) << "\n";
    oss << "avg_dist_calc_fid_expan_us: "
        << (stats.fid_decomp_expansions > 0 ? static_cast<double>(stats.dist_calc_fid_expan_ns) / 1e3 / static_cast<double>(stats.fid_decomp_expansions) : 0.0) << "\n";

    if (stats.queries_with_enns_lt_k > 0) {
        oss << "warning: filtering condition is too restrictive for k on "
            << stats.queries_with_enns_lt_k << " queries\n";
    }
    return oss.str();
}

void write_summary_if_needed(const std::string& summary_text, const std::string& summary_path) {
    if (summary_path.empty()) {
        return;
    }
    fs::path out(summary_path);
    if (!out.parent_path().empty()) {
        fs::create_directories(out.parent_path());
    }
    std::ofstream ofs(summary_path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to write --summary-out: " + summary_path);
    }
    ofs << summary_text;
}

MetadataTable load_ground_truth_metadata(
    const Args& args,
    const std::unordered_set<std::string>& fields,
    size_t num_labels) {
    const bool is_sift_family =
        (args.dataset_type == "sift" || args.dataset_type == "sift1m" || args.dataset_type == "sift1b");
    if (is_sift_family) {
        return filter_search_io::load_csv_metadata(
            args.metadata_csv, fields, args.id_column, num_labels);
    }
    return filter_search_io::load_jsonl_metadata(
        args.payload_jsonl, fields, num_labels);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);

        const VecFileInfo query_info = filter_search_io::inspect_vector_file(args.query_path);
        const IndexFileInfo index_info = filter_search_io::inspect_hnsw_index_file(args.graph_path);

        filter_expr::Expression expr(args.filter_expression);
        std::unordered_set<std::string> fields = expr.referenced_fields();
        if (fields.empty()) {
            throw std::runtime_error("Filter expression did not reference any fields");
        }

        const compass_iaa_filter::CompassIaaFilterEngine engine =
            compass_iaa_filter::CompassIaaFilterEngine::Build(
                args.fidtb_manifest,
                args.filter_expression,
                fields,
                args.fid_block_size_bytes,
                args.tb_block_size_bytes);
        const AsyncMultiEqRuntime async_runtime = build_async_multi_eq_runtime(args, engine);

        const bool query_is_fvecs = filter_search_io::ends_with(args.query_path, ".fvecs");
        const size_t query_elem_bytes = query_is_fvecs ? sizeof(float) : sizeof(uint8_t);
        const std::string index_vector_type = query_is_fvecs ? "fvecs" : "bvecs";

        if (index_info.data_size_bytes % query_elem_bytes != 0) {
            std::ostringstream oss;
            oss << "Graph/query type mismatch: index data size bytes " << index_info.data_size_bytes
                << " is not divisible by query element size " << query_elem_bytes;
            throw std::runtime_error(oss.str());
        }

        const size_t index_dim = index_info.data_size_bytes / query_elem_bytes;
        if (index_dim == 0) {
            throw std::runtime_error("Derived graph index dimension is zero");
        }
        if (index_dim != static_cast<size_t>(query_info.dim)) {
            std::ostringstream oss;
            oss << "Graph/query dimension mismatch: index dim " << index_dim
                << " vs query dim " << query_info.dim;
            throw std::runtime_error(oss.str());
        }

        MetadataTable metadata = load_ground_truth_metadata(
            args, fields, index_info.cur_element_count);
        if (metadata.missing_rows > 0) {
            std::cerr << "Warning: " << metadata.missing_rows
                      << " labels do not have metadata for referenced fields\n";
        }
        if (metadata.invalid_rows > 0) {
            std::cerr << "Warning: " << metadata.invalid_rows
                      << " metadata rows were invalid\n";
        }
        if (metadata.dropped_rows > 0) {
            std::cerr << "Warning: " << metadata.dropped_rows
                      << " metadata rows were dropped\n";
        }

        RunStats stats;
        if (query_is_fvecs) {
            DenseVectors<float> queries = filter_search_io::read_fvecs(args.query_path);
            stats = run_search_typed<float, hnswlib::L2Space, float>(
                args,
                static_cast<int>(index_dim),
                queries,
                engine,
                metadata,
                expr,
                &async_runtime);
        } else {
            DenseVectors<uint8_t> queries = filter_search_io::read_bvecs(args.query_path);
            stats = run_search_typed<int, hnswlib::L2SpaceI, uint8_t>(
                args,
                static_cast<int>(index_dim),
                queries,
                engine,
                metadata,
                expr,
                &async_runtime);
        }

        const std::string summary = build_summary(
            args,
            query_info,
            index_info,
            index_vector_type,
            index_dim,
            metadata,
            expr,
            stats,
            async_runtime);
        std::cout << summary;
        write_summary_if_needed(summary, args.summary_out);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

// ./compass_search_w_iaa_async.run \
//   --dataset-type sift1m \
//   --graph /storage/jykang5/compass_graphs/sift_m128_efc200.bin \
//   --query /storage/jykang5/compass_base_query/sift1m_query.fvecs \
//   --fidtb-manifest /storage/jykang5/fid_tb/n_filter_100/sift1m/manifest.json \
//   --filter "synthetic_id_bucket == 0" \
//   --k 10 \
//   --ef 200 \
//   --num-queries 100 \
//   --summary-out /tmp/iaa_async_summary.txt \
//   --per-query-out /tmp/iaa_async_per_query.csv
