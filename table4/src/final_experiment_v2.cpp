// Final Experiment v2: REAP v3 vs Overlay-Only with recall verification.
// 1. Compute filtered ground truth (brute-force)
// 2. Verify both modes produce identical recall
// 3. Warmup + N measurement runs averaged for QPS
// 4. Memory footprint comparison

#include "filter_search_hnswlib/hnswlib.h"
#include "filter_search_iaa/compass_iaa_filter.h"
#include "filter_expr.h"
#include "io_utils.h"
#include "build_fid_tb/json.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static constexpr size_t kMaxBuckets = 256;
static constexpr size_t kTbBytesPerNode = 32;
enum class BlockState : uint8_t { NOT_LOADED = 0, IN_PROGRESS = 1, READY = 2 };

// ============================================================
// Filter engines — BOTH use identical traversal logic (FID→TB)
// ============================================================
struct OverlayOnlyEngine {
    std::vector<uint8_t> fid_raw;
    std::vector<uint8_t> tb_raw;
    std::bitset<kMaxBuckets> allowed_buckets;
    std::array<uint8_t, kTbBytesPerNode> allowed_mask{};

    bool allow_traversal(size_t nid) const {
        if (allowed_buckets.test(fid_raw[nid])) return true;
        const size_t base = nid * kTbBytesPerNode;
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if ((tb_raw[base + i] & allowed_mask[i]) != 0) return true;
        return false;
    }
    bool allow_result(size_t nid) const {
        return allowed_buckets.test(fid_raw[nid]);
    }
};

struct ReapV3Engine {
    std::vector<uint8_t> tb_raw;
    std::unique_ptr<std::atomic<uint8_t>[]> tb_block_state;
    size_t tb_block_size = 0, tb_num_blocks = 0;
    const compass_iaa_filter::detail::IaaBlockStorage* tb_compressed = nullptr;

    std::vector<uint8_t> fid_raw;
    std::unique_ptr<std::atomic<uint8_t>[]> fid_block_state;
    size_t fid_block_size = 0, fid_num_blocks = 0;
    const compass_iaa_filter::detail::IaaBlockStorage* fid_compressed = nullptr;

    std::bitset<kMaxBuckets> allowed_buckets;
    std::array<uint8_t, kTbBytesPerNode> allowed_mask{};

    void ensure_block(std::vector<uint8_t>& raw, std::atomic<uint8_t>& state,
                      const compass_iaa_filter::detail::IaaBlockStorage& storage,
                      size_t block_id, size_t block_size,
                      compass_iaa_filter::detail::QplJobHandle* decomp) {
        auto s = static_cast<BlockState>(state.load(std::memory_order_acquire));
        if (s == BlockState::READY) return;
        if (s == BlockState::NOT_LOADED) {
            uint8_t exp = 0;
            if (state.compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
                size_t raw_len = storage.raw_block_sizes[block_id];
                qpl_job* job = decomp->job();
                job->op = qpl_op_decompress;
                job->next_in_ptr = const_cast<uint8_t*>(storage.compressed_blocks[block_id].data());
                job->available_in = static_cast<uint32_t>(storage.compressed_blocks[block_id].size());
                job->next_out_ptr = raw.data() + block_id * block_size;
                job->available_out = static_cast<uint32_t>(raw_len);
                job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST;
                qpl_execute_job(job);
                state.store(2, std::memory_order_release);
                return;
            }
        }
        while (state.load(std::memory_order_acquire) != 2) {}
    }

    // Same traversal logic as Overlay-Only: FID first, then TB
    bool allow_traversal(size_t nid, compass_iaa_filter::detail::QplJobHandle* decomp) {
        // Ensure FID block
        size_t fid_bid = nid / fid_block_size;
        ensure_block(fid_raw, fid_block_state[fid_bid], *fid_compressed, fid_bid, fid_block_size, decomp);
        if (allowed_buckets.test(fid_raw[nid])) return true;

        // Ensure TB block
        size_t tb_byte = nid * kTbBytesPerNode;
        size_t tb_bid_s = tb_byte / tb_block_size;
        size_t tb_bid_e = (tb_byte + kTbBytesPerNode - 1) / tb_block_size;
        for (size_t bid = tb_bid_s; bid <= tb_bid_e; ++bid)
            ensure_block(tb_raw, tb_block_state[bid], *tb_compressed, bid, tb_block_size, decomp);
        for (size_t i = 0; i < kTbBytesPerNode; ++i)
            if ((tb_raw[tb_byte + i] & allowed_mask[i]) != 0) return true;
        return false;
    }

    bool allow_result(size_t nid) const {
        return allowed_buckets.test(fid_raw[nid]);
    }

    void reset_states() {
        for (size_t i = 0; i < tb_num_blocks; ++i) tb_block_state[i].store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < fid_num_blocks; ++i) fid_block_state[i].store(0, std::memory_order_relaxed);
    }
};

// ============================================================
// Search — templated to work with both engines
// ============================================================
template <typename DistT>
using Pair = std::pair<DistT, hnswlib::tableint>;
template <typename DistT>
using CQ = std::priority_queue<Pair<DistT>, std::vector<Pair<DistT>>,
    typename hnswlib::HierarchicalNSW<DistT>::CompareByFirst>;

// Overlay-Only search
std::vector<std::pair<float, hnswlib::labeltype>> search_ol(
    const hnswlib::HierarchicalNSW<float>& idx, const float* q,
    size_t k, size_t ef, const OverlayOnlyEngine& eng) {
    std::vector<std::pair<float, hnswlib::labeltype>> result;
    hnswlib::tableint cur = idx.enterpoint_node_;
    float curd = idx.fstdistfunc_(q, idx.getDataByInternalId(cur), idx.dist_func_param_);
    for (int lv = idx.maxlevel_; lv > 0; --lv) {
        bool changed = true;
        while (changed) { changed = false;
            auto* d = reinterpret_cast<unsigned int*>(idx.get_linklist(cur, lv));
            int sz = idx.getListCount(d); auto* dl = reinterpret_cast<hnswlib::tableint*>(d+1);
            for (int i=0;i<sz;++i) { float dd = idx.fstdistfunc_(q,idx.getDataByInternalId(dl[i]),idx.dist_func_param_);
                if (dd<curd){curd=dd;cur=dl[i];changed=true;} } } }
    auto* vl = idx.visited_list_pool_->getFreeVisitedList();
    auto* vis = vl->mass; auto tag = vl->curV;
    CQ<float> top, cands;
    cands.emplace(-idx.fstdistfunc_(q,idx.getDataByInternalId(cur),idx.dist_func_param_), cur);
    vis[cur]=tag; float lb=std::numeric_limits<float>::max();
    while (!cands.empty()) {
        auto [nd,nid]=cands.top(); float cd=-nd;
        if (cd>lb && top.size()>=ef) break; cands.pop();
        int* data=reinterpret_cast<int*>(idx.get_linklist0(nid));
        size_t sz=idx.getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));
        for (size_t j=1;j<=sz;++j) {
            auto cid=static_cast<hnswlib::tableint>(*(data+j));
            if (vis[cid]==tag) continue; vis[cid]=tag;
            if (!eng.allow_traversal(cid)) continue;
            float dist=idx.fstdistfunc_(q,idx.getDataByInternalId(cid),idx.dist_func_param_);
            if (top.size()<ef||lb>dist) {
                cands.emplace(-dist,cid);
                if (!idx.isMarkedDeleted(cid)&&eng.allow_result(cid)) top.emplace(dist,cid);
                while(top.size()>ef) top.pop();
                if(!top.empty()) lb=top.top().first; } } }
    while(top.size()>k) top.pop();
    size_t s=top.size(); result.resize(s);
    while(!top.empty()){result[--s]={top.top().first,idx.getExternalLabel(top.top().second)};top.pop();}
    idx.visited_list_pool_->releaseVisitedList(vl);
    return result;
}

// REAP v3 search (identical logic, cooperative decompress)
std::vector<std::pair<float, hnswlib::labeltype>> search_reap(
    const hnswlib::HierarchicalNSW<float>& idx, const float* q,
    size_t k, size_t ef, ReapV3Engine& eng,
    compass_iaa_filter::detail::QplJobHandle* decomp) {
    std::vector<std::pair<float, hnswlib::labeltype>> result;
    hnswlib::tableint cur = idx.enterpoint_node_;
    float curd = idx.fstdistfunc_(q, idx.getDataByInternalId(cur), idx.dist_func_param_);
    for (int lv = idx.maxlevel_; lv > 0; --lv) {
        bool changed = true;
        while (changed) { changed = false;
            auto* d = reinterpret_cast<unsigned int*>(idx.get_linklist(cur, lv));
            int sz = idx.getListCount(d); auto* dl = reinterpret_cast<hnswlib::tableint*>(d+1);
            for (int i=0;i<sz;++i) { float dd = idx.fstdistfunc_(q,idx.getDataByInternalId(dl[i]),idx.dist_func_param_);
                if (dd<curd){curd=dd;cur=dl[i];changed=true;} } } }
    auto* vl = idx.visited_list_pool_->getFreeVisitedList();
    auto* vis = vl->mass; auto tag = vl->curV;
    CQ<float> top, cands;
    cands.emplace(-idx.fstdistfunc_(q,idx.getDataByInternalId(cur),idx.dist_func_param_), cur);
    vis[cur]=tag; float lb=std::numeric_limits<float>::max();
    while (!cands.empty()) {
        auto [nd,nid]=cands.top(); float cd=-nd;
        if (cd>lb && top.size()>=ef) break; cands.pop();
        int* data=reinterpret_cast<int*>(idx.get_linklist0(nid));
        size_t sz=idx.getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));
        for (size_t j=1;j<=sz;++j) {
            auto cid=static_cast<hnswlib::tableint>(*(data+j));
            if (vis[cid]==tag) continue; vis[cid]=tag;
            if (!eng.allow_traversal(cid, decomp)) continue;
            float dist=idx.fstdistfunc_(q,idx.getDataByInternalId(cid),idx.dist_func_param_);
            if (top.size()<ef||lb>dist) {
                cands.emplace(-dist,cid);
                if (!idx.isMarkedDeleted(cid)&&eng.allow_result(cid)) top.emplace(dist,cid);
                while(top.size()>ef) top.pop();
                if(!top.empty()) lb=top.top().first; } } }
    while(top.size()>k) top.pop();
    size_t s=top.size(); result.resize(s);
    while(!top.empty()){result[--s]={top.top().first,idx.getExternalLabel(top.top().second)};top.pop();}
    idx.visited_list_pool_->releaseVisitedList(vl);
    return result;
}

// ============================================================
// Recall
// ============================================================
double compute_recall(const std::vector<hnswlib::labeltype>& gt,
                      const std::vector<std::pair<float, hnswlib::labeltype>>& res, size_t k) {
    std::unordered_set<hnswlib::labeltype> gt_set(gt.begin(), gt.begin() + std::min(k, gt.size()));
    if (gt_set.empty()) return 1.0;
    size_t hits = 0;
    for (size_t i = 0; i < std::min(k, res.size()); ++i)
        if (gt_set.count(res[i].second)) ++hits;
    return (double)hits / gt_set.size();
}

// ============================================================
// Worker for QPS measurement
// ============================================================
struct ThreadStats { double wall_ms = 0; int nq = 0; };

void worker_ol(int tid, int nt, const hnswlib::HierarchicalNSW<float>& idx,
    const OverlayOnlyEngine& eng, const float* q, int dim, int nq, int k, int ef, ThreadStats& st) {
    st.nq = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int qid = tid; qid < nq; qid += nt) { search_ol(idx, q + qid*dim, k, ef, eng); ++st.nq; }
    auto t1 = std::chrono::steady_clock::now();
    st.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void worker_reap(int tid, int nt, const hnswlib::HierarchicalNSW<float>& idx,
    ReapV3Engine& eng, const float* q, int dim, int nq, int k, int ef, ThreadStats& st) {
    auto decomp = compass_iaa_filter::detail::make_hardware_job("w" + std::to_string(tid));
    st.nq = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int qid = tid; qid < nq; qid += nt) { search_reap(idx, q + qid*dim, k, ef, eng, decomp.get()); ++st.nq; }
    auto t1 = std::chrono::steady_clock::now();
    st.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double run_ol(int nt, int nq, const hnswlib::HierarchicalNSW<float>& idx,
    const OverlayOnlyEngine& eng, const float* q, int dim, int k, int ef) {
    std::vector<ThreadStats> st(nt);
    auto t0 = std::chrono::steady_clock::now();
    if (nt == 1) { worker_ol(0,1,idx,eng,q,dim,nq,k,ef,st[0]); }
    else { std::vector<std::thread> th;
        for (int t=0;t<nt;++t) th.emplace_back(worker_ol,t,nt,std::cref(idx),std::cref(eng),q,dim,nq,k,ef,std::ref(st[t]));
        for (auto& t:th) t.join(); }
    auto t1 = std::chrono::steady_clock::now();
    return nq / (std::chrono::duration<double>(t1-t0).count());
}

double run_reap(int nt, int nq, const hnswlib::HierarchicalNSW<float>& idx,
    ReapV3Engine& eng, const float* q, int dim, int k, int ef) {
    eng.reset_states();
    std::vector<ThreadStats> st(nt);
    auto t0 = std::chrono::steady_clock::now();
    if (nt == 1) { worker_reap(0,1,idx,eng,q,dim,nq,k,ef,st[0]); }
    else { std::vector<std::thread> th;
        for (int t=0;t<nt;++t) th.emplace_back(worker_reap,t,nt,std::cref(idx),std::ref(eng),q,dim,nq,k,ef,std::ref(st[t]));
        for (auto& t:th) t.join(); }
    auto t1 = std::chrono::steady_clock::now();
    return nq / (std::chrono::duration<double>(t1-t0).count());
}

size_t get_rss_kb() {
    std::ifstream f("/proc/self/status"); std::string line;
    while (std::getline(f, line)) if (line.substr(0,6)=="VmRSS:") { size_t kb=0; sscanf(line.c_str(),"VmRSS: %zu",&kb); return kb; }
    return 0;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    std::string graph_path, query_path, manifest_path, filter_expr_str;
    int k = 10, ef = -1, num_queries = 100, warmup = 3, runs = 10;
    std::vector<int> thread_counts = {1, 2, 4, 8, 16, 32};

    for (int i = 1; i < argc; ++i) {
        std::string cur = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (cur == "--graph") graph_path = next();
        else if (cur == "--query") query_path = next();
        else if (cur == "--fidtb-manifest") manifest_path = next();
        else if (cur == "--filter") filter_expr_str = next();
        else if (cur == "--k") k = std::stoi(next());
        else if (cur == "--ef") ef = std::stoi(next());
        else if (cur == "--num-queries") num_queries = std::stoi(next());
        else if (cur == "--warmup") warmup = std::stoi(next());
        else if (cur == "--runs") runs = std::stoi(next());
        else if (cur == "--threads") {
            thread_counts.clear(); std::istringstream ss(next()); std::string t;
            while (std::getline(ss,t,',')) thread_counts.push_back(std::stoi(t)); }
    }
    if (ef <= 0) ef = std::max(100, k);

    std::cout << "================================================================\n"
              << "  FINAL EXPERIMENT (with Recall Verification)\n"
              << "  k=" << k << " ef=" << ef << " queries=" << num_queries
              << " warmup=" << warmup << " runs=" << runs << "\n"
              << "================================================================\n\n";

    auto qdata = filter_search_io::read_fvecs(query_path);
    int dim = qdata.dim;
    if (num_queries > qdata.num) num_queries = qdata.num;

    filter_expr::Expression parsed(filter_expr_str);
    auto field_set = parsed.referenced_fields();
    std::ifstream mf(manifest_path); json mj; mf >> mj;
    size_t n_elements = mj["n_elements"].get<size_t>();
    std::string base_dir = fs::path(manifest_path).parent_path().string();

    std::bitset<kMaxBuckets> allowed_buckets;
    std::string fid_file, tb_file;
    for (auto& aj : mj["attributes"]) {
        std::string akey = aj["key"].get<std::string>();
        if (!field_set.count(akey)) continue;
        fid_file = base_dir + "/" + aj["fid_file"].get<std::string>();
        tb_file = base_dir + "/" + aj["tb_file"].get<std::string>();
        if (aj.contains("category_map"))
            for (auto& [cn, bid] : aj["category_map"].items()) {
                std::string v = cn;
                auto acc = [&](const std::string& f) -> std::optional<std::string_view> {
                    return (f == akey) ? std::optional<std::string_view>(v) : std::nullopt; };
                if (parsed.evaluate(acc)) allowed_buckets.set(bid.get<int>()); }
        break;
    }
    std::array<uint8_t, kTbBytesPerNode> allowed_mask{};
    for (size_t b = 0; b < kMaxBuckets; ++b) if (allowed_buckets.test(b)) allowed_mask[b/8] |= (1u<<(b%8));

    size_t fc=0,tc=0;
    auto fid_raw = compass_iaa_filter::detail::read_payload_with_size_header(fid_file, &fc, 1);
    auto tb_raw = compass_iaa_filter::detail::read_payload_with_size_header(tb_file, &tc, kTbBytesPerNode);

    auto comp = compass_iaa_filter::detail::make_hardware_job("comp");
    size_t fid_bs = compass_iaa_filter::kDefaultFidBlockSizeBytes;
    size_t tb_bs = compass_iaa_filter::kDefaultTbBlockSizeBytes;
    auto fid_comp = compass_iaa_filter::detail::compress_to_iaa_blocks(fid_raw, fid_bs, comp.get());
    auto tb_comp = compass_iaa_filter::detail::compress_to_iaa_blocks(tb_raw, tb_bs, comp.get());
    comp.reset();

    size_t fid_csz=0, tb_csz=0;
    for (auto& b:fid_comp.compressed_blocks) fid_csz+=b.size();
    for (auto& b:tb_comp.compressed_blocks) tb_csz+=b.size();

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, graph_path);
    index.setEf(ef);
    std::cout << "Graph: " << index.getCurrentElementCount() << " elements, dim=" << dim << "\n";
    std::cout << "FID: " << fid_raw.size()/1024 << "KB raw, " << fid_csz/1024 << "KB comp\n";
    std::cout << "TB:  " << tb_raw.size()/1024/1024 << "MB raw, " << tb_csz/1024 << "KB comp\n\n";

    // Build engines
    OverlayOnlyEngine ol; ol.fid_raw=fid_raw; ol.tb_raw=tb_raw; ol.allowed_buckets=allowed_buckets; ol.allowed_mask=allowed_mask;

    ReapV3Engine reap; reap.allowed_buckets=allowed_buckets; reap.allowed_mask=allowed_mask;
    reap.fid_compressed=&fid_comp; reap.fid_block_size=fid_bs; reap.fid_num_blocks=fid_comp.block_count();
    reap.fid_raw.resize(fid_comp.raw_size,0);
    reap.fid_block_state=std::make_unique<std::atomic<uint8_t>[]>(reap.fid_num_blocks);
    reap.tb_compressed=&tb_comp; reap.tb_block_size=tb_bs; reap.tb_num_blocks=tb_comp.block_count();
    reap.tb_raw.resize(tb_comp.raw_size,0);
    reap.tb_block_state=std::make_unique<std::atomic<uint8_t>[]>(reap.tb_num_blocks);

    // ============================================================
    // Step 1: Recall verification (single-thread)
    // ============================================================
    std::cout << "=== Step 1: Recall Verification (single-thread) ===\n";
    std::cout << "Computing ground truth (brute-force)...\n";

    std::vector<std::vector<hnswlib::labeltype>> gt(num_queries);
    for (int qid = 0; qid < num_queries; ++qid) {
        const float* qp = qdata.values.data() + qid * dim;
        std::priority_queue<std::pair<float, hnswlib::labeltype>> heap;
        for (size_t nid = 0; nid < n_elements; ++nid) {
            if (!ol.allow_result(nid)) continue;
            auto iid = static_cast<hnswlib::tableint>(nid);
            float dist = index.fstdistfunc_(qp, index.getDataByInternalId(iid), index.dist_func_param_);
            if (heap.size() < (size_t)k) heap.emplace(dist, index.getExternalLabel(iid));
            else if (dist < heap.top().first) { heap.pop(); heap.emplace(dist, index.getExternalLabel(iid)); }
        }
        gt[qid].resize(heap.size()); size_t s = heap.size();
        while (!heap.empty()) { gt[qid][--s] = heap.top().second; heap.pop(); }
    }

    // Measure recall for both
    auto decomp_verify = compass_iaa_filter::detail::make_hardware_job("verify");
    reap.reset_states();

    double ol_recall_sum = 0, reap_recall_sum = 0;
    for (int qid = 0; qid < num_queries; ++qid) {
        const float* qp = qdata.values.data() + qid * dim;
        auto ol_res = search_ol(index, qp, k, ef, ol);
        auto reap_res = search_reap(index, qp, k, ef, reap, decomp_verify.get());
        ol_recall_sum += compute_recall(gt[qid], ol_res, k);
        reap_recall_sum += compute_recall(gt[qid], reap_res, k);
    }
    decomp_verify.reset();

    double ol_recall = ol_recall_sum / num_queries;
    double reap_recall = reap_recall_sum / num_queries;
    std::cout << "  Overlay-Only recall@" << k << " = " << std::fixed << std::setprecision(4) << ol_recall << "\n";
    std::cout << "  REAP v3     recall@" << k << " = " << reap_recall << "\n";
    if (std::abs(ol_recall - reap_recall) > 0.001)
        std::cout << "  WARNING: Recall mismatch!\n";
    else
        std::cout << "  OK: Recall matches.\n";

    // ============================================================
    // Step 2: QPS comparison
    // ============================================================
    std::cout << "\n=== Step 2: QPS (warmup=" << warmup << ", measure=" << runs << " runs avg) ===\n";
    std::cout << std::setw(8) << "Threads"
              << std::setw(14) << "OL_QPS" << std::setw(14) << "REAP_QPS"
              << std::setw(12) << "REAP/OL" << "\n" << std::string(48,'-') << "\n";

    for (int nt : thread_counts) {
        // Warmup
        for (int i = 0; i < warmup; ++i) { run_ol(nt, num_queries, index, ol, qdata.values.data(), dim, k, ef); }
        for (int i = 0; i < warmup; ++i) { run_reap(nt, num_queries, index, reap, qdata.values.data(), dim, k, ef); }

        // Measure
        double ol_sum = 0, reap_sum = 0;
        for (int i = 0; i < runs; ++i) ol_sum += run_ol(nt, num_queries, index, ol, qdata.values.data(), dim, k, ef);
        for (int i = 0; i < runs; ++i) reap_sum += run_reap(nt, num_queries, index, reap, qdata.values.data(), dim, k, ef);
        double ol_qps = ol_sum / runs, reap_qps = reap_sum / runs;

        std::cout << std::setw(8) << nt
                  << std::setw(14) << std::fixed << std::setprecision(1) << ol_qps
                  << std::setw(14) << reap_qps
                  << std::setw(12) << std::setprecision(2) << (reap_qps / ol_qps) << "\n";
    }

    // ============================================================
    // Step 3: Memory footprint
    // ============================================================
    std::cout << "\n=== Step 3: Memory Footprint (varying attribute count) ===\n";
    std::cout << std::setw(8) << "N_Attr" << std::setw(14) << "OL_RSS(MB)"
              << std::setw(14) << "REAP_RSS(MB)" << std::setw(12) << "Savings"
              << "\n" << std::string(48,'-') << "\n";

    for (int na : {1, 2, 5, 10, 15, 20}) {
        size_t r0 = get_rss_kb();
        std::vector<std::vector<uint8_t>> of, ot;
        for (int a=0;a<na;++a){of.push_back(fid_raw);ot.push_back(tb_raw);}
        volatile uint8_t s1=0;
        for(auto&v:of)for(size_t i=0;i<v.size();i+=4096)s1+=v[i];
        for(auto&v:ot)for(size_t i=0;i<v.size();i+=4096)s1+=v[i];(void)s1;
        size_t ol_rss=get_rss_kb()-r0; of.clear();ot.clear();

        size_t r1=get_rss_kb();
        std::vector<std::vector<std::vector<uint8_t>>> rf(na),rt(na);
        for(int a=0;a<na;++a){for(auto&b:fid_comp.compressed_blocks)rf[a].push_back(b);
            for(auto&b:tb_comp.compressed_blocks)rt[a].push_back(b);}
        std::vector<uint8_t> af(fid_raw),at(tb_raw);
        volatile uint8_t s2=0;
        for(auto&ab:rf)for(auto&b:ab)for(size_t i=0;i<b.size();i+=4096)s2+=b[i];
        for(auto&ab:rt)for(auto&b:ab)for(size_t i=0;i<b.size();i+=4096)s2+=b[i];
        for(size_t i=0;i<af.size();i+=4096)s2+=af[i];
        for(size_t i=0;i<at.size();i+=4096)s2+=at[i];(void)s2;
        size_t reap_rss=get_rss_kb()-r1; rf.clear();rt.clear();af.clear();at.clear();

        std::cout << std::setw(8) << na
                  << std::setw(14) << std::fixed << std::setprecision(1) << (double)ol_rss/1024
                  << std::setw(14) << (double)reap_rss/1024
                  << std::setw(11) << std::setprecision(0) << ((1.0-(double)reap_rss/ol_rss)*100) << "%\n";
    }

    std::cout << "\n=== Complete ===\n";
    return 0;
}
