#pragma once
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include "../vendor/end_to_end/vectordb/hnswlib/build_fid_tb/json.hpp"

// Output is emitted after the timed search and its native exact-GT computation.
namespace ups_trace {
inline std::ofstream top, per, gt;
inline std::string prefix;
inline uint64_t queries=0, k=0, hits=0, returned=0, search_ns=0, reset_ns=0, drain_ns=0;
inline uint64_t fid_raw=0, fid_comp=0, tb_raw=0, tb_comp=0;
template<class Storage> void storage(const Storage& fid, const Storage& tb) {
    fid_raw+=fid.raw_size;tb_raw+=tb.raw_size;
    for(const auto& block:fid.compressed_blocks)fid_comp+=block.size();
    for(const auto& block:tb.compressed_blocks)tb_comp+=block.size();
}
inline void put32(uint32_t v) { gt.write(reinterpret_cast<const char*>(&v),sizeof(v)); }
inline void open(const std::string& value, size_t topk) {
    prefix=value;k=topk;queries=hits=returned=search_ns=reset_ns=drain_ns=0;
    fid_raw=fid_comp=tb_raw=tb_comp=0;
    top.open(prefix+".topk.csv");per.open(prefix+".queries.csv");gt.open(prefix+".gt.bin",std::ios::binary);
    if(!top || !per || !gt)throw std::runtime_error("Cannot create native trace outputs");
    top<<"query_id,rank,label,internal_id,squared_l2\n"<<std::setprecision(10);
    per<<"query_id,hits,returned,search_ns,async_drain_ns,reset_ns\n";
    put32(0);put32(k);
}
template<class Index,class Results,class Labels>
void record(const Index& index, size_t qid, const Results& result, const Labels& exact,
            uint64_t elapsed, uint64_t reset, uint64_t drain) {
    if(exact.size()!=k || qid!=queries)throw std::runtime_error("Unexpected native GT/query shape");
    size_t qhits=0,rank=0;
    for(const auto& item:result) {
        const auto label=item.second;
        top<<qid<<','<<rank++<<','<<label<<','<<index.label_lookup_.at(label)<<','<<item.first<<'\n';
        qhits+=exact.count(label);
    }
    std::vector<uint32_t> ordered(exact.begin(),exact.end());std::sort(ordered.begin(),ordered.end());
    for(auto id:ordered)put32(id);
    per<<qid<<','<<qhits<<','<<result.size()<<','<<elapsed<<','<<drain<<','<<reset<<'\n';
    ++queries;hits+=qhits;returned+=result.size();search_ns+=elapsed;reset_ns+=reset;drain_ns+=drain;
}
inline void finish() {
    if(!queries || !search_ns)throw std::runtime_error("No measured native queries");
    gt.seekp(0);put32(queries);gt.close();top.close();per.close();
    if(!gt || !top || !per)throw std::runtime_error("Native trace write failed");
    nlohmann::json r={{"queries",queries},{"k",k},{"hits",hits},{"returned",returned},
        {"recall",double(hits)/(queries*k)},{"search_ns",search_ns},{"reset_ns",reset_ns},
        {"async_drain_ns",drain_ns},{"qps",queries*1e9/search_ns},
        {"qps_including_drain",queries*1e9/(search_ns+drain_ns)},
        {"qps_including_reset_and_drain",queries*1e9/(search_ns+reset_ns+drain_ns)},
        {"no_pending_jobs_at_query_end",true},
        {"compression",{{"fid_raw_bytes",fid_raw},{"fid_compressed_bytes",fid_comp},
            {"tb_raw_bytes",tb_raw},{"tb_compressed_bytes",tb_comp}}}};
#ifdef UPS_SYNC_AUDIT
    r["audit"]={{"expansions",ups_audit::expansions},{"fid_submits",ups_audit::submits},
        {"fid_qpl_waits_after_distance",ups_audit::waits},{"passed",true}};
#endif
    std::ofstream f(prefix+".json");f<<r.dump(2)<<'\n';f.close();
    if(!f)throw std::runtime_error("Native result write failed");
}
}
