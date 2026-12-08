#pragma once
#include "ipp_codec.hpp"
#include "../vendor/end_to_end/vectordb/hnswlib/build_fid_tb/json.hpp"
#include <fstream>
#include <iomanip>

namespace sw_trace {
inline std::ofstream top, per, gt;
inline std::string prefix;
inline uint64_t queries=0, k=0, hits=0, returned=0, search_ns=0, reset_ns=0;
inline uint64_t fid_raw=0, fid_comp=0, tb_raw=0, tb_comp=0;
inline updated_sw::Counters start, measured;

template<class Storage> void storage(const Storage& fid, const Storage& tb) {
    fid_raw += fid.raw_size;
    tb_raw += tb.raw_size;
    for (const auto& block : fid.compressed_blocks) fid_comp += block.size();
    for (const auto& block : tb.compressed_blocks) tb_comp += block.size();
}
inline void put32(uint32_t value) { gt.write(reinterpret_cast<const char*>(&value), sizeof(value)); }
inline void open(const std::string& value, size_t topk) {
    prefix=value; k=topk;
    top.open(prefix+".topk.csv"); per.open(prefix+".queries.csv"); gt.open(prefix+".gt.bin", std::ios::binary);
    if (!top || !per || !gt) throw std::runtime_error("Cannot create SW traces");
    top << "query_id,rank,label,internal_id,squared_l2\n" << std::setprecision(10);
    per << "query_id,hits,returned,search_ns,async_drain_ns,reset_ns,ipp_lz4_calls,ipp_inflate_calls,"
           "decompressed_blocks,avx512_scan_bytes,avx512_bitmap_bytes,qpl_calls_in_search\n";
    put32(0); put32(k);
}
inline void query_begin() { start=updated_sw::counters; }

template<class Index, class Results, class Labels>
void record(const Index& index, size_t qid, const Results& result, const Labels& exact,
            uint64_t elapsed, uint64_t reset) {
    const auto end = updated_sw::counters;
    updated_sw::Counters delta{end.lz4_calls-start.lz4_calls, end.inflate_calls-start.inflate_calls,
        end.decompressed_blocks-start.decompressed_blocks, end.scan_bytes-start.scan_bytes,
        end.bitmap_bytes-start.bitmap_bytes, end.qpl_calls-start.qpl_calls};
    if (qid != queries || exact.size() != k || delta.qpl_calls || !delta.decompressed_blocks ||
        !delta.scan_bytes || !delta.bitmap_bytes || !(delta.lz4_calls+delta.inflate_calls))
        throw std::runtime_error("SW execution path/trace invariant failed");
    size_t qhits=0, rank=0;
    for (const auto& item : result) {
        const auto label=item.second;
        top << qid << ',' << rank++ << ',' << label << ',' << index.label_lookup_.at(label)
            << ',' << item.first << '\n';
        qhits += exact.count(label);
    }
    std::vector<uint32_t> ordered(exact.begin(), exact.end());
    std::sort(ordered.begin(), ordered.end());
    for (auto label : ordered) put32(label);
    per << qid << ',' << qhits << ',' << result.size() << ',' << elapsed << ",0," << reset << ','
        << delta.lz4_calls << ',' << delta.inflate_calls << ',' << delta.decompressed_blocks << ','
        << delta.scan_bytes << ',' << delta.bitmap_bytes << ',' << delta.qpl_calls << '\n';
    ++queries; hits+=qhits; returned+=result.size(); search_ns+=elapsed; reset_ns+=reset;
    measured.lz4_calls+=delta.lz4_calls; measured.inflate_calls+=delta.inflate_calls;
    measured.decompressed_blocks+=delta.decompressed_blocks; measured.scan_bytes+=delta.scan_bytes;
    measured.bitmap_bytes+=delta.bitmap_bytes;
}
inline void finish() {
    if (!queries || !search_ns) throw std::runtime_error("No measured SW queries");
    gt.seekp(0); put32(queries); gt.close(); top.close(); per.close();
    if (!gt || !top || !per) throw std::runtime_error("Trace write failed");
    nlohmann::json result = {
        {"queries",queries}, {"k",k}, {"hits",hits}, {"returned",returned},
        {"method",updated_sw::method()}, {"recall",double(hits)/(queries*k)},
        {"search_ns",search_ns}, {"reset_ns",reset_ns}, {"async_drain_ns",0},
        {"qps",queries*1e9/search_ns}, {"qps_including_reset_and_drain",queries*1e9/(search_ns+reset_ns)},
        {"no_pending_jobs_at_query_end",true}, {"qpl_calls_in_search",0},
        {"ipp_lz4_calls",measured.lz4_calls}, {"ipp_inflate_calls",measured.inflate_calls},
        {"decompressed_blocks",measured.decompressed_blocks}, {"avx512_scan_bytes",measured.scan_bytes},
        {"avx512_bitmap_bytes",measured.bitmap_bytes}, {"ipp_dispatch",updated_sw::ipp_cpu},
        {"ipp_enabled_features",updated_sw::enabled_features}, {"ipp_version",updated_sw::ipp_version},
        {"compression",{{"fid_raw_bytes",fid_raw},{"fid_compressed_bytes",fid_comp},
                        {"tb_raw_bytes",tb_raw},{"tb_compressed_bytes",tb_comp}}}};
    std::ofstream out(prefix+".json"); out << result.dump(2) << '\n';
    if (!out) throw std::runtime_error("SW result write failed");
}
}  // namespace sw_trace
