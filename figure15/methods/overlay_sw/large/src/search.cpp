#include "energy_probe.hpp"
#include "avx512_filter.hpp"
#define main unused_native_sw_main
#ifdef BENCH_SIFT1B
#include "../vendor/end_to_end/vectordb/cpp_examples/filter_search_examples/sift1b_exact_match/compass_search_w_lz4_grouping.cpp"
#else
#include "../vendor/micro_rebuttal/high_cardinality_exact_match/compass_search_w_lz4_grouping_submitter.cpp"
#endif
#undef main
#include "io.hpp"
#include <zlib.h>
#include <numeric>

namespace bench {
using Json=nlohmann::json;
using Storage=compass_lz4_filter::detail::Lz4BlockStorage;
using Clock=std::chrono::steady_clock;
#ifdef BENCH_SIFT1B
using Value=uint8_t;using Distance=int;using Space=hnswlib::L2SpaceI;
#else
using Value=float;using Distance=float;using Space=hnswlib::L2Space;
#endif
using Index=hnswlib::HierarchicalNSW<Distance>;
template<class T>T read(std::istream& f){T v{};f.read(reinterpret_cast<char*>(&v),sizeof(v));if(!f)throw std::runtime_error("Truncated input");return v;}
template<class T>void write(std::ostream& f,T v){f.write(reinterpret_cast<const char*>(&v),sizeof(v));}
Json json(const fs::path& p){std::ifstream f(p);Json v;f>>v;return v;}
void save_json(const fs::path& p,const Json& j){std::ofstream f(p);f<<j.dump(2)<<'\n';f.close();if(!f)throw std::runtime_error("Cannot write JSON "+p.string());}
Storage load(const fs::path& p,size_t expected_raw,size_t expected_block) {
    std::ifstream f(p,std::ios::binary);Storage s;
    s.raw_size=read<uint64_t>(f);s.block_size=read<uint64_t>(f);const auto count=read<uint64_t>(f);
    if(s.raw_size!=expected_raw||s.block_size!=expected_block||count!=(expected_raw+expected_block-1)/expected_block)
        throw std::runtime_error("Compressed storage shape mismatch: "+p.string());
    for(size_t i=0;i<count;++i){auto raw=read<uint32_t>(f),size=read<uint32_t>(f);
        if(raw!=std::min(expected_block,expected_raw-i*expected_block)||!size||size>raw*2+1024)throw std::runtime_error("Bad compressed block");
        s.raw_block_sizes.push_back(raw);s.compressed_blocks.emplace_back(size);
        f.read(s.compressed_blocks.back().data(),size);if(!f)throw std::runtime_error("Truncated compressed payload");}
    if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing compressed input");return s;
}
void save(const fs::path& p,const Storage& s){auto tmp=p.string()+".tmp";std::ofstream f(tmp,std::ios::binary);
    write<uint64_t>(f,s.raw_size);write<uint64_t>(f,s.block_size);write<uint64_t>(f,s.block_count());
    for(size_t i=0;i<s.block_count();++i){write(f,s.raw_block_sizes[i]);write<uint32_t>(f,s.compressed_blocks[i].size());f.write(s.compressed_blocks[i].data(),s.compressed_blocks[i].size());}
    f.close();if(!f)throw std::runtime_error("Compressed output write failed");fs::rename(tmp,p);
}
std::vector<uint8_t> raw_fid(const Json& c){size_t n=0;auto v=compass_lz4_filter::detail::read_payload_with_size_header(c.at("fid"),&n,1);
    if(n!=c.at("n").get<size_t>())throw std::runtime_error("FID count mismatch");return v;}
fs::path folder(const Json& cfg,const Json& c){return fs::path(cfg.at("cache_root").get<std::string>())/c.at("name").get<std::string>()/
#if SW_CODEC_DEFLATE
    "deflate";
#else
    "lz4";
#endif
}
void prepare(const Json& cfg,const Json& c){
    const auto output=folder(cfg,c);fs::create_directories(output);
    if(fs::exists(output/"verified.json")){
        auto marker=json(output/"verified.json");if(marker.at("condition")!=c||marker.at("method")!=updated_sw::method())throw std::runtime_error("Prepared cache condition changed");
        std::cout<<"CACHE_READY "<<output<<std::endl;return;
    }
    const size_t n=c.at("n"),gid=c.at("gid"),fb=c.at("fid_block_bytes"),tb=c.at("tb_block_bytes"),plane=(n+7)/8;
    auto fid=raw_fid(c);if(std::count(fid.begin(),fid.end(),gid)!=c.at("eligible").get<size_t>())throw std::runtime_error("Unexpected predicate count");
    size_t rows=0;
    auto node_tb=compass_lz4_filter::detail::read_payload_with_size_header(c.at("tb"),&rows,32);
    if(rows!=n)throw std::runtime_error("Original TB count mismatch");
    for(size_t i=0;i<n;++i)
        if(fid[i]==gid && !(node_tb[i*32+gid/8]&(1u<<(gid%8))))
            throw std::runtime_error("TB is missing a predicate node");
    auto planes=reorder_tb_node_major_to_bucket_major(node_tb,n);
    std::vector<uint8_t>().swap(node_tb);
    Json stats;
    for(const std::string field:{"fid","tb"}) {
        const auto& raw=field=="fid"?fid:planes;
        const size_t block=field=="fid"?fb:tb;
        Storage target;target.raw_size=raw.size();target.block_size=block;
        for(size_t at=0;at<raw.size();at+=block) {
            const size_t take=std::min(block,raw.size()-at);
            auto compressed=updated_sw::compress(raw.data()+at,take);
            std::vector<uint8_t> restored(take);
            updated_sw::decompress(compressed.data(),reinterpret_cast<char*>(restored.data()),compressed.size(),take);
            if(memcmp(restored.data(),raw.data()+at,take))throw std::runtime_error("LZ4 roundtrip failed");
            target.raw_block_sizes.push_back(take);target.compressed_blocks.push_back(std::move(compressed));
        }
        save(output/(field+".blocks"),target);
        stats[field]={{"raw_bytes",target.raw_size},{"compressed_bytes",total_compressed_block_bytes(target.compressed_blocks)},
            {"block_bytes",block},{"blocks",target.block_count()},{"target_all_blocks_roundtrip",true}};
    }
    save_json(output/"verified.json",{{"condition",c},{"method",updated_sw::method()},
        {"preparation","original FID and transposed TB, LZ4-HC level 12"},{"storage",stats},
        {"ipp_dispatch",updated_sw::ipp_cpu},{"ipp_version",updated_sw::ipp_version}});
    std::cout<<"CACHE_READY "<<output<<std::endl;
}
std::vector<uint32_t> gt(const Json& c,size_t nq,size_t k){std::ifstream f(c.at("gt").get<std::string>(),std::ios::binary);std::vector<uint32_t> out(nq*k);
    if(c.at("gt_format")=="bin"){if(read<uint32_t>(f)<nq||read<uint32_t>(f)!=k)throw std::runtime_error("GT header mismatch");f.read(reinterpret_cast<char*>(out.data()),out.size()*4);}
    else for(size_t q=0;q<nq;++q){if(read<uint32_t>(f)!=k)throw std::runtime_error("GT width mismatch");f.read(reinterpret_cast<char*>(out.data()+q*k),k*4);}
    if(!f)throw std::runtime_error("Truncated GT");return out;}
Json counters_json(){const auto& c=updated_sw::counters;return {{"ipp_lz4_calls",c.lz4_calls},{"ipp_inflate_calls",c.inflate_calls},
    {"decompressed_blocks",c.decompressed_blocks},{"avx512_scan_bytes",c.scan_bytes},{"avx512_bitmap_bytes",c.bitmap_bytes},{"qpl_calls_in_search",c.qpl_calls}};}
int run(int argc,char** argv){
    if(argc!=4)throw std::runtime_error("Usage: search CONFIG CONDITION prepare|serve; serve stdin: EF OUTPUT_PREFIX or quit");
    auto cfg=json(argv[1]);Json c;for(const auto& x:cfg.at("conditions"))if(x.at("name")==argv[2])c=x;
    if(c.is_null())throw std::runtime_error("Unknown condition");
    updated_sw::initialize();updated_sw::prepare_decoder();
    if(std::string(argv[3])=="prepare"){prepare(cfg,c);return 0;}
    if(std::string(argv[3])!="serve")throw std::runtime_error("Unknown mode");
    const size_t n=c.at("n"),dim=c.at("dim"),gid=c.at("gid"),nq=cfg.at("query_counts").at(c.at("dataset").get<std::string>()),k=cfg.at("k");
    const auto cache_dir=folder(cfg,c);const auto marker=json(cache_dir/"verified.json");
    if(marker.at("condition")!=c||marker.at("method")!=updated_sw::method())throw std::runtime_error("Cache verification mismatch");
    auto queries=overlay_only::read_vecs<Value>(c.at("queries").get<std::string>(),nq);
    if(queries.rows!=nq||queries.dim!=dim)throw std::runtime_error("Query dimensions mismatch");auto exact=gt(c,nq,k);auto fid=raw_fid(c);
    SequentialEqRuntime runtime;runtime.enabled=true;runtime.field=c.at("field");runtime.n_elements=n;
    runtime.allowed_buckets.set(gid);runtime.tb_allowed_buckets.push_back(gid);runtime.tb_bytes_per_bucket=(n+7)/8;
    runtime.fid_storage=load(cache_dir/"fid.blocks",n,c.at("fid_block_bytes"));
    runtime.tb_storage=load(cache_dir/"tb.blocks",runtime.tb_bytes_per_bucket*256,c.at("tb_block_bytes"));
    Space space(dim);Index index(&space);std::cout<<"STAGE loading_graph"<<std::endl;
#ifdef BENCH_SIFT1B
    index.loadIndexReadOnly(c.at("graph").get<std::string>(),&space);
#else
    index.loadIndex(c.at("graph").get<std::string>(),&space);
#endif
    if(index.cur_element_count!=n)throw std::runtime_error("Graph count mismatch");
    auto internal=[&](size_t label)->size_t{
#ifdef BENCH_SIFT1B
        if(label>=index.dense_label_lookup_.size()||index.dense_label_lookup_[label]==std::numeric_limits<hnswlib::tableint>::max())throw std::runtime_error("Unknown external label");
        return index.dense_label_lookup_[label];
#else
        return index.label_lookup_.at(label);
#endif
    };
    for(auto label:exact)if(fid[internal(label)]!=gid)throw std::runtime_error("GT predicate mismatch");
    auto* visited=index.visited_list_pool_->getFreeVisitedList();index.visited_list_pool_->releaseVisitedList(visited);
    auto query_cache=make_preallocated_query_cache(runtime);SequentialEqSearchWorkspace workspace;workspace.neighbor_ids.reserve(index.maxM0_);
    std::cout<<"READY "<<c.at("name")<<std::endl;
    std::string command,prefix;
    while(std::cin>>command&&command!="quit"){
        if(!(std::cin>>prefix))throw std::runtime_error("Missing output prefix");const size_t ef=std::stoull(command);if(ef<k)throw std::runtime_error("ef<k");index.setEf(ef);
        std::vector<std::vector<std::pair<Distance,hnswlib::labeltype>>> answers;std::vector<uint64_t> times,resets;Json counts=Json::array();
        for(size_t qi=0;qi<nq;++qi){SearchCallStats stats;updated_sw::counters={};
            const auto reset=Clock::now();reset_preallocated_query_cache(runtime,&query_cache);ENERGY_PROBE_BEGIN();const auto start=Clock::now();
            auto answer=search_with_sequential_eq_filter<Distance,Value>(index,queries.row(qi),k,ef,ef,runtime,&query_cache,&workspace,&stats);
            const auto end=Clock::now();ENERGY_PROBE_END();
            if(stats.fid_tb_mismatch_count||updated_sw::counters.qpl_calls||!updated_sw::counters.scan_bytes||!updated_sw::counters.bitmap_bytes)
                throw std::runtime_error("Native consistency / CPU-only SIMD execution check failed");
            if(!(updated_sw::counters.lz4_calls+updated_sw::counters.inflate_calls))throw std::runtime_error("IPP was not called");
            answers.push_back(std::move(answer));counts.push_back(counters_json());
            times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count());resets.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(start-reset).count());
        }
        std::ofstream top(prefix+".topk.csv"),per(prefix+".queries.csv");if(!top||!per)throw std::runtime_error("Cannot open output");
        top<<"query_id,rank,label,internal_id,squared_l2\n"<<std::setprecision(10);per<<"query_id,hits,returned,search_ns,reset_ns\n";size_t hits=0;
        for(size_t qi=0;qi<nq;++qi){if(answers[qi].size()!=k)throw std::runtime_error("Returned count !=k");std::unordered_set<size_t> seen;size_t qhits=0;
            for(size_t rank=0;rank<k;++rank){auto [distance,label]=answers[qi][rank];const size_t id=internal(label);
                if(!seen.insert(label).second||fid[id]!=gid)throw std::runtime_error("Predicate/duplicate result error");
                if(distance!=index.fstdistfunc_(queries.row(qi),index.getDataByInternalId(id),index.dist_func_param_)||(rank&&distance<answers[qi][rank-1].first))throw std::runtime_error("Returned distance/order mismatch");
                qhits+=std::find(exact.begin()+qi*k,exact.begin()+(qi+1)*k,label)!=exact.begin()+(qi+1)*k;
                top<<qi<<','<<rank<<','<<label<<','<<id<<','<<distance<<'\n';}
            hits+=qhits;per<<qi<<','<<qhits<<','<<k<<','<<times[qi]<<','<<resets[qi]<<'\n';}
        top.close();per.close();if(!top||!per)throw std::runtime_error("Trace write failed");
        const uint64_t ns=std::accumulate(times.begin(),times.end(),uint64_t(0)),reset=std::accumulate(resets.begin(),resets.end(),uint64_t(0));
        Json result={{"condition",c.at("name")},{"dataset",c.at("dataset")},{"method",updated_sw::method()},{"ef",ef},{"k",k},{"queries",nq},{"hits",hits},{"returned",nq*k},
            {"recall",double(hits)/(nq*k)},{"qps",nq*1e9/ns},{"search_ns",ns},{"reset_ns",reset},{"qps_including_reset",nq*1e9/(ns+reset)},
            {"query_counters",counts},{"storage",marker.at("storage")},{"ipp_dispatch",updated_sw::ipp_cpu},{"ipp_version",updated_sw::ipp_version},
            {"decoder_isa","IPP AVX2 l9"},{"predicate_isa","AVX512F/BW"},{"kMeasureInSearchStats",kMeasureInSearchStats}};
        save_json(prefix+".json",result);std::cout<<"RESULT "<<prefix<<' '<<result.at("recall")<<' '<<result.at("qps")<<std::endl;
    }
    return 0;
}
}
int main(int argc,char** argv){try{return bench::run(argc,argv);}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
