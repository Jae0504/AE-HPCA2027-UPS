// Keep the dataset-specific native asynchronous search implementation unchanged.
#define main unused_native_main
#include NATIVE_SOURCE
#undef main
#include <numeric>

namespace bench {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Storage = compass_iaa_filter::detail::IaaBlockStorage;
#ifdef BENCH_SIFT1B
using Distance = int;
using Value = uint8_t;
using Space = hnswlib::L2SpaceI;
#else
using Distance = float;
using Value = float;
using Space = hnswlib::L2Space;
#endif
using Index = hnswlib::HierarchicalNSW<Distance>;

template<class T> void write_num(std::ostream& f, T n) {
    f.write(reinterpret_cast<const char*>(&n), sizeof(n));
}
template<class T> T read_num(std::istream& f) {
    T n{}; f.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!f) throw std::runtime_error("Truncated input");
    return n;
}
void save_storage(const fs::path& path, const Storage& s) {
    auto temp = path.string()+".tmp";
    std::ofstream f(temp, std::ios::binary);
    write_num<uint64_t>(f, s.raw_size); write_num<uint64_t>(f, s.block_size);
    write_num<uint64_t>(f, s.block_count());
    for (size_t i=0; i<s.block_count(); ++i) {
        write_num<uint32_t>(f, s.raw_block_sizes[i]);
        write_num<uint32_t>(f, s.compressed_blocks[i].size());
        f.write(reinterpret_cast<const char*>(s.compressed_blocks[i].data()),s.compressed_blocks[i].size());
    }
    f.close(); if (!f) throw std::runtime_error("Failed writing compressed cache");
    fs::rename(temp,path);
}
Storage load_storage(const fs::path& path, size_t raw_size, size_t block_size) {
    std::ifstream f(path, std::ios::binary); Storage s;
    s.raw_size=read_num<uint64_t>(f); s.block_size=read_num<uint64_t>(f);
    size_t count=read_num<uint64_t>(f);
    if(s.raw_size!=raw_size || s.block_size!=block_size || count!=(raw_size+block_size-1)/block_size)
        throw std::runtime_error("Compressed cache shape mismatch");
    s.raw_block_sizes.resize(count); s.compressed_blocks.resize(count);
    for(size_t i=0;i<count;++i) {
        s.raw_block_sizes[i]=read_num<uint32_t>(f); auto bytes=read_num<uint32_t>(f);
        if(s.raw_block_sizes[i]!=std::min(block_size,raw_size-i*block_size) || !bytes || bytes>2*block_size+1024)
            throw std::runtime_error("Invalid compressed block");
        s.compressed_blocks[i].resize(bytes);
        f.read(reinterpret_cast<char*>(s.compressed_blocks[i].data()),bytes);
        if(!f)throw std::runtime_error("Truncated compressed block");
    }
    if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing compressed bytes");
    return s;
}
void verify_storage(const Storage& s, const std::vector<uint8_t>& raw) {
    auto h=compass_iaa_filter::detail::make_hardware_job("Full hardware roundtrip");
    std::vector<uint8_t> out(s.block_size+64);
    for(size_t i=0;i<s.block_count();++i) {
        auto* j=h->job(); j->op=qpl_op_decompress;
        j->next_in_ptr=const_cast<uint8_t*>(s.compressed_blocks[i].data());
        j->available_in=s.compressed_blocks[i].size();j->next_out_ptr=out.data();j->available_out=out.size();
        j->flags=QPL_FLAG_FIRST|QPL_FLAG_LAST;
        auto status=qpl_execute_job(j);
        if(status!=QPL_STS_OK || j->total_out!=s.raw_block_sizes[i] ||
           std::memcmp(out.data(),raw.data()+i*s.block_size,j->total_out))
            throw std::runtime_error("Hardware roundtrip failed, block "+std::to_string(i));
    }
}
std::vector<uint32_t> ground_truth(const Json& c,size_t nq,size_t k) {
    std::ifstream f(c.at("gt").get<std::string>(),std::ios::binary);
    std::vector<uint32_t> ids(nq*k);
    if(c.at("gt_format")=="bin") {
        const auto rows=read_num<uint32_t>(f), width=read_num<uint32_t>(f);
        if(rows<nq || width!=k)throw std::runtime_error("GT shape mismatch");
        f.read(reinterpret_cast<char*>(ids.data()),ids.size()*4);
    } else {
        for(size_t q=0;q<nq;++q) {
            if(read_num<uint32_t>(f)!=k)throw std::runtime_error("GT width mismatch");
            f.read(reinterpret_cast<char*>(ids.data()+q*k),k*4);
        }
    }
    if(!f)throw std::runtime_error("GT read failed"); return ids;
}
int run(int argc,char** argv) {
    if(argc!=3)throw std::runtime_error("Usage: search config.json condition; stdin: ef output_prefix, or quit");
    fs::path cfgpath=fs::absolute(argv[1]); std::ifstream f(cfgpath);Json cfg;f>>cfg;
    Json c; for(const auto& item:cfg.at("conditions"))if(item.at("name")==argv[2])c=item;
    if(c.is_null())throw std::runtime_error("Unknown condition");
    const size_t n=c.at("n"),dim=c.at("dim"),gid=c.at("gid"),
        nq=cfg.at("queries_by_dataset").at(c.at("dataset").get<std::string>()),k=cfg.at("k");
    if(cfg.at("warmup").get<size_t>()!=0)throw std::runtime_error("This approved configuration requires warmup 0");
    auto q=overlay_only::read_vecs<Value>(c.at("queries").get<std::string>(),nq);
    if(q.rows!=nq || q.dim!=dim)throw std::runtime_error("Query shape mismatch");
    auto gt=ground_truth(c,nq,k);
    Space space(dim); Index index(&space);
    std::cout<<"STAGE loading_graph"<<std::endl;
#ifdef BENCH_SIFT1B
    index.loadIndexReadOnly(c.at("graph").get<std::string>(),&space);
#else
    index.loadIndex(c.at("graph").get<std::string>(),&space);
#endif
    if(index.cur_element_count!=n)throw std::runtime_error("Graph count mismatch");
    // Allocate/initialize visited state before timing; no query warmup.
    auto* visited=index.visited_list_pool_->getFreeVisitedList();index.visited_list_pool_->releaseVisitedList(visited);
    auto internal=[&](size_t label)->size_t {
#ifdef BENCH_SIFT1B
        if(label>=index.dense_label_lookup_.size() || index.dense_label_lookup_[label]==std::numeric_limits<hnswlib::tableint>::max())
            throw std::runtime_error("Unknown external label");
        return index.dense_label_lookup_[label];
#else
        return index.label_lookup_.at(label);
#endif
    };
    size_t count=0;
    auto fid=compass_iaa_filter::detail::read_payload_with_size_header(c.at("fid"),&count,1);
    if(count!=n)throw std::runtime_error("FID count mismatch");
    size_t eligible=std::count(fid.begin(),fid.end(),gid);
    if(eligible!=c.at("eligible").get<size_t>())throw std::runtime_error("Predicate size mismatch");
    for(auto id:gt)if(fid[internal(id)]!=gid)throw std::runtime_error("GT does not satisfy predicate");
    const fs::path cache=fs::path(cfg.at("cache_root").get<std::string>())/c.at("name").get<std::string>();
    const size_t fb=c.at("fid_block_bytes"),tb=c.at("tb_block_bytes");
    AsyncEqRuntime runtime;runtime.enabled=true;runtime.target_bucket=gid;runtime.n_elements=n;
    runtime.tb_bytes_per_bucket=tb_bytes_per_bucket(n);runtime.field=c.at("field");
    if(fs::exists(cache/"verified.json")) {
        std::ifstream marker(cache/"verified.json");Json prior;marker>>prior;
        if(prior.at("condition")!=c)throw std::runtime_error("Cached condition changed");
        runtime.fid_storage=load_storage(cache/"fid.blocks",n,fb);
        runtime.tb_storage=load_storage(cache/"tb.blocks",runtime.tb_bytes_per_bucket*256,tb);
    } else {
#ifndef FIGURE16_BUILD_CACHE
        throw std::runtime_error("Missing verified read-only compressed cache: "+cache.string());
#else // Figure 16 artifact: only the separate cache-builder binary compiles the original construction code.
        fs::create_directories(cache);
        std::cout<<"STAGE original_TB_transpose_and_compression"<<std::endl;
        auto raw=compass_iaa_filter::detail::read_payload_with_size_header(c.at("tb"),&count,32);
        if(count!=n)throw std::runtime_error("TB count mismatch");
        for(size_t i=0;i<n;++i)if(fid[i]==gid && !(raw[i*32+gid/8]&(1u<<(gid%8))))
            throw std::runtime_error("TB is missing a predicate node");
        auto planes=reorder_tb_node_major_to_bucket_major(raw,n);
        std::vector<uint8_t>().swap(raw);
        auto compressor=compass_iaa_filter::detail::make_hardware_job("Benchmark compressor");
        runtime.fid_storage=compass_iaa_filter::detail::compress_to_iaa_blocks(fid,fb,compressor.get());
        runtime.tb_storage=compass_iaa_filter::detail::compress_to_iaa_blocks(planes,tb,compressor.get());
        verify_storage(runtime.fid_storage,fid);verify_storage(runtime.tb_storage,planes);
        save_storage(cache/"fid.blocks",runtime.fid_storage);save_storage(cache/"tb.blocks",runtime.tb_storage);
        Json marker={{"condition",c},{"full_hardware_roundtrip",true},{"all_matching_nodes_in_tb",true}};
        std::ofstream mark(cache/"verified.json");mark<<marker.dump(2)<<'\n';mark.close();
        if(!mark)throw std::runtime_error("Cache marker write failed");
#endif
    }
    std::unique_ptr<AsyncJobRing> ring;
#ifdef BENCH_SIFT1B
    runtime.use_sift1b_no_ring_pipeline=true;
    runtime.tb_extract_descriptors=build_tb_extract_descriptors(runtime);
    runtime.tb_descriptor_slot_by_block.assign(runtime.tb_storage.block_count(),-1);
    for(size_t i=0;i<runtime.tb_extract_descriptors.size();++i)
        runtime.tb_descriptor_slot_by_block[runtime.tb_extract_descriptors[i].block_id]=i;
#else
    ring=std::make_unique<AsyncJobRing>(128,64,required_async_job_output_bytes(runtime));
    ring->prefault_output_buffers();
#endif
    auto query_cache=make_preallocated_query_cache(runtime);prefault_query_cache_buffers(&query_cache);
#ifdef BENCH_SIFT1B
    if(query_cache.tb_no_ring_slots.size()>256 || query_cache.fid_no_ring_slots.size()>256)
        throw std::runtime_error("Trace slot namespace is too small");
#endif
    std::cout<<"READY "<<Json({{"condition",c.at("name")},{"eligible",eligible},
      {"fid_compressed_bytes",total_compressed_block_bytes(runtime.fid_storage.compressed_blocks)},
      {"tb_compressed_bytes",total_compressed_block_bytes(runtime.tb_storage.compressed_blocks)},
      {"kMeasureInSearchStats",kMeasureInSearchStats}}).dump()<<std::endl;
    std::string efstr,prefix;
    while(std::cin>>efstr && efstr!="quit") {
        if(!(std::cin>>prefix))throw std::runtime_error("Expected output prefix");
        const size_t ef=std::stoull(efstr);if(ef<k)throw std::runtime_error("ef<k");index.setEf(ef);
        std::vector<std::vector<std::pair<Distance,hnswlib::labeltype>>> answers;
        std::vector<uint64_t> times,drains,resets;size_t mismatches=0;
#ifdef DECOMPOSITION_PROFILE
        // TB slots 0..255; SIFT1B FID slots 256..511. ARXIV ring slots 0..127.
        // Allocate all instrumentation state before the timed search interval.
        decomposition::Collector recorder(prefix+".decomposition",512,
            std::max<size_t>(8192,runtime.fid_storage.block_count()+256));
#endif
        for(size_t qi=0;qi<nq;++qi) {
            SearchCallStats stats;
            auto reset_start=Clock::now();reset_preallocated_query_cache(runtime,&query_cache);
            auto start=Clock::now();
#ifdef DECOMPOSITION_PROFILE
            recorder.begin(qi,start);
#endif
            auto answer=search_with_async_eq_filter<Distance,Value>(index,q.row(qi),k,ef,ef,runtime,ring.get(),&query_cache,&stats);
            auto end=Clock::now();
#ifdef DECOMPOSITION_PROFILE
            recorder.finish(end);
#endif
            auto drain_start=Clock::now();
#ifdef DECOMPOSITION_PROFILE
            recorder.begin_safety_drain(drain_start);
#endif
#ifdef BENCH_SIFT1B
            // Finish hardware writes before reusing a job/output on the next query.
            while(has_pending_fid_jobs_no_ring(query_cache))wait_one_fid_job_no_ring(&query_cache,nullptr);
#else
            ring->flush();
#endif
            auto drained=Clock::now();
#ifdef DECOMPOSITION_PROFILE
            recorder.end_safety_drain(drained);
            recorder.write_query();
#endif
            answers.push_back(std::move(answer));
            times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count());
            drains.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(drained-drain_start).count());
            resets.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(start-reset_start).count());
            mismatches+=stats.fid_tb_mismatch_count;
        }
        if(mismatches)throw std::runtime_error("FID/TB mismatch reported by native search");
        std::ofstream top(prefix+".topk.csv"),per(prefix+".queries.csv");
        if(!top||!per)throw std::runtime_error("Cannot open result output");
        top<<"query_id,rank,label,internal_id,squared_l2\n"<<std::setprecision(10);
        per<<"query_id,hits,returned,search_ns,async_drain_ns,reset_ns\n";
        size_t hits=0,returned=0;
        for(size_t qi=0;qi<nq;++qi) {
            size_t qhits=0;std::unordered_set<size_t> seen;
            if(answers[qi].size()!=k)throw std::runtime_error("Fewer than k returned");
            for(size_t rank=0;rank<answers[qi].size();++rank) {
                auto [distance,label]=answers[qi][rank];size_t iid=internal(label);
                if(!seen.insert(label).second || fid[iid]!=gid)throw std::runtime_error("Invalid result predicate/duplicate");
                auto check=index.fstdistfunc_(q.row(qi),index.getDataByInternalId(iid),index.dist_func_param_);
                if(distance!=check)throw std::runtime_error("Returned distance mismatch");
                if(rank && distance<answers[qi][rank-1].first)throw std::runtime_error("Unsorted result");
                qhits+=std::find(gt.begin()+qi*k,gt.begin()+(qi+1)*k,label)!=gt.begin()+(qi+1)*k;
                top<<qi<<','<<rank<<','<<label<<','<<iid<<','<<distance<<'\n';
            }
            hits+=qhits;returned+=answers[qi].size();
            per<<qi<<','<<qhits<<','<<answers[qi].size()<<','<<times[qi]<<','<<drains[qi]<<','<<resets[qi]<<'\n';
        }
        top.close();per.close();if(!top||!per)throw std::runtime_error("Failed writing result");
        uint64_t ns=std::accumulate(times.begin(),times.end(),uint64_t(0));
        uint64_t drain=std::accumulate(drains.begin(),drains.end(),uint64_t(0));
        uint64_t reset=std::accumulate(resets.begin(),resets.end(),uint64_t(0));
        Json result={{"condition",c.at("name")},{"method","iaa_8"},{"ef",ef},{"k",k},{"queries",nq},
            {"hits",hits},{"returned",returned},{"recall",double(hits)/(nq*k)},{"search_ns",ns},
            {"async_drain_ns",drain},{"reset_ns",reset},{"qps",nq*1e9/ns},
            {"qps_including_drain",nq*1e9/(ns+drain)},{"qps_including_reset_and_drain",nq*1e9/(ns+reset+drain)}};
#ifdef DECOMPOSITION_PROFILE
        recorder.queries.flush(); recorder.jobs_csv.flush(); recorder.calls_csv.flush();
        if(!recorder.queries || !recorder.jobs_csv || !recorder.calls_csv)throw std::runtime_error("Failed flushing trace files");
#endif
        std::ofstream out(prefix+".json");out<<result.dump(2)<<'\n';out.close();
        if(!out)throw std::runtime_error("Failed writing result JSON");
        std::cout<<"RESULT "<<result.dump()<<std::endl;
    }
    return 0;
}
}
int main(int argc,char** argv) {
    try{return bench::run(argc,argv);}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}
}
