#include "sync_audit.hpp"
#include "native_trace.hpp"
#define main ups_native_main
#include "../vendor/end_to_end/vectordb/cpp_examples/filter_search_examples/exact_match/compass_search_w_iaa_async_grouping.cpp"
#undef main
int main(int argc, char** argv) {
    try {
        std::string prefix; size_t k=0;
        for(int i=1;i+1<argc;++i) {
            if(std::string(argv[i])=="--summary-out") prefix=argv[i+1];
            if(std::string(argv[i])=="--k") k=std::stoull(argv[i+1]);
        }
        if(prefix.empty() || !k) return ups_native_main(argc,argv);
        const std::string suffix=".summary.txt";
        if(prefix.size()>=suffix.size() && prefix.compare(prefix.size()-suffix.size(),suffix.size(),suffix)==0)
            prefix.resize(prefix.size()-suffix.size());
        ups_trace::open(prefix,k); UPS_AUDIT(ups_audit::reset());
        int status=ups_native_main(argc,argv);
        if(!status) ups_trace::finish();
        return status;
    } catch(const std::exception& e) { std::cerr<<"ERROR "<<e.what()<<'\n';return 1; }
}
