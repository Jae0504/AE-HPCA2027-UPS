#include "ipp_codec.hpp"
#include "native_trace.hpp"
#define main sw_native_main
#include "../vendor/end_to_end/vectordb/cpp_examples/filter_search_examples/range_search/compass_search_w_lz4_only_tb.cpp"
#undef main
int main(int argc, char** argv) {
    try {
        updated_sw::initialize();
        updated_sw::prepare_decoder();
        std::string prefix;
        size_t k=0;
        for(int i=1;i+1<argc;++i) {
            if(std::string(argv[i])=="--summary-out")prefix=argv[i+1];
            if(std::string(argv[i])=="--k")k=std::stoull(argv[i+1]);
        }
        if(prefix.empty() || !k)throw std::runtime_error("--summary-out and --k are required");
        const std::string suffix=".summary.txt";
        if(prefix.size()>=suffix.size() && prefix.compare(prefix.size()-suffix.size(),suffix.size(),suffix)==0)
            prefix.resize(prefix.size()-suffix.size());
        sw_trace::open(prefix,k);
        int status=sw_native_main(argc,argv);
        if(!status)sw_trace::finish();
        return status;
    } catch(const std::exception& error) {std::cerr<<"ERROR "<<error.what()<<'\n';return 1;}
}
