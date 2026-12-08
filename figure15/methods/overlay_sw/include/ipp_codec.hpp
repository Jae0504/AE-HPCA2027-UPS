#pragma once
#include <ipp.h>
#include <qpl/qpl.h>
#include <lz4.h>
#include <lz4hc.h>
#if SW_CODEC_DEFLATE
#include <zlib.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace updated_sw {
struct Counters {
    uint64_t lz4_calls = 0, inflate_calls = 0, decompressed_blocks = 0;
    uint64_t scan_bytes = 0, bitmap_bytes = 0, qpl_calls = 0;
};
inline thread_local Counters counters;
inline Ipp64u enabled_features = 0;
inline std::string ipp_cpu, ipp_version;
inline constexpr Ipp64u avx2_features = ippCPUID_MMX | ippCPUID_SSE | ippCPUID_SSE2 |
    ippCPUID_SSE3 | ippCPUID_SSSE3 | ippCPUID_SSE41 | ippCPUID_SSE42 | ippCPUID_AVX |
    ippAVX_ENABLEDBYOS | ippCPUID_F16C | ippCPUID_MOVBE | ippCPUID_AVX2 | ippCPUID_PREFETCHW;

inline void initialize() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512bw"))
        throw std::runtime_error("AVX2 and AVX512F/BW are required");
    if (ippSetCpuFeatures(avx2_features) != ippStsNoErr)
        throw std::runtime_error("Cannot select Intel IPP AVX2 L9 dispatch");
    enabled_features = ippGetEnabledCpuFeatures();
    const auto* version = ippdcGetLibVersion();
    ipp_cpu = version->targetCpu;
    ipp_version = version->Version;
    if (!(enabled_features & ippCPUID_AVX2) || (enabled_features & ippCPUID_AVX512F) || ipp_cpu != "l9")
        throw std::runtime_error("Intel IPP did not select the required AVX2 L9 code");
    std::cout << "IPP_DISPATCH " << ipp_cpu << ' ' << ipp_version
              << " features=" << enabled_features << " scan=AVX512F/BW" << std::endl;
}

inline const char* method() {
#if SW_CODEC_DEFLATE
    return "updated_overlay-SW(Deflate)";
#else
    return "updated_overlay-SW(LZ4)";
#endif
}

#if SW_CODEC_DEFLATE
struct Compressor {
    std::vector<uint8_t> storage;
    qpl_job* job = nullptr;
    Compressor() {
        uint32_t size = 0;
        if (qpl_get_job_size(qpl_path_hardware, &size) != QPL_STS_OK)
            throw std::runtime_error("QPL hardware compressor size failed");
        storage.resize(size);
        job = reinterpret_cast<qpl_job*>(storage.data());
        if (qpl_init_job(qpl_path_hardware, job) != QPL_STS_OK)
            throw std::runtime_error("QPL hardware compressor initialization failed");
    }
    ~Compressor() { if (job) qpl_fini_job(job); }
};
inline thread_local Compressor* compressor = nullptr;

struct Inflater {
    z_stream stream{};
    Inflater() {
        if (inflateInit2(&stream, -MAX_WBITS) != Z_OK)
            throw std::runtime_error("IPP zlib raw inflate initialization failed");
    }
    ~Inflater() { inflateEnd(&stream); }
};
inline thread_local Inflater* inflater = nullptr;
#endif

inline void prepare_decoder() {
#if SW_CODEC_DEFLATE
    static thread_local Inflater state;
    inflater = &state;
#endif
}

inline std::vector<char> compress(const uint8_t* data, size_t bytes) {
    if (!bytes || bytes > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Invalid compression block size");
#if SW_CODEC_DEFLATE
    static thread_local Compressor state;
    compressor = &state;
    std::vector<char> output(bytes * 2 + 1024);
    auto* job = state.job;
    job->op = qpl_op_compress;
    job->level = qpl_default_level;
    job->next_in_ptr = const_cast<uint8_t*>(data);
    job->available_in = bytes;
    job->next_out_ptr = reinterpret_cast<uint8_t*>(output.data());
    job->available_out = output.size();
    job->flags = QPL_FLAG_FIRST | QPL_FLAG_LAST | QPL_FLAG_DYNAMIC_HUFFMAN | QPL_FLAG_OMIT_VERIFY;
    const auto status = qpl_execute_job(job);
    if (status != QPL_STS_OK || !job->total_out)
        throw std::runtime_error("QPL preparation compression failed: " + std::to_string(status));
    output.resize(job->total_out);
#else
    std::vector<char> output(LZ4_compressBound(static_cast<int>(bytes)));
    int size = LZ4_compress_HC(reinterpret_cast<const char*>(data), output.data(),
                             bytes, output.size(), 12);
    if (size <= 0) throw std::runtime_error("LZ4-HC level 12 compression failed");
    output.resize(size);
#endif
    return output;
}

inline int decompress(const char* source, char* output, int compressed_bytes, int raw_bytes) {
    if (!source || !output || compressed_bytes <= 0 || raw_bytes <= 0)
        throw std::runtime_error("Invalid compressed block");
#if SW_CODEC_DEFLATE
    if (!inflater) throw std::runtime_error("Decoder was not prepared outside the query timer");
    auto& stream = inflater->stream;
    if (inflateReset(&stream) != Z_OK) throw std::runtime_error("IPP inflate reset failed");
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(source));
    stream.avail_in = compressed_bytes;
    stream.next_out = reinterpret_cast<Bytef*>(output);
    stream.avail_out = raw_bytes;
    int status = inflate(&stream, Z_FINISH);
    if (status != Z_STREAM_END || stream.total_out != static_cast<unsigned>(raw_bytes) || stream.avail_in)
        throw std::runtime_error("IPP Deflate decode/length verification failed: " + std::to_string(status));
#else
    int size = raw_bytes;
    const auto status = ippsDecodeLZ4_8u(reinterpret_cast<const Ipp8u*>(source), compressed_bytes,
                                      reinterpret_cast<Ipp8u*>(output), &size);
    ++counters.lz4_calls;
    if (status != ippStsNoErr || size != raw_bytes)
        throw std::runtime_error("IPP LZ4 decode/length verification failed: " + std::to_string(status));
#endif
    ++counters.decompressed_blocks;
    return raw_bytes;
}
}  // namespace updated_sw
