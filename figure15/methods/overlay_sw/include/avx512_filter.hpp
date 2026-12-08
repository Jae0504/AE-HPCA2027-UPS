#pragma once
#include "ipp_codec.hpp"
#include <immintrin.h>
#include <bitset>
#include <array>

// Keep the existing explicit AVX-512 implementation local to these helpers.
// Callers (including graph traversal and distance calculation) use baseline flags.
namespace updated_sw {
inline uint64_t tail_mask(size_t length) {
    return length >= 64 ? ~uint64_t(0) : (uint64_t(1) << length) - 1;
}

__attribute__((target("avx512f,avx512bw")))
inline void bitmap_or(uint8_t* output, const uint8_t* input, size_t bytes) {
    for (size_t offset = 0; offset < bytes; offset += 64) {
        const auto mask = static_cast<__mmask64>(tail_mask(std::min<size_t>(64, bytes-offset)));
        const auto a = _mm512_maskz_loadu_epi8(mask, output+offset);
        const auto b = _mm512_maskz_loadu_epi8(mask, input+offset);
        _mm512_mask_storeu_epi8(output+offset, mask, _mm512_or_si512(a, b));
    }
    counters.bitmap_bytes += bytes;
}

__attribute__((target("avx512f,avx512bw")))
inline void bitmap_combine(uint8_t* output, const uint8_t* left, const uint8_t* right,
                           size_t bytes, bool conjunction) {
    for (size_t offset = 0; offset < bytes; offset += 64) {
        const auto mask = static_cast<__mmask64>(tail_mask(std::min<size_t>(64, bytes-offset)));
        const auto a = _mm512_maskz_loadu_epi8(mask, left+offset);
        const auto b = _mm512_maskz_loadu_epi8(mask, right+offset);
        const auto result = conjunction ? _mm512_and_si512(a,b) : _mm512_or_si512(a,b);
        _mm512_mask_storeu_epi8(output+offset, mask, result);
    }
    counters.bitmap_bytes += bytes;
}

__attribute__((target("avx512f,avx512bw")))
inline void scan_u8(const uint8_t* input, size_t count, const std::bitset<256>& allowed,
                    std::vector<uint8_t>& bitmap) {
    if (bitmap.size() < (count+7)/8) throw std::runtime_error("FID bitmap was not preallocated");
    std::array<uint8_t, 256> groups;
    size_t group_count = 0;
    for (size_t group = 0; group < 256; ++group) if (allowed[group]) groups[group_count++] = group;
    for (size_t offset = 0; offset < count; offset += 64) {
        const size_t take = std::min<size_t>(64, count-offset);
        const auto valid = static_cast<__mmask64>(tail_mask(take));
        const auto values = _mm512_maskz_loadu_epi8(valid, input+offset);
        uint64_t matched = 0;
        for (size_t group = 0; group < group_count; ++group)
            matched |= _mm512_cmpeq_epu8_mask(values, _mm512_set1_epi8(static_cast<char>(groups[group])));
        matched &= valid;
        std::memcpy(bitmap.data()+offset/8, &matched, (take+7)/8);
    }
    counters.scan_bytes += count;
}

__attribute__((target("avx512f,avx512bw")))
inline void scan_u32(const uint8_t* input, size_t bytes, uint32_t low, uint32_t high,
                     std::vector<uint8_t>& bitmap) {
    if (bytes % 4 || bitmap.size() < (bytes/4+7)/8)
        throw std::runtime_error("Invalid numeric FID block or bitmap allocation");
    const auto lo = _mm512_set1_epi32(static_cast<int32_t>(low));
    const auto hi = _mm512_set1_epi32(static_cast<int32_t>(high));
    const size_t count = bytes/4;
    for (size_t offset = 0; offset < count; offset += 16) {
        const size_t take = std::min<size_t>(16, count-offset);
        const auto valid = static_cast<__mmask16>((uint32_t(1) << take)-1);
        const auto values = _mm512_maskz_loadu_epi32(valid, input+offset*4);
        const uint16_t matched = valid & _mm512_cmp_epu32_mask(values, lo, _MM_CMPINT_GE) &
                                 _mm512_cmp_epu32_mask(values, hi, _MM_CMPINT_LE);
        std::memcpy(bitmap.data()+offset/8, &matched, (take+7)/8);
    }
    counters.scan_bytes += bytes;
}

inline bool test(const std::vector<uint8_t>& bitmap, size_t bit) {
    return (bitmap.at(bit/8) & (1u << (bit%8))) != 0;
}
}  // namespace updated_sw
