#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace xfoil {
namespace cuda {

struct EmbeddedKernelBlob {
    const char* name;
    int sm_code;        // e.g. 70, 75, 80, 86, 89, 90, 120; 0 for universal PTX
    bool is_ptx;
    size_t raw_size;
    size_t comp_size;
    const uint8_t* comp_data;
};

const EmbeddedKernelBlob* embedded_kernels_table(size_t& out_count);

inline bool lz4_decompress_block(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    size_t ip = 0, op = 0;
    while (ip < src_len) {
        uint8_t tok = src[ip++];
        size_t lit_len = tok >> 4;
        if (lit_len == 15) {
            uint8_t s = 0;
            do {
                if (ip >= src_len) return false;
                s = src[ip++];
                lit_len += s;
            } while (s == 255);
        }
        if (ip + lit_len > src_len || op + lit_len > dst_len) return false;
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip >= src_len) break;
        if (ip + 2 > src_len) return false;
        size_t off = static_cast<size_t>(src[ip]) | (static_cast<size_t>(src[ip + 1]) << 8);
        ip += 2;
        if (off == 0 || off > op) return false;
        size_t mlen = (tok & 0x0F) + 4;
        if ((tok & 0x0F) == 15) {
            uint8_t s = 0;
            do {
                if (ip >= src_len) return false;
                s = src[ip++];
                mlen += s;
            } while (s == 255);
        }
        if (op + mlen > dst_len) return false;
        for (size_t k = 0; k < mlen; ++k) {
            dst[op + k] = dst[op + k - off];
        }
        op += mlen;
    }
    return op == dst_len;
}

inline bool load_embedded_kernel(int cc_major, int cc_minor, bool want_ptx, std::vector<char>& out_bin, std::string* out_name = nullptr) {
    size_t count = 0;
    const auto* tbl = embedded_kernels_table(count);
    int target_sm = cc_major * 10 + cc_minor;
    const EmbeddedKernelBlob* match = nullptr;
    for (size_t i = 0; i < count; ++i) {
        if (!want_ptx && !tbl[i].is_ptx && tbl[i].sm_code == target_sm) {
            match = &tbl[i];
            break;
        }
        if (want_ptx && tbl[i].is_ptx) {
            match = &tbl[i];
            break;
        }
    }
    if (!match) return false;
    out_bin.resize(match->raw_size);
    if (!lz4_decompress_block(match->comp_data, match->comp_size,
                              reinterpret_cast<uint8_t*>(out_bin.data()), match->raw_size)) {
        out_bin.clear();
        return false;
    }
    if (out_name) *out_name = match->name;
    return true;
}

} // namespace cuda
} // namespace xfoil
