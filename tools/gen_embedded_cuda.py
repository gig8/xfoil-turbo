"""
Compile src/xfoil_cuda_kernels.cuh into multi-arch CUDA CUBINs + universal PTX
using local NVRTC, compress each payload with raw LZ4 block encoding, verify
exact round-trip decompression, and generate:
  - src/xfoil_cuda_embedded.hpp
  - src/xfoil_cuda_embedded.cpp
"""

import ctypes
import hashlib
import os
import struct
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUH_PATH = ROOT / "src" / "xfoil_cuda_kernels.cuh"
NVRTC_DIR = Path(os.environ.get("XFOIL_NVRTC_DIR", str(ROOT / "toolchains" / "nvrtc" / "nvidia" / "cuda_nvrtc" / "bin")))
OUT_HPP = ROOT / "src" / "xfoil_cuda_embedded.hpp"
OUT_CPP = ROOT / "src" / "xfoil_cuda_embedded.cpp"

ARCHS = [
    ("sm_70",      70, False),
    ("sm_75",      75, False),
    ("sm_80",      80, False),
    ("sm_86",      86, False),
    ("sm_89",      89, False),
    ("sm_90",      90, False),
    ("sm_120",    120, False),
    ("compute_75",  0, True),  # universal PTX fallback
]


def lz4_compress_block(data: bytes) -> bytes:
    """Fast, pure-Python LZ4 raw-block compressor (guaranteed standard LZ4 block format)."""
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()
    hash_bits = 16
    hash_mask = (1 << hash_bits) - 1
    htable = [-1] * (1 << hash_bits)

    ip = 0
    anchor = 0
    limit = n - 12  # last 5 bytes must be literals, need 4-byte reads

    def write_len(extra: int):
        while extra >= 255:
            out.append(255)
            extra -= 255
        out.append(extra)

    while ip < limit:
        # 4-byte sequence hash
        seq = struct.unpack_from("<I", data, ip)[0]
        h = ((seq * 2654435761) & 0xFFFFFFFF) >> (32 - hash_bits)
        ref = htable[h]
        htable[h] = ip

        if ref >= 0 and (ip - ref) <= 65535 and data[ref:ref + 4] == data[ip:ip + 4]:
            # Extend match greedily
            mlen = 4
            max_m = n - 5 - ip
            # Compare in chunks for speed in Python
            while mlen + 64 <= max_m and data[ref + mlen:ref + mlen + 64] == data[ip + mlen:ip + mlen + 64]:
                mlen += 64
            while mlen < max_m and data[ref + mlen] == data[ip + mlen]:
                mlen += 1

            lit_len = ip - anchor
            m_tok = min(mlen - 4, 15)
            l_tok = min(lit_len, 15)
            out.append((l_tok << 4) | m_tok)
            if lit_len >= 15:
                write_len(lit_len - 15)
            if lit_len > 0:
                out.extend(data[anchor:ip])

            off = ip - ref
            out.append(off & 0xFF)
            out.append((off >> 8) & 0xFF)
            if mlen - 4 >= 15:
                write_len((mlen - 4) - 15)

            ip += mlen
            anchor = ip
            # Populate hash slightly behind ip for better ratio
            if ip < limit:
                prev = ip - 2
                s2 = struct.unpack_from("<I", data, prev)[0]
                htable[((s2 * 2654435761) & 0xFFFFFFFF) >> (32 - hash_bits)] = prev
        else:
            ip += 1

    # Emit final literals
    lit_len = n - anchor
    l_tok = min(lit_len, 15)
    out.append(l_tok << 4)
    if lit_len >= 15:
        write_len(lit_len - 15)
    out.extend(data[anchor:n])
    return bytes(out)


def lz4_decompress_block(src: bytes, dst_len: int) -> bytes:
    """Reference decoder matching our C++ lz4_decompress_block line-for-line."""
    dst = bytearray()
    ip = 0
    src_len = len(src)
    while ip < src_len:
        tok = src[ip]
        ip += 1
        lit_len = tok >> 4
        if lit_len == 15:
            while True:
                s = src[ip]
                ip += 1
                lit_len += s
                if s != 255:
                    break
        dst.extend(src[ip:ip + lit_len])
        ip += lit_len
        if ip >= src_len:
            break
        off = src[ip] | (src[ip + 1] << 8)
        ip += 2
        mlen = (tok & 0x0F) + 4
        if (tok & 0x0F) == 15:
            while True:
                s = src[ip]
                ip += 1
                mlen += s
                if s != 255:
                    break
        for _ in range(mlen):
            dst.append(dst[-off])
    assert len(dst) == dst_len, f"Length mismatch: {len(dst)} vs {dst_len}"
    return bytes(dst)


def _load_nvrtc():
    if os.name == "nt":
        if NVRTC_DIR.is_dir():
            ctypes.windll.kernel32.SetDllDirectoryW(str(NVRTC_DIR))
            for nm in ("nvrtc64_120_0.dll", "nvrtc64_130_0.dll"):
                cand = NVRTC_DIR / nm
                if cand.is_file():
                    return ctypes.CDLL(str(cand))
        for nm in ("nvrtc64_120_0.dll", "nvrtc64_130_0.dll"):
            try:
                return ctypes.CDLL(nm)
            except OSError:
                pass
        raise RuntimeError(f"Could not load nvrtc DLL (set XFOIL_NVRTC_DIR); tried {NVRTC_DIR}")
    env_lib = os.environ.get("XFOIL_NVRTC_LIB")
    if env_lib:
        return ctypes.CDLL(env_lib)
    for cand in (
        NVRTC_DIR / "libnvrtc.so.12",
        Path("/usr/local/cuda/lib64/libnvrtc.so.12"),
        Path("/usr/lib/x86_64-linux-gnu/libnvrtc.so.12"),
    ):
        if cand.is_file():
            return ctypes.CDLL(str(cand))
    for nm in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"):
        try:
            return ctypes.CDLL(nm)
        except OSError:
            pass
    raise RuntimeError("Could not load libnvrtc.so (set XFOIL_NVRTC_DIR or XFOIL_NVRTC_LIB)")


def main():
    t0 = time.perf_counter()
    nvrtc = _load_nvrtc()
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    cu_src = CUH_PATH.read_bytes()
    entries = []
    total_raw = 0
    total_comp = 0

    for arch_name, sm_code, is_ptx in ARCHS:
        ta = time.perf_counter()
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cu_src, b"xfoil_cuda_kernels.cuh", 0, None, None)
        assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
        opts = (ctypes.c_char_p * 4)(
            f"--gpu-architecture={arch_name}".encode("ascii"),
            b"--ftz=true",
            b"--prec-div=false",
            b"--prec-sqrt=false",
        )
        rc = nvrtc.nvrtcCompileProgram(prog, 4, opts)
        if rc != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(lsz.value)
            nvrtc.nvrtcGetProgramLog(prog, lbuf)
            raise RuntimeError(f"NVRTC failed for {arch_name} (rc={rc}):\n{lbuf.value.decode(errors='ignore')}")

        sz = ctypes.c_size_t()
        if is_ptx:
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            nvrtc.nvrtcGetPTX(prog, buf)
        else:
            nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            nvrtc.nvrtcGetCUBIN(prog, buf)
        raw = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        comp = lz4_compress_block(raw)
        dec = lz4_decompress_block(comp, len(raw))
        assert dec == raw, f"LZ4 round-trip mismatch on {arch_name}!"
        sha = hashlib.sha256(raw).hexdigest()[:12]
        total_raw += len(raw)
        total_comp += len(comp)
        print(f"  {arch_name:10s}: raw={len(raw):7d}  lz4={len(comp):6d} ({100.0*len(comp)/len(raw):4.1f}%)  sha={sha}  ({time.perf_counter()-ta:.1f}s)", flush=True)
        entries.append((arch_name, sm_code, is_ptx, len(raw), comp))

    OUT_HPP.write_text("""#pragma once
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
""", encoding="utf-8")

    # Emit compact C++ byte arrays
    with OUT_CPP.open("w", encoding="utf-8") as f:
        f.write("// Auto-generated by tools/gen_embedded_cuda.py — DO NOT EDIT BY HAND\n")
        f.write('#include "xfoil_cuda_embedded.hpp"\n\n')
        f.write("namespace xfoil {\nnamespace cuda {\nnamespace {\n\n")
        for arch_name, sm_code, is_ptx, raw_sz, comp in entries:
            sym = f"k_blob_{arch_name}"
            f.write(f"alignas(16) const uint8_t {sym}[{len(comp)}] = {{\n")
            for i in range(0, len(comp), 24):
                chunk = comp[i:i + 24]
                f.write("  " + ",".join(str(b) for b in chunk) + ",\n")
            f.write("};\n\n")
        f.write("const EmbeddedKernelBlob k_table[] = {\n")
        for arch_name, sm_code, is_ptx, raw_sz, comp in entries:
            sym = f"k_blob_{arch_name}"
            f.write(f'  {{"{arch_name}", {sm_code}, {"true" if is_ptx else "false"}, {raw_sz}u, {len(comp)}u, {sym}}},\n')
        f.write("};\n\n} // namespace\n\n")
        f.write("const EmbeddedKernelBlob* embedded_kernels_table(size_t& out_count) {\n")
        f.write("    out_count = sizeof(k_table) / sizeof(k_table[0]);\n")
        f.write("    return k_table;\n")
        f.write("}\n\n} // namespace cuda\n} // namespace xfoil\n")

    print(f"Generated {OUT_HPP.name} & {OUT_CPP.name}: total_raw={total_raw/1e6:.2f} MB -> lz4={total_comp/1e6:.2f} MB ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
