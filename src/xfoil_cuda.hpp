#pragma once
#include "xfoil_solver.hpp"
#include "xfoil_dispatch.hpp"
#ifdef XFOIL_USE_EMBEDDED_CUDA
#include "xfoil_cuda_embedded.hpp"
#endif
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <thread>
#include <map>
#include <tuple>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#include <limits.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace xfoil {
namespace cuda {

inline void cuda_ensure_inviscid(AirfoilData& af) {
#ifdef XFOIL_USE_DISPATCH
    xfoil::dispatch::get_ops().ensure_airfoil_inviscid(af);
#else
    xfoil::ensure_airfoil_inviscid(af);
#endif
}

inline void cuda_build_wake(const AirfoilData& af, float alpha_rad, float waklen, WakeCache& wc) {
#ifdef XFOIL_USE_DISPATCH
    xfoil::dispatch::get_ops().build_wake_cache(af, alpha_rad, waklen, wc);
#else
    xfoil::build_wake_cache(af, alpha_rad, waklen, wc);
#endif
}

inline std::vector<std::vector<PolarPoint>>
cuda_solve_batch_cpu(std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs,
                     int num_threads = 0, bool share_wakes = true) {
#ifdef XFOIL_USE_DISPATCH
    const auto original = xfoil::dispatch::get_ops().solve_batch_cpu;
#else
    const auto original = &xfoil::solve_batch_cpu;
#endif
    return xfoil::dispatch::solve_batch_by_mode(original, airfoils, jobs, num_threads, share_wakes);
}

inline void cuda_solve_cpu_subset(const std::vector<AirfoilData>& airfoils,
                                  const std::vector<PolarJob>& jobs,
                                  const std::vector<int>& cpu_orig_idx,
                                  const std::vector<WakeCache>& wake_pool,
                                  const std::vector<std::vector<int>>& job_wake_ids,
                                  std::vector<std::vector<PolarPoint>>& results,
                                  int cpu_threads) {
#ifdef XFOIL_USE_DISPATCH
    xfoil::dispatch::get_ops().solve_cpu_subset(
        airfoils, jobs, cpu_orig_idx, wake_pool, job_wake_ids, results, cpu_threads);
#else
    xfoil::solve_cpu_subset(
        airfoils, jobs, cpu_orig_idx, wake_pool, job_wake_ids, results, cpu_threads);
#endif
}

inline int cuda_default_threads() {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::default_cpu_threads();
#else
    int n = 0;
#ifdef _OPENMP
    n = omp_get_max_threads();
#endif
    if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, n);
#endif
}

inline const char* cuda_active_isa() {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::active_isa_name();
#else
#ifdef __AVX512F__
    return "AVX-512";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "SSE2";
#endif
#endif
}

// Mirror exact GPU struct layouts from xfoil_cuda_kernels.cuh
static constexpr int GPU_MAX_N   = 224;
static constexpr int GPU_MAX_NW  = 32;
static constexpr int GPU_MAX_TOT = 256;
static constexpr int GPU_MAX_IVX = 160;

struct GpuAirfoil {
    int n, sharp;
    float x[GPU_MAX_N + 2];
    float y[GPU_MAX_N + 2];
    float xp[GPU_MAX_N + 2];
    float yp[GPU_MAX_N + 2];
    float s[GPU_MAX_N + 2];
    float nx[GPU_MAX_N + 2];
    float ny[GPU_MAX_N + 2];
    float apanel[GPU_MAX_N + 2];
    float gamu0[GPU_MAX_N + 2];
    float gamu1[GPU_MAX_N + 2];
    float sle, xle, yle, xte, yte, chord, dste, ante, aste, xcmref, ycmref;
};

struct GpuWake {
    int n, nw, ntot, ld;
    float alpha_rad;
    float wx[GPU_MAX_NW + 2];
    float wy[GPU_MAX_NW + 2];
    float ws[GPU_MAX_NW + 2];
    float wnx[GPU_MAX_NW + 2];
    float wny[GPU_MAX_NW + 2];
    float wapanel[GPU_MAX_NW + 2];
    float qinvu_w0[GPU_MAX_NW + 2];
    float qinvu_w1[GPU_MAX_NW + 2];
    long long dij_offset;
};

struct GpuJobMeta {
    int airfoil_idx;
    int alpha_offset;
    int n_alphas;
    int retyp, matyp, idamp, itmax;
    float reinf1, minf1, acrit0, acrit1, xstrip0, xstrip1, waklen, vaccel;
};

struct GpuPolarPoint {
    float alpha_deg;
    float cl, cd, cdp, cdf, cm;
    float top_xtr, bot_xtr, rmsbl;
    int iters;
    int converged;
};

struct GpuPolarState {
    int job_idx, alpha_idx, iter, active, need_init, retried;
    int n, nw, ntot, nsys, ld_s, wake_id;
    int ist;
    int iblte[2], nbl[2], itran[2], tforce[2];
    float sst, sst_go, sst_gp;
    float alfa, adeg, cosa, sina, awake, avisc, mvisc;
    float minf, minf_cl, reinf, reinf_cl, tklam, tkl_msq;
    float cl, cm, cd, cdf, cl_alf, cl_msq;
    float psio, sigte, gamte, sigte_a, gamte_a;
    float rmsbl, rmxbl, rlx, rms_prev1, rms_prev2;
    int lvconv, lblini, lipan, lwake;
    float xoctr[2], yoctr[2], xssitr[2];

    float wgap[GPU_MAX_NW + 2];
    float gam[GPU_MAX_N + 2], gam_a[GPU_MAX_N + 2];
    float qinv[GPU_MAX_TOT + 2], qvis[GPU_MAX_TOT + 2], qinv_a[GPU_MAX_TOT + 2];

    int ipan[2][GPU_MAX_IVX + 2];
    int isys[2][GPU_MAX_IVX + 2];
    float xssi[2][GPU_MAX_IVX + 2];
    float uedg[2][GPU_MAX_IVX + 2];
    float uinv[2][GPU_MAX_IVX + 2];
    float uinv_a[2][GPU_MAX_IVX + 2];
    float mass[2][GPU_MAX_IVX + 2];
    float thet[2][GPU_MAX_IVX + 2];
    float dstr[2][GPU_MAX_IVX + 2];
    float ctau[2][GPU_MAX_IVX + 2];
    float vti[2][GPU_MAX_IVX + 2];
    float usav[2][GPU_MAX_IVX + 2];
    float unew[2][GPU_MAX_IVX + 2];
    float u_ac[2][GPU_MAX_IVX + 2];

    float va[GPU_MAX_TOT + 2][3][2];
    float vb[GPU_MAX_TOT + 2][3][2];
    float vz[3][2];
    float vdel[GPU_MAX_TOT + 2][3][2];

    float c1[GPU_MAX_TOT][3];
    float c2[GPU_MAX_TOT][3];
    float vsx[GPU_MAX_TOT][3];
    float diag1[GPU_MAX_TOT][3];
    float diag2[GPU_MAX_TOT][3];
    int   r_prev[GPU_MAX_TOT];
    int   r_flags[GPU_MAX_TOT];
    float xi_ule1[2], xi_ule2[2];
    float dte_ute1, dte_ute2, dte_mte1, dte_mte2;
    int   r_le1, r_le2, jvte1, jvte2, ivte1, ivz;
    int   sys_pan[GPU_MAX_TOT];
    float sys_vti[GPU_MAX_TOT];

    float rstbl, rstbl_ms, hstinv, hstinv_ms, reybl, reybl_re, reybl_ms;
    float tkbl, tkbl_ms, dwte, ma_clmr, re_clmr, msq_clmr;
    float s_rhs0[GPU_MAX_TOT], s_rhs1[GPU_MAX_TOT];
    int   s_perm[GPU_MAX_TOT];

    // Shamanskii exact frozen-LU reuse + MRCHDU skip state
    int   lu_valid, lu_ist, lu_itran[2], reuse_cnt, prev_reuse, do_reuse, was_cold;
    float s_inv0[GPU_MAX_TOT], s_a01[GPU_MAX_TOT], s_f10[GPU_MAX_TOT];
    float s_f20[GPU_MAX_TOT],  s_inv1[GPU_MAX_TOT], s_f21[GPU_MAX_TOT];
    float lu_row_sc[GPU_MAX_TOT];
    int   lu_piv[GPU_MAX_TOT];
};

// Minimal CUDA Driver & NVRTC dynamic bindings (zero CUDA Toolkit headers needed — Windows & Linux!)
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = unsigned long long;
using nvrtcResult = int;
using nvrtcProgram = void*;

#ifdef _WIN32
using DynLib = HMODULE;
#else
using DynLib = void*;
#endif

inline DynLib dyn_open(const char* name) {
#ifdef _WIN32
    return LoadLibraryA(name);
#else
    return dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

inline void* dyn_sym_raw(DynLib m, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(m, name));
#else
    return dlsym(m, name);
#endif
}

inline std::filesystem::path get_self_exe_path() {
    namespace fs = std::filesystem;
#ifdef _WIN32
    char buf[MAX_PATH]{};
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return fs::path(buf);
#elif defined(__linux__)
    char buf[PATH_MAX]{};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) return fs::path(buf.c_str());
    }
#endif
    return fs::path();
}

inline std::filesystem::path get_self_module_dir() {
    namespace fs = std::filesystem;
#ifdef _WIN32
    HMODULE hm = nullptr;
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&get_self_module_dir), &hm)) {
        char buf[MAX_PATH]{};
        DWORD n = GetModuleFileNameA(hm, buf, MAX_PATH);
        if (n > 0 && n < MAX_PATH) return fs::path(buf).parent_path();
    }
#elif defined(__linux__) || defined(__APPLE__)
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&get_self_module_dir), &info) && info.dli_fname && info.dli_fname[0]) {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(fs::path(info.dli_fname), ec);
        if (!ec && !p.empty()) return p.parent_path();
        return fs::path(info.dli_fname).parent_path();
    }
#endif
    return fs::path();
}

inline std::filesystem::path resolve_cubin_cache_dir(const std::filesystem::path& root_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (const char* env_cache = std::getenv("XFOIL_CACHE_DIR")) {
        if (env_cache[0]) {
            fs::path p(env_cache);
            fs::create_directories(p, ec);
            if (!ec) return p;
        }
    }
    if (!root_dir.empty() && fs::exists(root_dir / "src" / "xfoil_cuda_kernels.cuh", ec)) {
        fs::path in_tree = root_dir / "build";
        fs::create_directories(in_tree, ec);
        if (!ec) {
            fs::path probe = in_tree / ".xfoil_cache_probe";
            std::ofstream ofs(probe, std::ios::binary);
            if (ofs) {
                ofs.close();
                fs::remove(probe, ec);
                return in_tree;
            }
        }
    }
#ifdef _WIN32
    if (const char* appdata = std::getenv("LOCALAPPDATA")) {
        if (appdata[0]) {
            fs::path p = fs::path(appdata) / "xfoil-turbo" / "cache";
            fs::create_directories(p, ec);
            if (!ec) return p;
        }
    }
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
        if (xdg[0]) {
            fs::path p = fs::path(xdg) / "xfoil-turbo";
            fs::create_directories(p, ec);
            if (!ec) return p;
        }
    }
    if (const char* home = std::getenv("HOME")) {
        if (home[0]) {
            fs::path p = fs::path(home) / ".cache" / "xfoil-turbo";
            fs::create_directories(p, ec);
            if (!ec) return p;
        }
    }
#endif
    fs::path tmp = fs::temp_directory_path(ec) / "xfoil-turbo-cache";
    fs::create_directories(tmp, ec);
    return tmp;
}

struct CudaRuntime {
    DynLib h_cuda  = nullptr;
    DynLib h_nvrtc = nullptr;
    CUdevice   dev  = 0;
    CUcontext  ctx  = nullptr;
    CUmodule   mod  = nullptr;
    CUstream   stream = nullptr;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int smem_default = 49152;
    int smem_optin = 49152;
    int max_blsys_smem = 0;
    int max_lu_smem = 0;
    char dev_name[128]{};
    bool ready = false;
    std::string kernel_source;
    std::string last_error;

    CUfunction fn_alpha_init  = nullptr;
    CUfunction fn_mrchue_cold = nullptr;
    CUfunction fn_trchek_flt  = nullptr;
    CUfunction fn_mrchdu      = nullptr;
    CUfunction fn_decide_reuse= nullptr;
    CUfunction fn_ueset       = nullptr;
    CUfunction fn_blsys       = nullptr;
    CUfunction fn_blsys_tran  = nullptr;
    CUfunction fn_schur_build = nullptr;
    CUfunction fn_schur_lu    = nullptr;
    CUfunction fn_schur_reuse = nullptr;
    CUfunction fn_schur_rec   = nullptr;
    CUfunction fn_update      = nullptr;

    // Driver API function pointers
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, CUstream, void**, void**) = nullptr;
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuFuncGetAttribute)(int*, int, CUfunction) = nullptr;

    // NVRTC function pointers
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;

    static uint64_t fnv1a64(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
        return h;
    }

    template <typename T>
    static bool load_sym(DynLib m, const char* name, T& fn) {
        void* p = dyn_sym_raw(m, name);
        fn = reinterpret_cast<T>(p);
        return fn != nullptr;
    }

    bool init(const std::string& project_root = "") {
        if (ready) return true;

        const char* env_dis = std::getenv("XFOIL_DISABLE_GPU");
        if (env_dis && (std::strcmp(env_dis, "1") == 0 || std::strcmp(env_dis, "true") == 0 || std::strcmp(env_dis, "TRUE") == 0)) {
            last_error = "Disabled by XFOIL_DISABLE_GPU";
            return false;
        }

#ifdef _WIN32
        h_cuda = dyn_open("nvcuda.dll");
        if (!h_cuda) { last_error = "nvcuda.dll not found"; return false; }
#else
        h_cuda = dyn_open("libcuda.so.1");
        if (!h_cuda) h_cuda = dyn_open("libcuda.so");
        if (!h_cuda) { last_error = "libcuda.so.1 not found"; return false; }
#endif

        bool ok = true;
        ok &= load_sym(h_cuda, "cuInit", cuInit);
        ok &= load_sym(h_cuda, "cuDeviceGet", cuDeviceGet);
        ok &= load_sym(h_cuda, "cuDeviceGetName", cuDeviceGetName);
        ok &= load_sym(h_cuda, "cuDeviceGetAttribute", cuDeviceGetAttribute);
        ok &= load_sym(h_cuda, "cuCtxCreate_v2", cuCtxCreate_v2);
        ok &= load_sym(h_cuda, "cuCtxSetCurrent", cuCtxSetCurrent);
        ok &= load_sym(h_cuda, "cuModuleLoadDataEx", cuModuleLoadDataEx);
        ok &= load_sym(h_cuda, "cuModuleGetFunction", cuModuleGetFunction);
        ok &= load_sym(h_cuda, "cuMemAlloc_v2", cuMemAlloc_v2);
        ok &= load_sym(h_cuda, "cuMemFree_v2", cuMemFree_v2);
        ok &= load_sym(h_cuda, "cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2);
        ok &= load_sym(h_cuda, "cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2);
        ok &= load_sym(h_cuda, "cuMemcpyDtoDAsync_v2", cuMemcpyDtoDAsync_v2);
        ok &= load_sym(h_cuda, "cuMemsetD32Async", cuMemsetD32Async);
        ok &= load_sym(h_cuda, "cuStreamCreate", cuStreamCreate);
        ok &= load_sym(h_cuda, "cuStreamSynchronize", cuStreamSynchronize);
        ok &= load_sym(h_cuda, "cuLaunchKernel", cuLaunchKernel);
        ok &= load_sym(h_cuda, "cuFuncSetAttribute", cuFuncSetAttribute);
        load_sym(h_cuda, "cuFuncGetAttribute", cuFuncGetAttribute);
        if (!ok) { last_error = "Missing CUDA Driver API symbol"; return false; }

        if (cuInit(0) != 0 || cuDeviceGet(&dev, 0) != 0) {
            last_error = "cuInit / cuDeviceGet failed"; return false;
        }
        cuDeviceGetName(dev_name, sizeof(dev_name), dev);
        cuDeviceGetAttribute(&cc_major, 75, dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        cuDeviceGetAttribute(&cc_minor, 76, dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        cuDeviceGetAttribute(&sm_count, 16, dev); // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        cuDeviceGetAttribute(&smem_default, 8, dev); // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
        if (cuDeviceGetAttribute(&smem_optin, 97, dev) != 0 || smem_optin <= 0) {
            smem_optin = smem_default;
        }
        if (cc_major < 7) {
            last_error = "GPU compute capability sm_" + std::to_string(cc_major) + std::to_string(cc_minor)
                       + " < 7.0 (requires Volta/Turing/Ampere+); falling back to CPU";
            return false;
        }
        if (cuCtxCreate_v2(&ctx, 4 /*CU_CTX_SCHED_BLOCKING_SYNC*/, dev) != 0) {
            if (cuCtxCreate_v2(&ctx, 0, dev) != 0) { last_error = "cuCtxCreate failed"; return false; }
        }
        if (cuStreamCreate(&stream, 0) != 0) { last_error = "cuStreamCreate failed"; return false; }

        const char* env_exact = std::getenv("XFOIL_GPU_EXACT_DIV");
        const char* env_maxreg = std::getenv("XFOIL_GPU_MAXRREG");
        bool custom_nvrtc = (env_exact && std::atoi(env_exact) != 0) || (env_maxreg && std::atoi(env_maxreg) > 0);
        bool mod_loaded = false;

#ifdef XFOIL_USE_EMBEDDED_CUDA
        // 1. Prefer embedded precompiled CUBIN (exact SM match -> zero JIT, zero NVRTC/source needed!)
        if (!custom_nvrtc) {
            std::vector<char> bin_data;
            std::string bname;
            if (load_embedded_kernel(cc_major, cc_minor, false, bin_data, &bname)) {
                if (cuModuleLoadDataEx(&mod, bin_data.data(), 0, nullptr, nullptr) == 0) {
                    kernel_source = "embedded:" + bname;
                    mod_loaded = true;
                }
            }
            // 2. Fallback to embedded universal PTX (driver JIT compiles for newer/future SM)
            if (!mod_loaded && load_embedded_kernel(cc_major, cc_minor, true, bin_data, &bname)) {
                if (cuModuleLoadDataEx(&mod, bin_data.data(), 0, nullptr, nullptr) == 0) {
                    kernel_source = "embedded:" + bname + "-ptx";
                    mod_loaded = true;
                }
            }
        }
#endif

        // 3. Runtime NVRTC JIT (used by source/wheel builds on Linux & Colab T4, or custom flags)
        if (!mod_loaded) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::path cuh_path, root_dir;

            if (const char* env_cuh = std::getenv("XFOIL_CUDA_KERNEL_PATH")) {
                if (env_cuh[0]) {
                    fs::path ep(env_cuh);
                    if (fs::is_regular_file(ep, ec)) {
                        cuh_path = ep;
                        root_dir = ep.parent_path();
                    } else if (fs::is_regular_file(ep / "xfoil_cuda_kernels.cuh", ec)) {
                        cuh_path = ep / "xfoil_cuda_kernels.cuh";
                        root_dir = ep;
                    } else if (fs::is_regular_file(ep / "src" / "xfoil_cuda_kernels.cuh", ec)) {
                        cuh_path = ep / "src" / "xfoil_cuda_kernels.cuh";
                        root_dir = ep;
                    }
                }
            }

            fs::path mod_dir = get_self_module_dir();
            fs::path exe_path = get_self_exe_path();
            if (cuh_path.empty()) {
                std::vector<fs::path> root_candidates;
                if (!project_root.empty()) root_candidates.push_back(fs::path(project_root));
                if (!mod_dir.empty()) {
                    root_candidates.push_back(mod_dir);
                    root_candidates.push_back(mod_dir.parent_path());
                    root_candidates.push_back(mod_dir.parent_path() / "share" / "xfoil-turbo");
                }
                if (!exe_path.empty()) {
                    root_candidates.push_back(exe_path.parent_path());
                    root_candidates.push_back(exe_path.parent_path().parent_path());
                    root_candidates.push_back(exe_path.parent_path().parent_path() / "share" / "xfoil-turbo");
                }
                root_candidates.push_back(fs::current_path(ec));
                root_candidates.push_back(fs::current_path(ec).parent_path());

                for (const auto& rc : root_candidates) {
                    if (rc.empty()) continue;
                    if (fs::is_regular_file(rc / "src" / "xfoil_cuda_kernels.cuh", ec)) {
                        cuh_path = rc / "src" / "xfoil_cuda_kernels.cuh";
                        root_dir = rc;
                        break;
                    }
                    if (fs::is_regular_file(rc / "xfoil_cuda_kernels.cuh", ec)) {
                        cuh_path = rc / "xfoil_cuda_kernels.cuh";
                        root_dir = rc;
                        break;
                    }
                }
            }
            if (cuh_path.empty()) {
                last_error = "No compatible embedded CUDA module for sm_" + std::to_string(cc_major) + std::to_string(cc_minor)
                           + " (and xfoil_cuda_kernels.cuh not found)";
                return false;
            }

            std::ifstream ifs(cuh_path, std::ios::binary);
            std::stringstream ss; ss << ifs.rdbuf();
            std::string cu_src = ss.str();

            std::vector<std::string> opt_strs;
            char arch_opt[64];
            std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=sm_%d%d", cc_major, cc_minor);
            opt_strs.push_back(arch_opt);
            if (!env_exact || std::atoi(env_exact) == 0) {
                opt_strs.push_back("--ftz=true");
                opt_strs.push_back("--prec-div=false");
                opt_strs.push_back("--prec-sqrt=false");
            }
            if (env_maxreg && std::atoi(env_maxreg) > 0) {
                opt_strs.push_back(std::string("--maxrregcount=") + env_maxreg);
            }

            std::string flag_sig;
            for (const auto& o : opt_strs) { flag_sig += o; flag_sig += ";"; }
            uint64_t src_hash = fnv1a64(cu_src + "\nFLAGS:" + flag_sig);

            char cache_name[64];
            std::snprintf(cache_name, sizeof(cache_name), "xfoil_sm%d%d_%016llx.cubin",
                          cc_major, cc_minor, static_cast<unsigned long long>(src_hash));
            fs::path cache_dir = resolve_cubin_cache_dir(root_dir);
            fs::path cache_path = cache_dir / cache_name;

            std::vector<char> bin_data;
            if (fs::is_regular_file(cache_path, ec)) {
                std::ifstream cf(cache_path, std::ios::binary);
                bin_data.assign(std::istreambuf_iterator<char>(cf), std::istreambuf_iterator<char>());
            }

            if (bin_data.empty()) {
#ifdef _WIN32
                std::vector<fs::path> nvrtc_dirs;
                if (const char* env_ndir = std::getenv("XFOIL_NVRTC_DIR")) {
                    if (env_ndir[0]) nvrtc_dirs.push_back(fs::path(env_ndir));
                }
                if (!root_dir.empty()) nvrtc_dirs.push_back(root_dir / "toolchains" / "nvrtc" / "nvidia" / "cuda_nvrtc" / "bin");
                if (!mod_dir.empty()) nvrtc_dirs.push_back(mod_dir);
                if (!exe_path.empty()) nvrtc_dirs.push_back(exe_path.parent_path());
                const char* win_names[] = {"nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_112_0.dll"};
                for (const auto& d : nvrtc_dirs) {
                    if (h_nvrtc) break;
                    for (const char* nm : win_names) {
                        fs::path dll = d / nm;
                        if (fs::exists(dll, ec)) {
                            SetDllDirectoryA(d.string().c_str());
                            h_nvrtc = dyn_open(dll.string().c_str());
                            if (h_nvrtc) break;
                        }
                    }
                }
                for (const char* nm : win_names) {
                    if (h_nvrtc) break;
                    h_nvrtc = dyn_open(nm);
                }
                if (!h_nvrtc) { last_error = "nvrtc64_120_0.dll not found"; return false; }
#else
                if (const char* env_nlib = std::getenv("XFOIL_NVRTC_LIB")) {
                    if (env_nlib[0]) h_nvrtc = dyn_open(env_nlib);
                }
                const char* posix_names[] = {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2", "libnvrtc.so"};
                for (const char* nm : posix_names) {
                    if (h_nvrtc) break;
                    h_nvrtc = dyn_open(nm);
                }
                if (!h_nvrtc) {
                    std::vector<fs::path> nvrtc_dirs;
                    if (const char* env_ndir = std::getenv("XFOIL_NVRTC_DIR")) {
                        if (env_ndir[0]) nvrtc_dirs.push_back(fs::path(env_ndir));
                    }
                    if (!mod_dir.empty()) nvrtc_dirs.push_back(mod_dir);
                    nvrtc_dirs.push_back("/usr/local/cuda/lib64");
                    nvrtc_dirs.push_back("/usr/local/cuda-12/lib64");
                    nvrtc_dirs.push_back("/usr/lib/x86_64-linux-gnu");
                    nvrtc_dirs.push_back("/usr/lib64");
                    for (const auto& d : nvrtc_dirs) {
                        if (h_nvrtc) break;
                        for (const char* nm : posix_names) {
                            fs::path so = d / nm;
                            if (fs::exists(so, ec)) {
                                h_nvrtc = dyn_open(so.string().c_str());
                                if (h_nvrtc) break;
                            }
                        }
                    }
                }
                if (!h_nvrtc) { last_error = "libnvrtc.so.12 not found"; return false; }
#endif

                bool nok = true;
                nok &= load_sym(h_nvrtc, "nvrtcCreateProgram", nvrtcCreateProgram);
                nok &= load_sym(h_nvrtc, "nvrtcDestroyProgram", nvrtcDestroyProgram);
                nok &= load_sym(h_nvrtc, "nvrtcCompileProgram", nvrtcCompileProgram);
                nok &= load_sym(h_nvrtc, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize);
                nok &= load_sym(h_nvrtc, "nvrtcGetProgramLog", nvrtcGetProgramLog);
                nok &= load_sym(h_nvrtc, "nvrtcGetCUBINSize", nvrtcGetCUBINSize);
                nok &= load_sym(h_nvrtc, "nvrtcGetCUBIN", nvrtcGetCUBIN);
                nok &= load_sym(h_nvrtc, "nvrtcGetPTXSize", nvrtcGetPTXSize);
                nok &= load_sym(h_nvrtc, "nvrtcGetPTX", nvrtcGetPTX);
                if (!nok) { last_error = "Missing NVRTC symbol"; return false; }

                nvrtcProgram prog = nullptr;
                if (nvrtcCreateProgram(&prog, cu_src.c_str(), "xfoil_cuda_kernels.cuh", 0, nullptr, nullptr) != 0) {
                    last_error = "nvrtcCreateProgram failed"; return false;
                }
                std::vector<const char*> opts_c;
                for (const auto& o : opt_strs) opts_c.push_back(o.c_str());
                nvrtcResult cres = nvrtcCompileProgram(prog, static_cast<int>(opts_c.size()), opts_c.data());
                if (cres != 0) {
                    size_t lsz = 0;
                    nvrtcGetProgramLogSize(prog, &lsz);
                    std::string log(lsz, '\0');
                    nvrtcGetProgramLog(prog, log.data());
                    last_error = "NVRTC compile error:\n" + log;
                    nvrtcDestroyProgram(&prog);
                    return false;
                }
                size_t bsz = 0;
                if (nvrtcGetCUBINSize(prog, &bsz) == 0 && bsz > 0) {
                    bin_data.resize(bsz);
                    nvrtcGetCUBIN(prog, bin_data.data());
                } else {
                    nvrtcGetPTXSize(prog, &bsz);
                    bin_data.resize(bsz);
                    nvrtcGetPTX(prog, bin_data.data());
                }
                nvrtcDestroyProgram(&prog);

                std::ofstream of(cache_path, std::ios::binary);
                if (of) of.write(bin_data.data(), static_cast<std::streamsize>(bin_data.size()));
            }

            CUresult mres = cuModuleLoadDataEx(&mod, bin_data.data(), 0, nullptr, nullptr);
            if (mres != 0) { last_error = "cuModuleLoadDataEx failed: " + std::to_string(mres); return false; }
            kernel_source = "nvrtc:sm_" + std::to_string(cc_major) + std::to_string(cc_minor);
        }

        bool fok = true;
        fok &= (cuModuleGetFunction(&fn_alpha_init,  mod, "k_alpha_init") == 0);
        fok &= (cuModuleGetFunction(&fn_mrchue_cold, mod, "k_mrchue_cold") == 0);
        fok &= (cuModuleGetFunction(&fn_trchek_flt,   mod, "k_trchek_filter") == 0);
        fok &= (cuModuleGetFunction(&fn_mrchdu,       mod, "k_mrchdu") == 0);
        fok &= (cuModuleGetFunction(&fn_decide_reuse, mod, "k_decide_reuse") == 0);
        fok &= (cuModuleGetFunction(&fn_ueset,        mod, "k_ueset") == 0);
        fok &= (cuModuleGetFunction(&fn_blsys,        mod, "k_blsys") == 0);
        fok &= (cuModuleGetFunction(&fn_blsys_tran,   mod, "k_blsys_tran") == 0);
        fok &= (cuModuleGetFunction(&fn_schur_build,  mod, "k_schur_build") == 0);
        fok &= (cuModuleGetFunction(&fn_schur_lu,     mod, "k_schur_lu_smem") == 0);
        fok &= (cuModuleGetFunction(&fn_schur_reuse,  mod, "k_schur_reuse_solve") == 0);
        fok &= (cuModuleGetFunction(&fn_schur_rec,    mod, "k_schur_recover") == 0);
        fok &= (cuModuleGetFunction(&fn_update,       mod, "k_update_and_advance") == 0);
        if (!fok) { last_error = "cuModuleGetFunction failed"; return false; }

        // Safe dynamic shared memory configuration clamped to actual device SMEM opt-in limit!
        int cap_optin = std::max(smem_default, smem_optin);
        int st_blsys = 0, st_lu = 0;
        if (cuFuncGetAttribute) {
            cuFuncGetAttribute(&st_blsys, 1 /*CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES*/, fn_blsys);
            cuFuncGetAttribute(&st_lu,    1 /*CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES*/, fn_schur_lu);
        }
        int req_blsys = std::min(90112, std::max(0, cap_optin - st_blsys - 1024));
        if (req_blsys > smem_default - st_blsys && cuFuncSetAttribute(fn_blsys, 8 /*MAX_DYNAMIC_SHARED_SIZE_BYTES*/, req_blsys) == 0) {
            max_blsys_smem = req_blsys;
        } else {
            max_blsys_smem = std::max(0, smem_default - st_blsys);
        }
        int req_lu = std::min(49152, std::max(0, cap_optin - st_lu - 1024));
        if (req_lu > smem_default - st_lu && cuFuncSetAttribute(fn_schur_lu, 8 /*MAX_DYNAMIC_SHARED_SIZE_BYTES*/, req_lu) == 0) {
            max_lu_smem = req_lu;
        } else {
            max_lu_smem = std::max(0, smem_default - st_lu);
        }
        cuFuncSetAttribute(fn_schur_lu,    9 /*PREFERRED_SHARED_MEMORY_CARVEOUT*/, 100);
        cuFuncSetAttribute(fn_schur_build, 9 /*PREFERRED_SHARED_MEMORY_CARVEOUT*/, 100);

        ready = true;
        return true;
    }

    static CudaRuntime& instance(const std::string& root = "") {
        static CudaRuntime rt;
        if (!rt.ready) rt.init(root);
        return rt;
    }
};

struct GpuBenchStats {
    double cpu_prep_ms = 0.0;
    double h2d_ms      = 0.0;
    double gpu_exec_ms = 0.0;
    double cpu_exec_ms = 0.0;
    double d2h_ms      = 0.0;
    double total_ms    = 0.0;
    int    waves       = 0;
    int    gpu_steps   = 0;
};

// Verify airfoil sizes, viscous mode, and actual device SMEM headroom before launching GPU
inline bool can_run_on_gpu(const CudaRuntime& rt,
                           const std::vector<AirfoilData>& airfoils,
                           const std::vector<PolarJob>& jobs) {
    if (!rt.ready) return false;
    for (const auto& job : jobs) {
        if (!job.cfg.lvisc) return false;
    }
    int max_ntot = 0;
    for (const auto& af : airfoils) {
        int nw = std::min(af.n / 8 + 2, IWX);
        if (af.n > GPU_MAX_N || af.n + nw > GPU_MAX_TOT) return false;
        max_ntot = std::max(max_ntot, af.n + nw);
    }
    if (max_ntot <= 0) return false;
    int vm_ld = std::max(160, (max_ntot + 31) & ~31);
    int p_ld_max = std::max(33, ((max_ntot + 2) & 1) ? (max_ntot + 2) : (max_ntot + 3));
    int blsys_smem = (max_ntot + 2) * 73 * static_cast<int>(sizeof(float));
    int build_smem = 14 * vm_ld * static_cast<int>(sizeof(float));
    int lu_smem    = (32 * p_ld_max + 2 * (max_ntot + 2)) * static_cast<int>(sizeof(float));
    if (blsys_smem > rt.max_blsys_smem) return false;
    if (lu_smem    > rt.max_lu_smem)    return false;
    if (build_smem > rt.smem_default)   return false;
    return true;
}

// Auto-tune CPU thread count, hybrid CPU/GPU split, and active GPU slots for any host machine!
inline void auto_tune_hybrid(const CudaRuntime& rt, int& cpu_threads, double& cpu_fraction, int& max_wave_slots) {
    int hw = cuda_default_threads();
    if (cpu_threads <= 0) {
        cpu_threads = (hw >= 16) ? (hw - 2) : std::max(1, hw - 1);
    }
    if (max_wave_slots <= 0) {
        int est = std::max(1, rt.sm_count) * 96;
        max_wave_slots = std::max(1024, std::min(4096, est));
    }
    if (cpu_fraction <= 0.0 || cpu_fraction >= 1.0) {
        const char* isa = cuda_active_isa();
        double isa_w = (std::strcmp(isa, "AVX-512") == 0) ? 0.88 : ((std::strcmp(isa, "AVX2") == 0) ? 0.78 : 0.35);
        double cpu_score = static_cast<double>(cpu_threads) * isa_w;
        double sm_w = 1.4;
        if (rt.cc_major >= 9) sm_w = 2.5;
        else if (rt.cc_major == 8 && rt.cc_minor >= 9) sm_w = 2.6;
        else if (rt.cc_major == 8) sm_w = 2.0;
        double gpu_score = static_cast<double>(std::max(1, rt.sm_count)) * sm_w;
        double frac = cpu_score / (cpu_score + gpu_score);
        cpu_fraction = std::max(0.05, std::min(0.70, frac));
    }
}

// High-throughput NVIDIA CUDA GPU batched polar solver!
// Uses dynamic atomic work-queue + active-slot compaction + fused 256-thread BLSOLV.
inline std::vector<std::vector<PolarPoint>>
solve_batch_gpu(std::vector<AirfoilData>& airfoils,
                const std::vector<PolarJob>& jobs,
                GpuBenchStats* stats = nullptr,
                int max_wave_slots = 0,
                const std::string& project_root = "") {
    using clk = std::chrono::high_resolution_clock;
    auto ms_of = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t_all0 = clk::now();

    auto& rt = CudaRuntime::instance(project_root);
    const int n_af = static_cast<int>(airfoils.size());
    const int n_jobs = static_cast<int>(jobs.size());
    std::vector<std::vector<PolarPoint>> results(n_jobs);
    if (n_jobs == 0) return results;

    if (!can_run_on_gpu(rt, airfoils, jobs)) {
        auto r = cuda_solve_batch_cpu(airfoils, jobs, 0, true);
        if (stats) {
            stats->total_ms = ms_of(t_all0, clk::now());
            stats->cpu_exec_ms = stats->total_ms;
        }
        return r;
    }
    if (max_wave_slots <= 0) {
        int est = std::max(1, rt.sm_count) * 96;
        max_wave_slots = std::max(1024, std::min(4096, est));
    }
    rt.cuCtxSetCurrent(rt.ctx);

    auto t_prep0 = clk::now();
    // Stage 1: Inviscid LU + DIJ_airfoil once per distinct airfoil (parallel CPU)
    #pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < n_af; ++a) cuda_ensure_inviscid(airfoils[a]);

    // Stage 2: Deduplicate & build WakeCaches once per distinct (airfoil, alpha, waklen)
    struct WakeKey {
        int af_idx, alpha_key, wlen_key;
        bool operator<(const WakeKey& o) const {
            if (af_idx != o.af_idx) return af_idx < o.af_idx;
            if (alpha_key != o.alpha_key) return alpha_key < o.alpha_key;
            return wlen_key < o.wlen_key;
        }
    };
    std::map<WakeKey, int> wake_map;
    std::vector<std::tuple<int, float, float>> wake_specs;
    std::vector<GpuJobMeta> h_jobs(n_jobs);
    std::vector<float> h_alphas;
    std::vector<int>   h_wake_ids;
    int total_pts = 0;

    for (int j = 0; j < n_jobs; ++j) {
        const auto& job = jobs[j];
        GpuJobMeta jm{};
        jm.airfoil_idx  = job.airfoil_idx;
        jm.alpha_offset = total_pts;
        jm.n_alphas     = static_cast<int>(job.alphas_deg.size());
        jm.retyp        = job.cfg.retyp;
        jm.matyp        = job.cfg.matyp;
        jm.idamp        = job.cfg.idamp;
        jm.itmax        = job.cfg.itmax;
        jm.reinf1       = job.cfg.reinf1;
        jm.minf1        = job.cfg.minf1;
        jm.acrit0       = job.cfg.acrit[0];
        jm.acrit1       = job.cfg.acrit[1];
        jm.xstrip0      = job.cfg.xstrip[0];
        jm.xstrip1      = job.cfg.xstrip[1];
        jm.waklen       = job.cfg.waklen;
        jm.vaccel       = job.cfg.vaccel;
        h_jobs[j] = jm;

        int wk = static_cast<int>(std::lround(job.cfg.waklen * 1000.0f));
        for (float adeg : job.alphas_deg) {
            h_alphas.push_back(adeg);
            int ak = static_cast<int>(std::lround(adeg * 10000.0f));
            WakeKey key{job.airfoil_idx, ak, wk};
            auto it = wake_map.find(key);
            if (it == wake_map.end()) {
                int id = static_cast<int>(wake_specs.size());
                wake_map[key] = id;
                wake_specs.emplace_back(job.airfoil_idx, adeg * DTOR_F, job.cfg.waklen);
                h_wake_ids.push_back(id);
            } else {
                h_wake_ids.push_back(it->second);
            }
            ++total_pts;
        }
    }
    if (total_pts == 0) return results;

    const int n_wakes = static_cast<int>(wake_specs.size());
    std::vector<WakeCache> wake_pool(n_wakes);
    #pragma omp parallel for schedule(dynamic)
    for (int w = 0; w < n_wakes; ++w) {
        auto [af_idx, alpha_rad, wlen] = wake_specs[w];
        cuda_build_wake(airfoils[af_idx], alpha_rad, wlen, wake_pool[w]);
    }

    // Pack GpuAirfoil & GpuWake & flat DIJ pool
    std::vector<GpuAirfoil> h_airfoils(n_af);
    int max_ntot = 0;
    for (int a = 0; a < n_af; ++a) {
        const auto& af = airfoils[a];
        auto& g = h_airfoils[a];
        std::memset(&g, 0, sizeof(g));
        g.n = af.n; g.sharp = af.sharp ? 1 : 0;
        for (int i = 1; i <= af.n; ++i) {
            g.x[i] = af.x[i]; g.y[i] = af.y[i]; g.xp[i] = af.xp[i]; g.yp[i] = af.yp[i];
            g.s[i] = af.s[i]; g.nx[i] = af.nx[i]; g.ny[i] = af.ny[i]; g.apanel[i] = af.apanel[i];
        }
        for (int i = 1; i <= af.n + 1; ++i) { g.gamu0[i] = af.gamu[i][0]; g.gamu1[i] = af.gamu[i][1]; }
        g.sle = af.sle; g.xle = af.xle; g.yle = af.yle; g.xte = af.xte; g.yte = af.yte;
        g.chord = af.chord; g.dste = af.dste; g.ante = af.ante; g.aste = af.aste;
        g.xcmref = af.xcmref; g.ycmref = af.ycmref;
    }

    std::vector<GpuWake> h_wakes(n_wakes);
    long long dij_total = 0;
    for (int w = 0; w < n_wakes; ++w) {
        const auto& wc = wake_pool[w];
        max_ntot = std::max(max_ntot, wc.ntot);
        dij_total += static_cast<long long>(wc.ntot) * wc.ld_tot;
    }
    std::vector<float> h_dij_pool(static_cast<size_t>(dij_total));
    long long cur_off = 0;
    for (int w = 0; w < n_wakes; ++w) {
        const auto& wc = wake_pool[w];
        auto& gw = h_wakes[w];
        std::memset(&gw, 0, sizeof(gw));
        gw.n = wc.n; gw.nw = wc.nw; gw.ntot = wc.ntot; gw.ld = wc.ld_tot;
        gw.alpha_rad = wc.alpha_rad;
        for (int iw = 1; iw <= wc.nw; ++iw) {
            gw.wx[iw] = wc.wx[iw]; gw.wy[iw] = wc.wy[iw]; gw.ws[iw] = wc.ws[iw];
            gw.wnx[iw] = wc.wnx[iw]; gw.wny[iw] = wc.wny[iw]; gw.wapanel[iw] = wc.wapanel[iw];
            gw.qinvu_w0[iw] = wc.qinvu_wake[iw][0]; gw.qinvu_w1[iw] = wc.qinvu_wake[iw][1];
        }
        gw.dij_offset = cur_off;
        size_t cnt = static_cast<size_t>(wc.ntot) * wc.ld_tot;
        std::memcpy(h_dij_pool.data() + cur_off, wc.dij.data(), cnt * sizeof(float));
        cur_off += static_cast<long long>(cnt);
    }
    auto t_prep1 = clk::now();

    // Compact 182x182 Schur matrix S layout (3x less VRAM than VM!) & dynamic queue slot sizing
    int vm_ld = std::max(160, (max_ntot + 31) & ~31);
    int vm_max_nsys = max_ntot + 2;
    long long vm_slot_stride = static_cast<long long>(vm_max_nsys) * vm_ld;
    int wave_slots = std::min(n_jobs, max_wave_slots);

    // Seed initial active slots from first non-empty jobs
    std::vector<GpuPolarState> h_states_init;
    std::vector<int> h_active_init;
    h_states_init.reserve(wave_slots);
    h_active_init.reserve(wave_slots);
    int next_job_host = 0;
    while (next_job_host < n_jobs && static_cast<int>(h_states_init.size()) < wave_slots) {
        if (h_jobs[next_job_host].n_alphas > 0) {
            GpuPolarState st;
            std::memset(&st, 0, sizeof(st));
            st.job_idx   = next_job_host;
            st.alpha_idx = 0;
            st.active    = 1;
            st.need_init = 1;
            st.xoctr[0]  = 1.0f; st.xoctr[1] = 1.0f;
            st.awake = -999.0f; st.avisc = -999.0f; st.mvisc = -999.0f;
            int slot_id = static_cast<int>(h_states_init.size());
            h_states_init.push_back(st);
            h_active_init.push_back(slot_id);
        }
        ++next_job_host;
    }
    int n_active = static_cast<int>(h_active_init.size());
    if (n_active == 0) return results;

    // Allocate GPU buffers
    auto t_h2d0 = clk::now();
    CUdeviceptr d_airfoils = 0, d_wakes = 0, d_dij = 0, d_jobs = 0;
    CUdeviceptr d_alphas = 0, d_wake_ids = 0, d_out = 0, d_states = 0, d_vm = 0;
    CUdeviceptr d_act_a = 0, d_act_b = 0, d_act_new = 0, d_cold_slots = 0, d_mrch_slots = 0, d_full_slots = 0, d_reuse_slots = 0;
    CUdeviceptr d_next_job = 0, d_counts = 0;

    rt.cuMemAlloc_v2(&d_airfoils,    h_airfoils.size() * sizeof(GpuAirfoil));
    rt.cuMemAlloc_v2(&d_wakes,       h_wakes.size()    * sizeof(GpuWake));
    rt.cuMemAlloc_v2(&d_dij,         h_dij_pool.size() * sizeof(float));
    rt.cuMemAlloc_v2(&d_jobs,        h_jobs.size()     * sizeof(GpuJobMeta));
    rt.cuMemAlloc_v2(&d_alphas,      h_alphas.size()   * sizeof(float));
    rt.cuMemAlloc_v2(&d_wake_ids,    h_wake_ids.size() * sizeof(int));
    rt.cuMemAlloc_v2(&d_out,         static_cast<size_t>(total_pts) * sizeof(GpuPolarPoint));
    rt.cuMemAlloc_v2(&d_states,      static_cast<size_t>(n_active) * sizeof(GpuPolarState));
    rt.cuMemAlloc_v2(&d_vm,          static_cast<size_t>(n_active) * static_cast<size_t>(vm_slot_stride) * sizeof(float));
    rt.cuMemAlloc_v2(&d_act_a,       static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_act_b,       static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_act_new,     static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_cold_slots,  static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_mrch_slots,  static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_full_slots,  static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_reuse_slots, static_cast<size_t>(n_active) * sizeof(int));
    rt.cuMemAlloc_v2(&d_next_job,    sizeof(int));
    rt.cuMemAlloc_v2(&d_counts,      8 * sizeof(int));

    rt.cuMemcpyHtoDAsync_v2(d_airfoils, h_airfoils.data(),    h_airfoils.size() * sizeof(GpuAirfoil), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_wakes,    h_wakes.data(),       h_wakes.size()    * sizeof(GpuWake), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_dij,      h_dij_pool.data(),    h_dij_pool.size() * sizeof(float), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_jobs,     h_jobs.data(),        h_jobs.size()     * sizeof(GpuJobMeta), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_alphas,   h_alphas.data(),      h_alphas.size()   * sizeof(float), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_wake_ids, h_wake_ids.data(),    h_wake_ids.size() * sizeof(int), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_states,   h_states_init.data(), static_cast<size_t>(n_active) * sizeof(GpuPolarState), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_act_a,    h_active_init.data(), static_cast<size_t>(n_active) * sizeof(int), rt.stream);
    rt.cuMemcpyHtoDAsync_v2(d_next_job, &next_job_host,       sizeof(int), rt.stream);
    rt.cuStreamSynchronize(rt.stream);
    auto t_h2d1 = clk::now();

    // Execute entire batch in ONE continuous dynamic work-queue wave!
    auto t_exec0 = clk::now();
    unsigned int blsys_smem = static_cast<unsigned int>((max_ntot + 2) * 73 * sizeof(float));
    unsigned int build_smem = static_cast<unsigned int>(14 * vm_ld * sizeof(float));
    int p_ld_max = std::max(33, ((max_ntot + 2) & 1) ? (max_ntot + 2) : (max_ntot + 3));
    unsigned int lu_smem    = static_cast<unsigned int>((32 * p_ld_max + 2 * (max_ntot + 2)) * sizeof(float));
    unsigned int rec_smem   = static_cast<unsigned int>(14 * vm_ld * sizeof(float));
    int total_jobs_arg = n_jobs;
    int total_steps = 0;
    const int safety_max = 100000;

    CUdeviceptr d_act_cur = d_act_a;
    CUdeviceptr d_act_nxt = d_act_b;
    CUdeviceptr d_n_cold  = d_counts + 2 * sizeof(int);
    CUdeviceptr d_lu_cnts = d_counts + 3 * sizeof(int); // [0]=n_full, [1]=n_reuse
    CUdeviceptr d_n_full  = d_counts + 3 * sizeof(int);
    CUdeviceptr d_n_reuse = d_counts + 4 * sizeof(int);
    CUdeviceptr d_n_mrch  = d_counts + 5 * sizeof(int);
    int h_counts[2] = {0, 0};

    while (n_active > 0 && total_steps < safety_max) {
        rt.cuMemsetD32Async(d_counts, 0, 6, rt.stream);

        unsigned int g1t   = static_cast<unsigned int>((n_active + 31) / 32);
        unsigned int g2t32 = static_cast<unsigned int>((2 * n_active + 31) / 32);
        unsigned int g2t   = static_cast<unsigned int>((2 * n_active + 63) / 64);
        unsigned int g4w   = static_cast<unsigned int>((n_active + 3) / 4);
        unsigned int gbl   = static_cast<unsigned int>(n_active);

        void* a_ainit[] = { &d_act_cur, &n_active, &d_airfoils, &d_wakes, &d_jobs, &d_alphas, &d_wake_ids, &d_states, &d_cold_slots, &d_n_cold };
        void* a_mcold[] = { &d_cold_slots, &d_n_cold, &d_airfoils, &d_jobs, &d_states };
        void* a_trf[]   = { &d_act_cur, &n_active, &d_airfoils, &d_jobs, &d_states, &d_mrch_slots, &d_n_mrch };
        void* a_mrch[]  = { &d_mrch_slots, &d_n_mrch, &d_airfoils, &d_jobs, &d_states };
        void* a_dec[]   = { &d_act_cur, &n_active, &d_states, &d_full_slots, &d_reuse_slots, &d_lu_cnts };
        void* a_ues[]   = { &d_act_cur, &n_active, &d_wakes, &d_dij, &d_states };
        void* a_blsy[]  = { &d_act_cur, &n_active, &d_airfoils, &d_jobs, &d_states };
        void* a_sbld[]  = { &d_full_slots, &d_n_full, &vm_ld, &vm_slot_stride, &d_wakes, &d_dij, &d_states, &d_vm };
        void* a_slu[]   = { &d_full_slots, &d_n_full, &vm_ld, &vm_slot_stride, &d_states, &d_vm };
        void* a_sreus[] = { &d_reuse_slots, &d_n_reuse, &vm_ld, &vm_slot_stride, &d_states, &d_vm };
        void* a_srec[]  = { &d_act_cur, &n_active, &vm_ld, &d_wakes, &d_dij, &d_states };
        void* a_upd[]   = { &d_act_cur, &n_active, &total_jobs_arg, &d_airfoils, &d_wakes, &d_jobs, &d_states, &d_out,
                            &d_next_job, &d_act_nxt, &d_act_new, &d_counts };

        CUresult e1 = rt.cuLaunchKernel(rt.fn_alpha_init,   g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_ainit, nullptr);
        CUresult e2 = rt.cuLaunchKernel(rt.fn_mrchue_cold,  g2t32, 1, 1,  32, 1, 1, 0,          rt.stream, a_mcold, nullptr);
        CUresult e2b= rt.cuLaunchKernel(rt.fn_trchek_flt,   g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_trf,   nullptr);
        CUresult e3 = rt.cuLaunchKernel(rt.fn_mrchdu,       g2t32, 1, 1,  32, 1, 1, 0,          rt.stream, a_mrch,  nullptr);
        CUresult e3b= rt.cuLaunchKernel(rt.fn_decide_reuse, g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_dec,   nullptr);
        CUresult e4 = rt.cuLaunchKernel(rt.fn_ueset,        g4w,   1, 1, 128, 1, 1, 0,          rt.stream, a_ues,   nullptr);
        CUresult e5 = rt.cuLaunchKernel(rt.fn_blsys,        gbl,   1, 1, 256, 1, 1, blsys_smem, rt.stream, a_blsy,  nullptr);
        CUresult e5b= rt.cuLaunchKernel(rt.fn_blsys_tran,   g2t,   1, 1,  64, 1, 1, 0,          rt.stream, a_blsy,  nullptr);
        CUresult e6 = rt.cuLaunchKernel(rt.fn_schur_build,  gbl,   1, 1, 256, 1, 1, build_smem, rt.stream, a_sbld,  nullptr);
        CUresult e7 = rt.cuLaunchKernel(rt.fn_schur_lu,     gbl,   1, 1, 160, 1, 1, lu_smem,    rt.stream, a_slu,   nullptr);
        CUresult e7b= rt.cuLaunchKernel(rt.fn_schur_reuse,  gbl,   1, 1, 160, 1, 1, 0,          rt.stream, a_sreus, nullptr);
        CUresult e8 = rt.cuLaunchKernel(rt.fn_schur_rec,    gbl,   1, 1, 256, 1, 1, rec_smem,   rt.stream, a_srec,  nullptr);
        CUresult e9 = rt.cuLaunchKernel(rt.fn_update,       gbl,   1, 1,  64, 1, 1, 0,          rt.stream, a_upd,   nullptr);
        if (e1 || e2 || e2b || e3 || e3b || e4 || e5 || e5b || e6 || e7 || e7b || e8 || e9) {
            std::fprintf(stderr, "CUDA launch error step=%d codes=(%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d)\n",
                         total_steps, e1, e2, e2b, e3, e3b, e4, e5, e5b, e6, e7, e7b, e8, e9);
            break;
        }
        rt.cuMemcpyDtoHAsync_v2(h_counts, d_counts, 2 * sizeof(int), rt.stream);
        CUresult es = rt.cuStreamSynchronize(rt.stream);
        if (es != 0) {
            std::fprintf(stderr, "CUDA sync error at step %d: code=%d\n", total_steps, es);
            break;
        }
        if (h_counts[1] > 0) {
            rt.cuMemcpyDtoDAsync_v2(d_act_nxt + static_cast<size_t>(h_counts[0]) * sizeof(int),
                                    d_act_new, static_cast<size_t>(h_counts[1]) * sizeof(int), rt.stream);
        }
        n_active = h_counts[0] + h_counts[1];
        std::swap(d_act_cur, d_act_nxt);
        ++total_steps;
    }
    auto t_exec1 = clk::now();

    auto t_d2h0 = clk::now();
    std::vector<GpuPolarPoint> h_out(total_pts);
    rt.cuMemcpyDtoHAsync_v2(h_out.data(), d_out, static_cast<size_t>(total_pts) * sizeof(GpuPolarPoint), rt.stream);
    rt.cuStreamSynchronize(rt.stream);
    auto t_d2h1 = clk::now();

    rt.cuMemFree_v2(d_airfoils); rt.cuMemFree_v2(d_wakes); rt.cuMemFree_v2(d_dij);
    rt.cuMemFree_v2(d_jobs); rt.cuMemFree_v2(d_alphas); rt.cuMemFree_v2(d_wake_ids);
    rt.cuMemFree_v2(d_out); rt.cuMemFree_v2(d_states); rt.cuMemFree_v2(d_vm);
    rt.cuMemFree_v2(d_act_a); rt.cuMemFree_v2(d_act_b); rt.cuMemFree_v2(d_act_new);
    rt.cuMemFree_v2(d_cold_slots); rt.cuMemFree_v2(d_mrch_slots); rt.cuMemFree_v2(d_full_slots); rt.cuMemFree_v2(d_reuse_slots);
    rt.cuMemFree_v2(d_next_job); rt.cuMemFree_v2(d_counts);

    for (int j = 0; j < n_jobs; ++j) {
        int off = h_jobs[j].alpha_offset;
        int na  = h_jobs[j].n_alphas;
        results[j].resize(na);
        for (int k = 0; k < na; ++k) {
            const auto& gp = h_out[off + k];
            PolarPoint pp;
            pp.alpha_deg = gp.alpha_deg;
            pp.cl        = gp.cl;
            pp.cd        = gp.cd;
            pp.cdp       = gp.cdp;
            pp.cdf       = gp.cdf;
            pp.cm        = gp.cm;
            pp.top_xtr   = gp.top_xtr;
            pp.bot_xtr   = gp.bot_xtr;
            pp.rmsbl     = gp.rmsbl;
            pp.iters     = gp.iters;
            pp.converged = (gp.converged != 0);
            results[j][k] = pp;
        }
    }

    auto t_all1 = clk::now();
    if (stats) {
        stats->cpu_prep_ms = ms_of(t_prep0, t_prep1);
        stats->h2d_ms      = ms_of(t_h2d0, t_h2d1);
        stats->gpu_exec_ms = ms_of(t_exec0, t_exec1);
        stats->d2h_ms      = ms_of(t_d2h0, t_d2h1);
        stats->total_ms    = ms_of(t_all0, t_all1);
        stats->waves       = 1;
        stats->gpu_steps   = total_steps;
    }
    return results;
}

// Heterogeneous Hybrid GPU + Multi-Core CPU Batched Polar Solver!
// Shares inviscid LU + WakeCaches once across both devices, then executes NVIDIA GPU
// and dispatched AVX-512/AVX2 OpenMP threads concurrently with auto-tuned split!
inline std::vector<std::vector<PolarPoint>>
solve_batch_hybrid(std::vector<AirfoilData>& airfoils,
                   const std::vector<PolarJob>& jobs,
                   GpuBenchStats* stats = nullptr,
                   int max_wave_slots = 0,
                   double cpu_fraction = 0.0,
                   int cpu_threads = 0,
                   const std::string& project_root = "") {
    using clk = std::chrono::high_resolution_clock;
    auto ms_of = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t_all0 = clk::now();

    auto& rt = CudaRuntime::instance(project_root);
    const int n_af = static_cast<int>(airfoils.size());
    const int n_jobs = static_cast<int>(jobs.size());
    std::vector<std::vector<PolarPoint>> results(n_jobs);
    if (n_jobs == 0) return results;

    if (!can_run_on_gpu(rt, airfoils, jobs)) {
        auto r = cuda_solve_batch_cpu(airfoils, jobs, cpu_threads, true);
        if (stats) {
            stats->total_ms = ms_of(t_all0, clk::now());
            stats->cpu_exec_ms = stats->total_ms;
        }
        return r;
    }

    auto_tune_hybrid(rt, cpu_threads, cpu_fraction, max_wave_slots);

    // Tiny batches (<32 polars): multi-core CPU avoids GPU H2D/dispatch latency
    if (n_jobs < 32) {
        auto r = cuda_solve_batch_cpu(airfoils, jobs, 0, true);
        if (stats) {
            stats->total_ms = ms_of(t_all0, clk::now());
            stats->cpu_exec_ms = stats->total_ms;
        }
        return r;
    }
    // Medium batches (<256 polars): GPU alone avoids split overhead
    int n_cpu = static_cast<int>(std::lround(n_jobs * cpu_fraction));
    if (n_jobs < 256 || n_cpu <= 0) {
        return solve_batch_gpu(airfoils, jobs, stats, max_wave_slots, project_root);
    }
    if (n_cpu >= n_jobs) {
        auto r = cuda_solve_batch_cpu(airfoils, jobs, cpu_threads, true);
        if (stats) {
            stats->total_ms = ms_of(t_all0, clk::now());
            stats->cpu_exec_ms = stats->total_ms;
        }
        return r;
    }

    auto t_prep0 = clk::now();
    // 1. Shared inviscid LU + deduplicated WakeCaches on all CPU threads once
    #pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < n_af; ++a) cuda_ensure_inviscid(airfoils[a]);

    struct WakeKey {
        int af_idx, alpha_key, wlen_key;
        bool operator<(const WakeKey& o) const {
            if (af_idx != o.af_idx) return af_idx < o.af_idx;
            if (alpha_key != o.alpha_key) return alpha_key < o.alpha_key;
            return wlen_key < o.wlen_key;
        }
    };
    std::map<WakeKey, int> wake_map;
    std::vector<std::tuple<int, float, float>> wake_specs;
    std::vector<std::vector<int>> job_wake_ids(n_jobs);
    for (int j = 0; j < n_jobs; ++j) {
        const auto& job = jobs[j];
        job_wake_ids[j].resize(job.alphas_deg.size(), -1);
        int wk = static_cast<int>(std::lround(job.cfg.waklen * 1000.0f));
        for (size_t k = 0; k < job.alphas_deg.size(); ++k) {
            int ak = static_cast<int>(std::lround(job.alphas_deg[k] * 10000.0f));
            WakeKey key{job.airfoil_idx, ak, wk};
            auto it = wake_map.find(key);
            if (it == wake_map.end()) {
                int id = static_cast<int>(wake_specs.size());
                wake_map[key] = id;
                wake_specs.emplace_back(job.airfoil_idx, job.alphas_deg[k] * DTOR_F, job.cfg.waklen);
                job_wake_ids[j][k] = id;
            } else {
                job_wake_ids[j][k] = it->second;
            }
        }
    }
    const int n_wakes = static_cast<int>(wake_specs.size());
    std::vector<WakeCache> wake_pool(n_wakes);
    #pragma omp parallel for schedule(dynamic)
    for (int w = 0; w < n_wakes; ++w) {
        auto [af_idx, alpha_rad, wlen] = wake_specs[w];
        cuda_build_wake(airfoils[af_idx], alpha_rad, wlen, wake_pool[w]);
    }

    // Interleaved split so both GPU and CPU get an identical mix of Reynolds/Mach/airfoil hardness!
    std::vector<int> gpu_orig_idx, cpu_orig_idx;
    gpu_orig_idx.reserve(n_jobs - n_cpu);
    cpu_orig_idx.reserve(n_cpu);
    double acc = 0.0;
    for (int j = 0; j < n_jobs; ++j) {
        acc += cpu_fraction;
        if (acc >= 1.0 && static_cast<int>(cpu_orig_idx.size()) < n_cpu) {
            cpu_orig_idx.push_back(j);
            acc -= 1.0;
        } else {
            gpu_orig_idx.push_back(j);
        }
    }

    // Pack GPU host buffers (read-only airfoils + wake_pool)
    std::vector<GpuAirfoil> h_airfoils(n_af);
    int max_ntot = 0;
    for (int a = 0; a < n_af; ++a) {
        const auto& af = airfoils[a];
        auto& g = h_airfoils[a];
        std::memset(&g, 0, sizeof(g));
        g.n = af.n; g.sharp = af.sharp ? 1 : 0;
        for (int i = 1; i <= af.n; ++i) {
            g.x[i] = af.x[i]; g.y[i] = af.y[i]; g.xp[i] = af.xp[i]; g.yp[i] = af.yp[i];
            g.s[i] = af.s[i]; g.nx[i] = af.nx[i]; g.ny[i] = af.ny[i]; g.apanel[i] = af.apanel[i];
        }
        for (int i = 1; i <= af.n + 1; ++i) { g.gamu0[i] = af.gamu[i][0]; g.gamu1[i] = af.gamu[i][1]; }
        g.sle = af.sle; g.xle = af.xle; g.yle = af.yle; g.xte = af.xte; g.yte = af.yte;
        g.chord = af.chord; g.dste = af.dste; g.ante = af.ante; g.aste = af.aste;
        g.xcmref = af.xcmref; g.ycmref = af.ycmref;
    }
    std::vector<GpuWake> h_wakes(n_wakes);
    long long dij_total = 0;
    for (int w = 0; w < n_wakes; ++w) {
        max_ntot = std::max(max_ntot, wake_pool[w].ntot);
        dij_total += static_cast<long long>(wake_pool[w].ntot) * wake_pool[w].ld_tot;
    }
    std::vector<float> h_dij_pool(static_cast<size_t>(dij_total));
    long long cur_off = 0;
    for (int w = 0; w < n_wakes; ++w) {
        const auto& wc = wake_pool[w];
        auto& gw = h_wakes[w];
        std::memset(&gw, 0, sizeof(gw));
        gw.n = wc.n; gw.nw = wc.nw; gw.ntot = wc.ntot; gw.ld = wc.ld_tot; gw.alpha_rad = wc.alpha_rad;
        for (int iw = 1; iw <= wc.nw; ++iw) {
            gw.wx[iw] = wc.wx[iw]; gw.wy[iw] = wc.wy[iw]; gw.ws[iw] = wc.ws[iw];
            gw.wnx[iw] = wc.wnx[iw]; gw.wny[iw] = wc.wny[iw]; gw.wapanel[iw] = wc.wapanel[iw];
            gw.qinvu_w0[iw] = wc.qinvu_wake[iw][0]; gw.qinvu_w1[iw] = wc.qinvu_wake[iw][1];
        }
        gw.dij_offset = cur_off;
        size_t cnt = static_cast<size_t>(wc.ntot) * wc.ld_tot;
        std::memcpy(h_dij_pool.data() + cur_off, wc.dij.data(), cnt * sizeof(float));
        cur_off += static_cast<long long>(cnt);
    }

    const int n_gpu = static_cast<int>(gpu_orig_idx.size());
    std::vector<GpuJobMeta> h_jobs(n_gpu);
    std::vector<float> h_alphas;
    std::vector<int>   h_wake_ids;
    int gpu_total_pts = 0;
    for (int gj = 0; gj < n_gpu; ++gj) {
        int oj = gpu_orig_idx[gj];
        const auto& job = jobs[oj];
        GpuJobMeta jm{};
        jm.airfoil_idx  = job.airfoil_idx;
        jm.alpha_offset = gpu_total_pts;
        jm.n_alphas     = static_cast<int>(job.alphas_deg.size());
        jm.retyp = job.cfg.retyp; jm.matyp = job.cfg.matyp; jm.idamp = job.cfg.idamp; jm.itmax = job.cfg.itmax;
        jm.reinf1 = job.cfg.reinf1; jm.minf1 = job.cfg.minf1;
        jm.acrit0 = job.cfg.acrit[0]; jm.acrit1 = job.cfg.acrit[1];
        jm.xstrip0 = job.cfg.xstrip[0]; jm.xstrip1 = job.cfg.xstrip[1];
        jm.waklen = job.cfg.waklen; jm.vaccel = job.cfg.vaccel;
        h_jobs[gj] = jm;
        for (size_t k = 0; k < job.alphas_deg.size(); ++k) {
            h_alphas.push_back(job.alphas_deg[k]);
            h_wake_ids.push_back(job_wake_ids[oj][k]);
            ++gpu_total_pts;
        }
    }
    auto t_prep1 = clk::now();

    // 2. Run GPU wave in dedicated thread concurrently with Xeon AVX-512 OpenMP workers!
    double h2d_ms = 0.0, gpu_ms = 0.0, d2h_ms = 0.0;
    int total_steps = 0;
    std::vector<GpuPolarPoint> h_out(gpu_total_pts);

    std::thread gpu_thr([&]() {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        rt.cuCtxSetCurrent(rt.ctx);
        int vm_ld = std::max(160, (max_ntot + 31) & ~31);
        int vm_max_nsys = max_ntot + 2;
        long long vm_slot_stride = static_cast<long long>(vm_max_nsys) * vm_ld;
        int wave_slots = std::min(n_gpu, max_wave_slots);

        std::vector<GpuPolarState> h_states_init;
        std::vector<int> h_active_init;
        h_states_init.reserve(wave_slots); h_active_init.reserve(wave_slots);
        int next_job_host = 0;
        while (next_job_host < n_gpu && static_cast<int>(h_states_init.size()) < wave_slots) {
            if (h_jobs[next_job_host].n_alphas > 0) {
                GpuPolarState st; std::memset(&st, 0, sizeof(st));
                st.job_idx = next_job_host; st.alpha_idx = 0; st.active = 1; st.need_init = 1;
                st.xoctr[0] = 1.0f; st.xoctr[1] = 1.0f;
                st.awake = -999.0f; st.avisc = -999.0f; st.mvisc = -999.0f;
                int slot_id = static_cast<int>(h_states_init.size());
                h_states_init.push_back(st); h_active_init.push_back(slot_id);
            }
            ++next_job_host;
        }
        int n_active = static_cast<int>(h_active_init.size());
        if (n_active == 0) return;

        auto th0 = clk::now();
        CUdeviceptr d_airfoils = 0, d_wakes = 0, d_dij = 0, d_jobs = 0;
        CUdeviceptr d_alphas = 0, d_wake_ids = 0, d_out = 0, d_states = 0, d_vm = 0;
        CUdeviceptr d_act_a = 0, d_act_b = 0, d_act_new = 0, d_cold_slots = 0, d_mrch_slots = 0, d_full_slots = 0, d_reuse_slots = 0;
        CUdeviceptr d_next_job = 0, d_counts = 0;
        rt.cuMemAlloc_v2(&d_airfoils,    h_airfoils.size() * sizeof(GpuAirfoil));
        rt.cuMemAlloc_v2(&d_wakes,       h_wakes.size()    * sizeof(GpuWake));
        rt.cuMemAlloc_v2(&d_dij,         h_dij_pool.size() * sizeof(float));
        rt.cuMemAlloc_v2(&d_jobs,        h_jobs.size()     * sizeof(GpuJobMeta));
        rt.cuMemAlloc_v2(&d_alphas,      h_alphas.size()   * sizeof(float));
        rt.cuMemAlloc_v2(&d_wake_ids,    h_wake_ids.size() * sizeof(int));
        rt.cuMemAlloc_v2(&d_out,         static_cast<size_t>(gpu_total_pts) * sizeof(GpuPolarPoint));
        rt.cuMemAlloc_v2(&d_states,      static_cast<size_t>(n_active) * sizeof(GpuPolarState));
        rt.cuMemAlloc_v2(&d_vm,          static_cast<size_t>(n_active) * static_cast<size_t>(vm_slot_stride) * sizeof(float));
        rt.cuMemAlloc_v2(&d_act_a,       static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_act_b,       static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_act_new,     static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_cold_slots,  static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_mrch_slots,  static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_full_slots,  static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_reuse_slots, static_cast<size_t>(n_active) * sizeof(int));
        rt.cuMemAlloc_v2(&d_next_job,    sizeof(int));
        rt.cuMemAlloc_v2(&d_counts,      8 * sizeof(int));

        rt.cuMemcpyHtoDAsync_v2(d_airfoils, h_airfoils.data(),    h_airfoils.size() * sizeof(GpuAirfoil), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_wakes,    h_wakes.data(),       h_wakes.size()    * sizeof(GpuWake), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_dij,      h_dij_pool.data(),    h_dij_pool.size() * sizeof(float), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_jobs,     h_jobs.data(),        h_jobs.size()     * sizeof(GpuJobMeta), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_alphas,   h_alphas.data(),      h_alphas.size()   * sizeof(float), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_wake_ids, h_wake_ids.data(),    h_wake_ids.size() * sizeof(int), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_states,   h_states_init.data(), static_cast<size_t>(n_active) * sizeof(GpuPolarState), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_act_a,    h_active_init.data(), static_cast<size_t>(n_active) * sizeof(int), rt.stream);
        rt.cuMemcpyHtoDAsync_v2(d_next_job, &next_job_host,       sizeof(int), rt.stream);
        rt.cuStreamSynchronize(rt.stream);
        auto th1 = clk::now();
        h2d_ms = ms_of(th0, th1);

        auto te0 = clk::now();
        unsigned int blsys_smem = static_cast<unsigned int>((max_ntot + 2) * 73 * sizeof(float));
        unsigned int build_smem = static_cast<unsigned int>(14 * vm_ld * sizeof(float));
        int p_ld_max = std::max(33, ((max_ntot + 2) & 1) ? (max_ntot + 2) : (max_ntot + 3));
        unsigned int lu_smem    = static_cast<unsigned int>((32 * p_ld_max + 2 * (max_ntot + 2)) * sizeof(float));
        unsigned int rec_smem   = static_cast<unsigned int>(14 * vm_ld * sizeof(float));
        int total_jobs_arg = n_gpu;
        CUdeviceptr d_act_cur = d_act_a, d_act_nxt = d_act_b;
        CUdeviceptr d_n_cold  = d_counts + 2 * sizeof(int);
        CUdeviceptr d_lu_cnts = d_counts + 3 * sizeof(int);
        CUdeviceptr d_n_full  = d_counts + 3 * sizeof(int);
        CUdeviceptr d_n_reuse = d_counts + 4 * sizeof(int);
        CUdeviceptr d_n_mrch  = d_counts + 5 * sizeof(int);
        int h_counts[2] = {0, 0};
        while (n_active > 0 && total_steps < 100000) {
            rt.cuMemsetD32Async(d_counts, 0, 6, rt.stream);
            unsigned int g1t   = static_cast<unsigned int>((n_active + 31) / 32);
            unsigned int g2t32 = static_cast<unsigned int>((2 * n_active + 31) / 32);
            unsigned int g2t   = static_cast<unsigned int>((2 * n_active + 63) / 64);
            unsigned int g4w   = static_cast<unsigned int>((n_active + 3) / 4);
            unsigned int gbl   = static_cast<unsigned int>(n_active);
            void* a_ainit[] = { &d_act_cur, &n_active, &d_airfoils, &d_wakes, &d_jobs, &d_alphas, &d_wake_ids, &d_states, &d_cold_slots, &d_n_cold };
            void* a_mcold[] = { &d_cold_slots, &d_n_cold, &d_airfoils, &d_jobs, &d_states };
            void* a_trf[]   = { &d_act_cur, &n_active, &d_airfoils, &d_jobs, &d_states, &d_mrch_slots, &d_n_mrch };
            void* a_mrch[]  = { &d_mrch_slots, &d_n_mrch, &d_airfoils, &d_jobs, &d_states };
            void* a_dec[]   = { &d_act_cur, &n_active, &d_states, &d_full_slots, &d_reuse_slots, &d_lu_cnts };
            void* a_ues[]   = { &d_act_cur, &n_active, &d_wakes, &d_dij, &d_states };
            void* a_blsy[]  = { &d_act_cur, &n_active, &d_airfoils, &d_jobs, &d_states };
            void* a_sbld[]  = { &d_full_slots, &d_n_full, &vm_ld, &vm_slot_stride, &d_wakes, &d_dij, &d_states, &d_vm };
            void* a_slu[]   = { &d_full_slots, &d_n_full, &vm_ld, &vm_slot_stride, &d_states, &d_vm };
            void* a_sreus[] = { &d_reuse_slots, &d_n_reuse, &vm_ld, &vm_slot_stride, &d_states, &d_vm };
            void* a_srec[]  = { &d_act_cur, &n_active, &vm_ld, &d_wakes, &d_dij, &d_states };
            void* a_upd[]   = { &d_act_cur, &n_active, &total_jobs_arg, &d_airfoils, &d_wakes, &d_jobs, &d_states, &d_out,
                                &d_next_job, &d_act_nxt, &d_act_new, &d_counts };
            CUresult e1 = rt.cuLaunchKernel(rt.fn_alpha_init,   g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_ainit, nullptr);
            CUresult e2 = rt.cuLaunchKernel(rt.fn_mrchue_cold,  g2t32, 1, 1,  32, 1, 1, 0,          rt.stream, a_mcold, nullptr);
            CUresult e2b= rt.cuLaunchKernel(rt.fn_trchek_flt,   g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_trf,   nullptr);
            CUresult e3 = rt.cuLaunchKernel(rt.fn_mrchdu,       g2t32, 1, 1,  32, 1, 1, 0,          rt.stream, a_mrch,  nullptr);
            CUresult e3b= rt.cuLaunchKernel(rt.fn_decide_reuse, g1t,   1, 1,  32, 1, 1, 0,          rt.stream, a_dec,   nullptr);
            CUresult e4 = rt.cuLaunchKernel(rt.fn_ueset,        g4w,   1, 1, 128, 1, 1, 0,          rt.stream, a_ues,   nullptr);
            CUresult e5 = rt.cuLaunchKernel(rt.fn_blsys,        gbl,   1, 1, 256, 1, 1, blsys_smem, rt.stream, a_blsy,  nullptr);
            CUresult e5b= rt.cuLaunchKernel(rt.fn_blsys_tran,   g2t,   1, 1,  64, 1, 1, 0,          rt.stream, a_blsy,  nullptr);
            CUresult e6 = rt.cuLaunchKernel(rt.fn_schur_build,  gbl,   1, 1, 256, 1, 1, build_smem, rt.stream, a_sbld,  nullptr);
            CUresult e7 = rt.cuLaunchKernel(rt.fn_schur_lu,     gbl,   1, 1, 160, 1, 1, lu_smem,    rt.stream, a_slu,   nullptr);
            CUresult e7b= rt.cuLaunchKernel(rt.fn_schur_reuse,  gbl,   1, 1, 160, 1, 1, 0,          rt.stream, a_sreus, nullptr);
            CUresult e8 = rt.cuLaunchKernel(rt.fn_schur_rec,    gbl,   1, 1, 256, 1, 1, rec_smem,   rt.stream, a_srec,  nullptr);
            CUresult e9 = rt.cuLaunchKernel(rt.fn_update,       gbl,   1, 1,  64, 1, 1, 0,          rt.stream, a_upd,   nullptr);
            if (e1 || e2 || e2b || e3 || e3b || e4 || e5 || e5b || e6 || e7 || e7b || e8 || e9) {
                std::fprintf(stderr, "CUDA hybrid launch error step=%d codes=(%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d)\n",
                             total_steps, e1, e2, e2b, e3, e3b, e4, e5, e5b, e6, e7, e7b, e8, e9);
                break;
            }
            rt.cuMemcpyDtoHAsync_v2(h_counts, d_counts, 2 * sizeof(int), rt.stream);
            CUresult es = rt.cuStreamSynchronize(rt.stream);
            if (es != 0) {
                std::fprintf(stderr, "CUDA hybrid sync error at step %d: code=%d n_active=%d\n", total_steps, es, n_active);
                break;
            }
            if (h_counts[1] > 0) {
                rt.cuMemcpyDtoDAsync_v2(d_act_nxt + static_cast<size_t>(h_counts[0]) * sizeof(int),
                                        d_act_new, static_cast<size_t>(h_counts[1]) * sizeof(int), rt.stream);
            }
            n_active = h_counts[0] + h_counts[1];
            std::swap(d_act_cur, d_act_nxt);
            ++total_steps;
        }
        auto te1 = clk::now();
        gpu_ms = ms_of(te0, te1);

        auto td0 = clk::now();
        rt.cuMemcpyDtoHAsync_v2(h_out.data(), d_out, static_cast<size_t>(gpu_total_pts) * sizeof(GpuPolarPoint), rt.stream);
        rt.cuStreamSynchronize(rt.stream);
        auto td1 = clk::now();
        d2h_ms = ms_of(td0, td1);

        rt.cuMemFree_v2(d_airfoils); rt.cuMemFree_v2(d_wakes); rt.cuMemFree_v2(d_dij);
        rt.cuMemFree_v2(d_jobs); rt.cuMemFree_v2(d_alphas); rt.cuMemFree_v2(d_wake_ids);
        rt.cuMemFree_v2(d_out); rt.cuMemFree_v2(d_states); rt.cuMemFree_v2(d_vm);
        rt.cuMemFree_v2(d_act_a); rt.cuMemFree_v2(d_act_b); rt.cuMemFree_v2(d_act_new);
        rt.cuMemFree_v2(d_cold_slots); rt.cuMemFree_v2(d_mrch_slots); rt.cuMemFree_v2(d_full_slots); rt.cuMemFree_v2(d_reuse_slots);
        rt.cuMemFree_v2(d_next_job); rt.cuMemFree_v2(d_counts);
    });

    // Concurrently run dispatched CPU AVX-512/AVX2 OpenMP workers on cpu_orig_idx!
    auto t_cpu0 = clk::now();
    cuda_solve_cpu_subset(airfoils, jobs, cpu_orig_idx, wake_pool, job_wake_ids, results, cpu_threads);
    double cpu_ms = ms_of(t_cpu0, clk::now());
    (void)cpu_ms;

    gpu_thr.join();

    for (int gj = 0; gj < n_gpu; ++gj) {
        int oj = gpu_orig_idx[gj];
        int off = h_jobs[gj].alpha_offset;
        int na  = h_jobs[gj].n_alphas;
        results[oj].resize(na);
        for (int k = 0; k < na; ++k) {
            const auto& gp = h_out[off + k];
            PolarPoint pp;
            pp.alpha_deg = gp.alpha_deg; pp.cl = gp.cl; pp.cd = gp.cd;
            pp.cdp = gp.cdp; pp.cdf = gp.cdf; pp.cm = gp.cm;
            pp.top_xtr = gp.top_xtr; pp.bot_xtr = gp.bot_xtr; pp.rmsbl = gp.rmsbl;
            pp.iters = gp.iters; pp.converged = (gp.converged != 0);
            results[oj][k] = pp;
        }
    }

    auto t_all1 = clk::now();
    if (stats) {
        stats->cpu_prep_ms = ms_of(t_prep0, t_prep1);
        stats->h2d_ms      = h2d_ms;
        stats->gpu_exec_ms = gpu_ms;
        stats->cpu_exec_ms = cpu_ms;
        stats->d2h_ms      = d2h_ms;
        stats->total_ms    = ms_of(t_all0, t_all1);
        stats->waves       = 1;
        stats->gpu_steps   = total_steps;
    }
    return results;
}

} // namespace cuda
} // namespace xfoil
