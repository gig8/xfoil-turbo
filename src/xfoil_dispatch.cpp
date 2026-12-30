#include "xfoil_dispatch.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace xfoil {
namespace dispatch {

namespace {

std::string lower_env(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return "";
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const KernelOps* select_ops_once() {
    bool has_avx512 = false;
    bool has_avx2   = false;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
    __builtin_cpu_init();
    has_avx2   = (__builtin_cpu_supports("avx2") != 0) &&
                 (__builtin_cpu_supports("fma") != 0);
    has_avx512 = has_avx2 &&
                 (__builtin_cpu_supports("avx512f") != 0) &&
                 (__builtin_cpu_supports("avx512dq") != 0) &&
                 (__builtin_cpu_supports("avx512bw") != 0) &&
                 (__builtin_cpu_supports("avx512vl") != 0);
#endif

    std::string req = lower_env("XFOIL_CPU_ISA");
    if (req == "base" || req == "sse2" || req == "scalar") {
        return get_ops_base();
    }
    if (req == "avx2") {
        return has_avx2 ? get_ops_avx2() : get_ops_base();
    }
    if (req == "avx512" || req == "avx-512") {
        if (has_avx512) return get_ops_avx512();
        if (has_avx2)   return get_ops_avx2();
        return get_ops_base();
    }

    if (has_avx512) return get_ops_avx512();
    if (has_avx2)   return get_ops_avx2();
    return get_ops_base();
}

} // namespace

const KernelOps& get_ops(bool strict) {
    static const KernelOps* ops = select_ops_once();
    // Strict mode is one source compiled for two widths. Neither fuses operations and both
    // take sums in MIT's order, so its results do not depend on the CPU.
    static const KernelOps* exact = ops == get_ops_base() ? get_ops_base_strict() : get_ops_avx2_strict();
    return strict ? *exact : *ops;
}

const char* active_isa_name() {
    return get_ops().isa_name;
}

int default_cpu_threads() {
    int n = 0;
#ifdef _OPENMP
    n = omp_get_max_threads();
#endif
    if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, n);
}

} // namespace dispatch
} // namespace xfoil
