#pragma once
#include "xfoil_types.hpp"
#include <vector>

namespace xfoil {
namespace dispatch {

struct KernelOps {
    const char* isa_name; // "AVX-512", "AVX2", or "SSE2"
    void (*ensure_airfoil_inviscid)(AirfoilData&);
    void (*build_wake_cache)(const AirfoilData&, float, float, WakeCache&);
    PolarPoint (*solve_alpha)(SolverState&, const AirfoilData&, float, int, const WakeCache*);
    PolarPoint (*solve_cl)(SolverState&, const AirfoilData&, float, int);
    std::vector<std::vector<PolarPoint>> (*solve_batch_cpu)(
        std::vector<AirfoilData>&, const std::vector<PolarJob>&, int, bool);
    void (*solve_cpu_subset)(
        const std::vector<AirfoilData>&, const std::vector<PolarJob>&,
        const std::vector<int>&, const std::vector<WakeCache>&,
        const std::vector<std::vector<int>>&, std::vector<std::vector<PolarPoint>>&, int);
};

// Implemented in each ISA-specific translation unit
const KernelOps* get_ops_avx512();
const KernelOps* get_ops_avx2();
const KernelOps* get_ops_base();

// Runtime CPUID + OS XSAVE selector (respects optional XFOIL_CPU_ISA=avx512|avx2|base)
const KernelOps& get_ops();
const char* active_isa_name();
int default_cpu_threads();

} // namespace dispatch
} // namespace xfoil
