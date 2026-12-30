// Compiled with: -O3 -march=x86-64 -mno-avx -mno-avx2 -mno-fma -fopenmp
#define XFOIL_COMPUTE_NS isa_base
#include "xfoil_dispatch.hpp"
#include "xfoil_solver.hpp"

namespace xfoil {
namespace dispatch {

namespace {
void ensure_airfoil_inviscid_base_impl(AirfoilData& af) {
    xfoil::isa_base::KeepSmallNumbers keep;
    xfoil::isa_base::ensure_airfoil_inviscid(af);
}
void build_wake_cache_base_impl(const AirfoilData& af, float alpha_rad, float waklen, WakeCache& wc) {
    xfoil::isa_base::KeepSmallNumbers keep;
    xfoil::isa_base::build_wake_cache(af, alpha_rad, waklen, wc);
}
PolarPoint solve_alpha_base_impl(SolverState& st, const AirfoilData& af, float alpha_deg, int itmax, const WakeCache* wc) {
    return xfoil::isa_base::solve_alpha(st, af, alpha_deg, itmax, wc);
}
PolarPoint solve_cl_base_impl(SolverState& st, const AirfoilData& af, float cl_target, int itmax) {
    return xfoil::isa_base::solve_cl(st, af, cl_target, itmax);
}
std::vector<std::vector<PolarPoint>> solve_batch_cpu_base_impl(
    std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs, int num_threads, bool share_wakes) {
    return xfoil::isa_base::solve_batch_cpu(airfoils, jobs, num_threads, share_wakes);
}
void solve_cpu_subset_base_impl(
    const std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs,
    const std::vector<int>& cpu_orig_idx, const std::vector<WakeCache>& wake_pool,
    const std::vector<std::vector<int>>& job_wake_ids,
    std::vector<std::vector<PolarPoint>>& results, int cpu_threads) {
    xfoil::isa_base::solve_cpu_subset(airfoils, jobs, cpu_orig_idx, wake_pool, job_wake_ids, results, cpu_threads);
}
} // namespace

const KernelOps* get_ops_base() {
    static const KernelOps ops{
        "SSE2",
        &ensure_airfoil_inviscid_base_impl,
        &build_wake_cache_base_impl,
        &solve_alpha_base_impl,
        &solve_cl_base_impl,
        &solve_batch_cpu_base_impl,
        &solve_cpu_subset_base_impl,
    };
    return &ops;
}

} // namespace dispatch
} // namespace xfoil
