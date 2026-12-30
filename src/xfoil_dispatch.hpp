#pragma once
#include "xfoil_types.hpp"
#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>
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
#ifndef XFOIL_STRICT_COPY
const KernelOps* get_ops_base_strict();
const KernelOps* get_ops_avx2_strict(); // only where the CPU is chosen at run time
#endif

// Strict mode's geometry commands, named as in XFOIL. They act on the buffer airfoil.
struct GeomOps {
    void  (*refresh)(AirfoilData&);
    void  (*pane)(AirfoilData&, const PanelParams&);
    bool  (*naca)(AirfoilData&, int, const PanelParams&);
    bool  (*exec)(AirfoilData&);
    float (*hinge_y)(const AirfoilData&, float, float);
    bool  (*flap)(AirfoilData&, float, float, float);
    void  (*tgap)(AirfoilData&, float, float);
    void  (*lerad)(AirfoilData&, float, float);
    void  (*tfac)(AirfoilData&, float, float);
    void  (*share_chord)(AirfoilData&, bool);
    void  (*tset_factors)(const AirfoilData&, float, float, float&, float&);
    void  (*high)(AirfoilData&, float, float);
    void  (*scal)(AirfoilData&, float, float);
    void  (*lins)(AirfoilData&, float, float, float, float);
    void  (*tran)(AirfoilData&, float, float);
    void  (*adeg)(AirfoilData&, float);
    void  (*arad)(AirfoilData&, float);
    float (*dero)(AirfoilData&);
    void  (*unit)(AirfoilData&);
    void  (*cadd_defaults)(const AirfoilData&, float&, float&, float&);
    int   (*cadd)(AirfoilData&, float, int, float, float);
};
const GeomOps& strict_geom();

// Runtime CPUID + OS XSAVE selector (respects optional XFOIL_CPU_ISA=avx512|avx2|base)
const KernelOps& get_ops(bool strict = false);
inline const KernelOps& strict_ops() {
#ifdef XFOIL_USE_DISPATCH
    return get_ops(true);
#else
    return *get_ops_base_strict();
#endif
}
const char* active_isa_name();
int default_cpu_threads();

#ifndef XFOIL_STRICT_COPY
inline void use_strict_buffer(AirfoilData& own, const AirfoilData::StrictBuffer& b) {
    own.nb = b.nb;
    std::copy(b.xb.begin(), b.xb.end(), own.xb);
    std::copy(b.yb.begin(), b.yb.end(), own.yb);
    std::copy(b.xbp.begin(), b.xbp.end(), own.xbp);
    std::copy(b.ybp.begin(), b.ybp.end(), own.ybp);
    std::copy(b.sb.begin(), b.sb.end(), own.sb);
    own.xbf = b.xbf; own.ybf = b.ybf; own.lbflap = b.lbflap;
    own.naca = 0;
}

// Make an edit twice: the original one on the airfoil itself, and XFOIL's own on the buffer that strict
// mode panels from. The first is all that the original mode ever sees.
template <class Original, class Strict>
auto edit_both(AirfoilData& af, Original original, Strict strict) {
    const GeomOps& g = strict_geom();
    auto own = std::make_unique<AirfoilData>(af);
    const uint64_t mark = buffer_mark(af);
    if (af.strict_buffer && af.strict_buffer->mark == mark) use_strict_buffer(*own, *af.strict_buffer);
    else if (!(af.naca && mark == af.naca_mark && g.naca(*own, af.naca, af.panel_params))) g.refresh(*own);
    strict(g, *own);
    auto keep = [&]() {
        auto b = std::make_shared<AirfoilData::StrictBuffer>();
        const int m = own->nb + 1;
        b->mark = buffer_mark(af);
        b->nb = own->nb;
        b->xb.assign(own->xb, own->xb + m);   b->yb.assign(own->yb, own->yb + m);
        b->xbp.assign(own->xbp, own->xbp + m); b->ybp.assign(own->ybp, own->ybp + m);
        b->sb.assign(own->sb, own->sb + m);
        b->xbf = own->xbf; b->ybf = own->ybf; b->lbflap = own->lbflap;
        af.strict_buffer = std::move(b);
    };
    if constexpr (std::is_void_v<decltype(original(af))>) {
        original(af);
        keep();
    } else {
        auto r = original(af);
        keep();
        return r;
    }
}

// Ready an airfoil for strict mode, which makes its own panels and operators
inline void prepare_strict(AirfoilData& own) {
    own.lgamu = own.lqaij = own.ladij = own.strict_ops = false;
    if (own.strict_buffer && own.strict_buffer->mark == buffer_mark(own)) use_strict_buffer(own, *own.strict_buffer);
}

// The airfoil as strict mode sees it: a copy, so the caller's panels and cached operators stay as they are.
inline AirfoilData strict_airfoil(const AirfoilData& af) {
    AirfoilData own = af;
    prepare_strict(own);
    strict_ops().ensure_airfoil_inviscid(own);
    return own;
}

// Run a CPU batch, sending each job to the original solver or to the strict copy.
template <class Solve>
std::vector<std::vector<PolarPoint>> solve_batch_by_mode(
    Solve original, std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs,
    int num_threads, bool share_wakes) {
    std::vector<PolarJob> part[2];
    std::vector<size_t> index[2];
    for (size_t j = 0; j < jobs.size(); ++j) {
        const int m = jobs[j].cfg.strict ? 1 : 0;
        part[m].push_back(jobs[j]);
        index[m].push_back(j);
    }
    if (part[1].empty()) return original(airfoils, jobs, num_threads, share_wakes);
    std::vector<std::vector<PolarPoint>> results(jobs.size());
    std::vector<AirfoilData> own = airfoils; // strict mode panels its own copies
    for (auto& a : own) prepare_strict(a);
    for (int m = 0; m < 2; ++m) {
        if (part[m].empty()) continue;
        auto r = m ? strict_ops().solve_batch_cpu(own, part[m], num_threads, share_wakes)
                   : original(airfoils, part[m], num_threads, share_wakes);
        for (size_t k = 0; k < r.size(); ++k) results[index[m][k]] = std::move(r[k]);
    }
    return results;
}
#endif

} // namespace dispatch
} // namespace xfoil
