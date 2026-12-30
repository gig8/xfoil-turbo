#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

// Strict mode is its own copy of the solver (xfoil_kernels_base_strict.cpp, and the same for AVX2), built into
// the same library on every platform. XFOIL_STRICT is 1 only inside that copy, so the
// original copies hold no strict code and keep their rounding bit for bit.
#ifdef XFOIL_STRICT_COPY
#define XFOIL_STRICT 1
#else
#define XFOIL_STRICT 0
#endif
#include "xfoil_math_strict.hpp"

namespace xfoil {

// Where log, exp, pow, sin, cos, tanh, log10 and atan2 come from. Strict mode has its own copy,
// so that the last digit does not depend on the system's library or on the processor.
#if XFOIL_STRICT && defined(XFOIL_COMPUTE_NS)
namespace fm = XFOIL_COMPUTE_NS::xm;
#elif XFOIL_STRICT
namespace fm = xm;
#else
namespace fm = std;
#endif

// Exact XFOIL 6.99 (Windows Xfoil699src) dimensioning constants
constexpr int IQX = 500;
#ifdef XFOIL_DEVICE
constexpr int PANEL_MAX = 256; // on the GPU
#else
constexpr int PANEL_MAX = IQX;
#endif
constexpr int IWX = 64;     // >= IQX/8 + 2
constexpr int IBX = 2 * IQX;
constexpr int IZX = IQX + IWX;
constexpr int IVX = IQX / 2 + IWX + 50;
constexpr int MAX_NSYS = 2 * IVX;
constexpr int SIMD_PAD = 16; // 64-byte AVX-512 alignment (16 floats)

inline int pad16(int n) {
    return (n + 15) & ~15;
}

constexpr float PI_F   = 3.14159265358979323846f;
constexpr float TPI_F  = 6.28318530717958647692f;
constexpr float HOPI_F = 0.5f / PI_F;
constexpr float QOPI_F = 0.25f / PI_F;
constexpr float DTOR_F = PI_F / 180.0f;

// BL calibration parameters (BLPAR.INC / BLPINI)
struct BLParams {
    float sccon  = 5.6f;
    float gacon  = 6.70f;
    float gbcon  = 0.75f;
    float gccon  = 18.0f;
    float dlcon  = 0.9f;
    float ctrcon = 1.8f;
    float ctrcex = 3.3f;
    float duxcon = 1.0f;
    float ctcon  = 0.5f / (6.70f * 6.70f * 0.75f);
    float cffac  = 1.0f;

    void reset() {
        sccon  = 5.6f;
        gacon  = 6.70f;
        gbcon  = 0.75f;
        gccon  = 18.0f;
        dlcon  = 0.9f;
        ctrcon = 1.8f;
        ctrcex = 3.3f;
        duxcon = 1.0f;
        ctcon  = 0.5f / (gacon * gacon * gbcon);
        cffac  = 1.0f;
    }
};

// Paneling parameters

// Operating condition for a single point or polar
struct PolarConfig {
    float reinf1    = 1.0e6f;
    float minf1     = 0.0f;
    int   retyp     = 1;     // 1: fixed Re, 2: Re*sqrt(CL), 3: Re*CL
    int   matyp     = 1;     // 1: fixed Ma, 2: Ma*sqrt(CL)
    float acrit[2]  = {9.0f, 9.0f};
    float xstrip[2] = {1.0f, 1.0f};
    float waklen    = 1.0f;
    float vaccel    = 0.01f;
    int   itmax     = 100;
    int   idamp     = 0;     // 0: DAMPL, 1: DAMPL2
    bool  lvisc     = true;
    bool  use_schur = true;  // Exact Schur-complement BLSOLV (vs legacy BLSOLV)
    bool  strict    = false; // Follow XFOIL's own iteration and sweep rules
    bool  quick     = false; // With strict, on the GPU: quick division and square root, see xfoil_cuda_quick.hpp
};

// Single converged/attempted operating point result
struct PolarPoint {
    float alpha_deg = 0.0f;
    float cl        = 0.0f;
    float cd        = 0.0f;
    float cdp       = 0.0f;
    float cdf       = 0.0f;
    float cm        = 0.0f;
    float top_xtr   = 1.0f;
    float bot_xtr   = 1.0f;
    float rmsbl     = 0.0f;
    int   iters     = 0;
    bool  converged = false;
};

#ifndef XFOIL_DEVICE
// Batch polar job description for multi-core CPU / GPU parallel sweeps
struct PolarJob {
    int airfoil_idx = 0;
    PolarConfig cfg;
    std::vector<float> alphas_deg; // ordered sweep (e.g. 0..14 or -1..-4); warm-starts sequentially
};

// Airfoil geometry + cached inviscid operators (reusable across all Re/Ma/alpha!)
struct PanelParams {
    int   npan   = 160;
    float cvpar  = 1.0f;
    float cterat = 0.15f;
    float ctrrat = 0.2f;
    float xsref1 = 1.0f;
    float xsref2 = 1.0f;
    float xpref1 = 1.0f;
    float xpref2 = 1.0f;
};

struct AirfoilData {
    std::string name;

    // Buffer airfoil (1-based: 1..nb)
    int   nb = 0;
    float xb[IBX + 2]{};
    float yb[IBX + 2]{};
    float xbp[IBX + 2]{};
    float ybp[IBX + 2]{};
    float sb[IBX + 2]{};
    float sble = 0.0f, chordb = 1.0f, areab = 0.0f;
    float radble = 0.0f, angbte = 0.0f;
    float thickb = 0.0f, cambrb = 0.0f;
    float xbf = 0.0f, ybf = 0.0f;
    bool  lbflap = false;
    bool  lclock = false; // the file listed the points clockwise
    bool  ends_shared = false;  // strict: xle, yle, xte and yte hold the buffer airfoil's values, see gdes::share_chord
    bool  chord_shared = false; // strict: and so does chord

    // Paneled airfoil (1-based: 1..n)
    int   n = 0;
    float x[IZX + 2]{};
    float y[IZX + 2]{};
    float xp[IZX + 2]{};
    float yp[IZX + 2]{};
    float s[IZX + 2]{};
    float nx[IZX + 2]{};
    float ny[IZX + 2]{};
    float apanel[IZX + 2]{};

    float sle = 0.0f, xle = 0.0f, yle = 0.0f;
    float xte = 1.0f, yte = 0.0f, chord = 1.0f;
    float dste = 0.0f, ante = 0.0f, aste = 0.0f;
    bool  sharp = false;
    float xof = 0.0f, yof = 0.0f;
    bool  lflap = false;
    float xcmref = 0.25f, ycmref = 0.0f;

    // Cached geometry-only inviscid panel operators (independent of alpha, Re, Ma!)
    // Row-major 0-based (n+1) x ld_n for AVX-512 LU
    // How x, y were made: pangen with panel_params, or given as they are. Strict mode panels again in XFOIL's order.
    bool  paneled = false;
    int   naca = 0;           // NACA number the buffer points were generated from (0: other source)
    uint64_t naca_mark = 0;   // fingerprint of those points, to notice later edits
    PanelParams panel_params;
    struct StrictBuffer { // the buffer airfoil with the same edits made in XFOIL's order of operations
        uint64_t mark = 0; // fingerprint of the points above that it belongs to
        int nb = 0;
        std::vector<float> xb, yb, xbp, ybp, sb;
        float xbf = 0.0f, ybf = 0.0f;
        bool lbflap = false;
    };
    std::shared_ptr<const StrictBuffer> strict_buffer;
    bool  strict_ops = false; // panels and operators below were built by strict mode

    bool  lgamu = false;
    bool  lqaij = false;
    bool  ladij = false;
    int   ld_n  = 0;
    std::vector<float> aij_lu;      // (n+1) * ld_n, row-major LU factors
    std::vector<int>   aij_piv;     // n+1 pivot indices (0-based)
    float gamu[IQX + 2][2]{};       // 1-based 1..n+1, col 0 = alpha=0, col 1 = alpha=90
    float qinvu_air[IQX + 2][2]{};  // 1-based 1..n
    std::vector<float> dij_air;     // n * ld_n, row-major DIJ(0..n-1, 0..n-1)
};

// Fingerprint of the buffer points.
inline uint64_t buffer_mark(const AirfoilData& af) {
    uint64_t h = 1469598103934665603ull;
    const auto add = [&](const float* v) {
        for (int i = 1; i <= af.nb; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], sizeof u);
            h = (h ^ u) * 1099511628211ull;
        }
    };
    add(af.xb);
    add(af.yb);
    return h;
}

// Cached wake + full DIJ for a specific (Airfoil, alpha_rad, waklen)
// Reusable across ALL (Re, Ma, Ncrit, Xtr) at the same (Airfoil, alpha)!
struct WakeCache {
    float alpha_rad = 0.0f;
    float waklen    = 1.0f;
    int   n         = 0;
    int   nw        = 0;
    int   ntot      = 0;  // n + nw
    int   ld_tot    = 0;  // pad16(ntot)
    float wx[IWX + 2]{};      // 1..nw (corresponds to n+1..n+nw)
    float wy[IWX + 2]{};
    float ws[IWX + 2]{};
    float wnx[IWX + 2]{};
    float wny[IWX + 2]{};
    float wapanel[IWX + 2]{};
    float qinvu_wake[IWX + 2][2]{}; // 1..nw
    std::vector<float> dij;         // ntot * ld_tot, row-major 0-based
};

#endif // XFOIL_DEVICE

// Local BL station variables (exact 73-float layout matching XBL.INC COM1/COM2)
struct BLStation {
    float x, u, t, d, s, ampl, u_uei, u_ms, dw;
    float h, h_t, h_d;
    float m, m_u, m_ms;
    float r, r_u, r_ms;
    float v, v_u, v_ms, v_re;
    float hk, hk_u, hk_t, hk_d, hk_ms;
    float hs, hs_u, hs_t, hs_d, hs_ms, hs_re;
    float hc, hc_u, hc_t, hc_d, hc_ms;
    float rt, rt_u, rt_t, rt_ms, rt_re;
    float cf, cf_u, cf_t, cf_d, cf_ms, cf_re;
    float di, di_u, di_t, di_d, di_s, di_ms, di_re;
    float us, us_u, us_t, us_d, us_ms, us_re;
    float cq, cq_u, cq_t, cq_d, cq_ms, cq_re;
    float de, de_u, de_t, de_d, de_ms;
};

// A station that a function works on. The GPU copies it into registers and puts it back at the end, because each
// use of it in memory costs a thread there many times what a sum does.
#ifdef XFOIL_DEVICE
struct StationInRegisters {
    BLStation& home;
    BLStation here;
    explicit StationInRegisters(BLStation& s) : home(s), here(s) {}
    ~StationInRegisters() { home = here; }
};
#define XFOIL_STATION_READ(name, from) const BLStation name = from
#define XFOIL_STATION(name, from) StationInRegisters name##_in(from); BLStation& name = name##_in.here
#else
#define XFOIL_STATION(name, from) auto& name = from
#define XFOIL_STATION_READ(name, from) const auto& name = from
#endif

// Local BL interval solver context (replaces COMMON /V_VAR*/, /V_SYS/, /V_INT/)
// What DAMPL last gave at one end of an interval (strict mode)
struct AmplMemo {
    int   from = 0; // 1 + idampv, or 0 when there is nothing yet
    float hk = 0, t = 0, rt = 0, ax = 0, ax_hk = 0, ax_t = 0, ax_rt = 0;
};

struct alignas(16) BLContext {
    BLParams par;
    BLStation s1{}, s2{};
    AmplMemo  ampl1, ampl2;

    // V_VARA
    float cfm = 0, cfm_ms = 0, cfm_re = 0;
    float cfm_u1 = 0, cfm_t1 = 0, cfm_d1 = 0;
    float cfm_u2 = 0, cfm_t2 = 0, cfm_d2 = 0;
    float xt = 0, xt_a1 = 0, xt_ms = 0, xt_re = 0, xt_xf = 0;
    float xt_x1 = 0, xt_t1 = 0, xt_d1 = 0, xt_u1 = 0;
    float xt_x2 = 0, xt_t2 = 0, xt_d2 = 0, xt_u2 = 0;

    // V_VAR
    float dwte = 0, qinfbl = 1.0f;
    float tkbl = 0, tkbl_ms = 0;
    float rstbl = 1.0f, rstbl_ms = 0;
    float hstinv = 0, hstinv_ms = 0;
    float reybl = 1.0e6f, reybl_ms = 0, reybl_re = 1.0f;
    float gambl = 1.4f, gm1bl = 0.4f, hvrat = 0.35f;
    float bule = 1.0f, xiforc = 0, amcrit = 9.0f;

    // V_INT
    bool simi = false, tran = false, turb = false, wake = false;
    bool trforc = false, trfree = false;
    int  idampv = 0;

    // V_SYS (1-based 1..4, 1..5 to match Fortran exactly)
    float vs1[5][6]{};
    float vs2[5][6]{};
    float vsrez[5]{};
    float vsr[5]{};
    float vsm[5]{};
    float vsx[5]{};
};

// Where strict mode's march down the layers has got to, see xfoil_march_strict.hpp
// Aligned, as is BLContext: the GPU copies one of two of these, in 16-byte pieces if it takes either for aligned.
struct alignas(16) StrictMarch {
    bool  building, direct;   // MRCHUE rather than MRCHDU; MRCHUE's edge velocity is given
    int   is, ibl, itbl;      // side, station, tries made there
    int   itrold;
    float xsi, uei, thi, dsi, ami, cti, dswaki;
    float ueref, hkref, sens, sennew, htarg, dmax;
    float tte, dte, cte;
    float xiforc[2];          // where each side is tripped
};

// Full thread-local solver state for one active airfoil/polar solve
struct SolverState {
    // Geometry copy (airfoil 1..n + wake n+1..n+nw)
    int n = 0, nw = 0;
    float x[IZX + 2]{}, y[IZX + 2]{}, xp[IZX + 2]{}, yp[IZX + 2]{}, s[IZX + 2]{};
    float nx[IZX + 2]{}, ny[IZX + 2]{}, apanel[IZX + 2]{};
    float sle = 0, xle = 0, yle = 0, xte = 1, yte = 0, chord = 1;
    float dste = 0, ante = 0, aste = 0;
    bool  sharp = false;
    float xcmref = 0.25f, ycmref = 0.0f;
    float wgap[IWX + 2]{};

    // Inviscid + viscous flow quantities (1-based 1..n+nw)
    float gam[IQX + 2]{}, gam_a[IQX + 2]{};
    float gamu[IQX + 2][2]{};
    float qinv[IZX + 2]{}, qvis[IZX + 2]{}, qinv_a[IZX + 2]{};
    float qinvu[IZX + 2][2]{};
    float cpi[IZX + 2]{}, cpv[IZX + 2]{};
    float psio = 0;
    float sigte = 0, gamte = 0, sigte_a = 0, gamte_a = 0;

    // Freestream & compressibility
    float qinf = 1.0f;
    float gamma = 1.4f, gamm1 = 0.4f;
    float alfa = 0, adeg = 0, awake = -999.0f, avisc = -999.0f, mvisc = -999.0f;
    float cosa = 1, sina = 0;
    float minf1 = 0, minf = 0, minf_cl = 0;
    float reinf1 = 1e6f, reinf = 1e6f, reinf_cl = 0;
    float tklam = 0, tkl_msq = 0, cpstar = -999.0f, qstar = 999.0f;
    float cl = 0, cm = 0, cd = 0, cdp = 0, cdf = 0, cl_alf = 0, cl_msq = 0;
    float clspec = 0;
    bool  lalfa = true, lvisc = true, lwake = false, lblini = false, lipan = false, lvconv = false;
    bool  ladij = false, lwdij = false;

    // Stagnation point
    int   ist = 1;
    float sst = 0, sst_go = 0, sst_gp = 0;

    // BL arrays (1-based: ibl = 1..nbl[is], side is = 1..2 -> index 0..1!)
    // Use side index 0 = top (Fortran IS=1), 1 = bottom+wake (Fortran IS=2)
    int   iblte[2]{}, nbl[2]{}, itran[2]{};
    bool  tforce[2]{};
    int   ipan[2][IVX + 2]{};
    int   isys[2][IVX + 2]{};
    int   nsys = 0;

    float xssi[2][IVX + 2]{};
    float uedg[2][IVX + 2]{};
    float uinv[2][IVX + 2]{};
    float uinv_a[2][IVX + 2]{};
    float mass[2][IVX + 2]{};
    float thet[2][IVX + 2]{};
    float dstr[2][IVX + 2]{};
    float ctau[2][IVX + 2]{};
    float delt[2][IVX + 2]{};
    float tstr[2][IVX + 2]{};
    float tau[2][IVX + 2]{};
    float dis[2][IVX + 2]{};
    float ctq[2][IVX + 2]{};
    float uslp[2][IVX + 2]{};
    float vti[2][IVX + 2]{};

    float acrit[2]{9.0f, 9.0f};
    float xstrip[2]{1.0f, 1.0f};
    float xoctr[2]{1.0f, 1.0f};
    float yoctr[2]{0.0f, 0.0f};
    float xssitr[2]{0.0f, 0.0f};
    int   retyp = 1, matyp = 1, idamp = 0;
    bool  strict = false;
    bool  cl_command = false; // strict: XFOIL's CL command skips SPECAL, which CSEQ runs
    bool  cli_command = false; // strict: XFOIL's CLI command fixes the inviscid CL, then keeps that angle
    bool  recalc = false;     // strict: XFOIL's "!" command iterates on from where it stopped
    bool  alfa_given = false; // strict sweep: use alfa_next as it is, as ASEQ does
    float alfa_next  = 0.0f;  // radians
    float waklen = 1.0f, vaccel = 0.01f;

    float rmsbl = 0, rmxbl = 0, rlx = 1.0f;
    int   imxbl = 0, ismxbl = 0;
    char  vmxbl = ' ';

    // Pointer/storage for DIJ (0-based row-major, stride ld_dij)
    int ld_dij = 0;
    const float* dij_ptr = nullptr;
#ifndef XFOIL_DEVICE
    std::vector<float> dij_owned;
#endif

    // Compact BL Newton system arrays (1-based iv = 1..nsys)
    float va[IZX + 2][3][2]{};
    float vb[IZX + 2][3][2]{};
    float vz[3][2]{};
    float vdel[IZX + 2][3][2]{}; // [iv][k=0..2][rhs=0..1]

    // 64-byte aligned heap storage for VM (legacy) and pre-permuted DIJ_sys (nsys*ld_s)
#ifndef XFOIL_DEVICE
    std::vector<float> vm_raw;
    std::vector<float> dij_sys_raw;
#endif
    const float* dij_sys_src = nullptr;
    int dij_sys_ist = -1;
    int dij_sys_nsys = 0;

    // Exact 182x182 AVX-512 Schur complement + Shamanskii frozen-LU cache
    struct CpuSchurState {
        bool  valid = false;
        int   nsys = 0, ld = 0, ist = -1;
        int   itran[2] = {-1, -1};
        int   reuse_cnt = 0;
        bool  prev_reuse = false;
        int   ivte1 = 0, ivz = 0, r_le1 = 0, r_le2 = 0, jvte1 = 0, jvte2 = 0;
        float xi_ule1[2]{}, xi_ule2[2]{};
        float dte_ute1 = 0, dte_ute2 = 0, dte_mte1 = 0, dte_mte2 = 0;
        int   r_prev[IZX + 2]{};
        int   r_flags[IZX + 2]{};
        float c1[IZX + 2][3]{}, c2[IZX + 2][3]{}, vsx[IZX + 2][3]{};
        float diag1[IZX + 2][3]{}, diag2[IZX + 2][3]{};
        int   perm[IZX + 2]{};
        float inv0[IZX + 2]{}, a01[IZX + 2]{}, f10[IZX + 2]{};
        float f20[IZX + 2]{},  inv1[IZX + 2]{}, f21[IZX + 2]{};
        float row_sc[IZX + 2]{};
        int   piv[IZX + 2]{};
        bool  has_udot = false;
        alignas(64) float usav_sys[IZX + 16]{};
        alignas(64) float udot0_sys[IZX + 16]{};
        alignas(64) float udot1_sys[IZX + 16]{};
#ifndef XFOIL_DEVICE
        std::vector<float> lu_raw;
#endif
    } schur;

    // Strict mode: what one iteration hands from stage to stage, see xfoil_iterate_strict.hpp. Rows are 0-based.
    struct StrictSystem {
        struct Row { // how VM at this row follows from U_M
            float d1[3], u1[3], d2[3], u2[3], xi[3];
            float d1_u, d1_m, d2_u, d2_m, xi_ule1, xi_ule2;
            int   kind; // 1: first station, 2: first wake station, 0: any other
        };
        float re_clmr = 0, msq_clmr = 0;
        int   r_le[2]{}, r_te[2]{};
        float dte_m[2]{}, dte_u[2]{};
        float usav[IZX]{}, unew[IZX]{}, u_ac[IZX]{};
        float qnew[IQX + 2]{}, q_ac[IQX + 2]{};
        Row   row[IZX]{};
        unsigned long long lost = 0; // fingerprint of the last iteration, once CL is not a number
    } sys;
    StrictMarch march{};

#ifndef XFOIL_DEVICE
    static inline float* align64(std::vector<float>& buf, size_t nfloats) {
        if (buf.size() < nfloats + 16) buf.resize(nfloats + 16, 0.0f);
        uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
        uintptr_t a = (p + 63u) & ~uintptr_t(63u);
        return reinterpret_cast<float*>(a);
    }
#endif

    // Scratch row buffers (64-byte aligned for AVX-512)
    alignas(64) float te_d1_m[IZX + 16]{};

#ifdef XFOIL_DEVICE
    BLContext* bl_at; // fast memory while a stage runs, bl_kept between stages
    BLContext  bl_kept;
    BLContext  bl_top;      // while the marches run, the upper side has a thread and a layer of its own
    StrictMarch march_top;
#else
    BLContext bl;
#endif
};

// The station being solved
inline BLContext& layer(SolverState& st) {
#ifdef XFOIL_DEVICE
    return *st.bl_at;
#else
    return st.bl;
#endif
}
inline const BLContext& layer(const SolverState& st) { return layer(const_cast<SolverState&>(st)); }

} // namespace xfoil
