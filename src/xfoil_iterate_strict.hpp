#pragma once
// One viscous iteration of strict mode, cut into stages. The CPU runs them in turn. The GPU runs the same
// functions: the stages on whole stations in one thread, the rows and columns of the matrix in many.
//
//   strict_begin      SETBL up to the marches
//   strict_march      MRCHUE and MRCHDU, some of it or all
//   strict_ue_row     UESET, one station
//   strict_stations   SETBL's loop over stations: VA, VB, VZ, VDEL and the factors of VM. The GPU calls its parts,
//                     a thread for each station
//   strict_vm_column  VM at one station, one column
//   (BLSOLV)
//   strict_du_row     the sums over the influence matrix in UPDATE, one station
//   strict_update     UPDATE
//   strict_finish     the rest of VISCAL's loop
#include "xfoil_blsolv.hpp"
#include "xfoil_march_strict.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

inline bool strict_has_system(const SolverState& st) { return st.nsys > 0 && st.nsys <= IZX; }

// Side and station of row r (0-based) of the Newton system, as IBLSYS numbers them.
inline void strict_station(const SolverState& st, int r, int& is, int& ibl) {
    const int top = st.nbl[0] - 1;
    is  = r < top ? 0 : 1;
    ibl = r < top ? r + 2 : r - top + 2;
}

inline void strict_begin(SolverState& st) {
    auto& b = layer(st);

    float ma_clmr = 0.0f, re_clmr = 0.0f;
    mrcl(st, st.lalfa ? st.cl : st.clspec, ma_clmr, re_clmr);
    st.sys.re_clmr  = re_clmr;
    st.sys.msq_clmr = 2.0f * st.minf * ma_clmr;
    comset(st);

    b.gambl   = st.gamma;
    b.gm1bl   = st.gamm1;
    b.qinfbl  = st.qinf;
    b.tkbl    = st.tklam;
    b.tkbl_ms = st.tkl_msq;

    const float msq = st.minf * st.minf;
    const float tr = 1.0f + 0.5f * b.gm1bl * msq;
    b.rstbl    = fm::pow(tr, 1.0f / b.gm1bl);
    b.rstbl_ms = 0.5f * b.rstbl / tr;

    const float mq = st.minf / b.qinfbl, rq = 1.0f / b.qinfbl;
    b.hstinv    = b.gm1bl * (mq * mq) / tr;
    b.hstinv_ms = b.gm1bl * (rq * rq) / tr - 0.5f * b.gm1bl * b.hstinv / tr;

    b.hvrat = 0.35f;
    const float herat = 1.0f - 0.5f * b.qinfbl * b.qinfbl * b.hstinv;
    const float herat_ms = -0.5f * b.qinfbl * b.qinfbl * b.hstinv_ms;
    b.reybl    = st.reinf * std::sqrt(herat * herat * herat) * (1.0f + b.hvrat) / (herat + b.hvrat);
    b.reybl_re = std::sqrt(herat * herat * herat) * (1.0f + b.hvrat) / (herat + b.hvrat);
    b.reybl_ms = b.reybl * (1.5f / herat - 1.0f / (herat + b.hvrat)) * herat_ms;
    b.idampv   = st.idamp;
    b.dwte     = st.wgap[1];

    march_start(st.march, !st.lblini);
}

// Up to so many tries of the marches MRCHUE and MRCHDU. True if there is more to do.
inline bool strict_march(SolverState& st, int turns) {
    auto& b = layer(st);
    auto& m = st.march;
    while (turns-- > 0) if (!march_turn(st, b, m)) return false;
    return true;
}

// U(edge) at row r from the inviscid flow and all the mass defects. um(r, j): U_M, mass: by row.
template <class UM>
inline void strict_ue_row(SolverState& st, int r, const UM& um, const float* mass) {
    int is, ibl;
    strict_station(st, r, is, ibl);
    float sum = 0.0f;
    for (int jv = 0; jv < st.nsys; ++jv) sum += um(r, jv) * mass[jv];
    st.sys.usav[r] = st.uinv[is][ibl] + sum;
}

// How a station's edge velocity and displacement thickness move with the unknowns
struct StrictStation {
    float d_u = 0.0f, d_m = 0.0f; // of the thickness, by velocity and by mass defect
    float u_a = 0.0f, d_a = 0.0f; // by angle
    float due = 0.0f, dds = 0.0f; // the changes that UESET forces
};

inline float strict_usav(const SolverState& st, int is, int ibl) { return st.sys.usav[st.isys[is][ibl] - 1]; }

inline StrictStation strict_moves(const SolverState& st, int is, int ibl) {
    const float uei = st.uedg[is][ibl];
    const float dsi = st.mass[is][ibl] / uei;
    StrictStation m;
    m.d_m =  1.0f / uei;
    m.d_u = -dsi / uei;
    m.u_a = st.uinv_a[is][ibl];
    m.d_a = m.d_u * m.u_a;
    m.due = uei - strict_usav(st, is, ibl);
    m.dds = m.d_u * m.due;
    return m;
}

inline void strict_stations_start(SolverState& st) {
    auto& y = st.sys;
    y.r_le[0] = st.isys[0][2] - 1;
    y.r_le[1] = st.isys[1][2] - 1;
    y.r_te[0] = st.isys[0][st.iblte[0]] - 1;
    y.r_te[1] = st.isys[1][st.iblte[1]] - 1;
}

inline void strict_side(const SolverState& st, BLContext& b, int is) {
    b.bule = 1.0f;
    b.amcrit = st.acrit[is];
    b.xiforc = st.march.xiforc[is]; // the marches have just worked it out from the same numbers
}

inline void strict_load(const SolverState& st, BLContext& b, int is, int ibl, int itran, float ami, float cti) {
    b.simi = (ibl == 2);
    b.wake = (ibl > st.iblte[is]);
    b.tran = (ibl == itran);
    b.turb = (ibl > itran);
    const float uei = st.uedg[is][ibl];
    const float dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
    blprv(b, st.xssi[is][ibl], ami, cti, st.thet[is][ibl], st.mass[is][ibl] / uei, dswaki, uei);
    blkin(b);
}

// The rows of one station. one, two: the station before and this one. done: blvar has been called for this one.
inline void strict_station_rows(SolverState& st, BLContext& b, int is, int ibl, StrictStation one, const StrictStation& two, bool done) {
    auto& y = st.sys;
    const int iv = st.isys[is][ibl];
    const float dule1 = st.uedg[0][2] - strict_usav(st, 0, 2);
    const float dule2 = st.uedg[1][2] - strict_usav(st, 1, 2);
    const float xi_ule1 = (is == 0) ?  st.sst_go : -st.sst_go;
    const float xi_ule2 = (is == 0) ? -st.sst_gp :  st.sst_gp;

    const bool first_wake = (ibl == st.iblte[is] + 1);
    float cte_cte1 = 0, cte_cte2 = 0, cte_tte1 = 0, cte_tte2 = 0;
    if (first_wake) {
        const int t0 = st.iblte[0], t1 = st.iblte[1];
        const float tte = st.thet[0][t0] + st.thet[1][t1];
        const float dte = st.dstr[0][t0] + st.dstr[1][t1] + st.ante;
        const float cte = (st.ctau[0][t0] * st.thet[0][t0] + st.ctau[1][t1] * st.thet[1][t1]) / tte;
        tesys(b, cte, tte, dte);

        y.dte_m[0] =  1.0f / st.uedg[0][t0];
        y.dte_u[0] = -st.dstr[0][t0] / st.uedg[0][t0];
        y.dte_m[1] =  1.0f / st.uedg[1][t1];
        y.dte_u[1] = -st.dstr[1][t1] / st.uedg[1][t1];
        cte_cte1 = st.thet[0][t0] / tte;
        cte_cte2 = st.thet[1][t1] / tte;
        cte_tte1 = (st.ctau[0][t0] - cte) / tte;
        cte_tte2 = (st.ctau[1][t1] - cte) / tte;
        one.due = 0.0f;
        one.dds = y.dte_u[0] * (st.uedg[0][t0] - strict_usav(st, 0, t0)) + y.dte_u[1] * (st.uedg[1][t1] - strict_usav(st, 1, t1));
    } else if (done) {
        strict_interval_equations(b);
    } else {
        strict_interval(b);
    }

    st.tau[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.cf;
    st.dis[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.u * b.s2.di * b.s2.hs;
    st.ctq[is][ibl]  = b.s2.cq;
    st.delt[is][ibl] = b.s2.de;
    st.uslp[is][ibl] = 1.60f / (1.0f + b.s2.us);

    auto& w = y.row[iv - 1];
    w.kind = b.simi ? 1 : first_wake ? 2 : 0;
    w.d1_u = one.d_u; w.d1_m = one.d_m;
    w.d2_u = two.d_u; w.d2_m = two.d_m;
    w.xi_ule1 = xi_ule1; w.xi_ule2 = xi_ule2;
    for (int k = 0; k < 3; ++k) {
        const float* v1 = b.vs1[k + 1];
        const float* v2 = b.vs2[k + 1];
        w.d1[k] = v1[3]; w.u1[k] = v1[4];
        w.d2[k] = v2[3]; w.u2[k] = v2[4];
        w.xi[k] = v1[5] + v2[5] + b.vsx[k + 1];

        st.vdel[iv][k][0] = b.vsrez[k + 1] + (v1[4] * one.due + v1[3] * one.dds) + (v2[4] * two.due + v2[3] * two.dds)
                          + w.xi[k] * (xi_ule1 * dule1 + xi_ule2 * dule2);
        if (st.lalfa) {
            st.vdel[iv][k][1] = b.vsr[k + 1] * y.re_clmr + b.vsm[k + 1] * y.msq_clmr;
        } else {
            st.vdel[iv][k][1] = (v1[4] * one.u_a + v1[3] * one.d_a) + (v2[4] * two.u_a + v2[3] * two.d_a)
                              + w.xi[k] * (xi_ule1 * st.uinv_a[0][2] + xi_ule2 * st.uinv_a[1][2]);
        }

        st.va[iv][k][0] = v2[1];
        st.va[iv][k][1] = v2[2];
        if (first_wake) {
            st.vz[k][0]     = v1[1] * cte_cte1;
            st.vz[k][1]     = v1[1] * cte_tte1 + v1[2];
            st.vb[iv][k][0] = v1[1] * cte_cte2;
            st.vb[iv][k][1] = v1[1] * cte_tte2 + v1[2];
        } else {
            st.vb[iv][k][0] = v1[1];
            st.vb[iv][k][1] = v1[2];
        }
    }

    if (b.tran) {
        st.itran[is] = ibl;
        st.tforce[is] = b.trforc;
        st.xssitr[is] = b.xt;
        const float str = (is == 0) ? (st.sst - b.xt) : (st.sst + b.xt);
        const float chx = st.xte - st.xle, chy = st.yte - st.yle;
        const float chsq = chx * chx + chy * chy;
        const float xtr = seval(str, st.x, st.xp, st.s, st.n);
        const float ytr = seval(str, st.y, st.yp, st.s, st.n);
        st.xoctr[is] = ((xtr - st.xle) * chx + (ytr - st.yle) * chy) / chsq;
        st.yoctr[is] = ((ytr - st.yle) * chx - (xtr - st.xle) * chy) / chsq;
    }
}

inline void strict_stations(SolverState& st) {
    auto& b = layer(st);
    strict_stations_start(st);
    float ami = 0.0f, cti = 0.0f; // XFOIL keeps both from the last station that set them
    for (int is = 0; is < 2; ++is) {
        StrictStation one;
        strict_side(st, b, is);
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            if (ibl < st.itran[is]) ami = st.ctau[is][ibl];
            else                    cti = st.ctau[is][ibl];
            strict_load(st, b, is, ibl, st.itran[is], ami, cti);
            if (b.tran) {
                trchek2(b);
                ami = b.s2.ampl;
            }
            const StrictStation two = strict_moves(st, is, ibl);
            strict_station_rows(st, b, is, ibl, one, two, false);
            b.tran = false;
            if (ibl == st.iblte[is]) {
                b.turb = true;
                b.wake = true;
                blvar(b, 3);
                blmid(b, 3);
            }
            one = two;
            b.s1 = b.s2;
        }
    }
}

// The three entries of VM at row r, column jv. ule, ute: that column of U_M at the two leading and
// trailing edge stations. u1, u2: at rows r - 1 and r.
inline void strict_vm_entry(const SolverState& st, int r, int jv, const float ule[2], const float ute[2],
                            float u1, float u2, float out[3]) {
    const auto& y = st.sys;
    const auto& w = y.row[r];
    const float u1m = w.kind ? 0.0f : u1;
    float d1m = 0.0f;
    if (w.kind == 0) {
        d1m = w.d1_u * u1m;
        if (jv == r - 1) d1m = d1m + w.d1_m;
    } else if (w.kind == 2) { // both trailing edges feed the first wake station
        d1m = y.dte_u[0] * ute[0] + y.dte_u[1] * ute[1];
        if (jv == y.r_te[0]) d1m += y.dte_m[0];
        if (jv == y.r_te[1]) d1m += y.dte_m[1];
    }
    float d2m = w.d2_u * u2;
    if (jv == r) d2m = d2m + w.d2_m;
    const float xi = w.xi_ule1 * ule[0] + w.xi_ule2 * ule[1];
    for (int k = 0; k < 3; ++k)
        out[k] = w.d1[k] * d1m + w.u1[k] * u1m + w.d2[k] * d2m + w.u2[k] * u2 + w.xi[k] * xi;
}

// What UPDATE sums over at row j: the new mass defect and its change with CL or angle.
inline void strict_du_source(const SolverState& st, int j, float& m0, float& m1) {
    int is, ibl;
    strict_station(st, j, is, ibl);
    m0 = st.mass[is][ibl] + st.vdel[j + 1][2][0];
    m1 = -st.vdel[j + 1][2][1];
}

template <class UM>
inline void strict_du_row(SolverState& st, int r, const UM& um, const float* m0, const float* m1) {
    float s0 = 0.0f, s1 = 0.0f;
    for (int j = 0; j < st.nsys; ++j) {
        const float u = um(r, j);
        s0 += u * m0[j];
        s1 += u * m1[j];
    }
    int is, ibl;
    strict_station(st, r, is, ibl);
    st.sys.unew[r] = st.uinv[is][ibl] + s0;
    st.sys.u_ac[r] = (st.lalfa ? 0.0f : st.uinv_a[is][ibl]) + s1;
}

// The changes at one station, before the relaxation factor.
struct StrictChange { float ctau, thet, dstr, uedg; };

inline StrictChange strict_change(const SolverState& st, int is, int ibl, float dac) {
    const int iv = st.isys[is][ibl];
    StrictChange d;
    d.ctau = st.vdel[iv][0][0] - dac * st.vdel[iv][0][1];
    d.thet = st.vdel[iv][1][0] - dac * st.vdel[iv][1][1];
    const float dmass = st.vdel[iv][2][0] - dac * st.vdel[iv][2][1];
    d.uedg = st.sys.unew[iv - 1] + dac * st.sys.u_ac[iv - 1] - st.uedg[is][ibl];
    d.dstr = (dmass - st.dstr[is][ibl] * d.uedg) / st.uedg[is][ibl];
    return d;
}

inline void strict_update(SolverState& st) {
    const float dalmax =  0.5f * DTOR_F;
    const float dalmin = -0.5f * DTOR_F;
    const float dclmax =  0.5f;
    const float dclmin = st.matyp != 1 ? mit_max(true, -0.5f, -0.9f * st.cl) : -0.5f;

    const float mq = st.minf / st.qinf;
    const float hstinv = st.gamm1 * (mq * mq) / (1.0f + 0.5f * st.gamm1 * (st.minf * st.minf));

    const float sa = fm::sin(st.alfa), ca = fm::cos(st.alfa);
    const float beta = std::sqrt(1.0f - st.minf * st.minf);
    const float beta_msq = -0.5f / beta;
    const float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    const float bfac_msq = 0.5f / (1.0f + beta) - bfac / (1.0f + beta) * beta_msq;
    const float inv_q2 = 1.0f / (st.qinf * st.qinf);

    auto& qnew = st.sys.qnew;
    auto& q_ac = st.sys.q_ac;
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.iblte[is]; ++ibl) {
            const int i = st.ipan[is][ibl], r = st.isys[is][ibl] - 1;
            qnew[i] = st.vti[is][ibl] * st.sys.unew[r];
            q_ac[i] = st.vti[is][ibl] * st.sys.u_ac[r];
        }
    }

    float clnew = 0.0f, cl_a = 0.0f, cl_ms = 0.0f, cl_ac = 0.0f;
    float cginc = 1.0f - qnew[1] * qnew[1] * inv_q2;
    float den = beta + bfac * cginc;
    float cpg1 = cginc / den;
    float cpg1_ms = -cpg1 / den * (beta_msq + bfac_msq * cginc);
    float cpg1_ac = ((1.0f - bfac * cpg1) / den) * (-2.0f * qnew[1] * inv_q2) * q_ac[1];

    for (int i = 1; i <= st.n; ++i) {
        const int ip = (i == st.n) ? 1 : i + 1;
        cginc = 1.0f - qnew[ip] * qnew[ip] * inv_q2;
        den = beta + bfac * cginc;
        const float cpg2 = cginc / den;
        const float cpg2_ms = -cpg2 / den * (beta_msq + bfac_msq * cginc);
        const float cpg2_ac = ((1.0f - bfac * cpg2) / den) * (-2.0f * qnew[ip] * inv_q2) * q_ac[ip];

        const float dxi = st.x[ip] - st.x[i], dyi = st.y[ip] - st.y[i];
        const float dx   =  dxi * ca + dyi * sa;
        const float dx_a = -dxi * sa + dyi * ca;
        const float ag    = 0.5f * (cpg2 + cpg1);
        const float ag_ms = 0.5f * (cpg2_ms + cpg1_ms);
        const float ag_ac = 0.5f * (cpg2_ac + cpg1_ac);

        clnew += dx * ag;
        cl_a  += dx_a * ag;
        cl_ms += dx * ag_ms;
        cl_ac += dx * ag_ac;
        cpg1 = cpg2; cpg1_ms = cpg2_ms; cpg1_ac = cpg2_ac;
    }

    float rlx = 1.0f, dac = 0.0f;
    if (st.lalfa) {
        dac = (clnew - st.cl) / (1.0f - cl_ac - cl_ms * 2.0f * st.minf * st.minf_cl);
        if (rlx * dac > dclmax) rlx = dclmax / dac;
        if (rlx * dac < dclmin) rlx = dclmin / dac;
    } else {
        dac = (clnew - st.clspec) / (0.0f - cl_ac - cl_a);
        if (rlx * dac > dalmax) rlx = dalmax / dac;
        if (rlx * dac < dalmin) rlx = dalmin / dac;
    }

    st.rmsbl = 0.0f;
    st.rmxbl = 0.0f;
    constexpr float dhi = 1.5f;
    constexpr float dlo = -0.5f;
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            const StrictChange d = strict_change(st, is, ibl, dac);
            const bool laminar = ibl < st.itran[is];
            const float dn[4] = {laminar ? (d.ctau / 10.0f) : (d.ctau / st.ctau[is][ibl]), d.thet / st.thet[is][ibl],
                                 d.dstr / st.dstr[is][ibl], std::fabs(d.uedg) / 0.25f};
            const char name[4] = {laminar ? 'n' : 'C', 'T', 'D', 'U'};
            st.rmsbl = st.rmsbl + dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2] + dn[3] * dn[3];
            for (int k = 0; k < 4; ++k) {
                if (std::fabs(dn[k]) > std::fabs(st.rmxbl)) {
                    st.rmxbl = k == 3 ? d.uedg : dn[k];
                    st.vmxbl = name[k]; st.imxbl = ibl; st.ismxbl = is + 1;
                }
                if (rlx * dn[k] > dhi) rlx = dhi / dn[k];
                if (rlx * dn[k] < dlo) rlx = dlo / dn[k];
            }
        }
    }
    st.rmsbl = std::sqrt(st.rmsbl / (4.0f * static_cast<float>(st.nbl[0] + st.nbl[1])));
    st.rlx = rlx;

    if (st.lalfa) {
        st.cl += rlx * dac;
    } else {
        st.alfa += rlx * dac;
        st.adeg = st.alfa / DTOR_F;
    }

    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            const StrictChange d = strict_change(st, is, ibl, dac);
            st.ctau[is][ibl] += rlx * d.ctau;
            st.thet[is][ibl] += rlx * d.thet;
            st.dstr[is][ibl] += rlx * d.dstr;
            st.uedg[is][ibl] += rlx * d.uedg;

            const float dswaki = (ibl > st.iblte[is]) ? st.wgap[ibl - st.iblte[is]] : 0.0f;
            // a NaN becomes 0.25 here, as in XFOIL's AMIN1
            if (ibl >= st.itran[is]) st.ctau[is][ibl] = st.ctau[is][ibl] < 0.25f ? st.ctau[is][ibl] : 0.25f;

            const float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
            const float u2 = st.uedg[is][ibl] * st.uedg[is][ibl];
            const float msq = u2 * hstinv / (st.gamm1 * (1.0f - 0.5f * u2 * hstinv));
            float dsw = st.dstr[is][ibl] - dswaki;
            dslim(dsw, st.thet[is][ibl], st.uedg[is][ibl], msq, hklim);
            st.dstr[is][ibl] = dsw + dswaki;
            st.mass[is][ibl] = st.dstr[is][ibl] * st.uedg[is][ibl];
        }
    }

    for (int kbl = 1; kbl <= st.nbl[1] - st.iblte[1]; ++kbl) { // the wake is stored on both sides
        const int i1 = st.iblte[0] + kbl, i2 = st.iblte[1] + kbl;
        st.ctau[0][i1] = st.ctau[1][i2];
        st.thet[0][i1] = st.thet[1][i2];
        st.dstr[0][i1] = st.dstr[1][i2];
        st.uedg[0][i1] = st.uedg[1][i2];
        st.tau[0][i1]  = st.tau[1][i2];
        st.dis[0][i1]  = st.dis[1][i2];
        st.ctq[0][i1]  = st.ctq[1][i2];
        st.delt[0][i1] = st.delt[1][i2];
        st.tstr[0][i1] = st.tstr[1][i2];
    }
}

inline unsigned long long mix(unsigned long long h, int v) { return (h ^ static_cast<unsigned>(v)) * 1099511628211ull; }
inline unsigned long long mix(unsigned long long h, float v, bool zeros) { // zeros: keep the two apart
    return mix(h, v != v ? 0x7fc00000 : v == 0.0f && !zeros ? 0 : static_cast<int>(xm::bits(v)));
}

// A fingerprint of everything that later stages read, for the tests. All NaNs count as one, and both zeros.
// Stage 1 is the end of strict_stations and stage 2 of the solution. The solver uses VA and VB up, so they count only
// before it, and VDEL only until UPDATE has read it. UPDATE sets RMSBL and RLX, which nothing reads before that.
// Stage 4 is stage 3 with the two zeros kept apart, for strict_finish.
inline unsigned long long strict_fingerprint(const SolverState& st, int stage) {
    unsigned long long h = 1469598103934665603ull;
    const bool zeros = stage == 4;
    const float one[] = {st.alfa, st.cl, st.cm, st.cd, st.cdf, st.minf, st.reinf, st.sst, st.sst_go, st.sst_gp, stage >= 3 ? st.rmsbl : 0.0f,
                         stage >= 3 ? st.rlx : 0.0f, st.cl_alf, st.xoctr[0], st.xoctr[1], st.tklam, layer(st).reybl};
    for (float v : one) h = mix(h, v, zeros);
    h = mix(h, st.ist); h = mix(h, st.nsys); h = mix(h, st.lvconv); h = mix(h, st.lblini);
    for (int is = 0; is < 2; ++is) {
        h = mix(h, st.itran[is]); h = mix(h, st.nbl[is]);
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            h = mix(h, st.xssi[is][ibl], zeros); h = mix(h, st.uedg[is][ibl], zeros); h = mix(h, st.uinv[is][ibl], zeros); h = mix(h, st.uinv_a[is][ibl], zeros);
            h = mix(h, st.thet[is][ibl], zeros); h = mix(h, st.dstr[is][ibl], zeros); h = mix(h, st.ctau[is][ibl], zeros); h = mix(h, st.mass[is][ibl], zeros);
        }
    }
    if (stage == 1 || stage == 2)
        for (int iv = 1; iv <= st.nsys && iv <= IZX; ++iv)
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 2; ++l) {
                    h = mix(h, st.vdel[iv][k][l], zeros);
                    if (stage == 1) { h = mix(h, st.va[iv][k][l], zeros); h = mix(h, st.vb[iv][k][l], zeros); }
                }
    return h;
}

enum class Strict { go_on, converged, does_not_fit, stands_still };

inline Strict strict_finish(SolverState& st) {
    if (st.lalfa) {
        mrcl(st, st.cl, st.minf_cl, st.reinf_cl);
        comset(st);
    } else {
        qiset(st);
        uicalc(st);
    }
    qvfue(st);
    gamqv(st);
    if (!stmove(st)) { layers_do_not_fit(st); return Strict::does_not_fit; }
    clcalc(st);
    cdcalc(st);
    if (st.rmsbl < 1.0e-4f) {
        st.lvconv = true;
        st.avisc = st.alfa;
        st.mvisc = st.minf;
        return Strict::converged;
    }
    // XFOIL goes on to its last iteration when CL is not a number. By then an iteration mostly returns the state it was
    // given, and once it has done so every further one must, so the caller can leave them out and keep every bit.
    if (st.cl != st.cl) {
        const unsigned long long now = strict_fingerprint(st, 4);
        if (now == st.sys.lost) return Strict::stands_still;
        st.sys.lost = now;
    }
    return Strict::go_on;
}

// VISCAL before its loop, once the wake is in place. new_wake: it was made for this point.
inline bool strict_start(SolverState& st, bool new_wake) {
    st.sys.lost = 0;
    if (new_wake) { st.xte = 0.5f * (st.x[1] + st.x[st.n]); st.yte = 0.5f * (st.y[1] + st.y[st.n]); }
    qiset(st);
    if (!st.lipan) {
        if (st.lblini) gamqv(st);
        stfind(st);
        if (!layers_fit(st)) { layers_do_not_fit(st); return false; }
        iblpan(st);
        xicalc(st);
        iblsys(st);
    }
    uicalc(st);
    if (!st.lblini) {
        for (int is = 0; is < 2; ++is)
            for (int ibl = 1; ibl <= st.nbl[is]; ++ibl) st.uedg[is][ibl] = st.uinv[is][ibl];
    }
    if (st.lvconv) {
        qvfue(st);
        cpcalc(st.n + st.nw, st.qvis, st.qinf, st.minf, st.cpv);
        cpcalc(st.n + st.nw, st.qinv, st.qinf, st.minf, st.cpi);
        gamqv(st);
        clcalc(st);
        cdcalc(st);
    }
    return true;
}

inline void strict_end(SolverState& st) {
    cpcalc(st.n + st.nw, st.qinv, st.qinf, st.minf, st.cpi);
    cpcalc(st.n + st.nw, st.qvis, st.qinf, st.minf, st.cpv);
}

#ifndef XFOIL_DEVICE
#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
#include "xfoil_solve_strict.hpp"
namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif
#ifdef XFOIL_STRICT_TRACE // tests only: where strict_iteration leaves its fingerprints
inline thread_local std::vector<unsigned long long>* strict_trace = nullptr;
#define XFOIL_TRACE(stage) if (strict_trace) strict_trace->push_back(strict_fingerprint(st, stage))
#else
#define XFOIL_TRACE(stage)
#endif

// The stages in turn, on the CPU.
inline Strict strict_iteration(SolverState& st) {
    strict_begin(st);
    while (strict_march(st, 1 << 20)) {}
    XFOIL_TRACE(0);
    if (strict_has_system(st)) {
        const int nsys = st.nsys, ld = pad16(nsys);
        const float* um = ensure_dij_sys(st);
        const auto u_m = [um, ld](int r, int j) { return um[r * ld + j]; };
        float m0[IZX], m1[IZX];
        for (int j = 0; j < nsys; ++j) {
            int is, ibl;
            strict_station(st, j, is, ibl);
            m0[j] = st.mass[is][ibl];
        }
        for (int r = 0; r < nsys; ++r) strict_ue_row(st, r, u_m, m0);

        strict_stations(st);
        XFOIL_TRACE(1);

        float* vm = SolverState::align64(st.vm_raw, static_cast<size_t>(3 * nsys) * ld);
        strict_fill(st, um, ld, vm);
        strict_blsolv(nsys, ld, st.sys.r_te[0], st.isys[1][st.iblte[1] + 1] - 1, st.va + 1, st.vb + 1, st.vz, vm, st.vdel + 1,
                      st.vaccel, st.s[st.n] - st.s[1]);

        for (int j = 0; j < nsys; ++j) strict_du_source(st, j, m0[j], m1[j]);
        for (int r = 0; r < nsys; ++r) strict_du_row(st, r, u_m, m0, m1);
        XFOIL_TRACE(2);
        strict_update(st);
    }
    const Strict r = strict_finish(st);
    XFOIL_TRACE(3);
    return r;
}
#endif

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
