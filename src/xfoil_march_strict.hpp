#pragma once
// Strict mode's MRCHUE and MRCHDU: XFOIL's marches down the two layers, the same sums in the same order.
//
// XFOIL has a loop over tries inside a loop over stations. Here one call makes one try at whatever station the
// march has reached, for both marches. On the GPU 32 sweeps share each instruction, and this keeps them on the same
// code although they need different numbers of tries. It also lets a long march stop and go on later.
#include "xfoil_bl.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

#if !XFOIL_STRICT // the original mode only has to compile this
#ifdef XFOIL_COMPUTE_NS
namespace slim = ::xfoil::XFOIL_COMPUTE_NS;
#else
namespace slim = ::xfoil;
#endif
#endif

// BLSYS, with each routine called in one place.
inline int strict_type(const BLContext& b) { return b.wake ? 3 : (b.turb || b.tran) ? 2 : 1; }

// XFOIL asks in another order here than for the closures: a wake station not yet marked turbulent gets the laminar
// equations. It happens when both a trip and the march find no transition before the trailing edge.
inline int strict_equations(const BLContext& b) { return b.simi ? 0 : !b.turb ? 1 : b.wake ? 3 : 2; }

// The equations between two stations, both of which have been through blvar
inline void strict_interval_equations(BLContext& b) {
    const int type = strict_type(b);
    blmid(b, type);
    if (b.simi) b.s1 = b.s2;
    if (b.tran) trdif(b);
    else        bldif(b, strict_equations(b));
    for (int k = 1; k <= 4; ++k) {
        if (b.simi) {
            for (int l = 1; l <= 5; ++l) {
                b.vs2[k][l] = b.vs1[k][l] + b.vs2[k][l];
                b.vs1[k][l] = 0.0f;
            }
        }
        const float res_u1 = b.vs1[k][4], res_u2 = b.vs2[k][4], res_ms = b.vsm[k];
        b.vs1[k][4] = res_u1 * b.s1.u_uei;
        b.vs2[k][4] = res_u2 * b.s2.u_uei;
        b.vsm[k] = res_u1 * b.s1.u_ms + res_u2 * b.s2.u_ms + res_ms;
    }
}

inline void strict_interval(BLContext& b) {
    blvar(b, strict_type(b));
    strict_interval_equations(b);
}

// The marches' own: only rows 1 to 3 and the columns before X, which is all they read
inline void march_interval(BLContext& b) {
    const int type = strict_type(b);
    slim::blvar(b, type);
    if (b.simi) {
        blmid(b, type);
        b.s1 = b.s2;
        bldif(b, 0);
        for (int k = 1; k <= 3; ++k)
            for (int l = 1; l <= 4; ++l) b.vs2[k][l] = b.vs1[k][l] + b.vs2[k][l];
    } else if (b.tran) {
        slim::trdif(b);
    } else {
        slim::blmid(b, type);
        slim::bldif(b, strict_equations(b));
    }
    for (int k = 1; k <= 3; ++k) b.vs2[k][4] = b.vs2[k][4] * b.s2.u_uei;
}

// first: MRCHUE, which builds the layers for a given edge velocity, has to run before MRCHDU
inline void march_start(StrictMarch& m, bool first) {
    m = StrictMarch{};
    m.building = first;
    m.ibl = 2;
}

inline void march_side(SolverState& st, BLContext& b, StrictMarch& m) {
    const int is = m.is;
    b.amcrit = st.acrit[is];
    xifset(st, b, is);
    m.xiforc[is] = b.xiforc;
    b.bule = 1.0f;
    b.tran = false;
    b.turb = false;
    m.itrold = st.itran[is];
    st.itran[is] = st.iblte[is];
    m.sens = m.sennew = 0.0f;
    if (m.building) { // Thwaites' formula at the first station
        const float xsi = st.xssi[is][2];
        const float ucon = st.uedg[is][2] / fm::pow(xsi, b.bule);
        const float tsq = 0.45f / (ucon * (5.0f * b.bule + 1.0f) * b.reybl) * fm::pow(xsi, 1.0f - b.bule);
        m.thi = std::sqrt(tsq);
        m.dsi = 2.2f * m.thi;
        m.ami = 0.0f;
        m.cti = 0.03f;
    }
}

inline void march_station(SolverState& st, BLContext& b, StrictMarch& m) {
    const int is = m.is, ibl = m.ibl;
    if (ibl == 2) march_side(st, b, m);
    b.simi = (ibl == 2);
    b.wake = (ibl > st.iblte[is]);
    m.xsi = st.xssi[is][ibl];
    m.uei = st.uedg[is][ibl];
    m.dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
    m.tte = m.dte = m.cte = m.dmax = 0.0f;
    m.direct = true;
    m.htarg = 2.0f;
    m.ueref = 1.0f;
    m.hkref = 2.0f;
    if (m.building) {
        if (ibl == st.iblte[is] + 1) { // the wake starts from both sides
            m.thi = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
            m.dsi = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + st.ante;
        }
        return;
    }
    m.thi = st.thet[is][ibl];
    m.dsi = st.dstr[is][ibl];
    if (ibl < m.itrold) { // else ami stays what the last station left
        m.ami = st.ctau[is][ibl];
        m.cti = 0.03f;
    } else {
        m.cti = st.ctau[is][ibl];
        if (m.cti <= 0.0f) m.cti = 0.03f;
    }
    m.dsi = mit_max(true, m.dsi - m.dswaki, (b.wake ? 1.00005f : 1.02000f) * m.thi) + m.dswaki;
}

inline void march_transition(SolverState& st, BLContext& b, StrictMarch& m) {
    if (b.simi || b.turb) return;
    slim::trchek2(b);
    m.ami = b.s2.ampl;
    st.itran[m.is] = b.tran ? m.ibl : m.ibl + 2;
}

inline float march_msq(const BLContext& b, float u) {
    return u * u * b.hstinv / (b.gm1bl * (1.0f - 0.5f * u * u * b.hstinv));
}

// MRCHUE's Newton step: the edge velocity is given, or near separation the shape factor. False: try again at once.
inline bool march_step_building(SolverState& st, BLContext& b, StrictMarch& m) {
    const int is = m.is, ibl = m.ibl;
    const bool laminar = ibl < st.itran[is];
    b.vs2[4][1] = 0.0f;
    if (m.direct) {
        b.vs2[4][2] = 0.0f; b.vs2[4][3] = 0.0f; b.vs2[4][4] = 1.0f;
        b.vsrez[4] = 0.0f;
    } else {
        b.vs2[4][2] = b.s2.hk_t; b.vs2[4][3] = b.s2.hk_d; b.vs2[4][4] = b.s2.hk_u;
        b.vsrez[4] = m.htarg - b.s2.hk;
    }
    gauss4(b.vs2, b.vsrez);

    m.dmax = mit_max(true, std::fabs(b.vsrez[2] / m.thi), std::fabs(b.vsrez[3] / m.dsi));
    if (!m.direct) m.dmax = mit_max(true, m.dmax, std::fabs(b.vsrez[4] / m.uei));
    if (m.direct && laminar) m.dmax = mit_max(true, m.dmax, std::fabs(b.vsrez[1] / 10.0f));
    if (!laminar) m.dmax = mit_max(true, m.dmax, std::fabs(b.vsrez[1] / m.cti));
    const float rlx = (m.dmax > 0.3f) ? (0.3f / m.dmax) : 1.0f;

    if (m.direct && ibl != st.iblte[is] + 1) {
        const float hmax = laminar ? 3.8f : 2.5f;
        const float htest = (m.dsi + rlx * b.vsrez[3]) / (m.thi + rlx * b.vsrez[2]);
        float hktest, dum1, dum2;
        hkin(htest, march_msq(b, m.uei), hktest, dum1, dum2);
        m.direct = (hktest < hmax);
        if (!m.direct) {
            const auto &s1 = b.s1, &s2 = b.s2;
            if (laminar) {
                m.htarg = s1.hk + 0.03f * (s2.x - s1.x) / s1.t;
            } else if (ibl == st.itran[is]) {
                m.htarg = s1.hk + (0.03f * (b.xt - s1.x) - 0.15f * (s2.x - b.xt)) / s1.t;
            } else if (b.wake) {
                const float cst = 0.03f * (s2.x - s1.x) / s1.t;
                float hk2 = s1.hk;
                for (int q = 0; q < 3; ++q) {
                    const float hm1 = hk2 - 1.0f;
                    hk2 = hk2 - (hk2 + cst * (hm1 * hm1 * hm1) - s1.hk) / (1.0f + 3.0f * cst * (hm1 * hm1));
                }
                m.htarg = hk2;
            } else {
                m.htarg = s1.hk - 0.15f * (s2.x - s1.x) / s1.t;
            }
            m.htarg = mit_max(true, m.htarg, b.wake ? 1.01f : hmax);
            return false;
        }
    }
    if (!laminar) m.cti += rlx * b.vsrez[1];
    m.thi += rlx * b.vsrez[2];
    m.dsi += rlx * b.vsrez[3];
    if (!m.direct) m.uei += rlx * b.vsrez[4];
    return true;
}

// MRCHDU's: a set mix of the edge velocity and the shape factor is held
inline void march_step(SolverState& st, BLContext& b, StrictMarch& m) {
    constexpr float senswt = 1000.0f;
    const int is = m.is, ibl = m.ibl;
    if (m.itbl == 1) {
        m.ueref = b.s2.u;
        m.hkref = b.s2.hk;
        if (ibl < st.itran[is] && ibl >= m.itrold) {
            const float uem = st.uedg[is][ibl - 1];
            float d1, d2;
            hkin(st.dstr[is][ibl - 1] / st.thet[is][ibl - 1], march_msq(b, uem), m.hkref, d1, d2);
        }
        if (ibl < m.itrold) {
            if (b.tran) st.ctau[is][ibl] = 0.03f;
            if (b.turb) st.ctau[is][ibl] = st.ctau[is][ibl - 1];
            if (b.tran || b.turb) {
                m.cti = st.ctau[is][ibl];
                b.s2.s = m.cti;
            }
        }
    }
    b.vs2[4][1] = 0.0f;
    if (b.simi || ibl == st.iblte[is] + 1) {
        b.vs2[4][2] = 0.0f; b.vs2[4][3] = 0.0f;
        b.vs2[4][4] = b.s2.u_uei;
        b.vsrez[4]  = m.ueref - b.s2.u;
    } else {
        const float hkref = m.hkref, ueref = m.ueref;
        float vtmp[5][6], vztmp[5];
        for (int k = 1; k <= 4; ++k) {
            vztmp[k] = b.vsrez[k];
            for (int l = 1; l <= 5; ++l) vtmp[k][l] = b.vs2[k][l];
        }
        vtmp[4][1] = 0.0f;
        vtmp[4][2] = b.s2.hk_t;
        vtmp[4][3] = b.s2.hk_d;
        vtmp[4][4] = b.s2.hk_u * b.s2.u_uei;
        vztmp[4]   = 1.0f;
        gauss4(vtmp, vztmp);

        m.sennew = senswt * vztmp[4] * hkref / ueref;
        if (m.itbl <= 5) m.sens = m.sennew;
        else if (m.itbl <= 15) m.sens = 0.5f * (m.sens + m.sennew);

        b.vs2[4][2] = b.s2.hk_t * hkref;
        b.vs2[4][3] = b.s2.hk_d * hkref;
        b.vs2[4][4] = (b.s2.hk_u * hkref + m.sens / ueref) * b.s2.u_uei;
        b.vsrez[4]  = -(hkref * hkref) * (b.s2.hk / hkref - 1.0f) - m.sens * (b.s2.u / ueref - 1.0f);
    }
    gauss4(b.vs2, b.vsrez);

    m.dmax = mit_max(true, mit_max(true, std::fabs(b.vsrez[2] / m.thi), std::fabs(b.vsrez[3] / m.dsi)), std::fabs(b.vsrez[4] / m.uei));
    if (ibl >= st.itran[is]) m.dmax = mit_max(true, m.dmax, std::fabs(b.vsrez[1] / (10.0f * m.cti)));
    const float rlx = (m.dmax > 0.3f) ? (0.3f / m.dmax) : 1.0f;
    if (ibl < st.itran[is]) m.ami += rlx * b.vsrez[1];
    else                    m.cti += rlx * b.vsrez[1];
    m.thi += rlx * b.vsrez[2];
    m.dsi += rlx * b.vsrez[3];
    m.uei += rlx * b.vsrez[4];
}

// After 25 tries without an answer XFOIL makes one up from the station before
inline void march_give_up(SolverState& st, BLContext& b, StrictMarch& m) {
    const int is = m.is, ibl = m.ibl, ibm = ibl - 1;
    if (!(m.dmax <= 0.1f) && ibl > 3) {
        if (ibl <= st.iblte[is]) {
            const float sr = fm::pow(st.xssi[is][ibl] / st.xssi[is][ibm], 0.5f);
            m.thi = st.thet[is][ibm] * sr;
            m.dsi = st.dstr[is][ibm] * sr;
        } else if (ibl == st.iblte[is] + 1) {
            m.cti = m.cte; m.thi = m.tte; m.dsi = m.dte;
        } else {
            m.thi = st.thet[is][ibm];
            const float ratlen = (st.xssi[is][ibl] - st.xssi[is][ibm]) / (10.0f * st.dstr[is][ibm]);
            m.dsi = (st.dstr[is][ibm] + m.thi * ratlen) / (1.0f + ratlen);
        }
        if (ibl == st.itran[is]) m.cti = 0.05f;
        if (ibl >  st.itran[is]) m.cti = st.ctau[is][ibm];
        if (!m.building) m.uei = st.uedg[is][ibm];
        else m.uei = ibl < st.nbl[is] ? 0.5f * (st.uedg[is][ibl - 1] + st.uedg[is][ibl + 1]) : st.uedg[is][ibl];
    }
    slim::blprv(b, m.xsi, m.ami, m.cti, m.thi, m.dsi, m.dswaki, m.uei);
    slim::blkin(b);
    march_transition(st, b, m);
    const int type = (ibl < st.itran[is]) ? 1 : 2; // then the wake's values over these
    slim::blvar(b, type);
    if (b.wake) slim::blvar(b, 3);
}

inline void march_store(SolverState& st, BLContext& b, StrictMarch& m) {
    const int is = m.is, ibl = m.ibl;
    m.sens = m.sennew;
    st.ctau[is][ibl] = (ibl < st.itran[is]) ? m.ami : m.cti;
    st.thet[is][ibl] = m.thi;
    st.dstr[is][ibl] = m.dsi;
    st.uedg[is][ibl] = m.uei;
    st.mass[is][ibl] = m.dsi * m.uei;

    slim::blprv(b, m.xsi, m.ami, m.cti, m.thi, m.dsi, m.dswaki, m.uei);
    slim::blkin(b);
    b.s1 = b.s2;
    if (b.tran || ibl == st.iblte[is]) {
        b.turb = true;
        st.tforce[is] = b.trforc;
        st.xssitr[is] = b.xt;
    }
    b.tran = false;
}

// One try. True once the station is done, and then m stands at the next one.
// Whether two tries start from the same values. Any two NaN count as the same.
inline bool same_try(const StrictMarch& a, const StrictMarch& b) {
    const auto same = [](float x, float y) { return xm::bits(x) == xm::bits(y) || (x != x && y != y); };
    return a.direct == b.direct && same(a.uei, b.uei) && same(a.thi, b.thi) && same(a.dsi, b.dsi) && same(a.ami, b.ami)
        && same(a.cti, b.cti) && same(a.ueref, b.ueref) && same(a.hkref, b.hkref) && same(a.sens, b.sens) && same(a.htarg, b.htarg);
}

inline bool march_try(SolverState& st, BLContext& b, StrictMarch& m) {
    if (m.itbl == 0) march_station(st, b, m);
    const StrictMarch before = m;
    ++m.itbl;
    const int is = m.is, ibl = m.ibl;
    slim::blprv(b, m.xsi, m.ami, m.cti, m.thi, m.dsi, m.dswaki, m.uei);
    slim::blkin(b);
    march_transition(st, b, m);
    if (m.building && b.tran && m.cti <= 0.0f) { m.cti = 0.03f; b.s2.s = m.cti; }

    if (ibl == st.iblte[is] + 1) {
        const int t = st.iblte[0], u = st.iblte[1];
        m.tte = st.thet[0][t] + st.thet[1][u];
        m.dte = st.dstr[0][t] + st.dstr[1][u] + st.ante;
        m.cte = (st.ctau[0][t] * st.thet[0][t] + st.ctau[1][u] * st.thet[1][u]) / m.tte;
        slim::tesys(b, m.cte, m.tte, m.dte);
    } else {
        march_interval(b);
    }

    bool found = false, stepped = true;
    if (m.building) stepped = march_step_building(st, b, m);
    else            march_step(st, b, m);
    if (stepped) {
        if (ibl >= st.itran[is]) {
            m.cti = mit_min(true, m.cti, 0.30f);
            m.cti = mit_max(true, m.cti, 1.0e-7f);
        }
        float dsw = m.dsi - m.dswaki;
        dslim(dsw, m.thi, m.uei, march_msq(b, m.uei), b.wake ? 1.00005f : 1.02f);
        m.dsi = dsw + m.dswaki;
        found = m.dmax <= (m.building ? 1.0e-5f : 5.0e-6f);
    }
    // XFOIL makes 25 tries. One that ends on the values it began with, not a number among them, repeats to the end: go to the last.
    if (!found && m.itbl < 24 && m.thi != m.thi && same_try(before, m)) m.itbl = 24;
    if (!found && m.itbl < 25) return false;

    if (!found) march_give_up(st, b, m);
    march_store(st, b, m);
    m.itbl = 0;
    ++m.ibl;
    return true;
}

// XFOIL's order, for one thread: the upper side, then the lower side and the wake. False once both marches are done.
inline bool march_turn(SolverState& st, BLContext& b, StrictMarch& m) {
    if (!march_try(st, b, m) || m.ibl <= st.nbl[m.is]) return true;
    m.ibl = 2;
    if (++m.is < 2) return true;
    m.is = 0;
    if (!m.building) return false;
    m.building = false;
    m.ami = 0.0f;
    st.lblini = true;
    return true;
}

// The same marches for two threads. A side needs nothing from the other before the wake, with one exception: when the
// lower side was turbulent from its second station on, its first station takes the amplification the upper side ended with.
struct TwoMarches {
    SolverState& st;
    StrictMarch &top, &low;

    bool top_done() const { return top.ibl > st.iblte[0]; }
    bool low_waits() const { return !low.building && low.ibl == 2 && low.itbl == 0 && st.itran[1] <= 2 && !top_done(); }

    // Up to so many tries on one side as far as the trailing edge. The other thread does the other side.
    void side(BLContext& b, int is, bool waits, int turns) {
        StrictMarch& m = is == 0 ? top : low;
        if (is == 1 && waits) return;
        if (is == 1 && !m.building && m.ibl == 2 && m.itbl == 0 && st.itran[1] <= 2) m.ami = top.ami;
        while (m.ibl <= st.iblte[is] && turns-- > 0) march_try(st, b, m);
    }

    // The wake, by the thread of the lower side, with both sides at rest. False once both marches are done.
    bool wake(BLContext& b, int turns) {
        if (!top_done() || low.ibl <= st.iblte[1]) return true;
        while (low.ibl <= st.nbl[1] && turns-- > 0) march_try(st, b, low);
        if (low.ibl <= st.nbl[1]) return true;
        low.xiforc[0] = top.xiforc[0]; // SETBL reads both here
        if (!low.building) return false;
        top.building = low.building = false;
        top.ami = 0.0f;
        top.ibl = low.ibl = 2;
        st.lblini = true;
        return true;
    }
};

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
