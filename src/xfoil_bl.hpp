#pragma once
#include "xfoil_panel.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

#if XFOIL_STRICT
#include "xfoil_closures_strict.hpp"
#include "xfoil_blsys_strict.hpp"
#else
inline void hkin(float h, float msq, float& hk, float& hk_h, float& hk_msq) {
    float den = 1.0f / (1.0f + 0.113f * msq);
    hk     = (h - 0.29f * msq) * den;
    hk_h   = den;
    hk_msq = (-0.29f - 0.113f * hk) * den;
}

inline void hct(float hk, float msq, float& hc, float& hc_hk, float& hc_msq) {
    float hm = hk - 0.8f;
    hc_msq = 0.064f / hm + 0.251f;
    hc     = msq * hc_msq;
    hc_hk  = msq * (-0.064f / (hm * hm));
}

inline void hsl(float hk, float /*rt*/, float /*msq*/, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    if (hk < 4.35f) {
        float tmp = hk - 4.35f;
        float hp1 = 1.0f / (hk + 1.0f);
        float t2 = tmp * tmp;
        float t3 = t2 * tmp;
        hs = 0.0111f * t2 * hp1 - 0.0278f * t3 * hp1 + 1.528f - 0.0002f * (tmp * hk) * (tmp * hk);
        hs_hk = 0.0111f * (2.0f * tmp - t2 * hp1) * hp1
              - 0.0278f * (3.0f * t2 - t3 * hp1) * hp1
              - 0.0004f * tmp * hk * (tmp + hk);
    } else {
        const float hs2 = 0.015f;
        float d = hk - 4.35f;
        hs = hs2 * d * d / hk + 1.528f;
        hs_hk = hs2 * 2.0f * d / hk - hs2 * d * d / (hk * hk);
    }
    hs_rt = 0.0f;
    hs_msq = 0.0f;
}

inline void hst(float hk, float rt, float msq, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    constexpr float hsmin = 1.500f;
    constexpr float dhsinf = 0.015f;

    float ho, ho_rt;
    if (rt > 400.0f) {
        ho = 3.0f + 400.0f / rt;
        ho_rt = -400.0f / (rt * rt);
    } else {
        ho = 4.0f;
        ho_rt = 0.0f;
    }

    float rtz, rtz_rt;
    if (rt > 200.0f) {
        rtz = rt;
        rtz_rt = 1.0f;
    } else {
        rtz = 200.0f;
        rtz_rt = 0.0f;
    }

    if (hk < ho) {
        float hm1 = ho - 1.0f;
        float hr = (ho - hk) / hm1;
        float hr_hk = -1.0f / hm1;
        float hr_rt = (1.0f - hr) / hm1 * ho_rt;
        float c1 = 2.0f - hsmin - 4.0f / rtz;
        float hp = hk + 0.5f;
        float fac = 1.5f / hp;
        hs = c1 * hr * hr * fac + hsmin + 4.0f / rtz;
        hs_hk = -c1 * hr * hr * fac / hp + c1 * hr * 2.0f * fac * hr_hk;
        hs_rt = c1 * hr * 2.0f * fac * hr_rt + (hr * hr * fac - 1.0f) * 4.0f / (rtz * rtz) * rtz_rt;
    } else {
        float grt = std::log(rtz);
        float hdif = hk - ho;
        float rtmp = hdif + 4.0f / grt;
        float rtmp2 = rtmp * rtmp;
        float rtmp3 = rtmp2 * rtmp;
        float htmp = 0.007f * grt / rtmp2 + dhsinf / hk;
        float htmp_hk = -0.014f * grt / rtmp3 - dhsinf / (hk * hk);
        float htmp_rt = -0.014f * grt / rtmp3 * (-ho_rt - 4.0f / (grt * grt * rtz) * rtz_rt)
                      + 0.007f / (rtmp2 * rtz) * rtz_rt;
        hs = hdif * hdif * htmp + hsmin + 4.0f / rtz;
        hs_hk = 2.0f * hdif * htmp + hdif * hdif * htmp_hk;
        hs_rt = hdif * hdif * htmp_rt - 4.0f / (rtz * rtz) * rtz_rt + 2.0f * hdif * htmp * (-ho_rt);
    }

    float fm = 1.0f + 0.014f * msq;
    hs     = (hs + 0.028f * msq) / fm;
    hs_hk  = hs_hk / fm;
    hs_rt  = hs_rt / fm;
    hs_msq = (0.028f - 0.014f * hs) / fm;
}

inline void cfl(float hk, float rt, float /*msq*/, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    if (hk < 5.5f) {
        float d = 5.5f - hk;
        float tmp = (d * d * d) / (hk + 1.0f);
        cf = (0.0727f * tmp - 0.07f) / rt;
        cf_hk = (-0.0727f * tmp * 3.0f / d - 0.0727f * tmp / (hk + 1.0f)) / rt;
    } else {
        float d = hk - 4.5f;
        float tmp = 1.0f - 1.0f / d;
        cf = (0.015f * tmp * tmp - 0.07f) / rt;
        cf_hk = (0.015f * tmp * 2.0f / (d * d)) / rt;
    }
    cf_rt = -cf / rt;
    cf_msq = 0.0f;
}

inline void cft(float hk, float rt, float msq, float cffac, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    constexpr float gm1 = 0.4f;
    float fc = std::sqrt(1.0f + 0.5f * gm1 * msq);
    float grt = std::max(std::log(rt / fc), 3.0f);
    float gex = -1.74f - 0.31f * hk;
    float arg = std::max(-20.0f, -1.33f * hk);
    float thk = std::tanh(4.0f - hk / 0.875f);
    float grtn = grt / 2.3026f;
    float cfo = cffac * 0.3f * std::exp(arg) * std::pow(grtn, gex);
    cf = (cfo + 1.1e-4f * (thk - 1.0f)) / fc;
    cf_hk = (-1.33f * cfo - 0.31f * std::log(grtn) * cfo - 1.1e-4f * (1.0f - thk * thk) / 0.875f) / fc;
    cf_rt = gex * cfo / (fc * grt) / rt;
    cf_msq = gex * cfo / (fc * grt) * (-0.25f * gm1 / (fc * fc)) - 0.25f * gm1 * cf / (fc * fc);
}

inline void dil(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    if (hk < 4.0f) {
        float d = 4.0f - hk;
        float p45 = std::pow(d, 4.5f);
        di = (0.00205f * p45 * d + 0.207f) / rt;
        di_hk = (-0.00205f * 5.5f * p45) / rt;
    } else {
        float hkb = hk - 4.0f;
        float den = 1.0f + 0.02f * hkb * hkb;
        di = (-0.0016f * hkb * hkb / den + 0.207f) / rt;
        di_hk = (-0.0016f * 2.0f * hkb * (1.0f / den - 0.02f * hkb * hkb / (den * den))) / rt;
    }
    di_rt = -di / rt;
}

inline void dilw(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    float hs, hs_hk, hs_rt, hs_msq;
    hsl(hk, rt, 0.0f, hs, hs_hk, hs_rt, hs_msq);
    float om = 1.0f - 1.0f / hk;
    float rcd = 1.10f * om * om / hk;
    float rcd_hk = -1.10f * om * 2.0f / (hk * hk * hk) - rcd / hk;
    di = 2.0f * rcd / (hs * rt);
    di_hk = 2.0f * rcd_hk / (hs * rt) - (di / hs) * hs_hk;
    di_rt = -di / rt - (di / hs) * hs_rt;
}

inline void dampl(float hk, float th, float rt, float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    constexpr float dgr = 0.08f;
    float hmi = 1.0f / (hk - 1.0f);
    float hmi_hk = -hmi * hmi;

    float aa = 2.492f * std::pow(hmi, 0.43f);
    float aa_hk = (aa / hmi) * 0.43f * hmi_hk;

    float bb = std::tanh(14.0f * hmi - 9.24f);
    float bb_hk = (1.0f - bb * bb) * 14.0f * hmi_hk;

    float grcrit = aa + 0.7f * (bb + 1.0f);
    float grc_hk = aa_hk + 0.7f * bb_hk;

    float gr = std::log10(rt);
    float gr_rt = 1.0f / (2.3025851f * rt);

    if (gr < grcrit - dgr) {
        ax = ax_hk = ax_th = ax_rt = 0.0f;
        return;
    }
    float rnorm = (gr - (grcrit - dgr)) / (2.0f * dgr);
    float rn_hk = -grc_hk / (2.0f * dgr);
    float rn_rt = gr_rt / (2.0f * dgr);

    float rfac, rfac_hk, rfac_rt;
    if (rnorm >= 1.0f) {
        rfac = 1.0f; rfac_hk = 0.0f; rfac_rt = 0.0f;
    } else {
        rfac = 3.0f * rnorm * rnorm - 2.0f * rnorm * rnorm * rnorm;
        float rfac_rn = 6.0f * rnorm - 6.0f * rnorm * rnorm;
        rfac_hk = rfac_rn * rn_hk;
        rfac_rt = rfac_rn * rn_rt;
    }

    float arg = 3.87f * hmi - 2.52f;
    float arg_hk = 3.87f * hmi_hk;
    float ex = std::exp(-arg * arg);
    float ex_hk = ex * (-2.0f * arg * arg_hk);
    float dadr = 0.028f * (hk - 1.0f) - 0.0345f * ex;
    float dadr_hk = 0.028f - 0.0345f * ex_hk;

    float af = -0.05f + 2.7f * hmi - 5.5f * hmi * hmi + 3.0f * hmi * hmi * hmi;
    float af_hmi = 2.7f - 11.0f * hmi + 9.0f * hmi * hmi;
    float af_hk = af_hmi * hmi_hk;

    float base = af * dadr / th;
    ax    = base * rfac;
    ax_hk = (af_hk * dadr / th + af * dadr_hk / th) * rfac + base * rfac_hk;
    ax_th = -ax / th;
    ax_rt = base * rfac_rt;
}

inline void dampl2(float hk, float th, float rt, float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    constexpr float dgr = 0.08f;
    constexpr float hk1 = 3.8f, hk2 = 4.2f;
    float hmi = 1.0f / (hk - 1.0f);
    float hmi_hk = -hmi * hmi;
    float aa = 2.492f * std::pow(hmi, 0.43f);
    float aa_hk = (aa / hmi) * 0.43f * hmi_hk;
    float bb = std::tanh(14.0f * hmi - 9.24f);
    float bb_hk = (1.0f - bb * bb) * 14.0f * hmi_hk;
    float grc = aa + 0.7f * (bb + 1.0f);
    float grc_hk = aa_hk + 0.7f * bb_hk;
    float gr = std::log10(rt);
    float gr_rt = 1.0f / (2.3025851f * rt);

    if (gr < grc - dgr) {
        ax = ax_hk = ax_th = ax_rt = 0.0f;
    } else {
        float rnorm = (gr - (grc - dgr)) / (2.0f * dgr);
        float rn_hk = -grc_hk / (2.0f * dgr);
        float rn_rt = gr_rt / (2.0f * dgr);
        float rfac, rfac_hk, rfac_rt;
        if (rnorm >= 1.0f) { rfac = 1.0f; rfac_hk = 0.0f; rfac_rt = 0.0f; }
        else {
            rfac = 3.0f * rnorm * rnorm - 2.0f * rnorm * rnorm * rnorm;
            float rfac_rn = 6.0f * rnorm - 6.0f * rnorm * rnorm;
            rfac_hk = rfac_rn * rn_hk;
            rfac_rt = rfac_rn * rn_rt;
        }
        float arg = 3.87f * hmi - 2.52f;
        float arg_hk = 3.87f * hmi_hk;
        float ex = std::exp(-arg * arg);
        float ex_hk = ex * (-2.0f * arg * arg_hk);
        float dadr = 0.028f * (hk - 1.0f) - 0.0345f * ex;
        float dadr_hk = 0.028f - 0.0345f * ex_hk;
        float brg = -20.0f * hmi;
        float ebrg = std::exp(brg);
        float af = -0.05f + 2.7f * hmi - 5.5f * hmi * hmi + 3.0f * hmi * hmi * hmi + 0.1f * ebrg;
        float af_hmi = 2.7f - 11.0f * hmi + 9.0f * hmi * hmi - 2.0f * ebrg;
        float af_hk = af_hmi * hmi_hk;
        float base = af * dadr / th;
        ax = base * rfac;
        ax_hk = (af_hk * dadr / th + af * dadr_hk / th) * rfac + base * rfac_hk;
        ax_th = -ax / th;
        ax_rt = base * rfac_rt;
    }

    if (hk < hk1) return;
    float hnorm = (hk - hk1) / (hk2 - hk1);
    float hn_hk = 1.0f / (hk2 - hk1);
    float hfac = (hnorm >= 1.0f) ? 1.0f : (3.0f * hnorm * hnorm - 2.0f * hnorm * hnorm * hnorm);
    float hf_hk = (hnorm >= 1.0f) ? 0.0f : ((6.0f * hnorm - 6.0f * hnorm * hnorm) * hn_hk);

    float ax1 = ax, ax1_hk = ax_hk, ax1_th = ax_th, ax1_rt = ax_rt;
    float gr0 = 0.30f + 0.35f * std::exp(-0.15f * (hk - 5.0f));
    float gr0_hk = -0.35f * std::exp(-0.15f * (hk - 5.0f)) * 0.15f;
    float tnr = std::tanh(1.2f * (gr - gr0));
    float tnr_rt =  (1.0f - tnr * tnr) * 1.2f * gr_rt;
    float tnr_hk = -(1.0f - tnr * tnr) * 1.2f * gr0_hk;
    float ax2 = (0.086f * tnr - 0.25f / std::pow(hk - 1.0f, 1.5f)) / th;
    float ax2_hk = (0.086f * tnr_hk + 1.5f * 0.25f / std::pow(hk - 1.0f, 2.5f)) / th;
    float ax2_rt = (0.086f * tnr_rt) / th;
    float ax2_th = -ax2 / th;
    if (ax2 < 0.0f) { ax2 = ax2_hk = ax2_rt = ax2_th = 0.0f; }

    ax    = hfac * ax2    + (1.0f - hfac) * ax1;
    ax_hk = hfac * ax2_hk + (1.0f - hfac) * ax1_hk + hf_hk * (ax2 - ax1);
    ax_rt = hfac * ax2_rt + (1.0f - hfac) * ax1_rt;
    ax_th = hfac * ax2_th + (1.0f - hfac) * ax1_th;
}

inline void axset(float hk1, float t1, float rt1, float a1,
                  float hk2, float t2, float rt2, float a2,
                  float acrit, int idampv,
                  float& ax, float& ax_hk1, float& ax_t1, float& ax_rt1, float& ax_a1,
                  float& ax_hk2, float& ax_t2, float& ax_rt2, float& ax_a2) {
    float ax1, ax1_hk1, ax1_t1, ax1_rt1;
    float ax2, ax2_hk2, ax2_t2, ax2_rt2;
    if (idampv == 0) {
        dampl(hk1, t1, rt1, ax1, ax1_hk1, ax1_t1, ax1_rt1);
        dampl(hk2, t2, rt2, ax2, ax2_hk2, ax2_t2, ax2_rt2);
    } else {
        dampl2(hk1, t1, rt1, ax1, ax1_hk1, ax1_t1, ax1_rt1);
        dampl2(hk2, t2, rt2, ax2, ax2_hk2, ax2_t2, ax2_rt2);
    }

    float axsq = 0.5f * (ax1 * ax1 + ax2 * ax2);
    float axa, axa_ax1, axa_ax2;
    if (axsq <= 0.0f) {
        axa = 0.0f; axa_ax1 = 0.0f; axa_ax2 = 0.0f;
    } else {
        axa = std::sqrt(axsq);
        axa_ax1 = 0.5f * ax1 / axa;
        axa_ax2 = 0.5f * ax2 / axa;
    }

    float arg = std::min(20.0f * (acrit - 0.5f * (a1 + a2)), 20.0f);
    float exn, exn_a1, exn_a2;
    if (arg <= 0.0f) {
        exn = 1.0f; exn_a1 = 0.0f; exn_a2 = 0.0f;
    } else {
        exn = std::exp(-arg);
        exn_a1 = 10.0f * exn;
        exn_a2 = 10.0f * exn;
    }

    float tsum = t1 + t2;
    float dax = exn * 0.002f / tsum;
    float dax_a1 = exn_a1 * 0.002f / tsum;
    float dax_a2 = exn_a2 * 0.002f / tsum;
    float dax_t1 = -dax / tsum;
    float dax_t2 = -dax / tsum;

    ax = axa + dax;
    ax_hk1 = axa_ax1 * ax1_hk1;
    ax_t1  = axa_ax1 * ax1_t1 + dax_t1;
    ax_rt1 = axa_ax1 * ax1_rt1;
    ax_a1  = dax_a1;

    ax_hk2 = axa_ax2 * ax2_hk2;
    ax_t2  = axa_ax2 * ax2_t2 + dax_t2;
    ax_rt2 = axa_ax2 * ax2_rt2;
    ax_a2  = dax_a2;
}

inline void blprv(BLContext& b, float xsi, float ami, float cti, float thi, float dsi, float dswaki, float uei) {
    auto& s2 = b.s2;
    s2.x = xsi;
    s2.ampl = ami;
    s2.s = cti;
    s2.t = thi;
    s2.d = dsi - dswaki;
    s2.dw = dswaki;

    float ur = uei / b.qinfbl;
    float ur2 = ur * ur;
    float den = 1.0f / (1.0f - b.tkbl * ur2);
    s2.u = uei * (1.0f - b.tkbl) * den;
    s2.u_uei = (1.0f + b.tkbl * (2.0f * s2.u * uei / (b.qinfbl * b.qinfbl) - 1.0f)) * den;
    s2.u_ms  = (s2.u * ur2 - uei) * b.tkbl_ms * den;
}

inline void blkin(BLContext& b) {
    auto& s2 = b.s2;
    float u2 = s2.u;
    float u2sq = u2 * u2;
    float herat = 1.0f - 0.5f * u2sq * b.hstinv;
    s2.m = u2sq * b.hstinv / (b.gm1bl * herat);
    float tr2 = 1.0f + 0.5f * b.gm1bl * s2.m;
    s2.m_u  = 2.0f * s2.m * tr2 / u2;
    s2.m_ms = u2sq * tr2 / (b.gm1bl * herat) * b.hstinv_ms;

    float trp = std::pow(tr2, -1.0f / b.gm1bl);
    s2.r    = b.rstbl * trp;
    s2.r_u  = -s2.r / tr2 * 0.5f * s2.m_u;
    s2.r_ms = -s2.r / tr2 * 0.5f * s2.m_ms + b.rstbl_ms * trp;

    s2.h   = s2.d / s2.t;
    s2.h_d = 1.0f / s2.t;
    s2.h_t = -s2.h / s2.t;

    float he_u2 = -u2 * b.hstinv;
    float he_ms = -0.5f * u2sq * b.hstinv_ms;

    s2.v = std::sqrt(herat * herat * herat) * (1.0f + b.hvrat) / (herat + b.hvrat) / b.reybl;
    float v2_he = s2.v * (1.5f / herat - 1.0f / (herat + b.hvrat));
    s2.v_u  = v2_he * he_u2;
    s2.v_ms = -s2.v / b.reybl * b.reybl_ms + v2_he * he_ms;
    s2.v_re = -s2.v / b.reybl * b.reybl_re;

    float hk_h, hk_m;
    hkin(s2.h, s2.m, s2.hk, hk_h, hk_m);
    s2.hk_u  = hk_m * s2.m_u;
    s2.hk_t  = hk_h * s2.h_t;
    s2.hk_d  = hk_h * s2.h_d;
    s2.hk_ms = hk_m * s2.m_ms;

    s2.rt    = s2.r * u2 * s2.t / s2.v;
    s2.rt_u  = s2.rt * (1.0f / u2 + s2.r_u / s2.r - s2.v_u / s2.v);
    s2.rt_t  = s2.rt / s2.t;
    s2.rt_ms = s2.rt * (s2.r_ms / s2.r - s2.v_ms / s2.v);
    s2.rt_re = s2.rt * (-s2.v_re / s2.v);
}

inline void blvar(BLContext& b, int ityp) {
    auto& s2 = b.s2;
    const auto& p = b.par;

    if (ityp == 3) s2.hk = std::max(s2.hk, 1.00005f);
    else           s2.hk = std::max(s2.hk, 1.05000f);

    float hc_hk, hc_m;
    hct(s2.hk, s2.m, s2.hc, hc_hk, hc_m);
    s2.hc_u  = hc_hk * s2.hk_u  + hc_m * s2.m_u;
    s2.hc_t  = hc_hk * s2.hk_t;
    s2.hc_d  = hc_hk * s2.hk_d;
    s2.hc_ms = hc_hk * s2.hk_ms + hc_m * s2.m_ms;

    float hs_hk, hs_rt, hs_m;
    if (ityp == 1) hsl(s2.hk, s2.rt, s2.m, s2.hs, hs_hk, hs_rt, hs_m);
    else           hst(s2.hk, s2.rt, s2.m, s2.hs, hs_hk, hs_rt, hs_m);
    s2.hs_u  = hs_hk * s2.hk_u  + hs_rt * s2.rt_u  + hs_m * s2.m_u;
    s2.hs_t  = hs_hk * s2.hk_t  + hs_rt * s2.rt_t;
    s2.hs_d  = hs_hk * s2.hk_d;
    s2.hs_ms = hs_hk * s2.hk_ms + hs_rt * s2.rt_ms + hs_m * s2.m_ms;
    s2.hs_re = hs_rt * s2.rt_re;

    // Normalized slip velocity Us
    float gb_h = p.gbcon * s2.h;
    s2.us     = 0.5f * s2.hs * (1.0f - (s2.hk - 1.0f) / gb_h);
    float us_hs = 0.5f * (1.0f - (s2.hk - 1.0f) / gb_h);
    float us_hk = 0.5f * s2.hs * (-1.0f / gb_h);
    float us_h  = 0.5f * s2.hs * (s2.hk - 1.0f) / (gb_h * s2.h);

    s2.us_u  = us_hs * s2.hs_u  + us_hk * s2.hk_u;
    s2.us_t  = us_hs * s2.hs_t  + us_hk * s2.hk_t  + us_h * s2.h_t;
    s2.us_d  = us_hs * s2.hs_d  + us_hk * s2.hk_d  + us_h * s2.h_d;
    s2.us_ms = us_hs * s2.hs_ms + us_hk * s2.hk_ms;
    s2.us_re = us_hs * s2.hs_re;

    if (ityp <= 2 && s2.us > 0.95f) {
        s2.us = 0.98f;
        s2.us_u = s2.us_t = s2.us_d = s2.us_ms = s2.us_re = 0.0f;
    }
    if (ityp == 3 && s2.us > 0.99995f) {
        s2.us = 0.99995f;
        s2.us_u = s2.us_t = s2.us_d = s2.us_ms = s2.us_re = 0.0f;
    }

    // Equilibrium wake shear coeff sqrt(Ctau_eq)
    float hkc = s2.hk - 1.0f;
    float hkc_hk = 1.0f, hkc_rt = 0.0f;
    if (ityp == 2) {
        hkc = s2.hk - 1.0f - p.gccon / s2.rt;
        hkc_hk = 1.0f;
        hkc_rt = p.gccon / (s2.rt * s2.rt);
        if (hkc < 0.01f) {
            hkc = 0.01f; hkc_hk = 0.0f; hkc_rt = 0.0f;
        }
    }

    float hkb = s2.hk - 1.0f;
    float usb = 1.0f - s2.us;
    float denom = usb * s2.h * s2.hk * s2.hk;
    float cq2_sq = p.ctcon * s2.hs * hkb * hkc * hkc / denom;
    s2.cq = std::sqrt(cq2_sq);
    float half_inv_cq = 0.5f / s2.cq;
    float cq_hs = (p.ctcon * hkb * hkc * hkc / denom) * half_inv_cq;
    float cq_us = (cq2_sq / usb) * half_inv_cq;
    float cq_hk = (p.ctcon * s2.hs * hkc * hkc / denom
                - 2.0f * cq2_sq / s2.hk
                + 2.0f * p.ctcon * s2.hs * hkb * hkc / denom * hkc_hk) * half_inv_cq;
    float cq_rt = (2.0f * p.ctcon * s2.hs * hkb * hkc / denom * hkc_rt) * half_inv_cq;
    float cq_h  = (-cq2_sq / s2.h) * half_inv_cq;

    s2.cq_u  = cq_hs * s2.hs_u  + cq_us * s2.us_u  + cq_hk * s2.hk_u  + cq_rt * s2.rt_u;
    s2.cq_t  = cq_hs * s2.hs_t  + cq_us * s2.us_t  + cq_hk * s2.hk_t  + cq_h * s2.h_t + cq_rt * s2.rt_t;
    s2.cq_d  = cq_hs * s2.hs_d  + cq_us * s2.us_d  + cq_hk * s2.hk_d  + cq_h * s2.h_d;
    s2.cq_ms = cq_hs * s2.hs_ms + cq_us * s2.us_ms + cq_hk * s2.hk_ms + cq_rt * s2.rt_ms;
    s2.cq_re = cq_hs * s2.hs_re + cq_us * s2.us_re + cq_rt * s2.rt_re;

    // Skin friction Cf
    float cf_hk = 0, cf_rt = 0, cf_m = 0;
    float cf2t = 0, cf2t_hk = 0, cf2t_rt = 0, cf2t_m = 0;
    if (ityp == 3) {
        s2.cf = 0.0f;
    } else if (ityp == 1) {
        cfl(s2.hk, s2.rt, s2.m, s2.cf, cf_hk, cf_rt, cf_m);
    } else {
        cft(s2.hk, s2.rt, s2.m, p.cffac, s2.cf, cf_hk, cf_rt, cf_m);
        cf2t = s2.cf; cf2t_hk = cf_hk; cf2t_rt = cf_rt; cf2t_m = cf_m;
        float cf2l, cf2l_hk, cf2l_rt, cf2l_m;
        cfl(s2.hk, s2.rt, s2.m, cf2l, cf2l_hk, cf2l_rt, cf2l_m);
        if (cf2l > s2.cf) {
            s2.cf = cf2l; cf_hk = cf2l_hk; cf_rt = cf2l_rt; cf_m = cf2l_m;
        }
    }
    s2.cf_u  = cf_hk * s2.hk_u  + cf_rt * s2.rt_u  + cf_m * s2.m_u;
    s2.cf_t  = cf_hk * s2.hk_t  + cf_rt * s2.rt_t;
    s2.cf_d  = cf_hk * s2.hk_d;
    s2.cf_ms = cf_hk * s2.hk_ms + cf_rt * s2.rt_ms + cf_m * s2.m_ms;
    s2.cf_re = cf_rt * s2.rt_re;

    // Dissipation DI = 2 CD / H*
    if (ityp == 1) {
        float di_hk, di_rt;
        dil(s2.hk, s2.rt, s2.di, di_hk, di_rt);
        s2.di_u  = di_hk * s2.hk_u  + di_rt * s2.rt_u;
        s2.di_t  = di_hk * s2.hk_t  + di_rt * s2.rt_t;
        s2.di_d  = di_hk * s2.hk_d;
        s2.di_s  = 0.0f;
        s2.di_ms = di_hk * s2.hk_ms + di_rt * s2.rt_ms;
        s2.di_re = di_rt * s2.rt_re;
    } else if (ityp == 2) {
        float cf2t_u  = cf2t_hk * s2.hk_u  + cf2t_rt * s2.rt_u  + cf2t_m * s2.m_u;
        float cf2t_t  = cf2t_hk * s2.hk_t  + cf2t_rt * s2.rt_t;
        float cf2t_d  = cf2t_hk * s2.hk_d;
        float cf2t_ms = cf2t_hk * s2.hk_ms + cf2t_rt * s2.rt_ms + cf2t_m * s2.m_ms;
        float cf2t_re = cf2t_rt * s2.rt_re;

        s2.di = (0.5f * cf2t * s2.us) * 2.0f / s2.hs;
        float di_hs  = -(0.5f * cf2t * s2.us) * 2.0f / (s2.hs * s2.hs);
        float di_us  =  (0.5f * cf2t        ) * 2.0f / s2.hs;
        float di_cft =  (0.5f * s2.us       ) * 2.0f / s2.hs;

        s2.di_s  = 0.0f;
        s2.di_u  = di_hs * s2.hs_u  + di_us * s2.us_u  + di_cft * cf2t_u;
        s2.di_t  = di_hs * s2.hs_t  + di_us * s2.us_t  + di_cft * cf2t_t;
        s2.di_d  = di_hs * s2.hs_d  + di_us * s2.us_d  + di_cft * cf2t_d;
        s2.di_ms = di_hs * s2.hs_ms + di_us * s2.us_ms + di_cft * cf2t_ms;
        s2.di_re = di_hs * s2.hs_re + di_us * s2.us_re + di_cft * cf2t_re;

        float grt = std::log(s2.rt);
        float hmin = 1.0f + 2.1f / grt;
        float hm_rt = -(2.1f / (grt * grt)) / s2.rt;
        float fl = (s2.hk - 1.0f) / (hmin - 1.0f);
        float fl_hk = 1.0f / (hmin - 1.0f);
        float fl_rt = (-fl / (hmin - 1.0f)) * hm_rt;
        float tfl = std::tanh(fl);
        float dfac = 0.5f + 0.5f * tfl;
        float df_fl = 0.5f * (1.0f - tfl * tfl);
        float df_hk = df_fl * fl_hk;
        float df_rt = df_fl * fl_rt;

        s2.di_s  *= dfac;
        s2.di_u   = s2.di_u  * dfac + s2.di * (df_hk * s2.hk_u  + df_rt * s2.rt_u);
        s2.di_t   = s2.di_t  * dfac + s2.di * (df_hk * s2.hk_t  + df_rt * s2.rt_t);
        s2.di_d   = s2.di_d  * dfac + s2.di * (df_hk * s2.hk_d);
        s2.di_ms  = s2.di_ms * dfac + s2.di * (df_hk * s2.hk_ms + df_rt * s2.rt_ms);
        s2.di_re  = s2.di_re * dfac + s2.di * (                   df_rt * s2.rt_re);
        s2.di    *= dfac;
    } else {
        s2.di = s2.di_s = s2.di_u = s2.di_t = s2.di_d = s2.di_ms = s2.di_re = 0.0f;
    }

    if (ityp != 1) {
        float dd = s2.s * s2.s * (0.995f - s2.us) * 2.0f / s2.hs;
        float dd_hs = -dd / s2.hs;
        float dd_us = -s2.s * s2.s * 2.0f / s2.hs;
        float dd_s  =  s2.s * 2.0f * (0.995f - s2.us) * 2.0f / s2.hs;

        s2.di    += dd;
        s2.di_s   = dd_s;
        s2.di_u  += dd_hs * s2.hs_u  + dd_us * s2.us_u;
        s2.di_t  += dd_hs * s2.hs_t  + dd_us * s2.us_t;
        s2.di_d  += dd_hs * s2.hs_d  + dd_us * s2.us_d;
        s2.di_ms += dd_hs * s2.hs_ms + dd_us * s2.us_ms;
        s2.di_re += dd_hs * s2.hs_re + dd_us * s2.us_re;

        float dd2 = 0.15f * (0.995f - s2.us) * (0.995f - s2.us) / s2.rt * 2.0f / s2.hs;
        float dd2_us = -0.15f * (0.995f - s2.us) * 2.0f / s2.rt * 2.0f / s2.hs;
        float dd2_hs = -dd2 / s2.hs;
        float dd2_rt = -dd2 / s2.rt;

        s2.di    += dd2;
        s2.di_u  += dd2_hs * s2.hs_u  + dd2_us * s2.us_u  + dd2_rt * s2.rt_u;
        s2.di_t  += dd2_hs * s2.hs_t  + dd2_us * s2.us_t  + dd2_rt * s2.rt_t;
        s2.di_d  += dd2_hs * s2.hs_d  + dd2_us * s2.us_d;
        s2.di_ms += dd2_hs * s2.hs_ms + dd2_us * s2.us_ms + dd2_rt * s2.rt_ms;
        s2.di_re += dd2_hs * s2.hs_re + dd2_us * s2.us_re + dd2_rt * s2.rt_re;
    }

    if (ityp == 2) {
        float di2l, di2l_hk, di2l_rt;
        dil(s2.hk, s2.rt, di2l, di2l_hk, di2l_rt);
        if (di2l > s2.di) {
            s2.di = di2l; s2.di_s = 0.0f;
            s2.di_u  = di2l_hk * s2.hk_u  + di2l_rt * s2.rt_u;
            s2.di_t  = di2l_hk * s2.hk_t  + di2l_rt * s2.rt_t;
            s2.di_d  = di2l_hk * s2.hk_d;
            s2.di_ms = di2l_hk * s2.hk_ms + di2l_rt * s2.rt_ms;
            s2.di_re = di2l_rt * s2.rt_re;
        }
    }
    if (ityp == 3) {
        float di2l, di2l_hk, di2l_rt;
        dilw(s2.hk, s2.rt, di2l, di2l_hk, di2l_rt);
        if (di2l > s2.di) {
            s2.di = di2l; s2.di_s = 0.0f;
            s2.di_u  = di2l_hk * s2.hk_u  + di2l_rt * s2.rt_u;
            s2.di_t  = di2l_hk * s2.hk_t  + di2l_rt * s2.rt_t;
            s2.di_d  = di2l_hk * s2.hk_d;
            s2.di_ms = di2l_hk * s2.hk_ms + di2l_rt * s2.rt_ms;
            s2.di_re = di2l_rt * s2.rt_re;
        }
        s2.di *= 2.0f; s2.di_s *= 2.0f; s2.di_u *= 2.0f;
        s2.di_t *= 2.0f; s2.di_d *= 2.0f; s2.di_ms *= 2.0f; s2.di_re *= 2.0f;
    }

    // BL thickness Delta
    float hm1 = s2.hk - 1.0f;
    s2.de = (3.15f + 1.72f / hm1) * s2.t + s2.d;
    float de_hk = (-1.72f / (hm1 * hm1)) * s2.t;
    s2.de_u  = de_hk * s2.hk_u;
    s2.de_t  = de_hk * s2.hk_t + (3.15f + 1.72f / hm1);
    s2.de_d  = de_hk * s2.hk_d + 1.0f;
    s2.de_ms = de_hk * s2.hk_ms;

    constexpr float hdmax = 12.0f;
    if (s2.de > hdmax * s2.t) {
        s2.de = hdmax * s2.t;
        s2.de_u = 0.0f; s2.de_t = hdmax; s2.de_d = 0.0f; s2.de_ms = 0.0f;
    }
}

inline void blmid(BLContext& b, int ityp) {
    auto& s1 = b.s1;
    const auto& s2 = b.s2;
    if (b.simi) {
        s1.hk = s2.hk; s1.hk_t = s2.hk_t; s1.hk_d = s2.hk_d; s1.hk_u = s2.hk_u; s1.hk_ms = s2.hk_ms;
        s1.rt = s2.rt; s1.rt_t = s2.rt_t; s1.rt_u = s2.rt_u; s1.rt_ms = s2.rt_ms; s1.rt_re = s2.rt_re;
        s1.m  = s2.m;  s1.m_u  = s2.m_u;  s1.m_ms = s2.m_ms;
    }
    float hka = 0.5f * (s1.hk + s2.hk);
    float rta = 0.5f * (s1.rt + s2.rt);
    float ma  = 0.5f * (s1.m  + s2.m);

    float cfm_hka = 0, cfm_rta = 0, cfm_ma = 0;
    if (ityp == 3) {
        b.cfm = 0.0f;
    } else if (ityp == 1) {
        cfl(hka, rta, ma, b.cfm, cfm_hka, cfm_rta, cfm_ma);
    } else {
        cft(hka, rta, ma, b.par.cffac, b.cfm, cfm_hka, cfm_rta, cfm_ma);
        float cfml, cfml_hka, cfml_rta, cfml_ma;
        cfl(hka, rta, ma, cfml, cfml_hka, cfml_rta, cfml_ma);
        if (cfml > b.cfm) {
            b.cfm = cfml; cfm_hka = cfml_hka; cfm_rta = cfml_rta; cfm_ma = cfml_ma;
        }
    }
    b.cfm_u1 = 0.5f * (cfm_hka * s1.hk_u + cfm_ma * s1.m_u + cfm_rta * s1.rt_u);
    b.cfm_t1 = 0.5f * (cfm_hka * s1.hk_t + cfm_rta * s1.rt_t);
    b.cfm_d1 = 0.5f * (cfm_hka * s1.hk_d);
    b.cfm_u2 = 0.5f * (cfm_hka * s2.hk_u + cfm_ma * s2.m_u + cfm_rta * s2.rt_u);
    b.cfm_t2 = 0.5f * (cfm_hka * s2.hk_t + cfm_rta * s2.rt_t);
    b.cfm_d2 = 0.5f * (cfm_hka * s2.hk_d);
    b.cfm_ms = 0.5f * (cfm_hka * s1.hk_ms + cfm_ma * s1.m_ms + cfm_rta * s1.rt_ms
                     + cfm_hka * s2.hk_ms + cfm_ma * s2.m_ms + cfm_rta * s2.rt_ms);
    b.cfm_re = 0.5f * (cfm_rta * s1.rt_re + cfm_rta * s2.rt_re);
}

inline void trchek2(BLContext& b) {
    constexpr float daeps = 5.0e-5f;
    BLStation c2sav = b.s2;
    auto& s1 = b.s1;
    auto& s2 = b.s2;

    float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at;
    axset(s1.hk, s1.t, s1.rt, s1.ampl,
          s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
          ax, ax_hk1, ax_t1, ax_rt1, ax_a1,
          ax_hkt, ax_tt, ax_rtt, ax_at);
    s2.ampl = s1.ampl + ax * (s2.x - s1.x);

    float wf1 = 0, wf1_a1 = 0, wf1_a2 = 0, wf1_x1 = 0, wf1_x2 = 0;
    float wf2 = 0, wf2_a1 = 0, wf2_a2 = 0, wf2_x1 = 0, wf2_x2 = 0, wf2_xf = 0;
    float amplt = 0, amplt_a2 = 0;
    float xt_a2 = 0, tt_a2 = 0, dt_a2 = 0, ut_a2 = 0;
    float hkt = 0, hkt_tt = 0, hkt_dt = 0, hkt_ut = 0, hkt_ms = 0;
    float rtt = 0, rtt_tt = 0, rtt_ut = 0, rtt_ms = 0, rtt_re = 0;

    for (int itam = 1; itam <= 30; ++itam) {
        float sfa, sfa_a1, sfa_a2;
        if (s2.ampl <= b.amcrit) {
            amplt = s2.ampl; amplt_a2 = 1.0f;
            sfa = 1.0f; sfa_a1 = 0.0f; sfa_a2 = 0.0f;
        } else {
            amplt = b.amcrit; amplt_a2 = 0.0f;
            float da = s2.ampl - s1.ampl;
            sfa = (amplt - s1.ampl) / da;
            sfa_a1 = (sfa - 1.0f) / da;
            sfa_a2 = (-sfa) / da;
        }
        float sfx, sfx_x1, sfx_x2, sfx_xf;
        if (b.xiforc < s2.x) {
            float dx = s2.x - s1.x;
            sfx = (b.xiforc - s1.x) / dx;
            sfx_x1 = (sfx - 1.0f) / dx;
            sfx_x2 = (-sfx) / dx;
            sfx_xf = 1.0f / dx;
        } else {
            sfx = 1.0f; sfx_x1 = sfx_x2 = sfx_xf = 0.0f;
        }
        if (sfa < sfx) {
            wf2 = sfa; wf2_a1 = sfa_a1; wf2_a2 = sfa_a2; wf2_x1 = wf2_x2 = wf2_xf = 0.0f;
        } else {
            wf2 = sfx; wf2_a1 = wf2_a2 = 0.0f; wf2_x1 = sfx_x1; wf2_x2 = sfx_x2; wf2_xf = sfx_xf;
        }
        wf1 = 1.0f - wf2;
        wf1_a1 = -wf2_a1; wf1_a2 = -wf2_a2;
        wf1_x1 = -wf2_x1; wf1_x2 = -wf2_x2;
        (void)wf2_xf;

        b.xt = s1.x * wf1 + s2.x * wf2;
        float tt = s1.t * wf1 + s2.t * wf2;
        float dt = s1.d * wf1 + s2.d * wf2;
        float ut = s1.u * wf1 + s2.u * wf2;

        xt_a2 = s1.x * wf1_a2 + s2.x * wf2_a2;
        tt_a2 = s1.t * wf1_a2 + s2.t * wf2_a2;
        dt_a2 = s1.d * wf1_a2 + s2.d * wf2_a2;
        ut_a2 = s1.u * wf1_a2 + s2.u * wf2_a2;

        float amsave = s2.ampl;
        s2.x = b.xt; s2.t = tt; s2.d = dt; s2.u = ut;
        blkin(b);
        hkt = s2.hk; hkt_tt = s2.hk_t; hkt_dt = s2.hk_d; hkt_ut = s2.hk_u; hkt_ms = s2.hk_ms;
        rtt = s2.rt; rtt_tt = s2.rt_t; rtt_ut = s2.rt_u; rtt_ms = s2.rt_ms; rtt_re = s2.rt_re;
        s2 = c2sav;
        s2.ampl = amsave;

        axset(s1.hk, s1.t, s1.rt, s1.ampl,
              hkt, tt, rtt, amplt, b.amcrit, b.idampv,
              ax, ax_hk1, ax_t1, ax_rt1, ax_a1,
              ax_hkt, ax_tt, ax_rtt, ax_at);
        if (ax <= 0.0f) break;

        float ax_a2 = (ax_hkt * hkt_tt + ax_tt + ax_rtt * rtt_tt) * tt_a2
                    + (ax_hkt * hkt_dt) * dt_a2
                    + (ax_hkt * hkt_ut + ax_rtt * rtt_ut) * ut_a2
                    + ax_at * amplt_a2;

        float res = s2.ampl - s1.ampl - ax * (s2.x - s1.x);
        float res_a2 = 1.0f - ax_a2 * (s2.x - s1.x);
        float da2 = -res / res_a2;

        float rlx = 1.0f;
        float dxt = xt_a2 * da2;
        if (rlx * std::fabs(dxt / (s2.x - s1.x)) > 0.05f) rlx = 0.05f * std::fabs((s2.x - s1.x) / dxt);
        if (rlx * std::fabs(da2) > 1.0f) rlx = 1.0f / std::fabs(da2);

        if (std::fabs(da2) < daeps) break;

        if ((s2.ampl > b.amcrit && s2.ampl + rlx * da2 < b.amcrit) ||
            (s2.ampl < b.amcrit && s2.ampl + rlx * da2 > b.amcrit)) {
            s2.ampl = b.amcrit;
        } else {
            s2.ampl += rlx * da2;
        }
    }

    b.trfree = (s2.ampl >= b.amcrit);
    b.trforc = (b.xiforc > s1.x && b.xiforc <= s2.x);
    b.tran = (b.trforc || b.trfree);
    if (!b.tran) return;

    if (b.trfree && b.trforc) {
        b.trforc = (b.xiforc < b.xt);
        b.trfree = (b.xiforc >= b.xt);
    }

    if (b.trforc) {
        b.xt = b.xiforc;
        b.xt_a1 = b.xt_x1 = b.xt_t1 = b.xt_d1 = b.xt_u1 = 0.0f;
        b.xt_x2 = b.xt_t2 = b.xt_d2 = b.xt_u2 = 0.0f;
        b.xt_ms = b.xt_re = 0.0f;
        b.xt_xf = 1.0f;
        return;
    }

    b.xt_x1 = wf1;
    float tt_t1 = wf1, dt_d1 = wf1, ut_u1 = wf1;
    b.xt_x2 = wf2;
    float tt_t2 = wf2, dt_d2 = wf2, ut_u2 = wf2;

    b.xt_a1 = s1.x * wf1_a1 + s2.x * wf2_a1;
    float tt_a1 = s1.t * wf1_a1 + s2.t * wf2_a1;
    float dt_a1 = s1.d * wf1_a1 + s2.d * wf2_a1;
    float ut_a1 = s1.u * wf1_a1 + s2.u * wf2_a1;

    b.xt_x1 += s1.x * wf1_x1 + s2.x * wf2_x1;
    float tt_x1 = s1.t * wf1_x1 + s2.t * wf2_x1;
    float dt_x1 = s1.d * wf1_x1 + s2.d * wf2_x1;
    float ut_x1 = s1.u * wf1_x1 + s2.u * wf2_x1;

    b.xt_x2 += s1.x * wf1_x2 + s2.x * wf2_x2;
    float tt_x2 = s1.t * wf1_x2 + s2.t * wf2_x2;
    float dt_x2 = s1.d * wf1_x2 + s2.d * wf2_x2;
    float ut_x2 = s1.u * wf1_x2 + s2.u * wf2_x2;

    float c_tt = ax_hkt * hkt_tt + ax_tt + ax_rtt * rtt_tt;
    float c_dt = ax_hkt * hkt_dt;
    float c_ut = ax_hkt * hkt_ut + ax_rtt * rtt_ut;

    float ax_t1_tot = ax_hk1 * s1.hk_t + ax_t1 + ax_rt1 * s1.rt_t + c_tt * tt_t1;
    float ax_d1_tot = ax_hk1 * s1.hk_d + c_dt * dt_d1;
    float ax_u1_tot = ax_hk1 * s1.hk_u + ax_rt1 * s1.rt_u + c_ut * ut_u1;
    float ax_a1_tot = ax_a1 + c_tt * tt_a1 + c_dt * dt_a1 + c_ut * ut_a1;
    float ax_x1_tot = c_tt * tt_x1 + c_dt * dt_x1 + c_ut * ut_x1;

    float ax_t2_tot = c_tt * tt_t2;
    float ax_d2_tot = c_dt * dt_d2;
    float ax_u2_tot = c_ut * ut_u2;
    float ax_a2_tot = ax_at * amplt_a2 + c_tt * tt_a2 + c_dt * dt_a2 + c_ut * ut_a2;
    float ax_x2_tot = c_tt * tt_x2 + c_dt * dt_x2 + c_ut * ut_x2;

    float ax_ms_tot = ax_hkt * hkt_ms + ax_rtt * rtt_ms + ax_hk1 * s1.hk_ms + ax_rt1 * s1.rt_ms;
    float ax_re_tot = ax_rtt * rtt_re + ax_rt1 * s1.rt_re;

    float z_ax = -(s2.x - s1.x);
    float z_a1 = z_ax * ax_a1_tot - 1.0f;
    float z_t1 = z_ax * ax_t1_tot;
    float z_d1 = z_ax * ax_d1_tot;
    float z_u1 = z_ax * ax_u1_tot;
    float z_x1 = z_ax * ax_x1_tot + ax;
    float z_a2 = z_ax * ax_a2_tot + 1.0f;
    float z_t2 = z_ax * ax_t2_tot;
    float z_d2 = z_ax * ax_d2_tot;
    float z_u2 = z_ax * ax_u2_tot;
    float z_x2 = z_ax * ax_x2_tot - ax;
    float z_ms = z_ax * ax_ms_tot;
    float z_re = z_ax * ax_re_tot;

    float fac = xt_a2 / z_a2;
    b.xt_a1 -= fac * z_a1;
    b.xt_t1  = -fac * z_t1;
    b.xt_d1  = -fac * z_d1;
    b.xt_u1  = -fac * z_u1;
    b.xt_x1 -= fac * z_x1;
    b.xt_t2  = -fac * z_t2;
    b.xt_d2  = -fac * z_d2;
    b.xt_u2  = -fac * z_u2;
    b.xt_x2 -= fac * z_x2;
    b.xt_ms  = -fac * z_ms;
    b.xt_re  = -fac * z_re;
    b.xt_xf  = 0.0f;
}

inline void bldif(BLContext& b, int ityp) {
    const auto& s1 = b.s1;
    const auto& s2 = b.s2;
    const auto& p  = b.par;

    float xlog, ulog, tlog, hlog, ddlog;
    if (ityp == 0) {
        xlog = 1.0f; ulog = b.bule; tlog = 0.5f * (1.0f - b.bule); hlog = 0.0f; ddlog = 0.0f;
    } else {
        xlog = std::log(s2.x / s1.x);
        ulog = std::log(s2.u / s1.u);
        tlog = std::log(s2.t / s1.t);
        hlog = std::log(s2.hs / s1.hs);
        ddlog = 1.0f;
    }

    for (int k = 1; k <= 4; ++k) {
        b.vsrez[k] = b.vsm[k] = b.vsr[k] = b.vsx[k] = 0.0f;
        for (int l = 1; l <= 5; ++l) {
            b.vs1[k][l] = 0.0f;
            b.vs2[k][l] = 0.0f;
        }
    }

    const float hupwt = 1.0f;
    float hdcon = (ityp == 3 ? 1.0f : 5.0f) * hupwt / (s2.hk * s2.hk);
    float hd_hk1 = 0.0f;
    float hd_hk2 = -hdcon * 2.0f / s2.hk;

    float arg = std::fabs((s2.hk - 1.0f) / (s1.hk - 1.0f));
    float hl = std::log(arg);
    float hl_hk1 = -1.0f / (s1.hk - 1.0f);
    float hl_hk2 =  1.0f / (s2.hk - 1.0f);

    float hlsq = std::min(hl * hl, 15.0f);
    float ehh = std::exp(-hlsq * hdcon);
    float upw = 1.0f - 0.5f * ehh;
    float upw_hl = ehh * hl * hdcon;
    float upw_hd = 0.5f * ehh * hlsq;
    float upw_hk1 = upw_hl * hl_hk1 + upw_hd * hd_hk1;
    float upw_hk2 = upw_hl * hl_hk2 + upw_hd * hd_hk2;

    float upw_u1 = upw_hk1 * s1.hk_u, upw_t1 = upw_hk1 * s1.hk_t, upw_d1 = upw_hk1 * s1.hk_d;
    float upw_u2 = upw_hk2 * s2.hk_u, upw_t2 = upw_hk2 * s2.hk_t, upw_d2 = upw_hk2 * s2.hk_d;
    float upw_ms = upw_hk1 * s1.hk_ms + upw_hk2 * s2.hk_ms;

    // Equation 1: amplification or shear lag
    if (ityp == 0) {
        b.vs2[1][1] = 1.0f;
        b.vsr[1] = 0.0f;
        b.vsrez[1] = -s2.ampl;
    } else if (ityp == 1) {
        float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hk2, ax_t2, ax_rt2, ax_a2;
        axset(s1.hk, s1.t, s1.rt, s1.ampl,
              s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
              ax, ax_hk1, ax_t1, ax_rt1, ax_a1,
              ax_hk2, ax_t2, ax_rt2, ax_a2);
        float rezc = s2.ampl - s1.ampl - ax * (s2.x - s1.x);
        float z_ax = -(s2.x - s1.x);
        b.vs1[1][1] = z_ax * ax_a1 - 1.0f;
        b.vs1[1][2] = z_ax * (ax_hk1 * s1.hk_t + ax_t1 + ax_rt1 * s1.rt_t);
        b.vs1[1][3] = z_ax * (ax_hk1 * s1.hk_d);
        b.vs1[1][4] = z_ax * (ax_hk1 * s1.hk_u + ax_rt1 * s1.rt_u);
        b.vs1[1][5] = ax;
        b.vs2[1][1] = z_ax * ax_a2 + 1.0f;
        b.vs2[1][2] = z_ax * (ax_hk2 * s2.hk_t + ax_t2 + ax_rt2 * s2.rt_t);
        b.vs2[1][3] = z_ax * (ax_hk2 * s2.hk_d);
        b.vs2[1][4] = z_ax * (ax_hk2 * s2.hk_u + ax_rt2 * s2.rt_u);
        b.vs2[1][5] = -ax;
        b.vsm[1] = z_ax * (ax_hk1 * s1.hk_ms + ax_rt1 * s1.rt_ms + ax_hk2 * s2.hk_ms + ax_rt2 * s2.rt_ms);
        b.vsr[1] = z_ax * (ax_rt1 * s1.rt_re + ax_rt2 * s2.rt_re);
        b.vsx[1] = 0.0f;
        b.vsrez[1] = -rezc;
    } else {
        float sa  = (1.0f - upw) * s1.s  + upw * s2.s;
        float cqa = (1.0f - upw) * s1.cq + upw * s2.cq;
        float cfa = (1.0f - upw) * s1.cf + upw * s2.cf;
        float hka = (1.0f - upw) * s1.hk + upw * s2.hk;

        float usa = 0.5f * (s1.us + s2.us);
        float rta = 0.5f * (s1.rt + s2.rt);
        float dea = 0.5f * (s1.de + s2.de);
        float da  = 0.5f * (s1.d  + s2.d);

        float ald = (ityp == 3) ? p.dlcon : 1.0f;
        float hkc, hkc_hka, hkc_rta;
        if (ityp == 2) {
            hkc = hka - 1.0f - p.gccon / rta;
            hkc_hka = 1.0f;
            hkc_rta = p.gccon / (rta * rta);
            if (hkc < 0.01f) { hkc = 0.01f; hkc_hka = 0.0f; hkc_rta = 0.0f; }
        } else {
            hkc = hka - 1.0f; hkc_hka = 1.0f; hkc_rta = 0.0f;
        }

        float hr = hkc / (p.gacon * ald * hka);
        float hr_hka = hkc_hka / (p.gacon * ald * hka) - hr / hka;
        float hr_rta = hkc_rta / (p.gacon * ald * hka);

        float inv_gbda = 1.0f / (p.gbcon * da);
        float uq = (0.5f * cfa - hr * hr) * inv_gbda;
        float uq_hka = -2.0f * hr * hr_hka * inv_gbda;
        float uq_rta = -2.0f * hr * hr_rta * inv_gbda;
        float uq_cfa = 0.5f * inv_gbda;
        float uq_da  = -uq / da;

        float scc = p.sccon * 1.333f / (1.0f + usa);
        float scc_usa = -scc / (1.0f + usa);

        float slog = std::log(s2.s / s1.s);
        float dxi = s2.x - s1.x;

        float rezc = scc * (cqa - sa * ald) * dxi - dea * 2.0f * slog + dea * 2.0f * (uq * dxi - ulog) * p.duxcon;

        float z_cfa = dea * 2.0f * uq_cfa * dxi * p.duxcon;
        float z_hka = dea * 2.0f * uq_hka * dxi * p.duxcon;
        float z_rta = dea * 2.0f * uq_rta * dxi * p.duxcon; // Note: in XFOIL 6.99 UQ_RTA is not used in Z_*, wait: check lines 1781-1839!
        (void)z_rta; // Wait: verify! In xblsys.f lines 1781-1839, UQ_RTA is NOT included in Z_*! Match XFOIL 6.99!
        float z_da  = dea * 2.0f * uq_da  * dxi * p.duxcon;
        float z_sl  = -dea * 2.0f;
        float z_ul  = -dea * 2.0f * p.duxcon;
        float z_dxi = scc * (cqa - sa * ald) + dea * 2.0f * uq * p.duxcon;
        float z_usa = scc_usa * (cqa - sa * ald) * dxi;
        float z_cqa = scc * dxi;
        float z_sa  = -scc * dxi * ald;
        float z_dea = 2.0f * ((uq * dxi - ulog) * p.duxcon - slog);

        float z_upw = z_cqa * (s2.cq - s1.cq) + z_sa * (s2.s - s1.s)
                    + z_cfa * (s2.cf - s1.cf) + z_hka * (s2.hk - s1.hk);
        float z_de1 = 0.5f * z_dea, z_de2 = 0.5f * z_dea;
        float z_us1 = 0.5f * z_usa, z_us2 = 0.5f * z_usa;
        float z_d1  = 0.5f * z_da,  z_d2  = 0.5f * z_da;
        float z_u1  = -z_ul / s1.u, z_u2  =  z_ul / s2.u;
        float z_x1  = -z_dxi,       z_x2  =  z_dxi;
        float z_s1  = (1.0f - upw) * z_sa - z_sl / s1.s;
        float z_s2  = upw * z_sa + z_sl / s2.s;
        float z_cq1 = (1.0f - upw) * z_cqa, z_cq2 = upw * z_cqa;
        float z_cf1 = (1.0f - upw) * z_cfa, z_cf2 = upw * z_cfa;
        float z_hk1 = (1.0f - upw) * z_hka, z_hk2 = upw * z_hka;

        b.vs1[1][1] = z_s1;
        b.vs1[1][2] =        z_upw * upw_t1 + z_de1 * s1.de_t + z_us1 * s1.us_t + z_cq1 * s1.cq_t + z_cf1 * s1.cf_t + z_hk1 * s1.hk_t;
        b.vs1[1][3] = z_d1 + z_upw * upw_d1 + z_de1 * s1.de_d + z_us1 * s1.us_d + z_cq1 * s1.cq_d + z_cf1 * s1.cf_d + z_hk1 * s1.hk_d;
        b.vs1[1][4] = z_u1 + z_upw * upw_u1 + z_de1 * s1.de_u + z_us1 * s1.us_u + z_cq1 * s1.cq_u + z_cf1 * s1.cf_u + z_hk1 * s1.hk_u;
        b.vs1[1][5] = z_x1;

        b.vs2[1][1] = z_s2;
        b.vs2[1][2] =        z_upw * upw_t2 + z_de2 * s2.de_t + z_us2 * s2.us_t + z_cq2 * s2.cq_t + z_cf2 * s2.cf_t + z_hk2 * s2.hk_t;
        b.vs2[1][3] = z_d2 + z_upw * upw_d2 + z_de2 * s2.de_d + z_us2 * s2.us_d + z_cq2 * s2.cq_d + z_cf2 * s2.cf_d + z_hk2 * s2.hk_d;
        b.vs2[1][4] = z_u2 + z_upw * upw_u2 + z_de2 * s2.de_u + z_us2 * s2.us_u + z_cq2 * s2.cq_u + z_cf2 * s2.cf_u + z_hk2 * s2.hk_u;
        b.vs2[1][5] = z_x2;

        b.vsm[1] = z_upw * upw_ms + z_de1 * s1.de_ms + z_us1 * s1.us_ms + z_de2 * s2.de_ms + z_us2 * s2.us_ms
                 + z_cq1 * s1.cq_ms + z_cf1 * s1.cf_ms + z_hk1 * s1.hk_ms
                 + z_cq2 * s2.cq_ms + z_cf2 * s2.cf_ms + z_hk2 * s2.hk_ms;
        b.vsr[1] = z_cq1 * s1.cq_re + z_cf1 * s1.cf_re + z_cq2 * s2.cq_re + z_cf2 * s2.cf_re;
        b.vsx[1] = 0.0f;
        b.vsrez[1] = -rezc;
    }

    // Equation 2: Momentum equation
    {
        float ha  = 0.5f * (s1.h + s2.h);
        float ma  = 0.5f * (s1.m + s2.m);
        float xa  = 0.5f * (s1.x + s2.x);
        float ta  = 0.5f * (s1.t + s2.t);
        float hwa = 0.5f * (s1.dw / s1.t + s2.dw / s2.t);

        float cfx = 0.50f * b.cfm * xa / ta + 0.25f * (s1.cf * s1.x / s1.t + s2.cf * s2.x / s2.t);
        float cfx_xa = 0.50f * b.cfm / ta;
        float cfx_ta = -0.50f * b.cfm * xa / (ta * ta);
        float cfx_x1 = 0.25f * s1.cf / s1.t + cfx_xa * 0.5f;
        float cfx_x2 = 0.25f * s2.cf / s2.t + cfx_xa * 0.5f;
        float cfx_t1 = -0.25f * s1.cf * s1.x / (s1.t * s1.t) + cfx_ta * 0.5f;
        float cfx_t2 = -0.25f * s2.cf * s2.x / (s2.t * s2.t) + cfx_ta * 0.5f;
        float cfx_cf1 = 0.25f * s1.x / s1.t;
        float cfx_cf2 = 0.25f * s2.x / s2.t;
        float cfx_cfm = 0.50f * xa / ta;

        float btmp = ha + 2.0f - ma + hwa;
        float rezt = tlog + btmp * ulog - xlog * 0.5f * cfx;

        float z_cfx = -xlog * 0.5f;
        float z_ha  = ulog, z_hwa = ulog, z_ma = -ulog;
        float z_xl  = -ddlog * 0.5f * cfx;
        float z_ul  = ddlog * btmp;
        float z_tl  = ddlog;

        float z_cfm = z_cfx * cfx_cfm;
        float z_cf1 = z_cfx * cfx_cf1;
        float z_cf2 = z_cfx * cfx_cf2;

        float z_t1 = -z_tl / s1.t + z_cfx * cfx_t1 + z_hwa * 0.5f * (-s1.dw / (s1.t * s1.t));
        float z_t2 =  z_tl / s2.t + z_cfx * cfx_t2 + z_hwa * 0.5f * (-s2.dw / (s2.t * s2.t));
        float z_x1 = -z_xl / s1.x + z_cfx * cfx_x1;
        float z_x2 =  z_xl / s2.x + z_cfx * cfx_x2;
        float z_u1 = -z_ul / s1.u;
        float z_u2 =  z_ul / s2.u;

        b.vs1[2][2] = 0.5f * z_ha * s1.h_t + z_cfm * b.cfm_t1 + z_cf1 * s1.cf_t + z_t1;
        b.vs1[2][3] = 0.5f * z_ha * s1.h_d + z_cfm * b.cfm_d1 + z_cf1 * s1.cf_d;
        b.vs1[2][4] = 0.5f * z_ma * s1.m_u + z_cfm * b.cfm_u1 + z_cf1 * s1.cf_u + z_u1;
        b.vs1[2][5] = z_x1;

        b.vs2[2][2] = 0.5f * z_ha * s2.h_t + z_cfm * b.cfm_t2 + z_cf2 * s2.cf_t + z_t2;
        b.vs2[2][3] = 0.5f * z_ha * s2.h_d + z_cfm * b.cfm_d2 + z_cf2 * s2.cf_d;
        b.vs2[2][4] = 0.5f * z_ma * s2.m_u + z_cfm * b.cfm_u2 + z_cf2 * s2.cf_u + z_u2;
        b.vs2[2][5] = z_x2;

        b.vsm[2] = 0.5f * z_ma * s1.m_ms + z_cfm * b.cfm_ms + z_cf1 * s1.cf_ms
                 + 0.5f * z_ma * s2.m_ms + z_cf2 * s2.cf_ms;
        b.vsr[2] = z_cfm * b.cfm_re + z_cf1 * s1.cf_re + z_cf2 * s2.cf_re;
        b.vsx[2] = 0.0f;
        b.vsrez[2] = -rezt;
    }

    // Equation 3: Shape parameter equation
    {
        float xot1 = s1.x / s1.t, xot2 = s2.x / s2.t;
        float ha  = 0.5f * (s1.h + s2.h);
        float hsa = 0.5f * (s1.hs + s2.hs);
        float hca = 0.5f * (s1.hc + s2.hc);
        float hwa = 0.5f * (s1.dw / s1.t + s2.dw / s2.t);

        float dix = (1.0f - upw) * s1.di * xot1 + upw * s2.di * xot2;
        float cfx = (1.0f - upw) * s1.cf * xot1 + upw * s2.cf * xot2;
        float dix_upw = s2.di * xot2 - s1.di * xot1;
        float cfx_upw = s2.cf * xot2 - s1.cf * xot1;

        float btmp = 2.0f * hca / hsa + 1.0f - ha - hwa;
        float rezh = hlog + btmp * ulog + xlog * (0.5f * cfx - dix);

        float z_cfx = xlog * 0.5f, z_dix = -xlog;
        float z_hca = 2.0f * ulog / hsa;
        float z_ha  = -ulog, z_hwa = -ulog;
        float z_xl  = ddlog * (0.5f * cfx - dix);
        float z_ul  = ddlog * btmp;
        float z_hl  = ddlog;

        float z_upw = z_cfx * cfx_upw + z_dix * dix_upw;
        float z_hs1 = -hca * ulog / (hsa * hsa) - z_hl / s1.hs;
        float z_hs2 = -hca * ulog / (hsa * hsa) + z_hl / s2.hs;

        float z_cf1 = (1.0f - upw) * z_cfx * xot1;
        float z_cf2 = upw * z_cfx * xot2;
        float z_di1 = (1.0f - upw) * z_dix * xot1;
        float z_di2 = upw * z_dix * xot2;

        float z_t1 = (1.0f - upw) * (z_cfx * s1.cf + z_dix * s1.di) * (-xot1 / s1.t) + z_hwa * 0.5f * (-s1.dw / (s1.t * s1.t));
        float z_t2 = upw * (z_cfx * s2.cf + z_dix * s2.di) * (-xot2 / s2.t) + z_hwa * 0.5f * (-s2.dw / (s2.t * s2.t));
        float z_x1 = (1.0f - upw) * (z_cfx * s1.cf + z_dix * s1.di) / s1.t - z_xl / s1.x;
        float z_x2 = upw * (z_cfx * s2.cf + z_dix * s2.di) / s2.t + z_xl / s2.x;
        float z_u1 = -z_ul / s1.u;
        float z_u2 =  z_ul / s2.u;

        b.vs1[3][1] = z_di1 * s1.di_s;
        b.vs1[3][2] = z_hs1 * s1.hs_t + z_cf1 * s1.cf_t + z_di1 * s1.di_t + z_t1 + 0.5f * (z_hca * s1.hc_t + z_ha * s1.h_t) + z_upw * upw_t1;
        b.vs1[3][3] = z_hs1 * s1.hs_d + z_cf1 * s1.cf_d + z_di1 * s1.di_d        + 0.5f * (z_hca * s1.hc_d + z_ha * s1.h_d) + z_upw * upw_d1;
        b.vs1[3][4] = z_hs1 * s1.hs_u + z_cf1 * s1.cf_u + z_di1 * s1.di_u + z_u1 + 0.5f * (z_hca * s1.hc_u)                 + z_upw * upw_u1;
        b.vs1[3][5] = z_x1;

        b.vs2[3][1] = z_di2 * s2.di_s;
        b.vs2[3][2] = z_hs2 * s2.hs_t + z_cf2 * s2.cf_t + z_di2 * s2.di_t + z_t2 + 0.5f * (z_hca * s2.hc_t + z_ha * s2.h_t) + z_upw * upw_t2;
        b.vs2[3][3] = z_hs2 * s2.hs_d + z_cf2 * s2.cf_d + z_di2 * s2.di_d        + 0.5f * (z_hca * s2.hc_d + z_ha * s2.h_d) + z_upw * upw_d2;
        b.vs2[3][4] = z_hs2 * s2.hs_u + z_cf2 * s2.cf_u + z_di2 * s2.di_u + z_u2 + 0.5f * (z_hca * s2.hc_u)                 + z_upw * upw_u2;
        b.vs2[3][5] = z_x2;

        b.vsm[3] = z_hs1 * s1.hs_ms + z_cf1 * s1.cf_ms + z_di1 * s1.di_ms
                 + z_hs2 * s2.hs_ms + z_cf2 * s2.cf_ms + z_di2 * s2.di_ms
                 + 0.5f * z_hca * (s1.hc_ms + s2.hc_ms) + z_upw * upw_ms;
        b.vsr[3] = z_hs1 * s1.hs_re + z_cf1 * s1.cf_re + z_di1 * s1.di_re
                 + z_hs2 * s2.hs_re + z_cf2 * s2.cf_re + z_di2 * s2.di_re;
        b.vsx[3] = 0.0f;
        b.vsrez[3] = -rezh;
    }
}

inline void trdif(BLContext& b) {
    BLStation c1sav = b.s1;
    BLStation c2sav = b.s2;
    auto& s1 = b.s1;
    auto& s2 = b.s2;

    float bl1[5][6]{}, bl2[5][6]{}, blrez[5]{}, blm[5]{}, blr[5]{}, blx[5]{};
    float bt1[5][6]{}, bt2[5][6]{}, btrez[5]{}, btm[5]{}, btr[5]{}, btx[5]{};

    float inv_dx = 1.0f / (s2.x - s1.x);
    float wf2 = (b.xt - s1.x) * inv_dx;
    float wf2_xt = inv_dx;
    float wf2_a1 = wf2_xt * b.xt_a1;
    float wf2_x1 = wf2_xt * b.xt_x1 + (wf2 - 1.0f) * inv_dx;
    float wf2_x2 = wf2_xt * b.xt_x2 - wf2 * inv_dx;
    float wf2_t1 = wf2_xt * b.xt_t1, wf2_t2 = wf2_xt * b.xt_t2;
    float wf2_d1 = wf2_xt * b.xt_d1, wf2_d2 = wf2_xt * b.xt_d2;
    float wf2_u1 = wf2_xt * b.xt_u1, wf2_u2 = wf2_xt * b.xt_u2;
    float wf2_ms = wf2_xt * b.xt_ms, wf2_re = wf2_xt * b.xt_re, wf2_xf = wf2_xt * b.xt_xf;

    float wf1 = 1.0f - wf2;
    float wf1_a1 = -wf2_a1, wf1_x1 = -wf2_x1, wf1_x2 = -wf2_x2;
    float wf1_t1 = -wf2_t1, wf1_t2 = -wf2_t2;
    float wf1_d1 = -wf2_d1, wf1_d2 = -wf2_d2;
    float wf1_u1 = -wf2_u1, wf1_u2 = -wf2_u2;
    float wf1_ms = -wf2_ms, wf1_re = -wf2_re, wf1_xf = -wf2_xf;

    float tt    = s1.t * wf1 + s2.t * wf2;
    float tt_a1 = s1.t * wf1_a1 + s2.t * wf2_a1;
    float tt_x1 = s1.t * wf1_x1 + s2.t * wf2_x1;
    float tt_x2 = s1.t * wf1_x2 + s2.t * wf2_x2;
    float tt_t1 = s1.t * wf1_t1 + s2.t * wf2_t1 + wf1;
    float tt_t2 = s1.t * wf1_t2 + s2.t * wf2_t2 + wf2;
    float tt_d1 = s1.t * wf1_d1 + s2.t * wf2_d1;
    float tt_d2 = s1.t * wf1_d2 + s2.t * wf2_d2;
    float tt_u1 = s1.t * wf1_u1 + s2.t * wf2_u1;
    float tt_u2 = s1.t * wf1_u2 + s2.t * wf2_u2;
    float tt_ms = s1.t * wf1_ms + s2.t * wf2_ms;
    float tt_re = s1.t * wf1_re + s2.t * wf2_re;
    float tt_xf = s1.t * wf1_xf + s2.t * wf2_xf;

    float dt    = s1.d * wf1 + s2.d * wf2;
    float dt_a1 = s1.d * wf1_a1 + s2.d * wf2_a1;
    float dt_x1 = s1.d * wf1_x1 + s2.d * wf2_x1;
    float dt_x2 = s1.d * wf1_x2 + s2.d * wf2_x2;
    float dt_t1 = s1.d * wf1_t1 + s2.d * wf2_t1;
    float dt_t2 = s1.d * wf1_t2 + s2.d * wf2_t2;
    float dt_d1 = s1.d * wf1_d1 + s2.d * wf2_d1 + wf1;
    float dt_d2 = s1.d * wf1_d2 + s2.d * wf2_d2 + wf2;
    float dt_u1 = s1.d * wf1_u1 + s2.d * wf2_u1;
    float dt_u2 = s1.d * wf1_u2 + s2.d * wf2_u2;
    float dt_ms = s1.d * wf1_ms + s2.d * wf2_ms;
    float dt_re = s1.d * wf1_re + s2.d * wf2_re;
    float dt_xf = s1.d * wf1_xf + s2.d * wf2_xf;

    float ut    = s1.u * wf1 + s2.u * wf2;
    float ut_a1 = s1.u * wf1_a1 + s2.u * wf2_a1;
    float ut_x1 = s1.u * wf1_x1 + s2.u * wf2_x1;
    float ut_x2 = s1.u * wf1_x2 + s2.u * wf2_x2;
    float ut_t1 = s1.u * wf1_t1 + s2.u * wf2_t1;
    float ut_t2 = s1.u * wf1_t2 + s2.u * wf2_t2;
    float ut_d1 = s1.u * wf1_d1 + s2.u * wf2_d1;
    float ut_d2 = s1.u * wf1_d2 + s2.u * wf2_d2;
    float ut_u1 = s1.u * wf1_u1 + s2.u * wf2_u1 + wf1;
    float ut_u2 = s1.u * wf1_u2 + s2.u * wf2_u2 + wf2;
    float ut_ms = s1.u * wf1_ms + s2.u * wf2_ms;
    float ut_re = s1.u * wf1_re + s2.u * wf2_re;
    float ut_xf = s1.u * wf1_xf + s2.u * wf2_xf;

    // Laminar part X1..XT
    s2.x = b.xt; s2.t = tt; s2.d = dt; s2.u = ut;
    s2.ampl = b.amcrit; s2.s = 0.0f;
    blkin(b);
    blvar(b, 1);
    blmid(b, 1);
    bldif(b, 1);

    for (int k = 2; k <= 3; ++k) {
        blrez[k] = b.vsrez[k];
        blm[k] = b.vsm[k] + b.vs2[k][2] * tt_ms + b.vs2[k][3] * dt_ms + b.vs2[k][4] * ut_ms + b.vs2[k][5] * b.xt_ms;
        blr[k] = b.vsr[k] + b.vs2[k][2] * tt_re + b.vs2[k][3] * dt_re + b.vs2[k][4] * ut_re + b.vs2[k][5] * b.xt_re;
        blx[k] = b.vsx[k] + b.vs2[k][2] * tt_xf + b.vs2[k][3] * dt_xf + b.vs2[k][4] * ut_xf + b.vs2[k][5] * b.xt_xf;

        bl1[k][1] = b.vs1[k][1] + b.vs2[k][2] * tt_a1 + b.vs2[k][3] * dt_a1 + b.vs2[k][4] * ut_a1 + b.vs2[k][5] * b.xt_a1;
        bl1[k][2] = b.vs1[k][2] + b.vs2[k][2] * tt_t1 + b.vs2[k][3] * dt_t1 + b.vs2[k][4] * ut_t1 + b.vs2[k][5] * b.xt_t1;
        bl1[k][3] = b.vs1[k][3] + b.vs2[k][2] * tt_d1 + b.vs2[k][3] * dt_d1 + b.vs2[k][4] * ut_d1 + b.vs2[k][5] * b.xt_d1;
        bl1[k][4] = b.vs1[k][4] + b.vs2[k][2] * tt_u1 + b.vs2[k][3] * dt_u1 + b.vs2[k][4] * ut_u1 + b.vs2[k][5] * b.xt_u1;
        bl1[k][5] = b.vs1[k][5] + b.vs2[k][2] * tt_x1 + b.vs2[k][3] * dt_x1 + b.vs2[k][4] * ut_x1 + b.vs2[k][5] * b.xt_x1;

        bl2[k][1] = 0.0f;
        bl2[k][2] = b.vs2[k][2] * tt_t2 + b.vs2[k][3] * dt_t2 + b.vs2[k][4] * ut_t2 + b.vs2[k][5] * b.xt_t2;
        bl2[k][3] = b.vs2[k][2] * tt_d2 + b.vs2[k][3] * dt_d2 + b.vs2[k][4] * ut_d2 + b.vs2[k][5] * b.xt_d2;
        bl2[k][4] = b.vs2[k][2] * tt_u2 + b.vs2[k][3] * dt_u2 + b.vs2[k][4] * ut_u2 + b.vs2[k][5] * b.xt_u2;
        bl2[k][5] = b.vs2[k][2] * tt_x2 + b.vs2[k][3] * dt_x2 + b.vs2[k][4] * ut_x2 + b.vs2[k][5] * b.xt_x2;
    }

    // Turbulent part XT..X2
    blvar(b, 2);
    float ctr = b.par.ctrcon * std::exp(-b.par.ctrcex / (s2.hk - 1.0f));
    float ctr_hk2 = ctr * b.par.ctrcex / ((s2.hk - 1.0f) * (s2.hk - 1.0f));
    float st = ctr * s2.cq;
    float st_tt = ctr * s2.cq_t  + s2.cq * ctr_hk2 * s2.hk_t;
    float st_dt = ctr * s2.cq_d  + s2.cq * ctr_hk2 * s2.hk_d;
    float st_ut = ctr * s2.cq_u  + s2.cq * ctr_hk2 * s2.hk_u;
    float st_ms = ctr * s2.cq_ms + s2.cq * ctr_hk2 * s2.hk_ms;
    float st_re = ctr * s2.cq_re;

    float st_a1 = st_tt * tt_a1 + st_dt * dt_a1 + st_ut * ut_a1;
    float st_x1 = st_tt * tt_x1 + st_dt * dt_x1 + st_ut * ut_x1;
    float st_x2 = st_tt * tt_x2 + st_dt * dt_x2 + st_ut * ut_x2;
    float st_t1 = st_tt * tt_t1 + st_dt * dt_t1 + st_ut * ut_t1;
    float st_t2 = st_tt * tt_t2 + st_dt * dt_t2 + st_ut * ut_t2;
    float st_d1 = st_tt * tt_d1 + st_dt * dt_d1 + st_ut * ut_d1;
    float st_d2 = st_tt * tt_d2 + st_dt * dt_d2 + st_ut * ut_d2;
    float st_u1 = st_tt * tt_u1 + st_dt * dt_u1 + st_ut * ut_u1;
    float st_u2 = st_tt * tt_u2 + st_dt * dt_u2 + st_ut * ut_u2;
    st_ms       = st_tt * tt_ms + st_dt * dt_ms + st_ut * ut_ms + st_ms;
    st_re       = st_tt * tt_re + st_dt * dt_re + st_ut * ut_re + st_re;
    float st_xf = st_tt * tt_xf + st_dt * dt_xf + st_ut * ut_xf;

    s2.ampl = 0.0f;
    s2.s = st;
    blvar(b, 2);

    s1 = s2;
    s2 = c2sav;
    blmid(b, 2);
    bldif(b, 2);

    for (int k = 1; k <= 3; ++k) {
        btrez[k] = b.vsrez[k];
        btm[k] = b.vsm[k] + b.vs1[k][1] * st_ms + b.vs1[k][2] * tt_ms + b.vs1[k][3] * dt_ms + b.vs1[k][4] * ut_ms + b.vs1[k][5] * b.xt_ms;
        btr[k] = b.vsr[k] + b.vs1[k][1] * st_re + b.vs1[k][2] * tt_re + b.vs1[k][3] * dt_re + b.vs1[k][4] * ut_re + b.vs1[k][5] * b.xt_re;
        btx[k] = b.vsx[k] + b.vs1[k][1] * st_xf + b.vs1[k][2] * tt_xf + b.vs1[k][3] * dt_xf + b.vs1[k][4] * ut_xf + b.vs1[k][5] * b.xt_xf;

        bt1[k][1] = b.vs1[k][1] * st_a1 + b.vs1[k][2] * tt_a1 + b.vs1[k][3] * dt_a1 + b.vs1[k][4] * ut_a1 + b.vs1[k][5] * b.xt_a1;
        bt1[k][2] = b.vs1[k][1] * st_t1 + b.vs1[k][2] * tt_t1 + b.vs1[k][3] * dt_t1 + b.vs1[k][4] * ut_t1 + b.vs1[k][5] * b.xt_t1;
        bt1[k][3] = b.vs1[k][1] * st_d1 + b.vs1[k][2] * tt_d1 + b.vs1[k][3] * dt_d1 + b.vs1[k][4] * ut_d1 + b.vs1[k][5] * b.xt_d1;
        bt1[k][4] = b.vs1[k][1] * st_u1 + b.vs1[k][2] * tt_u1 + b.vs1[k][3] * dt_u1 + b.vs1[k][4] * ut_u1 + b.vs1[k][5] * b.xt_u1;
        bt1[k][5] = b.vs1[k][1] * st_x1 + b.vs1[k][2] * tt_x1 + b.vs1[k][3] * dt_x1 + b.vs1[k][4] * ut_x1 + b.vs1[k][5] * b.xt_x1;

        bt2[k][1] = b.vs2[k][1];
        bt2[k][2] = b.vs2[k][2] + b.vs1[k][1] * st_t2 + b.vs1[k][2] * tt_t2 + b.vs1[k][3] * dt_t2 + b.vs1[k][4] * ut_t2 + b.vs1[k][5] * b.xt_t2;
        bt2[k][3] = b.vs2[k][3] + b.vs1[k][1] * st_d2 + b.vs1[k][2] * tt_d2 + b.vs1[k][3] * dt_d2 + b.vs1[k][4] * ut_d2 + b.vs1[k][5] * b.xt_d2;
        bt2[k][4] = b.vs2[k][4] + b.vs1[k][1] * st_u2 + b.vs1[k][2] * tt_u2 + b.vs1[k][3] * dt_u2 + b.vs1[k][4] * ut_u2 + b.vs1[k][5] * b.xt_u2;
        bt2[k][5] = b.vs2[k][5] + b.vs1[k][1] * st_x2 + b.vs1[k][2] * tt_x2 + b.vs1[k][3] * dt_x2 + b.vs1[k][4] * ut_x2 + b.vs1[k][5] * b.xt_x2;
    }

    b.vsrez[1] = btrez[1];
    b.vsrez[2] = blrez[2] + btrez[2];
    b.vsrez[3] = blrez[3] + btrez[3];
    b.vsm[1]   = btm[1];
    b.vsm[2]   = blm[2] + btm[2];
    b.vsm[3]   = blm[3] + btm[3];
    b.vsr[1]   = btr[1];
    b.vsr[2]   = blr[2] + btr[2];
    b.vsr[3]   = blr[3] + btr[3];
    b.vsx[1]   = btx[1];
    b.vsx[2]   = blx[2] + btx[2];
    b.vsx[3]   = blx[3] + btx[3];
    for (int l = 1; l <= 5; ++l) {
        b.vs1[1][l] = bt1[1][l];
        b.vs2[1][l] = bt2[1][l];
        b.vs1[2][l] = bl1[2][l] + bt1[2][l];
        b.vs2[2][l] = bl2[2][l] + bt2[2][l];
        b.vs1[3][l] = bl1[3][l] + bt1[3][l];
        b.vs2[3][l] = bl2[3][l] + bt2[3][l];
    }

    s1 = c1sav;
}

inline void blsys(BLContext& b) {
    if (b.wake) {
        blvar(b, 3); blmid(b, 3);
    } else if (b.turb || b.tran) {
        blvar(b, 2); blmid(b, 2);
    } else {
        blvar(b, 1); blmid(b, 1);
    }
    if (b.simi) b.s1 = b.s2;

    if (b.tran)      trdif(b);
    else if (b.simi) bldif(b, 0);
    else if (!b.turb) bldif(b, 1);
    else if (b.wake) bldif(b, 3);
    else             bldif(b, 2);

    if (b.simi) {
        for (int k = 1; k <= 4; ++k) {
            for (int l = 1; l <= 5; ++l) {
                b.vs2[k][l] += b.vs1[k][l];
                b.vs1[k][l] = 0.0f;
            }
        }
    }

    for (int k = 1; k <= 4; ++k) {
        float res_u1 = b.vs1[k][4];
        float res_u2 = b.vs2[k][4];
        float res_ms = b.vsm[k];
        b.vs1[k][4] = res_u1 * b.s1.u_uei;
        b.vs2[k][4] = res_u2 * b.s2.u_uei;
        b.vsm[k]    = res_u1 * b.s1.u_ms + res_u2 * b.s2.u_ms + res_ms;
    }
}

inline void tesys(BLContext& b, float cte, float tte, float dte) {
    for (int k = 1; k <= 4; ++k) {
        b.vsrez[k] = b.vsm[k] = b.vsr[k] = b.vsx[k] = 0.0f;
        for (int l = 1; l <= 5; ++l) {
            b.vs1[k][l] = 0.0f;
            b.vs2[k][l] = 0.0f;
        }
    }
    blvar(b, 3);
    b.vs1[1][1] = -1.0f; b.vs2[1][1] = 1.0f; b.vsrez[1] = cte - b.s2.s;
    b.vs1[2][2] = -1.0f; b.vs2[2][2] = 1.0f; b.vsrez[2] = tte - b.s2.t;
    b.vs1[3][3] = -1.0f; b.vs2[3][3] = 1.0f; b.vsrez[3] = dte - b.s2.d - b.s2.dw;
}
#endif

// MIN and MAX as they behave in MIT's program built with gfortran on x86-64: an
// invalid number (NaN) in either argument gives the second. std::min and std::max
// give the first. Strict mode follows MIT. Ordinary numbers are unaffected.
inline float mit_min(bool strict, float a, float b) { return strict ? (a < b ? a : b) : std::min(a, b); }
inline float mit_max(bool strict, float a, float b) { return strict ? (a > b ? a : b) : std::max(a, b); }

inline void dslim(float& dstr, float thet, float /*uedg*/, float msq, float hklim) {
    float h = dstr / thet;
    float hk, hk_h, hk_m;
    hkin(h, msq, hk, hk_h, hk_m);
    float dh = mit_max(XFOIL_STRICT, 0.0f, hklim - hk) / hk_h;
    dstr += dh * thet;
}

inline void xifset(SolverState& st, int is) {
    if (st.xstrip[is] >= 1.0f) {
        st.bl.xiforc = st.xssi[is][st.iblte[is]];
        return;
    }
    float chx = st.xte - st.xle;
    float chy = st.yte - st.yle;
    float chsq = chx * chx + chy * chy;
    float w1[IQX + 2], w3[IQX + 2];
    for (int i = 1; i <= st.n; ++i) {
        w1[i] = ((st.x[i] - st.xle) * chx + (st.y[i] - st.yle) * chy) / chsq;
    }
    splind(w1, w3, st.s, st.n, -999.0f, -999.0f);

    if (is == 0) {
        float str;
        if (st.xstrip[0] >= 0.0f) {
            str = st.sle + (st.s[1] - st.sle) * st.xstrip[0];
            sinvrt(str, st.xstrip[0], w1, w3, st.s, st.n);
        } else {
            str = st.sst + (st.s[1] - st.sst) * (-st.xstrip[0]);
        }
        st.bl.xiforc = mit_min(XFOIL_STRICT, st.sst - str, st.xssi[0][st.iblte[0]]);
    } else {
        float str;
        if (st.xstrip[1] >= 0.0f) {
            str = st.sle + (st.s[st.n] - st.sle) * st.xstrip[1];
            sinvrt(str, st.xstrip[1], w1, w3, st.s, st.n);
        } else {
            str = st.sst + (st.s[st.n] - st.sst) * (-st.xstrip[1]);
        }
        st.bl.xiforc = mit_min(XFOIL_STRICT, str - st.sst, st.xssi[1][st.iblte[1]]);
    }
    if (st.bl.xiforc < 0.0f) {
        st.bl.xiforc = st.xssi[is][st.iblte[is]];
    }
}

inline void mrchue(SolverState& st) {
    auto& b = st.bl;
    constexpr float hlmax = 3.8f;
    constexpr float htmax = 2.5f;

    for (int is = 0; is < 2; ++is) {
        b.amcrit = st.acrit[is];
        xifset(st, is);

        int ibl0 = 2;
        float xsi = st.xssi[is][ibl0];
        float uei = st.uedg[is][ibl0];
        b.bule = 1.0f;
        float ucon = uei / std::pow(xsi, b.bule);
        float tsq = 0.45f / (ucon * (5.0f * b.bule + 1.0f) * b.reybl) * std::pow(xsi, 1.0f - b.bule);
        float thi = std::sqrt(tsq);
        float dsi = 2.2f * thi;
        float ami = 0.0f;
        float cti = 0.03f;

        b.tran = false;
        b.turb = false;
        st.itran[is] = st.iblte[is];

        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int ibm = ibl - 1;
            b.simi = (ibl == 2);
            b.wake = (ibl > st.iblte[is]);

            xsi = st.xssi[is][ibl];
            uei = st.uedg[is][ibl];
            float dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;

            bool direct = true;
            float htarg = 2.0f;
            float dmax = 0.0f;
            float tte = 0, dte = 0, cte = 0;
            bool conv = false;

            for (int itbl = 1; itbl <= 25; ++itbl) {
                blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
                blkin(b);

                if (!b.simi && !b.turb) {
                    trchek2(b);
                    ami = b.s2.ampl;
                    if (b.tran) {
                        st.itran[is] = ibl;
                        if (cti <= 0.0f) { cti = 0.03f; b.s2.s = cti; }
                    } else {
                        st.itran[is] = ibl + 2;
                    }
                }

                if (ibl == st.iblte[is] + 1) {
                    tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                    dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + st.ante;
                    cte = (st.ctau[0][st.iblte[0]] * st.thet[0][st.iblte[0]]
                         + st.ctau[1][st.iblte[1]] * st.thet[1][st.iblte[1]]) / tte;
                    tesys(b, cte, tte, dte);
                } else {
                    blsys(b);
                }

                if (direct) {
                    b.vs2[4][1] = 0.0f; b.vs2[4][2] = 0.0f; b.vs2[4][3] = 0.0f; b.vs2[4][4] = 1.0f;
                    b.vsrez[4] = 0.0f;
                    gauss4(b.vs2, b.vsrez);

                    dmax = mit_max(XFOIL_STRICT, std::fabs(b.vsrez[2] / thi), std::fabs(b.vsrez[3] / dsi));
                    if (ibl <  st.itran[is]) dmax = mit_max(XFOIL_STRICT, dmax, std::fabs(b.vsrez[1] / 10.0f));
                    if (ibl >= st.itran[is]) dmax = mit_max(XFOIL_STRICT, dmax, std::fabs(b.vsrez[1] / cti));

                    float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;
                    if (ibl != st.iblte[is] + 1) {
                        float msq = uei * uei * b.hstinv / (b.gm1bl * (1.0f - 0.5f * uei * uei * b.hstinv));
                        float htest = (dsi + rlx * b.vsrez[3]) / (thi + rlx * b.vsrez[2]);
                        float hktest, dum1, dum2;
                        hkin(htest, msq, hktest, dum1, dum2);
                        float hmax = (ibl < st.itran[is]) ? hlmax : htmax;
                        direct = (hktest < hmax);
                    }

                    if (direct) {
                        if (ibl >= st.itran[is]) cti += rlx * b.vsrez[1];
                        thi += rlx * b.vsrez[2];
                        dsi += rlx * b.vsrez[3];
                    } else {
                        float hmax = (ibl < st.itran[is]) ? hlmax : htmax;
                        if (ibl < st.itran[is]) {
                            htarg = b.s1.hk + 0.03f * (b.s2.x - b.s1.x) / b.s1.t;
                        } else if (ibl == st.itran[is]) {
                            htarg = b.s1.hk + (0.03f * (b.xt - b.s1.x) - 0.15f * (b.s2.x - b.xt)) / b.s1.t;
                        } else if (b.wake) {
                            float cst = 0.03f * (b.s2.x - b.s1.x) / b.s1.t;
                            float hk2 = b.s1.hk;
                            for (int q = 0; q < 3; ++q) {
                                float hm1 = hk2 - 1.0f;
#if XFOIL_STRICT
                                hk2 = hk2 - (hk2 + cst * cube(hm1) - b.s1.hk) / (1.0f + 3.0f * cst * sq(hm1));
#else
                                hk2 -= (hk2 + cst * hm1 * hm1 * hm1 - b.s1.hk) / (1.0f + 3.0f * cst * hm1 * hm1);
#endif
                            }
                            htarg = hk2;
                        } else {
                            htarg = b.s1.hk - 0.15f * (b.s2.x - b.s1.x) / b.s1.t;
                        }
                        htarg = mit_max(XFOIL_STRICT, htarg, b.wake ? 1.01f : hmax);
                        continue;
                    }
                } else {
                    b.vs2[4][1] = 0.0f;
                    b.vs2[4][2] = b.s2.hk_t;
                    b.vs2[4][3] = b.s2.hk_d;
                    b.vs2[4][4] = b.s2.hk_u;
                    b.vsrez[4]  = htarg - b.s2.hk;
                    gauss4(b.vs2, b.vsrez);

#if XFOIL_STRICT
                    dmax = mit_max(true, mit_max(true, std::fabs(b.vsrez[2] / thi), std::fabs(b.vsrez[3] / dsi)), std::fabs(b.vsrez[4] / uei));
#else
                    dmax = std::max({std::fabs(b.vsrez[2] / thi),
                                     std::fabs(b.vsrez[3] / dsi),
                                     std::fabs(b.vsrez[4] / uei)});
#endif
                    if (ibl >= st.itran[is]) dmax = mit_max(XFOIL_STRICT, dmax, std::fabs(b.vsrez[1] / cti));
                    float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;
                    if (ibl >= st.itran[is]) cti += rlx * b.vsrez[1];
                    thi += rlx * b.vsrez[2];
                    dsi += rlx * b.vsrez[3];
                    uei += rlx * b.vsrez[4];
                }

                if (ibl >= st.itran[is]) {
                    cti = mit_min(XFOIL_STRICT, cti, 0.30f);
                    cti = mit_max(XFOIL_STRICT, cti, 1.0e-7f);
                }
                float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
                float msq = uei * uei * b.hstinv / (b.gm1bl * (1.0f - 0.5f * uei * uei * b.hstinv));
                float dsw = dsi - dswaki;
                dslim(dsw, thi, uei, msq, hklim);
                dsi = dsw + dswaki;

                if (dmax <= 1.0e-5f) { conv = true; break; }
            }

            if (!conv) {
                if ((XFOIL_STRICT ? !(dmax <= 0.1f) : dmax > 0.1f) && ibl > 3) {
                    if (ibl <= st.iblte[is]) {
                        float sr = XFOIL_STRICT ? std::pow(st.xssi[is][ibl] / st.xssi[is][ibm], 0.5f) : std::sqrt(st.xssi[is][ibl] / st.xssi[is][ibm]);
                        thi = st.thet[is][ibm] * sr;
                        dsi = st.dstr[is][ibm] * sr;
                    } else if (ibl == st.iblte[is] + 1) {
                        cti = cte; thi = tte; dsi = dte;
                    } else {
                        thi = st.thet[is][ibm];
                        float ratlen = (st.xssi[is][ibl] - st.xssi[is][ibm]) / (10.0f * st.dstr[is][ibm]);
                        dsi = (st.dstr[is][ibm] + thi * ratlen) / (1.0f + ratlen);
                    }
                    if (ibl == st.itran[is]) cti = 0.05f;
                    if (ibl >  st.itran[is]) cti = st.ctau[is][ibm];
                    uei = st.uedg[is][ibl];
                    if (ibl > 2 && ibl < st.nbl[is]) uei = 0.5f * (st.uedg[is][ibl - 1] + st.uedg[is][ibl + 1]);
                }
                blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
                blkin(b);
                if (!b.simi && !b.turb) {
                    trchek2(b);
                    ami = b.s2.ampl;
                    st.itran[is] = b.tran ? ibl : (ibl + 2);
                }
#if XFOIL_STRICT // XFOIL sets the laminar or turbulent values first, then the wake's over them
                const int ityp = (ibl < st.itran[is]) ? 1 : 2;
                blvar(b, ityp);
                if (b.wake) blvar(b, 3);
                blmid(b, ityp);
                if (b.wake) blmid(b, 3);
#else
                if (ibl < st.itran[is]) { blvar(b, 1); blmid(b, 1); }
                else if (b.wake)        { blvar(b, 3); blmid(b, 3); }
                else                    { blvar(b, 2); blmid(b, 2); }
#endif
            }

            st.ctau[is][ibl] = (ibl < st.itran[is]) ? ami : cti;
            st.thet[is][ibl] = thi;
            st.dstr[is][ibl] = dsi;
            st.uedg[is][ibl] = uei;
            st.mass[is][ibl] = dsi * uei;
            st.tau[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.cf;
            st.dis[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.u * b.s2.di * b.s2.hs;
            st.ctq[is][ibl]  = b.s2.cq;
            st.delt[is][ibl] = b.s2.de;
            st.tstr[is][ibl] = b.s2.hs * b.s2.t;

            blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
            blkin(b);
            b.s1 = b.s2;

            if (b.tran || ibl == st.iblte[is]) {
                b.turb = true;
                st.tforce[is] = b.trforc;
                st.xssitr[is] = b.xt;
            }
            b.tran = false;
            if (ibl == st.iblte[is]) {
                thi = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                dsi = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + st.ante;
            }
        }
    }
}

inline void mrchdu(SolverState& st, bool skip_hk_extrap = false) {
    auto& b = st.bl;
    constexpr float deps = 5.0e-6f;
    constexpr float senswt = 1000.0f;
    // After a failed station in the wake, XFOIL restarts from the edge velocity of
    // the previous station (MRCHDU in xbl.f). Strict mode does the same.
    const int wake_restart = XFOIL_STRICT ? 1 : 0;

    float ami_keep = 0.0f;
    for (int is = 0; is < 2; ++is) {
        b.amcrit = st.acrit[is];
        xifset(st, is);
        b.bule = 1.0f;

        int itrold = st.itran[is];
        b.tran = false;
        b.turb = false;
        st.itran[is] = st.iblte[is];
        float sens = 0.0f, sennew = 0.0f;
        float& ami_prev = ami_keep;

        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int ibm = ibl - 1;
            b.simi = (ibl == 2);
            b.wake = (ibl > st.iblte[is]);

            float xsi = st.xssi[is][ibl];
            float uei = st.uedg[is][ibl];
            float thi = st.thet[is][ibl];
            float dsi = st.dstr[is][ibl];

            float ami = XFOIL_STRICT ? ami_prev : 0.0f, cti = 0.03f;
            if (ibl < itrold) {
                ami = st.ctau[is][ibl];
                cti = 0.03f;
            } else {
                cti = st.ctau[is][ibl];
                if (cti <= 0.0f) cti = 0.03f;
            }

            float dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
            if (ibl <= st.iblte[is]) dsi = mit_max(XFOIL_STRICT, dsi - dswaki, 1.02000f * thi) + dswaki;
            else                     dsi = mit_max(XFOIL_STRICT, dsi - dswaki, 1.00005f * thi) + dswaki;

            float ueref = 1.0f, hkref = 2.0f;
            float dmax = 0.0f;
            float tte = 0, dte = 0, cte = 0;
            bool conv = false;

            for (int itbl = 1; itbl <= 25; ++itbl) {
                blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
                blkin(b);

                if (!b.simi && !b.turb) {
                    trchek2(b);
                    ami = b.s2.ampl;
                    st.itran[is] = b.tran ? ibl : (ibl + 2);
                }

                if (ibl == st.iblte[is] + 1) {
                    tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                    dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + st.ante;
                    cte = (st.ctau[0][st.iblte[0]] * st.thet[0][st.iblte[0]]
                         + st.ctau[1][st.iblte[1]] * st.thet[1][st.iblte[1]]) / tte;
                    tesys(b, cte, tte, dte);
                } else {
                    blsys(b);
                }

                if (itbl == 1) {
                    ueref = b.s2.u;
                    hkref = b.s2.hk;
                    if (!skip_hk_extrap && ibl < st.itran[is] && ibl >= itrold) {
                        float uem = st.uedg[is][ibl - 1];
                        float dsm = st.dstr[is][ibl - 1];
                        float thm = st.thet[is][ibl - 1];
                        float msq = uem * uem * b.hstinv / (b.gm1bl * (1.0f - 0.5f * uem * uem * b.hstinv));
                        float d1, d2;
                        hkin(dsm / thm, msq, hkref, d1, d2);
                    }
                    if (ibl < itrold) {
                        if (b.tran) st.ctau[is][ibl] = 0.03f;
                        if (b.turb) st.ctau[is][ibl] = st.ctau[is][ibl - 1];
                        if (b.tran || b.turb) {
                            cti = st.ctau[is][ibl];
                            b.s2.s = cti;
                        }
                    }
                }

                if (b.simi || ibl == st.iblte[is] + 1) {
                    b.vs2[4][1] = 0.0f; b.vs2[4][2] = 0.0f; b.vs2[4][3] = 0.0f;
                    b.vs2[4][4] = b.s2.u_uei;
                    b.vsrez[4]  = ueref - b.s2.u;
                } else {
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

                    sennew = senswt * vztmp[4] * hkref / ueref;
                    if (itbl <= 5) sens = sennew;
                    else if (itbl <= 15) sens = 0.5f * (sens + sennew);

                    b.vs2[4][1] = 0.0f;
                    b.vs2[4][2] = b.s2.hk_t * hkref;
                    b.vs2[4][3] = b.s2.hk_d * hkref;
                    b.vs2[4][4] = (b.s2.hk_u * hkref + sens / ueref) * b.s2.u_uei;
                    b.vsrez[4]  = -(hkref * hkref) * (b.s2.hk / hkref - 1.0f) - sens * (b.s2.u / ueref - 1.0f);
                }

                gauss4(b.vs2, b.vsrez);

#if XFOIL_STRICT
                    dmax = mit_max(true, mit_max(true, std::fabs(b.vsrez[2] / thi), std::fabs(b.vsrez[3] / dsi)), std::fabs(b.vsrez[4] / uei));
#else
                    dmax = std::max({std::fabs(b.vsrez[2] / thi),
                                 std::fabs(b.vsrez[3] / dsi),
                                 std::fabs(b.vsrez[4] / uei)});
#endif
                if (ibl >= st.itran[is]) dmax = mit_max(XFOIL_STRICT, dmax, std::fabs(b.vsrez[1] / (10.0f * cti)));
                float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;

                if (ibl <  st.itran[is]) ami += rlx * b.vsrez[1];
                if (ibl >= st.itran[is]) cti += rlx * b.vsrez[1];
                thi += rlx * b.vsrez[2];
                dsi += rlx * b.vsrez[3];
                uei += rlx * b.vsrez[4];

                if (ibl >= st.itran[is]) {
                    cti = mit_min(XFOIL_STRICT, cti, 0.30f);
                    cti = mit_max(XFOIL_STRICT, cti, 1.0e-7f);
                }
                float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
                float msq = uei * uei * b.hstinv / (b.gm1bl * (1.0f - 0.5f * uei * uei * b.hstinv));
                float dsw = dsi - dswaki;
                dslim(dsw, thi, uei, msq, hklim);
                dsi = dsw + dswaki;

                if (dmax <= deps) { conv = true; break; }
            }

            if (!conv) {
                if ((XFOIL_STRICT ? !(dmax <= 0.1f) : dmax > 0.1f) && ibl > 3) {
                    if (ibl <= st.iblte[is]) {
                        float sr = XFOIL_STRICT ? std::pow(st.xssi[is][ibl] / st.xssi[is][ibm], 0.5f) : std::sqrt(st.xssi[is][ibl] / st.xssi[is][ibm]);
                        thi = st.thet[is][ibm] * sr;
                        dsi = st.dstr[is][ibm] * sr;
                        uei = st.uedg[is][ibm];
                    } else if (ibl == st.iblte[is] + 1) {
                        cti = cte; thi = tte; dsi = dte; uei = st.uedg[is][ibl - wake_restart];
                    } else {
                        thi = st.thet[is][ibm];
                        float ratlen = (st.xssi[is][ibl] - st.xssi[is][ibm]) / (10.0f * st.dstr[is][ibm]);
                        dsi = (st.dstr[is][ibm] + thi * ratlen) / (1.0f + ratlen);
                        uei = st.uedg[is][ibl - wake_restart];
                    }
                    if (ibl == st.itran[is]) cti = 0.05f;
                    if (ibl >  st.itran[is]) cti = st.ctau[is][ibm];
                }
                blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
                blkin(b);
                if (!b.simi && !b.turb) {
                    trchek2(b);
                    ami = b.s2.ampl;
                    st.itran[is] = b.tran ? ibl : (ibl + 2);
                }
#if XFOIL_STRICT // XFOIL sets the laminar or turbulent values first, then the wake's over them
                const int ityp = (ibl < st.itran[is]) ? 1 : 2;
                blvar(b, ityp);
                if (b.wake) blvar(b, 3);
                blmid(b, ityp);
                if (b.wake) blmid(b, 3);
#else
                if (ibl < st.itran[is]) { blvar(b, 1); blmid(b, 1); }
                else if (b.wake)        { blvar(b, 3); blmid(b, 3); }
                else                    { blvar(b, 2); blmid(b, 2); }
#endif
            }

            sens = sennew;
            ami_prev = ami;
            st.ctau[is][ibl] = (ibl < st.itran[is]) ? ami : cti;
            st.thet[is][ibl] = thi;
            st.dstr[is][ibl] = dsi;
            st.uedg[is][ibl] = uei;
            st.mass[is][ibl] = dsi * uei;
            st.tau[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.cf;
            st.dis[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.u * b.s2.di * b.s2.hs;
            st.ctq[is][ibl]  = b.s2.cq;
            st.delt[is][ibl] = b.s2.de;
            st.tstr[is][ibl] = b.s2.hs * b.s2.t;

            blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
            blkin(b);
            b.s1 = b.s2;

            if (b.tran || ibl == st.iblte[is]) {
                b.turb = true;
                st.tforce[is] = b.trforc;
                st.xssitr[is] = b.xt;
            }
            b.tran = false;
        }
    }
}

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
