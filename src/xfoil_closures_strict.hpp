#pragma once
// Strict mode only: XFOIL's closure formulas, written with the same order of
// operations as MIT's xblsys.f. In single precision the order decides the last digit.
// Included inside the strict copy's namespace by xfoil_bl.hpp.

inline void hkin(float h, float msq, float& hk, float& hk_h, float& hk_msq) {
    hk     = (h - 0.29f * msq) / (1.0f + 0.113f * msq);
    hk_h   = 1.0f / (1.0f + 0.113f * msq);
    hk_msq = (-0.29f - 0.113f * hk) / (1.0f + 0.113f * msq);
}

inline void hct(float hk, float msq, float& hc, float& hc_hk, float& hc_msq) {
    const float d = hk - 0.8f;
    hc     = msq * (0.064f / d + 0.251f);
    hc_hk  = msq * (-0.064f / (d * d));
    hc_msq = 0.064f / d + 0.251f;
}

inline void hsl(float hk, float /*rt*/, float /*msq*/, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    if (hk < 4.35f) {
        const float tmp = hk - 4.35f, t2 = tmp * tmp, t3 = t2 * tmp, hp = hk + 1.0f, th = tmp * hk;
        hs    = 0.0111f * t2 / hp - 0.0278f * t3 / hp + 1.528f - 0.0002f * (th * th);
        hs_hk = 0.0111f * (2.0f * tmp - t2 / hp) / hp
              - 0.0278f * (3.0f * t2 - t3 / hp) / hp
              - 0.0002f * 2.0f * tmp * hk * (tmp + hk);
    } else {
        const float d = hk - 4.35f;
        hs    = 0.015f * (d * d) / hk + 1.528f;
        hs_hk = 0.015f * 2.0f * d / hk - 0.015f * (d * d) / (hk * hk);
    }
    hs_rt = 0.0f;
    hs_msq = 0.0f;
}

inline void hst(float hk, float rt, float msq, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    constexpr float hsmin = 1.500f, dhsinf = 0.015f;
    float ho = 4.0f, ho_rt = 0.0f;
    if (rt > 400.0f) { ho = 3.0f + 400.0f / rt; ho_rt = -(400.0f / (rt * rt)); }
    float rtz = 200.0f, rtz_rt = 0.0f;
    if (rt > 200.0f) { rtz = rt; rtz_rt = 1.0f; }

    if (hk < ho) {
        const float hr    = (ho - hk) / (ho - 1.0f);
        const float hr_hk = -(1.0f / (ho - 1.0f));
        const float hr_rt = (1.0f - hr) / (ho - 1.0f) * ho_rt;
        const float c1 = 2.0f - hsmin - 4.0f / rtz, hp = hk + 0.5f, hr2 = hr * hr;
        hs    = c1 * hr2 * 1.5f / hp + hsmin + 4.0f / rtz;
        hs_hk = -(c1 * hr2 * 1.5f / (hp * hp)) + c1 * hr * 2.0f * 1.5f / hp * hr_hk;
        hs_rt = c1 * hr * 2.0f * 1.5f / hp * hr_rt + (hr2 * 1.5f / hp - 1.0f) * 4.0f / (rtz * rtz) * rtz_rt;
    } else {
        const float grt = fm::log(rtz), hdif = hk - ho, rtmp = hk - ho + 4.0f / grt;
        const float r2 = rtmp * rtmp, r3 = r2 * rtmp, hd2 = hdif * hdif;
        const float htmp    = 0.007f * grt / r2 + dhsinf / hk;
        const float htmp_hk = -0.014f * grt / r3 - dhsinf / (hk * hk);
        const float htmp_rt = -0.014f * grt / r3 * (-ho_rt - 4.0f / (grt * grt) / rtz * rtz_rt)
                            + 0.007f / r2 / rtz * rtz_rt;
        hs    = hd2 * htmp + hsmin + 4.0f / rtz;
        hs_hk = hdif * 2.0f * htmp + hd2 * htmp_hk;
        hs_rt = hd2 * htmp_rt - 4.0f / (rtz * rtz) * rtz_rt + hdif * 2.0f * htmp * (-ho_rt);
    }
    const float fm = 1.0f + 0.014f * msq;
    hs     = (hs + 0.028f * msq) / fm;
    hs_hk  = hs_hk / fm;
    hs_rt  = hs_rt / fm;
    hs_msq = 0.028f / fm - 0.014f * hs / fm;
}

inline void cfl(float hk, float rt, float /*msq*/, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    if (hk < 5.5f) {
        const float d = 5.5f - hk, tmp = d * d * d / (hk + 1.0f);
        cf    = (0.0727f * tmp - 0.07f) / rt;
        cf_hk = (-0.0727f * tmp * 3.0f / d - 0.0727f * tmp / (hk + 1.0f)) / rt;
    } else {
        const float d = hk - 4.5f, tmp = 1.0f - 1.0f / d;
        cf    = (0.015f * (tmp * tmp) - 0.07f) / rt;
        cf_hk = (0.015f * tmp * 2.0f / (d * d)) / rt;
    }
    cf_rt = -cf / rt;
    cf_msq = 0.0f;
}

inline void cft(float hk, float rt, float msq, float cffac, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    constexpr float gm1 = 1.4f - 1.0f;
    const float fc = std::sqrt(1.0f + 0.5f * gm1 * msq);
    const float grt = std::fmax(fm::log(rt / fc), 3.0f);
    const float gex = -1.74f - 0.31f * hk;
    const float hk_arg = -1.33f * hk;
    const float arg = -20.0f > hk_arg ? -20.0f : hk_arg; // not-a-number passes through, as in XFOIL
    const float thk = fm::tanh(4.0f - hk / 0.875f);
    const float cfo = cffac * (0.3f * fm::exp(arg) * fm::pow(grt / 2.3026f, gex));
    cf     = (cfo + 1.1e-4f * (thk - 1.0f)) / fc;
    cf_hk  = (-1.33f * cfo - 0.31f * fm::log(grt / 2.3026f) * cfo - 1.1e-4f * (1.0f - thk * thk) / 0.875f) / fc;
    cf_rt  = gex * cfo / (fc * grt) / rt;
    cf_msq = gex * cfo / (fc * grt) * (-0.25f * gm1 / (fc * fc)) - 0.25f * gm1 * cf / (fc * fc);
}

inline void dil(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    if (hk < 4.0f) {
        di    = (0.00205f * fm::pow(4.0f - hk, 5.5f) + 0.207f) / rt;
        di_hk = (-0.00205f * 5.5f * fm::pow(4.0f - hk, 4.5f)) / rt;
    } else {
        const float hkb = hk - 4.0f, h2 = hkb * hkb, den = 1.0f + 0.02f * h2;
        di    = (-0.0016f * h2 / den + 0.207f) / rt;
        di_hk = (-0.0016f * 2.0f * hkb * (1.0f / den - 0.02f * h2 / (den * den))) / rt;
    }
    di_rt = -di / rt;
}

inline void dilw(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    float hs, hs_hk, hs_rt, hs_msq;
    hsl(hk, rt, 0.0f, hs, hs_hk, hs_rt, hs_msq);
    const float om = 1.0f - 1.0f / hk;
    const float rcd    = 1.10f * (om * om) / hk;
    const float rcd_hk = -1.10f * om * 2.0f / (hk * hk * hk) - rcd / hk;
    di    = 2.0f * rcd / (hs * rt);
    di_hk = 2.0f * rcd_hk / (hs * rt) - (di / hs) * hs_hk;
    di_rt = -di / rt - (di / hs) * hs_rt;
}

// The part DAMPL and DAMPL2 share. extra is the 0.1*EXP(-20/(HK-1)) term, DAMPL2 only.
inline void dampl_envelope(float hk, float th, float rt, bool extra, float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    constexpr float dgr = 0.08f;
    const float hmi = 1.0f / (hk - 1.0f), hmi_hk = -(hmi * hmi);
    const float aa = 2.492f * fm::pow(hmi, 0.43f), aa_hk = (aa / hmi) * 0.43f * hmi_hk;
    const float bb = fm::tanh(14.0f * hmi - 9.24f), bb_hk = (1.0f - bb * bb) * 14.0f * hmi_hk;
    const float grc = aa + 0.7f * (bb + 1.0f), grc_hk = aa_hk + 0.7f * bb_hk;
    const float gr = fm::log10(rt), gr_rt = 1.0f / (2.3025851f * rt);
    if (gr < grc - dgr) { ax = ax_hk = ax_th = ax_rt = 0.0f; return; }

    const float rn = (gr - (grc - dgr)) / (2.0f * dgr);
    const float rn_hk = -(grc_hk / (2.0f * dgr)), rn_rt = gr_rt / (2.0f * dgr);
    float rfac = 1.0f, rfac_hk = 0.0f, rfac_rt = 0.0f;
    if (!(rn >= 1.0f)) {
        const float rn2 = rn * rn;
        rfac = 3.0f * rn2 - 2.0f * (rn2 * rn);
        const float rfac_rn = 6.0f * rn - 6.0f * rn2;
        rfac_hk = rfac_rn * rn_hk;
        rfac_rt = rfac_rn * rn_rt;
    }
    const float arg = 3.87f * hmi - 2.52f, arg_hk = 3.87f * hmi_hk;
    const float ex = fm::exp(-(arg * arg)), ex_hk = ex * (-2.0f * arg * arg_hk);
    const float dadr = 0.028f * (hk - 1.0f) - 0.0345f * ex, dadr_hk = 0.028f - 0.0345f * ex_hk;
    const float h2 = hmi * hmi;
    float af     = -0.05f + 2.7f * hmi - 5.5f * h2 + 3.0f * (h2 * hmi);
    float af_hmi = 2.7f - 11.0f * hmi + 9.0f * h2;
    if (extra) {
        const float eb = fm::exp(-20.0f * hmi);
        af = af + 0.1f * eb;
        af_hmi = af_hmi - 2.0f * eb;
    }
    const float af_hk = af_hmi * hmi_hk;
    ax    = (af * dadr / th) * rfac;
    ax_hk = (af_hk * dadr / th + af * dadr_hk / th) * rfac + (af * dadr / th) * rfac_hk;
    ax_th = -ax / th;
    ax_rt = (af * dadr / th) * rfac_rt;
}

inline void dampl(float hk, float th, float rt, float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    dampl_envelope(hk, th, rt, false, ax, ax_hk, ax_th, ax_rt);
}

inline void dampl2(float hk, float th, float rt, float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    constexpr float hk1 = 3.8f, hk2 = 4.2f;
    dampl_envelope(hk, th, rt, true, ax, ax_hk, ax_th, ax_rt);
    if (hk < hk1) return;
    const float gr = fm::log10(rt), gr_rt = 1.0f / (2.3025851f * rt);
    const float hn = (hk - hk1) / (hk2 - hk1), hn_hk = 1.0f / (hk2 - hk1);
    float hfac = 1.0f, hf_hk = 0.0f;
    if (!(hn >= 1.0f)) {
        const float hn2 = hn * hn;
        hfac  = 3.0f * hn2 - 2.0f * (hn2 * hn);
        hf_hk = (6.0f * hn - 6.0f * hn2) * hn_hk;
    }
    const float ax1 = ax, ax1_hk = ax_hk, ax1_th = ax_th, ax1_rt = ax_rt;
    const float e = fm::exp(-0.15f * (hk - 5.0f));
    const float gr0 = 0.30f + 0.35f * e, gr0_hk = -(0.35f * e * 0.15f);
    const float tnr = fm::tanh(1.2f * (gr - gr0));
    const float tnr_rt = (1.0f - tnr * tnr) * 1.2f * gr_rt, tnr_hk = -((1.0f - tnr * tnr) * 1.2f * gr0_hk);
    float ax2    = (0.086f * tnr - 0.25f / fm::pow(hk - 1.0f, 1.5f)) / th;
    float ax2_hk = (0.086f * tnr_hk + 1.5f * 0.25f / fm::pow(hk - 1.0f, 2.5f)) / th;
    float ax2_rt = (0.086f * tnr_rt) / th;
    float ax2_th = -ax2 / th;
    if (ax2 < 0.0f) ax2 = ax2_hk = ax2_rt = ax2_th = 0.0f;
    ax    = hfac * ax2    + (1.0f - hfac) * ax1;
    ax_hk = hfac * ax2_hk + (1.0f - hfac) * ax1_hk + hf_hk * (ax2 - ax1);
    ax_rt = hfac * ax2_rt + (1.0f - hfac) * ax1_rt;
    ax_th = hfac * ax2_th + (1.0f - hfac) * ax1_th;
}

// XBLSYS asks DAMPL for the same end of an interval many times over. The same numbers in give the same bits out.
inline void dampl_once(AmplMemo& m, int idamp, float hk, float t, float rt, float& ax, float& ax_hk, float& ax_t, float& ax_rt) {
    if (m.from != 1 + idamp || fm::bits(m.hk) != fm::bits(hk) || fm::bits(m.t) != fm::bits(t) || fm::bits(m.rt) != fm::bits(rt)) {
        m.from = 1 + idamp;
        m.hk = hk; m.t = t; m.rt = rt;
        if (idamp == 0) dampl(hk, t, rt, m.ax, m.ax_hk, m.ax_t, m.ax_rt);
        else            dampl2(hk, t, rt, m.ax, m.ax_hk, m.ax_t, m.ax_rt);
    }
    ax = m.ax; ax_hk = m.ax_hk; ax_t = m.ax_t; ax_rt = m.ax_rt;
}
