#pragma once
#include "xfoil_solver.hpp"
#include <complex>
#include <iomanip>

namespace xfoil {

// =========================================================================
// 1. EXTENDED GDES GEOMETRY TOOLS (exact ports of xgdes.f / xgeom.f)
// =========================================================================

inline void sopps(float& sopp, float si,
                  const float* x, const float* xp, const float* y, const float* yp,
                  const float* s, int n, float sle) {
    float slen = s[n] - s[1];
    float xle = seval(sle, x, xp, s, n);
    float yle = seval(sle, y, yp, s, n);
    float xte = 0.5f * (x[1] + x[n]);
    float yte = 0.5f * (y[1] + y[n]);
    float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float dxc = (xte - xle) / chord;
    float dyc = (yte - yle) / chord;

    int in = (si < sle) ? 1 : n;
    int inopp = (si < sle) ? n : 1;
    float sfrac = (si - sle) / (s[in] - sle);
    sopp = sle + sfrac * (s[inopp] - sle);
    if (std::fabs(sfrac) <= 1.0e-5f) {
        sopp = sle;
        return;
    }

    float xi = seval(si, x, xp, s, n);
    float yi = seval(si, y, yp, s, n);
    float xbar = (xi - xle) * dxc + (yi - yle) * dyc;

    for (int iter = 0; iter < 12; ++iter) {
        float xopp = seval(sopp, x, xp, s, n);
        float yopp = seval(sopp, y, yp, s, n);
        float xoppd = deval(sopp, x, xp, s, n);
        float yoppd = deval(sopp, y, yp, s, n);
        float res = (xopp - xle) * dxc + (yopp - yle) * dyc - xbar;
        float resd = xoppd * dxc + yoppd * dyc;
        if (std::fabs(res) / slen < 1.0e-5f) return;
        if (resd == 0.0f) break;
        float dsopp = -res / resd;
        sopp += dsopp;
        if (std::fabs(dsopp) / slen < 1.0e-5f) return;
    }
    sopp = sle + sfrac * (s[inopp] - sle);
}

inline void tccalc(const float* x, const float* xp, const float* y, const float* yp,
                   const float* s, int n,
                   float& thick, float& xthick, float& cambr, float& xcambr) {
    float sle = 0.0f;
    lefind(sle, x, xp, y, yp, s, n);
    float xle = seval(sle, x, xp, s, n);
    float yle = seval(sle, y, yp, s, n);
    float xte = 0.5f * (x[1] + x[n]);
    float yte = 0.5f * (y[1] + y[n]);
    float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float dxc = (xte - xle) / chord;
    float dyc = (yte - yle) / chord;

    thick = 0.0f; xthick = 0.0f;
    cambr = 0.0f; xcambr = 0.0f;
    for (int i = 1; i <= n; ++i) {
        float ybar = (y[i] - yle) * dxc - (x[i] - xle) * dyc;
        float sopp = 0.0f;
        sopps(sopp, s[i], x, xp, y, yp, s, n, sle);
        float xopp = seval(sopp, x, xp, s, n);
        float yopp = seval(sopp, y, yp, s, n);
        float ybarop = (yopp - yle) * dxc - (xopp - xle) * dyc;
        float yc = 0.5f * (ybar + ybarop);
        float yt = std::fabs(ybar - ybarop);
        if (std::fabs(yc) > std::fabs(cambr)) { cambr = yc; xcambr = xopp; }
        if (std::fabs(yt) > std::fabs(thick)) { thick = yt; xthick = xopp; }
    }
}

struct GeomSummary {
    float chord = 1.0f;
    float area  = 0.0f;
    float thick = 0.0f, xthick = 0.0f;
    float cambr = 0.0f, xcambr = 0.0f;
    float radle = 0.0f;
    float angte_deg = 0.0f;
};

inline GeomSummary geopar_summary(const AirfoilData& af, bool use_buffer = false) {
    GeomSummary g;
    const float* x  = use_buffer ? af.xb  : af.x;
    const float* xp = use_buffer ? af.xbp : af.xp;
    const float* y  = use_buffer ? af.yb  : af.y;
    const float* yp = use_buffer ? af.ybp : af.yp;
    const float* s  = use_buffer ? af.sb  : af.s;
    int n = use_buffer ? af.nb : af.n;
    if (n < 3) return g;

    float sle = 0.0f;
    lefind(sle, x, xp, y, yp, s, n);
    float xle = seval(sle, x, xp, s, n);
    float yle = seval(sle, y, yp, s, n);
    float xte = 0.5f * (x[1] + x[n]);
    float yte = 0.5f * (y[1] + y[n]);
    g.chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float cvle = curv(sle, x, xp, y, yp, s, n);
    if (std::fabs(cvle) > 0.001f * (s[n] - s[1])) g.radle = 1.0f / cvle;

    float ang1 = std::atan2(-yp[1], -xp[1]);
    float ang2 = atanc(yp[n], xp[n], ang1);
    g.angte_deg = (ang2 - ang1) / DTOR_F;

    float aint = 0.0f;
    for (int i = 1; i <= n; ++i) {
        int ip = (i == n) ? 1 : (i + 1);
        float dx = x[i] - x[ip];
        float ya = 0.5f * (y[i] + y[ip]);
        aint += ya * dx;
    }
    g.area = std::fabs(aint);
    tccalc(x, xp, y, yp, s, n, g.thick, g.xthick, g.cambr, g.xcambr);
    return g;
}

// Normalize buffer airfoil to unit chord with LE at (0,0) (exact xgeom.f NORM)
inline void gdes_norm(AirfoilData& af, bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);

    float xmax = 0.5f * (af.xb[1] + af.xb[nb]);
    float xmin = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float ymin = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float fudge = 1.0f / (xmax - xmin);
    for (int i = 1; i <= nb; ++i) {
        af.xb[i] = (af.xb[i] - xmin) * fudge;
        af.yb[i] = (af.yb[i] - ymin) * fudge;
    }
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    else af.paneled = false;
}

// Scale buffer airfoil by (xfac, yfac) (exact xgdes.f SCAL)
inline void gdes_scale(AirfoilData& af, float xfac, float yfac,
                       bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    for (int i = 1; i <= nb; ++i) {
        af.xb[i] *= xfac;
        af.yb[i] *= yfac;
    }
    if (xfac * yfac < 0.0f) {
        for (int i = 1; i <= nb / 2; ++i) {
            std::swap(af.xb[i], af.xb[nb - i + 1]);
            std::swap(af.yb[i], af.yb[nb - i + 1]);
        }
    }
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    else af.paneled = false;
}

// Rotate buffer airfoil clockwise by deg_cw degrees (exact xgdes.f ADEG / ROTATE)
inline void gdes_rotate(AirfoilData& af, float deg_cw,
                        bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    float arad = deg_cw * DTOR_F;
    float sa = std::sin(arad), ca = std::cos(arad);
    for (int i = 1; i <= nb; ++i) {
        float x0 = af.xb[i], y0 = af.yb[i];
        af.xb[i] =  x0 * ca + y0 * sa;
        af.yb[i] = -x0 * sa + y0 * ca;
    }
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    else af.paneled = false;
}

// Derotate buffer airfoil so chord line is horizontal (exact xgdes.f DERO)
inline float gdes_dero(AirfoilData& af, bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return 0.0f;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);
    float xle = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float yle = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float xte = 0.5f * (af.xb[1] + af.xb[nb]);
    float yte = 0.5f * (af.yb[1] + af.yb[nb]);
    float adeg = std::atan2(yte - yle, xte - xle) / DTOR_F;
    gdes_rotate(af, adeg, repanel, pp);
    return adeg;
}

// Scale leading-edge radius by rfac with blending distance doc (exact xgeom.f LERSCL)
inline void gdes_lerad(AirfoilData& af, float rfac, float doc = 1.0f,
                       bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    doc = std::max(doc, 0.001f);
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);

    float xle = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float yle = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float xte = 0.5f * (af.xb[1] + af.xb[nb]);
    float yte = 0.5f * (af.yb[1] + af.yb[nb]);
    float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float dxc = (xte - xle) / chord;
    float dyc = (yte - yle) / chord;
    float srfac = std::sqrt(std::fabs(rfac));

    std::vector<float> xnew(nb + 1), ynew(nb + 1);
    for (int i = 1; i <= nb; ++i) {
        float xbar = (af.xb[i] - xle) * dxc + (af.yb[i] - yle) * dyc;
        float ybar = (af.yb[i] - yle) * dxc - (af.xb[i] - xle) * dyc;
        float sopp = 0.0f;
        sopps(sopp, af.sb[i], af.xb, af.xbp, af.yb, af.ybp, af.sb, nb, af.sble);
        float xopp = seval(sopp, af.xb, af.xbp, af.sb, nb);
        float yopp = seval(sopp, af.yb, af.ybp, af.sb, nb);
        float ybarop = (yopp - yle) * dxc - (xopp - xle) * dyc;
        float xoc = xbar / chord;
        float arg = std::min(xoc / doc, 15.0f);
        float tfac = 1.0f - (1.0f - srfac) * std::exp(-arg);
        float ybarct = 0.5f * (ybar + ybarop) + tfac * 0.5f * (ybar - ybarop);
        xnew[i] = xle + xbar * dxc - ybarct * dyc;
        ynew[i] = yle + ybarct * dxc + xbar * dyc;
    }
    for (int i = 1; i <= nb; ++i) { af.xb[i] = xnew[i]; af.yb[i] = ynew[i]; }
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    else af.paneled = false;
}

// Scale thickness by tfac and camber by cfac (exact GDES TFAC / TSET)
inline void gdes_camb_thick(AirfoilData& af, float tfac, float cfac,
                            bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);

    float xle = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float yle = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float xte = 0.5f * (af.xb[1] + af.xb[nb]);
    float yte = 0.5f * (af.yb[1] + af.yb[nb]);
    float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float dxc = (xte - xle) / chord;
    float dyc = (yte - yle) / chord;

    std::vector<float> xnew(nb + 1), ynew(nb + 1);
    for (int i = 1; i <= nb; ++i) {
        float xbar = (af.xb[i] - xle) * dxc + (af.yb[i] - yle) * dyc;
        float ybar = (af.yb[i] - yle) * dxc - (af.xb[i] - xle) * dyc;
        float sopp = 0.0f;
        sopps(sopp, af.sb[i], af.xb, af.xbp, af.yb, af.ybp, af.sb, nb, af.sble);
        float xopp = seval(sopp, af.xb, af.xbp, af.sb, nb);
        float yopp = seval(sopp, af.yb, af.ybp, af.sb, nb);
        float ybarop = (yopp - yle) * dxc - (xopp - xle) * dyc;
        float yc = 0.5f * (ybar + ybarop);
        float yt = 0.5f * (ybar - ybarop);
        float ybarct = cfac * yc + tfac * yt;
        xnew[i] = xle + xbar * dxc - ybarct * dyc;
        ynew[i] = yle + ybarct * dxc + xbar * dyc;
    }
    for (int i = 1; i <= nb; ++i) { af.xb[i] = xnew[i]; af.yb[i] = ynew[i]; }
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    else af.paneled = false;
}

// Set target max thickness and/or camber directly (negative value keeps current)
inline void gdes_tset(AirfoilData& af, float target_thick, float target_cambr,
                      bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    float thick = 0, xth = 0, cambr = 0, xcm = 0;
    tccalc(af.xb, af.xbp, af.yb, af.ybp, af.sb, nb, thick, xth, cambr, xcm);
    float tfac = (target_thick >= 0.0f && thick > 1e-6f) ? (target_thick / thick) : 1.0f;
    float cfac = (target_cambr >= 0.0f && std::fabs(cambr) > 1e-6f) ? (target_cambr / cambr) : 1.0f;
    gdes_camb_thick(af, tfac, cfac, repanel, pp);
}

// Save airfoil coordinates in standard XFOIL / Selig format (SAVE)
inline bool save_airfoil_file(const AirfoilData& af, const std::string& path, bool use_buffer = false) {
    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) return false;
    std::fprintf(fp, "%s\n", af.name.empty() ? "XFOIL-TURBO" : af.name.c_str());
    int n = use_buffer ? af.nb : af.n;
    const float* x = use_buffer ? af.xb : af.x;
    const float* y = use_buffer ? af.yb : af.y;
    for (int i = 1; i <= n; ++i) {
        std::fprintf(fp, " %9.5f  %9.5f\n", x[i], y[i]);
    }
    std::fclose(fp);
    return true;
}

// =========================================================================
// 2. EXACT DUMP AND CPWR FILE WRITERS (matching xoper.f BLDUMP / CPDUMP)
// =========================================================================

inline bool write_dump_file(const SolverState& st, const AirfoilData& af, const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) return false;
    std::fprintf(fp, "#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H        CD       CT\n");

    float msq = st.minf * st.minf;
    constexpr float gamm1 = 0.4f;
    float hstinv = gamm1 * msq / (1.0f + 0.5f * gamm1 * msq);
    float tklam = st.tklam;
    float qinf = st.qinf;

    for (int i = 1; i <= st.n; ++i) {
        int is = (st.gam[i] < 0.0f) ? 1 : 0; // 0-indexed (0=top, 1=bot)
        float ds = 0.0f, th = 0.0f, cf = 0.0f, h = 1.0f, cdis = 0.0f, ct = 0.0f;
        int ibl = 1;
        if (st.lipan && st.lvisc) {
            if (is == 0) ibl = st.iblte[0] - i + 1;
            else         ibl = st.iblte[1] + i - st.n;
            ibl = std::max(1, std::min(ibl, st.nbl[is]));
            ds = st.dstr[is][ibl];
            th = st.thet[is][ibl];
            cf = st.tau[is][ibl] / (0.5f * qinf * qinf);
            h  = (th == 0.0f) ? 1.0f : (ds / th);
            cdis = st.dis[is][ibl] / (qinf * qinf * qinf);
            ct = st.ctau[is][ibl];
        }
        float gr = st.gam[i] / qinf;
        float ue = gr * (1.0f - tklam) / (1.0f - tklam * gr * gr);
        float amsq = ue * ue * hstinv / (gamm1 * (1.0f - 0.5f * ue * ue * hstinv));
        float hk = 1.0f, d1 = 0.0f, d2 = 0.0f;
        hkin(h, amsq, hk, d1, d2);
        std::fprintf(fp, " %8.5f %8.5f %8.5f %8.5f %9.6f %9.6f %9.6f %9.3f %9.6f %9.6f\n",
                     af.s[i], af.x[i], af.y[i], ue, ds, th, cf, hk, cdis, ct);
    }
    if (st.lwake && st.lipan && st.lvisc) {
        int is = 1;
        for (int i = st.n + 1; i <= st.n + st.nw; ++i) {
            int ibl = st.iblte[is] + i - st.n;
            ibl = std::max(1, std::min(ibl, st.nbl[is]));
            float ds = st.dstr[is][ibl];
            float th = st.thet[is][ibl];
            float h  = (th == 0.0f) ? 1.0f : (ds / th);
            float ui = st.uedg[is][ibl];
            float ur = ui / qinf;
            float ue = ur * (1.0f - tklam) / (1.0f - tklam * ur * ur);
            float amsq = ue * ue * hstinv / (gamm1 * (1.0f - 0.5f * ue * ue * hstinv));
            float hk = 1.0f, d1 = 0.0f, d2 = 0.0f;
            hkin(h, amsq, hk, d1, d2);
            float cdis = st.dis[is][ibl] / (qinf * qinf * qinf);
            float ct = st.ctau[is][ibl];
            std::fprintf(fp, " %8.5f %8.5f %8.5f %8.5f %9.6f %9.6f %9.6f %9.3f %9.6f %9.6f\n",
                         st.s[i], st.x[i], st.y[i], ue, ds, th, 0.0f, hk, cdis, ct);
        }
    }
    std::fclose(fp);
    return true;
}

inline bool write_cpwr_file(const SolverState& st, const AirfoilData& af, const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) return false;
    std::fprintf(fp, "%s\n", af.name.empty() ? "XFOIL-TURBO" : af.name.c_str());
    std::fprintf(fp, " Alfa = %9.5f Re = %12.3f Xflap,Yflap = %12.6f%12.6f\n",
                 st.adeg, st.reinf1, af.xbf, af.ybf);
    std::fprintf(fp, "#    x        y        Cp  \n");
    float beta = std::sqrt(std::max(1e-6f, 1.0f - st.minf * st.minf));
    float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    for (int i = 1; i <= st.n; ++i) {
        float gr = st.gam[i] / st.qinf;
        float cpinc = 1.0f - gr * gr;
        float cpcom = cpinc / (beta + bfac * cpinc);
        std::fprintf(fp, " %8.5f %8.5f %8.5f\n", af.x[i], af.y[i], cpcom);
    }
    std::fclose(fp);
    return true;
}

// =========================================================================
// 3. EXACT QDES MIXED-INVERSE SOLVER (exact port of xqdes.f MIXED + PSILIN)
// =========================================================================

inline float qincom_fn(float qc, float qinf, float tklam) {
    if (tklam < 1.0e-4f || std::fabs(qc) < 1.0e-4f) {
        return qc / (1.0f - tklam);
    }
    float tmp = 0.5f * (1.0f - tklam) * qinf / (qc * tklam);
    return qinf * tmp * (std::sqrt(1.0f + 1.0f / (tklam * tmp * tmp)) - 1.0f);
}

inline float qcomp_fn(float g, float qinf, float tklam) {
    float r = g / qinf;
    return g * (1.0f - tklam) / (1.0f - tklam * r * r);
}

struct QdesResult {
    bool  converged = false;
    int   iters     = 0;
    float dnmax     = 0.0f;
    float dgmax     = 0.0f;
    float cl        = 0.0f;
    float cm        = 0.0f;
    float qdof[4]   = {0, 0, 0, 0};
};

// Exact port of PSILIN with GEOLIN=.TRUE. for mixed-inverse geometry sensitivity (xpanel.f)
inline void psilin_geolin(
    int io, float xi, float yi, float nxi, float nyi,
    int n, const float* x, const float* y, const float* nx, const float* ny,
    const float* s, const float* apanel, const float* gam,
    bool sharp, float ante, float aste, float dste,
    float alfa, float qinf,
    const float* qf0, const float* qf1, const float* qf2, const float* qf3,
    bool geolin,
    float& psi, float& psi_ni,
    float* dzdg, float* dzdn, float* dqdg,
    float& z_qdof0, float& z_qdof1, float& z_qdof2, float& z_qdof3)
{
    const float seps = (s[n] - s[1]) * 1.0e-5f;
    const float cosa = std::cos(alfa);
    const float sina = std::sin(alfa);
    for (int j = 1; j <= n; ++j) {
        dzdg[j] = 0.0f;
        dzdn[j] = 0.0f;
        dqdg[j] = 0.0f;
    }
    z_qdof0 = z_qdof1 = z_qdof2 = z_qdof3 = 0.0f;
    psi = 0.0f;
    psi_ni = 0.0f;

    float scs = sharp ? 1.0f : (ante / dste);
    float sds = sharp ? 0.0f : (aste / dste);

    for (int jo = 1; jo <= n; ++jo) {
        int jp = (jo == n) ? 1 : (jo + 1);
        if (jo == n) {
            float dx = x[jo] - x[jp], dy = y[jo] - y[jp];
            if (dx * dx + dy * dy < seps * seps) break;
        }
        float dso = std::sqrt((x[jo] - x[jp]) * (x[jo] - x[jp]) + (y[jo] - y[jp]) * (y[jo] - y[jp]));
        if (dso == 0.0f) continue;
        float dsio = 1.0f / dso;
        float apan = apanel[jo];

        float rx1 = xi - x[jo], ry1 = yi - y[jo];
        float rx2 = xi - x[jp], ry2 = yi - y[jp];
        float sx = (x[jp] - x[jo]) * dsio;
        float sy = (y[jp] - y[jo]) * dsio;

        float x1 = sx * rx1 + sy * ry1;
        float x2 = sx * rx2 + sy * ry2;
        float yy = sx * ry1 - sy * rx1;
        float rs1 = rx1 * rx1 + ry1 * ry1;
        float rs2 = rx2 * rx2 + ry2 * ry2;

        float sgn = (io >= 1 && io <= n) ? 1.0f : (yy >= 0.0f ? 1.0f : -1.0f);
        float g1 = 0.0f, t1 = 0.0f, g2 = 0.0f, t2 = 0.0f;
        if (io != jo && rs1 > 0.0f) {
            g1 = std::log(rs1);
            t1 = std::atan2(sgn * x1, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F;
        }
        if (io != jp && rs2 > 0.0f) {
            g2 = std::log(rs2);
            t2 = std::atan2(sgn * x2, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F;
        }

        float x1i = sx * nxi + sy * nyi;
        float x2i = x1i;
        float yyi = sx * nyi - sy * nxi;

        float x1o = 0, x1p = 0, x2o = 0, x2p = 0, yyo = 0, yyp = 0;
        if (geolin) {
            float nxo = nx[jo], nyo = ny[jo];
            float nxp = nx[jp], nyp = ny[jp];
            x1o = -((rx1 - x1 * sx) * nxo + (ry1 - x1 * sy) * nyo) * dsio - (sx * nxo + sy * nyo);
            x1p =  ((rx1 - x1 * sx) * nxp + (ry1 - x1 * sy) * nyp) * dsio;
            x2o = -((rx2 - x2 * sx) * nxo + (ry2 - x2 * sy) * nyo) * dsio;
            x2p =  ((rx2 - x2 * sx) * nxp + (ry2 - x2 * sy) * nyp) * dsio - (sx * nxp + sy * nyp);
            yyo =  ((rx1 + x1 * sy) * nyo - (ry1 - x1 * sx) * nxo) * dsio - (sx * nyo - sy * nxo);
            yyp = -((rx1 - x1 * sy) * nyp - (ry1 + x1 * sx) * nxp) * dsio;
        }

        if (jo < n) {
            float dxinv = 1.0f / (x1 - x2);
            float psis = 0.5f * x1 * g1 - 0.5f * x2 * g2 + x2 - x1 + yy * (t1 - t2);
            float psid = ((x1 + x2) * psis + 0.5f * (rs2 * g2 - rs1 * g1 + x1 * x1 - x2 * x2)) * dxinv;

            float psx1 =  0.5f * g1;
            float psx2 = -0.5f * g2;
            float psyy = t1 - t2;

            float pdx1 = ((x1 + x2) * psx1 + psis - x1 * g1 - psid) * dxinv;
            float pdx2 = ((x1 + x2) * psx2 + psis + x2 * g2 + psid) * dxinv;
            float pdyy = ((x1 + x2) * psyy - yy * (g1 - g2)) * dxinv;

            float gsum = gam[jp] + gam[jo];
            float gdif = gam[jp] - gam[jo];

            psi += QOPI_F * (psis * gsum + psid * gdif);
            dzdg[jo] += QOPI_F * (psis - psid);
            dzdg[jp] += QOPI_F * (psis + psid);

            float psni = psx1 * x1i + psx2 * x2i + psyy * yyi;
            float pdni = pdx1 * x1i + pdx2 * x2i + pdyy * yyi;
            psi_ni += QOPI_F * (gsum * psni + gdif * pdni);
            dqdg[jo] += QOPI_F * (psni - pdni);
            dqdg[jp] += QOPI_F * (psni + pdni);

            if (geolin) {
                dzdn[jo] += QOPI_F * gsum * (psx1 * x1o + psx2 * x2o + psyy * yyo)
                          + QOPI_F * gdif * (pdx1 * x1o + pdx2 * x2o + pdyy * yyo);
                dzdn[jp] += QOPI_F * gsum * (psx1 * x1p + psx2 * x2p + psyy * yyp)
                          + QOPI_F * gdif * (pdx1 * x1p + pdx2 * x2p + pdyy * yyp);
                z_qdof0 += QOPI_F * ((psis - psid) * qf0[jo] + (psis + psid) * qf0[jp]);
                z_qdof1 += QOPI_F * ((psis - psid) * qf1[jo] + (psis + psid) * qf1[jp]);
                z_qdof2 += QOPI_F * ((psis - psid) * qf2[jo] + (psis + psid) * qf2[jp]);
                z_qdof3 += QOPI_F * ((psis - psid) * qf3[jo] + (psis + psid) * qf3[jp]);
            }
        } else {
            // TE panel
            float psig = 0.5f * yy * (g1 - g2) + x2 * (t2 - apan) - x1 * (t1 - apan);
            float pgam = 0.5f * x1 * g1 - 0.5f * x2 * g2 + x2 - x1 + yy * (t1 - t2);

            float psigx1 = -(t1 - apan), psigx2 = t2 - apan, psigyy = 0.5f * (g1 - g2);
            float pgamx1 =  0.5f * g1,   pgamx2 = -0.5f * g2, pgamyy = t1 - t2;

            float psigni = psigx1 * x1i + psigx2 * x2i + psigyy * yyi;
            float pgamni = pgamx1 * x1i + pgamx2 * x2i + pgamyy * yyi;

            float sigte =  0.5f * scs * (gam[jp] - gam[jo]);
            float gamte = -0.5f * sds * (gam[jp] - gam[jo]);

            psi += HOPI_F * (psig * sigte + pgam * gamte);
            dzdg[jo] += HOPI_F * (-psig * scs * 0.5f + pgam * sds * 0.5f);
            dzdg[jp] += HOPI_F * ( psig * scs * 0.5f - pgam * sds * 0.5f);

            psi_ni += HOPI_F * (psigni * sigte + pgamni * gamte);
            dqdg[jo] -= HOPI_F * (psigni * 0.5f * scs - pgamni * 0.5f * sds);
            dqdg[jp] += HOPI_F * (psigni * 0.5f * scs - pgamni * 0.5f * sds);

            if (geolin) {
                dzdn[jo] += HOPI_F * (psigx1 * x1o + psigx2 * x2o + psigyy * yyo) * sigte
                          + HOPI_F * (pgamx1 * x1o + pgamx2 * x2o + pgamyy * yyo) * gamte;
                dzdn[jp] += HOPI_F * (psigx1 * x1p + psigx2 * x2p + psigyy * yyp) * sigte
                          + HOPI_F * (pgamx1 * x1p + pgamx2 * x2p + pgamyy * yyp) * gamte;
                z_qdof0 += HOPI_F * (psig * scs - pgam * sds) * 0.5f * (qf0[jp] - qf0[jo]);
                z_qdof1 += HOPI_F * (psig * scs - pgam * sds) * 0.5f * (qf1[jp] - qf1[jo]);
                z_qdof2 += HOPI_F * (psig * scs - pgam * sds) * 0.5f * (qf2[jp] - qf2[jo]);
                z_qdof3 += HOPI_F * (psig * scs - pgam * sds) * 0.5f * (qf3[jp] - qf3[jo]);
            }
        }
    }

    psi    += qinf * (cosa * yi  - sina * xi);
    psi_ni += qinf * (cosa * nyi - sina * nxi);
}

// Smooth Qspec within [kq1, kq2] (1-indexed, exact xqdes.f SMOOQ)
inline void smooq(std::vector<float>& qspec, const std::vector<float>& sspec,
                  int kq1, int kq2, bool lqslop = false) {
    int nsp = static_cast<int>(sspec.size()) - 1;
    if (kq2 - kq1 < 2 || kq1 < 1 || kq2 > nsp) return;
    float smool = 0.002f * (sspec[nsp] - sspec[1]);
    float smoosq = smool * smool;
    int m = kq2 - kq1 + 1;
    std::vector<float> w1(m + 2, 0.0f), w2(m + 2, 1.0f), w3(m + 2, 0.0f), rhs(m + 2, 0.0f);
    for (int idx = 1; idx <= m; ++idx) rhs[idx] = qspec[kq1 + idx - 1];
    for (int idx = 2; idx <= m - 1; ++idx) {
        int i = kq1 + idx - 1;
        float dsm = sspec[i] - sspec[i - 1];
        float dsp = sspec[i + 1] - sspec[i];
        float dso = 0.5f * (sspec[i + 1] - sspec[i - 1]);
        w1[idx] = smoosq * (-1.0f / dsm) / dso;
        w2[idx] = smoosq * (1.0f / dsp + 1.0f / dsm) / dso + 1.0f;
        w3[idx] = smoosq * (-1.0f / dsp) / dso;
    }
    w2[1] = 1.0f; w3[1] = 0.0f;
    w1[m] = 0.0f; w2[m] = 1.0f;
    if (lqslop && m >= 4) {
        int i1 = kq1 + 1;
        float dsm = sspec[i1] - sspec[i1 - 1], dsp = sspec[i1 + 1] - sspec[i1], ds = sspec[i1 + 1] - sspec[i1 - 1];
        w1[2] = -1.0f / dsm - (dsm / ds) / dsm;
        w2[2] =  1.0f / dsm + (dsm / ds) / dsm + (dsm / ds) / dsp;
        w3[2] = -(dsm / ds) / dsp;
        rhs[2] = w1[2] * qspec[i1 - 1] + w2[2] * qspec[i1] + w3[2] * qspec[i1 + 1];

        int i2 = kq2 - 1;
        dsm = sspec[i2] - sspec[i2 - 1]; dsp = sspec[i2 + 1] - sspec[i2]; ds = sspec[i2 + 1] - sspec[i2 - 1];
        w1[m - 1] =  (dsp / ds) / dsm;
        w2[m - 1] = -1.0f / dsp - (dsp / ds) / dsp - (dsp / ds) / dsm;
        w3[m - 1] =  1.0f / dsp + (dsp / ds) / dsp;
        rhs[m - 1] = w1[m - 1] * qspec[i2 - 1] + w2[m - 1] * qspec[i2] + w3[m - 1] * qspec[i2 + 1];
    }
    trisol(w2.data(), w1.data(), w3.data(), rhs.data(), m);
    for (int idx = 1; idx <= m; ++idx) qspec[kq1 + idx - 1] = rhs[idx];
}

// Execute exact QDES mixed-inverse design (xqdes.f MIXED)
// Input: af (current airfoil), alpha_deg, minf, iq1..iq2 (1-indexed segment on 1..af.n),
//        qspec_incomp[1..af.n] (specified incompressible speed; only [iq1..iq2] is enforced as target!).
// Output: updates af.x[1..n], af.y[1..n] (and splines/normals/inviscid cache invalidated).
inline QdesResult qdes_mixed_inverse(
    AirfoilData& af,
    float alpha_deg, float minf,
    int iq1, int iq2,
    const std::vector<float>& qspec_incomp,
    int niterq = 10,
    bool lcpxx = false)
{
    ensure_airfoil_inviscid(af);
    const int n = af.n;
    const float alfa = alpha_deg * DTOR_F;
    const float cosa = std::cos(alfa), sina = std::sin(alfa);
    const float qinf = 1.0f;

    std::vector<float> gam(n + 2, 0.0f), gam_a(n + 2, 0.0f);
    for (int i = 1; i <= n; ++i) {
        gam[i]   =  cosa * af.gamu[i][0] + sina * af.gamu[i][1];
        gam_a[i] = -sina * af.gamu[i][0] + cosa * af.gamu[i][1];
    }
    float psio = cosa * af.gamu[n + 1][0] + sina * af.gamu[n + 1][1];

    iq1 = std::max(1, std::min(iq1, n));
    iq2 = std::max(1, std::min(iq2, n));
    if (iq1 > iq2) std::swap(iq1, iq2);

    scalc(af.x, af.y, af.s, n);
    std::vector<float> qf0(n + 2, 0.0f), qf1(n + 2, 0.0f), qf2(n + 2, 0.0f), qf3(n + 2, 0.0f);
    float qdof0 = 0.0f, qdof1 = 0.0f, qdof2 = 0.0f, qdof3 = 0.0f;
    for (int i = iq1; i <= iq2; ++i) {
        float fs = (af.s[i] - af.s[iq1]) / std::max(1e-12f, af.s[iq2] - af.s[iq1]);
        qf0[i] = 1.0f - fs;
        qf1[i] = fs;
        if (lcpxx) {
            qf2[i] = std::exp(-5.0f * fs);
            qf3[i] = std::exp(-5.0f * (1.0f - fs));
        }
        gam[i] = qspec_incomp[i] + qdof0 * qf0[i] + qdof1 * qf1[i] + qdof2 * qf2[i] + qdof3 * qf3[i];
    }

    const int nsys = n + 5;
    std::vector<double> Q(static_cast<size_t>(nsys) * nsys, 0.0);
    std::vector<double> DQ(nsys, 0.0);
    std::vector<float> dzdg(n + 2), dzdn(n + 2), dqdg(n + 2);

    auto q_at = [&](int r, int c) -> double& { return Q[(r - 1) * nsys + (c - 1)]; };
    auto gamlin = [&](int r, int j, float coef) {
        if (j >= iq1 && j <= iq2) {
            q_at(r, n + 2) += coef * qf0[j];
            q_at(r, n + 3) += coef * qf1[j];
            q_at(r, n + 4) += coef * qf2[j];
            q_at(r, n + 5) += coef * qf3[j];
        } else {
            q_at(r, j) += coef;
        }
    };

    QdesResult res_out;
    for (int iter = 1; iter <= niterq; ++iter) {
        res_out.iters = iter;
        std::fill(Q.begin(), Q.end(), 0.0);
        std::fill(DQ.begin(), DQ.end(), 0.0);

        ncalc(af.x, af.y, af.s, n, af.nx, af.ny);
        apcalc(af);
        tecalc(af);

        for (int i = 1; i <= n; ++i) {
            float psi = 0.0f, psi_n = 0.0f;
            float zq0 = 0, zq1 = 0, zq2 = 0, zq3 = 0;
            psilin_geolin(i, af.x[i], af.y[i], af.nx[i], af.ny[i],
                          n, af.x, af.y, af.nx, af.ny, af.s, af.apanel, gam.data(),
                          af.sharp, af.ante, af.aste, af.dste, alfa, qinf,
                          qf0.data(), qf1.data(), qf2.data(), qf3.data(), true,
                          psi, psi_n, dzdg.data(), dzdn.data(), dqdg.data(), zq0, zq1, zq2, zq3);
            dzdn[i] += psi_n;
            for (int j = 1; j <= iq1 - 1; ++j) q_at(i, j) += dzdg[j];
            for (int j = iq1; j <= iq2; ++j)   q_at(i, j) += dzdn[j];
            for (int j = iq2 + 1; j <= n; ++j) q_at(i, j) += dzdg[j];
            DQ[i - 1] = psio - psi;
            q_at(i, n + 1) -= 1.0;
            q_at(i, n + 2) += zq0;
            q_at(i, n + 3) += zq1;
            q_at(i, n + 4) += zq2;
            q_at(i, n + 5) += zq3;
        }

        // Kutta condition
        DQ[n] = -(gam[1] + gam[n]);
        gamlin(n + 1, 1, 1.0f);
        gamlin(n + 1, n, 1.0f);

        if (af.sharp) {
            segspl(af.x, af.xp, af.s, n);
            segspl(af.y, af.yp, af.s, n);
            float ag1 = std::atan2(-af.yp[1], -af.xp[1]);
            float ag2 = atanc(af.yp[n], af.xp[n], ag1);
            float abis = 0.5f * (ag1 + ag2);
            float cbis = std::cos(abis), sbis = std::sin(abis);
            float ds1 = std::sqrt((af.x[1] - af.x[2]) * (af.x[1] - af.x[2]) + (af.y[1] - af.y[2]) * (af.y[1] - af.y[2]));
            float ds2 = std::sqrt((af.x[n] - af.x[n - 1]) * (af.x[n] - af.x[n - 1]) + (af.y[n] - af.y[n - 1]) * (af.y[n] - af.y[n - 1]));
            float dsmin = std::min(ds1, ds2);
            float xbis = af.xte - 0.1f * dsmin * cbis;
            float ybis = af.yte - 0.1f * dsmin * sbis;

            float psi = 0.0f, qbis = 0.0f, zq0 = 0, zq1 = 0, zq2 = 0, zq3 = 0;
            psilin_geolin(0, xbis, ybis, -sbis, cbis,
                          n, af.x, af.y, af.nx, af.ny, af.s, af.apanel, gam.data(),
                          af.sharp, af.ante, af.aste, af.dste, alfa, qinf,
                          qf0.data(), qf1.data(), qf2.data(), qf3.data(), false,
                          psi, qbis, dzdg.data(), dzdn.data(), dqdg.data(), zq0, zq1, zq2, zq3);
            for (int j = 1; j <= nsys; ++j) q_at(n, j) = 0.0;
            for (int j = 1; j <= n; ++j) gamlin(n, j, dqdg[j]);
            q_at(n, n + 1) = 0.0;
            DQ[n - 1] = -qbis;
        }

        // Pinned IQ1 and IQ2 conditions
        q_at(n + 2, iq1) = 1.0; DQ[n + 1] = 0.0;
        q_at(n + 3, iq2) = 1.0; DQ[n + 2] = 0.0;

        if (iq1 > 1 && lcpxx) {
            float r = gam[iq1 - 1] - 2.0f * gam[iq1] + gam[iq1 + 1]
                    - (qspec_incomp[iq1 - 1] - 2.0f * qspec_incomp[iq1] + qspec_incomp[iq1 + 1]);
            gamlin(n + 4, iq1 - 1,  1.0f);
            gamlin(n + 4, iq1,     -2.0f);
            gamlin(n + 4, iq1 + 1,  1.0f);
            DQ[n + 3] = -r;
        } else {
            q_at(n + 4, n + 4) = 1.0; DQ[n + 3] = -qdof2;
        }

        if (iq2 < n && lcpxx) {
            float r = gam[iq2 - 1] - 2.0f * gam[iq2] + gam[iq2 + 1]
                    - (qspec_incomp[iq2 - 1] - 2.0f * qspec_incomp[iq2] + qspec_incomp[iq2 + 1]);
            gamlin(n + 5, iq2 - 1,  1.0f);
            gamlin(n + 5, iq2,     -2.0f);
            gamlin(n + 5, iq2 + 1,  1.0f);
            DQ[n + 4] = -r;
        } else {
            q_at(n + 5, n + 5) = 1.0; DQ[n + 4] = -qdof3;
        }

        // Dense Gaussian elimination with partial pivoting (double precision)
        for (int np = 0; np < nsys; ++np) {
            int piv = np;
            double amax = std::fabs(Q[np * nsys + np]);
            for (int r = np + 1; r < nsys; ++r) {
                double v = std::fabs(Q[r * nsys + np]);
                if (v > amax) { amax = v; piv = r; }
            }
            if (amax < 1e-30) break;
            if (piv != np) {
                for (int c = np; c < nsys; ++c) std::swap(Q[np * nsys + c], Q[piv * nsys + c]);
                std::swap(DQ[np], DQ[piv]);
            }
            double invp = 1.0 / Q[np * nsys + np];
            for (int r = np + 1; r < nsys; ++r) {
                double f = Q[r * nsys + np] * invp;
                if (f == 0.0) continue;
                for (int c = np + 1; c < nsys; ++c) Q[r * nsys + c] -= f * Q[np * nsys + c];
                DQ[r] -= f * DQ[np];
            }
        }
        for (int r = nsys - 1; r >= 0; --r) {
            double ssum = DQ[r];
            for (int c = r + 1; c < nsys; ++c) ssum -= Q[r * nsys + c] * DQ[c];
            DQ[r] = (std::fabs(Q[r * nsys + r]) > 1e-30) ? (ssum / Q[r * nsys + r]) : 0.0;
        }

        float dnmax = 0.0f, dgmax = 0.0f;
        for (int i = 1; i <= iq1 - 1; ++i) {
            float d = static_cast<float>(DQ[i - 1]);
            gam[i] += d;
            if (std::fabs(d) > std::fabs(dgmax)) dgmax = d;
        }
        for (int i = iq1; i <= iq2; ++i) {
            float d = static_cast<float>(DQ[i - 1]);
            af.x[i] += af.nx[i] * d;
            af.y[i] += af.ny[i] * d;
            if (std::fabs(d) > std::fabs(dnmax)) dnmax = d;
        }
        for (int i = iq2 + 1; i <= n; ++i) {
            float d = static_cast<float>(DQ[i - 1]);
            gam[i] += d;
            if (std::fabs(d) > std::fabs(dgmax)) dgmax = d;
        }

        psio  += static_cast<float>(DQ[n]);
        qdof0 += static_cast<float>(DQ[n + 1]);
        qdof1 += static_cast<float>(DQ[n + 2]);
        qdof2 += static_cast<float>(DQ[n + 3]);
        qdof3 += static_cast<float>(DQ[n + 4]);

        scalc(af.x, af.y, af.s, n);
        for (int i = iq1; i <= iq2; ++i) {
            gam[i] = qspec_incomp[i] + qdof0 * qf0[i] + qdof1 * qf1[i] + qdof2 * qf2[i] + qdof3 * qf3[i];
        }
        segspl(af.x, af.xp, af.s, n);
        segspl(af.y, af.yp, af.s, n);
        lefind(af.sle, af.x, af.xp, af.y, af.yp, af.s, n);
        af.xle = seval(af.sle, af.x, af.xp, af.s, n);
        af.yle = seval(af.sle, af.y, af.yp, af.s, n);
        af.xte = 0.5f * (af.x[1] + af.x[n]);
        af.yte = 0.5f * (af.y[1] + af.y[n]);
        af.chord = std::sqrt((af.xte - af.xle) * (af.xte - af.xle) + (af.yte - af.yle) * (af.yte - af.yle));
        tecalc(af);

        // Compute CL & CM
        float beta = std::sqrt(std::max(1e-6f, 1.0f - minf * minf));
        float bfac = 0.5f * minf * minf / (1.0f + beta);
        float cl = 0.0f, cm = 0.0f;
        float cp1 = (1.0f - gam[1] * gam[1]) / (beta + bfac * (1.0f - gam[1] * gam[1]));
        for (int i = 1; i <= n; ++i) {
            int ip = (i == n) ? 1 : (i + 1);
            float ci = 1.0f - gam[ip] * gam[ip];
            float cp2 = ci / (beta + bfac * ci);
            float dx = (af.x[ip] - af.x[i]) * cosa + (af.y[ip] - af.y[i]) * sina;
            float dy = (af.y[ip] - af.y[i]) * cosa - (af.x[ip] - af.x[i]) * sina;
            float ax = 0.5f * (af.x[ip] + af.x[i]) * cosa + 0.5f * (af.y[ip] + af.y[i]) * sina;
            float ay = 0.5f * (af.y[ip] + af.y[i]) * cosa - 0.5f * (af.x[ip] + af.x[i]) * sina;
            float ag = 0.5f * (cp1 + cp2), dg = cp2 - cp1;
            cl += dx * ag;
            cm -= dx * (ag * (ax - af.xcmref) + dg * dx / 12.0f) + dy * (ag * (ay - af.ycmref) + dg * dy / 12.0f);
            cp1 = cp2;
        }
        res_out.dnmax = dnmax;
        res_out.dgmax = dgmax;
        res_out.cl = cl;
        res_out.cm = cm;
        res_out.qdof[0] = qdof0; res_out.qdof[1] = qdof1;
        res_out.qdof[2] = qdof2; res_out.qdof[3] = qdof3;

        if (std::fabs(dnmax) < 5.0e-5f && std::fabs(dgmax) < 5.0e-4f) {
            res_out.converged = true;
            break;
        }
    }

    ncalc(af.x, af.y, af.s, n, af.nx, af.ny);
    apcalc(af);
    af.lgamu = af.lqaij = af.ladij = false;
    af.paneled = false;
    return res_out;
}

// =========================================================================
// 4. EXACT MDES FULL-INVERSE CONFORMAL MAPPING (exact port of xmdes.f)
// =========================================================================

struct MdesSession {
    using cpx = std::complex<double>;
    static constexpr int NC = 257;
    static constexpr int MC = NC / 4;   // 64
    static constexpr int MCT = NC / 16; // 16

    double dwc = 0.0;
    double agte = 0.0;
    double qimold = 0.0;
    cpx dzte{0.0, 0.0};
    cpx chordz{1.0, 0.0};
    cpx zleold{0.0, 0.0};

    std::vector<double> wc;                 // [1..NC]
    std::vector<double> sc, scold;          // [1..NC]
    std::vector<double> xcold, ycold;       // [1..NC]
    std::vector<cpx> eiw;                   // (ic-1)*(MC+1) + m
    std::vector<cpx> cn;                    // [0..MC]
    std::vector<cpx> piq;                   // [1..NC]
    std::vector<cpx> zc;                    // [1..NC]
    std::vector<cpx> zc_cn;                 // (ic-1)*(MCT+1) + m
    std::vector<cpx> zcoldw;                // [1..NC]
    std::vector<float> qspec, sspec;        // [1..NC]
    bool initialized = false;

    cpx& EIW(int ic, int m) { return eiw[(ic - 1) * (MC + 1) + m]; }
    const cpx& EIW(int ic, int m) const { return eiw[(ic - 1) * (MC + 1) + m]; }
    cpx& ZC_CN(int ic, int m) { return zc_cn[(ic - 1) * (MCT + 1) + m]; }

    void eiwset() {
        wc.assign(NC + 1, 0.0);
        sc.assign(NC + 1, 0.0); scold.assign(NC + 1, 0.0);
        xcold.assign(NC + 1, 0.0); ycold.assign(NC + 1, 0.0);
        eiw.assign(static_cast<size_t>(NC) * (MC + 1), cpx(0.0, 0.0));
        cn.assign(MC + 1, cpx(0.0, 0.0));
        piq.assign(NC + 1, cpx(0.0, 0.0));
        zc.assign(NC + 1, cpx(0.0, 0.0));
        zc_cn.assign(static_cast<size_t>(NC) * (MCT + 1), cpx(0.0, 0.0));
        zcoldw.assign(NC + 1, cpx(0.0, 0.0));
        qspec.assign(NC + 1, 0.0f); sspec.assign(NC + 1, 0.0f);

        const double pi = std::acos(-1.0);
        dwc = 2.0 * pi / static_cast<double>(NC - 1);
        for (int ic = 1; ic <= NC; ++ic) {
            wc[ic] = dwc * static_cast<double>(ic - 1);
            EIW(ic, 0) = cpx(1.0, 0.0);
            EIW(ic, 1) = cpx(std::cos(wc[ic]), std::sin(wc[ic]));
        }
        for (int m = 2; m <= MC; ++m) {
            for (int ic = 1; ic <= NC; ++ic) {
                int ic1 = (m * (ic - 1)) % (NC - 1) + 1;
                EIW(ic, m) = EIW(ic1, 1);
            }
        }
    }

    void ftp() {
        const double pi = std::acos(-1.0);
        for (int m = 0; m <= MC; ++m) {
            cpx zsum(0.0, 0.0);
            for (int ic = 2; ic <= NC - 1; ++ic) zsum += piq[ic] * EIW(ic, m);
            cn[m] = (0.5 * (piq[1] * EIW(1, m) + piq[NC] * EIW(NC, m)) + zsum) * (dwc / pi);
        }
        cn[0] *= 0.5;
    }

    void piqsum() {
        for (int ic = 1; ic <= NC; ++ic) {
            cpx zsum(0.0, 0.0);
            for (int m = 0; m <= MC; ++m) zsum += cn[m] * std::conj(EIW(ic, m));
            piq[ic] = zsum;
        }
    }

    cpx zlefind() const {
        const double pi = std::acos(-1.0);
        cpx zte = 0.5 * (zc[1] + zc[NC]);
        double dmax = 0.0;
        int icle = 1;
        for (int ic = 1; ic <= NC; ++ic) {
            double d = std::abs(zc[ic] - zte);
            if (d > dmax) { dmax = d; icle = ic; }
        }
        constexpr int NTX = 33;
        int ic1 = std::max(icle - (NTX - 1) / 2, 1);
        int ic2 = std::min(icle + (NTX - 1) / 2, NC);
        int nic = ic2 - ic1 + 1;

        auto dzdw_at = [&](int ic) -> cpx {
            double sinw = 2.0 * std::sin(0.5 * wc[ic]);
            double sinwe = (sinw > 0.0) ? std::pow(sinw, 1.0 - agte) : 0.0;
            double hwc = 0.5 * (wc[ic] - pi) * (1.0 + agte) - 0.5 * pi;
            return sinwe * std::exp(piq[ic] + cpx(0.0, hwc));
        };
        cpx dzdw1 = dzdw_at(ic1), dzdw2 = dzdw_at(ic2);

        std::vector<float> xc(nic + 1), yc(nic + 1), xcw(nic + 1), ycw(nic + 1), wsub(nic + 1);
        for (int ic = ic1; ic <= ic2; ++ic) {
            int i = ic - ic1 + 1;
            xc[i] = static_cast<float>(zc[ic].real());
            yc[i] = static_cast<float>(zc[ic].imag());
            wsub[i] = static_cast<float>(wc[ic]);
        }
        splind(xc.data(), xcw.data(), wsub.data(), nic, static_cast<float>(dzdw1.real()), static_cast<float>(dzdw2.real()));
        splind(yc.data(), ycw.data(), wsub.data(), nic, static_cast<float>(dzdw1.imag()), static_cast<float>(dzdw2.imag()));

        float xcte = static_cast<float>(zte.real()), ycte = static_cast<float>(zte.imag());
        float wcle = static_cast<float>(wc[icle]);
        bool ok = false;
        for (int it = 0; it < 10; ++it) {
            float xcle = seval(wcle, xc.data(), xcw.data(), wsub.data(), nic);
            float ycle = seval(wcle, yc.data(), ycw.data(), wsub.data(), nic);
            float dxdw = deval(wcle, xc.data(), xcw.data(), wsub.data(), nic);
            float dydw = deval(wcle, yc.data(), ycw.data(), wsub.data(), nic);
            float dxdd = d2val(wcle, xc.data(), xcw.data(), wsub.data(), nic);
            float dydd = d2val(wcle, yc.data(), ycw.data(), wsub.data(), nic);
            float xch = xcle - xcte, ych = ycle - ycte;
            float res = xch * dxdw + ych * dydw;
            float resw = dxdw * dxdw + dydw * dydw + xch * dxdd + ych * dydd;
            float dw = -res / resw;
            wcle += dw;
            if (std::fabs(dw) < 1.0e-5f) { ok = true; break; }
        }
        if (!ok) wcle = static_cast<float>(wc[icle]);
        float xcle = seval(wcle, xc.data(), xcw.data(), wsub.data(), nic);
        float ycle = seval(wcle, yc.data(), ycw.data(), wsub.data(), nic);
        return cpx(xcle, ycle);
    }

    void zccalc(int mtest) {
        const double pi = std::acos(-1.0);
        zc[1] = cpx(4.0, 0.0);
        for (int m = 1; m <= mtest; ++m) ZC_CN(1, m) = cpx(0.0, 0.0);
        auto dzdw_at = [&](int ic) -> cpx {
            double sinw = 2.0 * std::sin(0.5 * wc[ic]);
            double sinwe = (sinw > 0.0) ? std::pow(sinw, 1.0 - agte) : 0.0;
            double hwc = 0.5 * (wc[ic] - pi) * (1.0 + agte) - 0.5 * pi;
            return sinwe * std::exp(piq[ic] + cpx(0.0, hwc));
        };
        cpx dzdw1 = dzdw_at(1);
        for (int ic = 2; ic <= NC; ++ic) {
            cpx dzdw2 = dzdw_at(ic);
            zc[ic] = 0.5 * (dzdw1 + dzdw2) * dwc + zc[ic - 1];
            cpx dz_piq1 = 0.5 * dzdw1 * dwc;
            cpx dz_piq2 = 0.5 * dzdw2 * dwc;
            for (int m = 1; m <= mtest; ++m) {
                ZC_CN(ic, m) = dz_piq1 * std::conj(EIW(ic - 1, m))
                             + dz_piq2 * std::conj(EIW(ic, m))
                             + ZC_CN(ic - 1, m);
            }
            dzdw1 = dzdw2;
        }
        sc[1] = 0.0;
        for (int ic = 2; ic <= NC; ++ic) sc[ic] = sc[ic - 1] + std::abs(zc[ic] - zc[ic - 1]);
        double slen = sc[NC];
        for (int ic = 1; ic <= NC; ++ic) sc[ic] /= slen;
    }

    void zcnorm(int mtest) {
        cpx zle = zlefind();
        for (int ic = 1; ic <= NC; ++ic) zc[ic] -= zle;
        cpx zte = 0.5 * (zc[1] + zc[NC]);
        std::vector<cpx> zte_cn(mtest + 1);
        for (int m = 1; m <= mtest; ++m) zte_cn[m] = 0.5 * (ZC_CN(1, m) + ZC_CN(NC, m));
        for (int ic = 1; ic <= NC; ++ic) {
            cpx zcnew = chordz * zc[ic] / zte;
            cpx zc_zte = -zcnew / zte;
            zc[ic] = zcnew;
            for (int m = 1; m <= mtest; ++m) {
                ZC_CN(ic, m) = chordz * ZC_CN(ic, m) / zte + zc_zte * zte_cn[m];
            }
        }
        double qimoff = -std::imag(std::log(chordz / zte));
        cn[0] -= cpx(0.0, qimoff);
        for (int ic = 1; ic <= NC; ++ic) zc[ic] += zleold;
    }

    void init(const AirfoilData& af, float alpha_deg = 0.0f, float minf = 0.0f) {
        eiwset();
        const double pi = std::acos(-1.0);
        const int n = af.n;
        agte = (std::atan2(static_cast<double>(af.xp[n]), -static_cast<double>(af.yp[n]))
              - std::atan2(static_cast<double>(af.xp[1]), -static_cast<double>(af.yp[1]))) / pi - 1.0;
        double ag0 = std::atan2(static_cast<double>(af.xp[1]), -static_cast<double>(af.yp[1]));
        double qim0 = ag0 + 0.5 * pi * (1.0 + agte);

        double xle = seval(af.sle, af.x, af.xp, af.s, n);
        double yle = seval(af.sle, af.y, af.yp, af.s, n);
        dzte   = cpx(af.x[1] - af.x[n], af.y[1] - af.y[n]);
        chordz = cpx(0.5 * (af.x[1] + af.x[n]) - xle, 0.5 * (af.y[1] + af.y[n]) - yle);
        zleold = cpx(xle, yle);

        double cvle = curv(af.sle, af.x, af.xp, af.y, af.yp, af.s, n) * af.s[n];
        double dsdwle = std::max(1.0e-3, 0.5 / std::max(1e-6, std::fabs(cvle)));
        double tops = af.sle / af.s[n];
        double bots = (af.s[n] - af.sle) / af.s[n];

        double wwt = 1.0 - 2.0 * dsdwle / tops;
        for (int ic = 1; ic <= (NC - 1) / 2 + 1; ++ic) {
            sc[ic] = tops * (1.0 - std::cos(wwt * wc[ic])) / (1.0 - std::cos(wwt * pi));
        }
        wwt = 1.0 - 2.0 * dsdwle / bots;
        for (int ic = (NC - 1) / 2 + 2; ic <= NC; ++ic) {
            sc[ic] = 1.0 - bots * (1.0 - std::cos(wwt * (wc[NC] - wc[ic]))) / (1.0 - std::cos(wwt * pi));
        }

        for (int ipass = 0; ipass < 30; ++ipass) {
            for (int ic = 1; ic <= NC; ++ic) {
                float sic = af.s[1] + (af.s[n] - af.s[1]) * static_cast<float>(sc[ic]);
                double dxds = deval(sic, af.x, af.xp, af.s, n);
                double dyds = deval(sic, af.y, af.yp, af.s, n);
                double qim = std::atan2(dxds, -dyds) - 0.5 * (wc[ic] - pi) * (1.0 + agte) - qim0;
                piq[ic] = cpx(0.0, qim);
            }
            ftp();
            cn[0] = cpx(0.0, cn[0].imag() + qim0);
            piqsum();
            scold = sc;

            for (int itgap = 0; itgap < 5; ++itgap) {
                zccalc(1);
                cpx zle = zlefind();
                cpx zte = 0.5 * (zc[1] + zc[NC]);
                double dzwt = std::abs(zte - zle) / std::abs(chordz);
                cpx dcn = -(zc[1] - zc[NC] - dzwt * dzte) / (ZC_CN(1, 1) - ZC_CN(NC, 1));
                cn[1] += dcn;
                piqsum();
                if (std::abs(dcn) < 1.0e-7) break;
            }
            double dscmax = 0.0;
            for (int ic = 1; ic <= NC; ++ic) dscmax = std::max(dscmax, std::fabs(sc[ic] - scold[ic]));
            if (dscmax < 5.0e-7) break;
        }

        zcnorm(1);
        for (int ic = 1; ic <= NC; ++ic) {
            scold[ic] = sc[ic];
            xcold[ic] = zc[ic].real();
            ycold[ic] = zc[ic].imag();
            double sinw = 2.0 * std::sin(0.5 * wc[ic]);
            double sinwe = (sinw > 0.0) ? std::pow(sinw, 1.0 - agte) : 0.0;
            double hwc = 0.5 * (wc[ic] - pi) * (1.0 + agte) - 0.5 * pi;
            zcoldw[ic] = sinwe * std::exp(piq[ic] + cpx(0.0, hwc));
        }
        qimold = cn[0].imag();

        float alfa = alpha_deg * DTOR_F, cl = 0.0f, cm = 0.0f;
        qccalc(1, alfa, cl, cm, minf, 1.0f, sspec, qspec);
        initialized = true;
    }

    void qccalc(int ispec, float& alfa, float& cl, float& cm, float minf, float qinf,
                std::vector<float>& scir, std::vector<float>& qcir) const {
        double beta = std::sqrt(std::max(1e-6, 1.0 - static_cast<double>(minf) * minf));
        double bfac = 0.5 * minf * minf / (1.0 + beta);
        scir.resize(NC + 1);
        qcir.resize(NC + 1);
        std::vector<double> qc_a(NC + 1);

        for (int ipass = 0; ipass < 10; ++ipass) {
            double alfcir = static_cast<double>(alfa) - cn[0].imag();
            for (int ic = 1; ic <= NC; ++ic) {
                double eppp = std::exp(-piq[ic].real());
                double sinw = 2.0 * std::sin(0.5 * wc[ic]);
                double sinwe = (agte == 0.0) ? 1.0 : ((sinw > 0.0) ? std::pow(sinw, agte) : 0.0);
                qcir[ic] = static_cast<float>(2.0 * std::cos(0.5 * wc[ic] - alfcir) * sinwe * eppp);
                qc_a[ic] = 2.0 * std::sin(0.5 * wc[ic] - alfcir) * sinwe * eppp;
                scir[ic] = static_cast<float>(sc[ic]);
            }

            cpx cmt(0.0, 0.0), cft(0.0, 0.0), cft_a(0.0, 0.0);
            auto cp_at = [&](int ic, double& cpcom, double& cpc_a) {
                double q = qcir[ic];
                double cpinc = 1.0 - (q / qinf) * (q / qinf);
                double cpi_q = -2.0 * q / (qinf * qinf);
                double den = beta + bfac * cpinc;
                cpcom = cpinc / den;
                double cpc_q = (1.0 - bfac * cpcom) / den * cpi_q;
                cpc_a = cpc_q * qc_a[ic];
            };
            double cp1, cpa1;
            cp_at(1, cp1, cpa1);
            for (int ic = 1; ic <= NC; ++ic) {
                int icp = (ic == NC) ? 1 : (ic + 1);
                double cp2, cpa2;
                cp_at(icp, cp2, cpa2);
                cpx za = 0.5 * (zc[icp] + zc[ic]) - cpx(0.25, 0.0);
                cpx dz = zc[icp] - zc[ic];
                cmt   += -0.5 * (cp1 + cp2) * dz * std::conj(za) + (cp1 - cp2) * dz * std::conj(dz) / 12.0;
                cft   +=  0.5 * (cp1 + cp2) * dz;
                cft_a +=  0.5 * (cpa1 + cpa2) * dz;
                cp1 = cp2; cpa1 = cpa2;
            }
            cpx eia = std::exp(cpx(0.0, -static_cast<double>(alfa)));
            cft   = cft * eia;
            cft_a = cft_a * eia + cft * cpx(0.0, -1.0);
            double clt = cft.real(), clt_a = cft_a.real();
            cm = static_cast<float>(cmt.real());
            if (ispec == 1) {
                cl = static_cast<float>(clt);
                return;
            }
            double dalfa = (cl - clt) / clt_a;
            alfa += static_cast<float>(dalfa);
            if (std::fabs(dalfa) < 5.0e-7) return;
        }
    }

    // Exact CNCALC: compute Cn from modified target speed qspec[1..NC]
    void cncalc(const std::vector<float>& qc_in, bool lsymm = false) {
        const double pi = std::acos(-1.0);
        std::vector<float> qc = qc_in, qcw(NC + 1), wcf(NC + 1);
        for (int ic = 1; ic <= NC; ++ic) wcf[ic] = static_cast<float>(wc[ic]);
        splind(qc.data(), qcw.data(), wcf.data(), NC, -999.0f, -999.0f);

        int ic_st = 2;
        for (int ic = 2; ic <= NC; ++ic) { if (qc[ic] < 0.0f) { ic_st = ic; break; } }
        float wcle = wcf[ic_st];
        sinvrt(wcle, 0.0f, qc.data(), qcw.data(), wcf.data(), NC);
        double alfcir = 0.5 * (static_cast<double>(wcle) - pi);

        for (int ic = 2; ic <= NC - 1; ++ic) {
            double cosw = 2.0 * std::cos(0.5 * wc[ic] - alfcir);
            double sinw = 2.0 * std::sin(0.5 * wc[ic]);
            double sinwe = std::pow(sinw, agte);
            double pfun = (std::fabs(cosw) < 1.0e-4)
                        ? std::fabs(sinwe / static_cast<double>(qcw[ic]))
                        : std::fabs(cosw * sinwe / static_cast<double>(qc[ic]));
            piq[ic] = cpx(std::log(std::max(1e-30, pfun)), 0.0);
        }
        piq[1]  = 3.0 * piq[2]      - 3.0 * piq[3]      + piq[4];
        piq[NC] = 3.0 * piq[NC - 1] - 3.0 * piq[NC - 2] + piq[NC - 3];

        std::vector<cpx> cnsav = cn;
        ftp();
        cn[0] = cpx(0.0, qimold);
        if (lsymm) {
            for (int m = 1; m <= MC; ++m) cn[m] = cpx(2.0 * cn[m].real() - cnsav[m].real(), 0.0);
        }
        piqsum();
    }

    void cnfilt(double ffilt) {
        if (ffilt == 0.0) return;
        const double pi = std::acos(-1.0);
        for (int m = 0; m <= MC; ++m) {
            double freq = static_cast<double>(m) / static_cast<double>(MC);
            double cwt = 0.5 * (1.0 + std::cos(pi * freq));
            double cwtx = (ffilt > 0.0) ? std::pow(std::max(0.0, cwt), ffilt) : cwt;
            cn[m] *= cwtx;
        }
        piqsum();
    }

    void perturb_cn(int mode, double dcnr, double dcni) {
        if (mode >= 1 && mode <= MC) {
            cn[mode] += cpx(dcnr, dcni);
            piqsum();
        }
    }

    // Exact MAPGEN: synthesize new airfoil geometry into af buffer (and optionally repanel!)
    bool mapgen(AirfoilData& af, double ffilt = 0.0, bool repanel = false, const PanelParams& pp = PanelParams{}) {
        const double pi = std::acos(-1.0);
        if (ffilt > 0.0) cnfilt(ffilt);

        double dx = xcold[2] - xcold[1];
        double dy = ycold[2] - ycold[1];
        double qim0 = std::atan2(dx, -dy) + 0.5 * pi * (1.0 + agte);
        double qimoff = qim0 - cn[0].imag();
        cn[0] += cpx(0.0, qimoff);

        piqsum();
        zccalc(MCT);
        zcnorm(MCT);
        cn[0] = cpx(0.0, cn[0].imag());

        bool conv = false;
        for (int itercn = 0; itercn < 10; ++itercn) {
            cpx res = zc[1] - zc[NC] - dzte;
            cpx jac = ZC_CN(1, 1) - ZC_CN(NC, 1);
            cpx dcn = res / jac;
            cn[1] -= dcn;
            piqsum();
            zccalc(MCT);
            zcnorm(MCT);
            if (std::abs(dcn) <= 5.0e-5) { conv = true; break; }
        }

        af.nb = NC;
        for (int i = 1; i <= NC; ++i) {
            af.xb[i] = static_cast<float>(zc[i].real());
            af.yb[i] = static_cast<float>(zc[i].imag());
        }
        scalc(af.xb, af.yb, af.sb, af.nb);
        segspl(af.xb, af.xbp, af.sb, af.nb);
        segspl(af.yb, af.ybp, af.sb, af.nb);
        af.lgamu = af.lqaij = af.ladij = false;
        if (repanel) pangen(af, pp);
        else af.paneled = false;
        return conv;
    }
};

// =========================================================================
// 4. FLAP HINGE MOMENT & FORCES (exact port of MHINGE from xoper.f)
// =========================================================================
struct HingeResult {
    float xof = 0.0f, yof = 0.0f;
    float hmom = 0.0f, hfx = 0.0f, hfy = 0.0f;
};

inline HingeResult calc_mhinge(const SolverState& st, const AirfoilData& af, float xof, float yof) {
    HingeResult hr;
    hr.xof = xof;
    hr.yof = yof;
    const int n = st.n;
    if (n < 4) return hr;

    float tops = st.s[1] + (st.x[1] - xof);
    float bots = st.s[n] - (st.x[n] - xof);
    sinvrt(tops, xof, st.x, st.xp, st.s, n);
    sinvrt(bots, xof, st.x, st.xp, st.s, n);

    float topx = seval(tops, st.x, st.xp, st.s, n);
    float topy = seval(tops, st.y, st.yp, st.s, n);
    float botx = seval(bots, st.x, st.xp, st.s, n);
    float boty = seval(bots, st.y, st.yp, st.s, n);
    if (yof <= -900.0f) {
        yof = 0.5f * (topy + boty);
        hr.yof = yof;
    }
    const float* cp = st.lvisc ? st.cpv : st.cpi;

    float hmom = 0.0f, hfx = 0.0f, hfy = 0.0f;
    for (int i = 2; i <= n; ++i) {
        if (st.s[i - 1] >= tops && st.s[i] <= bots) continue;
        float dx = st.x[i] - st.x[i - 1];
        float dy = st.y[i] - st.y[i - 1];
        float xmid = 0.5f * (st.x[i] + st.x[i - 1]) - xof;
        float ymid = 0.5f * (st.y[i] + st.y[i - 1]) - yof;
        float pmid = 0.5f * (cp[i] + cp[i - 1]);
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;
    }

    int it = 2;
    for (; it <= n; ++it) { if (st.s[it] > tops) break; }
    if (it <= n) {
        float dx = topx - st.x[it - 1], dy = topy - st.y[it - 1];
        float xmid = 0.5f * (topx + st.x[it - 1]) - xof;
        float ymid = 0.5f * (topy + st.y[it - 1]) - yof;
        float frac = (st.s[it] != st.s[it - 1]) ? ((tops - st.s[it - 1]) / (st.s[it] - st.s[it - 1])) : 0.0f;
        float topp = cp[it] * frac + cp[it - 1] * (1.0f - frac);
        float pmid = 0.5f * (topp + cp[it - 1]);
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;

        dx = xof - topx; dy = yof - topy;
        xmid = 0.5f * (topx + xof) - xof;
        ymid = 0.5f * (topy + yof) - yof;
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;
    }

    int ib = n;
    for (; ib >= 2; --ib) { if (st.s[ib - 1] < bots) break; }
    if (ib >= 2) {
        float dx = st.x[ib] - botx, dy = st.y[ib] - boty;
        float xmid = 0.5f * (botx + st.x[ib]) - xof;
        float ymid = 0.5f * (boty + st.y[ib]) - yof;
        float frac = (st.s[ib] != st.s[ib - 1]) ? ((bots - st.s[ib - 1]) / (st.s[ib] - st.s[ib - 1])) : 0.0f;
        float botp = cp[ib] * frac + cp[ib - 1] * (1.0f - frac);
        float pmid = 0.5f * (botp + cp[ib]);
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;

        dx = botx - xof; dy = boty - yof;
        xmid = 0.5f * (botx + xof) - xof;
        ymid = 0.5f * (boty + yof) - yof;
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;
    }

    // TE base thickness contribution
    {
        float dx = st.x[1] - st.x[n], dy = st.y[1] - st.y[n];
        float xmid = 0.5f * (st.x[1] + st.x[n]) - xof;
        float ymid = 0.5f * (st.y[1] + st.y[n]) - yof;
        float pmid = 0.5f * (cp[1] + cp[n]);
        hmom += pmid * (xmid * dx + ymid * dy);
        hfx  -= pmid * dy;
        hfy  += pmid * dx;
    }

    (void)af;
    hr.hmom = hmom;
    hr.hfx  = hfx;
    hr.hfy  = hfy;
    return hr;
}

} // namespace xfoil
