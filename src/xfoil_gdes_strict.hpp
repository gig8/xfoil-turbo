#pragma once
// Strict mode's geometry edits: the buffer-airfoil commands of MIT XFOIL 6.99 (xgdes.f, xgeom.f, xtcam.f)
// in its order of operations, so that the edited points agree bit for bit.
// The functions of the same purpose in xfoil_geom.hpp and xfoil_inverse.hpp serve the original mode.
#include "xfoil_geom.hpp"

#if XFOIL_STRICT && defined(XFOIL_COMPUTE_NS)
namespace xfoil {
namespace XFOIL_COMPUTE_NS {
namespace gdes {

constexpr float DTOR = PI_F / 180.0f;

inline void splines(AirfoilData& af) {
    segspl(af.xb, af.xbp, af.sb, af.nb);
    segspl(af.yb, af.ybp, af.sb, af.nb);
}
inline void refresh(AirfoilData& af) { // SCALC and SEGSPL, which close nearly every edit
    scalc(af.xb, af.yb, af.sb, af.nb);
    splines(af);
}
inline float bx(const AirfoilData& af, float s) { return seval(s, af.xb, af.xbp, af.sb, af.nb); }
inline float by(const AirfoilData& af, float s) { return seval(s, af.yb, af.ybp, af.sb, af.nb); }

struct Chord { float xle, yle, xte, yte; };
inline Chord chord_line(AirfoilData& af) {
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, af.nb);
    return {bx(af, af.sble), by(af, af.sble), 0.5f * (af.xb[1] + af.xb[af.nb]), 0.5f * (af.yb[1] + af.yb[af.nb])};
}

// XFOIL keeps one set of chord variables for both airfoils. TSET, TFAC, HIGH, LINS and DERO
// fill it from the buffer airfoil, and the current airfoil then uses it (for the wake length,
// the trip positions and the sharp trailing edge condition) until EXEC or PANE. Only TSET and TFAC write the chord itself.
inline void share_chord(AirfoilData& af, bool length_too) {
    const Chord c = chord_line(af);
    af.ends_shared = true;
    af.xle = c.xle; af.yle = c.yle; af.xte = c.xte; af.yte = c.yte;
    if (length_too) {
        af.chord_shared = true;
        af.chord = std::sqrt((c.xte - c.xle) * (c.xte - c.xle) + (c.yte - c.yle) * (c.yte - c.yle));
    }
}

// Mark the panels as they stand, so that solving does not make them again.
inline void pane(AirfoilData& af, const PanelParams& pp) {
    pangen(af, pp);
    af.paneled = false;
}
inline bool naca(AirfoilData& af, int ides, const PanelParams& pp) {
    if (!generate_naca(af, ides, pp)) return false;
    af.paneled = false;
    return true;
}

// ABCOPY: the buffer airfoil becomes the current one. Refused when it has too many points.
inline bool exec(AirfoilData& af) {
    if (af.nb <= 1 || af.nb > IQX - 5) return false;
    af.n = af.nb;
    std::copy(af.xb + 1, af.xb + af.nb + 1, af.x + 1);
    std::copy(af.yb + 1, af.yb + af.nb + 1, af.y + 1);
    if (af.lbflap) { af.xof = af.xbf; af.yof = af.ybf; af.lflap = true; }
    int i = 1;
    do { // drop doubled points
        ++i;
        if (af.x[i - 1] == af.x[i] && af.y[i - 1] == af.y[i]) {
            for (int j = i; j <= af.n - 1; ++j) { af.x[j] = af.x[j + 1]; af.y[j] = af.y[j + 1]; }
            --af.n;
        }
    } while (i < af.n);
    af.paneled = false;
    af.lgamu = af.lqaij = af.ladij = af.strict_ops = false;
    return true;
}

// Hinge height from its relative position y/t (GETXYF)
inline float hinge_y(const AirfoilData& af, float xf, float yrel) {
    float tops = af.sb[1] + (af.xb[1] - xf);
    float bots = af.sb[af.nb] - (af.xb[af.nb] - xf);
    sinvrt(tops, xf, af.xb, af.xbp, af.sb, af.nb);
    sinvrt(bots, xf, af.xb, af.xbp, af.sb, af.nb);
    return by(af, tops) * yrel + by(af, bots) * (1.0f - yrel);
}

inline bool flap(AirfoilData& af, float xbf, float ybf, float ddef) {
    if (!gdes_flap(af, xbf, ybf, ddef, false)) return false;
    af.xbf = xbf; af.ybf = ybf;
    return true;
}

inline void tgap(AirfoilData& af, float gapnew, float doc) {
    const int nb = af.nb;
    const Chord c = chord_line(af);
    const float chbsq = (c.xte - c.xle) * (c.xte - c.xle) + (c.yte - c.yle) * (c.yte - c.yle);
    const float dxn = af.xb[1] - af.xb[nb], dyn = af.yb[1] - af.yb[nb];
    const float gap = std::sqrt(dxn * dxn + dyn * dyn);
    float dxu, dyu;
    if (gap > 0.0f) {
        dxu = dxn / gap;
        dyu = dyn / gap;
    } else {
        dxu = -0.5f * (af.ybp[nb] - af.ybp[1]);
        dyu = 0.5f * (af.xbp[nb] - af.xbp[1]);
    }
    doc = std::min(std::max(doc, 0.0f), 1.0f);
    const float dgap = gapnew - gap;
    for (int i = 1; i <= nb; ++i) {
        const float xoc = ((af.xb[i] - c.xle) * (c.xte - c.xle) + (af.yb[i] - c.yle) * (c.yte - c.yle)) / chbsq;
        float tfac;
        if (doc == 0.0f) {
            tfac = i == 1 || i == nb ? 1.0f : 0.0f;
        } else {
            const float arg = std::min((1.0f - xoc) * (1.0f / doc - 1.0f), 15.0f);
            tfac = std::exp(-arg);
        }
        if (af.sb[i] <= af.sble) {
            af.xb[i] = af.xb[i] + 0.5f * dgap * xoc * tfac * dxu;
            af.yb[i] = af.yb[i] + 0.5f * dgap * xoc * tfac * dyu;
        } else {
            af.xb[i] = af.xb[i] - 0.5f * dgap * xoc * tfac * dxu;
            af.yb[i] = af.yb[i] - 0.5f * dgap * xoc * tfac * dyu;
        }
    }
    refresh(af);
}

// Point on the other side of the airfoil at the same chord position
inline float sopps(float si, const AirfoilData& af, float sle) {
    const int n = af.nb;
    const float* s = af.sb;
    const float slen = s[n] - s[1];
    const float xle = bx(af, sle), yle = by(af, sle);
    const float xte = 0.5f * (af.xb[1] + af.xb[n]), yte = 0.5f * (af.yb[1] + af.yb[n]);
    const float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    const float dxc = (xte - xle) / chord, dyc = (yte - yle) / chord;
    const int in = si < sle ? 1 : n, inopp = si < sle ? n : 1;
    const float sfrac = (si - sle) / (s[in] - sle);
    float sopp = sle + sfrac * (s[inopp] - sle);
    if (std::fabs(sfrac) <= 1.0e-5f) return sle;
    const float xbar = (bx(af, si) - xle) * dxc + (by(af, si) - yle) * dyc;
    for (int iter = 1; iter <= 12; ++iter) {
        const float xopp = bx(af, sopp), yopp = by(af, sopp);
        const float xoppd = deval(sopp, af.xb, af.xbp, s, n), yoppd = deval(sopp, af.yb, af.ybp, s, n);
        const float res = (xopp - xle) * dxc + (yopp - yle) * dyc - xbar;
        const float resd = xoppd * dxc + yoppd * dyc;
        if (std::fabs(res) / slen < 1.0e-5f) return sopp;
        if (resd == 0.0f) break;
        const float dsopp = -res / resd;
        sopp = sopp + dsopp;
        if (std::fabs(dsopp) / slen < 1.0e-5f) return sopp;
    }
    return sle + sfrac * (s[inopp] - sle);
}

inline void put(AirfoilData& af, const std::vector<float>& x, const std::vector<float>& y) {
    std::copy(x.begin() + 1, x.begin() + af.nb + 1, af.xb + 1);
    std::copy(y.begin() + 1, y.begin() + af.nb + 1, af.yb + 1);
    refresh(af);
}

inline void lerad(AirfoilData& af, float rfac, float doc) {
    const int n = af.nb;
    doc = std::max(doc, 0.001f);
    const Chord c = chord_line(af);
    const float chord = std::sqrt((c.xte - c.xle) * (c.xte - c.xle) + (c.yte - c.yle) * (c.yte - c.yle));
    const float dxc = (c.xte - c.xle) / chord, dyc = (c.yte - c.yle) / chord;
    const float srfac = std::sqrt(std::fabs(rfac));
    std::vector<float> xnew(n + 1), ynew(n + 1);
    for (int i = 1; i <= n; ++i) {
        const float xbar = (af.xb[i] - c.xle) * dxc + (af.yb[i] - c.yle) * dyc;
        const float ybar = (af.yb[i] - c.yle) * dxc - (af.xb[i] - c.xle) * dyc;
        const float sopp = sopps(af.sb[i], af, af.sble);
        const float ybarop = (by(af, sopp) - c.yle) * dxc - (bx(af, sopp) - c.xle) * dyc;
        const float xoc = xbar / chord;
        const float arg = std::min(xoc / doc, 15.0f);
        const float tfac = 1.0f - (1.0f - srfac) * std::exp(-arg);
        const float ybarct = 0.5f * (ybar + ybarop) + tfac * 0.5f * (ybar - ybarop);
        xnew[i] = c.xle + xbar * dxc - ybarct * dyc;
        ynew[i] = c.yle + ybarct * dxc + xbar * dyc;
    }
    put(af, xnew, ynew);
}

// THKCAM: scale thickness and camber
inline void tfac(AirfoilData& af, float tf, float cf) {
    const int n = af.nb;
    const Chord c = chord_line(af);
    const float chord = std::sqrt((c.xte - c.xle) * (c.xte - c.xle) + (c.yte - c.yle) * (c.yte - c.yle));
    const float dxc = (c.xte - c.xle) / chord, dyc = (c.yte - c.yle) / chord;
    std::vector<float> xnew(n + 1), ynew(n + 1);
    for (int i = 1; i <= n; ++i) {
        const float sopp = sopps(af.sb[i], af, af.sble);
        const float xo = bx(af, sopp), yo = by(af, sopp);
        const float x = af.xb[i], y = af.yb[i];
        const float xcavg =      (0.5f * (x + xo) * dxc + 0.5f * (y + yo) * dyc);
        const float ycavg = cf * (0.5f * (y + yo) * dxc - 0.5f * (x + xo) * dyc);
        const float xcdel =      (0.5f * (x - xo) * dxc + 0.5f * (y - yo) * dyc);
        const float ycdel = tf * (0.5f * (y - yo) * dxc - 0.5f * (x - xo) * dyc);
        xnew[i] = (xcavg + xcdel) * dxc - (ycavg + ycdel) * dyc;
        ynew[i] = (ycavg + ycdel) * dxc + (xcavg + xcdel) * dyc;
    }
    put(af, xnew, ynew);
}

// Leftmost point (XLFIND)
inline float xlfind(const AirfoilData& af) {
    const int n = af.nb;
    const float* s = af.sb;
    const float dslen = s[n] - s[1], dseps = (s[n] - s[1]) * 1.0e-5f;
    int i = 3;
    for (; i <= n - 2; ++i) if (af.xb[i + 1] - af.xb[i] > 0.0f) break;
    float sle = s[i];
    if (s[i] == s[i - 1]) return sle;
    for (int iter = 1; iter <= 50; ++iter) {
        const float res = deval(sle, af.xb, af.xbp, s, n), ress = d2val(sle, af.xb, af.xbp, s, n);
        float dsle = -res / ress;
        dsle = std::max(dsle, -0.01f * std::fabs(dslen));
        dsle = std::min(dsle, 0.01f * std::fabs(dslen));
        sle = sle + dsle;
        if (std::fabs(dsle) < dseps) return sle;
    }
    return s[i];
}

struct Line { std::vector<float> x, y, yp; int n = 0; }; // 1-based, one spare place at the end

inline void sortol(float tol, Line& l) {
    auto& s = l.x;
    auto& w = l.y;
    for (int pass = 1; pass <= 1234; ++pass) {
        bool done = true;
        for (int k = 1; k <= l.n - 1; ++k)
            if (s[k + 1] < s[k]) { std::swap(s[k], s[k + 1]); std::swap(w[k], w[k + 1]); done = false; }
        if (done) break;
    }
    for (bool done = false; !done;) {
        done = true;
        const int kks = l.n;
        for (int k = 1; k <= kks; ++k) {
            if (k >= l.n) continue;
            const float dsq = (s[k] - s[k + 1]) * (s[k] - s[k + 1]) + (w[k] - w[k + 1]) * (w[k] - w[k + 1]);
            if (dsq >= tol * tol) continue;
            --l.n;
            for (int t = k + 1; t <= l.n; ++t) { s[t] = s[t + 1]; w[t] = w[t + 1]; }
            done = false;
        }
    }
}

inline void getcam(const AirfoilData& af, Line& cam, Line& thk) {
    const int n = af.nb;
    for (Line* l : {&cam, &thk}) { l->x.assign(n + 3, 0.0f); l->y = l->yp = l->x; l->n = n + 1; }
    const float sl = xlfind(af), xl = bx(af, sl), yl = by(af, sl);
    for (int i = 1; i <= n; ++i) {
        const float sopp = sopps(af.sb[i], af, sl);
        const float xo = bx(af, sopp), yo = by(af, sopp);
        cam.x[i] = thk.x[i] = 0.5f * (af.xb[i] + xo);
        cam.y[i] = 0.5f * (af.yb[i] + yo);
        thk.y[i] = std::fabs(0.5f * (af.yb[i] - yo));
    }
    const float tol = 1.0e-3f * (af.sb[n] - af.sb[1]);
    cam.x[n + 1] = xl; cam.y[n + 1] = yl;
    sortol(tol, cam);
    const float yof = cam.y[1];
    for (int i = 1; i <= cam.n; ++i) cam.y[i] = cam.y[i] - yof;
    thk.x[n + 1] = xl; thk.y[n + 1] = 0.0f;
    sortol(tol, thk);
}

inline void getmax(Line& l, float& xmax, float& ymax) {
    const float *x = l.x.data(), *y = l.y.data();
    const int n = l.n;
    const float xlen = x[n] - x[1], xtol = xlen * 1.0e-5f;
    segspl(y, l.yp.data(), x, n);
    float ymax0 = y[1], xmax0 = x[1], ddx = 0.0f;
    for (int i = 2; i <= n; ++i)
        if (std::fabs(y[i]) > std::fabs(ymax0)) {
            ymax0 = y[i];
            xmax0 = 0.5f * (x[i - 1] + x[i]);
            ddx = 0.5f * std::fabs(x[i + 1] - x[i - 1]);
        }
    xmax = xmax0;
    for (int iter = 1; iter <= 10; ++iter) {
        ymax = seval(xmax, y, l.yp.data(), x, n);
        const float res = deval(xmax, y, l.yp.data(), x, n), resp = d2val(xmax, y, l.yp.data(), x, n);
        if (std::fabs(xlen * resp) < 1.0e-6f) return;
        float dx = -res / resp;
        dx = std::copysign(std::min(0.5f * ddx, std::fabs(dx)), dx);
        xmax = xmax + dx;
        if (std::fabs(dx) < xtol) return;
    }
    ymax = ymax0;
    xmax = xmax0;
}

// TCSET: the scale factors that give a new thickness and camber. 999 leaves a value as it is.
inline void tset_factors(const AirfoilData& af, float tnew, float cnew, float& tf, float& cf) {
    Line cam, thk;
    getcam(af, cam, thk);
    float cxmax, cymax, txmax, tymax;
    getmax(cam, cxmax, cymax);
    getmax(thk, txmax, tymax);
    cf = tf = 1.0f;
    if (cymax != 0.0f && cnew != 999.0f) cf = cnew / cymax;
    if (tymax != 0.0f && tnew != 999.0f) tf = tnew / (2.0f * tymax);
}

// HIPNT: move the highpoints of thickness and camber. 999 keeps the present position.
inline void high(AirfoilData& af, float thpnt, float chpnt) {
    Line cam, thk;
    const float sbl = xlfind(af), ybl = by(af, sbl);
    getcam(af, cam, thk);
    float cxmax, cymax, txmax, tymax;
    getmax(cam, cxmax, cymax);
    getmax(thk, txmax, tymax);
    auto move = [](Line& l, float xmax, float to) {
        if (to <= l.x[1] || to >= l.x[l.n] || to == xmax) return;
        const float xf[4] = {0.0f, l.x[1], xmax, l.x[l.n]}, yf[4] = {0.0f, l.x[1], to, l.x[l.n]};
        const float d1 = (yf[2] - yf[1]) / (xf[2] - xf[1]), d2 = (yf[3] - yf[2]) / (xf[3] - xf[2]);
        const float yp[4] = {0.0f, d1, 0.5f * (d1 + d2), d2}; // SPLINA
        for (int i = 1; i <= l.n; ++i) l.x[i] = seval(l.x[i], yf, yp, xf, 3);
    };
    move(thk, txmax, thpnt);
    move(cam, cxmax, chpnt);
    segspl(thk.y.data(), thk.yp.data(), thk.x.data(), thk.n);
    segspl(cam.y.data(), cam.yp.data(), cam.x.data(), cam.n);
    for (int i = 1; i <= af.nb; ++i) {
        const float ycc = seval(af.xb[i], cam.y.data(), cam.yp.data(), cam.x.data(), cam.n);
        const float ytt = seval(af.xb[i], thk.y.data(), thk.yp.data(), thk.x.data(), thk.n);
        af.yb[i] = af.sb[i] <= sbl ? ycc + ytt : ycc - ytt;
        af.yb[i] = af.yb[i] + ybl;
    }
    refresh(af);
}

inline void scal(AirfoilData& af, float xf, float yf) {
    const int nb = af.nb;
    for (int i = 1; i <= nb; ++i) { af.xb[i] = af.xb[i] * xf; af.yb[i] = af.yb[i] * yf; }
    if (xf * yf < 0.0f) // mirrored: put the points back in counterclockwise order
        for (int i = 1; i <= nb / 2; ++i) {
            std::swap(af.xb[i], af.xb[nb - i + 1]);
            std::swap(af.yb[i], af.yb[nb - i + 1]);
        }
    refresh(af);
}

inline void tran(AirfoilData& af, float dx, float dy) { // XFOIL leaves the splines as they are
    for (int i = 1; i <= af.nb; ++i) { af.xb[i] = af.xb[i] + dx; af.yb[i] = af.yb[i] + dy; }
}

inline void rotate(AirfoilData& af, float arad) {
    const float sa = std::sin(arad), ca = std::cos(arad);
    for (int i = 1; i <= af.nb; ++i) {
        const float xt = af.xb[i], yt = af.yb[i];
        af.xb[i] = ca * xt + sa * yt + 0.0f;
        af.yb[i] = ca * yt - sa * xt + 0.0f;
    }
}
inline void arad(AirfoilData& af, float a) { rotate(af, a); splines(af); } // arc lengths kept, as in XFOIL
inline void adeg(AirfoilData& af, float a) { arad(af, a * PI_F / 180.0f); }

inline float dero(AirfoilData& af) {
    const Chord c = chord_line(af);
    const float a = std::atan2(c.yte - c.yle, c.xte - c.xle);
    rotate(af, a);
    refresh(af);
    return a / DTOR;
}

inline void unit(AirfoilData& af) { // NORM
    refresh(af);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, af.nb);
    const float xmax = 0.5f * (af.xb[1] + af.xb[af.nb]), xmin = bx(af, af.sble), ymin = by(af, af.sble);
    const float fudge = 1.0f / (xmax - xmin);
    for (int i = 1; i <= af.nb; ++i) {
        af.xb[i] = (af.xb[i] - xmin) * fudge;
        af.yb[i] = (af.yb[i] - ymin) * fudge;
    }
    refresh(af);
}

// CANG: the largest corner angle in degrees, with its sign
inline float cang(const AirfoilData& af) {
    const float *x = af.xb, *y = af.yb;
    float amax = 0.0f;
    for (int i = 2; i <= af.nb - 1; ++i) {
        float dx1 = x[i] - x[i - 1], dy1 = y[i] - y[i - 1], dx2 = x[i] - x[i + 1], dy2 = y[i] - y[i + 1];
        if (dx1 == 0.0f && dy1 == 0.0f) { dx1 = x[i] - x[i - 2]; dy1 = y[i] - y[i - 2]; }
        if (dx2 == 0.0f && dy2 == 0.0f) { dx2 = x[i] - x[i + 2]; dy2 = y[i] - y[i + 2]; }
        const float cr = (dx2 * dy1 - dy2 * dx1) / std::sqrt((dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2));
        const float a = std::asin(cr) * (180.0f / 3.1415926f);
        if (std::fabs(a) > std::fabs(amax)) amax = a;
    }
    return amax;
}

// Defaults that CADD offers: angle limit and x range
inline void cadd_defaults(const AirfoilData& af, float& atol, float& x1, float& x2) {
    float lo = af.xb[1], hi = af.xb[1];
    for (int i = 1; i <= af.nb; ++i) { lo = std::min(lo, af.xb[i]); hi = std::max(hi, af.xb[i]); }
    atol = 0.5f * cang(af);
    x1 = lo - 0.1f * (hi - lo);
    x2 = hi + 0.1f * (hi - lo);
}

inline int cadd(AirfoilData& af, float atol, int ispl, float x1, float x2) {
    const int n = af.nb;
    const float *x = af.xb, *y = af.yb;
    float* s = af.sb;
    if (ispl == 1) {
        s[1] = 0.0f;
        for (int i = 2; i <= n; ++i) s[i] = x[i] == x[i - 1] && y[i] == y[i - 1] ? s[i - 1] : s[i - 1] + 1.0f;
        splines(af);
    }
    const float atolr = atol * 3.14159f / 180.0f;
    std::vector<float> xnew(1), ynew(1);
    auto add = [&](float xk, float yk) { xnew.push_back(xk); ynew.push_back(yk); };
    auto mid = [&](float smid) {
        const float xk = bx(af, smid), yk = by(af, smid);
        if (xk >= x1 && xk <= x2) add(xk, yk);
    };
    add(x[1], y[1]);
    for (int i = 2; i <= n - 1; ++i) {
        const float dxm = x[i] - x[i - 1], dym = y[i] - y[i - 1], dxp = x[i + 1] - x[i], dyp = y[i + 1] - y[i];
        const float crsp = dxm * dyp - dym * dxp, dotp = dxm * dxp + dym * dyp;
        const float aseg = crsp == 0.0f && dotp == 0.0f ? 0.0f : std::atan2(crsp, dotp);
        const bool lref = std::fabs(aseg) > atolr;
        if (lref) mid(s[i] - 0.3333f * (s[i] - s[i - 1]));
        add(x[i], y[i]);
        if (lref) mid(s[i] + 0.3333f * (s[i + 1] - s[i]));
    }
    add(x[n], y[n]);
    const int k = static_cast<int>(xnew.size()) - 1;
    if (k > IBX) { // too many points: XFOIL loses the airfoil here, we keep it
        refresh(af);
        return 0;
    }
    af.nb = k;
    put(af, xnew, ynew);
    return k - n;
}

// LINS: scale y by a factor that varies linearly along the chord
inline void lins(AirfoilData& af, float xoc1, float yfac1, float xoc2, float yfac2) {
    const Chord c = chord_line(af);
    for (int i = 1; i <= af.nb; ++i) {
        const float xoc = (af.xb[i] - c.xle) / (c.xte - c.xle);
        const float fr1 = (xoc2 - xoc) / (xoc2 - xoc1), fr2 = (xoc - xoc1) / (xoc2 - xoc1);
        af.yb[i] = af.yb[i] * (fr1 * yfac1 + fr2 * yfac2);
    }
    refresh(af);
}

} // namespace gdes
} // namespace XFOIL_COMPUTE_NS
} // namespace xfoil
#endif
