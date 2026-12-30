#pragma once
#include "xfoil_types.hpp"
#include <cmath>
#include <limits>
#include <algorithm>
#include <vector>

namespace xfoil {
#if XFOIL_STRICT && defined(XFOIL_COMPUTE_NS) // the strict copy keeps its own version
namespace XFOIL_COMPUTE_NS {
#endif

// Solves KK-long tridiagonal system (1-based arrays 1..kk)
inline void trisol(float* a, const float* b, float* c, float* d, int kk) {
    for (int k = 2; k <= kk; ++k) {
        int km = k - 1;
#if XFOIL_STRICT // XFOIL divides twice
        c[km] = c[km] / a[km];
        d[km] = d[km] / a[km];
#else
        float inv_a = 1.0f / a[km];
        c[km] *= inv_a;
        d[km] *= inv_a;
#endif
        a[k] -= b[k] * c[km];
        d[k] -= b[k] * d[km];
    }
    d[kk] /= a[kk];
    for (int k = kk - 1; k >= 1; --k) {
        d[k] -= c[k] * d[k + 1];
    }
}

// SPLIND: 1-based x[1..n], xs[1..n], s[1..n]
inline void splind(const float* x, float* xs, const float* s, int n, float xs1, float xs2) {
    if (n <= 1) {
        if (n == 1) xs[1] = 0.0f;
        return;
    }
#ifdef XFOIL_DEVICE
    constexpr int STACK_MAX = PANEL_MAX + 2; // the GPU takes no airfoil with more panels
#else
    constexpr int STACK_MAX = 2048;
#endif
    float a_buf[STACK_MAX], b_buf[STACK_MAX], c_buf[STACK_MAX];
    float *a = a_buf, *b = b_buf, *c = c_buf;
#ifndef XFOIL_DEVICE
    std::vector<float> a_vec, b_vec, c_vec;
    if (n + 1 >= STACK_MAX) {
        a_vec.resize(n + 2);
        b_vec.resize(n + 2);
        c_vec.resize(n + 2);
        a = a_vec.data();
        b = b_vec.data();
        c = c_vec.data();
    }
#endif

    for (int i = 2; i <= n - 1; ++i) {
        float dsm = s[i] - s[i - 1];
        float dsp = s[i + 1] - s[i];
        b[i] = dsp;
        a[i] = 2.0f * (dsm + dsp);
        c[i] = dsm;
        xs[i] = 3.0f * ((x[i + 1] - x[i]) * dsm / dsp + (x[i] - x[i - 1]) * dsp / dsm);
    }

    if (xs1 == 999.0f) {
        a[1] = 2.0f;
        c[1] = 1.0f;
        xs[1] = 3.0f * (x[2] - x[1]) / (s[2] - s[1]);
    } else if (xs1 == -999.0f) {
        a[1] = 1.0f;
        c[1] = 1.0f;
        xs[1] = 2.0f * (x[2] - x[1]) / (s[2] - s[1]);
    } else {
        a[1] = 1.0f;
        c[1] = 0.0f;
        xs[1] = xs1;
    }

    if (xs2 == 999.0f) {
        b[n] = 1.0f;
        a[n] = 2.0f;
        xs[n] = 3.0f * (x[n] - x[n - 1]) / (s[n] - s[n - 1]);
    } else if (xs2 == -999.0f) {
        b[n] = 1.0f;
        a[n] = 1.0f;
        xs[n] = 2.0f * (x[n] - x[n - 1]) / (s[n] - s[n - 1]);
    } else {
        a[n] = 1.0f;
        b[n] = 0.0f;
        xs[n] = xs2;
    }

    if (n == 2 && xs1 == -999.0f && xs2 == -999.0f) {
        b[n] = 1.0f;
        a[n] = 2.0f;
        xs[n] = 3.0f * (x[n] - x[n - 1]) / (s[n] - s[n - 1]);
    }

    trisol(a, b, c, xs, n);
}

inline void spline(const float* x, float* xs, const float* s, int n) {
    splind(x, xs, s, n, 999.0f, 999.0f);
}

inline void segspld(const float* x, float* xs, const float* s, int n, float xs1, float xs2) {
    if (n <= 1) return;
    int iseg0 = 1;
    for (int iseg = 2; iseg <= n - 2; ++iseg) {
        if (s[iseg] == s[iseg + 1]) {
            int nseg = iseg - iseg0 + 1;
            splind(x + iseg0 - 1, xs + iseg0 - 1, s + iseg0 - 1, nseg, xs1, xs2);
            iseg0 = iseg + 1;
        }
    }
    int nseg = n - iseg0 + 1;
    splind(x + iseg0 - 1, xs + iseg0 - 1, s + iseg0 - 1, nseg, xs1, xs2);
}

inline void segspl(const float* x, float* xs, const float* s, int n) {
    segspld(x, xs, s, n, -999.0f, -999.0f);
}

inline int spline_locate(float ss, const float* s, int n) {
    int ilow = 1;
    int i = n;
    while (i - ilow > 1) {
        int imid = (i + ilow) >> 1;
        if (ss < s[imid]) i = imid;
        else ilow = imid;
    }
    return i;
}

inline float seval(float ss, const float* x, const float* xs, const float* s, int n) {
    int i = spline_locate(ss, s, n);
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i] - x[i] + x[i - 1];
    return t * x[i] + (1.0f - t) * x[i - 1] + (t - t * t) * ((1.0f - t) * cx1 - t * cx2);
}

inline float deval(float ss, const float* x, const float* xs, const float* s, int n) {
    int i = spline_locate(ss, s, n);
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i] - x[i] + x[i - 1];
    return (x[i] - x[i - 1] + (1.0f - 4.0f * t + 3.0f * t * t) * cx1 + t * (3.0f * t - 2.0f) * cx2) / ds;
}

inline float d2val(float ss, const float* x, const float* xs, const float* s, int n) {
    int i = spline_locate(ss, s, n);
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i] - x[i] + x[i - 1];
    return ((6.0f * t - 4.0f) * cx1 + (6.0f * t - 2.0f) * cx2) / (ds * ds);
}

inline float curv(float ss, const float* x, const float* xs, const float* y, const float* ys, const float* s, int n) {
    int i = spline_locate(ss, s, n);
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i] - x[i] + x[i - 1];
    float xd = x[i] - x[i - 1] + (1.0f - 4.0f * t + 3.0f * t * t) * cx1 + t * (3.0f * t - 2.0f) * cx2;
    float xdd = (6.0f * t - 4.0f) * cx1 + (6.0f * t - 2.0f) * cx2;

    float cy1 = ds * ys[i - 1] - y[i] + y[i - 1];
    float cy2 = ds * ys[i] - y[i] + y[i - 1];
    float yd = y[i] - y[i - 1] + (1.0f - 4.0f * t + 3.0f * t * t) * cy1 + t * (3.0f * t - 2.0f) * cy2;
    float ydd = (6.0f * t - 4.0f) * cy1 + (6.0f * t - 2.0f) * cy2;

    float sd = std::sqrt(xd * xd + yd * yd);
    sd = std::max(sd, 0.001f * ds);
    return (xd * ydd - yd * xdd) / (sd * sd * sd);
}

inline void sinvrt(float& si, float xi, const float* x, const float* xs, const float* s, int n) {
    float sisav = si;
    float slen = s[n] - s[1];
    for (int iter = 1; iter <= 10; ++iter) {
        float res = seval(si, x, xs, s, n) - xi;
        float resp = deval(si, x, xs, s, n);
        float ds = -res / resp;
        si += ds;
        if (std::fabs(ds / slen) < 1.0e-5f) return;
    }
    si = sisav;
}

inline void scalc(const float* x, const float* y, float* s, int n) {
    s[1] = 0.0f;
    for (int i = 2; i <= n; ++i) {
        float dx = x[i] - x[i - 1];
        float dy = y[i] - y[i - 1];
        s[i] = s[i - 1] + std::sqrt(dx * dx + dy * dy);
    }
}

#if XFOIL_STRICT
// RATIO**NEX with a whole-number power, by repeated squaring as gfortran does it.
inline float powi(float x, int m) {
    float y = (m % 2) ? x : 1.0f;
    while (m >>= 1) {
        x = x * x;
        if (m % 2) y *= x;
    }
    return y;
}
#endif

inline void setexp(float* s, float ds1, float smax, int nn) {
    float sigma = smax / ds1;
    int nex = nn - 1;
    float rnex = static_cast<float>(nex);
    float rni = 1.0f / rnex;

    float aaa = rnex * (rnex - 1.0f) * (rnex - 2.0f) / 6.0f;
    float bbb = rnex * (rnex - 1.0f) / 2.0f;
    float ccc = rnex - sigma;
    float disc = std::max(0.0f, bbb * bbb - 4.0f * aaa * ccc);

    float ratio;
    if (nex == 2) {
        ratio = -ccc / bbb + 1.0f;
    } else {
        ratio = (-bbb + std::sqrt(disc)) / (2.0f * aaa) + 1.0f;
    }

    if (ratio != 1.0f) {
        for (int iter = 1; iter <= 100; ++iter) {
#if XFOIL_STRICT
            const float rp = powi(ratio, nex), rp1 = powi(ratio, nex - 1);
#else
            float rp = fm::pow(ratio, static_cast<float>(nex));
            const float rp1 = fm::pow(ratio, static_cast<float>(nex - 1));
#endif
            float sigman = (rp - 1.0f) / (ratio - 1.0f);
            float res = fm::pow(sigman, rni) - fm::pow(sigma, rni);
            float dresdr = rni * fm::pow(sigman, rni)
                         * (rnex * rp1 - sigman)
                         / (rp - 1.0f);
            float dratio = -res / dresdr;
            ratio += dratio;
            if (std::fabs(dratio) < 1.0e-5f) break;
        }
    }

    s[1] = 0.0f;
    float ds = ds1;
#if XFOIL_STRICT
    if (nex <= 1) ds = std::numeric_limits<float>::quiet_NaN(); // XFOIL stops here: "N too small". No point is solved, as when its arrays are full.
#endif
    for (int n = 2; n <= nn; ++n) {
        s[n] = s[n - 1] + ds;
        ds *= ratio;
    }
}

inline float atanc(float y, float x, float thold) {
    float thnew = fm::atan2(y, x);
    float dthet = thnew - thold;
    float sgn = (dthet >= 0.0f) ? 1.0f : -1.0f;
    float dtcorr = dthet - TPI_F * static_cast<float>(static_cast<int>((dthet + sgn * PI_F) / TPI_F));
    return thold + dtcorr;
}

#if XFOIL_STRICT && defined(XFOIL_COMPUTE_NS)
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
