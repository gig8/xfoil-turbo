// The single precision functions that XFOIL calls, giving the same bits on the CPU and the GPU.
// They follow glibc 2.39 as it runs on x86-64 processors with FMA. Its fused operations are written out as fma().
// logf, expf, powf, sinf, cosf: Copyright (C) 2017-2024 Free Software Foundation, Inc., LGPL-2.1-or-later.
// tanhf, expm1f, log10f, atanf, atan2f: Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and
//   distribute this software is freely granted, provided that this notice is preserved.
// Compile without contraction: -ffp-contract=off, or -fmad=false for CUDA.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define XM_FN __host__ __device__ inline
#else
#define XM_FN inline
#endif

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS // a copy for each kind of processor, so that fma() is an instruction where there is one
namespace XFOIL_COMPUTE_NS {
#endif
namespace xm {

XM_FN uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
XM_FN uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
XM_FN float to_float(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
XM_FN double to_double(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
XM_FN double madd(double a, double b, double c) { return ::fma(a, b, c); }
XM_FN float nan_value() { return to_float(0x7fc00000u); }
XM_FN float infinity() { return to_float(0x7f800000u); }

// 1/c for 16 intervals, shared by log and pow
XM_FN double inv_c(int i) {
    static constexpr double t[16] = {
        0x1.661ec79f8f3bep+0, 0x1.571ed4aaf883dp+0, 0x1.49539f0f010bp+0,  0x1.3c995b0b80385p+0,
        0x1.30d190c8864a5p+0, 0x1.25e227b0b8eap+0,  0x1.1bb4a4a1a343fp+0, 0x1.12358f08ae5bap+0,
        0x1.0953f419900a7p+0, 0x1p+0,               0x1.e608cfd9a47acp-1, 0x1.ca4b31f026aap-1,
        0x1.b2036576afce6p-1, 0x1.9c2d163a1aa2dp-1, 0x1.886e6037841edp-1, 0x1.767dcf5534862p-1};
    return t[i];
}

#ifdef __CUDA_ARCH__
struct Pair { float h, l; }; // h + l, with l much the smaller
XM_FN Pair two_sum(float a, float b) { const float s = a + b, t = s - a; return {s, (a - (s - t)) + (b - t)}; }
XM_FN Pair two_prod(float a, float b) { const float p = a * b; return {p, ::fmaf(a, b, -p)}; }
XM_FN Pair inv_c_pair(int i) {
    static constexpr Pair t[16] = {
        {0x1.661ec8p+0f, -0x1.81c31p-26f},
        {0x1.571ed4p+0f, 0x1.55f108p-25f},
        {0x1.4953ap+0f, -0x1.e1fdeap-25f},
        {0x1.3c995cp+0f, -0x1.e8ff9p-25f},
        {0x1.30d19p+0f, 0x1.910c94p-25f},
        {0x1.25e228p+0f, -0x1.3d1c58p-26f},
        {0x1.1bb4a4p+0f, 0x1.434688p-25f},
        {0x1.12359p+0f, -0x1.eea348p-25f},
        {0x1.0953f4p+0f, 0x1.9900a8p-28f},
        {0x1p+0f, 0x0p+0f},
        {0x1.e608dp-1f, -0x1.32dc2ap-28f},
        {0x1.ca4b32p-1f, -0x1.fb2acp-30f},
        {0x1.b20366p-1f, -0x1.12a064p-26f},
        {0x1.9c2d16p-1f, 0x1.d0d516p-28f},
        {0x1.886e6p-1f, 0x1.bc20f6p-28f},
        {0x1.767ddp-1f, -0x1.5596f4p-26f},
    };
    return t[i];
}
XM_FN Pair log_c_pair(int i) {
    static constexpr Pair t[16] = {
        {-0x1.57bf78p-2f, -0x1.1955bcp-31f},
        {-0x1.2bef0ap-2f, -0x1.f01b76p-28f},
        {-0x1.01eae8p-2f, 0x1.5d8b32p-31f},
        {-0x1.b31d8ap-3f, -0x1.a0893ap-29f},
        {-0x1.6574fp-3f, -0x1.580eecp-28f},
        {-0x1.1aa2bcp-3f, -0x1.e7204p-29f},
        {-0x1.a4e76cp-4f, -0x1.d181ccp-29f},
        {-0x1.1973c6p-4f, 0x1.67b8ccp-30f},
        {-0x1.252f44p-5f, 0x1.c7bcf8p-31f},
        {0x0p+0f, 0x0p+0f},
        {0x1.aa5aa6p-5f, -0x1.06d33ep-32f},
        {0x1.c5e53ap-4f, 0x1.46c5d6p-29f},
        {0x1.526e58p-3f, -0x1.1be4ap-28f},
        {0x1.bc286p-3f, 0x1.a448eep-28f},
        {0x1.1058bcp-2f, 0x1.140fdcp-27f},
        {0x1.404306p-2f, -0x1.09223ep-27f},
    };
    return t[i];
}
XM_FN Pair exp2_pair(int i) {
    static constexpr Pair t[32] = {
        {0x1p+0f, 0x0p+0f},
        {0x1.059b0ep+0f, -0x1.9d4f52p-25f},
        {0x1.0b5586p+0f, 0x1.9f3122p-25f},
        {0x1.11301ep+0f, -0x1.fdb496p-25f},
        {0x1.172b84p+0f, -0x1.c15742p-27f},
        {0x1.1d4874p+0f, -0x1.d2e8cap-25f},
        {0x1.2387a6p+0f, 0x1.ceac48p-25f},
        {0x1.29e9ep+0f, -0x1.5c0424p-25f},
        {0x1.306fep+0f, 0x1.4636e2p-25f},
        {0x1.371a74p+0f, -0x1.18aac6p-25f},
        {0x1.3dea64p+0f, 0x1.824684p-25f},
        {0x1.44e086p+0f, 0x1.8624b4p-30f},
        {0x1.4bfdaep+0f, -0x1.593abcp-25f},
        {0x1.5342b6p+0f, -0x1.2c561p-25f},
        {0x1.5ab07ep+0f, -0x1.5bd5ecp-27f},
        {0x1.6247ecp+0f, -0x1.f8b55p-25f},
        {0x1.6a09e6p+0f, 0x1.9fcef4p-26f},
        {0x1.71f75ep+0f, 0x1.1d8beep-25f},
        {0x1.7a1148p+0f, -0x1.829fdp-25f},
        {0x1.82589ap+0f, -0x1.accc7cp-26f},
        {0x1.8ace54p+0f, 0x1.15506ep-27f},
        {0x1.93737cp+0f, -0x1.e64744p-25f},
        {0x1.9c4918p+0f, 0x1.51f848p-27f},
        {0x1.a5503cp+0f, -0x1.b83b54p-25f},
        {0x1.ae89fap+0f, -0x1.a94b14p-26f},
        {0x1.b7f77p+0f, -0x1.a09438p-25f},
        {0x1.c199bep+0f, -0x1.3d56b2p-27f},
        {0x1.cb720ep+0f, -0x1.8837ccp-27f},
        {0x1.d5818ep+0f, -0x1.822dbcp-27f},
        {0x1.dfc974p+0f, -0x1.908c94p-25f},
        {0x1.ea4afap+0f, 0x1.52486cp-27f},
        {0x1.f50766p+0f, -0x1.246ebp-26f},
    };
    return t[i];
}

// log() above in pairs of floats, which a GPU works out far faster than doubles. False when the two could round apart.
XM_FN bool log_quick(float x, float& y) {
    const uint32_t ix = bits(x);
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) return false;
    const uint32_t tmp = ix - 0x3f330000u;
    const int i = (tmp >> 19) % 16;
    const float k = static_cast<float>(static_cast<int32_t>(tmp) >> 23), z = to_float(ix - (tmp & (0x1ffu << 23)));
    const Pair inv = inv_c_pair(i), c = log_c_pair(i), p = two_prod(z, inv.h);
    const Pair r = two_sum(p.h - 1.0f, p.l + z * inv.l);
    const Pair s = two_prod(r.h, r.h);
    constexpr Pair a2 = {-0x1.fffffp-2f, 0x1.beb7dcp-27f};
    const Pair q = two_prod(s.h, a2.h);
    const float cube = s.h * r.h;
    const float ql = ::fmaf(s.l + 2.0f * r.h * r.l, a2.h, ::fmaf(s.h, a2.l, q.l)) + cube * ::fmaf(-0x1.00ea34p-2f, r.h, 0x1.5575bp-2f);
    const Pair u = two_sum(k * 0x1.62e4p-1f, c.h), v = two_sum(u.h, r.h), w = two_sum(v.h, q.h);
    const float low = ::fmaf(k, 0x1.7f7d1cp-20f, w.l + (v.l + (u.l + (c.l + (r.l + ql)))));
    const float off = 0x1p-36f * ::fabsf(w.h) + 0x1p-22f * ::fabsf(cube);
    y = w.h + (low - off);
    return y == w.h + (low + off);
}

// The same for exp()
XM_FN bool exp_quick(float x, float& y) {
    if (!(::fabsf(x) < 86.0f)) return false;
    constexpr Pair inv = {0x1.715476p+5f, 0x1.4ae0cp-21f}, one = {0x1.62e43p-6f, -0x1.e75a54p-35f};
    const Pair p = two_prod(x, inv.h);
    const float kd = ::rintf(p.h);
    const Pair r = two_sum(p.h - kd, p.l + x * inv.l);
    if (::fabsf(r.h) > 0.49999f) return false; // the double version may take the next k
    const int ki = static_cast<int>(kd);
    const Pair t = exp2_pair(ki & 31), q = two_prod(r.h, one.h);
    const float ql = ::fmaf(r.h * r.h, ::fmaf(0x1.c6af84p-20f, r.h, 0x1.ebfce6p-13f), ::fmaf(r.l, one.h, ::fmaf(r.h, one.l, q.l)));
    const Pair a = two_prod(t.h, q.h);
    const float h = t.h + a.h;
    const float low = (a.h - (h - t.h)) + ::fmaf(t.h, ql, ::fmaf(t.l, q.h, a.l + t.l));
    const float off = 0x1p-36f * h;
    y = h + (low - off);
    if (y != h + (low + off)) return false;
    y *= to_float(static_cast<uint32_t>((ki >> 5) + 127) << 23);
    return true;
}
#endif

XM_FN float log_double(float x) {
    static constexpr double log_c[16] = {
        -0x1.57bf7808caadep-2, -0x1.2bef0a7c06ddbp-2, -0x1.01eae7f513a67p-2, -0x1.b31d8a68224e9p-3,
        -0x1.6574f0ac07758p-3, -0x1.1aa2bc79c81p-3,   -0x1.a4e76ce8c0e5ep-4, -0x1.1973c5a611cccp-4,
        -0x1.252f438e10c1ep-5, 0x0p+0,                0x1.aa5aa5df25984p-5,  0x1.c5e53aa362eb4p-4,
        0x1.526e57720db08p-3,  0x1.bc2860d22477p-3,   0x1.1058bc8a07ee1p-2,  0x1.4043057b6ee09p-2};
    uint32_t ix = bits(x);
    if (ix == 0x3f800000u) return 0.0f;
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) {
        if (ix * 2 == 0) return -infinity();
        if (ix == 0x7f800000u) return x;
        if ((ix & 0x80000000u) || ix * 2 >= 0xff000000u) return nan_value();
        ix = bits(x * 0x1p23f);
        ix -= 23u << 23;
    }
    const uint32_t tmp = ix - 0x3f330000u;
    const int i = (tmp >> 19) % 16, k = static_cast<int32_t>(tmp) >> 23;
    const double z = static_cast<double>(to_float(ix - (tmp & (0x1ffu << 23))));
    const double r = madd(z, inv_c(i), -1.0);
    const double y0 = madd(static_cast<double>(k), 0x1.62e42fefa39efp-1, log_c[i]);
    const double r2 = r * r;
    double y = madd(0x1.5575b0be00b6ap-2, r, -0x1.ffffef20a4123p-2);
    y = madd(-0x1.00ea348b88334p-2, r2, y);
    y = madd(y, r2, y0 + r);
    return static_cast<float>(y);
}

XM_FN float log(float x) {
#ifdef __CUDA_ARCH__
    float y;
    if (log_quick(x, y)) return y;
#endif
    return log_double(x);
}

// 2^(i/32) - (i << 47)
XM_FN uint64_t exp2_table(uint64_t i) {
    static constexpr uint64_t t[32] = {
        0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
        0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
        0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
        0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
        0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
        0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
        0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
    return t[i % 32];
}

XM_FN float exp_double(float x) {
    const uint32_t top = (bits(x) >> 20) & 0x7ff;
    if (top >= 0x42bu) {
        if (bits(x) == 0xff800000u) return 0.0f;
        if (top >= 0x7f8u) return x + x;
        if (x > 0x1.62e42ep6f) return infinity();
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = static_cast<double>(x), inv = 0x1.71547652b82fep+0 * 32, shift = 0x1.8p+52;
    double kd = madd(inv, xd, shift);
    const uint64_t ki = bits(kd);
    kd -= shift;
    const double r = madd(inv, xd, -kd);
    const double s = to_double(exp2_table(ki) + (ki << 47));
    const double z = madd(0x1.c6af84b912394p-5 / 32 / 32 / 32, r, 0x1.ebfce50fac4f3p-3 / 32 / 32);
    const double r2 = r * r;
    double y = madd(0x1.62e42ff0c52d6p-1 / 32, r, 1.0);
    y = madd(z, r2, y);
    return static_cast<float>(y * s);
}

XM_FN float exp(float x) {
#ifdef __CUDA_ARCH__
    float y;
    if (exp_quick(x, y)) return y;
#endif
    return exp_double(x);
}

XM_FN int pow_check_int(uint32_t iy) { // 0 not an integer, 1 odd, 2 even
    const int e = iy >> 23 & 0xff;
    if (e < 0x7f) return 0;
    if (e > 0x7f + 23) return 2;
    if (iy & ((1u << (0x7f + 23 - e)) - 1)) return 0;
    return (iy & (1u << (0x7f + 23 - e))) ? 1 : 2;
}
XM_FN bool pow_special(uint32_t i) { return 2 * i - 1 >= 2u * 0x7f800000u - 1; }

XM_FN float pow(float x, float y) {
    static constexpr double log2_c[16] = {
        -0x1.efec65b963019p-2, -0x1.b0b6832d4fca4p-2, -0x1.7418b0a1fb77bp-2, -0x1.39de91a6dcf7bp-2,
        -0x1.01d9bf3f2b631p-2, -0x1.97c1d1b3b7afp-3,  -0x1.2f9e393af3c9fp-3, -0x1.960cbbf788d5cp-4,
        -0x1.a6f9db6475fcep-5, 0x0p+0,                0x1.338ca9f24f53dp-4,  0x1.476a9543891bap-3,
        0x1.e840b4ac4e4d2p-3,  0x1.40645f0c6651cp-2,  0x1.88e9c2c1b9ff8p-2,  0x1.ce0a44eb17bccp-2};
    uint32_t sign_bias = 0, ix = bits(x);
    const uint32_t iy = bits(y);
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u || pow_special(iy)) {
        if (pow_special(iy)) {
            if (2 * iy == 0) return 1.0f;
            if (ix == 0x3f800000u) return 1.0f;
            if (2 * ix > 2u * 0x7f800000u || 2 * iy > 2u * 0x7f800000u) return x + y;
            if (2 * ix == 2u * 0x3f800000u) return 1.0f;
            if ((2 * ix < 2u * 0x3f800000u) == !(iy & 0x80000000u)) return 0.0f;
            return y * y;
        }
        if (pow_special(ix)) {
            float x2 = x * x;
            if ((ix & 0x80000000u) && pow_check_int(iy) == 1) x2 = -x2;
            return (iy & 0x80000000u) ? 1 / x2 : x2;
        }
        if (ix & 0x80000000u) {
            const int yint = pow_check_int(iy);
            if (yint == 0) return nan_value();
            if (yint == 1) sign_bias = 1u << 16;
            ix &= 0x7fffffffu;
        }
        if (ix < 0x00800000u) {
            ix = bits(x * 0x1p23f) & 0x7fffffffu;
            ix -= 23u << 23;
        }
    }
    const uint32_t tmp = ix - 0x3f330000u, top = tmp & 0xff800000u;
    const int i = (tmp >> 19) % 16, k = static_cast<int32_t>(top) >> 23;
    const double z = static_cast<double>(to_float(ix - top));
    const double r = madd(z, inv_c(i), -1.0), y0 = log2_c[i] + static_cast<double>(k), r2 = r * r;
    double l = madd(0x1.27616c9496e0bp-2, r, -0x1.71969a075c67ap-2);
    const double p = madd(0x1.ec70a6ca7baddp-2, r, -0x1.7154748bef6c8p-1), r4 = r2 * r2;
    double q = madd(0x1.71547652ab82bp0, r, y0);
    q = madd(p, r2, q);
    l = madd(l, r4, q);
    const double yl = static_cast<double>(y) * l;
    if ((bits(yl) >> 47 & 0xffff) >= bits(126.0) >> 47) {
        if (yl > 0x1.fffffffd1d571p+6) return sign_bias ? -infinity() : infinity();
        if (yl <= -150.0) return sign_bias ? -0.0f : 0.0f;
    }
    const double shift = 0x1.8p+52 / 32;
    double kd = yl + shift;
    const uint64_t ki = bits(kd);
    kd -= shift;
    const double e = yl - kd;
    const double s = to_double(exp2_table(ki) + ((ki + sign_bias) << 47));
    const double w = madd(0x1.c6af84b912394p-5, e, 0x1.ebfce50fac4f3p-3), e2 = e * e;
    double v = madd(0x1.62e42ff0c52d6p-1, e, 1.0);
    v = madd(w, e2, v);
    return static_cast<float>(v * s);
}

// quadrant 0 of sin (odd = 0) or cos (odd = 1), after reduction. negate: the second table of glibc
XM_FN float sincos_poly(double x, double x2, bool negate, int n) {
    if ((n & 1) == 0) {
        const double x3 = x * x2, s1 = madd(x2, -0x1.994eb3774cf24p-13, 0x1.1107605230bc4p-7), x7 = x3 * x2;
        const double s = madd(x3, -0x1.555545995a603p-3, x);
        return static_cast<float>(madd(x7, s1, s));
    }
    const double g = negate ? -1.0 : 1.0, x4 = x2 * x2;
    const double c2 = madd(x2, g * 0x1.99343027bf8c3p-16, g * -0x1.6c087e89a359dp-10);
    const double c1 = madd(x2, g * -0x1.ffffffd0c621cp-2, g), x6 = x4 * x2;
    const double c = madd(x4, g * 0x1.55553e1068f19p-5, c1);
    return static_cast<float>(madd(x6, c2, c));
}

XM_FN float sincos(float y, int cosine) {
    const uint32_t top = (bits(y) >> 20) & 0x7ff;
    double x = y;
    if (top < 0x3f4u) {
        if (top < 0x398u) return cosine ? 1.0f : y;
        return sincos_poly(x, x * x, false, cosine);
    }
    int n, m;
    if (top < 0x42fu) {
        const double r = x * 0x1.45F306DC9C883p+23;
        n = (static_cast<int32_t>(r) + 0x800000) >> 24;
        x = madd(-static_cast<double>(n), 0x1.921FB54442D18p0, x);
        m = n;
    } else if (top < 0x7f8u) {
        static constexpr uint32_t inv_pio4[24] = {
            0xa2,       0xa2f9,     0xa2f983,   0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529,
            0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0,
            0x34ddc0db, 0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041};
        uint32_t xi = bits(y);
        const int sign = xi >> 31, at = (xi >> 26) & 15, shift = (xi >> 23) & 7;
        xi = ((xi & 0xffffffu) | 0x800000u) << shift;
        uint64_t res0 = xi * inv_pio4[at];
        const uint64_t res1 = static_cast<uint64_t>(xi) * inv_pio4[at + 4], res2 = static_cast<uint64_t>(xi) * inv_pio4[at + 8];
        res0 = (res2 >> 32) | (res0 << 32);
        res0 += res1;
        const uint64_t q = (res0 + (1ULL << 61)) >> 62;
        res0 -= q << 62;
        x = static_cast<double>(static_cast<int64_t>(res0)) * 0x1.921FB54442D18p-62;
        n = static_cast<int>(q);
        m = n + sign;
    } else {
        return nan_value();
    }
    const double s = ((m & 3) == 1 || (m & 3) == 2) ? -1.0 : 1.0;
    return sincos_poly(x * s, x * x, (m & 2) != 0, n ^ cosine);
}
XM_FN float sin(float x) { return sincos(x, 0); }
XM_FN float cos(float x) { return sincos(x, 1); }

XM_FN float expm1(float x) {
    const float ln2_hi = 6.9313812256e-01f, ln2_lo = 9.0580006145e-06f, invln2 = 1.4426950216e+00f;
    const float Q1 = -3.3333335072e-02f, Q2 = 1.5873016091e-03f, Q3 = -7.9365076090e-05f, Q4 = 4.0082177293e-06f, Q5 = -2.0109921195e-07f;
    float c = 0.0f;
    int k = 0;
    uint32_t hx = bits(x);
    const bool neg = (hx & 0x80000000u) != 0;
    hx &= 0x7fffffffu;
    if (hx >= 0x4195b844u) {
        if (hx >= 0x42b17218u) {
            if (hx > 0x7f800000u) return x + x;
            if (hx == 0x7f800000u) return neg ? -1.0f : x;
            if (x > 8.8721679688e+01f) return infinity();
        }
        if (neg) return -1.0f;
    }
    if (hx > 0x3eb17218u) {
        float hi, lo;
        if (hx < 0x3F851592u) {
            if (!neg) { hi = x - ln2_hi; lo = ln2_lo; k = 1; }
            else      { hi = x + ln2_hi; lo = -ln2_lo; k = -1; }
        } else {
            k = static_cast<int>(invln2 * x + (neg ? -0.5f : 0.5f));
            const float t = static_cast<float>(k);
            hi = x - t * ln2_hi;
            lo = t * ln2_lo;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x33000000u) {
        return x;
    }
    const float hfx = 0.5f * x, hxs = x * hfx;
    const float r1 = 1.0f + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    float t = 3.0f - r1 * hfx;
    float e = hxs * ((r1 - t) / (6.0f - x * t));
    if (k == 0) return x - (x * e - hxs);
    e = x * (e - c) - c;
    e -= hxs;
    if (k == -1) return 0.5f * (x - e) - 0.5f;
    if (k == 1) return x < -0.25f ? -2.0f * (e - (x + 0.5f)) : 1.0f + 2.0f * (x - e);
    const uint32_t up = static_cast<uint32_t>(k) << 23;
    if (k <= -2 || k > 56) return to_float(bits(1.0f - (e - x)) + up) - 1.0f;
    if (k < 23) {
        t = to_float(0x3f800000u - (0x1000000u >> k));
        return to_float(bits(t - (e - x)) + up);
    }
    t = to_float(static_cast<uint32_t>(0x7f - k) << 23);
    float y = x - (e + t);
    y += 1.0f;
    return to_float(bits(y) + up);
}

XM_FN float tanh(float x) {
    const uint32_t jx = bits(x), ix = jx & 0x7fffffffu;
    const bool neg = (jx & 0x80000000u) != 0;
    if (ix >= 0x7f800000u) return neg ? 1.0f / x - 1.0f : 1.0f / x + 1.0f;
    float z;
    if (ix < 0x41b00000u) {
        if (ix == 0) return x;
        if (ix < 0x24000000u) return x * (1.0f + x);
        if (ix >= 0x3f800000u) {
            const float t = expm1(2.0f * ::fabsf(x));
            z = 1.0f - 2.0f / (t + 2.0f);
        } else {
            const float t = expm1(-2.0f * ::fabsf(x));
            z = -t / (t + 2.0f);
        }
    } else {
        z = 1.0f;
    }
    return neg ? -z : z;
}

XM_FN float log10(float x) {
    int32_t hx = static_cast<int32_t>(bits(x)), k = 0;
    if (hx < 0x00800000) {
        if ((hx & 0x7fffffff) == 0) return -infinity();
        if (hx < 0) return nan_value();
        k -= 25;
        x *= 3.3554432000e+07f;
        hx = static_cast<int32_t>(bits(x));
    }
    if (hx >= 0x7f800000) return x + x;
    k += (hx >> 23) - 127;
    const int32_t i = k < 0 ? 1 : 0;
    const float y = static_cast<float>(k + i);
    x = to_float(static_cast<uint32_t>((hx & 0x007fffff) | ((0x7f - i) << 23)));
    const float z = y * 7.9034151668e-07f + 4.3429449201e-01f * log(x);
    return z + y * 3.0102920532e-01f;
}

XM_FN float atan(float x) {
    static constexpr float hi[4] = {4.6364760399e-01f, 7.8539812565e-01f, 9.8279368877e-01f, 1.5707962513e+00f};
    static constexpr float lo[4] = {5.0121582440e-09f, 3.7748947079e-08f, 3.4473217170e-08f, 7.5497894159e-08f};
    const uint32_t hx = bits(x), ix = hx & 0x7fffffffu;
    const bool neg = (hx & 0x80000000u) != 0;
    int id = -1;
    if (ix >= 0x4c000000u) {
        if (ix > 0x7f800000u) return x + x;
        return neg ? -hi[3] - lo[3] : hi[3] + lo[3];
    }
    if (ix < 0x3ee00000u) {
        if (ix < 0x31000000u) return x;
    } else {
        x = ::fabsf(x);
        if (ix < 0x3f300000u)      { id = 0; x = (2.0f * x - 1.0f) / (2.0f + x); }
        else if (ix < 0x3f980000u) { id = 1; x = (x - 1.0f) / (x + 1.0f); }
        else if (ix < 0x401c0000u) { id = 2; x = (x - 1.5f) / (1.0f + 1.5f * x); }
        else                       { id = 3; x = -1.0f / x; }
    }
    const float z = x * x, w = z * z;
    const float s1 = z * (3.3333334327e-01f + w * (1.4285714924e-01f + w * (9.0908870101e-02f + w * (6.6610731184e-02f + w * (4.9768779427e-02f + w * 1.6285819933e-02f)))));
    const float s2 = w * (-2.0000000298e-01f + w * (-1.1111110449e-01f + w * (-7.6918758452e-02f + w * (-5.8335702866e-02f + w * -3.6531571299e-02f))));
    if (id < 0) return x - x * (s1 + s2);
    const float r = hi[id] - ((x * (s1 + s2) - lo[id]) - x);
    return neg ? -r : r;
}

XM_FN float atan2(float y, float x) {
    const float pi_o_4 = 7.8539818525e-01f, pi_o_2 = 1.5707963705e+00f, pi = 3.1415927410e+00f, pi_lo = -8.7422776573e-08f;
    const int32_t hx = static_cast<int32_t>(bits(x)), hy = static_cast<int32_t>(bits(y));
    const int32_t ix = hx & 0x7fffffff, iy = hy & 0x7fffffff;
    if (ix > 0x7f800000 || iy > 0x7f800000) return x + y;
    if (hx == 0x3f800000) return atan(y);
    const int m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
    if (iy == 0) return m < 2 ? y : (m == 2 ? pi : -pi);
    if (ix == 0) return hy < 0 ? -pi_o_2 : pi_o_2;
    if (ix == 0x7f800000) {
        const float a = iy == 0x7f800000 ? (m < 2 ? pi_o_4 : 3.0f * pi_o_4) : (m < 2 ? 0.0f : pi);
        return (m & 1) ? -a : a;
    }
    if (iy == 0x7f800000) return hy < 0 ? -pi_o_2 : pi_o_2;
    const int k = (iy - ix) >> 23;
    float z;
    if (k > 60) z = pi_o_2 + 0.5f * pi_lo;
    else if (hx < 0 && k < -60) z = 0.0f;
    else z = atan(::fabsf(y / x));
    switch (m) {
        case 0: return z;
        case 1: return to_float(bits(z) ^ 0x80000000u);
        case 2: return pi - (z - pi_lo);
        default: return (z - pi_lo) - pi;
    }
}

} // namespace xm
#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
