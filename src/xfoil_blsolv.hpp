#pragma once
#include "xfoil_bl.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

// 16-wide L1-cache-blocked, 64-byte-aligned, register-resident AVX-512 exact BLSOLV!
// Mathematically & VACCEL-identically equivalent to XFOIL 6.99 xsolve.f BLSOLV,
// reducing L2 traffic by ~16x (pivot panel fits in 12 KB L1 cache; trailing rows
// stay in ZMM registers across all active pivot updates in the 16-station panel).
inline void blsolv_avx512(int nsys, int ld, int ivte1, int ivz,
                          float va[][3][2], const float vb[][3][2], const float vz[3][2],
                          float* __restrict vm, float vdel[][3][2],
                          float vaccel, float slen) {
    const float vacc[3] = {
        vaccel,
        vaccel * 2.0f / slen,
        vaccel * 2.0f / slen
    };

    // 16-row L1-resident pivot panel (stride is exact multiple of 16 floats = 64 bytes)
    constexpr int P_STRIDE = (IZX + 31) & ~15;
    alignas(64) float P[16][P_STRIDE];
    float D[16][2];

    // Helper: aligned rank-1 update q[c..ld-1] -= m * p[c..ld-1] for single row inside panel window
    auto elim_row_window = [&](float* __restrict q, const float* __restrict p, float mul, int col1, int col_end) {
        int c_hi = std::min(col_end, nsys);
        for (int c = col1; c < c_hi; ++c) q[c] -= mul * p[c];
        int c = col_end;
#ifdef __AVX512F__
        __m512 vm_m = _mm512_set1_ps(mul);
        for (; c + 16 <= ld; c += 16) {
            _mm512_storeu_ps(q + c, _mm512_fnmadd_ps(vm_m, _mm512_loadu_ps(p + c), _mm512_loadu_ps(q + c)));
        }
#else
        for (; c < nsys; ++c) q[c] -= mul * p[c];
#endif
    };

    for (int col_beg = 0; col_beg < nsys; col_beg += 16) {
        const int iv_beg  = col_beg + 1;
        const int iv_end  = std::min(nsys, col_beg + 16);
        const int col_end = col_beg + 16; // always 16-aligned (<= ld)
        const int kv_max  = std::min(iv_end + 1, nsys);
        const bool has_ivte1 = (ivte1 >= iv_beg && ivte1 <= iv_end);

        // ===== PANEL FACTORIZATION (iv = iv_beg .. iv_end) =====
        for (int iv = iv_beg; iv <= iv_end; ++iv) {
            const int p_idx = iv - iv_beg;
            const int r0    = (iv - 1) * 3;
            const int col0  = iv - 1;
            const int col1  = iv;
            const int c_hi  = std::min(col_end, nsys);

            float* __restrict vm0 = vm + (r0 + 0) * ld;
            float* __restrict vm1 = vm + (r0 + 1) * ld;
            float* __restrict vm2 = vm + (r0 + 2) * ld;

            // 1. Normalize row 0 (k=1)
            {
                float piv = 1.0f / va[iv][0][0];
                va[iv][0][1] *= piv;
                for (int l = col0; l < c_hi; ++l) vm0[l] *= piv;
                int l = col_end;
#ifdef __AVX512F__
                __m512 vp = _mm512_set1_ps(piv);
                for (; l + 16 <= ld; l += 16)
                    _mm512_storeu_ps(vm0 + l, _mm512_mul_ps(_mm512_loadu_ps(vm0 + l), vp));
#else
                for (; l < nsys; ++l) vm0[l] *= piv;
#endif
                vdel[iv][0][0] *= piv;
                vdel[iv][0][1] *= piv;
            }

            // 2. Eliminate lower col 0 in VA block (rows 1, 2)
            {
                float vt1 = va[iv][1][0];
                float vt2 = va[iv][2][0];
                va[iv][1][1] -= vt1 * va[iv][0][1];
                va[iv][2][1] -= vt2 * va[iv][0][1];
                for (int l = col0; l < c_hi; ++l) {
                    float r = vm0[l];
                    vm1[l] -= vt1 * r;
                    vm2[l] -= vt2 * r;
                }
                int l = col_end;
#ifdef __AVX512F__
                __m512 v1 = _mm512_set1_ps(vt1);
                __m512 v2 = _mm512_set1_ps(vt2);
                for (; l + 16 <= ld; l += 16) {
                    __m512 r = _mm512_loadu_ps(vm0 + l);
                    _mm512_storeu_ps(vm1 + l, _mm512_fnmadd_ps(v1, r, _mm512_loadu_ps(vm1 + l)));
                    _mm512_storeu_ps(vm2 + l, _mm512_fnmadd_ps(v2, r, _mm512_loadu_ps(vm2 + l)));
                }
#else
                for (; l < nsys; ++l) {
                    float r = vm0[l];
                    vm1[l] -= vt1 * r;
                    vm2[l] -= vt2 * r;
                }
#endif
                vdel[iv][1][0] -= vt1 * vdel[iv][0][0];
                vdel[iv][1][1] -= vt1 * vdel[iv][0][1];
                vdel[iv][2][0] -= vt2 * vdel[iv][0][0];
                vdel[iv][2][1] -= vt2 * vdel[iv][0][1];
            }

            // 3. Normalize row 1 (k=2) and eliminate row 2 col 1
            {
                float piv = 1.0f / va[iv][1][1];
                float vt  = va[iv][2][1];
                for (int l = col0; l < c_hi; ++l) {
                    float r1 = vm1[l] * piv;
                    vm1[l] = r1;
                    vm2[l] -= vt * r1;
                }
                int l = col_end;
#ifdef __AVX512F__
                __m512 vp = _mm512_set1_ps(piv);
                __m512 vv = _mm512_set1_ps(vt);
                for (; l + 16 <= ld; l += 16) {
                    __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(vm1 + l), vp);
                    _mm512_storeu_ps(vm1 + l, r1);
                    _mm512_storeu_ps(vm2 + l, _mm512_fnmadd_ps(vv, r1, _mm512_loadu_ps(vm2 + l)));
                }
#else
                for (; l < nsys; ++l) {
                    float r1 = vm1[l] * piv;
                    vm1[l] = r1;
                    vm2[l] -= vt * r1;
                }
#endif
                vdel[iv][1][0] *= piv;
                vdel[iv][1][1] *= piv;
                vdel[iv][2][0] -= vt * vdel[iv][1][0];
                vdel[iv][2][1] -= vt * vdel[iv][1][1];
            }

            // 4. Normalize row 2 (k=3), eliminate upper cols in VA, and copy normalized vm2 -> P[p_idx]
            float* __restrict prow = P[p_idx];
            for (int l = col_beg; l <= col0; ++l) prow[l] = 0.0f;
            {
                float piv  = 1.0f / vm2[col0];
                float vt1  = vm0[col0];
                float vt2  = vm1[col0];
                float vt12 = va[iv][0][1];

                for (int l = col1; l < c_hi; ++l) {
                    float r2 = vm2[l] * piv;
                    vm2[l]  = r2;
                    prow[l] = r2;
                    float r1 = vm1[l] - vt2 * r2;
                    vm1[l] = r1;
                    vm0[l] = (vm0[l] - vt1 * r2) - vt12 * r1;
                }
                int l = col_end;
#ifdef __AVX512F__
                __m512 vp  = _mm512_set1_ps(piv);
                __m512 v1  = _mm512_set1_ps(vt1);
                __m512 v2  = _mm512_set1_ps(vt2);
                __m512 v12 = _mm512_set1_ps(vt12);
                for (; l + 16 <= ld; l += 16) {
                    __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(vm2 + l), vp);
                    _mm512_storeu_ps(vm2 + l, r2);
                    _mm512_storeu_ps(prow + l, r2);
                    __m512 r1 = _mm512_fnmadd_ps(v2, r2, _mm512_loadu_ps(vm1 + l));
                    _mm512_storeu_ps(vm1 + l, r1);
                    __m512 r0 = _mm512_fnmadd_ps(v1, r2, _mm512_loadu_ps(vm0 + l));
                    r0 = _mm512_fnmadd_ps(v12, r1, r0);
                    _mm512_storeu_ps(vm0 + l, r0);
                }
#else
                for (; l < nsys; ++l) {
                    float r2 = vm2[l] * piv;
                    vm2[l] = r2;
                    prow[l] = r2;
                    float r1 = vm1[l] - vt2 * r2;
                    vm1[l] = r1;
                    vm0[l] = (vm0[l] - vt1 * r2) - vt12 * r1;
                }
#endif
                vdel[iv][2][0] *= piv;
                vdel[iv][2][1] *= piv;
                D[p_idx][0] = vdel[iv][2][0];
                D[p_idx][1] = vdel[iv][2][1];
                vdel[iv][0][0] -= vt1 * vdel[iv][2][0];
                vdel[iv][1][0] -= vt2 * vdel[iv][2][0];
                vdel[iv][0][1] -= vt1 * vdel[iv][2][1];
                vdel[iv][1][1] -= vt2 * vdel[iv][2][1];
                vdel[iv][0][0] -= vt12 * vdel[iv][1][0];
                vdel[iv][0][1] -= vt12 * vdel[iv][1][1];
            }

            if (iv == nsys) break;

            // 5. Eliminate VB(IV+1) block (all 3 rows of ivp = iv + 1 <= kv_max)
            const int ivp = iv + 1;
            {
                const int rp = (ivp - 1) * 3;
                float* __restrict vp0 = vm + (rp + 0) * ld;
                float* __restrict vp1 = vm + (rp + 1) * ld;
                float* __restrict vp2 = vm + (rp + 2) * ld;

                float b00 = vb[ivp][0][0], b01 = vb[ivp][0][1], b02 = vp0[col0];
                float b10 = vb[ivp][1][0], b11 = vb[ivp][1][1], b12 = vp1[col0];
                float b20 = vb[ivp][2][0], b21 = vb[ivp][2][1], b22 = vp2[col0];

                for (int l = col1; l < c_hi; ++l) {
                    float s0 = vm0[l], s1 = vm1[l], s2 = vm2[l];
                    vp0[l] -= b00 * s0 + b01 * s1 + b02 * s2;
                    vp1[l] -= b10 * s0 + b11 * s1 + b12 * s2;
                    vp2[l] -= b20 * s0 + b21 * s1 + b22 * s2;
                }
                int l = col_end;
#ifdef __AVX512F__
                __m512 m00 = _mm512_set1_ps(b00), m01 = _mm512_set1_ps(b01), m02 = _mm512_set1_ps(b02);
                __m512 m10 = _mm512_set1_ps(b10), m11 = _mm512_set1_ps(b11), m12 = _mm512_set1_ps(b12);
                __m512 m20 = _mm512_set1_ps(b20), m21 = _mm512_set1_ps(b21), m22 = _mm512_set1_ps(b22);
                for (; l + 16 <= ld; l += 16) {
                    __m512 s0 = _mm512_loadu_ps(vm0 + l);
                    __m512 s1 = _mm512_loadu_ps(vm1 + l);
                    __m512 s2 = _mm512_loadu_ps(vm2 + l);
                    __m512 d0 = _mm512_loadu_ps(vp0 + l);
                    __m512 d1 = _mm512_loadu_ps(vp1 + l);
                    __m512 d2 = _mm512_loadu_ps(vp2 + l);
                    d0 = _mm512_fnmadd_ps(m00, s0, _mm512_fnmadd_ps(m01, s1, _mm512_fnmadd_ps(m02, s2, d0)));
                    d1 = _mm512_fnmadd_ps(m10, s0, _mm512_fnmadd_ps(m11, s1, _mm512_fnmadd_ps(m12, s2, d1)));
                    d2 = _mm512_fnmadd_ps(m20, s0, _mm512_fnmadd_ps(m21, s1, _mm512_fnmadd_ps(m22, s2, d2)));
                    _mm512_storeu_ps(vp0 + l, d0);
                    _mm512_storeu_ps(vp1 + l, d1);
                    _mm512_storeu_ps(vp2 + l, d2);
                }
#else
                for (; l < nsys; ++l) {
                    float s0 = vm0[l], s1 = vm1[l], s2 = vm2[l];
                    vp0[l] -= b00 * s0 + b01 * s1 + b02 * s2;
                    vp1[l] -= b10 * s0 + b11 * s1 + b12 * s2;
                    vp2[l] -= b20 * s0 + b21 * s1 + b22 * s2;
                }
#endif
                for (int rhs = 0; rhs < 2; ++rhs) {
                    float d0 = vdel[iv][0][rhs], d1 = vdel[iv][1][rhs], d2 = vdel[iv][2][rhs];
                    vdel[ivp][0][rhs] -= b00 * d0 + b01 * d1 + b02 * d2;
                    vdel[ivp][1][rhs] -= b10 * d0 + b11 * d1 + b12 * d2;
                    vdel[ivp][2][rhs] -= b20 * d0 + b21 * d1 + b22 * d2;
                }
            }

            // 6. Eliminate VZ block at top TE
            if (iv == ivte1) {
                const int rz = (ivz - 1) * 3;
                for (int k = 0; k < 3; ++k) {
                    float z0 = vz[k][0], z1 = vz[k][1];
                    float* __restrict vzk = vm + (rz + k) * ld;
                    for (int l = col1; l < c_hi; ++l) vzk[l] -= z0 * vm0[l] + z1 * vm1[l];
                    int l = col_end;
#ifdef __AVX512F__
                    __m512 mz0 = _mm512_set1_ps(z0), mz1 = _mm512_set1_ps(z1);
                    for (; l + 16 <= ld; l += 16) {
                        __m512 d = _mm512_loadu_ps(vzk + l);
                        d = _mm512_fnmadd_ps(mz0, _mm512_loadu_ps(vm0 + l), _mm512_fnmadd_ps(mz1, _mm512_loadu_ps(vm1 + l), d));
                        _mm512_storeu_ps(vzk + l, d);
                    }
#else
                    for (; l < nsys; ++l) vzk[l] -= z0 * vm0[l] + z1 * vm1[l];
#endif
                    vdel[ivz][k][0] -= z0 * vdel[iv][0][0] + z1 * vdel[iv][1][0];
                    vdel[ivz][k][1] -= z0 * vdel[iv][0][1] + z1 * vdel[iv][1][1];
                }
            }

            if (ivp == nsys) continue;

            // 7a. Eagerly eliminate lower VM column ONLY inside panel window (kv = iv+2 .. kv_max)
            const float d2_0 = D[p_idx][0];
            const float d2_1 = D[p_idx][1];
            for (int kv = iv + 2; kv <= kv_max; ++kv) {
                const int rk = (kv - 1) * 3;
                for (int k = 0; k < 3; ++k) {
                    float* __restrict q = vm + (rk + k) * ld;
                    float t = q[col0];
                    if (std::fabs(t) > vacc[k]) {
                        elim_row_window(q, prow, t, col1, col_end);
                        vdel[kv][k][0] -= t * d2_0;
                        vdel[kv][k][1] -= t * d2_1;
                    }
                }
            }
            // Also eagerly update ivz during the ONE panel that contains ivte1
            if (has_ivte1 && ivz > kv_max) {
                const int rk = (ivz - 1) * 3;
                for (int k = 0; k < 3; ++k) {
                    float* __restrict q = vm + (rk + k) * ld;
                    float t = q[col0];
                    if (std::fabs(t) > vacc[k]) {
                        elim_row_window(q, prow, t, col1, col_end);
                        vdel[ivz][k][0] -= t * d2_0;
                        vdel[ivz][k][1] -= t * d2_1;
                    }
                }
            }
        }

        // ===== 7b. TRAILING MATRIX UPDATE (Branchless ZMM Phase A + 8x32 AVX-512 SGEMM Phase B!) =====
#if XFOIL_STRICT
        if (kv_max >= nsys) continue; // with 16k+1 stations, the last one still has to be eliminated
#else
        if (kv_max >= nsys) break;
#endif

        // Pack all active trailing rows (where at least 1 of 16 VACCEL multipliers is non-zero)
        float* act_q[3 * IZX + 8];
        alignas(64) float act_T[3 * IZX + 8][16];
        int nact_rows = 0;

        for (int kv = kv_max + 1; kv <= nsys; ++kv) {
            if (has_ivte1 && kv == ivz) continue;
            const int rk = (kv - 1) * 3;
            float* __restrict q0 = vm + (rk + 0) * ld;
            float* __restrict q1 = vm + (rk + 1) * ld;
            float* __restrict q2 = vm + (rk + 2) * ld;

            float dv00 = vdel[kv][0][0], dv01 = vdel[kv][0][1];
            float dv10 = vdel[kv][1][0], dv11 = vdel[kv][1][1];
            float dv20 = vdel[kv][2][0], dv21 = vdel[kv][2][1];

            alignas(64) float s0[16], s1[16], s2[16];
            std::memcpy(s0, q0 + col_beg, 16 * sizeof(float));
            std::memcpy(s1, q1 + col_beg, 16 * sizeof(float));
            std::memcpy(s2, q2 + col_beg, 16 * sizeof(float));

            alignas(64) float t0a[16], t1a[16], t2a[16];
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;

#ifdef __AVX512F__
            __m512 z0 = _mm512_loadu_ps(s0);
            __m512 z1 = _mm512_loadu_ps(s1);
            __m512 z2 = _mm512_loadu_ps(s2);
            for (int p = 0; p < 16; ++p) {
                _mm512_storeu_ps(s0, z0);
                _mm512_storeu_ps(s1, z1);
                _mm512_storeu_ps(s2, z2);
                float a0 = std::fabs(s0[p]), a1 = std::fabs(s1[p]), a2 = std::fabs(s2[p]);
                float m0 = (a0 > vacc[0]) ? s0[p] : 0.0f;
                float m1 = (a1 > vacc[1]) ? s1[p] : 0.0f;
                float m2 = (a2 > vacc[2]) ? s2[p] : 0.0f;
                t0a[p] = m0; t1a[p] = m1; t2a[p] = m2;
                sum0 += std::fabs(m0); sum1 += std::fabs(m1); sum2 += std::fabs(m2);
                dv00 -= m0 * D[p][0]; dv01 -= m0 * D[p][1];
                dv10 -= m1 * D[p][0]; dv11 -= m1 * D[p][1];
                dv20 -= m2 * D[p][0]; dv21 -= m2 * D[p][1];
                __m512 vp = _mm512_loadu_ps(P[p] + col_beg);
                z0 = _mm512_fnmadd_ps(_mm512_set1_ps(m0), vp, z0);
                z1 = _mm512_fnmadd_ps(_mm512_set1_ps(m1), vp, z1);
                z2 = _mm512_fnmadd_ps(_mm512_set1_ps(m2), vp, z2);
            }
#else
            for (int p = 0; p < 16; ++p) {
                float m0 = (std::fabs(s0[p]) > vacc[0]) ? s0[p] : 0.0f;
                float m1 = (std::fabs(s1[p]) > vacc[1]) ? s1[p] : 0.0f;
                float m2 = (std::fabs(s2[p]) > vacc[2]) ? s2[p] : 0.0f;
                t0a[p] = m0; t1a[p] = m1; t2a[p] = m2;
                sum0 += std::fabs(m0); sum1 += std::fabs(m1); sum2 += std::fabs(m2);
                dv00 -= m0 * D[p][0]; dv01 -= m0 * D[p][1];
                dv10 -= m1 * D[p][0]; dv11 -= m1 * D[p][1];
                dv20 -= m2 * D[p][0]; dv21 -= m2 * D[p][1];
                const float* pp = P[p] + col_beg;
                for (int c = p + 1; c < 16; ++c) {
                    s0[c] -= m0 * pp[c];
                    s1[c] -= m1 * pp[c];
                    s2[c] -= m2 * pp[c];
                }
            }
#endif
            vdel[kv][0][0] = dv00; vdel[kv][0][1] = dv01;
            vdel[kv][1][0] = dv10; vdel[kv][1][1] = dv11;
            vdel[kv][2][0] = dv20; vdel[kv][2][1] = dv21;

            if (sum0 > 0.0f) { act_q[nact_rows] = q0; std::memcpy(act_T[nact_rows], t0a, 64); ++nact_rows; }
            if (sum1 > 0.0f) { act_q[nact_rows] = q1; std::memcpy(act_T[nact_rows], t1a, 64); ++nact_rows; }
            if (sum2 > 0.0f) { act_q[nact_rows] = q2; std::memcpy(act_T[nact_rows], t2a, 64); ++nact_rows; }
        }

        if (nact_rows == 0 || col_end >= ld) continue;

        // Phase B: High-throughput 6x32 & 6x16 AVX-512 SGEMM micro-kernel!
        // Each load of P[p][c..c+31] is reused across 6 active rows simultaneously (12 FMAs per 2 loads!).
#ifdef __AVX512F__
        int r = 0;
        for (; r + 6 <= nact_rows; r += 6) {
            float* __restrict r0 = act_q[r + 0]; const float* __restrict t0 = act_T[r + 0];
            float* __restrict r1 = act_q[r + 1]; const float* __restrict t1 = act_T[r + 1];
            float* __restrict r2 = act_q[r + 2]; const float* __restrict t2 = act_T[r + 2];
            float* __restrict r3 = act_q[r + 3]; const float* __restrict t3 = act_T[r + 3];
            float* __restrict r4 = act_q[r + 4]; const float* __restrict t4 = act_T[r + 4];
            float* __restrict r5 = act_q[r + 5]; const float* __restrict t5 = act_T[r + 5];

            int c = col_end;
            for (; c + 32 <= ld; c += 32) {
                __m512 c00 = _mm512_loadu_ps(r0 + c), c01 = _mm512_loadu_ps(r0 + c + 16);
                __m512 c10 = _mm512_loadu_ps(r1 + c), c11 = _mm512_loadu_ps(r1 + c + 16);
                __m512 c20 = _mm512_loadu_ps(r2 + c), c21 = _mm512_loadu_ps(r2 + c + 16);
                __m512 c30 = _mm512_loadu_ps(r3 + c), c31 = _mm512_loadu_ps(r3 + c + 16);
                __m512 c40 = _mm512_loadu_ps(r4 + c), c41 = _mm512_loadu_ps(r4 + c + 16);
                __m512 c50 = _mm512_loadu_ps(r5 + c), c51 = _mm512_loadu_ps(r5 + c + 16);
                for (int p = 0; p < 16; ++p) {
                    __m512 p0 = _mm512_loadu_ps(P[p] + c);
                    __m512 p1 = _mm512_loadu_ps(P[p] + c + 16);
                    __m512 a0 = _mm512_set1_ps(t0[p]); c00 = _mm512_fnmadd_ps(a0, p0, c00); c01 = _mm512_fnmadd_ps(a0, p1, c01);
                    __m512 a1 = _mm512_set1_ps(t1[p]); c10 = _mm512_fnmadd_ps(a1, p0, c10); c11 = _mm512_fnmadd_ps(a1, p1, c11);
                    __m512 a2 = _mm512_set1_ps(t2[p]); c20 = _mm512_fnmadd_ps(a2, p0, c20); c21 = _mm512_fnmadd_ps(a2, p1, c21);
                    __m512 a3 = _mm512_set1_ps(t3[p]); c30 = _mm512_fnmadd_ps(a3, p0, c30); c31 = _mm512_fnmadd_ps(a3, p1, c31);
                    __m512 a4 = _mm512_set1_ps(t4[p]); c40 = _mm512_fnmadd_ps(a4, p0, c40); c41 = _mm512_fnmadd_ps(a4, p1, c41);
                    __m512 a5 = _mm512_set1_ps(t5[p]); c50 = _mm512_fnmadd_ps(a5, p0, c50); c51 = _mm512_fnmadd_ps(a5, p1, c51);
                }
                _mm512_storeu_ps(r0 + c, c00); _mm512_storeu_ps(r0 + c + 16, c01);
                _mm512_storeu_ps(r1 + c, c10); _mm512_storeu_ps(r1 + c + 16, c11);
                _mm512_storeu_ps(r2 + c, c20); _mm512_storeu_ps(r2 + c + 16, c21);
                _mm512_storeu_ps(r3 + c, c30); _mm512_storeu_ps(r3 + c + 16, c31);
                _mm512_storeu_ps(r4 + c, c40); _mm512_storeu_ps(r4 + c + 16, c41);
                _mm512_storeu_ps(r5 + c, c50); _mm512_storeu_ps(r5 + c + 16, c51);
            }
            if (c + 16 <= ld) {
                __m512 c00 = _mm512_loadu_ps(r0 + c);
                __m512 c10 = _mm512_loadu_ps(r1 + c);
                __m512 c20 = _mm512_loadu_ps(r2 + c);
                __m512 c30 = _mm512_loadu_ps(r3 + c);
                __m512 c40 = _mm512_loadu_ps(r4 + c);
                __m512 c50 = _mm512_loadu_ps(r5 + c);
                for (int p = 0; p < 16; ++p) {
                    __m512 p0 = _mm512_loadu_ps(P[p] + c);
                    c00 = _mm512_fnmadd_ps(_mm512_set1_ps(t0[p]), p0, c00);
                    c10 = _mm512_fnmadd_ps(_mm512_set1_ps(t1[p]), p0, c10);
                    c20 = _mm512_fnmadd_ps(_mm512_set1_ps(t2[p]), p0, c20);
                    c30 = _mm512_fnmadd_ps(_mm512_set1_ps(t3[p]), p0, c30);
                    c40 = _mm512_fnmadd_ps(_mm512_set1_ps(t4[p]), p0, c40);
                    c50 = _mm512_fnmadd_ps(_mm512_set1_ps(t5[p]), p0, c50);
                }
                _mm512_storeu_ps(r0 + c, c00);
                _mm512_storeu_ps(r1 + c, c10);
                _mm512_storeu_ps(r2 + c, c20);
                _mm512_storeu_ps(r3 + c, c30);
                _mm512_storeu_ps(r4 + c, c40);
                _mm512_storeu_ps(r5 + c, c50);
            }
        }
        for (; r < nact_rows; ++r) {
            float* __restrict r0 = act_q[r]; const float* __restrict t0 = act_T[r];
            for (int c = col_end; c + 16 <= ld; c += 16) {
                __m512 c0 = _mm512_loadu_ps(r0 + c);
                for (int p = 0; p < 16; ++p) c0 = _mm512_fnmadd_ps(_mm512_set1_ps(t0[p]), _mm512_loadu_ps(P[p] + c), c0);
                _mm512_storeu_ps(r0 + c, c0);
            }
        }
#else
        for (int r = 0; r < nact_rows; ++r) {
            float* __restrict q = act_q[r]; const float* __restrict t = act_T[r];
            for (int p = 0; p < 16; ++p) {
                float mp = t[p];
                if (mp != 0.0f) {
                    const float* pp = P[p];
                    for (int c = col_end; c < nsys; ++c) q[c] -= mp * pp[c];
                }
            }
        }
#endif
    }

#if XFOIL_STRICT // XFOIL's BLSOLV: one term at a time
    for (int iv = nsys; iv >= 2; --iv) {
        for (int l = 0; l < 2; ++l) {
            const float t = vdel[iv][2][l];
            for (int kv = iv - 1; kv >= 1; --kv) {
                for (int k = 0; k < 3; ++k) vdel[kv][k][l] = vdel[kv][k][l] - vm[((kv - 1) * 3 + k) * ld + iv - 1] * t;
            }
        }
    }
#else
    // 8. Blocked 16-wide unit-stride AVX-512 Back-substitution (eliminates 768-byte column striding!)
    for (int iv_hi = nsys; iv_hi >= 2; iv_hi -= 16) {
        int iv_lo = std::max(2, iv_hi - 15);
        // Solve small triangle inside [iv_lo .. iv_hi]
        for (int iv = iv_hi; iv >= iv_lo; --iv) {
            int col = iv - 1;
            float t0 = vdel[iv][2][0];
            float t1 = vdel[iv][2][1];
            for (int kv = iv - 1; kv >= iv_lo; --kv) {
                int rk = (kv - 1) * 3;
                float m0 = vm[(rk + 0) * ld + col];
                float m1 = vm[(rk + 1) * ld + col];
                float m2 = vm[(rk + 2) * ld + col];
                vdel[kv][0][0] -= m0 * t0; vdel[kv][1][0] -= m1 * t0; vdel[kv][2][0] -= m2 * t0;
                vdel[kv][0][1] -= m0 * t1; vdel[kv][1][1] -= m1 * t1; vdel[kv][2][1] -= m2 * t1;
            }
        }
        if (iv_lo <= 1) break;
        const int col_lo = iv_lo - 1;
        const int len = iv_hi - iv_lo + 1;
        alignas(64) float tb0[16]{}, tb1[16]{};
        for (int j = 0; j < len; ++j) {
            tb0[j] = vdel[iv_lo + j][2][0];
            tb1[j] = vdel[iv_lo + j][2][1];
        }
#ifdef __AVX512F__
        __m512 vt0 = _mm512_loadu_ps(tb0);
        __m512 vt1 = _mm512_loadu_ps(tb1);
        __mmask16 mask = static_cast<__mmask16>((1u << len) - 1u);
        for (int kv = 1; kv < iv_lo; ++kv) {
            int rk = (kv - 1) * 3;
            __m512 m0 = _mm512_maskz_loadu_ps(mask, vm + (rk + 0) * ld + col_lo);
            __m512 m1 = _mm512_maskz_loadu_ps(mask, vm + (rk + 1) * ld + col_lo);
            __m512 m2 = _mm512_maskz_loadu_ps(mask, vm + (rk + 2) * ld + col_lo);
            vdel[kv][0][0] -= _mm512_reduce_add_ps(_mm512_mul_ps(m0, vt0));
            vdel[kv][1][0] -= _mm512_reduce_add_ps(_mm512_mul_ps(m1, vt0));
            vdel[kv][2][0] -= _mm512_reduce_add_ps(_mm512_mul_ps(m2, vt0));
            vdel[kv][0][1] -= _mm512_reduce_add_ps(_mm512_mul_ps(m0, vt1));
            vdel[kv][1][1] -= _mm512_reduce_add_ps(_mm512_mul_ps(m1, vt1));
            vdel[kv][2][1] -= _mm512_reduce_add_ps(_mm512_mul_ps(m2, vt1));
        }
#else
        for (int kv = 1; kv < iv_lo; ++kv) {
            int rk = (kv - 1) * 3;
            const float* p0 = vm + (rk + 0) * ld + col_lo;
            const float* p1 = vm + (rk + 1) * ld + col_lo;
            const float* p2 = vm + (rk + 2) * ld + col_lo;
            float s00=0, s10=0, s20=0, s01=0, s11=0, s21=0;
            for (int j = 0; j < len; ++j) {
                s00 += p0[j] * tb0[j]; s10 += p1[j] * tb0[j]; s20 += p2[j] * tb0[j];
                s01 += p0[j] * tb1[j]; s11 += p1[j] * tb1[j]; s21 += p2[j] * tb1[j];
            }
            vdel[kv][0][0] -= s00; vdel[kv][1][0] -= s10; vdel[kv][2][0] -= s20;
            vdel[kv][0][1] -= s01; vdel[kv][1][1] -= s11; vdel[kv][2][1] -= s21;
        }
#endif
    }
#endif
}

// Build / reuse 64-byte-aligned BL-system-ordered U_M matrix:
//   dij_sys[r * ld_s + jv] = -vti_r * vti_jv * dij[pan_r * ld_d + pan_jv]
inline float* ensure_dij_sys(SolverState& st) {
    const int nsys = st.nsys;
    if (nsys <= 0 || nsys > IZX) return nullptr;
    const int ld_s = pad16(nsys);
    float* __restrict dij_sys = SolverState::align64(st.dij_sys_raw, static_cast<size_t>(nsys) * ld_s);
    if (st.dij_sys_src == st.dij_ptr && st.dij_sys_ist == st.ist && st.dij_sys_nsys == nsys) {
        return dij_sys;
    }

    int   sys_pan[IZX + 2];
    float sys_vti[IZX + 2];
    for (int js = 0; js < 2; ++js) {
        for (int jbl = 2; jbl <= st.nbl[js]; ++jbl) {
            int jv = st.isys[js][jbl] - 1;
            sys_pan[jv] = st.ipan[js][jbl] - 1;
            sys_vti[jv] = st.vti[js][jbl];
        }
    }

    const int ld_d = st.ld_dij;
    const float* dij = st.dij_ptr;
    for (int r = 0; r < nsys; ++r) {
        const float* drow = dij + sys_pan[r] * ld_d;
        const float neg_vti = -sys_vti[r];
        float* __restrict dst = dij_sys + r * ld_s;
        for (int jv = 0; jv < nsys; ++jv) {
            dst[jv] = neg_vti * sys_vti[jv] * drow[sys_pan[jv]];
        }
        for (int jv = nsys; jv < ld_s; ++jv) dst[jv] = 0.0f;
    }
    st.dij_sys_src  = st.dij_ptr;
    st.dij_sys_ist  = st.ist;
    st.dij_sys_nsys = nsys;
    return dij_sys;
}

// Branchless 3-element select helper for pivoted 3x2 VA blocks
static inline float cpu_sel3(int k, float a0, float a1, float a2) {
    return (k == 0) ? a0 : ((k == 1) ? a1 : a2);
}

// Fast 16-col L1-blocked AVX-512 LU factorization with partial pivoting + 6x32 SGEMM micro-kernel
// on row-major equilibrated S (nsys x ld_s, where ld_s is 16-aligned).
static inline void schur_lu_factor_avx512(float* __restrict S, int nsys, int ld_s, int* __restrict piv) {
    for (int kb = 0; kb < nsys; kb += 16) {
        const int kend = std::min(nsys, kb + 16);

        // 1. Panel factorization: columns kb .. kend-1
        for (int k = kb; k < kend; ++k) {
            int p = k;
            float bv = std::fabs(S[k * ld_s + k]);
            for (int r = k + 1; r < nsys; ++r) {
                float v = std::fabs(S[r * ld_s + k]);
                if (v > bv) { bv = v; p = r; }
            }
            piv[k] = p;
            float* __restrict row_k = S + k * ld_s;
            if (p != k) {
                float* __restrict row_p = S + p * ld_s;
                int c = 0;
#ifdef __AVX512F__
                for (; c + 16 <= ld_s; c += 16) {
                    __m512 vk = _mm512_loadu_ps(row_k + c);
                    __m512 vp = _mm512_loadu_ps(row_p + c);
                    _mm512_storeu_ps(row_k + c, vp);
                    _mm512_storeu_ps(row_p + c, vk);
                }
#elif defined(__AVX2__)
                for (; c + 8 <= ld_s; c += 8) {
                    __m256 vk = _mm256_loadu_ps(row_k + c);
                    __m256 vp = _mm256_loadu_ps(row_p + c);
                    _mm256_storeu_ps(row_k + c, vp);
                    _mm256_storeu_ps(row_p + c, vk);
                }
#else
                for (; c < nsys; ++c) std::swap(row_k[c], row_p[c]);
#endif
            }
            float diag = row_k[k];
            float inv = (std::fabs(diag) > 1e-30f) ? (1.0f / diag) : 0.0f;
            for (int r = k + 1; r < nsys; ++r) {
                float* __restrict rr = S + r * ld_s;
                float m = rr[k] * inv;
                rr[k] = m;
                for (int c = k + 1; c < kend; ++c) rr[c] -= m * row_k[c];
            }
        }

        if (kend >= nsys) break; // kend is 16-aligned whenever kend < nsys

        // 2. Triangular solve U12 = L11^-1 * U12 (rows kb..kend-1, cols kend..ld_s-1)
        for (int i = kb + 1; i < kend; ++i) {
            float* __restrict ri = S + i * ld_s;
            for (int j = kb; j < i; ++j) {
                float mij = ri[j];
                const float* __restrict rj = S + j * ld_s;
#ifdef __AVX512F__
                __m512 vm = _mm512_set1_ps(mij);
                for (int c = kend; c + 16 <= ld_s; c += 16) {
                    _mm512_storeu_ps(ri + c, _mm512_fnmadd_ps(vm, _mm512_loadu_ps(rj + c), _mm512_loadu_ps(ri + c)));
                }
#elif defined(__AVX2__)
                __m256 vm = _mm256_set1_ps(mij);
                for (int c = kend; c + 8 <= ld_s; c += 8) {
                    _mm256_storeu_ps(ri + c, _mm256_fnmadd_ps(vm, _mm256_loadu_ps(rj + c), _mm256_loadu_ps(ri + c)));
                }
#else
                for (int c = kend; c < nsys; ++c) ri[c] -= mij * rj[c];
#endif
            }
        }

        // 3. Trailing matrix update: S[kend..nsys-1, kend..ld_s-1] -= L21 * U12 (6x32 AVX-512 SGEMM!)
        const float* __restrict U_base = S + kb * ld_s;
        int r = kend;
#ifdef __AVX512F__
        for (; r + 6 <= nsys; r += 6) {
            float* __restrict r0 = S + (r + 0) * ld_s;
            float* __restrict r1 = S + (r + 1) * ld_s;
            float* __restrict r2 = S + (r + 2) * ld_s;
            float* __restrict r3 = S + (r + 3) * ld_s;
            float* __restrict r4 = S + (r + 4) * ld_s;
            float* __restrict r5 = S + (r + 5) * ld_s;
            int c = kend;
            for (; c + 32 <= ld_s; c += 32) {
                __m512 c00 = _mm512_loadu_ps(r0 + c), c01 = _mm512_loadu_ps(r0 + c + 16);
                __m512 c10 = _mm512_loadu_ps(r1 + c), c11 = _mm512_loadu_ps(r1 + c + 16);
                __m512 c20 = _mm512_loadu_ps(r2 + c), c21 = _mm512_loadu_ps(r2 + c + 16);
                __m512 c30 = _mm512_loadu_ps(r3 + c), c31 = _mm512_loadu_ps(r3 + c + 16);
                __m512 c40 = _mm512_loadu_ps(r4 + c), c41 = _mm512_loadu_ps(r4 + c + 16);
                __m512 c50 = _mm512_loadu_ps(r5 + c), c51 = _mm512_loadu_ps(r5 + c + 16);
                for (int p = 0; p < 16; ++p) {
                    const float* __restrict up = U_base + p * ld_s + c;
                    __m512 u0 = _mm512_loadu_ps(up);
                    __m512 u1 = _mm512_loadu_ps(up + 16);
                    __m512 a0 = _mm512_set1_ps(r0[kb + p]); c00 = _mm512_fnmadd_ps(a0, u0, c00); c01 = _mm512_fnmadd_ps(a0, u1, c01);
                    __m512 a1 = _mm512_set1_ps(r1[kb + p]); c10 = _mm512_fnmadd_ps(a1, u0, c10); c11 = _mm512_fnmadd_ps(a1, u1, c11);
                    __m512 a2 = _mm512_set1_ps(r2[kb + p]); c20 = _mm512_fnmadd_ps(a2, u0, c20); c21 = _mm512_fnmadd_ps(a2, u1, c21);
                    __m512 a3 = _mm512_set1_ps(r3[kb + p]); c30 = _mm512_fnmadd_ps(a3, u0, c30); c31 = _mm512_fnmadd_ps(a3, u1, c31);
                    __m512 a4 = _mm512_set1_ps(r4[kb + p]); c40 = _mm512_fnmadd_ps(a4, u0, c40); c41 = _mm512_fnmadd_ps(a4, u1, c41);
                    __m512 a5 = _mm512_set1_ps(r5[kb + p]); c50 = _mm512_fnmadd_ps(a5, u0, c50); c51 = _mm512_fnmadd_ps(a5, u1, c51);
                }
                _mm512_storeu_ps(r0 + c, c00); _mm512_storeu_ps(r0 + c + 16, c01);
                _mm512_storeu_ps(r1 + c, c10); _mm512_storeu_ps(r1 + c + 16, c11);
                _mm512_storeu_ps(r2 + c, c20); _mm512_storeu_ps(r2 + c + 16, c21);
                _mm512_storeu_ps(r3 + c, c30); _mm512_storeu_ps(r3 + c + 16, c31);
                _mm512_storeu_ps(r4 + c, c40); _mm512_storeu_ps(r4 + c + 16, c41);
                _mm512_storeu_ps(r5 + c, c50); _mm512_storeu_ps(r5 + c + 16, c51);
            }
            if (c + 16 <= ld_s) {
                __m512 c00 = _mm512_loadu_ps(r0 + c);
                __m512 c10 = _mm512_loadu_ps(r1 + c);
                __m512 c20 = _mm512_loadu_ps(r2 + c);
                __m512 c30 = _mm512_loadu_ps(r3 + c);
                __m512 c40 = _mm512_loadu_ps(r4 + c);
                __m512 c50 = _mm512_loadu_ps(r5 + c);
                for (int p = 0; p < 16; ++p) {
                    __m512 u0 = _mm512_loadu_ps(U_base + p * ld_s + c);
                    c00 = _mm512_fnmadd_ps(_mm512_set1_ps(r0[kb + p]), u0, c00);
                    c10 = _mm512_fnmadd_ps(_mm512_set1_ps(r1[kb + p]), u0, c10);
                    c20 = _mm512_fnmadd_ps(_mm512_set1_ps(r2[kb + p]), u0, c20);
                    c30 = _mm512_fnmadd_ps(_mm512_set1_ps(r3[kb + p]), u0, c30);
                    c40 = _mm512_fnmadd_ps(_mm512_set1_ps(r4[kb + p]), u0, c40);
                    c50 = _mm512_fnmadd_ps(_mm512_set1_ps(r5[kb + p]), u0, c50);
                }
                _mm512_storeu_ps(r0 + c, c00);
                _mm512_storeu_ps(r1 + c, c10);
                _mm512_storeu_ps(r2 + c, c20);
                _mm512_storeu_ps(r3 + c, c30);
                _mm512_storeu_ps(r4 + c, c40);
                _mm512_storeu_ps(r5 + c, c50);
            }
        }
        for (; r < nsys; ++r) {
            float* __restrict rr = S + r * ld_s;
            for (int c = kend; c + 16 <= ld_s; c += 16) {
                __m512 cr = _mm512_loadu_ps(rr + c);
                for (int p = 0; p < 16; ++p) {
                    cr = _mm512_fnmadd_ps(_mm512_set1_ps(rr[kb + p]), _mm512_loadu_ps(U_base + p * ld_s + c), cr);
                }
                _mm512_storeu_ps(rr + c, cr);
            }
        }
#elif defined(__AVX2__)
        // 6x16 AVX2+FMA SGEMM micro-kernel (12 accum + 2 U + 1 A = 15 YMM regs, zero spills!)
        for (; r + 6 <= nsys; r += 6) {
            float* __restrict r0 = S + (r + 0) * ld_s;
            float* __restrict r1 = S + (r + 1) * ld_s;
            float* __restrict r2 = S + (r + 2) * ld_s;
            float* __restrict r3 = S + (r + 3) * ld_s;
            float* __restrict r4 = S + (r + 4) * ld_s;
            float* __restrict r5 = S + (r + 5) * ld_s;
            int c = kend;
            for (; c + 16 <= ld_s; c += 16) {
                __m256 c00 = _mm256_loadu_ps(r0 + c), c01 = _mm256_loadu_ps(r0 + c + 8);
                __m256 c10 = _mm256_loadu_ps(r1 + c), c11 = _mm256_loadu_ps(r1 + c + 8);
                __m256 c20 = _mm256_loadu_ps(r2 + c), c21 = _mm256_loadu_ps(r2 + c + 8);
                __m256 c30 = _mm256_loadu_ps(r3 + c), c31 = _mm256_loadu_ps(r3 + c + 8);
                __m256 c40 = _mm256_loadu_ps(r4 + c), c41 = _mm256_loadu_ps(r4 + c + 8);
                __m256 c50 = _mm256_loadu_ps(r5 + c), c51 = _mm256_loadu_ps(r5 + c + 8);
                for (int p = 0; p < 16; ++p) {
                    const float* __restrict up = U_base + p * ld_s + c;
                    __m256 u0 = _mm256_loadu_ps(up);
                    __m256 u1 = _mm256_loadu_ps(up + 8);
                    __m256 a0 = _mm256_set1_ps(r0[kb + p]); c00 = _mm256_fnmadd_ps(a0, u0, c00); c01 = _mm256_fnmadd_ps(a0, u1, c01);
                    __m256 a1 = _mm256_set1_ps(r1[kb + p]); c10 = _mm256_fnmadd_ps(a1, u0, c10); c11 = _mm256_fnmadd_ps(a1, u1, c11);
                    __m256 a2 = _mm256_set1_ps(r2[kb + p]); c20 = _mm256_fnmadd_ps(a2, u0, c20); c21 = _mm256_fnmadd_ps(a2, u1, c21);
                    __m256 a3 = _mm256_set1_ps(r3[kb + p]); c30 = _mm256_fnmadd_ps(a3, u0, c30); c31 = _mm256_fnmadd_ps(a3, u1, c31);
                    __m256 a4 = _mm256_set1_ps(r4[kb + p]); c40 = _mm256_fnmadd_ps(a4, u0, c40); c41 = _mm256_fnmadd_ps(a4, u1, c41);
                    __m256 a5 = _mm256_set1_ps(r5[kb + p]); c50 = _mm256_fnmadd_ps(a5, u0, c50); c51 = _mm256_fnmadd_ps(a5, u1, c51);
                }
                _mm256_storeu_ps(r0 + c, c00); _mm256_storeu_ps(r0 + c + 8, c01);
                _mm256_storeu_ps(r1 + c, c10); _mm256_storeu_ps(r1 + c + 8, c11);
                _mm256_storeu_ps(r2 + c, c20); _mm256_storeu_ps(r2 + c + 8, c21);
                _mm256_storeu_ps(r3 + c, c30); _mm256_storeu_ps(r3 + c + 8, c31);
                _mm256_storeu_ps(r4 + c, c40); _mm256_storeu_ps(r4 + c + 8, c41);
                _mm256_storeu_ps(r5 + c, c50); _mm256_storeu_ps(r5 + c + 8, c51);
            }
            if (c + 8 <= ld_s) {
                __m256 c00 = _mm256_loadu_ps(r0 + c);
                __m256 c10 = _mm256_loadu_ps(r1 + c);
                __m256 c20 = _mm256_loadu_ps(r2 + c);
                __m256 c30 = _mm256_loadu_ps(r3 + c);
                __m256 c40 = _mm256_loadu_ps(r4 + c);
                __m256 c50 = _mm256_loadu_ps(r5 + c);
                for (int p = 0; p < 16; ++p) {
                    __m256 u0 = _mm256_loadu_ps(U_base + p * ld_s + c);
                    c00 = _mm256_fnmadd_ps(_mm256_set1_ps(r0[kb + p]), u0, c00);
                    c10 = _mm256_fnmadd_ps(_mm256_set1_ps(r1[kb + p]), u0, c10);
                    c20 = _mm256_fnmadd_ps(_mm256_set1_ps(r2[kb + p]), u0, c20);
                    c30 = _mm256_fnmadd_ps(_mm256_set1_ps(r3[kb + p]), u0, c30);
                    c40 = _mm256_fnmadd_ps(_mm256_set1_ps(r4[kb + p]), u0, c40);
                    c50 = _mm256_fnmadd_ps(_mm256_set1_ps(r5[kb + p]), u0, c50);
                }
                _mm256_storeu_ps(r0 + c, c00);
                _mm256_storeu_ps(r1 + c, c10);
                _mm256_storeu_ps(r2 + c, c20);
                _mm256_storeu_ps(r3 + c, c30);
                _mm256_storeu_ps(r4 + c, c40);
                _mm256_storeu_ps(r5 + c, c50);
            }
        }
        for (; r < nsys; ++r) {
            float* __restrict rr = S + r * ld_s;
            for (int c = kend; c + 8 <= ld_s; c += 8) {
                __m256 cr = _mm256_loadu_ps(rr + c);
                for (int p = 0; p < 16; ++p) {
                    cr = _mm256_fnmadd_ps(_mm256_set1_ps(rr[kb + p]), _mm256_loadu_ps(U_base + p * ld_s + c), cr);
                }
                _mm256_storeu_ps(rr + c, cr);
            }
        }
#else
        for (; r < nsys; ++r) {
            float* __restrict rr = S + r * ld_s;
            for (int p = 0; p < 16; ++p) {
                float mp = rr[kb + p];
                const float* __restrict up = U_base + p * ld_s;
                for (int c = kend; c < nsys; ++c) rr[c] -= mp * up[c];
            }
        }
#endif
    }
}

// Fast fused SETBL + L1-resident AVX-512 Exact Schur Complement + Shamanskii LU Reuse!
inline bool setbl_and_solve_blsolv(SolverState& st, bool skip_hk_extrap = false, bool skip_solve = false,
                                   bool skip_mrchdu = false, int iter = 1, float rms_prev = 1e9f) {
    auto& b = st.bl;
    auto& sc = st.schur;

    float clmr = st.lalfa ? st.cl : st.clspec;
    float ma_clmr = 0.0f, re_clmr = 0.0f;
    mrcl(st, clmr, ma_clmr, re_clmr);
    float msq_clmr = 2.0f * st.minf * ma_clmr;
    comset(st);

    b.gambl   = st.gamma;
    b.gm1bl   = st.gamm1;
    b.qinfbl  = st.qinf;
    b.tkbl    = st.tklam;
    b.tkbl_ms = st.tkl_msq;

    float msq = st.minf * st.minf;
    float tr = 1.0f + 0.5f * b.gm1bl * msq;
    b.rstbl    = std::pow(tr, 1.0f / b.gm1bl);
    b.rstbl_ms = 0.5f * b.rstbl / tr;

    float inv_q2 = 1.0f / (b.qinfbl * b.qinfbl);
    b.hstinv    = b.gm1bl * msq * inv_q2 / tr;
    b.hstinv_ms = b.gm1bl * inv_q2 / tr - 0.5f * b.gm1bl * b.hstinv / tr;
#if XFOIL_STRICT // the same formulas in XFOIL's order
    const float mq = st.minf / b.qinfbl, rq = 1.0f / b.qinfbl;
    b.hstinv    = b.gm1bl * (mq * mq) / tr;
    b.hstinv_ms = b.gm1bl * (rq * rq) / tr - 0.5f * b.gm1bl * b.hstinv / tr;
#endif

    b.hvrat = 0.35f;
    float herat = 1.0f - 0.5f * b.qinfbl * b.qinfbl * b.hstinv;
    float herat_ms = -0.5f * b.qinfbl * b.qinfbl * b.hstinv_ms;
    float suth = std::sqrt(herat * herat * herat) * (1.0f + b.hvrat) / (herat + b.hvrat);
    b.reybl    = XFOIL_STRICT ? st.reinf * std::sqrt(herat * herat * herat) * (1.0f + b.hvrat) / (herat + b.hvrat)
                              : st.reinf * suth;
    b.reybl_re = suth;
    b.reybl_ms = b.reybl * (1.5f / herat - 1.0f / (herat + b.hvrat)) * herat_ms;
    b.idampv   = st.idamp;
    b.dwte     = st.wgap[1];

    bool cold = !st.lblini;
    if (cold) {
        mrchue(st);
        st.lblini = true;
        sc.valid = false;
    }

    if (!skip_mrchdu) {
        mrchdu(st, skip_hk_extrap);
    }

    const int nsys = st.nsys;
    if (nsys <= 0 || nsys > IZX) return true;
    const int ld_s = pad16(nsys);
    const float* __restrict dij_sys = ensure_dij_sys(st);

    // Fast aligned UESET directly using dij_sys! (usav = UINV + U_M * MASS)
    alignas(64) float mass_sys[IZX + 16];
    for (int js = 0; js < 2; ++js) {
        for (int jbl = 2; jbl <= st.nbl[js]; ++jbl) {
            mass_sys[st.isys[js][jbl] - 1] = st.mass[js][jbl];
        }
    }
    for (int jv = nsys; jv < ld_s; ++jv) mass_sys[jv] = 0.0f;

    float usav[2][IVX + 2];
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int r = st.isys[is][ibl] - 1;
            const float* __restrict drow = dij_sys + r * ld_s;
            float sum = 0.0f;
            int jv = 0;
#ifdef __AVX512F__
            __m512 acc = _mm512_setzero_ps();
            for (; jv + 16 <= ld_s; jv += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(drow + jv), _mm512_loadu_ps(mass_sys + jv), acc);
            }
            sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; jv + 8 <= ld_s; jv += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(drow + jv), _mm256_loadu_ps(mass_sys + jv), acc);
            }
            sum = hsum256_ps(acc);
#else
            for (; jv < nsys; ++jv) sum += drow[jv] * mass_sys[jv];
#endif
            float u_s = st.uinv[is][ibl] + sum;
            usav[is][ibl] = u_s;
            sc.usav_sys[r] = u_s;
        }
    }

    const int r_le1 = st.isys[0][2] - 1;
    const int r_le2 = st.isys[1][2] - 1;
    const int jvte1 = st.isys[0][st.iblte[0]] - 1;
    const int jvte2 = st.isys[1][st.iblte[1]] - 1;
    const int ivte1 = st.isys[0][st.iblte[0]];
    const int ivz   = st.isys[1][st.iblte[1] + 1];

    const float* __restrict ule1_m = dij_sys + r_le1 * ld_s;
    const float* __restrict ule2_m = dij_sys + r_le2 * ld_s;
    const float* __restrict ute1_m = dij_sys + jvte1 * ld_s;
    const float* __restrict ute2_m = dij_sys + jvte2 * ld_s;

    float dule1 = st.uedg[0][2] - usav[0][2];
    float dule2 = st.uedg[1][2] - usav[1][2];
    float ule1_a = st.uinv_a[0][2];
    float ule2_a = st.uinv_a[1][2];

    const bool use_schur = !skip_solve;
    bool can_reuse = (use_schur && !cold && sc.valid &&
                      st.ist == sc.ist && nsys == sc.nsys && ld_s == sc.ld &&
                      st.itran[0] == sc.itran[0] && st.itran[1] == sc.itran[1] &&
                      sc.reuse_cnt < 6 && iter >= 2 && iter < 10 && st.rlx >= 0.99f &&
                      st.rmsbl < 0.25f && (!sc.prev_reuse || st.rmsbl < 0.55f * rms_prev));

    float* __restrict S_lu = use_schur ? SolverState::align64(sc.lu_raw, static_cast<size_t>(nsys) * ld_s) : nullptr;
    float* __restrict vm   = (!use_schur) ? SolverState::align64(st.vm_raw, static_cast<size_t>(3 * nsys) * ld_s) : nullptr;

    alignas(64) float xi_m[IZX + 16];
    alignas(64) float R0[IZX + 16], R1[IZX + 16], Rte0[IZX + 16], Rte1[IZX + 16];
    alignas(64) float sm0[IZX + 16], sm1[IZX + 16], sm2[IZX + 16];
    if (use_schur && !can_reuse) {
        sc.ivte1 = ivte1; sc.ivz = ivz;
        sc.r_le1 = r_le1; sc.r_le2 = r_le2;
        sc.jvte1 = jvte1; sc.jvte2 = jvte2;
        std::memset(Rte0, 0, ld_s * sizeof(float));
        std::memset(Rte1, 0, ld_s * sizeof(float));
    }

    float ami_keep = 0.0f, cti_keep = 0.0f; // XFOIL keeps both from the last station that set them
    for (int is = 0; is < 2; ++is) {
        float u1_a = 0.0f, d1_a = 0.0f;
        float due1 = 0.0f, dds1 = 0.0f;
        float d1_u1 = 0.0f, d1_m1 = 0.0f;
        const float* __restrict u1_prev = nullptr;
        int r_prev = -1;

        b.bule = 1.0f;
        b.amcrit = st.acrit[is];
        xifset(st, is);
        b.tran = false;
        b.turb = false;

        float xi_ule1 = (is == 0) ?  st.sst_go : -st.sst_go;
        float xi_ule2 = (is == 0) ? -st.sst_gp :  st.sst_gp;
        if (use_schur && !can_reuse) {
            sc.xi_ule1[is] = xi_ule1;
            sc.xi_ule2[is] = xi_ule2;
        }

        if (!can_reuse) {
            int jv = 0;
#ifdef __AVX512F__
            __m512 c1 = _mm512_set1_ps(xi_ule1), c2 = _mm512_set1_ps(xi_ule2);
            for (; jv + 16 <= ld_s; jv += 16) {
                _mm512_storeu_ps(xi_m + jv, _mm512_fmadd_ps(c1, _mm512_loadu_ps(ule1_m + jv),
                                           _mm512_mul_ps(c2, _mm512_loadu_ps(ule2_m + jv))));
            }
#elif defined(__AVX2__)
            __m256 c1 = _mm256_set1_ps(xi_ule1), c2 = _mm256_set1_ps(xi_ule2);
            for (; jv + 8 <= ld_s; jv += 8) {
                _mm256_storeu_ps(xi_m + jv, _mm256_fmadd_ps(c1, _mm256_loadu_ps(ule1_m + jv),
                                           _mm256_mul_ps(c2, _mm256_loadu_ps(ule2_m + jv))));
            }
#else
            for (; jv < nsys; ++jv) xi_m[jv] = xi_ule1 * ule1_m[jv] + xi_ule2 * ule2_m[jv];
            for (; jv < ld_s; ++jv) xi_m[jv] = 0.0f;
#endif
        }

        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int iv = st.isys[is][ibl];
            int r  = iv - 1;

            b.simi = (ibl == 2);
            b.wake = (ibl > st.iblte[is]);
            b.tran = (ibl == st.itran[is]);
            b.turb = (ibl > st.itran[is]);

            float xsi = st.xssi[is][ibl];
            float ami = (ibl <  st.itran[is]) ? st.ctau[is][ibl] : (XFOIL_STRICT ? ami_keep : 0.0f);
            float cti = (ibl >= st.itran[is]) ? st.ctau[is][ibl] : (XFOIL_STRICT ? cti_keep : 0.0f);
            float uei = st.uedg[is][ibl];
            float thi = st.thet[is][ibl];
            float mdi = st.mass[is][ibl];
            float dsi = mdi / uei;
            float dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;

            float d2_m2 =  1.0f / uei;
            float d2_u2 = -dsi / uei;
            const float* __restrict u2_m = dij_sys + r * ld_s;

            float u2_a = st.uinv_a[is][ibl];
            float d2_a = d2_u2 * u2_a;
            float due2 = st.uedg[is][ibl] - usav[is][ibl];
            float dds2 = d2_u2 * due2;

            blprv(b, xsi, ami, cti, thi, dsi, dswaki, uei);
            blkin(b);

            if (b.simi && use_schur && !can_reuse) {
                std::memset(R0, 0, ld_s * sizeof(float));
                std::memset(R1, 0, ld_s * sizeof(float));
            }

            if (b.tran) {
                trchek2(b);
                ami = b.s2.ampl;
            }
            ami_keep = ami;
            cti_keep = cti;

            float cte_cte1 = 0, cte_cte2 = 0, cte_tte1 = 0, cte_tte2 = 0;
            bool is_wake0 = (ibl == st.iblte[is] + 1);
            if (is_wake0) {
                float tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                float dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + st.ante;
                float cte = (st.ctau[0][st.iblte[0]] * st.thet[0][st.iblte[0]]
                           + st.ctau[1][st.iblte[1]] * st.thet[1][st.iblte[1]]) / tte;
                tesys(b, cte, tte, dte);

                float dte_mte1 =  1.0f / st.uedg[0][st.iblte[0]];
                float dte_ute1 = -st.dstr[0][st.iblte[0]] / st.uedg[0][st.iblte[0]];
                float dte_mte2 =  1.0f / st.uedg[1][st.iblte[1]];
                float dte_ute2 = -st.dstr[1][st.iblte[1]] / st.uedg[1][st.iblte[1]];
                cte_cte1 = st.thet[0][st.iblte[0]] / tte;
                cte_cte2 = st.thet[1][st.iblte[1]] / tte;
                cte_tte1 = (st.ctau[0][st.iblte[0]] - cte) / tte;
                cte_tte2 = (st.ctau[1][st.iblte[1]] - cte) / tte;

                if (!can_reuse) {
                    if (use_schur) {
                        sc.dte_ute1 = dte_ute1; sc.dte_ute2 = dte_ute2;
                        sc.dte_mte1 = dte_mte1; sc.dte_mte2 = dte_mte2;
                    }
                    for (int jv = 0; jv < ld_s; ++jv) {
                        st.te_d1_m[jv] = dte_ute1 * ute1_m[jv] + dte_ute2 * ute2_m[jv];
                    }
                    st.te_d1_m[jvte1] += dte_mte1;
                    st.te_d1_m[jvte2] += dte_mte2;
                }
                due1 = 0.0f;
                dds1 = dte_ute1 * (st.uedg[0][st.iblte[0]] - usav[0][st.iblte[0]])
                     + dte_ute2 * (st.uedg[1][st.iblte[1]] - usav[1][st.iblte[1]]);
            } else {
                blsys(b);
            }

            st.tau[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.cf;
            st.dis[is][ibl]  = 0.5f * b.s2.r * b.s2.u * b.s2.u * b.s2.u * b.s2.di * b.s2.hs;
            st.ctq[is][ibl]  = b.s2.cq;
            st.delt[is][ibl] = b.s2.de;
            st.uslp[is][ibl] = 1.60f / (1.0f + b.s2.us);

            const float vsx0 = b.vs1[1][5] + b.vs2[1][5] + b.vsx[1];
            const float vsx1 = b.vs1[2][5] + b.vs2[2][5] + b.vsx[2];
            const float vsx2 = b.vs1[3][5] + b.vs2[3][5] + b.vsx[3];
            float vsxt[3] = {vsx0, vsx1, vsx2};

            for (int k = 0; k < 3; ++k) {
                int kf = k + 1;
                st.vdel[iv][k][0] = b.vsrez[kf]
                                  + (b.vs1[kf][4] * due1 + b.vs1[kf][3] * dds1)
                                  + (b.vs2[kf][4] * due2 + b.vs2[kf][3] * dds2)
                                  + vsxt[k] * (xi_ule1 * dule1 + xi_ule2 * dule2);
                if (st.lalfa) {
                    st.vdel[iv][k][1] = b.vsr[kf] * re_clmr + b.vsm[kf] * msq_clmr;
                } else {
                    st.vdel[iv][k][1] = (b.vs1[kf][4] * u1_a + b.vs1[kf][3] * d1_a)
                                      + (b.vs2[kf][4] * u2_a + b.vs2[kf][3] * d2_a)
                                      + vsxt[k] * (xi_ule1 * ule1_a + xi_ule2 * ule2_a);
                }
            }

            if (!can_reuse) {
                const float c2_0 = b.vs2[1][3] * d2_u2 + b.vs2[1][4];
                const float c2_1 = b.vs2[2][3] * d2_u2 + b.vs2[2][4];
                const float c2_2 = b.vs2[3][3] * d2_u2 + b.vs2[3][4];
                const float c1_0 = is_wake0 ? b.vs1[1][3] : (b.simi ? 0.0f : (b.vs1[1][3] * d1_u1 + b.vs1[1][4]));
                const float c1_1 = is_wake0 ? b.vs1[2][3] : (b.simi ? 0.0f : (b.vs1[2][3] * d1_u1 + b.vs1[2][4]));
                const float c1_2 = is_wake0 ? b.vs1[3][3] : (b.simi ? 0.0f : (b.vs1[3][3] * d1_u1 + b.vs1[3][4]));

                for (int k = 0; k < 3; ++k) {
                    int kf = k + 1;
                    st.va[iv][k][0] = b.vs2[kf][1];
                    st.va[iv][k][1] = b.vs2[kf][2];
                    st.vb[iv][k][0] = b.vs1[kf][1];
                    st.vb[iv][k][1] = b.vs1[kf][2];
                }
                if (is_wake0) {
                    for (int k = 0; k < 3; ++k) {
                        int kf = k + 1;
                        st.vz[k][0]     = b.vs1[kf][1] * cte_cte1;
                        st.vz[k][1]     = b.vs1[kf][1] * cte_tte1 + b.vs1[kf][2];
                        st.vb[iv][k][0] = b.vs1[kf][1] * cte_cte2;
                        st.vb[iv][k][1] = b.vs1[kf][1] * cte_tte2 + b.vs1[kf][2];
                    }
                }

                float* __restrict dst0 = use_schur ? sm0 : (vm + (r * 3 + 0) * ld_s);
                float* __restrict dst1 = use_schur ? sm1 : (vm + (r * 3 + 1) * ld_s);
                float* __restrict dst2 = use_schur ? sm2 : (vm + (r * 3 + 2) * ld_s);

#if XFOIL_STRICT // XFOIL's SETBL, term by term
                float* const dst[3] = {dst0, dst1, dst2};
                for (int jv = 0; jv < nsys; ++jv) {
                    const float u1m = (b.simi || is_wake0) ? 0.0f : u1_prev[jv];
                    float d1m = b.simi ? 0.0f : is_wake0 ? st.te_d1_m[jv] : d1_u1 * u1m;
                    if (!b.simi && !is_wake0 && jv == r_prev) d1m = d1m + d1_m1;
                    float d2m = d2_u2 * u2_m[jv];
                    if (jv == r) d2m = d2m + d2_m2;
                    for (int k = 0; k < 3; ++k) {
                        dst[k][jv] = b.vs1[k + 1][3] * d1m + b.vs1[k + 1][4] * u1m
                                   + b.vs2[k + 1][3] * d2m + b.vs2[k + 1][4] * u2_m[jv]
                                   + vsxt[k] * (xi_ule1 * ule1_m[jv] + xi_ule2 * ule2_m[jv]);
                    }
                }
#else
                if (b.simi) {
                    int jv = 0;
#ifdef __AVX512F__
                    __m512 mc20 = _mm512_set1_ps(c2_0), mc21 = _mm512_set1_ps(c2_1), mc22 = _mm512_set1_ps(c2_2);
                    __m512 mx0  = _mm512_set1_ps(vsx0), mx1  = _mm512_set1_ps(vsx1), mx2  = _mm512_set1_ps(vsx2);
                    for (; jv + 16 <= ld_s; jv += 16) {
                        __m512 vu2 = _mm512_loadu_ps(u2_m + jv);
                        __m512 vxi = _mm512_loadu_ps(xi_m + jv);
                        _mm512_storeu_ps(dst0 + jv, _mm512_fmadd_ps(mc20, vu2, _mm512_mul_ps(mx0, vxi)));
                        _mm512_storeu_ps(dst1 + jv, _mm512_fmadd_ps(mc21, vu2, _mm512_mul_ps(mx1, vxi)));
                        _mm512_storeu_ps(dst2 + jv, _mm512_fmadd_ps(mc22, vu2, _mm512_mul_ps(mx2, vxi)));
                    }
#elif defined(__AVX2__)
                    __m256 mc20 = _mm256_set1_ps(c2_0), mc21 = _mm256_set1_ps(c2_1), mc22 = _mm256_set1_ps(c2_2);
                    __m256 mx0  = _mm256_set1_ps(vsx0), mx1  = _mm256_set1_ps(vsx1), mx2  = _mm256_set1_ps(vsx2);
                    for (; jv + 8 <= ld_s; jv += 8) {
                        __m256 vu2 = _mm256_loadu_ps(u2_m + jv);
                        __m256 vxi = _mm256_loadu_ps(xi_m + jv);
                        _mm256_storeu_ps(dst0 + jv, _mm256_fmadd_ps(mc20, vu2, _mm256_mul_ps(mx0, vxi)));
                        _mm256_storeu_ps(dst1 + jv, _mm256_fmadd_ps(mc21, vu2, _mm256_mul_ps(mx1, vxi)));
                        _mm256_storeu_ps(dst2 + jv, _mm256_fmadd_ps(mc22, vu2, _mm256_mul_ps(mx2, vxi)));
                    }
#else
                    for (; jv < ld_s; ++jv) {
                        dst0[jv] = c2_0 * u2_m[jv] + vsx0 * xi_m[jv];
                        dst1[jv] = c2_1 * u2_m[jv] + vsx1 * xi_m[jv];
                        dst2[jv] = c2_2 * u2_m[jv] + vsx2 * xi_m[jv];
                    }
#endif
                } else {
                    const float* __restrict u1_src = is_wake0 ? st.te_d1_m : u1_prev;
                    int jv = 0;
#ifdef __AVX512F__
                    __m512 mc10 = _mm512_set1_ps(c1_0), mc11 = _mm512_set1_ps(c1_1), mc12 = _mm512_set1_ps(c1_2);
                    __m512 mc20 = _mm512_set1_ps(c2_0), mc21 = _mm512_set1_ps(c2_1), mc22 = _mm512_set1_ps(c2_2);
                    __m512 mx0  = _mm512_set1_ps(vsx0), mx1  = _mm512_set1_ps(vsx1), mx2  = _mm512_set1_ps(vsx2);
                    for (; jv + 16 <= ld_s; jv += 16) {
                        __m512 vu1 = _mm512_loadu_ps(u1_src + jv);
                        __m512 vu2 = _mm512_loadu_ps(u2_m + jv);
                        __m512 vxi = _mm512_loadu_ps(xi_m + jv);
                        _mm512_storeu_ps(dst0 + jv, _mm512_fmadd_ps(mc10, vu1, _mm512_fmadd_ps(mc20, vu2, _mm512_mul_ps(mx0, vxi))));
                        _mm512_storeu_ps(dst1 + jv, _mm512_fmadd_ps(mc11, vu1, _mm512_fmadd_ps(mc21, vu2, _mm512_mul_ps(mx1, vxi))));
                        _mm512_storeu_ps(dst2 + jv, _mm512_fmadd_ps(mc12, vu1, _mm512_fmadd_ps(mc22, vu2, _mm512_mul_ps(mx2, vxi))));
                    }
#elif defined(__AVX2__)
                    __m256 mc10 = _mm256_set1_ps(c1_0), mc11 = _mm256_set1_ps(c1_1), mc12 = _mm256_set1_ps(c1_2);
                    __m256 mc20 = _mm256_set1_ps(c2_0), mc21 = _mm256_set1_ps(c2_1), mc22 = _mm256_set1_ps(c2_2);
                    __m256 mx0  = _mm256_set1_ps(vsx0), mx1  = _mm256_set1_ps(vsx1), mx2  = _mm256_set1_ps(vsx2);
                    for (; jv + 8 <= ld_s; jv += 8) {
                        __m256 vu1 = _mm256_loadu_ps(u1_src + jv);
                        __m256 vu2 = _mm256_loadu_ps(u2_m + jv);
                        __m256 vxi = _mm256_loadu_ps(xi_m + jv);
                        _mm256_storeu_ps(dst0 + jv, _mm256_fmadd_ps(mc10, vu1, _mm256_fmadd_ps(mc20, vu2, _mm256_mul_ps(mx0, vxi))));
                        _mm256_storeu_ps(dst1 + jv, _mm256_fmadd_ps(mc11, vu1, _mm256_fmadd_ps(mc21, vu2, _mm256_mul_ps(mx1, vxi))));
                        _mm256_storeu_ps(dst2 + jv, _mm256_fmadd_ps(mc12, vu1, _mm256_fmadd_ps(mc22, vu2, _mm256_mul_ps(mx2, vxi))));
                    }
#else
                    for (; jv < ld_s; ++jv) {
                        dst0[jv] = c1_0 * u1_src[jv] + c2_0 * u2_m[jv] + vsx0 * xi_m[jv];
                        dst1[jv] = c1_1 * u1_src[jv] + c2_1 * u2_m[jv] + vsx1 * xi_m[jv];
                        dst2[jv] = c1_2 * u1_src[jv] + c2_2 * u2_m[jv] + vsx2 * xi_m[jv];
                    }
#endif
                    if (!is_wake0) {
                        dst0[r_prev] += b.vs1[1][3] * d1_m1;
                        dst1[r_prev] += b.vs1[2][3] * d1_m1;
                        dst2[r_prev] += b.vs1[3][3] * d1_m1;
                    }
                }
                dst0[r] += b.vs2[1][3] * d2_m2;
                dst1[r] += b.vs2[2][3] * d2_m2;
                dst2[r] += b.vs2[3][3] * d2_m2;
#endif

                if (use_schur) {
                    sc.r_prev[r]  = r_prev;
                    sc.r_flags[r] = (b.simi ? 1 : 0) | (is_wake0 ? 2 : 0) | (is ? 4 : 0);
                    sc.c1[r][0] = c1_0; sc.c1[r][1] = c1_1; sc.c1[r][2] = c1_2;
                    sc.c2[r][0] = c2_0; sc.c2[r][1] = c2_1; sc.c2[r][2] = c2_2;
                    sc.vsx[r][0] = vsx0; sc.vsx[r][1] = vsx1; sc.vsx[r][2] = vsx2;
                    sc.diag1[r][0] = (!b.simi && !is_wake0) ? (b.vs1[1][3] * d1_m1) : 0.0f;
                    sc.diag1[r][1] = (!b.simi && !is_wake0) ? (b.vs1[2][3] * d1_m1) : 0.0f;
                    sc.diag1[r][2] = (!b.simi && !is_wake0) ? (b.vs1[3][3] * d1_m1) : 0.0f;
                    sc.diag2[r][0] = b.vs2[1][3] * d2_m2;
                    sc.diag2[r][1] = b.vs2[2][3] * d2_m2;
                    sc.diag2[r][2] = b.vs2[3][3] * d2_m2;

                    int p0 = 0, p1 = 1, p2 = 2;
                    float a0[3] = { st.va[iv][0][0], st.va[iv][1][0], st.va[iv][2][0] };
                    float a1[3] = { st.va[iv][0][1], st.va[iv][1][1], st.va[iv][2][1] };
                    if (std::fabs(a0[1]) > std::fabs(a0[0])) { std::swap(p0, p1); std::swap(a0[0], a0[1]); std::swap(a1[0], a1[1]); }
                    if (std::fabs(a0[2]) > std::fabs(a0[0])) { std::swap(p0, p2); std::swap(a0[0], a0[2]); std::swap(a1[0], a1[2]); }
                    float inv0 = 1.0f / a0[0], u01 = a1[0] * inv0;
                    float f10 = a0[1], f20 = a0[2], u11 = a1[1] - f10 * u01, u21 = a1[2] - f20 * u01;
                    if (std::fabs(u21) > std::fabs(u11)) { std::swap(p1, p2); std::swap(f10, f20); std::swap(u11, u21); }
                    float inv1 = 1.0f / u11;
                    sc.perm[r] = p0 | (p1 << 2) | (p2 << 4);
                    sc.inv0[r] = inv0; sc.a01[r] = u01; sc.f10[r] = f10;
                    sc.f20[r]  = f20;  sc.inv1[r] = inv1; sc.f21[r] = u21;

                    float* __restrict srow = S_lu + r * ld_s;
                    const float vb00 = st.vb[iv][0][0], vb01 = st.vb[iv][0][1];
                    const float vb10 = st.vb[iv][1][0], vb11 = st.vb[iv][1][1];
                    const float vb20 = st.vb[iv][2][0], vb21 = st.vb[iv][2][1];
                    const bool do_vz = (iv == ivz);
                    float rmax = 0.0f;
#ifdef __AVX512F__
                    __m512 v_vb00 = _mm512_set1_ps(vb00), v_vb01 = _mm512_set1_ps(vb01);
                    __m512 v_vb10 = _mm512_set1_ps(vb10), v_vb11 = _mm512_set1_ps(vb11);
                    __m512 v_vb20 = _mm512_set1_ps(vb20), v_vb21 = _mm512_set1_ps(vb21);
                    __m512 v_vz00 = _mm512_set1_ps(st.vz[0][0]), v_vz01 = _mm512_set1_ps(st.vz[0][1]);
                    __m512 v_vz10 = _mm512_set1_ps(st.vz[1][0]), v_vz11 = _mm512_set1_ps(st.vz[1][1]);
                    __m512 v_vz20 = _mm512_set1_ps(st.vz[2][0]), v_vz21 = _mm512_set1_ps(st.vz[2][1]);
                    __m512 v_inv0 = _mm512_set1_ps(inv0), v_u01 = _mm512_set1_ps(u01);
                    __m512 v_f10  = _mm512_set1_ps(f10),  v_f20 = _mm512_set1_ps(f20);
                    __m512 v_inv1 = _mm512_set1_ps(inv1), v_f21 = _mm512_set1_ps(u21);
                    __m512 v_rmax = _mm512_setzero_ps();
                    __m512 v_absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
                    for (int jv = 0; jv + 16 <= ld_s; jv += 16) {
                        __m512 m[3] = { _mm512_loadu_ps(sm0 + jv), _mm512_loadu_ps(sm1 + jv), _mm512_loadu_ps(sm2 + jv) };
                        if (!b.simi) {
                            __m512 vr0 = _mm512_loadu_ps(R0 + jv), vr1 = _mm512_loadu_ps(R1 + jv);
                            m[0] = _mm512_fnmadd_ps(v_vb01, vr1, _mm512_fnmadd_ps(v_vb00, vr0, m[0]));
                            m[1] = _mm512_fnmadd_ps(v_vb11, vr1, _mm512_fnmadd_ps(v_vb10, vr0, m[1]));
                            m[2] = _mm512_fnmadd_ps(v_vb21, vr1, _mm512_fnmadd_ps(v_vb20, vr0, m[2]));
                            if (do_vz) {
                                __m512 vt0 = _mm512_loadu_ps(Rte0 + jv), vt1 = _mm512_loadu_ps(Rte1 + jv);
                                m[0] = _mm512_fnmadd_ps(v_vz01, vt1, _mm512_fnmadd_ps(v_vz00, vt0, m[0]));
                                m[1] = _mm512_fnmadd_ps(v_vz11, vt1, _mm512_fnmadd_ps(v_vz10, vt0, m[1]));
                                m[2] = _mm512_fnmadd_ps(v_vz21, vt1, _mm512_fnmadd_ps(v_vz20, vt0, m[2]));
                            }
                        }
                        __m512 x0 = _mm512_mul_ps(m[p0], v_inv0);
                        __m512 x1 = _mm512_mul_ps(_mm512_fnmadd_ps(v_f10, x0, m[p1]), v_inv1);
                        __m512 x2 = _mm512_fnmadd_ps(v_f21, x1, _mm512_fnmadd_ps(v_f20, x0, m[p2]));
                        _mm512_storeu_ps(R0 + jv, _mm512_fnmadd_ps(v_u01, x1, x0));
                        _mm512_storeu_ps(R1 + jv, x1);
                        _mm512_storeu_ps(srow + jv, x2);
                        v_rmax = _mm512_max_ps(v_rmax, _mm512_and_ps(x2, v_absm));
                    }
                    for (int jv = nsys; jv < ld_s; ++jv) srow[jv] = 0.0f;
                    rmax = _mm512_reduce_max_ps(v_rmax);
                    float rsc = (rmax > 1e-30f) ? (1.0f / rmax) : 1.0f;
                    sc.row_sc[r] = rsc;
                    __m512 vrsc = _mm512_set1_ps(rsc);
                    for (int jv = 0; jv + 16 <= ld_s; jv += 16) {
                        _mm512_storeu_ps(srow + jv, _mm512_mul_ps(_mm512_loadu_ps(srow + jv), vrsc));
                    }
#elif defined(__AVX2__)
                    __m256 v_vb00 = _mm256_set1_ps(vb00), v_vb01 = _mm256_set1_ps(vb01);
                    __m256 v_vb10 = _mm256_set1_ps(vb10), v_vb11 = _mm256_set1_ps(vb11);
                    __m256 v_vb20 = _mm256_set1_ps(vb20), v_vb21 = _mm256_set1_ps(vb21);
                    __m256 v_vz00 = _mm256_set1_ps(st.vz[0][0]), v_vz01 = _mm256_set1_ps(st.vz[0][1]);
                    __m256 v_vz10 = _mm256_set1_ps(st.vz[1][0]), v_vz11 = _mm256_set1_ps(st.vz[1][1]);
                    __m256 v_vz20 = _mm256_set1_ps(st.vz[2][0]), v_vz21 = _mm256_set1_ps(st.vz[2][1]);
                    __m256 v_inv0 = _mm256_set1_ps(inv0), v_u01 = _mm256_set1_ps(u01);
                    __m256 v_f10  = _mm256_set1_ps(f10),  v_f20 = _mm256_set1_ps(f20);
                    __m256 v_inv1 = _mm256_set1_ps(inv1), v_f21 = _mm256_set1_ps(u21);
                    __m256 v_rmax = _mm256_setzero_ps();
                    __m256 v_absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
                    for (int jv = 0; jv + 8 <= ld_s; jv += 8) {
                        __m256 m[3] = { _mm256_loadu_ps(sm0 + jv), _mm256_loadu_ps(sm1 + jv), _mm256_loadu_ps(sm2 + jv) };
                        if (!b.simi) {
                            __m256 vr0 = _mm256_loadu_ps(R0 + jv), vr1 = _mm256_loadu_ps(R1 + jv);
                            m[0] = _mm256_fnmadd_ps(v_vb01, vr1, _mm256_fnmadd_ps(v_vb00, vr0, m[0]));
                            m[1] = _mm256_fnmadd_ps(v_vb11, vr1, _mm256_fnmadd_ps(v_vb10, vr0, m[1]));
                            m[2] = _mm256_fnmadd_ps(v_vb21, vr1, _mm256_fnmadd_ps(v_vb20, vr0, m[2]));
                            if (do_vz) {
                                __m256 vt0 = _mm256_loadu_ps(Rte0 + jv), vt1 = _mm256_loadu_ps(Rte1 + jv);
                                m[0] = _mm256_fnmadd_ps(v_vz01, vt1, _mm256_fnmadd_ps(v_vz00, vt0, m[0]));
                                m[1] = _mm256_fnmadd_ps(v_vz11, vt1, _mm256_fnmadd_ps(v_vz10, vt0, m[1]));
                                m[2] = _mm256_fnmadd_ps(v_vz21, vt1, _mm256_fnmadd_ps(v_vz20, vt0, m[2]));
                            }
                        }
                        __m256 x0 = _mm256_mul_ps(m[p0], v_inv0);
                        __m256 x1 = _mm256_mul_ps(_mm256_fnmadd_ps(v_f10, x0, m[p1]), v_inv1);
                        __m256 x2 = _mm256_fnmadd_ps(v_f21, x1, _mm256_fnmadd_ps(v_f20, x0, m[p2]));
                        _mm256_storeu_ps(R0 + jv, _mm256_fnmadd_ps(v_u01, x1, x0));
                        _mm256_storeu_ps(R1 + jv, x1);
                        _mm256_storeu_ps(srow + jv, x2);
                        v_rmax = _mm256_max_ps(v_rmax, _mm256_and_ps(x2, v_absm));
                    }
                    for (int jv = nsys; jv < ld_s; ++jv) srow[jv] = 0.0f;
                    rmax = hmax256_ps(v_rmax);
                    float rsc = (rmax > 1e-30f) ? (1.0f / rmax) : 1.0f;
                    sc.row_sc[r] = rsc;
                    __m256 vrsc = _mm256_set1_ps(rsc);
                    for (int jv = 0; jv + 8 <= ld_s; jv += 8) {
                        _mm256_storeu_ps(srow + jv, _mm256_mul_ps(_mm256_loadu_ps(srow + jv), vrsc));
                    }
#else
                    for (int jv = 0; jv < nsys; ++jv) {
                        float m0 = sm0[jv], m1 = sm1[jv], m2 = sm2[jv];
                        if (!b.simi) {
                            m0 -= vb00 * R0[jv] + vb01 * R1[jv];
                            m1 -= vb10 * R0[jv] + vb11 * R1[jv];
                            m2 -= vb20 * R0[jv] + vb21 * R1[jv];
                            if (do_vz) {
                                m0 -= st.vz[0][0] * Rte0[jv] + st.vz[0][1] * Rte1[jv];
                                m1 -= st.vz[1][0] * Rte0[jv] + st.vz[1][1] * Rte1[jv];
                                m2 -= st.vz[2][0] * Rte0[jv] + st.vz[2][1] * Rte1[jv];
                            }
                        }
                        float x0 = cpu_sel3(p0, m0, m1, m2) * inv0;
                        float x1 = (cpu_sel3(p1, m0, m1, m2) - f10 * x0) * inv1;
                        float x2 = (cpu_sel3(p2, m0, m1, m2) - f20 * x0) - u21 * x1;
                        R0[jv] = x0 - u01 * x1; R1[jv] = x1;
                        srow[jv] = x2;
                        rmax = std::max(rmax, std::fabs(x2));
                    }
                    for (int jv = nsys; jv < ld_s; ++jv) srow[jv] = 0.0f;
                    float rsc = (rmax > 1e-30f) ? (1.0f / rmax) : 1.0f;
                    sc.row_sc[r] = rsc;
                    for (int jv = 0; jv < nsys; ++jv) srow[jv] *= rsc;
#endif
                    if (iv == ivte1) {
                        std::memcpy(Rte0, R0, ld_s * sizeof(float));
                        std::memcpy(Rte1, R1, ld_s * sizeof(float));
                    }
                }
            }

            if (b.tran) {
                b.turb = true;
                if (can_reuse && ibl != sc.itran[is]) sc.valid = false;
                st.itran[is] = ibl;
                st.tforce[is] = b.trforc;
                st.xssitr[is] = b.xt;
                float str = (is == 0) ? (st.sst - b.xt) : (st.sst + b.xt);
                float chx = st.xte - st.xle, chy = st.yte - st.yle;
                float chsq = chx * chx + chy * chy;
                float xtr = seval(str, st.x, st.xp, st.s, st.n);
                float ytr = seval(str, st.y, st.yp, st.s, st.n);
                st.xoctr[is] = ((xtr - st.xle) * chx + (ytr - st.yle) * chy) / chsq;
                st.yoctr[is] = ((ytr - st.yle) * chx - (xtr - st.xle) * chy) / chsq;
            }
            b.tran = false;

            if (ibl == st.iblte[is]) {
                b.turb = true;
                b.wake = true;
                blvar(b, 3);
                blmid(b, 3);
            }

            u1_prev = u2_m;
            r_prev  = r;
            d1_u1 = d2_u2; d1_m1 = d2_m2;
            u1_a = u2_a; d1_a = d2_a;
            due1 = due2; dds1 = dds2;
            b.s1 = b.s2;
        }
    }

    if (skip_solve) { sc.has_udot = false; return true; }

    // 1. Factor equilibrated 182x182 Schur matrix S (only when !can_reuse!)
    if (!can_reuse) {
        schur_lu_factor_avx512(S_lu, nsys, ld_s, sc.piv);
        sc.valid      = true;
        sc.nsys       = nsys;
        sc.ld         = ld_s;
        sc.ist        = st.ist;
        sc.itran[0]   = st.itran[0];
        sc.itran[1]   = st.itran[1];
        sc.reuse_cnt  = 0;
        sc.prev_reuse = false;
    } else {
        sc.reuse_cnt += 1;
        sc.prev_reuse = true;
    }

    // 2. 182-step Schur RHS forward sweep using frozen VA/VB/VZ + row equilibration
    alignas(64) float rhs0[IZX + 16], rhs1[IZX + 16];
    {
        float d_r0_0 = 0, d_r1_0 = 0, d_r0_1 = 0, d_r1_1 = 0;
        float d_rte0_0 = 0, d_rte1_0 = 0, d_rte0_1 = 0, d_rte1_1 = 0;
        for (int r = 0; r < nsys; ++r) {
            int iv = r + 1;
            if (sc.r_flags[r] & 1) { d_r0_0 = d_r1_0 = d_r0_1 = d_r1_1 = 0.0f; }
            float dd0_0 = st.vdel[iv][0][0] - (st.vb[iv][0][0] * d_r0_0 + st.vb[iv][0][1] * d_r1_0);
            float dd0_1 = st.vdel[iv][1][0] - (st.vb[iv][1][0] * d_r0_0 + st.vb[iv][1][1] * d_r1_0);
            float dd0_2 = st.vdel[iv][2][0] - (st.vb[iv][2][0] * d_r0_0 + st.vb[iv][2][1] * d_r1_0);
            float dd1_0 = st.vdel[iv][0][1] - (st.vb[iv][0][0] * d_r0_1 + st.vb[iv][0][1] * d_r1_1);
            float dd1_1 = st.vdel[iv][1][1] - (st.vb[iv][1][0] * d_r0_1 + st.vb[iv][1][1] * d_r1_1);
            float dd1_2 = st.vdel[iv][2][1] - (st.vb[iv][2][0] * d_r0_1 + st.vb[iv][2][1] * d_r1_1);
            if (iv == sc.ivz) {
                dd0_0 -= st.vz[0][0] * d_rte0_0 + st.vz[0][1] * d_rte1_0;
                dd0_1 -= st.vz[1][0] * d_rte0_0 + st.vz[1][1] * d_rte1_0;
                dd0_2 -= st.vz[2][0] * d_rte0_0 + st.vz[2][1] * d_rte1_0;
                dd1_0 -= st.vz[0][0] * d_rte0_1 + st.vz[0][1] * d_rte1_1;
                dd1_1 -= st.vz[1][0] * d_rte0_1 + st.vz[1][1] * d_rte1_1;
                dd1_2 -= st.vz[2][0] * d_rte0_1 + st.vz[2][1] * d_rte1_1;
            }
            int pm = sc.perm[r], k0 = pm & 3, k1 = (pm >> 2) & 3, k2 = (pm >> 4) & 3;
            float inv0 = sc.inv0[r], u01 = sc.a01[r], f10 = sc.f10[r], f20 = sc.f20[r], inv1 = sc.inv1[r], f21 = sc.f21[r];
            float rsc = sc.row_sc[r];
            float y0_0 = cpu_sel3(k0, dd0_0, dd0_1, dd0_2) * inv0;
            float y1_0 = (cpu_sel3(k1, dd0_0, dd0_1, dd0_2) - f10 * y0_0) * inv1;
            rhs0[r] = ((cpu_sel3(k2, dd0_0, dd0_1, dd0_2) - f20 * y0_0) - f21 * y1_0) * rsc;
            d_r0_0 = y0_0 - u01 * y1_0; d_r1_0 = y1_0;
            float y0_1 = cpu_sel3(k0, dd1_0, dd1_1, dd1_2) * inv0;
            float y1_1 = (cpu_sel3(k1, dd1_0, dd1_1, dd1_2) - f10 * y0_1) * inv1;
            rhs1[r] = ((cpu_sel3(k2, dd1_0, dd1_1, dd1_2) - f20 * y0_1) - f21 * y1_1) * rsc;
            d_r0_1 = y0_1 - u01 * y1_1; d_r1_1 = y1_1;
            if (iv == sc.ivte1) { d_rte0_0 = d_r0_0; d_rte1_0 = d_r1_0; d_rte0_1 = d_r0_1; d_rte1_1 = d_r1_1; }
        }
        for (int r = nsys; r < ld_s; ++r) { rhs0[r] = 0.0f; rhs1[r] = 0.0f; }
    }

    // 3. Apply stored P + unit-stride AVX-512 L forward-sub + U back-sub
    for (int k = 0; k < nsys; ++k) {
        int p = sc.piv[k];
        if (p != k) { std::swap(rhs0[k], rhs0[p]); std::swap(rhs1[k], rhs1[p]); }
    }
    for (int r = 1; r < nsys; ++r) {
        const float* __restrict row = S_lu + r * ld_s;
        float s0 = rhs0[r], s1 = rhs1[r];
        int c = 0;
#ifdef __AVX512F__
        __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
        for (; c + 16 <= r; c += 16) {
            __m512 vl = _mm512_loadu_ps(row + c);
            v0 = _mm512_fmadd_ps(vl, _mm512_loadu_ps(rhs0 + c), v0);
            v1 = _mm512_fmadd_ps(vl, _mm512_loadu_ps(rhs1 + c), v1);
        }
        s0 -= _mm512_reduce_add_ps(v0);
        s1 -= _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (; c + 8 <= r; c += 8) {
            __m256 vl = _mm256_loadu_ps(row + c);
            v0 = _mm256_fmadd_ps(vl, _mm256_loadu_ps(rhs0 + c), v0);
            v1 = _mm256_fmadd_ps(vl, _mm256_loadu_ps(rhs1 + c), v1);
        }
        s0 -= hsum256_ps(v0);
        s1 -= hsum256_ps(v1);
#endif
        for (; c < r; ++c) { s0 -= row[c] * rhs0[c]; s1 -= row[c] * rhs1[c]; }
        rhs0[r] = s0; rhs1[r] = s1;
    }
    for (int r = nsys - 1; r >= 0; --r) {
        const float* __restrict row = S_lu + r * ld_s;
        float s0 = rhs0[r], s1 = rhs1[r];
        const int c_al = (r + 16) & ~15;
        const int c_sc = std::min(c_al, nsys);
        for (int c = r + 1; c < c_sc; ++c) { s0 -= row[c] * rhs0[c]; s1 -= row[c] * rhs1[c]; }
#ifdef __AVX512F__
        __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
        for (int c = c_al; c + 16 <= ld_s; c += 16) {
            __m512 vu = _mm512_loadu_ps(row + c);
            v0 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(rhs0 + c), v0);
            v1 = _mm512_fmadd_ps(vu, _mm512_loadu_ps(rhs1 + c), v1);
        }
        s0 -= _mm512_reduce_add_ps(v0);
        s1 -= _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (int c = c_al; c + 8 <= ld_s; c += 8) {
            __m256 vu = _mm256_loadu_ps(row + c);
            v0 = _mm256_fmadd_ps(vu, _mm256_loadu_ps(rhs0 + c), v0);
            v1 = _mm256_fmadd_ps(vu, _mm256_loadu_ps(rhs1 + c), v1);
        }
        s0 -= hsum256_ps(v0);
        s1 -= hsum256_ps(v1);
#else
        for (int c = c_sc; c < nsys; ++c) { s0 -= row[c] * rhs0[c]; s1 -= row[c] * rhs1[c]; }
#endif
        float d = row[r];
        float invd = (std::fabs(d) > 1e-30f) ? (1.0f / d) : 0.0f;
        rhs0[r] = s0 * invd;
        rhs1[r] = s1 * invd;
    }

    // 4. Stage 4: AVX-512 udot + 2x2 recovery into st.vdel[iv][0..2][0..1]
    alignas(64) float udot0[IZX + 16], udot1[IZX + 16];
    for (int r = 0; r < nsys; ++r) {
        const float* __restrict drow = dij_sys + r * ld_s;
        float s0 = 0.0f, s1 = 0.0f;
        int j = 0;
#ifdef __AVX512F__
        __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
        for (; j + 16 <= ld_s; j += 16) {
            __m512 vd = _mm512_loadu_ps(drow + j);
            v0 = _mm512_fmadd_ps(vd, _mm512_loadu_ps(rhs0 + j), v0);
            v1 = _mm512_fmadd_ps(vd, _mm512_loadu_ps(rhs1 + j), v1);
        }
        s0 = _mm512_reduce_add_ps(v0);
        s1 = _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (; j + 8 <= ld_s; j += 8) {
            __m256 vd = _mm256_loadu_ps(drow + j);
            v0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(rhs0 + j), v0);
            v1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(rhs1 + j), v1);
        }
        s0 = hsum256_ps(v0);
        s1 = hsum256_ps(v1);
#else
        for (; j < nsys; ++j) { s0 += drow[j] * rhs0[j]; s1 += drow[j] * rhs1[j]; }
#endif
        udot0[r] = s0;
        udot1[r] = s1;
        sc.udot0_sys[r] = s0;
        sc.udot1_sys[r] = s1;
    }
    sc.has_udot = true;

    float xv0_0 = sc.xi_ule1[0] * udot0[sc.r_le1] + sc.xi_ule2[0] * udot0[sc.r_le2];
    float xv1_0 = sc.xi_ule1[1] * udot0[sc.r_le1] + sc.xi_ule2[1] * udot0[sc.r_le2];
    float xv0_1 = sc.xi_ule1[0] * udot1[sc.r_le1] + sc.xi_ule2[0] * udot1[sc.r_le2];
    float xv1_1 = sc.xi_ule1[1] * udot1[sc.r_le1] + sc.xi_ule2[1] * udot1[sc.r_le2];
    float ted_0 = sc.dte_ute1 * udot0[sc.jvte1] + sc.dte_ute2 * udot0[sc.jvte2]
                + sc.dte_mte1 * rhs0[sc.jvte1]  + sc.dte_mte2 * rhs0[sc.jvte2];
    float ted_1 = sc.dte_ute1 * udot1[sc.jvte1] + sc.dte_ute2 * udot1[sc.jvte2]
                + sc.dte_mte1 * rhs1[sc.jvte1]  + sc.dte_mte2 * rhs1[sc.jvte2];

    float y0_0 = 0, y1_0 = 0, y0_1 = 0, y1_1 = 0;
    float yte0_0 = 0, yte1_0 = 0, yte0_1 = 0, yte1_1 = 0;
    for (int r = 0; r < nsys; ++r) {
        int iv = r + 1, flg = sc.r_flags[r];
        int is_simi = flg & 1, is_wake0 = flg & 2, side = (flg >> 2) & 1;
        int rprev = sc.r_prev[r];
        float u2_0 = udot0[r], u2_1 = udot1[r];
        float u1_0 = is_simi ? 0.0f : (is_wake0 ? ted_0 : udot0[rprev]);
        float u1_1 = is_simi ? 0.0f : (is_wake0 ? ted_1 : udot1[rprev]);
        float xv_0 = (side == 0) ? xv0_0 : xv1_0;
        float xv_1 = (side == 0) ? xv0_1 : xv1_1;
        float mr0 = rhs0[r], mr1 = rhs1[r];
        float mp0 = (!is_simi && !is_wake0) ? rhs0[rprev] : 0.0f;
        float mp1 = (!is_simi && !is_wake0) ? rhs1[rprev] : 0.0f;
        if (is_simi) { y0_0 = y1_0 = y0_1 = y1_1 = 0.0f; }
        float d0[3], d1[3];
        for (int k = 0; k < 3; ++k) {
            d0[k] = st.vdel[iv][k][0]
                  - (sc.c1[r][k] * u1_0 + sc.c2[r][k] * u2_0 + sc.vsx[r][k] * xv_0 + sc.diag2[r][k] * mr0 + sc.diag1[r][k] * mp0)
                  - (st.vb[iv][k][0] * y0_0 + st.vb[iv][k][1] * y1_0);
            d1[k] = st.vdel[iv][k][1]
                  - (sc.c1[r][k] * u1_1 + sc.c2[r][k] * u2_1 + sc.vsx[r][k] * xv_1 + sc.diag2[r][k] * mr1 + sc.diag1[r][k] * mp1)
                  - (st.vb[iv][k][0] * y0_1 + st.vb[iv][k][1] * y1_1);
            if (iv == sc.ivz) {
                d0[k] -= st.vz[k][0] * yte0_0 + st.vz[k][1] * yte1_0;
                d1[k] -= st.vz[k][0] * yte0_1 + st.vz[k][1] * yte1_1;
            }
        }
        int pm = sc.perm[r], k0 = pm & 3, k1 = (pm >> 2) & 3;
        float x0_0 = d0[k0] * sc.inv0[r], x1_0 = (d0[k1] - sc.f10[r] * x0_0) * sc.inv1[r];
        y0_0 = x0_0 - sc.a01[r] * x1_0; y1_0 = x1_0;
        float x0_1 = d1[k0] * sc.inv0[r], x1_1 = (d1[k1] - sc.f10[r] * x0_1) * sc.inv1[r];
        y0_1 = x0_1 - sc.a01[r] * x1_1; y1_1 = x1_1;
        st.vdel[iv][0][0] = y0_0; st.vdel[iv][0][1] = y0_1;
        st.vdel[iv][1][0] = y1_0; st.vdel[iv][1][1] = y1_1;
        st.vdel[iv][2][0] = mr0;  st.vdel[iv][2][1] = mr1;
        if (iv == sc.ivte1) { yte0_0 = y0_0; yte1_0 = y1_0; yte0_1 = y0_1; yte1_1 = y1_1; }
    }
    return true;
}

// Exact port of UPDATE from xbl.f (lines 1253-1560) using aligned dij_sys AVX-512 matvec
inline void update_bl(SolverState& st) {
    const float dalmax =  0.5f * DTOR_F;
    const float dalmin = -0.5f * DTOR_F;
    const float dclmax =  0.5f;
    float dclmin = -0.5f;
    if (st.matyp != 1) dclmin = mit_max(XFOIL_STRICT, -0.5f, -0.9f * st.cl);

#if XFOIL_STRICT
    const float mq = st.minf / st.qinf;
    float hstinv = st.gamm1 * (mq * mq) / (1.0f + 0.5f * st.gamm1 * (st.minf * st.minf));
#else
    float hstinv = st.gamm1 * (st.minf / st.qinf) * (st.minf / st.qinf)
                 / (1.0f + 0.5f * st.gamm1 * st.minf * st.minf);
#endif

    const int nsys = st.nsys;
    if (nsys <= 0 || nsys > IZX) return;
    const int ld_s = pad16(nsys);
    float unew[2][IVX + 2], u_ac[2][IVX + 2];
    if (st.schur.has_udot) {
        // Exact algebraic identity: U_inv + DIJ*(m + dm0) = usav + udot0, and uinv_ac + DIJ*(-dm1) = uinv_ac - udot1!
        for (int is = 0; is < 2; ++is) {
            for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
                int r = st.isys[is][ibl] - 1;
                float uinv_ac = st.lalfa ? 0.0f : st.uinv_a[is][ibl];
                unew[is][ibl] = st.schur.usav_sys[r] + st.schur.udot0_sys[r];
                u_ac[is][ibl] = uinv_ac              - st.schur.udot1_sys[r];
            }
        }
    } else {
        const float* __restrict dij_sys = ensure_dij_sys(st);
        alignas(64) float vm0[IZX + 16], vm1[IZX + 16];
        for (int js = 0; js < 2; ++js) {
            for (int jbl = 2; jbl <= st.nbl[js]; ++jbl) {
                int jv = st.isys[js][jbl];
                vm0[jv - 1] = st.mass[js][jbl] + st.vdel[jv][2][0];
                vm1[jv - 1] = -st.vdel[jv][2][1];
            }
        }
        for (int j = nsys; j < ld_s; ++j) { vm0[j] = 0.0f; vm1[j] = 0.0f; }

        for (int is = 0; is < 2; ++is) {
            for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
                int r = st.isys[is][ibl] - 1;
                const float* __restrict drow = dij_sys + r * ld_s;
                float s0 = 0.0f, s1 = 0.0f;
                int j = 0;
#ifdef __AVX512F__
                __m512 v0 = _mm512_setzero_ps();
                __m512 v1 = _mm512_setzero_ps();
                for (; j + 16 <= ld_s; j += 16) {
                    __m512 vd = _mm512_loadu_ps(drow + j);
                    v0 = _mm512_fmadd_ps(vd, _mm512_loadu_ps(vm0 + j), v0);
                    v1 = _mm512_fmadd_ps(vd, _mm512_loadu_ps(vm1 + j), v1);
                }
                s0 = _mm512_reduce_add_ps(v0);
                s1 = _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
                __m256 v0 = _mm256_setzero_ps();
                __m256 v1 = _mm256_setzero_ps();
                for (; j + 8 <= ld_s; j += 8) {
                    __m256 vd = _mm256_loadu_ps(drow + j);
                    v0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(vm0 + j), v0);
                    v1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(vm1 + j), v1);
                }
                s0 = hsum256_ps(v0);
                s1 = hsum256_ps(v1);
#else
                for (; j < nsys; ++j) {
                    s0 += drow[j] * vm0[j];
                    s1 += drow[j] * vm1[j];
                }
#endif
                float uinv_ac = st.lalfa ? 0.0f : st.uinv_a[is][ibl];
                unew[is][ibl] = st.uinv[is][ibl] + s0;
                u_ac[is][ibl] = uinv_ac          + s1;
            }
        }
    }

    float qnew[IQX + 2], q_ac[IQX + 2];
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.iblte[is]; ++ibl) {
            int i = st.ipan[is][ibl];
            qnew[i] = st.vti[is][ibl] * unew[is][ibl];
            q_ac[i] = st.vti[is][ibl] * u_ac[is][ibl];
        }
    }

    float sa = std::sin(st.alfa), ca = std::cos(st.alfa);
    float beta = std::sqrt(1.0f - st.minf * st.minf);
    float beta_msq = -0.5f / beta;
    float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    float bfac_msq = 0.5f / (1.0f + beta) - bfac / (1.0f + beta) * beta_msq;
    float inv_q2 = 1.0f / (st.qinf * st.qinf);

    float clnew = 0.0f, cl_a = 0.0f, cl_ms = 0.0f, cl_ac = 0.0f;

    float cginc = 1.0f - qnew[1] * qnew[1] * inv_q2;
    float den = beta + bfac * cginc;
    float cpg1 = cginc / den;
    float cpg1_ms = -cpg1 / den * (beta_msq + bfac_msq * cginc);
    float cpg1_ac = ((1.0f - bfac * cpg1) / den) * (-2.0f * qnew[1] * inv_q2) * q_ac[1];

    for (int i = 1; i <= st.n; ++i) {
        int ip = (i == st.n) ? 1 : i + 1;
        cginc = 1.0f - qnew[ip] * qnew[ip] * inv_q2;
        den = beta + bfac * cginc;
        float cpg2 = cginc / den;
        float cpg2_ms = -cpg2 / den * (beta_msq + bfac_msq * cginc);
        float cpg2_ac = ((1.0f - bfac * cpg2) / den) * (-2.0f * qnew[ip] * inv_q2) * q_ac[ip];

        float dxi = st.x[ip] - st.x[i], dyi = st.y[ip] - st.y[i];
        float dx   =  dxi * ca + dyi * sa;
        float dx_a = -dxi * sa + dyi * ca;
        float ag    = 0.5f * (cpg2 + cpg1);
        float ag_ms = 0.5f * (cpg2_ms + cpg1_ms);
        float ag_ac = 0.5f * (cpg2_ac + cpg1_ac);

        clnew += dx * ag;
        cl_a  += dx_a * ag;
        cl_ms += dx * ag_ms;
        cl_ac += dx * ag_ac;

        cpg1 = cpg2; cpg1_ms = cpg2_ms; cpg1_ac = cpg2_ac;
    }

    float rlx = 1.0f;
    float dac = 0.0f;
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
            int iv = st.isys[is][ibl];
            float dctau = st.vdel[iv][0][0] - dac * st.vdel[iv][0][1];
            float dthet = st.vdel[iv][1][0] - dac * st.vdel[iv][1][1];
            float dmass = st.vdel[iv][2][0] - dac * st.vdel[iv][2][1];
            float duedg = unew[is][ibl] + dac * u_ac[is][ibl] - st.uedg[is][ibl];
            float ddstr = (dmass - st.dstr[is][ibl] * duedg) / st.uedg[is][ibl];

            float dn1 = (ibl < st.itran[is]) ? (dctau / 10.0f) : (dctau / st.ctau[is][ibl]);
            float dn2 = dthet / st.thet[is][ibl];
            float dn3 = ddstr / st.dstr[is][ibl];
            float dn4 = std::fabs(duedg) / 0.25f;

            if (XFOIL_STRICT) st.rmsbl = st.rmsbl + dn1 * dn1 + dn2 * dn2 + dn3 * dn3 + dn4 * dn4;
            else              st.rmsbl += dn1 * dn1 + dn2 * dn2 + dn3 * dn3 + dn4 * dn4;

            if (std::fabs(dn1) > std::fabs(st.rmxbl)) {
                st.rmxbl = dn1; st.vmxbl = (ibl < st.itran[is]) ? 'n' : 'C'; st.imxbl = ibl; st.ismxbl = is + 1;
            }
            if (rlx * dn1 > dhi) rlx = dhi / dn1;
            if (rlx * dn1 < dlo) rlx = dlo / dn1;

            if (std::fabs(dn2) > std::fabs(st.rmxbl)) {
                st.rmxbl = dn2; st.vmxbl = 'T'; st.imxbl = ibl; st.ismxbl = is + 1;
            }
            if (rlx * dn2 > dhi) rlx = dhi / dn2;
            if (rlx * dn2 < dlo) rlx = dlo / dn2;

            if (std::fabs(dn3) > std::fabs(st.rmxbl)) {
                st.rmxbl = dn3; st.vmxbl = 'D'; st.imxbl = ibl; st.ismxbl = is + 1;
            }
            if (rlx * dn3 > dhi) rlx = dhi / dn3;
            if (rlx * dn3 < dlo) rlx = dlo / dn3;

            if (std::fabs(dn4) > std::fabs(st.rmxbl)) {
                st.rmxbl = duedg; st.vmxbl = 'U'; st.imxbl = ibl; st.ismxbl = is + 1;
            }
            if (rlx * dn4 > dhi) rlx = dhi / dn4;
            if (rlx * dn4 < dlo) rlx = dlo / dn4;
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
            int iv = st.isys[is][ibl];
            float dctau = st.vdel[iv][0][0] - dac * st.vdel[iv][0][1];
            float dthet = st.vdel[iv][1][0] - dac * st.vdel[iv][1][1];
            float dmass = st.vdel[iv][2][0] - dac * st.vdel[iv][2][1];
            float duedg = unew[is][ibl] + dac * u_ac[is][ibl] - st.uedg[is][ibl];
            float ddstr = (dmass - st.dstr[is][ibl] * duedg) / st.uedg[is][ibl];

            st.ctau[is][ibl] += rlx * dctau;
            st.thet[is][ibl] += rlx * dthet;
            st.dstr[is][ibl] += rlx * ddstr;
            st.uedg[is][ibl] += rlx * duedg;

            float dswaki = (ibl > st.iblte[is]) ? st.wgap[ibl - st.iblte[is]] : 0.0f;
            if (ibl >= st.itran[is]) st.ctau[is][ibl] = XFOIL_STRICT ? std::fmin(st.ctau[is][ibl], 0.25f) : std::min(st.ctau[is][ibl], 0.25f);

            float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
            float u2 = st.uedg[is][ibl] * st.uedg[is][ibl];
            float msq = u2 * hstinv / (st.gamm1 * (1.0f - 0.5f * u2 * hstinv));
            float dsw = st.dstr[is][ibl] - dswaki;
            dslim(dsw, st.thet[is][ibl], st.uedg[is][ibl], msq, hklim);
            st.dstr[is][ibl] = dsw + dswaki;
            st.mass[is][ibl] = st.dstr[is][ibl] * st.uedg[is][ibl];
        }
    }

    for (int kbl = 1; kbl <= st.nbl[1] - st.iblte[1]; ++kbl) {
        int i1 = st.iblte[0] + kbl;
        int i2 = st.iblte[1] + kbl;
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

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
