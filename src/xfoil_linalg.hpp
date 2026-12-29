#pragma once
#include "xfoil_types.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <vector>
#if XFOIL_STRICT && !defined(XFOIL_DEVICE)
#include "xfoil_wide.hpp"
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE__) && defined(__SSE3__)
#include <pmmintrin.h>
#endif

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

#ifdef __AVX2__
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_max_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_max_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}
#endif

// Fast 4x4 Gauss elimination with partial pivoting (1-based indices 1..4)
inline void gauss4(float z[5][6], float r[5]) {
    for (int np = 1; np <= 3; ++np) {
        int np1 = np + 1;
        int nx = np;
        float amax = std::fabs(z[np][np]);
        for (int n = np1; n <= 4; ++n) {
            float v = std::fabs(z[n][np]);
            // MIT's arithmetic IF also takes the row when the comparison is not a number.
            if (XFOIL_STRICT ? !(v - amax <= 0.0f) : v > amax) { amax = v; nx = n; }
        }
        float pivot = 1.0f / z[nx][np];
        z[nx][np] = z[np][np];
        for (int l = np1; l <= 4; ++l) {
            float tmp = z[nx][l] * pivot;
            z[nx][l] = z[np][l];
            z[np][l] = tmp;
        }
        {
            float tmp = r[nx] * pivot;
            r[nx] = r[np];
            r[np] = tmp;
        }
        for (int k = np1; k <= 4; ++k) {
            float ztmp = z[k][np];
            for (int l = np1; l <= 4; ++l) {
                z[k][l] -= ztmp * z[np][l];
            }
            r[k] -= ztmp * r[np];
        }
    }
    r[4] /= z[4][4];
    for (int np = 3; np >= 1; --np) {
        float sum = r[np];
        for (int k = np + 1; k <= 4; ++k) {
            sum -= z[np][k] * r[k];
        }
        r[np] = sum;
    }
}

#ifndef XFOIL_DEVICE
// AVX-512 / scalar row-major rank-1 update: y[0..len-1] -= alpha * x[0..len-1]
#if XFOIL_STRICT
// XFOIL's LUDCMP: LU factors with each row weighed by its largest entry when picking the pivot.
// a is n x n by rows, 0-based. The sums run in the order of the Fortran.
inline void ludcmp(float* a, int n, int ld, int* indx) {
    std::vector<float> vv(n), col(n);
    const auto at = [&](int i, int j) -> float& { return a[static_cast<size_t>(i) * ld + j]; };
    for (int i = 0; i < n; ++i) {
        float aamax = 0.0f;
        for (int j = 0; j < n; ++j) aamax = std::fmax(std::fabs(at(i, j)), aamax);
        vv[i] = 1.0f / aamax;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) col[i] = at(i, j); // the column being worked on
        for (int i = 0; i < j; ++i) {
            float sum = col[i];
            for (int k = 0; k < i; ++k) sum = sum - at(i, k) * col[k];
            col[i] = sum;
        }
        float aamax = 0.0f;
        int imax = j;
        for (int i = j; i < n; ++i) {
            float sum = col[i];
            for (int k = 0; k < j; ++k) sum = sum - at(i, k) * col[k];
            col[i] = sum;
            const float dum = vv[i] * std::fabs(sum);
            if (dum >= aamax) { imax = i; aamax = dum; }
        }
        for (int i = 0; i < n; ++i) at(i, j) = col[i];
        if (j != imax) {
            for (int k = 0; k < n; ++k) std::swap(at(imax, k), at(j, k));
            vv[imax] = vv[j];
        }
        indx[j] = imax;
        if (j != n - 1) {
            const float dum = 1.0f / at(j, j);
            for (int i = j + 1; i < n; ++i) at(i, j) = at(i, j) * dum;
        }
    }
}

// XFOIL's BAKSUB for each of the nrhs columns of b (n rows, stored by rows).
inline void baksub(const float* a, int n, int ld, const int* indx, float* b, int nrhs, int ldb) {
    int c = 0;
#ifdef XFOIL_WIDE
    // Right-hand sides do not meet, so 16 are solved together. XFOIL passes over the zeros a column starts with.
    // Taking off a multiple of zero gives the same number.
    constexpr int R = 16 / Wide::N;
    std::vector<float> xs(static_cast<size_t>(n) * 16);
    const auto take_all = [&](Wide* sum, const float* row, int from, int to) {
        for (int j = from; j < to; ++j) {
            const Wide m = Wide::all(row[j]);
            for (int k = 0; k < R; ++k) sum[k].take(m, Wide::load(&xs[static_cast<size_t>(j) * 16 + k * Wide::N]));
        }
    };
    for (; c + 16 <= nrhs; c += 16) {
        for (int i = 0; i < n; ++i) std::memcpy(&xs[static_cast<size_t>(i) * 16], b + static_cast<size_t>(i) * ldb + c, 16 * sizeof(float));
        for (int i = 0; i < n; ++i) {
            float *at = &xs[static_cast<size_t>(i) * 16], *from = &xs[static_cast<size_t>(indx[i]) * 16];
            Wide sum[R];
            for (int k = 0; k < R; ++k) sum[k] = Wide::load(from + k * Wide::N);
            std::memmove(from, at, 16 * sizeof(float));
            take_all(sum, a + static_cast<size_t>(i) * ld, 0, i);
            for (int k = 0; k < R; ++k) sum[k].store(at + k * Wide::N);
        }
        for (int i = n - 1; i >= 0; --i) {
            const float* row = a + static_cast<size_t>(i) * ld;
            float* at = &xs[static_cast<size_t>(i) * 16];
            Wide sum[R];
            for (int k = 0; k < R; ++k) sum[k] = Wide::load(at + k * Wide::N);
            take_all(sum, row, i + 1, n);
            for (int k = 0; k < R; ++k) sum[k].over(row[i]).store(at + k * Wide::N);
        }
        for (int i = 0; i < n; ++i) std::memcpy(b + static_cast<size_t>(i) * ldb + c, &xs[static_cast<size_t>(i) * 16], 16 * sizeof(float));
    }
#endif
    std::vector<float> x(n);
    for (; c < nrhs; ++c) {
        for (int i = 0; i < n; ++i) x[i] = b[static_cast<size_t>(i) * ldb + c];
        int ii = -1;
        for (int i = 0; i < n; ++i) {
            const float* row = a + static_cast<size_t>(i) * ld;
            const int ll = indx[i];
            float sum = x[ll];
            x[ll] = x[i];
            if (ii >= 0) {
                for (int j = ii; j < i; ++j) sum = sum - row[j] * x[j];
            } else if (sum != 0.0f) {
                ii = i;
            }
            x[i] = sum;
        }
        for (int i = n - 1; i >= 0; --i) {
            const float* row = a + static_cast<size_t>(i) * ld;
            float sum = x[i];
            for (int j = i + 1; j < n; ++j) sum = sum - row[j] * x[j];
            x[i] = sum / row[i];
        }
        for (int i = 0; i < n; ++i) b[static_cast<size_t>(i) * ldb + c] = x[i];
    }
}
#endif

inline void axpy_neg(float* __restrict y, const float* __restrict x, float alpha, int len) {
    int j = 0;
#ifdef __AVX512F__
    __m512 va = _mm512_set1_ps(alpha);
    for (; j + 16 <= len; j += 16) {
        __m512 vy = _mm512_loadu_ps(y + j);
        __m512 vx = _mm512_loadu_ps(x + j);
        _mm512_storeu_ps(y + j, _mm512_fnmadd_ps(va, vx, vy));
    }
#elif defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    for (; j + 8 <= len; j += 8) {
        __m256 vy = _mm256_loadu_ps(y + j);
        __m256 vx = _mm256_loadu_ps(x + j);
        _mm256_storeu_ps(y + j, _mm256_fnmadd_ps(va, vx, vy));
    }
#endif
    for (; j < len; ++j) {
        y[j] -= alpha * x[j];
    }
}

// Blocked right-looking LU factorization with partial pivoting (0-based row-major n x ld)
// A = P^T * L * U (L has unit diagonal stored below diag, U stored on/above diag)
inline bool lu_factor_blocked(float* __restrict A, int n, int ld, int* __restrict piv) {
    constexpr int NB = 16;

    for (int jb = 0; jb < n; jb += NB) {
        int b = std::min(NB, n - jb);
        int jend = jb + b;

        // 1. Panel factorization: columns [jb, jend)
        for (int j = jb; j < jend; ++j) {
            // Find pivot in column j, rows [j, n)
            int p = j;
            float maxv = std::fabs(A[j * ld + j]);
            for (int i = j + 1; i < n; ++i) {
                float v = std::fabs(A[i * ld + j]);
                if (v > maxv) { maxv = v; p = i; }
            }
            piv[j] = p;
            if (maxv == 0.0f) return false;

            // Swap entire rows j and p across all n columns
            if (p != j) {
                float* rj = A + j * ld;
                float* rp = A + p * ld;
                int c = 0;
#ifdef __AVX512F__
                for (; c + 16 <= n; c += 16) {
                    __m512 v1 = _mm512_loadu_ps(rj + c);
                    __m512 v2 = _mm512_loadu_ps(rp + c);
                    _mm512_storeu_ps(rj + c, v2);
                    _mm512_storeu_ps(rp + c, v1);
                }
#elif defined(__AVX2__)
                for (; c + 8 <= n; c += 8) {
                    __m256 v1 = _mm256_loadu_ps(rj + c);
                    __m256 v2 = _mm256_loadu_ps(rp + c);
                    _mm256_storeu_ps(rj + c, v2);
                    _mm256_storeu_ps(rp + c, v1);
                }
#endif
                for (; c < n; ++c) std::swap(rj[c], rp[c]);
            }

            float inv_diag = 1.0f / A[j * ld + j];
            const float* rj = A + j * ld;
            int rem_panel = jend - (j + 1);
            for (int i = j + 1; i < n; ++i) {
                float* ri = A + i * ld;
                float mult = ri[j] * inv_diag;
                ri[j] = mult;
                for (int k = j + 1; k < jend; ++k) {
                    ri[k] -= mult * rj[k];
                }
            }
            (void)rem_panel;
        }

        if (jend >= n) break;

        // 2. Compute U12: solve L11 * U12 = A12 (rows [jb, jend), cols [jend, n))
        int rem_cols = n - jend;
        for (int i = jb + 1; i < jend; ++i) {
            float* ri = A + i * ld;
            for (int k = jb; k < i; ++k) {
                float lik = ri[k];
                if (lik != 0.0f) {
                    axpy_neg(ri + jend, A + k * ld + jend, lik, rem_cols);
                }
            }
        }

        // 3. Trailing matrix update: A22 -= L21 * U12 (rows [jend, n), cols [jend, n))
        // 4-row register-blocked AVX-512 micro-kernel!
        int i = jend;
#ifdef __AVX512F__
        for (; i + 4 <= n; i += 4) {
            float* r0 = A + (i + 0) * ld;
            float* r1 = A + (i + 1) * ld;
            float* r2 = A + (i + 2) * ld;
            float* r3 = A + (i + 3) * ld;

            int c = jend;
            for (; c + 16 <= n; c += 16) {
                __m512 c0 = _mm512_loadu_ps(r0 + c);
                __m512 c1 = _mm512_loadu_ps(r1 + c);
                __m512 c2 = _mm512_loadu_ps(r2 + c);
                __m512 c3 = _mm512_loadu_ps(r3 + c);
                for (int k = jb; k < jend; ++k) {
                    __m512 uk = _mm512_loadu_ps(A + k * ld + c);
                    c0 = _mm512_fnmadd_ps(_mm512_set1_ps(r0[k]), uk, c0);
                    c1 = _mm512_fnmadd_ps(_mm512_set1_ps(r1[k]), uk, c1);
                    c2 = _mm512_fnmadd_ps(_mm512_set1_ps(r2[k]), uk, c2);
                    c3 = _mm512_fnmadd_ps(_mm512_set1_ps(r3[k]), uk, c3);
                }
                _mm512_storeu_ps(r0 + c, c0);
                _mm512_storeu_ps(r1 + c, c1);
                _mm512_storeu_ps(r2 + c, c2);
                _mm512_storeu_ps(r3 + c, c3);
            }
            if (c < n) {
                __mmask16 mask = static_cast<__mmask16>((1u << (n - c)) - 1u);
                __m512 c0 = _mm512_maskz_loadu_ps(mask, r0 + c);
                __m512 c1 = _mm512_maskz_loadu_ps(mask, r1 + c);
                __m512 c2 = _mm512_maskz_loadu_ps(mask, r2 + c);
                __m512 c3 = _mm512_maskz_loadu_ps(mask, r3 + c);
                for (int k = jb; k < jend; ++k) {
                    __m512 uk = _mm512_maskz_loadu_ps(mask, A + k * ld + c);
                    c0 = _mm512_fnmadd_ps(_mm512_set1_ps(r0[k]), uk, c0);
                    c1 = _mm512_fnmadd_ps(_mm512_set1_ps(r1[k]), uk, c1);
                    c2 = _mm512_fnmadd_ps(_mm512_set1_ps(r2[k]), uk, c2);
                    c3 = _mm512_fnmadd_ps(_mm512_set1_ps(r3[k]), uk, c3);
                }
                _mm512_mask_storeu_ps(r0 + c, mask, c0);
                _mm512_mask_storeu_ps(r1 + c, mask, c1);
                _mm512_mask_storeu_ps(r2 + c, mask, c2);
                _mm512_mask_storeu_ps(r3 + c, mask, c3);
            }
        }
#elif defined(__AVX2__)
        for (; i + 4 <= n; i += 4) {
            float* r0 = A + (i + 0) * ld;
            float* r1 = A + (i + 1) * ld;
            float* r2 = A + (i + 2) * ld;
            float* r3 = A + (i + 3) * ld;

            int c = jend;
            for (; c + 16 <= n; c += 16) {
                __m256 c00 = _mm256_loadu_ps(r0 + c), c01 = _mm256_loadu_ps(r0 + c + 8);
                __m256 c10 = _mm256_loadu_ps(r1 + c), c11 = _mm256_loadu_ps(r1 + c + 8);
                __m256 c20 = _mm256_loadu_ps(r2 + c), c21 = _mm256_loadu_ps(r2 + c + 8);
                __m256 c30 = _mm256_loadu_ps(r3 + c), c31 = _mm256_loadu_ps(r3 + c + 8);
                for (int k = jb; k < jend; ++k) {
                    const float* ukp = A + k * ld + c;
                    __m256 u0 = _mm256_loadu_ps(ukp);
                    __m256 u1 = _mm256_loadu_ps(ukp + 8);
                    __m256 a0 = _mm256_set1_ps(r0[k]); c00 = _mm256_fnmadd_ps(a0, u0, c00); c01 = _mm256_fnmadd_ps(a0, u1, c01);
                    __m256 a1 = _mm256_set1_ps(r1[k]); c10 = _mm256_fnmadd_ps(a1, u0, c10); c11 = _mm256_fnmadd_ps(a1, u1, c11);
                    __m256 a2 = _mm256_set1_ps(r2[k]); c20 = _mm256_fnmadd_ps(a2, u0, c20); c21 = _mm256_fnmadd_ps(a2, u1, c21);
                    __m256 a3 = _mm256_set1_ps(r3[k]); c30 = _mm256_fnmadd_ps(a3, u0, c30); c31 = _mm256_fnmadd_ps(a3, u1, c31);
                }
                _mm256_storeu_ps(r0 + c, c00); _mm256_storeu_ps(r0 + c + 8, c01);
                _mm256_storeu_ps(r1 + c, c10); _mm256_storeu_ps(r1 + c + 8, c11);
                _mm256_storeu_ps(r2 + c, c20); _mm256_storeu_ps(r2 + c + 8, c21);
                _mm256_storeu_ps(r3 + c, c30); _mm256_storeu_ps(r3 + c + 8, c31);
            }
            for (; c + 8 <= n; c += 8) {
                __m256 c0 = _mm256_loadu_ps(r0 + c);
                __m256 c1 = _mm256_loadu_ps(r1 + c);
                __m256 c2 = _mm256_loadu_ps(r2 + c);
                __m256 c3 = _mm256_loadu_ps(r3 + c);
                for (int k = jb; k < jend; ++k) {
                    __m256 uk = _mm256_loadu_ps(A + k * ld + c);
                    c0 = _mm256_fnmadd_ps(_mm256_set1_ps(r0[k]), uk, c0);
                    c1 = _mm256_fnmadd_ps(_mm256_set1_ps(r1[k]), uk, c1);
                    c2 = _mm256_fnmadd_ps(_mm256_set1_ps(r2[k]), uk, c2);
                    c3 = _mm256_fnmadd_ps(_mm256_set1_ps(r3[k]), uk, c3);
                }
                _mm256_storeu_ps(r0 + c, c0);
                _mm256_storeu_ps(r1 + c, c1);
                _mm256_storeu_ps(r2 + c, c2);
                _mm256_storeu_ps(r3 + c, c3);
            }
            for (; c < n; ++c) {
                float s0 = r0[c], s1 = r1[c], s2 = r2[c], s3 = r3[c];
                for (int k = jb; k < jend; ++k) {
                    float uk = A[k * ld + c];
                    s0 -= r0[k] * uk; s1 -= r1[k] * uk; s2 -= r2[k] * uk; s3 -= r3[k] * uk;
                }
                r0[c] = s0; r1[c] = s1; r2[c] = s2; r3[c] = s3;
            }
        }
#endif
        for (; i < n; ++i) {
            float* ri = A + i * ld;
            for (int k = jb; k < jend; ++k) {
                float lik = ri[k];
                if (lik != 0.0f) {
                    axpy_neg(ri + jend, A + k * ld + jend, lik, rem_cols);
                }
            }
        }
    }
    return true;
}

// Solve LU * x = P * b for 2 right-hand sides simultaneously (0-based)
inline void lu_solve_2rhs(const float* __restrict LU, int n, int ld, const int* __restrict piv,
                          float* __restrict b0, float* __restrict b1) {
    // Apply row pivots
    for (int i = 0; i < n; ++i) {
        int p = piv[i];
        if (p != i) {
            std::swap(b0[i], b0[p]);
            std::swap(b1[i], b1[p]);
        }
    }
    // Forward substitution: L * y = P * b (unit diagonal)
    for (int i = 1; i < n; ++i) {
        const float* ri = LU + i * ld;
        float s0 = 0.0f, s1 = 0.0f;
        int j = 0;
#ifdef __AVX512F__
        __m512 v0 = _mm512_setzero_ps();
        __m512 v1 = _mm512_setzero_ps();
        for (; j + 16 <= i; j += 16) {
            __m512 vr = _mm512_loadu_ps(ri + j);
            v0 = _mm512_fmadd_ps(vr, _mm512_loadu_ps(b0 + j), v0);
            v1 = _mm512_fmadd_ps(vr, _mm512_loadu_ps(b1 + j), v1);
        }
        s0 = _mm512_reduce_add_ps(v0);
        s1 = _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        for (; j + 8 <= i; j += 8) {
            __m256 vr = _mm256_loadu_ps(ri + j);
            v0 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(b0 + j), v0);
            v1 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(b1 + j), v1);
        }
        s0 = hsum256_ps(v0);
        s1 = hsum256_ps(v1);
#endif
        for (; j < i; ++j) {
            s0 += ri[j] * b0[j];
            s1 += ri[j] * b1[j];
        }
        b0[i] -= s0;
        b1[i] -= s1;
    }
    // Backward substitution: U * x = y
    for (int i = n - 1; i >= 0; --i) {
        const float* ri = LU + i * ld;
        float s0 = 0.0f, s1 = 0.0f;
        int j = i + 1;
#ifdef __AVX512F__
        __m512 v0 = _mm512_setzero_ps();
        __m512 v1 = _mm512_setzero_ps();
        for (; j + 16 <= n; j += 16) {
            __m512 vr = _mm512_loadu_ps(ri + j);
            v0 = _mm512_fmadd_ps(vr, _mm512_loadu_ps(b0 + j), v0);
            v1 = _mm512_fmadd_ps(vr, _mm512_loadu_ps(b1 + j), v1);
        }
        s0 = _mm512_reduce_add_ps(v0);
        s1 = _mm512_reduce_add_ps(v1);
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        for (; j + 8 <= n; j += 8) {
            __m256 vr = _mm256_loadu_ps(ri + j);
            v0 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(b0 + j), v0);
            v1 = _mm256_fmadd_ps(vr, _mm256_loadu_ps(b1 + j), v1);
        }
        s0 = hsum256_ps(v0);
        s1 = hsum256_ps(v1);
#endif
        for (; j < n; ++j) {
            s0 += ri[j] * b0[j];
            s1 += ri[j] * b1[j];
        }
        float inv_d = 1.0f / ri[i];
        b0[i] = (b0[i] - s0) * inv_d;
        b1[i] = (b1[i] - s1) * inv_d;
    }
}

// Solve LU * X = P * B for multiple RHS columns stored row-major B[n x ldb] (nrhs columns)
inline void lu_solve_multi(const float* __restrict LU, int n, int ld, const int* __restrict piv,
                           float* __restrict B, int nrhs, int ldb) {
    // Apply row pivots
    for (int i = 0; i < n; ++i) {
        int p = piv[i];
        if (p != i) {
            float* ri = B + i * ldb;
            float* rp = B + p * ldb;
            for (int c = 0; c < nrhs; ++c) std::swap(ri[c], rp[c]);
        }
    }
    // Forward substitution: L * Y = P * B
    for (int i = 1; i < n; ++i) {
        const float* li = LU + i * ld;
        float* bi = B + i * ldb;
        for (int k = 0; k < i; ++k) {
            float lik = li[k];
            if (lik != 0.0f) {
                axpy_neg(bi, B + k * ldb, lik, nrhs);
            }
        }
    }
    // Backward substitution: U * X = Y
    for (int i = n - 1; i >= 0; --i) {
        const float* ui = LU + i * ld;
        float* bi = B + i * ldb;
        for (int k = i + 1; k < n; ++k) {
            float uik = ui[k];
            if (uik != 0.0f) {
                axpy_neg(bi, B + k * ldb, uik, nrhs);
            }
        }
        float inv_d = 1.0f / ui[i];
        int c = 0;
#ifdef __AVX512F__
        __m512 vd = _mm512_set1_ps(inv_d);
        for (; c + 16 <= nrhs; c += 16) {
            _mm512_storeu_ps(bi + c, _mm512_mul_ps(_mm512_loadu_ps(bi + c), vd));
        }
#elif defined(__AVX2__)
        __m256 vd = _mm256_set1_ps(inv_d);
        for (; c + 8 <= nrhs; c += 8) {
            _mm256_storeu_ps(bi + c, _mm256_mul_ps(_mm256_loadu_ps(bi + c), vd));
        }
#endif
        for (; c < nrhs; ++c) bi[c] *= inv_d;
    }
}

// Row-major C[M x ldc] += A[M x lda] * B[K x ldb]
inline void gemm_add(int M, int N, int K,
                     const float* __restrict A, int lda,
                     const float* __restrict B, int ldb,
                     float* __restrict C, int ldc) {
    for (int i = 0; i < M; ++i) {
        const float* ai = A + i * lda;
        float* ci = C + i * ldc;
        for (int k = 0; k < K; ++k) {
            float aik = ai[k];
            if (aik == 0.0f) continue;
            const float* bk = B + k * ldb;
            int j = 0;
#ifdef __AVX512F__
            __m512 va = _mm512_set1_ps(aik);
            for (; j + 16 <= N; j += 16) {
                __m512 vc = _mm512_loadu_ps(ci + j);
                __m512 vb = _mm512_loadu_ps(bk + j);
                _mm512_storeu_ps(ci + j, _mm512_fmadd_ps(va, vb, vc));
            }
#elif defined(__AVX2__)
            __m256 va = _mm256_set1_ps(aik);
            for (; j + 8 <= N; j += 8) {
                __m256 vc = _mm256_loadu_ps(ci + j);
                __m256 vb = _mm256_loadu_ps(bk + j);
                _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(va, vb, vc));
            }
#endif
            for (; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
}
#endif // XFOIL_DEVICE

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
