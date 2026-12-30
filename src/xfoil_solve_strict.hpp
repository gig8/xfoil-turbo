#pragma once
// Strict mode's matrix on the CPU: the filling of VM, XFOIL's BLSOLV, and the sums over the influence matrix.
//
// The grouping of the pivots is that of xfoil-turbo's blsolv_avx512: 16 of them are applied to a row while the row
// stays in registers. Here no operation is fused and no term changes place, so every number is the one that XFOIL's
// own loops give. The wide registers do the same operations as the plain loop beside them.
#include "xfoil_blsolv.hpp"
#include "xfoil_wide.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

// VM, 3 rows a station. The columns from nsys to ld are zero.
inline void strict_fill(const SolverState& st, const float* um, int ld, float* vm) {
    const int n = st.nsys;
    const auto& y = st.sys;
    const float *le0 = um + y.r_le[0] * ld, *le1 = um + y.r_le[1] * ld;
    const float *te0 = um + y.r_te[0] * ld, *te1 = um + y.r_te[1] * ld;
    for (int r = 0; r < n; ++r) {
        const float* u2 = um + r * ld;
        const float* u1 = r ? u2 - ld : u2;
        float* out = vm + 3 * r * ld;
        const auto entry = [&](int jv) {
            const float ule[2] = {le0[jv], le1[jv]}, ute[2] = {te0[jv], te1[jv]};
            float v[3];
            strict_vm_entry(st, r, jv, ule, ute, u1[jv], u2[jv], v);
            for (int k = 0; k < 3; ++k) out[k * ld + jv] = v[k];
        };
        const auto& w = y.row[r];
        if (w.kind != 0) {
            for (int jv = 0; jv < n; ++jv) entry(jv);
        } else { // as strict_vm_entry, which has one more term in two of the columns
            for (int k = 0; k < 3; ++k) {
                float* __restrict q = out + k * ld;
                const float d1 = w.d1[k], a1 = w.u1[k], d2 = w.d2[k], a2 = w.u2[k], x = w.xi[k];
                const float d1_u = w.d1_u, d2_u = w.d2_u, x1 = w.xi_ule1, x2 = w.xi_ule2;
                for (int jv = 0; jv < n; ++jv)
                    q[jv] = d1 * (d1_u * u1[jv]) + a1 * u1[jv] + d2 * (d2_u * u2[jv]) + a2 * u2[jv] + x * (x1 * le0[jv] + x2 * le1[jv]);
            }
            if (r > 0) entry(r - 1);
            entry(r);
        }
        for (int k = 0; k < 3; ++k) for (int jv = n; jv < ld; ++jv) out[k * ld + jv] = 0.0f;
    }
}

#ifdef XFOIL_WIDE
template <int R> // R registers side by side
inline void wide_apply(float* q, const float* t, const float* P, int stride, const int* use, int n) {
    Wide v[R];
    for (int j = 0; j < R; ++j) v[j] = Wide::load(q + j * Wide::N);
    for (int i = 0; i < n; ++i) {
        const Wide m = Wide::all(t[i]);
        const float* p = P + use[i] * stride;
        for (int j = 0; j < R; ++j) v[j].take(m, Wide::load(p + j * Wide::N));
    }
    for (int j = 0; j < R; ++j) v[j].store(q + j * Wide::N);
}
#endif

// The multipliers of 16 pivots for eight rows at once: x[p][i] becomes pivot p's multiplier for row i, or 0 where it is
// not larger than the limit. Each is found after the ones before it have been taken off, in the row and in d0 and d1.
constexpr int STRICT_ROWS = 8;
inline void strict_multipliers(float x[16][STRICT_ROWS], float* d0, float* d1, const float* limit, const float* P, int stride,
                               const float D[16][2]) {
#ifdef XFOIL_WIDE
    for (int i = 0; i < STRICT_ROWS; i += Wide::N) {
        const Wide lim = Wide::load(limit + i);
        Wide v[16], e0 = Wide::load(d0 + i), e1 = Wide::load(d1 + i);
        for (int c = 0; c < 16; ++c) v[c] = Wide::load(x[c] + i);
        for (int p = 0; p < 16; ++p) {
            const Wide on = v[p].larger(lim), m = v[p].where(on);
            const float* row = P + p * stride;
            for (int c = p + 1; c < 16; ++c) v[c].take(m, Wide::all(row[c]), on);
            e0.take(m, Wide::all(D[p][0]), on);
            e1.take(m, Wide::all(D[p][1]), on);
            m.store(x[p] + i);
        }
        e0.store(d0 + i);
        e1.store(d1 + i);
    }
#else
    for (int i = 0; i < STRICT_ROWS; ++i) {
        for (int p = 0; p < 16; ++p) {
            const float m = x[p][i];
            if (!(std::fabs(m) > limit[i])) { x[p][i] = 0.0f; continue; }
            for (int c = p + 1; c < 16; ++c) x[c][i] = x[c][i] - m * P[p * stride + c];
            d0[i] = d0[i] - m * D[p][0];
            d1[i] = d1[i] - m * D[p][1];
        }
    }
#endif
}

// q -= t[i] * row use[i] of P, in turn. Columns c0 to ld.
inline void strict_apply(float* __restrict q, const float* t, const float* P, int stride, const int* use, int n, int c0, int ld) {
#ifdef XFOIL_WIDE
    int c = c0;
    for (; c + 8 * Wide::N <= ld; c += 8 * Wide::N) wide_apply<8>(q + c, t, P + c, stride, use, n);
    for (; c < ld; c += 16) wide_apply<16 / Wide::N>(q + c, t, P + c, stride, use, n); // ld is a whole number of 16s
#else
    for (int i = 0; i < n; ++i) {
        const float m = t[i];
        const float* pp = P + use[i] * stride;
        for (int c = c0; c < ld; ++c) q[c] = q[c] - m * pp[c];
    }
#endif
}

// BLSOLV. Stations count from 0. va, vb and vdel start at XFOIL's station 1.
inline void strict_blsolv(int n, int ld, int ivte1, int ivz, float va[][3][2], const float vb[][3][2], const float vz[3][2],
                          float* __restrict vm, float vdel[][3][2], float vaccel, float slen) {
    const float vacc[3] = {vaccel, vaccel * 2.0f / slen, vaccel * 2.0f / slen};
    constexpr int STRIDE = (IZX + 31) & ~15;
    alignas(64) float P[16 * STRIDE]; // row 3 of the last 16 pivot stations
    float D[16][2];                   // and its right-hand sides

    // Row 3 of a pivot times t, off one row, in the columns after the pivot. Small multipliers are left out.
    const auto lower = [&](int kv, int k, int iv, int p) {
        float* __restrict q = vm + (3 * kv + k) * ld;
        const float t = q[iv];
        if (!(std::fabs(t) > vacc[k])) return;
        const float* __restrict pp = P + p * STRIDE;
        for (int c = iv + 1; c < ld; ++c) q[c] = q[c] - t * pp[c];
        for (int l = 0; l < 2; ++l) vdel[kv][k][l] = vdel[kv][k][l] - t * D[p][l];
    };

    for (int first = 0; first < n; first += 16) {
        const int last = std::min(n, first + 16) - 1, near = std::min(last + 1, n - 1);
        const bool te_here = ivte1 >= first && ivte1 <= last;
        for (int iv = first; iv <= last; ++iv) {
            const int p = iv - first;
            float* __restrict r0 = vm + 3 * iv * ld;
            float* __restrict r1 = r0 + ld;
            float* __restrict r2 = r1 + ld;
            auto& a = va[iv];
            auto& d = vdel[iv];

            const float piv0 = 1.0f / a[0][0];
            a[0][1] = a[0][1] * piv0;
            const float a01 = a[0][1], f1 = a[1][0], f2 = a[2][0];
            a[1][1] = a[1][1] - f1 * a01;
            a[2][1] = a[2][1] - f2 * a01;
            const float piv1 = 1.0f / a[1][1], a21 = a[2][1];
            const auto top = [&](float& x0, float& x1, float& x2) {
                x0 = x0 * piv0;
                x1 = x1 - f1 * x0;
                x2 = x2 - f2 * x0;
                x1 = x1 * piv1;
                x2 = x2 - a21 * x1;
            };
            for (int c = iv; c < ld; ++c) top(r0[c], r1[c], r2[c]);
            for (int l = 0; l < 2; ++l) top(d[0][l], d[1][l], d[2][l]);

            const float piv2 = 1.0f / r2[iv], v0 = r0[iv], v1 = r1[iv];
            const auto rest = [&](float& x0, float& x1, float& x2) {
                x2 = x2 * piv2;
                x0 = x0 - v0 * x2;
                x1 = x1 - v1 * x2;
                x0 = x0 - a01 * x1;
            };
            for (int c = iv + 1; c < ld; ++c) rest(r0[c], r1[c], r2[c]);
            for (int l = 0; l < 2; ++l) rest(d[0][l], d[1][l], d[2][l]);
            std::memcpy(P + p * STRIDE + iv + 1, r2 + iv + 1, (ld - iv - 1) * sizeof(float));
            D[p][0] = d[2][0];
            D[p][1] = d[2][1];
            if (iv == n - 1) break;

            for (int k = 0; k < 3; ++k) { // VB, in the next station
                float* __restrict q = r2 + (k + 1) * ld;
                const float b0 = vb[iv + 1][k][0], b1 = vb[iv + 1][k][1], b2 = q[iv];
                for (int c = iv + 1; c < ld; ++c) q[c] = q[c] - (b0 * r0[c] + b1 * r1[c] + b2 * r2[c]);
                for (int l = 0; l < 2; ++l) vdel[iv + 1][k][l] = vdel[iv + 1][k][l] - (b0 * d[0][l] + b1 * d[1][l] + b2 * d[2][l]);
            }
            if (iv == ivte1) for (int k = 0; k < 3; ++k) { // VZ, from the upper trailing edge to the wake
                float* __restrict q = vm + (3 * ivz + k) * ld;
                const float z0 = vz[k][0], z1 = vz[k][1];
                for (int c = iv + 1; c < ld; ++c) q[c] = q[c] - (z0 * r0[c] + z1 * r1[c]);
                for (int l = 0; l < 2; ++l) vdel[ivz][k][l] = vdel[ivz][k][l] - (z0 * d[0][l] + z1 * d[1][l]);
            }
            for (int kv = iv + 2; kv <= near; ++kv) for (int k = 0; k < 3; ++k) lower(kv, k, iv, p);
            if (te_here && ivz > near && iv + 1 < n - 1) for (int k = 0; k < 3; ++k) lower(ivz, k, iv, p);
        }

        // All 16 pivots off every later row: first in their own columns, which gives the multipliers, then the rest.
        // Most rows use nearly all of the 16 or none of them. Rows do not meet, so eight at a time changes no number.
        int at[STRICT_ROWS], held = 0; // row numbers in VM
        const auto flush = [&] {
            if (!held) return;
            alignas(32) float x[16][STRICT_ROWS] = {}, d0[STRICT_ROWS] = {}, d1[STRICT_ROWS] = {}, limit[STRICT_ROWS] = {};
            for (int i = 0; i < held; ++i) {
                const float* q = vm + at[i] * ld + first;
                for (int c = 0; c < 16; ++c) x[c][i] = q[c];
                d0[i] = vdel[at[i] / 3][at[i] % 3][0];
                d1[i] = vdel[at[i] / 3][at[i] % 3][1];
                limit[i] = vacc[at[i] % 3];
            }
            strict_multipliers(x, d0, d1, limit, P + first, STRIDE, D);
            for (int i = 0; i < held; ++i) {
                vdel[at[i] / 3][at[i] % 3][0] = d0[i];
                vdel[at[i] / 3][at[i] % 3][1] = d1[i];
                float t[16];
                int use[16], used = 0;
                for (int p = 0; p < 16; ++p) { // a NaN counts
                    use[used] = p;
                    t[used] = x[p][i];
                    used += x[p][i] != 0.0f;
                }
                strict_apply(vm + at[i] * ld, t, P, STRIDE, use, used, first + 16, ld);
            }
            held = 0;
        };
        for (int kv = near + 1; kv < n; ++kv) {
            if (te_here && kv == ivz) continue;
            for (int k = 0; k < 3; ++k) {
                const float* q = vm + (3 * kv + k) * ld + first;
                int any = 0;
                for (int c = 0; c < 16; ++c) any |= std::fabs(q[c]) > vacc[k];
                at[held] = 3 * kv + k;
                held += any; // with none above the limit now, nothing is taken off and none can come above it
                if (held == STRICT_ROWS) flush();
            }
        }
        flush();
    }

    // Back substitution. XFOIL goes by columns. By rows each number meets the same terms in the same order.
    for (int kv = n - 2; kv >= 0; --kv) {
        const float *m0 = vm + 3 * kv * ld, *m1 = m0 + ld, *m2 = m1 + ld;
        auto& d = vdel[kv];
        float a0 = d[0][0], a1 = d[0][1], b0 = d[1][0], b1 = d[1][1], c0 = d[2][0], c1 = d[2][1];
        for (int iv = n - 1; iv > kv; --iv) {
            const float x0 = vdel[iv][2][0], x1 = vdel[iv][2][1];
            a0 = a0 - m0[iv] * x0; b0 = b0 - m1[iv] * x0; c0 = c0 - m2[iv] * x0;
            a1 = a1 - m0[iv] * x1; b1 = b1 - m1[iv] * x1; c1 = c1 - m2[iv] * x1;
        }
        d[0][0] = a0; d[0][1] = a1; d[1][0] = b0; d[1][1] = b1; d[2][0] = c0; d[2][1] = c1;
    }
}

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
