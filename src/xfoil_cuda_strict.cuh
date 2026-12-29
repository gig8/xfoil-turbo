// Strict mode on the GPU. The solver is the CPU's own source: this file includes the same headers.
// Only BLSOLV and the filling of its matrix are written again here, for 256 threads a system.
//
// Every operation is IEEE single precision (double inside the math functions), in the CPU's order, so the results
// have the same bits. Compile without fused operations, with full division and square root, and keep small numbers:
//   -fmad=false -prec-div=true -prec-sqrt=true -ftz=false, and -default-device for the shared headers
#include "xfoil_cuda_std.hpp"

#define XFOIL_STRICT_COPY
#define XFOIL_DEVICE
#define XFOIL_COMPUTE_NS isa_gpu_strict
#include "xfoil_types.hpp"

// The large functions stay calls. Copied into every place that uses them, they take many minutes to compile.
namespace xfoil {
namespace xm {
__device__ __host__ __noinline__ float log(float x);
__device__ __host__ __noinline__ float exp(float x);
__device__ __host__ __noinline__ float pow(float x, float y);
__device__ __host__ __noinline__ float tanh(float x);
__device__ __host__ __noinline__ float log10(float x);
__device__ __host__ __noinline__ float sin(float x);
__device__ __host__ __noinline__ float cos(float x);
__device__ __host__ __noinline__ float atan2(float y, float x);
} // namespace xm
namespace XFOIL_COMPUTE_NS {
__device__ __noinline__ void axset(float hk1, float t1, float rt1, float a1, float hk2, float t2, float rt2, float a2,
                                   float acrit, int idamp, bool strict, float& ax, float& ax_hk1, float& ax_t1, float& ax_rt1,
                                   float& ax_a1, float& ax_hk2, float& ax_t2, float& ax_rt2, float& ax_a2);
__device__ __noinline__ void blkin(BLContext& b);
__device__ __noinline__ void blvar(BLContext& b, int ityp);
__device__ __noinline__ void blmid(BLContext& b, int ityp);
__device__ __noinline__ void bldif(BLContext& b, int ityp);
__device__ __noinline__ void trdif(BLContext& b);
__device__ __noinline__ void trchek2(BLContext& b);
__device__ __noinline__ void tesys(BLContext& b, float cte, float tte, float dte);
__device__ __noinline__ void xifset(SolverState& st, int is);
__device__ __noinline__ void strict_interval(BLContext& b);
__device__ __noinline__ void mrcl(SolverState& st, float cls, float& m_cls, float& r_cls);
__device__ __noinline__ void comset(SolverState& st);
__device__ __noinline__ void clcalc(SolverState& st);
__device__ __noinline__ void cdcalc(SolverState& st);
__device__ __noinline__ void xicalc(SolverState& st);
__device__ __noinline__ void iblpan(SolverState& st);
__device__ __noinline__ void uicalc(SolverState& st);
__device__ __noinline__ void hst(float hk, float rt, float msq, float& hs, float& hs_hk, float& hs_rt, float& hs_msq);
__device__ __noinline__ void cft(float hk, float rt, float msq, float cffac, float& cf, float& cf_hk, float& cf_rt, float& cf_msq);
__device__ __noinline__ void dampl_envelope(float hk, float th, float rt, bool extra, float& ax, float& ax_hk, float& ax_th, float& ax_rt);
__device__ __noinline__ void gauss4(float z[5][6], float r[5]);
__device__ __noinline__ float seval(float ss, const float* x, const float* xs, const float* s, int n);
__device__ __noinline__ void dslim(float& dstr, float thet, float uedg, float msq, float hklim);
__device__ __noinline__ void splind(const float* x, float* xs, const float* s, int n, float xs1, float xs2);
__device__ __noinline__ void sinvrt(float& si, float xi, const float* x, const float* xs, const float* s, int n);
__device__ __noinline__ void cpcalc(int n, const float* q, float qinf, float minf, float* cp);
__device__ __noinline__ void qiset(SolverState& st);
__device__ __noinline__ void stfind(SolverState& st);
__device__ __noinline__ void specal(SolverState& st);
__device__ __noinline__ unsigned long long strict_fingerprint(const SolverState& st);
} // namespace XFOIL_COMPUTE_NS
} // namespace xfoil
#include "xfoil_solver.hpp"
#include "xfoil_cuda_strict_abi.hpp"

using namespace xfoil;
using namespace xfoil::isa_gpu_strict;
using namespace xfoil::cuda_strict;

__device__ __forceinline__ SolverState& state(const Batch& b, int slot) {
    return *reinterpret_cast<SolverState*>(b.states + slot * b.state_bytes);
}

__device__ __forceinline__ bool ready(const Slot& s) { return s.active && !s.marching; }

__device__ void end_point(const Batch& b, Slot& s, SolverState& st) {
    const Job& job = b.jobs[s.job];
    const PolarPoint pt = make_point(st, s.iter);
    b.points[job.first + s.k] = pt;
    StrictSweep sweep(job.cfg, job.count > 1);
    sweep.failed = s.failed;
    sweep.add(pt);
    s.failed = sweep.failed;
    ++s.k;
}

// All zero. init_solver_state and the first iteration set everything that starts as something else. (Written as a
// constructor call, this becomes a hundred thousand store instructions.)
__device__ void clear(SolverState& st) {
    static_assert(sizeof(SolverState) % 4 == 0, "whole words");
    int* const w = reinterpret_cast<int*>(&st);
    for (size_t i = 0; i < sizeof(SolverState) / 4; ++i) w[i] = 0;
    st.bl_at = &st.bl_kept;
}

// Go to the next point that has something to iterate on, in this sweep or in the next one waiting.
__device__ void next_point(const Batch& b, Slot& s, SolverState& st) {
    for (;;) {
        if (s.job < 0 || s.k >= b.jobs[s.job].count) {
            s.job = atomicAdd(b.next_job, 1);
            if (s.job >= b.n_jobs) { s.active = false; atomicSub(b.n_active, 1); return; }
            s.k = s.failed = 0;
            clear(st);
            init_solver_state(st, b.airfoils[b.jobs[s.job].airfoil], b.jobs[s.job].cfg);
        }
        const Job& job = b.jobs[s.job];
        StrictSweep sweep(job.cfg, job.count > 1);
        sweep.failed = s.failed;
        const int at = job.first + s.k;
        if (sweep.stopped()) {
            b.points[at] = StrictSweep::not_run(b.alphas[at]);
            ++s.k;
            continue;
        }
        s.iter = 0;
        s.itmax = sweep.itmax(job.cfg.itmax);
        s.stop = s.marching = false;
        begin_alpha(st, b.alphas[at]);
        const bool new_wake = !st.lwake;
        if (new_wake) attach_wake_cache(st, b.wakes[b.wake_of[at]]);
        if (strict_start(st, new_wake)) {
            if (s.itmax > 0) return;
            strict_end(st);
        }
        end_point(b, s, st);
    }
}

// U_M at row r, column jv, straight from the influence matrix (ensure_dij_sys on the CPU).
struct Influence {
    const float* dij;
    int ld;
    const short* pan;
    const float* vti;
    __device__ __forceinline__ float operator()(int r, int jv) const {
        return -vti[r] * vti[jv] * dij[pan[r] * ld + pan[jv]];
    }
};

__device__ __forceinline__ void rows_of(const SolverState& st, int r, short* pan, float* vti) {
    int is, ibl;
    strict_station(st, r, is, ibl);
    pan[r] = static_cast<short>(st.ipan[is][ibl] - 1);
    vti[r] = st.vti[is][ibl];
}

// FNV over the numbers that the next stage reads. Every NaN counts the same, and so do both zeros.
__device__ void fingerprint(const Batch& b, const Slot& s, const SolverState& st, int stage) {
    if (!b.trace) return;
    const int at = b.jobs[s.job].first + s.k;
    if (s.iter >= b.trace_cap) return;
    b.trace[(static_cast<long long>(at) * b.trace_cap + s.iter) * 4 + stage] = strict_fingerprint(st);
}

extern "C" __global__ void k_info(int* out) {
    out[0] = sizeof(SolverState);
    out[1] = sizeof(Airfoil);
    out[2] = sizeof(Wake);
    out[3] = sizeof(Job);
    out[4] = sizeof(PolarPoint);
    out[5] = sizeof(Batch);
}

// The math functions alone, for the tests: f = 0 log, 1 exp, 2 sin, 3 cos, 4 tanh, 5 log10, 6 pow, 7 atan2
extern "C" __global__ void k_math(const float* x, const float* y, float* out, int n, int f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f == 0 ? xm::log(x[i]) : f == 1 ? xm::exp(x[i]) : f == 2 ? xm::sin(x[i]) : f == 3 ? xm::cos(x[i])
           : f == 4 ? xm::tanh(x[i]) : f == 5 ? xm::log10(x[i]) : f == 6 ? xm::pow(x[i], y[i]) : xm::atan2(x[i], y[i]);
}

// Which sweep this thread runs, or -1. Sweeps go different ways, and those in one warp wait for each other.
__device__ __forceinline__ int sweep_index() {
    const int lane = threadIdx.x % 32;
    if (lane >= LANES) return -1;
    return (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * LANES + lane;
}

// The station being solved is on the thread's stack while a stage runs, where 32 threads' copies lie side by side.
#define STATION_ON_STACK(st) \
    BLContext here_ = (st).bl_kept; \
    (st).bl_at = &here_
#define STATION_BACK(st) (st).bl_kept = here_, (st).bl_at = &(st).bl_kept

extern "C" __global__ void k_start(Batch b, const int* list, int n) {
    const int i = sweep_index();
    if (i < 0 || i >= n) return;
    Slot& s = b.slots[list[i]];
    s.job = -1;
    s.active = true;
    next_point(b, s, state(b, list[i]));
}

// MRCHUE and MRCHDU
extern "C" __global__ void k_begin(Batch b, const int* list, int n) {
    const int i = sweep_index();
    if (i < 0 || i >= n) return;
    Slot& s = b.slots[list[i]];
    if (!s.active) return;
    SolverState& st = state(b, list[i]);
    STATION_ON_STACK(st);
    if (!s.marching) strict_begin(st);
    s.marching = strict_march(st, TURNS);
    STATION_BACK(st);
    if (!s.marching) fingerprint(b, s, st, 0);
}

// UESET, a thread for each station
extern "C" __global__ void k_ue(Batch b, const int* list) {
    const int slot = list[blockIdx.x];
    SolverState& st = state(b, slot);
    if (!ready(b.slots[slot]) || !strict_has_system(st)) return;
    __shared__ short pan[MAX_ROWS];
    __shared__ float vti[MAX_ROWS], mass[MAX_ROWS];
    const int r = threadIdx.x, nsys = st.nsys;
    if (r < nsys) {
        rows_of(st, r, pan, vti);
        int is, ibl;
        strict_station(st, r, is, ibl);
        mass[r] = st.mass[is][ibl];
    }
    __syncthreads();
    if (r < nsys) strict_ue_row(st, r, Influence{st.dij_ptr, st.ld_dij, pan, vti}, mass);
}

// SETBL's loop over stations
extern "C" __global__ void k_stations(Batch b, const int* list, int n) {
    const int i = sweep_index();
    if (i < 0 || i >= n) return;
    Slot& s = b.slots[list[i]];
    if (!ready(s)) return;
    SolverState& st = state(b, list[i]);
    if (!strict_has_system(st)) return;
    STATION_ON_STACK(st);
    strict_stations(st);
    STATION_BACK(st);
    fingerprint(b, s, st, 1);
}

// VM, BLSOLV and the sums of UPDATE. The two right-hand sides are carried as two more columns of VM: XFOIL
// does the same operations on them. Thread c owns columns c and c + 256, then row c in the back substitution.
extern "C" __global__ void k_solve(Batch b, const int* list) {
    const int slot = list[blockIdx.x];
    SolverState& st = state(b, slot);
    if (!ready(b.slots[slot]) || !strict_has_system(st)) return;
    constexpr int T = MAX_ROWS;
    const int n = st.nsys, nc = n + 2, ld = b.ld, tid = threadIdx.x;
    float* const A = b.vm + slot * b.vm_floats;
    const float* const va = &st.va[1][0][0];
    const float* const vb = &st.vb[1][0][0];
    const int ivte1 = st.isys[0][st.iblte[0]], ivz = st.isys[1][st.iblte[1] + 1];
    const float slen = st.s[st.n] - st.s[1];
    const float vacc[3] = {st.vaccel, st.vaccel * 2.0f / slen, st.vaccel * 2.0f / slen};

    __shared__ float p[3][T + 2]; // the three finished rows of the current pivot station
    __shared__ float t[T][3];     // the multipliers VM(K,IV,KV) as they stand now
    __shared__ float x[T][2];     // VDEL(3,*,IV) in the back substitution
    __shared__ short pan[T];
    __shared__ float vti[T];

    if (tid < n) rows_of(st, tid, pan, vti);
    __syncthreads();
    const Influence um{st.dij_ptr, st.ld_dij, pan, vti};
    if (tid < n) {
        const auto& y = st.sys;
        const float ule[2] = {um(y.r_le[0], tid), um(y.r_le[1], tid)}, ute[2] = {um(y.r_te[0], tid), um(y.r_te[1], tid)};
        float u1 = 0.0f;
        for (int r = 0; r < n; ++r) {
            const float u2 = um(r, tid);
            float v[3];
            strict_vm_entry(st, r, tid, ule, ute, u1, u2, v);
            for (int k = 0; k < 3; ++k) A[(3 * r + k) * ld + tid] = v[k];
            u1 = u2;
        }
    }
    for (int c = tid; c < nc; c += T) if (c >= n)
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < 3; ++k) A[(3 * r + k) * ld + c] = st.vdel[r + 1][k][c - n];
    __syncthreads();

    for (int iv = 0; iv < n; ++iv) {
        // Every thread works out the 2x2 part for itself
        const float* a = va + 6 * iv;
        const float piv0 = 1.0f / a[0];
        const float a01 = a[1] * piv0;
        const float f1 = a[2], f2 = a[4];
        const float a11 = a[3] - f1 * a01, a21 = a[5] - f2 * a01;
        const float piv1 = 1.0f / a11;
        float* const R = A + 3 * iv * ld;
        for (int c = tid; c < nc; c += T) if (c >= iv) {
            const float r0 = R[c] * piv0;
            float r1 = R[ld + c] - f1 * r0;
            float r2 = R[2 * ld + c] - f2 * r0;
            r1 = r1 * piv1;
            r2 = r2 - a21 * r1;
            p[0][c] = r0; p[1][c] = r1; p[2][c] = r2;
        }
        __syncthreads(); // hand-over: column iv of p
        const float piv2 = 1.0f / p[2][iv], v0 = p[0][iv], v1 = p[1][iv];
        for (int c = tid; c < nc; c += T) if (c >= iv) {
            if (c > iv) { // others may still read column iv
                const float r2 = p[2][c] * piv2;
                float r0 = p[0][c] - v0 * r2;
                const float r1 = p[1][c] - v1 * r2;
                r0 = r0 - a01 * r1;
                p[0][c] = r0; p[1][c] = r1; p[2][c] = r2;
            }
            R[c] = p[0][c]; R[ld + c] = p[1][c]; R[2 * ld + c] = p[2][c];
        }
        if (iv == n - 1) break;
        for (int q = tid; q < 3 * n; q += T) if (q >= 3 * (iv + 1)) t[q / 3][q % 3] = A[q * ld + iv];
        __syncthreads(); // hand-over: t
        for (int c = tid; c < nc; c += T) if (c > iv) {
            const float s0 = p[0][c], s1 = p[1][c], s2 = p[2][c];
            float* q = A + 3 * (iv + 1) * ld + c;
            const float* v = vb + 6 * (iv + 1);
            for (int k = 0; k < 3; ++k)
                q[k * ld] = q[k * ld] - (v[2 * k] * s0 + v[2 * k + 1] * s1 + t[iv + 1][k] * s2);
            if (iv + 1 == ivte1) {
                float* z = A + 3 * (ivz - 1) * ld + c;
                for (int k = 0; k < 3; ++k) z[k * ld] = z[k * ld] - (st.vz[k][0] * s0 + st.vz[k][1] * s1);
            }
            for (int r = iv + 2; r < n; ++r) {
                float* w = A + 3 * r * ld + c;
                for (int k = 0; k < 3; ++k) {
                    const float m = t[r][k];
                    if (std::fabs(m) > vacc[k]) w[k * ld] = w[k * ld] - m * s2;
                }
            }
        }
        __syncthreads(); // p and t are free again
    }
    __syncthreads();

    const int r = tid;
    float y[3][2] = {};
    const float* const W = A + 3 * r * ld;
    if (r < n) {
        for (int k = 0; k < 3; ++k) for (int l = 0; l < 2; ++l) y[k][l] = W[k * ld + n + l];
        if (r == n - 1) { x[r][0] = y[2][0]; x[r][1] = y[2][1]; }
    }
    for (int iv = n - 1; iv >= 1; --iv) {
        __syncthreads(); // hand-over: x[iv]
        if (r < iv) {
            const float t0 = x[iv][0], t1 = x[iv][1];
            for (int k = 0; k < 3; ++k) {
                const float m = W[k * ld + iv];
                y[k][0] = y[k][0] - m * t0;
                y[k][1] = y[k][1] - m * t1;
            }
            if (r == iv - 1) { x[r][0] = y[2][0]; x[r][1] = y[2][1]; }
        }
    }
    __syncthreads();
    if (r < n) for (int k = 0; k < 3; ++k) for (int l = 0; l < 2; ++l) st.vdel[r + 1][k][l] = y[k][l];
    __syncthreads();

    // UPDATE's sums
    float* const m0 = p[0];
    float* const m1 = p[1];
    if (r < n) strict_du_source(st, r, m0[r], m1[r]);
    __syncthreads();
    if (r < n) strict_du_row(st, r, um, m0, m1);
}

// UPDATE, the rest of the iteration, and the next point when this one is done
extern "C" __global__ void k_end(Batch b, const int* list, int n) {
    const int i = sweep_index();
    if (i < 0 || i >= n) return;
    Slot& s = b.slots[list[i]];
    if (!ready(s)) return;
    SolverState& st = state(b, list[i]);
    if (strict_has_system(st)) {
        fingerprint(b, s, st, 2);
        strict_update(st);
    }
    const Strict r = strict_finish(st);
    fingerprint(b, s, st, 3);
    ++s.iter;
    if (r == Strict::go_on && s.iter < s.itmax) return;
    if (r != Strict::does_not_fit) strict_end(st);
    end_point(b, s, st);
    next_point(b, s, st);
}
