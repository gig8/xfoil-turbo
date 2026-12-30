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
namespace XFOIL_COMPUTE_NS {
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
__device__ __noinline__ void axset(AmplMemo& m1, AmplMemo& m2, float hk1, float t1, float rt1, float a1, float hk2, float t2, float rt2, float a2,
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
namespace slim {
__device__ __forceinline__ void blkin(BLContext& b);
__device__ __forceinline__ void blvar(BLContext& b, int ityp);
__device__ __forceinline__ void blmid(BLContext& b, int ityp);
__device__ __forceinline__ void bldif(BLContext& b, int ityp);
__device__ __forceinline__ void trdif(BLContext& b);
__device__ __forceinline__ void trchek2(BLContext& b);
__device__ __forceinline__ void tesys(BLContext& b, float cte, float tte, float dte);
} // namespace slim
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
__device__ __forceinline__ void gauss4(float z[5][6], float r[5]);
__device__ __noinline__ float seval(float ss, const float* x, const float* xs, const float* s, int n);
__device__ __noinline__ void dslim(float& dstr, float thet, float uedg, float msq, float hklim);
__device__ __noinline__ void splind(const float* x, float* xs, const float* s, int n, float xs1, float xs2);
__device__ __noinline__ void sinvrt(float& si, float xi, const float* x, const float* xs, const float* s, int n);
__device__ __noinline__ void cpcalc(int n, const float* q, float qinf, float minf, float* cp);
__device__ __noinline__ void qiset(SolverState& st);
__device__ __noinline__ void stfind(SolverState& st);
__device__ __noinline__ void specal(SolverState& st);
__device__ __noinline__ unsigned long long strict_fingerprint(const SolverState& st, int stage);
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
    b.trace[(static_cast<long long>(at) * b.trace_cap + s.iter) * 4 + stage] = strict_fingerprint(st, stage);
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

// MRCHUE and MRCHDU. The first half of the block marches the upper sides, the second half the lower sides and then the
// wakes, so that threads in one warp do the same kind of work. Sweeps in one warp wait for each other, so the host puts
// fewer of them in each, `lanes`, when the GPU has warps to spare.
extern "C" __global__ void k_begin(Batch b, const int* list, int n, int lanes, int turns) {
    const int half = blockDim.x / 2, is = threadIdx.x / half, t = threadIdx.x % half;
    const int i = (blockIdx.x * (half / 32) + t / 32) * lanes + t % 32;
    const bool mine = t % 32 < lanes && i < n && b.slots[list[i]].active;
    Slot* const s = mine ? &b.slots[list[i]] : nullptr;
    SolverState* const st = mine ? &state(b, list[i]) : nullptr;
    if (mine && is == 1 && !s->marching) {
        strict_begin(*st);
        st->march_top = st->march;
        st->march.is = 1;
        st->bl_top = st->bl_kept;
    }
    __syncthreads();
    BLContext c;
    StrictMarch m;
    bool waits = false;
    if (mine) {
        c = is == 0 ? st->bl_top : st->bl_kept;
        m = is == 0 ? st->march_top : st->march;
        waits = TwoMarches{*st, st->march_top, st->march}.low_waits();
    }
    __syncthreads();
    if (mine) {
        TwoMarches{*st, is == 0 ? m : st->march_top, is == 0 ? st->march : m}.side(c, is, waits, turns);
        if (is == 0) st->march_top = m;
    }
    __syncthreads();
    if (!mine) return;
    if (is == 0) {
        st->bl_top = c;
    } else {
        s->marching = TwoMarches{*st, st->march_top, m}.wake(c, turns);
        st->march = m;
        st->bl_kept = c;
        if (!s->marching) fingerprint(b, *s, *st, 0);
    }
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

// SETBL's loop over stations, a thread for each. A station needs what blvar made of the one before it, which the threads
// leave for each other in the place of VM. Where a side turns turbulent, trchek2 needs that first, and what it finds
// decides how the station itself is treated, so that one thread a side comes second.
extern "C" __global__ void k_stations(Batch b, const int* list) {
    const int slot = list[blockIdx.x];
    Slot& s = b.slots[slot];
    SolverState& st = state(b, slot);
    if (!ready(s) || !strict_has_system(st)) return;
    const int r = threadIdx.x;
    // XFOIL would take these from stations further back
    if (st.itran[0] < 3 || st.itran[1] < 3 || st.iblte[0] < 3 || st.iblte[1] < 3) {
        if (r == 0) {
            STATION_ON_STACK(st);
            strict_stations(st);
            STATION_BACK(st);
            fingerprint(b, s, st, 1);
        }
        return;
    }
    __shared__ float ampl[2]; // where each side turns
    if (r == 0) strict_stations_start(st);
    const bool mine = r < st.nsys;
    int is = 0, ibl = 2;
    if (mine) strict_station(st, r, is, ibl);
    const int itran = st.itran[is], ld = b.ld;
    const bool turns = mine && ibl == itran;
    float* const kept = b.vm + blockIdx.x * b.vm_floats + r;
    BLContext c = st.bl_kept;
    const auto finish = [&] { // blvar, and what the next station will see
        blvar(c, strict_type(c));
        const bool te = ibl == st.iblte[is];
        BLStation own;
        if (te) { own = c.s2; blvar(c, 3); }
        const float* const from = reinterpret_cast<const float*>(&c.s2);
        for (int i = 0; i < STATION_FLOATS; ++i) kept[i * ld] = from[i];
        if (te) c.s2 = own;
    };
    const auto before = [&] {
        float* const to = reinterpret_cast<float*>(&c.s1);
        for (int i = 0; i < STATION_FLOATS; ++i) to[i] = kept[i * ld - 1];
    };
    if (mine) {
        strict_side(st, c, is);
        const float ami = ibl < itran ? st.ctau[is][ibl] : st.ctau[is][itran - 1];
        const float cti = ibl >= itran ? st.ctau[is][ibl]
                        : is == 1 && st.nbl[0] >= st.itran[0] ? st.ctau[0][st.nbl[0]] : 0.0f;
        strict_load(st, c, is, ibl, itran, ami, cti);
        if (!turns) finish();
    }
    __syncthreads();
    if (turns) {
        before();
        trchek2(c);
        ampl[is] = c.s2.ampl;
        finish();
    }
    __syncthreads();
    if (mine) {
        StrictStation one;
        if (ibl > 2) {
            if (!turns) before();
            if (ibl > itran) c.s1.ampl = c.s2.ampl = ampl[is];
            one = strict_moves(st, is, ibl - 1);
        }
        strict_station_rows(st, c, is, ibl, one, strict_moves(st, is, ibl), true);
    }
    __syncthreads();
    if (r == 0) fingerprint(b, s, st, 1);
}

// VM, BLSOLV and the sums of UPDATE. The two right-hand sides are carried as two more columns of VM: XFOIL
// does the same operations on them. Thread c owns columns c and c + 256, then row c in the back substitution.
//
// XFOIL takes each pivot off all later rows at once. Here a row waits in VM until its own group of stations is worked on
// in the block's shared memory, and all earlier pivots are taken off it there, in XFOIL's order. Each number meets the same
// operations in the same order, and VM is read and written about half as much.
extern "C" __global__ void k_solve(Batch b, const int* list) {
    const int slot = list[blockIdx.x];
    SolverState& st = state(b, slot);
    if (!ready(b.slots[slot]) || !strict_has_system(st)) return;
    constexpr int T = MAX_ROWS, G = 8; // pivots in a group
    const int n = st.nsys, nc = n + 2, ld = b.ld, tid = threadIdx.x;
    float* const A = b.vm + blockIdx.x * b.vm_floats;
    const float* const va = &st.va[1][0][0];
    const float* const vb = &st.vb[1][0][0];
    const int ivte1 = st.isys[0][st.iblte[0]] - 1, ivz = st.isys[1][st.iblte[1] + 1] - 1; // from 0
    const float slen = st.s[st.n] - st.s[1];
    const float vacc[3] = {st.vaccel, st.vaccel * 2.0f / slen, st.vaccel * 2.0f / slen};

    // P: row 3 of each pivot station of an earlier group. W: the rows being worked on: the group, the station after it,
    // and the first wake station when the group holds the upper trailing edge. t: what an earlier group multiplies with.
    __shared__ float P[G][T + 2];
    __shared__ float work[3 * (G + 2)][T + 2];
    __shared__ float x[T][2];     // VDEL(3,*,IV) in the back substitution. Before that, the place of t and any
    __shared__ short pan[T];
    __shared__ float vti[T];
    float (*const W)[T + 2] = work;
    constexpr int MOST = 3 * (G + 2); // rows in W
    float (*const t)[G] = reinterpret_cast<float (*)[G]>(&x[0][0]);
    float* const any = &x[0][0] + MOST * G;
    static_assert(MOST * (G + 1) <= 2 * T, "t and any fit in x");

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
    #pragma unroll 1
    for (int c = tid; c < nc; c += T) if (c >= n)
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < 3; ++k) A[(3 * r + k) * ld + c] = st.vdel[r + 1][k][c - n];
    __syncthreads();

    int far_done = -1; // the last pivot already taken off the rows of station ivz while they wait in VM
    #pragma unroll 1
    for (int first = 0; first < n; first += G) {
        const int last = min(n, first + G) - 1, near = min(last + 1, n - 1);
        const bool te_here = ivte1 >= first && ivte1 <= last, far_z = te_here && ivz > near;
        const int rows = near - first + 1 + far_z; // stations in W
        const auto station = [&](int i) { return i <= near - first ? first + i : ivz; };
        const int fresh = first == 0 ? 0 : 1; // station `first` is still in W, as the last group's `near`
        #pragma unroll 1
        for (int c = tid; c < nc; c += T) {
            if (fresh) for (int k = 0; k < 3; ++k) W[k][c] = W[3 * G + k][c];
            #pragma unroll 1
            for (int i = fresh; i < rows; ++i)
                for (int k = 0; k < 3; ++k) W[3 * i + k][c] = A[(3 * station(i) + k) * ld + c];
        }
        __syncthreads();

        // Take every earlier group off the rows that have just come in
        #pragma unroll 1
        for (int from = 0; from < first && rows > fresh; from += G) {
            const int to = from + G - 1;
            #pragma unroll 1
            for (int c = tid; c < nc; c += T) if (c > from)
                for (int p = 0; p < G; ++p) P[p][c] = A[(3 * (from + p) + 2) * ld + c];
            __syncthreads();
            if (tid >= 3 * fresh && tid < 3 * rows) { // a thread for each row: its multipliers
                const int q = tid;
                const bool out = station(q / 3) == ivz && to <= far_done;
                float s[G];
                for (int p = 0; p < G; ++p) s[p] = W[q][from + p];
                bool some = false;
                for (int p = 0; p < G; ++p) {
                    const float m = s[p];
                    const bool on = !out && std::fabs(m) > vacc[q % 3];
                    t[q][p] = on ? m : 0.0f;
                    some = some || on;
                    if (on) for (int c = p + 1; c < G; ++c) s[c] = s[c] - m * P[p][from + c];
                }
                any[q] = some ? 1.0f : 0.0f;
            }
            __syncthreads(); // hand-over: t
            #pragma unroll 1
            for (int c = tid; c < nc; c += T) if (c > to) {
                float e[G];
                for (int p = 0; p < G; ++p) e[p] = P[p][c];
                #pragma unroll 1
                for (int q = 3 * fresh; q < 3 * rows; ++q) {
                    if (any[q] == 0.0f) continue;
                    float w = W[q][c];
                    for (int p = 0; p < G; ++p) if (t[q][p] != 0.0f) w = w - t[q][p] * e[p];
                    W[q][c] = w;
                }
            }
            __syncthreads();
        }

        // The group itself
        #pragma unroll 1
        for (int iv = first; iv <= last; ++iv) {
            const int i = iv - first;
            // Every thread works out the 2x2 part for itself
            const float* a = va + 6 * iv;
            const float piv0 = 1.0f / a[0];
            const float a01 = a[1] * piv0;
            const float f1 = a[2], f2 = a[4];
            const float a11 = a[3] - f1 * a01, a21 = a[5] - f2 * a01;
            const float piv1 = 1.0f / a11;
            float (*const R)[T + 2] = W + 3 * i;
            #pragma unroll 1
            for (int c = tid; c < nc; c += T) if (c >= iv) {
                const float r0 = R[0][c] * piv0;
                float r1 = R[1][c] - f1 * r0;
                float r2 = R[2][c] - f2 * r0;
                r1 = r1 * piv1;
                r2 = r2 - a21 * r1;
                R[0][c] = r0; R[1][c] = r1; R[2][c] = r2;
            }
            __syncthreads(); // hand-over: column iv of W
            const float piv2 = 1.0f / R[2][iv], v0 = R[0][iv], v1 = R[1][iv];
            float m[3 * (G + 2)]; // column iv below: the multipliers
            #pragma unroll 1
            for (int q = 3 * (i + 1); q < 3 * rows; ++q) m[q] = W[q][iv];
            #pragma unroll 1
            for (int c = tid; c < nc; c += T) if (c > iv) {
                const float s2 = R[2][c] * piv2;
                float s0 = R[0][c] - v0 * s2;
                const float s1 = R[1][c] - v1 * s2;
                s0 = s0 - a01 * s1;
                R[0][c] = s0; R[1][c] = s1; R[2][c] = s2;
                if (iv == n - 1) continue;
                const float* v = vb + 6 * (iv + 1);
                for (int k = 0; k < 3; ++k) {
                    float& w = R[3 + k][c];
                    w = w - (v[2 * k] * s0 + v[2 * k + 1] * s1 + m[3 * (i + 1) + k] * s2);
                }
                if (iv == ivte1) {
                    const int z = far_z ? rows - 1 : ivz - first;
                    for (int k = 0; k < 3; ++k) W[3 * z + k][c] = W[3 * z + k][c] - (st.vz[k][0] * s0 + st.vz[k][1] * s1);
                }
                #pragma unroll 1
                for (int q = 3 * (i + 2); q < 3 * rows; ++q)
                    if (std::fabs(m[q]) > vacc[q % 3]) W[q][c] = W[q][c] - m[q] * s2;
            }
            __syncthreads();
        }

        // The pivot stations are done. `near` stays in W, and the rows of ivz wait in VM for their own group.
        #pragma unroll 1
        for (int c = tid; c < nc; c += T) if (c > first) {
            #pragma unroll 1
            for (int i = 0; i <= last - first; ++i)
                for (int k = 0; k < 3; ++k) A[(3 * (first + i) + k) * ld + c] = W[3 * i + k][c];
            if (far_z) for (int k = 0; k < 3; ++k) A[(3 * ivz + k) * ld + c] = W[3 * (rows - 1) + k][c];
        }
        __syncthreads();
        if (far_z) far_done = last;
    }
    __syncthreads();

    const int r = tid;
    float y[3][2] = {};
    const float* const row = A + 3 * r * ld;
    if (r < n) {
        for (int k = 0; k < 3; ++k) for (int l = 0; l < 2; ++l) y[k][l] = row[k * ld + n + l];
        if (r == n - 1) { x[r][0] = y[2][0]; x[r][1] = y[2][1]; }
    }
    #pragma unroll 1
    for (int iv = n - 1; iv >= 1; --iv) {
        __syncthreads(); // hand-over: x[iv]
        if (r < iv) {
            const float t0 = x[iv][0], t1 = x[iv][1];
            for (int k = 0; k < 3; ++k) {
                const float m = row[k * ld + iv];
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
    float* const m0 = P[0];
    float* const m1 = P[1];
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
    if (r == Strict::stands_still) s.iter = s.itmax;
    if (r == Strict::go_on && s.iter < s.itmax) return;
    if (r != Strict::does_not_fit) strict_end(st);
    end_point(b, s, st);
    next_point(b, s, st);
}
