#pragma once
// What the CPU and the GPU pass each other in strict mode. Plain data, read by both compilers.
#include "xfoil_types.hpp"

namespace xfoil {
namespace cuda_strict {

// Sweeps to one warp (32 threads that share an instruction) in the stages that take one thread a sweep.
#ifndef XFOIL_LANES
#define XFOIL_LANES 32
#endif
constexpr int LANES = XFOIL_LANES;
// Tries of the marches in one go. A sweep that needs more goes on in the next, and the others need not wait for it.
#ifndef XFOIL_TURNS
#define XFOIL_TURNS 400
#endif
constexpr int TURNS = XFOIL_TURNS;
// With fewer sweeps than this in the marches, each gets a warp to itself.
#ifndef XFOIL_WARPS
#define XFOIL_WARPS 164
#endif
constexpr int WARPS = XFOIL_WARPS;
constexpr int MAX_ROWS = 256; // stations on both sides and the wake together: one thread for each

// The fields of AirfoilData that init_solver_state reads, under the same names.
struct Airfoil {
    int   n;
    float x[IZX + 2], y[IZX + 2], xp[IZX + 2], yp[IZX + 2], s[IZX + 2], nx[IZX + 2], ny[IZX + 2], apanel[IZX + 2];
    float gamu[IQX + 2][2], qinvu_air[IQX + 2][2];
    float sle, xle, yle, xte, yte, chord, dste, ante, aste, xcmref, ycmref;
    bool  sharp;
};

// The fields of WakeCache that attach_wake_cache reads, under the same names.
struct Wake {
    float alpha_rad;
    int   nw, ld_tot;
    float wx[IWX + 2], wy[IWX + 2], ws[IWX + 2], wnx[IWX + 2], wny[IWX + 2], wapanel[IWX + 2], qinvu_wake[IWX + 2][2];
    struct Matrix {
        const float* p;
        XM_FN const float* data() const { return p; }
    } dij;
};

struct Job {
    PolarConfig cfg;
    int airfoil, first, count; // its angles, wakes and results start at `first`
};

// One sweep in progress.
struct Slot {
    int  job, k, iter, itmax, failed;
    bool active, stop; // stop: this point has no further iteration
    bool marching;     // in the marches; the later stages leave the sweep alone
};

constexpr int STATION_FLOATS = sizeof(BLStation) / sizeof(float);

struct Batch {
    const Airfoil* airfoils;
    const Wake*    wakes;
    const Job*     jobs;
    const float*   alphas;
    const int*     wake_of; // by angle
    PolarPoint*    points;
    Slot*          slots;
    char*          states;
    float*         vm;
    int*           next_job;
    int*           n_active;
    int            n_jobs;
    int            ld;      // columns of one VM
    long long      state_bytes, vm_floats;
    // Tests only: a fingerprint of the state after every stage of every iteration
    unsigned long long* trace;
    int            trace_cap;
};

} // namespace cuda_strict
} // namespace xfoil
