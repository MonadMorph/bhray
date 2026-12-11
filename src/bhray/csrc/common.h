// common.h -- definitions shared by every other file in csrc/.
//
// One physics core in "C-flavored C++" (plain structs and functions, no
// templates or classes) that compiles both for the CPU and for CUDA.
//
// Organization of csrc/:
//   * each module has a .h (declarations + documentation) and a .cpp
//     (definitions), e.g. kerr_schild.h / kerr_schild.cpp;
//   * the .cpp files are not compiled on their own. Each entry file
//     (bhray_cpu.cpp for the CPU, bhray_cuda.cu for the GPU) #includes all of
//     them, so each backend is a single translation unit and the small
//     physics functions inline into the integration loop ("unity build").
//
// Units: G = c = M = 1 (lengths and times in units of M).

#ifndef BH_COMMON_H
#define BH_COMMON_H

// ---------------------------------------------------------------------------
// HD marks a function that runs on both the host (CPU) and the device (GPU).
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define HD static inline __host__ __device__
// HD_NOINLINE: run once per ray (not in the step loop), kept out of line so that it adds no registers to the loop
#define HD_NOINLINE static __host__ __device__ __noinline__
// BH_TABLE: a lookup table in global memory. (Not __constant__: the 32 lanes of a warp read
// different entries, and constant memory serializes divergent reads.)
#define BH_TABLE __device__
#else
#include <cmath>
using std::acos;
using std::atan2;
using std::erf;
using std::erfc;
using std::exp;
using std::expm1;
using std::fabs;
using std::ceil;
using std::floor;
using std::fmax;
using std::fmin;
using std::log;
using std::log1p;
using std::pow;
using std::sqrt;
#define HD static inline
#define HD_NOINLINE static
#define BH_TABLE static
#endif

// ---------------------------------------------------------------------------
// Floating-point precision: double by default, float with -DBH_FP32.
// Write literals as real(0.5): a bare 0.5 is a double and would silently turn
// FP32 arithmetic into slow FP64 arithmetic on the GPU.
// ---------------------------------------------------------------------------
#ifdef BH_FP32
using real = float;
#else
using real = double;
#endif

// ---------------------------------------------------------------------------
// vec3: a spatial vector (x, y, z) with the few operators the physics needs.
// ---------------------------------------------------------------------------
struct vec3 {
    real x, y, z;
};

HD vec3 operator+(vec3 a, vec3 b) { return vec3{a.x + b.x, a.y + b.y, a.z + b.z}; }
HD vec3 operator-(vec3 a, vec3 b) { return vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
HD vec3 operator-(vec3 a) { return vec3{-a.x, -a.y, -a.z}; }
HD vec3 operator*(real s, vec3 a) { return vec3{s * a.x, s * a.y, s * a.z}; }
HD vec3 operator*(vec3 a, real s) { return vec3{s * a.x, s * a.y, s * a.z}; }
HD real dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD real norm(vec3 a) { return sqrt(dot(a, a)); }

// ---------------------------------------------------------------------------
// The state of a ray (or of the camera) in phase space: position x^mu and
// covariant momentum p_mu. The Hamiltonian does not depend on t, so p_t is a
// constant of motion and is passed separately ("pt"), not stored here.
// A State also holds a derivative d(state)/d(lambda) (same seven numbers).
// The layout is 7 consecutive reals: t, x, y, z, p_x, p_y, p_z.
// ---------------------------------------------------------------------------
struct State {
    real t;    // Kerr-Schild time
    vec3 pos;  // Cartesian Kerr-Schild position (x, y, z)
    vec3 p;    // covariant spatial momentum (p_x, p_y, p_z)
};

// s + h * d: one Euler-like update, the building block of Runge-Kutta steps.
HD State state_add(const State& s, real h, const State& d)
{
    return State{s.t + h * d.t, s.pos + h * d.pos, s.p + h * d.p};
}

// True if v is NaN or absurdly large (a numerical failure).
// (Written by hand instead of isfinite so it works the same on CPU and GPU.)
HD bool is_bad(real v) { return !(v == v) || fabs(v) > real(1e30); }

// How a ray ended.
enum RayStatus {
    RAY_RUNNING = 0,   // still being integrated (internal use only)
    RAY_ESCAPED = 1,   // reached r > r_escape moving outward: shows the sky
    RAY_HORIZON = 2,   // ended at the horizon: drawn black
    RAY_DISK = 3,      // ended in the accretion disk: hit the opaque sheet (disk_mode 0), or the
                       // slab absorbed the ray (disk_mode 1: transmittance below 2e-4)
    RAY_MAXSTEPS = 4,  // ran out of steps (should be rare)
    RAY_BAD = 5,       // NaN / inf appeared (numerical failure)
    RAY_BEYOND = 6     // |p| grew past TraceParams::p_max: the ray creeps toward a horizon branch
                       // that the ingoing Kerr-Schild chart does not cover (see README, Known issues)
};

#endif  // BH_COMMON_H
