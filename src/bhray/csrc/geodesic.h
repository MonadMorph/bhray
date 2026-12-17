// geodesic.h -- tracing a ray to its end. Definitions in geodesic.cpp.
//
// Three levels, so that every backend runs the same per-ray arithmetic:
//   trace_step     one RK4 step plus the stopping tests;
//   trace_advance  up to n steps (used by the GPU kernels that work in rounds:
//                  persistent threads and wavefront);
//   trace_ray      until the ray ends; trace_pixel = camera ray + trace_ray.

#ifndef BH_GEODESIC_H
#define BH_GEODESIC_H

#include "camera.h"
#include "common.h"

// Settings shared by all rays of an image. Must match the ctypes mirror in structs.py.
struct TraceParams {
    real a;           // spin
    real r_stop;      // horizon test: stop when r < r_stop (slightly above r_+; 0 = never: a camera
                      // inside the horizon)
    real r_escape;    // escape test: r > r_escape and moving outward
    real eps;         // step size: each step moves about eps * r
    real disk_r_in;   // disk inner radius (usually the ISCO)
    real disk_r_out;  // disk outer radius
    real p_max;       // RAY_BEYOND when max(|p_x|, |p_y|, |p_z|) exceeds this (1e30: never)
    // The semi-transparent disk (disk_mode 1), see slab.h:
    real slab_h;      //   thickness H / r (a Gaussian layer in z)
    real slab_flare;  //   H = slab_h r (r / r_in)^flare
    real slab_tau;    //   vertical optical depth through the whole layer, at r_in
    real slab_slope;  //   optical depth ~ (r / r_in)^(-slope)
    real slab_taper;  //   outer taper: optical depth *= exp(-(r / slab_taper)^4)
    real slab_inner;  //   soft inner edge, width in units of r_in (0: hard)
    real disk_sense;  // +1: the gas orbits with the hole's spin (prograde), -1: against it (retrograde)
    real r_fall;      // exact early stop (0: off): a ray outside r_+ that moves inward below r_fall (at most
                      // the prograde photon orbit, below which no photon turns back out) ends with fall_status
    // Streaks in the slab (decorative, opt-in; slab.h): a pattern carried by the gas at its Omega(r).
    real streak_amp;     //   sigma of the log flux of the pattern (0: off); the emitted light ~ flux
    real streak_density; //   the gas density (absorption) also scales as flux^streak_density
    real streak_period;  //   each of the two pattern layers lives this long (M), then is reseeded
    real streak_lnr;     //   radial period of the pattern table, in ln r
    real streak_t0;      //   added to the Kerr-Schild time of each sample (a static camera's frame time)
    real slab_sample;    //   with streaks: the emission is sampled at most this fraction of r apart along a step
                         //   (sub-chords of the step through the gas; 0: once per step)
    real streak_grow;    //   the streak sigma grows outward: sigma (1 + streak_grow (r / slab_taper)^2) (0: constant)
    // The plunging region (slab only, slab.h): gas inside the ISCO falling on the geodesic of the ISCO orbit.
    real plunge_r;       //   inner end of the plunging gas, between the horizons (0: no gas inside disk_r_in)
    real plunge_e;       //   energy E and angular momentum L (per unit mass, in the hole's azimuth) of the
    real plunge_l;       //   ISCO orbit, which the plunging gas keeps
    real plunge_streaks; //   streak sigma of the plunging gas / the disk's (from 1 at the ISCO to this by 0.75 r_in)
    real isco_flux;      //   host only (the tables): flux at the ISCO / zero-torque peak flux (torque at the ISCO)
    real plunge_u0;      //   host only (the tables): inward speed |u^r| of the gas at the ISCO (the streaks' flow)
    real plunge_inflow;  //   host only (the tables): the disk's inflow speed at the ISCO (the density's drop)
    real plunge_beta;    //   host only (the tables): plunging gas temperature T(r_in) (r / r_in)^plunge_beta
    int max_steps;    // give up after this many steps
    int disk_on;      // 1: the disk is present, 0: no disk
    int disk_mode;    // 0: opaque sheet at z = 0 (the first crossing ends the ray), 1: slab
    int fall_status;  // status of the rays stopped by r_fall: RAY_HORIZON (camera outside), RAY_BEYOND (inside)
    int launch_check; // 1 (camera between the horizons only): rays with P(r_+) < 0 end as RAY_BEYOND at launch
    int mirror;       // with launch_check: the rays with P(r_+) < 0 go on into the mirror universe (mirror_ray)
                      // instead of ending as RAY_BEYOND
    int slab_exact;   // slab: 1 = exact optical depth of the Gaussian layer along each step (no step cap needed),
                      // 0 = the gas sampled at the step's midpoint (needs eps <= slab_h / 4); see slab_segment
};

// The per-pixel record. Must match the NumPy dtype in structs.py.
struct RayResult {
    int status;      // how the ray ended (RAY_* in common.h); RAY_RUNNING while tracing
    int steps;       // number of RK4 steps taken so far
    int mirrored;    // 1: the ray was mapped into the mirror universe at launch (its p_t changed sign)
    real sky_theta;  // ESCAPED: direction the light came from (polar angle from +z) ...
    real sky_phi;    // ... and azimuth, in (-pi, pi]
    real disk_r;     // DISK: radius r of the hit ...
    real disk_phi;   // ... its azimuth atan2(y, x) ...
    real disk_g;     // ... and the redshift factor g = nu_camera / nu_emitter
    real t_end;      // Kerr-Schild time where the ray ended (emission time for the disk)
    real h_err;      // |H| / (p_t^2 + |p|^2) at the end (H = 0 exactly): error meter
    real acc_x;      // slab (disk_mode 1): light collected from the disk along the ray, as CIE XYZ ...
    real acc_y;
    real acc_z;
    real trans;      // ... and the fraction of the light from further along the ray that still
                     // gets through (1 = no gas met, 0 = absorbed). With ESCAPED the sky is
                     // seen through the disk with weight trans.
};

// A fresh record: status RAY_RUNNING, zero steps.
HD RayResult ray_result_init();

// One RK4 step from s, then the stopping tests in this order:
//   NaN -> disk crossing -> horizon -> escape.
// s becomes the new state (the crossing point for a disk hit). If a test fires,
// sets res.status and the matching fields. Returns res.status (RAY_RUNNING if
// the ray goes on). Does not count steps.
HD int trace_step(State& s, real pt, const TraceParams& tp, RayResult& res);

// Advance a running ray by at most n_steps steps, counting them in res.steps.
// When the ray ends (a stopping test, or tp.max_steps reached: RAY_MAXSTEPS),
// fills res.t_end and res.h_err and returns false; returns true if it is
// still running.
HD bool trace_advance(State& s, real& pt, const TraceParams& tp, RayResult& res, int n_steps);

// Integrate the ray from state s (with constant p_t) until it ends.
// Returns the record; the final state is written to s_end.
HD RayResult trace_ray(State s, real pt, const TraceParams& tp, State& s_end);

// The ray of pixel (i, j): camera_ray + trace_ray.
HD RayResult trace_pixel(const Camera& cam, const TraceParams& tp, int i, int j);

#endif  // BH_GEODESIC_H
