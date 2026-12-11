// disk.h -- the thin accretion disk. Definitions in disk.cpp.
//
// Model (first version): an opaque sheet of zero thickness in the equatorial
// plane z = 0, between r_in and r_out, made of gas on circular orbits, prograde
// (sense = +1) or retrograde (sense = -1). In Kerr-Schild coordinates z = r cos(theta) exactly, so z = 0 is
// exactly the equatorial plane. The disk's temperature T(r) is not here: it is
// applied when coloring.

#ifndef BH_DISK_H
#define BH_DISK_H

#include "common.h"

// Given that z changed sign during the step of length h from s (with
// k1 = ks_rhs(s)), find the state where z = 0 by repeating partial RK4 steps
// from s (regula falsi on the step fraction). Returns the state at the crossing.
HD State locate_crossing(const State& s, const State& k1, real pt, real a, real h);

// Redshift factor g = nu_camera / nu_emitter for light leaving disk gas at
// state s (on the plane z = 0). The gas moves on a circular orbit with, for
// sense s = +1 (prograde) or -1 (retrograde),
//     Omega = s / (r^{3/2} + s a)                              (angular velocity)
//     u^t   = (r^{3/2} + s a) / (r^{3/4} sqrt(r^{3/2} - 3 r^{1/2} + 2 s a))
//     u     = u^t (d_t + Omega d_phi),   d_phi = -y d_x + x d_y
// (Bardeen, Press & Teukolsky 1972, the upper and lower signs). Because the
// camera normalized p . u_cam = 1,
//     g = 1 / (p . u_emit) = 1 / (u^t (p_t + Omega L_z)),   L_z = x p_y - y p_x.
HD real disk_redshift(const State& s, real pt, real a, real sense, real r);

#endif  // BH_DISK_H
