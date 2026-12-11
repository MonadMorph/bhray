// kerr_schild.h -- the Kerr metric in Cartesian Kerr-Schild coordinates and the
// equations of motion of a ray. Definitions are in kerr_schild.cpp.
//
// Metric (mass M = 1, spin a, black hole rotating in the +phi direction about +z):
//
//     g_{mu nu} = eta_{mu nu} + f l_mu l_nu,        eta = diag(-1, 1, 1, 1)
//
//     f    = 2 r^3 / (r^4 + a^2 z^2)
//     l_mu = ( 1, (r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r )
//
// where r(x, y, z) is defined implicitly by
//
//     (x^2 + y^2) / (r^2 + a^2) + z^2 / r^2 = 1          (r >= 0).
//
// For a = 0 this is just r = |x|, f = 2/r and l = (1, x/r): the Schwarzschild
// metric in Cartesian ingoing Eddington-Finkelstein form.
//
// l is null for both eta and g, which makes the inverse metric just as simple:
//
//     g^{mu nu} = eta^{mu nu} - f l^mu l^nu,     l^mu = eta^{mu nu} l_nu = (-1, l_x, l_y, l_z)
//
// Nothing here is singular at the horizon r_+ = 1 + sqrt(1 - a^2); the only
// trouble is at r = 0 (the disk x^2 + y^2 <= a^2, z = 0, bounded by the ring
// singularity), which rays never reach because they stop at the horizon.
//
// A ray follows the Hamiltonian flow of
//
//     H(x, p) = 1/2 g^{mu nu}(x) p_mu p_nu = 1/2 [ -p_t^2 + |p|^2 - f L^2 ],   L = l^mu p_mu
//
// with H = 0 for light and H = -1/2 for a massive body parameterized by its
// proper time (the camera). Hamilton's equations replace the geodesic
// equation, so no Christoffel symbols are needed: only the gradients of f and l.
// The gradients are derived by hand and checked against SymPy (tests/test_kerr_schild.py).

#ifndef BH_KERR_SCHILD_H
#define BH_KERR_SCHILD_H

#include "common.h"

// r(x, y, z): the positive root of r^4 - (x^2 + y^2 + z^2 - a^2) r^2 - a^2 z^2 = 0.
HD real ks_radius(vec3 pos, real a);

// The scalar f and the spatial part l = (l_x, l_y, l_z) of l_mu at pos
// (l_t = 1 always). Also returns r.
HD void ks_f_and_l(vec3 pos, real a, real& r, real& f, vec3& l);

// H = 1/2 g^{mu nu} p_mu p_nu for the state s and the constant p_t.
// Zero for light; its drift along a ray measures the integration error.
HD real ks_hamiltonian(const State& s, real pt, real a);

// Right-hand side of Hamilton's equations, d(state)/d(lambda):
//
//     dt/dlambda   =  dH/dp_t  = -p_t + f L
//     dx^i/dlambda =  dH/dp_i  =  p_i - f L l_i
//     dp_i/dlambda = -dH/dx^i  =  1/2 (d_i f) L^2 + f L (d_i l_j) p_j
//
// (dp_t/dlambda = 0 because nothing depends on t, so p_t is not in the state.)
HD State ks_rhs(const State& s, real pt, real a);

#endif  // BH_KERR_SCHILD_H
