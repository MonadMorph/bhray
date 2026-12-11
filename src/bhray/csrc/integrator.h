// integrator.h -- advancing a ray by one step. Definitions in integrator.cpp.
//
// Refinement for later: an embedded Dormand-Prince 5(4) step with error control.

#ifndef BH_INTEGRATOR_H
#define BH_INTEGRATOR_H

#include "common.h"

// One classical Runge-Kutta (RK4) step of length h from state s:
//     k1 = F(s), k2 = F(s + h/2 k1), k3 = F(s + h/2 k2), k4 = F(s + h k3)
//     s_new = s + h/6 (k1 + 2 k2 + 2 k3 + k4)
// k1 = ks_rhs(s) is passed in because the caller already computed it (for the
// step size), and because the disk-crossing search reuses it for partial steps.
// Error: O(h^5) per step, O(h^4) overall.
HD State rk4_step(const State& s, const State& k1, real pt, real a, real h);

// Step length in lambda: h = eps / max(|dx/dl| / |x|, |dp/dl| / |p|), so that each step changes the position by
// at most the fraction eps of |x| (about eps * r in space: small steps near the hole, where light bends, large
// steps far away; an escaping ray needs O(log(r_escape) / eps) steps) and the momentum by at most the fraction
// eps of |p|. The second limit matters for rays whose spatial velocity goes to zero (see integrator.cpp).
HD real step_size(const State& s, const State& ds, real eps);

#endif  // BH_INTEGRATOR_H
