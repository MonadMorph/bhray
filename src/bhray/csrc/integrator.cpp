// integrator.cpp -- definitions for integrator.h.
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.

#include "integrator.h"
#include "kerr_schild.h"

HD State rk4_step(const State& s, const State& k1, real pt, real a, real h)
{
    State k2 = ks_rhs(state_add(s, real(0.5) * h, k1), pt, a);
    State k3 = ks_rhs(state_add(s, real(0.5) * h, k2), pt, a);
    State k4 = ks_rhs(state_add(s, h, k3), pt, a);

    State out = s;
    out = state_add(out, h / real(6), k1);
    out = state_add(out, h / real(3), k2);
    out = state_add(out, h / real(3), k3);
    out = state_add(out, h / real(6), k4);
    return out;
}

HD real step_size(const State& s, const State& ds, real eps)
{
    // Each step may change the position by the fraction eps of |x| AND the momentum by the fraction eps of |p|:
    //     h = eps / max(|dx/dl| / |x|, |dp/dl| / |p|).
    // The position alone is not enough. A ray with almost zero energy at infinity (|p_t| << |p|, seen by a
    // camera inside the ergosphere) turns around near the ergosurface, where g_tt = 0 and a null vector along
    // d/dt has no spatial velocity (measured: r = 1.983, the ergosurface is at 1.988 there): |dx/dl| -> 0, so h -> infinity while dp/dl does not vanish. One huge step
    // threw such a ray out to r = 100 with a null-condition error of 500, and it was then reported as
    // "escaped" with a huge blueshift: bright flickers in the film (README, "Numerical notes").
    real rate_x = norm(ds.pos) / norm(s.pos);
    real rate_p = norm(ds.p) / fmax(norm(s.p), real(1e-30));
    return eps / fmax(rate_x, rate_p);
}
