// disk.cpp -- definitions for disk.h.
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.

#include "disk.h"
#include "integrator.h"

HD State locate_crossing(const State& s, const State& k1, real pt, real a, real h)
{
    // Bracket the crossing in the step fraction: z(lo) and z(hi) have opposite signs.
    real lo = 0, hi = 1;
    real z_lo = s.pos.z;
    real z_hi = rk4_step(s, k1, pt, a, h).pos.z;
    State best = s;

    for (int it = 0; it < 4; it++) {
        // Straight-line guess for where z = 0 between the two ends.
        real frac = lo + (hi - lo) * z_lo / (z_lo - z_hi);
        best = rk4_step(s, k1, pt, a, frac * h);
        real z = best.pos.z;
        if ((z > 0) == (z_lo > 0)) {
            lo = frac;
            z_lo = z;
        } else {
            hi = frac;
            z_hi = z;
        }
    }
    return best;
}

HD real disk_redshift(const State& s, real pt, real a, real sense, real r)
{
    real sr = sqrt(r);
    real r32 = r * sr;  // r^{3/2}
    real sa = sense * a;  // the spin as the gas sees it (retrograde: -a)
    real omega = sense / (r32 + sa);
    // u^t = (r^{3/2} + s a) / (r^{3/4} sqrt(r^{3/2} - 3 r^{1/2} + 2 s a)), and r^{3/4} = sqrt(r^{3/2}).
    real ut = (r32 + sa) / sqrt(r32 * (r32 - real(3) * sr + real(2) * sa));
    real Lz = s.pos.x * s.p.y - s.pos.y * s.p.x;
    return real(1) / (ut * (pt + omega * Lz));
}
