// kerr_schild.cpp -- definitions for kerr_schild.h (see there for the formulas).
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.
//
// ks_rhs uses three shared reciprocals instead of 17 divisions, and dL as one dot
// product per component (the same formulas; only the rounding differs).

#include "kerr_schild.h"

// r^2 = 1/2 (w + sqrt(w^2 + 4 a^2 z^2)),   w = x^2 + y^2 + z^2 - a^2.
// When w < 0 the same value is computed as 2 a^2 z^2 / (sqrt(...) - w), which
// avoids subtracting two nearly equal numbers.
HD real ks_radius(vec3 pos, real a)
{
    real a2 = a * a;
    real w = dot(pos, pos) - a2;
    real s = sqrt(w * w + real(4) * a2 * pos.z * pos.z);
    real r2 = (w >= real(0)) ? real(0.5) * (w + s) : real(2) * a2 * pos.z * pos.z / (s - w);
    return sqrt(r2);
}

HD void ks_f_and_l(vec3 pos, real a, real& r, real& f, vec3& l)
{
    r = ks_radius(pos, a);
    real r2 = r * r;
    real S = r2 + a * a;                    // r^2 + a^2
    real D = r2 * r2 + a * a * pos.z * pos.z;  // r^4 + a^2 z^2
    f = real(2) * r2 * r / D;
    l = vec3{(r * pos.x + a * pos.y) / S, (r * pos.y - a * pos.x) / S, pos.z / r};
}

HD real ks_hamiltonian(const State& s, real pt, real a)
{
    real r, f;
    vec3 l;
    ks_f_and_l(s.pos, a, r, f, l);
    real L = -pt + dot(l, s.p);
    return real(0.5) * (-pt * pt + dot(s.p, s.p) - f * L * L);
}

HD State ks_rhs(const State& s, real pt, real a)
{
    // Called four times per RK4 step: the hot spot of the whole tracer. A division
    // costs many times a multiplication on a GPU (in FP64 it is a sequence of a dozen
    // or more instructions), so the only divisions are the three reciprocals 1/r,
    // 1/S and 1/D; every quotient below is a product with one of them.
    real x = s.pos.x, y = s.pos.y, z = s.pos.z;
    vec3 p = s.p;

    // --- r and its gradient -------------------------------------------------
    // Differentiating the implicit definition of r gives
    //     dr/dx = x r^3 / D,   dr/dy = y r^3 / D,   dr/dz = z r (r^2 + a^2) / D
    real r = ks_radius(s.pos, a);
    real r2 = r * r, a2 = a * a, z2 = z * z;
    real S = r2 + a2;             // r^2 + a^2
    real D = r2 * r2 + a2 * z2;   // r^4 + a^2 z^2
    real ir = real(1) / r, iS = real(1) / S, iD = real(1) / D;
    real r3D = r2 * r * iD;       // r^3 / D
    vec3 dr = vec3{x * r3D, y * r3D, z * r * S * iD};

    // --- f = 2 r^3 / D and its gradient -------------------------------------
    // f depends on r and, through D, also directly on z:
    //     df/dr (z fixed) = 2 r^2 (3 a^2 z^2 - r^4) / D^2
    //     df/dz (r fixed) = -4 a^2 r^3 z / D^2 = -2 a^2 z f / D
    real f = real(2) * r3D;
    real df_dr = real(2) * r2 * (real(3) * a2 * z2 - r2 * r2) * iD * iD;
    real df_dz = -real(2) * a2 * z * f * iD;
    vec3 df = df_dr * dr + vec3{0, 0, df_dz};

    // --- l and dl/dr --------------------------------------------------------
    // l = ((r x + a y)/S, (r y - a x)/S, z/r). Each component depends on
    // (x, y, z) directly and through r (with dS/dr = 2 r):
    //     dl/dx^q = (direct part) + (dr/dx^q) * c,
    //     c = dl/dr = ((x - 2 r l_x)/S, (y - 2 r l_y)/S, -z/r^2),
    // with the direct parts (r/S, -a/S, 0), (a/S, r/S, 0), (0, 0, 1/r) for q = x, y, z.
    vec3 l = vec3{(r * x + a * y) * iS, (r * y - a * x) * iS, z * ir};
    vec3 c = vec3{(x - real(2) * r * l.x) * iS, (y - real(2) * r * l.y) * iS, -l.z * ir};

    // --- L = l^mu p_mu (with l^t = -1) and its gradient -----------------------
    // dL/dx^q = (dl/dx^q) . p = (direct part) . p + (dr/dx^q) (c . p): the 3x3
    // matrix dl_j/dx^q is never formed.
    real L = -pt + dot(l, p);
    real cp = dot(c, p);
    vec3 dL = vec3{(r * p.x - a * p.y) * iS + dr.x * cp,
                   (a * p.x + r * p.y) * iS + dr.y * cp,
                   p.z * ir + dr.z * cp};

    // --- Hamilton's equations -------------------------------------------------
    real fL = f * L;
    State ds;
    ds.t = -pt + fL;
    ds.pos = p - fL * l;
    ds.p = (real(0.5) * L * L) * df + fL * dL;
    return ds;
}
