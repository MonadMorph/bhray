// slab.cpp -- definitions for slab.h.
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.

#include "slab.h"
#include "geodesic.h"
#include "kerr_schild.h"

// The two tables are filled by the host (CPU: bh_set_slab_tables; GPU: gpu.py writes
// these variables). Single precision is enough for colors and temperatures.
BH_TABLE float bh_temp_lut[BH_N_TEMP];
BH_TABLE float bh_xyz_lut[3 * BH_N_XYZ];
BH_TABLE float bh_streak_lut[BH_STREAK_NU * BH_STREAK_NPSI];   // streaks (slab.h), row-major [ln r][psi]
BH_TABLE float bh_plunge_lut[4 * BH_N_PLUNGE];                 // the plunging region (slab.h)

// Linear interpolation in a table of n entries; x in [0, 1] spans the whole table.
HD real table_lerp(const float* tab, int n, real x, int stride, int comp)
{
    real f = x * real(n - 1);
    int i = (int)f;
    if (i < 0) i = 0;
    if (i > n - 2) i = n - 2;
    real w = f - real(i);
    return (real(1) - w) * real(tab[stride * i + comp]) + w * real(tab[stride * (i + 1) + comp]);
}

HD real slab_height(const TraceParams& tp, real r)
{
    real h = tp.slab_h * r;
    if (tp.slab_flare != real(0)) h *= pow(r / tp.disk_r_in, tp.slab_flare);
    return h;
}

// The plunging region (slab.h): is there plunging gas at r, and where r is in its table.
HD bool in_plunge(const TraceParams& tp, real r) { return tp.plunge_r > real(0) && r < tp.disk_r_in; }

HD real plunge_x(const TraceParams& tp, real r)
{
    real x = log(r / tp.plunge_r) / log(tp.disk_r_in / tp.plunge_r);
    return fmin(real(1), fmax(real(0), x));
}

// Inner end of the gas: plunge_r with the plunging region, else disk_r_in.
HD real gas_r_lo(const TraceParams& tp) { return tp.plunge_r > real(0) ? tp.plunge_r : tp.disk_r_in; }

// tau(r) without the inner edge: the power law and the outer taper.
HD real slab_tau_disk(const TraceParams& tp, real r)
{
    real x = r / tp.slab_taper;
    real x2 = x * x;
    return tp.slab_tau * pow(r / tp.disk_r_in, -tp.slab_slope) * exp(-x2 * x2);
}

HD real slab_tau_at(const TraceParams& tp, real r)
{
    if (in_plunge(tp, r))   // the plunging gas: the optical depth at r_in times its density ratio (continuity)
        return slab_tau_disk(tp, tp.disk_r_in) * table_lerp(bh_plunge_lut, BH_N_PLUNGE, plunge_x(tp, r), 4, 1);
    real tau = slab_tau_disk(tp, r);
    if (tp.plunge_r > real(0)) return tau;   // the gas goes on inside the ISCO: no inner edge
    // soft inner edge: smoothstep from 0 at r_in to 1 at r_in (1 + slab_inner)
    real s = real(1);
    if (tp.slab_inner > real(0)) s = (r - tp.disk_r_in) / (tp.slab_inner * tp.disk_r_in);
    else if (r < tp.disk_r_in) s = real(0);
    s = fmin(real(1), fmax(real(0), s));
    return tau * s * s * (real(3) - real(2) * s);
}

HD real slab_alpha(const TraceParams& tp, real r, real z)
{
    if (r < gas_r_lo(tp) || r > tp.disk_r_out) return real(0);
    real H = slab_height(tp, r);
    real q = z / H;
    if (fabs(q) > real(6)) return real(0);
    const real inv_sqrt_2pi = real(0.3989422804014327);
    return slab_tau_at(tp, r) * inv_sqrt_2pi / H * exp(real(-0.5) * q * q);
}

HD real slab_temperature(const TraceParams& tp, real r)
{
    if (in_plunge(tp, r)) return table_lerp(bh_plunge_lut, BH_N_PLUNGE, plunge_x(tp, r), 4, 0);
    if (!(r > tp.disk_r_in)) return real(0);
    real x = log(r / tp.disk_r_in) / log(tp.disk_r_out / tp.disk_r_in);
    if (x > real(1)) x = real(1);
    return table_lerp(bh_temp_lut, BH_N_TEMP, x, 1, 0);
}

HD void blackbody_xyz(real T, real* xyz)
{
    xyz[0] = xyz[1] = xyz[2] = real(0);
    real lt = log(T) * real(0.4342944819032518);  // log10 T
    if (!(lt > real(BH_XYZ_LOG_T0))) return;      // too cold (also catches T <= 0 and NaN)
    real x = (lt - real(BH_XYZ_LOG_T0)) / real(BH_XYZ_LOG_T1 - BH_XYZ_LOG_T0);
    if (x > real(1)) x = real(1);
    for (int c = 0; c < 3; c++) xyz[c] = table_lerp(bh_xyz_lut, BH_N_XYZ, x, 3, c);
}

HD real gas_g(const State& s, real pt, real a, real sense, real r)
{
    // The gas 4-velocity is u = u^t v with v = (1, -Omega y, Omega x, 0): the Kerr-Schild
    // components of d_t + Omega d_phi. Its norm g(v, v) = -1 + Omega^2 (x^2 + y^2) + f (l.v)^2,
    // with l.v = 1 + Omega (x l_y - y l_x), fixes u^t = 1 / sqrt(-g(v, v)).
    real omega = sense / (r * sqrt(r) + sense * a);
    real x = s.pos.x, y = s.pos.y;
    real rr, f;
    vec3 l;
    ks_f_and_l(s.pos, a, rr, f, l);
    real lv = real(1) + omega * (x * l.y - y * l.x);
    real gvv = -real(1) + omega * omega * (x * x + y * y) + f * lv * lv;
    if (!(gvv < real(-1e-6))) return real(0);  // gas cannot rotate this way here
    real ut = real(1) / sqrt(-gvv);
    real pu = ut * (pt + omega * (x * s.p.y - y * s.p.x));  // p . u
    if (!(pu > real(0))) return real(0);
    return real(1) / pu;
}

HD real plunge_g(const State& s, real pt, real a, real E, real L, real r)
{
    // Boyer-Lindquist, equatorial, Q = 0 (Sigma = r^2): with P = E (r^2 + a^2) - a L, K = r^2 + (L - a E)^2,
    // Delta = r^2 - 2r + a^2 and R = P^2 - Delta K,
    //     r^2 u^r = -sqrt(R),  r^2 u^t = -a (a E - L) + (r^2 + a^2) P / Delta,  r^2 u^phi = -(a E - L) + a P / Delta.
    // Ingoing Kerr-Schild: u^t_KS = u^t + 2 r u^r / Delta, u^phi_KS = u^phi + a u^r / Delta; the 1/Delta parts
    // combine into the regular forms below (rationalized: no 0/0 at the horizon).
    real r2 = r * r, a2 = a * a, S = r2 + a2;
    real P = E * S - a * L;
    real K = r2 + (L - a * E) * (L - a * E);
    real R = fmax(P * P - (r2 - real(2) * r + a2) * K, real(0));
    real sR = sqrt(R);
    real ur = -sR / r2;
    real ut, uph;
    if (P >= real(0)) {   // outside the horizons and down to where P changes sign (between them, prograde)
        ut = (-a * (a * E - L) + (P * P * (S + real(2) * r) + real(4) * r2 * K) / (S * P + real(2) * r * sR)) / r2;
        uph = (-(a * E - L) + a * K / (P + sR)) / r2;
    } else {              // P < 0 (between the horizons): the same values without the cancellation in P + sqrt(R)
        real D = r2 - real(2) * r + a2;   // < 0 here
        ut = (-a * (a * E - L) + (S * P - real(2) * r * sR) / D) / r2;
        uph = (-(a * E - L) + a * (P - sR) / D) / r2;
    }
    // Cartesian: x + i y = (r + i a) e^{i phi} sin(theta), so d/dr = (r x + a y, r y - a x) / S, d/dphi = (-y, x).
    real x = s.pos.x, y = s.pos.y;
    real vx = ((r * x + a * y) / S * ur - y * uph) / ut;   // coordinate velocity dx/dt, dy/dt
    real vy = ((r * y - a * x) / S * ur + x * uph) / ut;
    real rr, f;
    vec3 l;
    ks_f_and_l(s.pos, a, rr, f, l);
    real lv = real(1) + vx * l.x + vy * l.y;
    real gvv = -real(1) + vx * vx + vy * vy + f * lv * lv;    // normalized at the point, as for the rotating gas
    if (!(gvv < real(-1e-9))) return real(0);
    real pu = (pt + vx * s.p.x + vy * s.p.y) / sqrt(-gvv);   // p . u
    if (!(pu > real(0))) return real(0);
    return real(1) / pu;
}

HD real slab_gas_g(const State& s, real pt, const TraceParams& tp, real r)
{
    if (in_plunge(tp, r)) return plunge_g(s, pt, tp.a, tp.plunge_e, tp.plunge_l, r);
    return gas_g(s, pt, tp.a, tp.disk_sense, r);
}

// The streaks (slab.h).
// A 32-bit integer hash (Wellons' lowbias32): the random offset of each layer's life.
HD unsigned int streak_hash(unsigned int x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Bilinear interpolation in the streak table, periodic in both directions; u, v in table periods.
HD real streak_lookup(real u, real v)
{
    real fu = (u - floor(u)) * real(BH_STREAK_NU);
    real fv = (v - floor(v)) * real(BH_STREAK_NPSI);
    int i0 = (int)fu, j0 = (int)fv;
    if (i0 > BH_STREAK_NU - 1) i0 = BH_STREAK_NU - 1;   // u - floor(u) can round to 1
    if (j0 > BH_STREAK_NPSI - 1) j0 = BH_STREAK_NPSI - 1;
    real wu = fu - real(i0), wv = fv - real(j0);
    int i1 = (i0 + 1 == BH_STREAK_NU) ? 0 : i0 + 1;
    int j1 = (j0 + 1 == BH_STREAK_NPSI) ? 0 : j0 + 1;
    const float* row0 = bh_streak_lut + i0 * BH_STREAK_NPSI;
    const float* row1 = bh_streak_lut + i1 * BH_STREAK_NPSI;
    real a0 = (real(1) - wv) * real(row0[j0]) + wv * real(row0[j1]);
    real a1 = (real(1) - wv) * real(row1[j0]) + wv * real(row1[j1]);
    return (real(1) - wu) * a0 + wu * a1;
}

HD real streak_log_flux(const TraceParams& tp, real t, real x, real y, real r)
{
    const real inv_2pi = real(0.15915494309189535);
    real amp = tp.streak_amp;
    if (tp.streak_grow != real(0)) {          // stronger outward: the outer disk breaks up into knots
        real q = r / tp.slab_taper;
        amp *= real(1) + tp.streak_grow * q * q;
    }
    real phi = atan2(y, x) * inv_2pi;                                    // azimuth in turns
    if (in_plunge(tp, r)) {                   // plunging gas: the pattern at the ISCO when and where it crossed,
        real s = (r / tp.disk_r_in - real(0.75)) * real(4);           // fainter: sigma times plunge_streaks below
        s = fmin(real(1), fmax(real(0), s));                          // 0.75 r_in (smoothstep from 1 at r_in)
        amp *= tp.plunge_streaks + (real(1) - tp.plunge_streaks) * s * s * (real(3) - real(2) * s);
        real xp = plunge_x(tp, r);
        t -= table_lerp(bh_plunge_lut, BH_N_PLUNGE, xp, 4, 2);
        phi -= table_lerp(bh_plunge_lut, BH_N_PLUNGE, xp, 4, 3);
        r = tp.disk_r_in;
    }
    real omega = tp.disk_sense / (r * sqrt(r) + tp.disk_sense * tp.a);   // the gas's Omega(r), as in gas_g
    real u = log(r) / tp.streak_lnr;                                     // radius in table periods
    real c = (t + tp.streak_t0) / tp.streak_period;                      // time in layer lives
    real f = real(0), w2 = real(0);
    for (int k = 0; k < 2; k++) {
        real ck = c + real(0.5) * real(k);    // layer k is half a life behind layer 0
        real n = floor(ck);                   // which life: born at t_birth = (n - k/2) * period
        real age = ck - n;                    // (t - t_birth) / period, in [0, 1)
        real sw = sin(real(3.141592653589793) * age);
        real w = sw * sw;                     // 0 at birth and at death; w_0 + w_1 = 1
        unsigned int h = streak_hash((unsigned int)(int)n * 2u + (unsigned int)k);
        real du = real(h & 0xffffu) * real(1.0 / 65536.0);
        real dv = real(h >> 16) * real(1.0 / 65536.0);
        // the gas now at phi was at phi - Omega (t - t_birth) when this layer was born
        real v = phi - omega * age * tp.streak_period * inv_2pi + dv;
        f += w * streak_lookup(u + du, v);
        w2 += w * w;
    }
    f *= real(1) / sqrt(w2);                  // unit variance again (w2 = sin^4 + cos^4 >= 1/2)
    return amp * f - real(0.5) * amp * amp;
}

// The exact optical depth of a step.
// Phi(q1) - Phi(q0) for the unit normal distribution Phi, with erfc on the side away from zero so that two points
// far out on the same side do not cancel.
HD real gauss_mass(real q0, real q1)
{
    const real c = real(0.7071067811865476);  // 1 / sqrt(2)
    if (q0 > real(0) && q1 > real(0)) return real(0.5) * (erfc(c * q0) - erfc(c * q1));
    if (q0 < real(0) && q1 < real(0)) return real(0.5) * (erfc(-c * q1) - erfc(-c * q0));
    return real(0.5) * (erf(c * q1) - erf(c * q0));
}

// erfcinv(y) for y in (0, 1], so >= 0: Giles' single-precision erfinv (Giles 2012), written with
// (1 - x)(1 + x) = y (2 - y) for x = 1 - y so that small y keeps its precision. Checked against SciPy for
// 1e-9 <= y <= 1: relative error below 1.2e-4 (about 1e-7 for y > 1e-6), q off by less than 1e-3. Only the place of
// the emission inside a step depends on it, not the optical depth.
HD real erfcinv_pos(real y)
{
    real w = -log(y * (real(2) - y));
    real p;
    if (w < real(5)) {
        w = w - real(2.5);
        p = real(2.81022636e-08);
        p = real(3.43273939e-07) + p * w;
        p = real(-3.5233877e-06) + p * w;
        p = real(-4.39150654e-06) + p * w;
        p = real(0.00021858087) + p * w;
        p = real(-0.00125372503) + p * w;
        p = real(-0.00417768164) + p * w;
        p = real(0.246640727) + p * w;
        p = real(1.50140941) + p * w;
    } else {
        w = sqrt(w) - real(3);
        p = real(-0.000200214257);
        p = real(0.000100950558) + p * w;
        p = real(0.00134934322) + p * w;
        p = real(-0.00367342844) + p * w;
        p = real(0.00573950773) + p * w;
        p = real(-0.0076224613) + p * w;
        p = real(0.00943887047) + p * w;
        p = real(1.00167406) + p * w;
        p = real(2.83297682) + p * w;
    }
    return p * (real(1) - y);
}

// The q (height in units of H) at which Phi(q) - Phi(q0) = m (m signed, toward q1), through the upper or the
// lower tail, whichever is smaller (no cancellation).
HD real gauss_point(real q0, real m)
{
    const real c = real(0.7071067811865476);
    real upper = real(0.5) * erfc(c * q0) - m;      // 1 - Phi(q)
    real lower = real(0.5) * erfc(-c * q0) + m;     // Phi(q)
    const real tiny = real(1e-9);                    // q up to 6.1 (the gas ends at 6 H); erfcinv_pos holds to here
    if (upper < lower) return real(1.4142135623730951) * erfcinv_pos(fmax(real(2) * upper, tiny));
    return -real(1.4142135623730951) * erfcinv_pos(fmax(real(2) * lower, tiny));
}

// The light and the transmittance of the gas in one step, given the optical depth dtau of the step and the
// state e where it is emitted (r_e its radius).
HD void slab_emit(const State& e, real r_e, real dtau, real pt, const TraceParams& tp, RayResult& res)
{
    real g = slab_gas_g(e, pt, tp, r_e);
    if (!(g > real(0))) return;
    real T = slab_temperature(tp, r_e);
    real lum = real(1);                   // streaks: brightness factor (the colour stays that of T)
    if (tp.streak_amp > real(0)) {        // streaks: the pattern at this sample's own time e.t
        real lm = streak_log_flux(tp, e.t, e.pos.x, e.pos.y, r_e);
        dtau *= exp(tp.streak_density * lm);
        lum = exp(lm);
    }
    dtau /= g;                            // the length in the gas frame is dl / g
    real w = -expm1(-dtau) * res.trans * lum;   // light of this step that reaches the camera
    if (T > real(0)) {
        real xyz[3];
        blackbody_xyz(g * T, xyz);        // the camera sees a blackbody at g T
        res.acc_x += w * xyz[0];
        res.acc_y += w * xyz[1];
        res.acc_z += w * xyz[2];
    }
    res.trans *= exp(-dtau);
}

// tp.slab_exact = 1. Over one step the ray is the chord from s0 to s1: z is linear in the ray parameter, while r
// changes by about eps r, so tau(r) and H(r) are taken at the midpoint. The optical depth (in the ray parameter;
// divided by g in slab_emit) is then exact:
//     int alpha dl = tau(r) / H dl (Phi(q1) - Phi(q0)) / (q1 - q0),     q = z / H,
// whatever the step's length against H. Used where the step is long against H (|dq| >= 1/4); shorter steps keep
// the midpoint rule. The light is emitted at the point of the chord where the optical depth
// counted from the camera's end (s0) reaches the median of the light that gets out of the step,
//     tau_m = -ln((1 + exp(-D)) / 2)      (D / 2 for a thin step, ln 2 for an opaque one),
// so an opaque layer shows its surface, not the middle of whichever step crossed it.
HD void slab_segment_exact(const State& s0, const State& s1, real dl, real pt, const TraceParams& tp,
                           RayResult& res)
{
    State m = State{real(0.5) * (s0.t + s1.t), real(0.5) * (s0.pos + s1.pos), real(0.5) * (s0.p + s1.p)};
    real r = ks_radius(m.pos, tp.a);
    if (r < gas_r_lo(tp) || r > tp.disk_r_out) return;
    real H = slab_height(tp, r);
    real q0 = s0.pos.z / H, q1 = s1.pos.z / H;
    if ((q0 > real(6) && q1 > real(6)) || (q0 < real(-6) && q1 < real(-6))) return;  // no gas on this step
    real tau = slab_tau_at(tp, r);
    if (!(tau > real(0))) return;
    real dq = q1 - q0;
    if (fabs(dq) < real(0.25)) {
        // a short step against H: the midpoint rule, as accurate as the old method with its cap (|dq| <= 1/4,
        // relative error about dq^2 / 24 per step) and cheaper than the erf (measured 2026-12-03: the erf on
        // every step cost 17 % on the default disk, H/r = 0.05, for an image change below 0.1 of an 8-bit level)
        real qm = real(0.5) * (q0 + q1);
        real D = tau / H * dl * real(0.3989422804014327) * exp(real(-0.5) * qm * qm);
        if (!(D > real(1e-12) * dl)) return;   // the old test, on the absorption per unit length (not on D: rays
                                               // with a huge |p| take tiny steps dl but meet the gas with g << 1)
        slab_emit(m, r, D, pt, tp, res);
        return;
    }
    real mass = gauss_mass(q0, q1);       // same sign as dq
    real D = tau / H * dl * mass / dq;
    if (!(D > real(1e-12) * dl)) return;
    real tau_m = -log1p(real(0.5) * expm1(-D));     // = -ln((1 + e^-D) / 2), no cancellation for small D
    real u = (gauss_point(q0, mass * (tau_m / D)) - q0) / dq;   // fraction of the step, from s0
    u = fmin(real(1), fmax(real(0), u));
    State e = State{s0.t + u * (s1.t - s0.t), s0.pos + u * (s1.pos - s0.pos), s0.p + u * (s1.p - s0.p)};
    slab_emit(e, ks_radius(e.pos, tp.a), D, pt, tp, res);
}

HD void slab_segment(const State& s0, const State& s1, real dl, real pt, const TraceParams& tp,
                     RayResult& res)
{
    if (tp.slab_exact) {
        // With streaks, a long step through the gas samples the pattern once and aliases it
        // (ripples at eps 0.02; the lanes are about 0.025 in ln r wide). Split such a step into sub-chords of at most
        // slab_sample r, each with its exact optical depth and its own sample of the pattern, T and g: finer emission
        // sampling without more RK4 work. Steps away from the gas cost one radius, as before.
        int n = 1;
        if (tp.streak_amp > real(0) && tp.slab_sample > real(0)) {
            vec3 mid = real(0.5) * (s0.pos + s1.pos);
            real r = ks_radius(mid, tp.a);
            if (r < gas_r_lo(tp) || r > tp.disk_r_out) return;
            real lim = real(6) * slab_height(tp, r);
            if ((s0.pos.z > lim && s1.pos.z > lim) || (s0.pos.z < -lim && s1.pos.z < -lim)) return;   // no gas
            real len = norm(s1.pos - s0.pos);
            real k = ceil(len / (tp.slab_sample * r));
            n = k > real(16) ? 16 : (k < real(1) ? 1 : (int)k);
        }
        if (n == 1) {
            slab_segment_exact(s0, s1, dl, pt, tp, res);
            return;
        }
        real inv = real(1) / real(n);
        State a = s0;
        for (int k = 1; k <= n; k++) {
            real f = real(k) * inv;
            State b = State{s0.t + f * (s1.t - s0.t), s0.pos + f * (s1.pos - s0.pos), s0.p + f * (s1.p - s0.p)};
            slab_segment_exact(a, b, dl * inv, pt, tp, res);
            a = b;
        }
        return;
    }
    // tp.slab_exact = 0, the midpoint rule: the gas is sampled in the middle of the step (needs eps <= slab_h / 4).
    State m = State{real(0.5) * (s0.t + s1.t), real(0.5) * (s0.pos + s1.pos), real(0.5) * (s0.p + s1.p)};
    real r = ks_radius(m.pos, tp.a);
    real alpha = slab_alpha(tp, r, m.pos.z);
    if (!(alpha > real(1e-12))) return;
    real g = slab_gas_g(m, pt, tp, r);
    if (!(g > real(0))) return;
    real T = slab_temperature(tp, r);
    real lum = real(1);                   // streaks: brightness factor (the colour stays that of T)
    if (tp.streak_amp > real(0)) {        // streaks: the pattern at this sample's own time m.t
        real lm = streak_log_flux(tp, m.t, m.pos.x, m.pos.y, r);
        alpha *= exp(tp.streak_density * lm);
        lum = exp(lm);
    }
    real dtau = alpha * dl / g;           // optical depth of the segment (length in the gas frame: dl / g)
    real w = -expm1(-dtau) * res.trans * lum;   // light of this segment that reaches the camera
    if (T > real(0)) {
        real xyz[3];
        blackbody_xyz(g * T, xyz);        // the camera sees a blackbody at g T
        res.acc_x += w * xyz[0];
        res.acc_y += w * xyz[1];
        res.acc_z += w * xyz[2];
    }
    res.trans *= exp(-dtau);
}
