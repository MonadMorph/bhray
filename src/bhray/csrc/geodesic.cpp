// geodesic.cpp -- definitions for geodesic.h.
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.

#include "geodesic.h"
#include "disk.h"
#include "integrator.h"
#include "kerr_schild.h"
#include "slab.h"

HD RayResult ray_result_init()
{
    RayResult res = {RAY_RUNNING, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    return res;
}

HD int trace_step(State& s, real pt, const TraceParams& tp, RayResult& res)
{
    real a = tp.a;
    State k1 = ks_rhs(s, pt, a);
    real h = step_size(s, k1, tp.eps);
    State s_new = rk4_step(s, k1, pt, a, h);

    // 1. Numerical failure (s keeps the last good state).
    if (is_bad(s_new.pos.x) || is_bad(s_new.pos.y) || is_bad(s_new.pos.z) ||
        is_bad(s_new.p.x) || is_bad(s_new.p.y) || is_bad(s_new.p.z)) {
        res.status = RAY_BAD;
        return res.status;
    }

    // 1b. Beyond the chart: |p| grows without bound for the rays that creep toward a
    //     horizon branch the ingoing Kerr-Schild chart does not cover (the white-hole side,
    //     seen by a camera inside the horizon). They never end by themselves and finally
    //     overflow (RAY_BAD); this ends them early. KNOWN ISSUE (README): the threshold is
    //     a heuristic, and FP32 may handle these rays worse than FP64.
    real pmax = fmax(fabs(s_new.p.x), fmax(fabs(s_new.p.y), fabs(s_new.p.z)));
    if (pmax > tp.p_max) {
        s = s_new;
        res.status = RAY_BEYOND;
        return res.status;
    }

    // 2. Disk. Sheet (disk_mode 0): did the step cross the plane z = 0 inside the disk's radii?
    //    (A crossing outside [r_in, r_out] passes through; keep going.)
    if (tp.disk_on && tp.disk_mode == 1) {
        // Slab (disk_mode 1): collect the light of the gas in this step; stop if nothing more gets through.
        slab_segment(s, s_new, h, pt, tp, res);
        if (res.trans < real(2e-4)) {
            s = s_new;
            res.status = RAY_DISK;
            return res.status;
        }
    }
    if (tp.disk_on && tp.disk_mode == 0 && (s.pos.z > 0) != (s_new.pos.z > 0)) {
        State sc = locate_crossing(s, k1, pt, a, h);
        real rc = ks_radius(sc.pos, a);
        if (rc >= tp.disk_r_in && rc <= tp.disk_r_out) {
            s = sc;
            res.status = RAY_DISK;
            res.disk_r = rc;
            res.disk_phi = atan2(sc.pos.y, sc.pos.x);
            res.disk_g = disk_redshift(sc, pt, a, tp.disk_sense, rc);
            return res.status;
        }
    }

    s = s_new;

    // 3. Horizon (camera outside the hole): the ray creeps toward r_+.
    real r = ks_radius(s.pos, a);
    if (r < tp.r_stop) {
        res.status = RAY_HORIZON;
        return res.status;
    }

    // 3b. Falling (opt-in, tp.r_fall > 0): outside r_+, below r_fall and moving inward. No photon has an
    //     inner radial turning point between r_+ and the prograde photon orbit
    //     (Carter's radial potential, checked numerically), so the ray can only creep on toward r_+ (camera outside:
    //     the horizon test; inside: the past horizon, beyond the chart). The sign of dr: from
    //     |x|^2 = r^2 + a^2 - a^2 z^2 / r^2, dr ~ r^2 (x . dx) + a^2 z dz (the factor is positive).
    //     With the plunging region there is gas below r_fall: only where it is colder than 200 K (it cools inward,
    //     plunge_beta > 0), so that even blueshifted 2x it gives no visible light (blackbody_xyz: none below 400 K).
    if (r < tp.r_fall && r > real(1) + sqrt(real(1) - a * a) &&
        (tp.plunge_r <= real(0) || slab_temperature(tp, r) < real(200))) {
        State d = ks_rhs(s, pt, a);
        if (r * r * dot(s.pos, d.pos) + a * a * s.pos.z * d.pos.z < 0) {
            res.status = tp.fall_status;
            return res.status;
        }
    }

    // 4. Escape: far away and moving outward. The direction the light came
    //    from is the direction the backward ray is travelling.
    if (r > tp.r_escape) {
        State d = ks_rhs(s, pt, a);
        if (dot(s.pos, d.pos) > 0) {
            res.status = RAY_ESCAPED;
            res.sky_theta = acos(d.pos.z / norm(d.pos));
            res.sky_phi = atan2(d.pos.y, d.pos.x);
            return res.status;
        }
    }

    return RAY_RUNNING;
}

// Camera between the horizons: the backward ray moves outward to r_+. P(r_+) = E (r_+^2 + a^2) - a L_z of the
// photon (E = p_t, L_z = -p_phi of the backward ray) decides where it crosses r_+: P > 0, the horizon of our
// exterior (the ingoing chart is regular there); P < 0, the horizon of the other exterior, off the chart.
HD bool launch_beyond(const State& s, real pt, real a)
{
    real rp = real(1) + sqrt(real(1) - a * a);
    real p_phi = s.pos.x * s.p.y - s.pos.y * s.p.x;
    return pt * (rp * rp + a * a) + a * p_phi < 0;
}

// The mirror universe. Between the horizons the isometry
// Psi: (t, phi) -> (-t, -phi) of Boyer-Lindquist coordinates maps the black-hole interior to itself, keeps its future
// direction (r decreasing) and swaps the two r_+ horizons, so the two exteriors. A ray with P(r_+) < 0 comes from the
// other exterior, which the ingoing chart does not reach; its image under Psi comes from ours (P -> -P), and the
// mirror universe is defined as Psi of ours: what the image sees here, it sees there. Psi is composed with a time
// translation and a rotation (also isometries) chosen so that it fixes the camera's event: the image ray starts at the
// same t and position, only its momentum changes, and the mirror's clock and azimuth agree with ours at the camera (the
// streak pattern of the mirror disk is then in step with ours). In ingoing Kerr coordinates (v, r, theta, phi~), with
// x + iy = (r + i a) sin(theta) e^{i phi~}, dv = dt + (r^2 + a^2)/Delta dr, dphi~ = dphi + a/Delta dr, t_KS = v - r:
//     p_t -> -p_t,  p_phi -> -p_phi,  p_theta -> p_theta,  p_r -> p_r + 2 P(r) / Delta,  P(r) = (r^2 + a^2) p_t + a p_phi.
// H is unchanged (by hand; tests/test_mirror.py). In Cartesian components: J p' = J p + (2P/Delta - 2 p_t, 0, -2 p_phi),
// J the rows d(x, y, z)/d(r, theta, phi~). Double precision whatever `real` (once per ray; Delta -> 0 near the
// horizons). Returns false (ray unchanged) on the spin axis, where phi~ is undefined.
HD_NOINLINE bool mirror_ray(State& s, real& pt_io, real a_r)
{
    double a = a_r, x = s.pos.x, y = s.pos.y, z = s.pos.z, px = s.p.x, py = s.p.y, pt = pt_io;
    double rho2 = x * x + y * y + z * z - a * a;
    double r = sqrt(0.5 * (rho2 + sqrt(rho2 * rho2 + 4.0 * a * a * z * z)));
    double ct = z / r, st2 = 1.0 - ct * ct;
    if (!(st2 > 1e-12)) return false;
    double st = sqrt(st2), w = r * r + a * a;
    double c = (x * r + y * a) / (w * st), sn = (y * r - x * a) / (w * st);   // cos, sin of phi~
    double J0[3] = {st * c, st * sn, ct};                                       // d(x, y, z)/dr
    double J1[3] = {(r * c - a * sn) * ct, (r * sn + a * c) * ct, -r * st};     // d/dtheta
    double J2[3] = {-y, x, 0.0};                                                // d/dphi~
    double p_phi = x * py - y * px;
    double delta = r * r - 2.0 * r + a * a;
    double b0 = 2.0 * (w * pt + a * p_phi) / delta - 2.0 * pt, b2 = -2.0 * p_phi;
    // solve J d = (b0, 0, b2): d = (b0 J1 x J2 + b2 J0 x J1) / (J0 . J1 x J2)
    double c12[3] = {J1[1] * J2[2] - J1[2] * J2[1], J1[2] * J2[0] - J1[0] * J2[2], J1[0] * J2[1] - J1[1] * J2[0]};
    double c01[3] = {J0[1] * J1[2] - J0[2] * J1[1], J0[2] * J1[0] - J0[0] * J1[2], J0[0] * J1[1] - J0[1] * J1[0]};
    double det = J0[0] * c12[0] + J0[1] * c12[1] + J0[2] * c12[2];
    if (!(fabs(det) > 0.0)) return false;
    s.p.x = real(px + (b0 * c12[0] + b2 * c01[0]) / det);
    s.p.y = real(py + (b0 * c12[1] + b2 * c01[1]) / det);
    s.p.z = real(double(s.p.z) + (b0 * c12[2] + b2 * c01[2]) / det);
    pt_io = real(-pt);
    return true;
}

HD bool trace_advance(State& s, real& pt, const TraceParams& tp, RayResult& res, int n_steps)
{
    if (tp.launch_check && res.steps == 0 && res.status == RAY_RUNNING && res.mirrored == 0 && launch_beyond(s, pt, tp.a)) {
        if (tp.mirror && mirror_ray(s, pt, tp.a)) res.mirrored = 1;   // traced on, in our exterior
        else res.status = RAY_BEYOND;
    }
    for (int k = 0; k < n_steps && res.status == RAY_RUNNING; k++) {
        trace_step(s, pt, tp, res);
        res.steps++;
        if (res.status == RAY_RUNNING && res.steps >= tp.max_steps) res.status = RAY_MAXSTEPS;
    }
    if (res.status == RAY_RUNNING) return true;

    res.t_end = s.t;
    // Relative error: H is a difference of terms of size p_t^2 + |p|^2, which
    // grows without bound for rays creeping toward the horizon.
    res.h_err = fabs(ks_hamiltonian(s, pt, tp.a)) / (pt * pt + dot(s.p, s.p));
    return false;
}

HD RayResult trace_ray(State s, real pt, const TraceParams& tp, State& s_end)
{
    RayResult res = ray_result_init();
    trace_advance(s, pt, tp, res, tp.max_steps);
    s_end = s;
    return res;
}

HD RayResult trace_pixel(const Camera& cam, const TraceParams& tp, int i, int j)
{
    real pt;
    State s = camera_ray(cam, pixel_direction(cam, i, j), pt);
    State s_end;
    return trace_ray(s, pt, tp, s_end);
}
