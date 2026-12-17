// slab.h -- the disk as a layer of gas, not a sheet. Definitions in slab.cpp.
//
// Why. The opaque sheet (disk.h) ends every ray at its first crossing, has no
// thickness and no outer edge but a cut. A layer of gas with an optical depth has a
// soft edge-on silhouette, fades where the gas thins out, and can be seen through.
//
// The gas. At a point (r, z) (cylindrical-like: r is the Kerr-Schild radius, z the
// height above the equatorial plane) the gas absorbs light with the coefficient (per
// unit length M, measured in the gas's own frame)
//
//     alpha(r, z) = tau(r) / (sqrt(2 pi) H(r)) exp(-z^2 / (2 H(r)^2))
//
// so that the integral of alpha over all z is tau(r): the optical depth of the layer
// seen straight on (through both sides). Toy choices (all in TraceParams):
//     H(r)   = slab_h r (r / r_in)^slab_flare              thickness
//     tau(r) = slab_tau (r / r_in)^(-slab_slope) exp(-(r / slab_taper)^4) S((r - r_in) / (slab_inner r_in))
// with S the smoothstep: 0 below r_in, 1 above, so the inner edge is not a razor.
// Beyond disk_r_out there is no gas at all.
//
// How it emits. The gas is in local thermal equilibrium at the temperature T(r) of the
// Novikov-Thorne disk (a table, built on the host: disk_model.py), the same at every
// height. Kirchhoff's law: emissivity j = alpha B(T). The absorption is gray (the same
// at all frequencies), which has a neat consequence. The transfer equation along a ray,
// in the invariant form d(I/nu^3)/d(lambda) = j/nu^2 - nu alpha (I/nu^3) (Lindquist 1966),
// is solved, going from the camera backwards along the ray, by
//
//     I_observed = sum over segments k of  w_k B(g_k T_k)  +  trans_end I_background
//     w_k = trans_{k-1} (1 - exp(-dtau_k)),     trans_k = trans_{k-1} exp(-dtau_k),
//     dtau_k = alpha_k (d lambda_k) / g_k
//
// where g_k = nu_camera / nu_emitted for the gas of the segment (as in disk.h:
// g = 1 / (p . u_gas)), and d lambda / g is the length the ray travels in the gas frame.
// So the observed light is a mixture of blackbodies at the observed temperatures g_k T_k,
// weighted by how much of each segment's light survives. The colors of blackbodies
// are a table (CIE XYZ against log T); the ray only has to add up XYZ (res.acc_*) and
// keep the transmittance (res.trans). Limits: a very opaque layer gives B(g T) of the
// first gas met (the sheet again); a thin layer gives tau B(g T).
//
// The gas moves like the circular orbits of the thin disk, u = u^t (d_t + Omega d_phi)
// with Omega = s / (r^{3/2} + s a) (s = disk_sense: +1 prograde, -1 retrograde), at every height (not a geodesic away from the plane,
// but a standard prescription), normalized to u.u = -1 at the point.
//
// The plunging region (opt-in: TraceParams::plunge_r > 0). Inside the ISCO the gas falls in on the equatorial
// geodesic with the energy E and angular momentum L of the ISCO orbit (Cunningham 1975), written in closed form
// in ingoing Kerr-Schild coordinates (regular through the event horizon; plunge_g), normalized at the point as
// above, down to plunge_r between the horizons (where P < 0 the forms without the cancellation in P + sqrt(R)).
// A table on the host (disk_model.plunge_table, log r from plunge_r to disk_r_in) gives, for the gas at r: its
// temperature, its density relative to r_in (continuity, from the disk's inflow speed at the ISCO), and how long
// ago and how far round (in turns) it crossed the ISCO, so that the streaks flow in with it (they wind into
// spirals; their sigma falls to plunge_streaks times the disk's by 0.75 r_in).
//
// Not included (yet): scattering, a frequency-dependent opacity, a vertical temperature structure.
//
// Streaks (decorative, opt-in: TraceParams::streak_amp > 0), for the look: the pattern is a free choice
// ("a dye in the flow"), its motion is not. A pattern table f(ln r, psi)
// (zero mean, unit variance, periodic in both; made on the host: streaks.py) is carried by the gas: at the
// Kerr-Schild time t of a sample, the gas at (r, phi) shows the pattern at psi = phi - Omega(r) (t - t_birth),
// with the gas's own Omega(r) (the same as in gas_g), at every height (the same pattern at every z).
// Evaluated at each sample's own t, so the light-travel delays (between the direct image and the photon-ring
// images, or the near and far side) are those of the geodesics. So that the shear does not wind the pattern up
// for ever, two layers live streak_period each, half a life apart, fade in and out with weights
// sin^2 and cos^2 of (pi age / period), and are reborn unsheared at a new random offset in the table. The
// pattern scales the flux by m = exp(sigma f - sigma^2 / 2) (lognormal: the mean flux is unchanged): the
// emitted light by m (a diluted blackbody: the colour stays that of the gas temperature T(r), only the
// brightness changes) and the density (absorption) by m^streak_density.

#ifndef BH_SLAB_H
#define BH_SLAB_H

#include "common.h"
#include "geodesic.h"

#define BH_N_TEMP 1024      // entries of the temperature table: log r from disk_r_in to disk_r_out
#define BH_N_XYZ 1024       // entries of the color table: log10 T from BH_XYZ_LOG_T0 to BH_XYZ_LOG_T1
#define BH_XYZ_LOG_T0 2.6   // 400 K: colder gas gives no visible light
#define BH_XYZ_LOG_T1 9.0
#define BH_N_PLUNGE 256     // entries of the plunging-region table: log r from plunge_r to disk_r_in, 4 columns
                            // (temperature K, density / density at r_in, delay since the ISCO M, azimuth turned turns)
#define BH_STREAK_NU 256    // streak table: rows in ln r (one period: streak_lnr) ...
#define BH_STREAK_NPSI 2048 // ... and columns in the comoving azimuth psi (one turn)

// Thickness H(r) and vertical optical depth tau(r).
HD real slab_height(const TraceParams& tp, real r);
HD real slab_tau_at(const TraceParams& tp, real r);

// Absorption coefficient at (r, z), gas frame, per unit length. Zero outside
// [disk_r_in (plunge_r with the plunging region), disk_r_out] and beyond 6 H.
HD real slab_alpha(const TraceParams& tp, real r, real z);

// Gas temperature (K) at radius r, from the tables; 0 inside disk_r_in (without the plunging region).
HD real slab_temperature(const TraceParams& tp, real r);

// CIE XYZ of a blackbody at temperature T (K), from the table (zero below 400 K).
HD void blackbody_xyz(real T, real* xyz);

// g = nu_camera / nu_emitted = 1 / (p . u_gas) for the rotating gas at the state s (r is
// its Kerr-Schild radius, computed by the caller; sense +1 prograde, -1 retrograde); 0 if
// there cannot be gas here.
HD real gas_g(const State& s, real pt, real a, real sense, real r);

// The same for the gas falling inside the ISCO on the geodesic with energy E and angular momentum L (the hole's
// azimuth).
HD real plunge_g(const State& s, real pt, real a, real E, real L, real r);

// g of the slab's gas at s: plunging inside the ISCO (with the plunging region), else rotating.
HD real slab_gas_g(const State& s, real pt, const TraceParams& tp, real r);

// Streaks: log of the flux factor m of the pattern at Kerr-Schild time t and position (x, y), radius r.
HD real streak_log_flux(const TraceParams& tp, real t, real x, real y, real r);

// One step of the ray, from s0 to s1 (length dl in the ray parameter): adds the light
// of the gas in between to res.acc_* and multiplies res.trans by the gas's transmittance.
HD void slab_segment(const State& s0, const State& s1, real dl, real pt, const TraceParams& tp,
                     RayResult& res);

#endif  // BH_SLAB_H
