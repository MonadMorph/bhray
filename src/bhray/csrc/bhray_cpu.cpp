// bhray_cpu.cpp -- entry file of the CPU backend: the way to test the physics on
// a laptop without a GPU, and later the CPU baseline of the benchmarks.
//
// The whole backend is this one translation unit: it #includes every module's
// .cpp file, so the small physics functions inline into the tracing loop.
// Built by src/bhray/build.py into build/libbhray_cpu_fp64.so (or _fp32).
// The extern "C" functions below are called from Python through ctypes (cpu.py).
// Arrays of states use the State layout: 7 reals t, x, y, z, p_x, p_y, p_z.

#include "kerr_schild.cpp"
#include "integrator.cpp"
#include "disk.cpp"
#include "camera.cpp"
#include "slab.cpp"
#include "geodesic.cpp"

#ifdef _OPENMP
#include <omp.h>
#endif

static State load_state(const real* v)
{
    return State{v[0], vec3{v[1], v[2], v[3]}, vec3{v[4], v[5], v[6]}};
}

static void store_state(const State& s, real* v)
{
    v[0] = s.t;
    v[1] = s.pos.x; v[2] = s.pos.y; v[3] = s.pos.z;
    v[4] = s.p.x;   v[5] = s.p.y;   v[6] = s.p.z;
}

extern "C" {

// --- sizes and settings, so Python can check its struct mirrors -------------
int bh_sizeof_real() { return (int)sizeof(real); }
int bh_sizeof_camera() { return (int)sizeof(Camera); }
int bh_sizeof_trace_params() { return (int)sizeof(TraceParams); }
int bh_sizeof_ray_result() { return (int)sizeof(RayResult); }

int bh_num_threads()
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// --- the slab's tables and pieces (tests) -------------------------------------
// sizes[0] = BH_N_TEMP, sizes[1] = BH_N_XYZ
void bh_slab_table_sizes(int* sizes) { sizes[0] = BH_N_TEMP; sizes[1] = BH_N_XYZ; }

// temp: BH_N_TEMP floats (T in K, log r from disk_r_in to disk_r_out); xyz: 3 * BH_N_XYZ floats
// (CIE XYZ of a blackbody, log10 T from BH_XYZ_LOG_T0 to BH_XYZ_LOG_T1). Call before tracing,
// not while a trace is running.
void bh_set_slab_tables(const float* temp, const float* xyz)
{
    for (int i = 0; i < BH_N_TEMP; i++) bh_temp_lut[i] = temp[i];
    for (int i = 0; i < 3 * BH_N_XYZ; i++) bh_xyz_lut[i] = xyz[i];
}

// The plunging-region table (slab.h): 4 * BH_N_PLUNGE floats, row-major [log r][column].
int bh_plunge_table_size() { return BH_N_PLUNGE; }
void bh_set_plunge_table(const float* tab)
{
    for (int i = 0; i < 4 * BH_N_PLUNGE; i++) bh_plunge_lut[i] = tab[i];
}
real bh_slab_gas_g(const real* s, const TraceParams* tp, real pt)
{
    State st = load_state(s);
    return slab_gas_g(st, pt, *tp, ks_radius(st.pos, tp->a));
}

// The streak table (slab.h): BH_STREAK_NU x BH_STREAK_NPSI floats, row-major [ln r][psi].
void bh_streak_table_sizes(int* sizes) { sizes[0] = BH_STREAK_NU; sizes[1] = BH_STREAK_NPSI; }
void bh_set_streak_table(const float* tab)
{
    for (int i = 0; i < BH_STREAK_NU * BH_STREAK_NPSI; i++) bh_streak_lut[i] = tab[i];
}
real bh_streak_log_flux(const TraceParams* tp, real t, real x, real y, real r)
{
    return streak_log_flux(*tp, t, x, y, r);
}

void bh_blackbody_xyz(real T, real* xyz) { blackbody_xyz(T, xyz); }
real bh_slab_temperature(const TraceParams* tp, real r) { return slab_temperature(*tp, r); }
real bh_slab_alpha(const TraceParams* tp, real r, real z) { return slab_alpha(*tp, r, z); }
real bh_slab_tau(const TraceParams* tp, real r) { return slab_tau_at(*tp, r); }
real bh_gas_g(const real* s, real pt, real a, real sense)
{
    State st = load_state(s);
    return gas_g(st, pt, a, sense, ks_radius(st.pos, a));
}

// --- single evaluations (tests, and the camera worldline later) -------------
real bh_radius(real x, real y, real z, real a) { return ks_radius(vec3{x, y, z}, a); }

real bh_hamiltonian(const real* s, real pt, real a) { return ks_hamiltonian(load_state(s), pt, a); }

void bh_rhs(const real* s, real pt, real a, real* ds) { store_state(ks_rhs(load_state(s), pt, a), ds); }

// The mirror map of one ray (geodesic.cpp: mirror_ray), in place; returns 1 if mapped
int bh_mirror_ray(real* s, real* pt, real a)
{
    State st = load_state(s);
    bool ok = mirror_ray(st, *pt, a);
    store_state(st, s);
    return ok ? 1 : 0;
}

// --- the initial ray of every pixel (tests) ---------------------------------
// states: height * width * 7, pts: height * width (row-major, row 0 at the top).
void bh_camera_rays(const Camera* cam, real* states, real* pts)
{
    for (int j = 0; j < cam->height; j++) {
        for (int i = 0; i < cam->width; i++) {
            int k = j * cam->width + i;
            State s = camera_ray(*cam, pixel_direction(*cam, i, j), pts[k]);
            store_state(s, states + 7 * k);
        }
    }
}

// --- one ray per pixel: the image ---------------------------------------------
// out: height * width records, row-major. OpenMP hands out one row at a time
// (dynamic schedule), because rows near the hole take many more steps.
void bh_trace_image(const Camera* cam, const TraceParams* tp, RayResult* out)
{
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < cam->height; j++) {
        for (int i = 0; i < cam->width; i++) {
            out[j * cam->width + i] = trace_pixel(*cam, *tp, i, j);
        }
    }
}

// --- the same image, each ray advanced in rounds of n_steps (tests) ---------
// This is the per-ray path of the GPU kernels that work in rounds (persistent
// threads, wavefront): trace_advance called repeatedly. The result must equal
// bh_trace_image's.
void bh_trace_image_rounds(const Camera* cam, const TraceParams* tp, RayResult* out, int n_steps)
{
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < cam->height; j++) {
        for (int i = 0; i < cam->width; i++) {
            real pt;
            State s = camera_ray(*cam, pixel_direction(*cam, i, j), pt);
            RayResult res = ray_result_init();
            while (trace_advance(s, pt, *tp, res, n_steps)) {
            }
            out[j * cam->width + i] = res;
        }
    }
}

// --- rays along given camera-frame directions (tests: shadow edge) ----------
// dirs: n * 3 unit vectors (forward, right, up).
void bh_trace_directions(const Camera* cam, int n, const real* dirs, const TraceParams* tp,
                         RayResult* out)
{
#pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < n; k++) {
        real pt;
        vec3 d = vec3{dirs[3 * k], dirs[3 * k + 1], dirs[3 * k + 2]};
        // (normalized here: callers pass any nonzero direction)
        State s = camera_ray(*cam, (real(1) / norm(d)) * d, pt);
        State s_end;
        out[k] = trace_ray(s, pt, *tp, s_end);
    }
}

// --- rays from given initial states (tests: conservation) -------------------
// states: n * 7, pts: n. states_end (n * 7) receives the final states; may be NULL.
void bh_trace_states(int n, const real* states, const real* pts, const TraceParams* tp,
                     RayResult* out, real* states_end)
{
#pragma omp parallel for schedule(dynamic, 16)
    for (int k = 0; k < n; k++) {
        State s_end;
        out[k] = trace_ray(load_state(states + 7 * k), pts[k], *tp, s_end);
        if (states_end) store_state(s_end, states_end + 7 * k);
    }
}

}  // extern "C"
