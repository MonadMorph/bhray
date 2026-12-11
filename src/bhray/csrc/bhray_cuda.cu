// bhray_cuda.cu -- entry file of the GPU backend, compiled at run time by NVRTC
// through CuPy (see gpu.py). gpu.py pastes the #included files in before
// compiling, so CuPy's kernel cache sees every change to any of them.
//
// Same unity build as bhray_cpu.cpp: the physics modules below are the very
// same files the CPU backend uses, so both backends run the same per-ray
// arithmetic. Each thread traces one ray at a time; what the variants change is
// only how rays are assigned to threads, which matters because rays need very
// different numbers of steps (a few hundred to several thousand) and the 32
// threads of a warp run in lockstep: a warp is busy until its slowest ray ends.
//
//   V0 trace_naive       one thread per pixel, row-major: a warp = 32 pixels of a row
//   V1 trace_tiled       one thread per pixel, a warp = an 8x4 pixel tile
//                        (neighboring rays in 2D take more similar paths)
//   V2 trace_persistent  a fixed number of threads loop over the pixels; a lane
//                        whose ray ended takes the next pixel (lane refill)
//   V3 wavefront_*       all rays advance n steps per launch; between launches
//                        the host keeps only the rays still running (compaction)
//
// The camera and the settings of the current frame live in __constant__ memory
// (c_cam, c_tp), set by the host before each launch.

#include "kerr_schild.cpp"
#include "integrator.cpp"
#include "disk.cpp"
#include "camera.cpp"
#include "slab.cpp"
#include "geodesic.cpp"

__constant__ Camera c_cam;
__constant__ TraceParams c_tp;

// Pixel count of the current frame.
__device__ inline int n_pixels() { return c_cam.width * c_cam.height; }

extern "C" {

// sizeof of the shared structs as the GPU compiler sees them, so the host can
// check its ctypes mirrors against the device layout. out[4].
__global__ void struct_sizes(int* out)
{
    out[0] = (int)sizeof(real);
    out[1] = (int)sizeof(Camera);
    out[2] = (int)sizeof(TraceParams);
    out[3] = (int)sizeof(RayResult);
}

// --- V0: one thread per pixel, in row-major order ---------------------------
// 1D launch, any block size; thread k traces pixel k = j * width + i.
__global__ void trace_naive(RayResult* out)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_pixels()) return;
    int i = k % c_cam.width, j = k / c_cam.width;
    out[k] = trace_pixel(c_cam, c_tp, i, j);
}

// --- V1: one thread per pixel, each warp on an 8x4 tile ----------------------
// Launch with 128 threads per block (4 warps, arranged 2x2 tiles = 16x8 pixels)
// and a grid of ceil(width/16) x ceil(height/8) blocks.
__global__ void trace_tiled(RayResult* out)
{
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * 16 + (warp % 2) * 8 + lane % 8;
    int j = blockIdx.y * 8 + (warp / 2) * 4 + lane / 8;
    if (i >= c_cam.width || j >= c_cam.height) return;
    out[j * c_cam.width + i] = trace_pixel(c_cam, c_tp, i, j);
}

// --- V2: persistent threads with lane refill ---------------------------------
// Launch a fixed grid (a few blocks per SM), block size a multiple of 32.
// *counter must be 0 at launch: it is the next pixel nobody has taken yet.
//
// Every steps_per_round steps, the lanes of a warp whose rays have ended take
// new pixels together: __ballot_sync finds them, one lane reserves that many
// pixels with a single atomicAdd, and each lane gets its own pixel from its
// rank among the lanes asking. A warp stops when none of its lanes has a ray
// and the pixels have run out.
__global__ void trace_persistent(RayResult* out, int* counter, int steps_per_round)
{
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x % 32;
    int n = n_pixels();

    int pix = -1;            // pixel of this lane's current ray, -1 = none
    bool exhausted = false;  // no pixels left for this lane
    State s = State{0, vec3{0, 0, 0}, vec3{0, 0, 0}};
    real pt = 0;
    RayResult res = ray_result_init();

    while (true) {
        // 1. Refill: lanes without a ray take the next pixels.
        bool need = (pix < 0) && !exhausted;
        unsigned mask = __ballot_sync(FULL, need);
        if (mask != 0) {
            int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(counter, __popc(mask));
            base = __shfl_sync(FULL, base, leader);
            if (need) {
                int k = base + __popc(mask & ((1u << lane) - 1u));  // my rank among askers
                if (k < n) {
                    pix = k;
                    s = camera_ray(c_cam, pixel_direction(c_cam, k % c_cam.width, k / c_cam.width), pt);
                    res = ray_result_init();
                } else {
                    exhausted = true;
                }
            }
        }

        // 2. Done when no lane of the warp has a ray.
        if (__ballot_sync(FULL, pix >= 0) == 0) break;

        // 3. Advance this lane's ray by up to steps_per_round steps.
        if (pix >= 0 && !trace_advance(s, pt, c_tp, res, steps_per_round)) {
            out[pix] = res;
            pix = -1;
        }
    }
}

// --- V3: wavefront (advance all live rays n steps, then compact on the host) ---
// Per-ray storage between launches: states (7 reals each), pts, records.

// Initial ray of every pixel. 1D launch over all pixels.
__global__ void wavefront_init(real* states, real* pts, RayResult* out)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_pixels()) return;
    real pt;
    State s = camera_ray(c_cam, pixel_direction(c_cam, k % c_cam.width, k / c_cam.width), pt);
    real* v = states + 7 * k;
    v[0] = s.t;
    v[1] = s.pos.x; v[2] = s.pos.y; v[3] = s.pos.z;
    v[4] = s.p.x;   v[5] = s.p.y;   v[6] = s.p.z;
    pts[k] = pt;
    out[k] = ray_result_init();
}

// Advance the rays listed in active[0 .. n_active-1] by up to n_steps steps.
// 1D launch over n_active threads.
__global__ void wavefront_advance(int n_active, const int* active, real* states, real* pts,
                                  RayResult* out, int n_steps)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_active) return;
    int k = active[t];
    real* v = states + 7 * k;
    State s = State{v[0], vec3{v[1], v[2], v[3]}, vec3{v[4], v[5], v[6]}};
    RayResult res = out[k];

    trace_advance(s, pts[k], c_tp, res, n_steps);

    v[0] = s.t;
    v[1] = s.pos.x; v[2] = s.pos.y; v[3] = s.pos.z;
    v[4] = s.p.x;   v[5] = s.p.y;   v[6] = s.p.z;
    out[k] = res;
}

}  // extern "C"
