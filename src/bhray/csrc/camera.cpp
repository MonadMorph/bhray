// camera.cpp -- definitions for camera.h.
// Not compiled on its own: #included by bhray_cpu.cpp and bhray_cuda.cu.

#include "camera.h"

HD vec3 pixel_direction(const Camera& cam, int i, int j)
{
    // Image-plane coordinates at distance 1 in front of the pinhole.
    real aspect = real(cam.height) / real(cam.width);
    real u = (real(2) * (real(i) + real(0.5)) / real(cam.width) - real(1)) * cam.tan_half_fov;
    real v = (real(1) - real(2) * (real(j) + real(0.5)) / real(cam.height)) * cam.tan_half_fov * aspect;
    vec3 n = vec3{real(1), u, v};  // (forward, right, up)
    return (real(1) / norm(n)) * n;
}

HD State camera_ray(const Camera& cam, vec3 n, real& pt)
{
    // Frame components of the backward momentum: p^a = (-1, n_forward, n_right, n_up).
    real pa[4] = {real(-1), n.x, n.y, n.z};
    real p[4] = {0, 0, 0, 0};
    for (int a = 0; a < 4; a++)
        for (int mu = 0; mu < 4; mu++)
            p[mu] += pa[a] * cam.e_low[a][mu];

    pt = p[0];
    return State{cam.t, cam.pos, vec3{p[1], p[2], p[3]}};
}
