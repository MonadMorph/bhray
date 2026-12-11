// camera.h -- from a pixel to the initial state of its ray. Definitions in camera.cpp.
//
// The camera is an event plus a tetrad (an orthonormal frame of the tangent
// space there): e_0 = the camera's 4-velocity u, e_1 = forward, e_2 = right,
// e_3 = up, with g(e_a, e_b) = diag(-1, 1, 1, 1). The tetrad is built on the
// host (camera.py) and passed here with its index lowered,
//     e_low[a][mu] = g_{mu nu} e_a^nu,
// because the ray's momentum is a covector p_mu.

#ifndef BH_CAMERA_H
#define BH_CAMERA_H

#include "common.h"

// Must match the ctypes mirror in cpu.py field by field.
struct Camera {
    real e_low[4][4];   // e_low[a][mu]: tetrad vector a (0 u, 1 forward, 2 right, 3 up), lowered
    real t;             // camera event: Kerr-Schild time ...
    vec3 pos;           // ... and position
    real tan_half_fov;  // tan(horizontal field of view / 2)
    int width, height;  // image size in pixels
};

// Pinhole camera: the unit direction, in the camera's frame (components along
// forward, right, up), that pixel (i, j) looks along. i = column, j = row (row 0
// at the top). Pixel centers are at (i + 0.5, j + 0.5).
HD vec3 pixel_direction(const Camera& cam, int i, int j);

// The ray seen along frame direction n (unit vector in the camera's frame).
// The arriving photon has frame momentum k = (1, -n): energy 1, moving toward
// the camera. We trace it backward in time by integrating p = -k = (-1, n):
//     p_mu = sum_a p^a e_low[a][mu]
// By construction H = 0 (the frame is orthonormal) and p . u_cam = 1.
// Returns the initial state; p_t is returned in pt.
HD State camera_ray(const Camera& cam, vec3 n, real& pt);

#endif  // BH_CAMERA_H
