// cuda_host_stub.h -- lets a host C++ compiler syntax-check the CUDA source on
// machines without CUDA (tests/test_cuda_source.py).
//
// Defines the CUDA keywords away and declares (never defines) the built-in
// variables and intrinsics the kernels use. Only for -fsyntax-only checks:
// nothing here behaves like CUDA.

#pragma once
#include <cmath>
using std::acos;
using std::atan2;
using std::fabs;
using std::sqrt;

#define __host__
#define __device__
#define __global__
#define __constant__
#define __noinline__ __attribute__((noinline))   // for HD_NOINLINE (common.h)

struct bh_stub_dim3 {
    unsigned x, y, z;
};
extern bh_stub_dim3 threadIdx, blockIdx, blockDim, gridDim;

unsigned __ballot_sync(unsigned mask, int predicate);
int __shfl_sync(unsigned mask, int var, int src_lane);
int __popc(unsigned x);
int __ffs(int x);
int atomicAdd(int* address, int val);
