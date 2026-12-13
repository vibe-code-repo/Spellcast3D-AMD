// Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
// Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
// libcudart.so.12 stand-in on ROCm: the few CUDA runtime calls Spellcast3D's Qwen server makes, forwarded to HIP.
#include <hip/hip_runtime.h>
#include <cstddef>
extern "C" {
int cudaGetDeviceCount(int* n)            { return (int)hipGetDeviceCount(n); }
int cudaSetDevice(int d)                  { return (int)hipSetDevice(d); }
int cudaDeviceReset()                     { return (int)hipDeviceReset(); }
int cudaDeviceSynchronize()               { return (int)hipDeviceSynchronize(); }
int cudaMemGetInfo(size_t* f, size_t* t)  { return (int)hipMemGetInfo(f, t); }
int cudaMalloc(void** p, size_t n)        { return (int)hipMalloc(p, n); }
int cudaFree(void* p)                     { return (int)hipFree(p); }
int cudaMallocAsync(void** p, size_t n, void* s) { return (int)hipMallocAsync(p, n, (hipStream_t)s); }
int cudaFreeAsync(void* p, void* s)       { return (int)hipFreeAsync(p, (hipStream_t)s); }
// 75 / 76: compute capability major / minor -> report 8.0 (sm_80 class) so the launcher accepts the card
int cudaDeviceGetAttribute(int* v, int attr, int dev) {
    if (attr == 75) { *v = 8; return 0; }
    if (attr == 76) { *v = 0; return 0; }
    return 0 * dev + 1;
}
}
