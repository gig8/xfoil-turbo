#pragma once
// The few names of the C++ standard library that the shared solver headers use, for NVRTC, which has no library.
// The loader passes empty files for <cmath> and the rest.
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

namespace std {
__device__ __forceinline__ float sqrt(float x) { return ::sqrtf(x); }
__device__ __forceinline__ float fabs(float x) { return ::fabsf(x); }
__device__ __forceinline__ float copysign(float x, float y) { return ::copysignf(x, y); }
template <class T> __device__ __forceinline__ const T& min(const T& a, const T& b) { return b < a ? b : a; }
template <class T> __device__ __forceinline__ const T& max(const T& a, const T& b) { return a < b ? b : a; }
template <class T> __device__ __forceinline__ void swap(T& a, T& b) { T c = a; a = b; b = c; }
// The CPU calls glibc here: the number if one of the two is a NaN
__device__ __forceinline__ float fmin(float a, float b) { return ::fminf(a, b); }
__device__ __forceinline__ float fmax(float a, float b) { return ::fmaxf(a, b); }
__device__ __forceinline__ void* memcpy(void* to, const void* from, size_t n) { return ::memcpy(to, from, n); }
__device__ __forceinline__ void* memset(void* to, int v, size_t n) { return ::memset(to, v, n); }

template <class T> struct numeric_limits;
template <> struct numeric_limits<float> {
    __device__ __forceinline__ static float quiet_NaN() { return __int_as_float(0x7fc00000); }
};
} // namespace std
