#pragma once
// A few numbers side by side in one register, as wide as the compiler was told the processor has.
// Each operation is one rounding on each number, never fused, so the width does not change a result.
#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

#if defined(__AVX2__)
#define XFOIL_WIDE
struct Wide {
    static constexpr int N = 8;
    __m256 v;
    static Wide load(const float* p) { return {_mm256_loadu_ps(p)}; }
    static Wide all(float x) { return {_mm256_set1_ps(x)}; }
    Wide over(float x) const { return {_mm256_div_ps(v, _mm256_set1_ps(x))}; }
    void store(float* p) const { _mm256_storeu_ps(p, v); }
    Wide larger(Wide x) const { return {_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v), x.v, _CMP_GT_OQ)}; } // in size
    Wide where(Wide on) const { return {_mm256_and_ps(v, on.v)}; }
    void take(Wide m, Wide x, Wide on) { v = _mm256_sub_ps(v, _mm256_and_ps(_mm256_mul_ps(m.v, x.v), on.v)); }
    void take(Wide m, Wide x) { v = _mm256_sub_ps(v, _mm256_mul_ps(m.v, x.v)); }
};
#elif defined(__SSE2__) || defined(_M_X64)
#define XFOIL_WIDE
struct Wide {
    static constexpr int N = 4;
    __m128 v;
    static Wide load(const float* p) { return {_mm_loadu_ps(p)}; }
    static Wide all(float x) { return {_mm_set1_ps(x)}; }
    Wide over(float x) const { return {_mm_div_ps(v, _mm_set1_ps(x))}; }
    void store(float* p) const { _mm_storeu_ps(p, v); }
    Wide larger(Wide x) const { return {_mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.0f), v), x.v)}; }
    Wide where(Wide on) const { return {_mm_and_ps(v, on.v)}; }
    void take(Wide m, Wide x, Wide on) { v = _mm_sub_ps(v, _mm_and_ps(_mm_mul_ps(m.v, x.v), on.v)); }
    void take(Wide m, Wide x) { v = _mm_sub_ps(v, _mm_mul_ps(m.v, x.v)); }
};
#endif

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
