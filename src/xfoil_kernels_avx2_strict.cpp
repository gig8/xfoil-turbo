// Strict mode compiled for processors with AVX2. The source and the results are those of
// xfoil_kernels_base_strict.cpp. Only the registers are wider.
#define XFOIL_STRICT_COPY
#define isa_avx2 isa_avx2_strict
#define get_ops_avx2 get_ops_avx2_strict
#include "xfoil_kernels_avx2.cpp"
