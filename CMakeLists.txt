cmake_minimum_required(VERSION 3.18)
project(xfoil_turbo VERSION 1.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON) # enables GNU extensions (dladdr on glibc)

include(GNUInstallDirs)

option(XFOIL_USE_DISPATCH "Build multi-ISA CPU dispatch (AVX-512 / AVX2 / SSE2) on x86_64 GCC/Clang" ON)
option(XFOIL_USE_EMBEDDED_CUDA "Link generated src/xfoil_cuda_embedded.cpp multi-arch CUBIN/PTX table" OFF)
option(XFOIL_BUILD_TESTS "Build C++ verification binaries (verify_core, verify_features, verify_gpu)" ON)
set(XFOIL_INSTALL_PYTHON_DIR "" CACHE PATH "Optional staging directory for Python wheel packaging (installs shared lib + .cuh)")

find_package(OpenMP)
find_package(Threads REQUIRED)

# Detect x86_64 + GCC/Clang for multi-ISA dispatch
set(_XFOIL_CAN_DISPATCH OFF)
if(XFOIL_USE_DISPATCH AND (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$") AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    set(_XFOIL_CAN_DISPATCH ON)
endif()

set(_XFOIL_USE_EMBEDDED OFF)
if(XFOIL_USE_EMBEDDED_CUDA)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/xfoil_cuda_embedded.cpp")
        set(_XFOIL_USE_EMBEDDED ON)
    else()
        message(FATAL_ERROR "XFOIL_USE_EMBEDDED_CUDA=ON requires src/xfoil_cuda_embedded.cpp (run tools/gen_embedded_cuda.py first)")
    endif()
endif()

set(XFOIL_COMMON_DEFINES NDEBUG)
if(_XFOIL_CAN_DISPATCH)
    list(APPEND XFOIL_COMMON_DEFINES XFOIL_USE_DISPATCH)
endif()
if(_XFOIL_USE_EMBEDDED)
    list(APPEND XFOIL_COMMON_DEFINES XFOIL_USE_EMBEDDED_CUDA)
endif()

set(XFOIL_CORE_OBJECTS "")

if(_XFOIL_CAN_DISPATCH)
    set(_MINGW_UNALIGNED_FLAG "")
    if(MINGW)
        set(_MINGW_UNALIGNED_FLAG "-Wa,-muse-unaligned-vector-move")
    endif()

    add_library(xfoil_k_avx512 OBJECT src/xfoil_kernels_avx512.cpp)
    target_include_directories(xfoil_k_avx512 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(xfoil_k_avx512 PRIVATE ${XFOIL_COMMON_DEFINES})
    # Restrict strictly to AVX-512{F,DQ,BW,VL} + AVX2 + FMA (no BMI/BMI2/MOVBE/F16C/LZCNT) so every emitted
    # instruction is gated 1-to-1 by __builtin_cpu_supports() in src/xfoil_dispatch.cpp.
    target_compile_options(xfoil_k_avx512 PRIVATE -O3 -fvisibility=hidden -fvisibility-inlines-hidden -march=x86-64 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx2 -mfma -mno-bmi -mno-bmi2 -mno-f16c -mno-movbe -mno-lzcnt ${_MINGW_UNALIGNED_FLAG})
    set_target_properties(xfoil_k_avx512 PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_library(xfoil_k_avx2 OBJECT src/xfoil_kernels_avx2.cpp)
    target_include_directories(xfoil_k_avx2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(xfoil_k_avx2 PRIVATE ${XFOIL_COMMON_DEFINES})
    target_compile_options(xfoil_k_avx2 PRIVATE -O3 -fvisibility=hidden -fvisibility-inlines-hidden -march=x86-64 -mavx2 -mfma -mno-bmi -mno-bmi2 -mno-f16c -mno-movbe -mno-lzcnt ${_MINGW_UNALIGNED_FLAG})
    set_target_properties(xfoil_k_avx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_library(xfoil_k_base OBJECT src/xfoil_kernels_base.cpp)
    target_include_directories(xfoil_k_base PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(xfoil_k_base PRIVATE ${XFOIL_COMMON_DEFINES})
    target_compile_options(xfoil_k_base PRIVATE -O3 -march=x86-64 -mno-avx -mno-avx2 -mno-fma)
    set_target_properties(xfoil_k_base PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_library(xfoil_dispatch_obj OBJECT src/xfoil_dispatch.cpp)
    target_include_directories(xfoil_dispatch_obj PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(xfoil_dispatch_obj PRIVATE ${XFOIL_COMMON_DEFINES})
    target_compile_options(xfoil_dispatch_obj PRIVATE -O3 -march=x86-64 -mno-avx -mno-avx2 -mno-fma)
    set_target_properties(xfoil_dispatch_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)

    if(MINGW)
        target_compile_options(xfoil_k_avx512 PRIVATE -fopenmp)
        target_compile_options(xfoil_k_avx2 PRIVATE -fopenmp)
        target_compile_options(xfoil_k_base PRIVATE -fopenmp)
        target_compile_options(xfoil_dispatch_obj PRIVATE -fopenmp)
    elseif(OpenMP_CXX_FOUND)
        target_link_libraries(xfoil_k_avx512 PRIVATE OpenMP::OpenMP_CXX)
        target_link_libraries(xfoil_k_avx2 PRIVATE OpenMP::OpenMP_CXX)
        target_link_libraries(xfoil_k_base PRIVATE OpenMP::OpenMP_CXX)
        target_link_libraries(xfoil_dispatch_obj PRIVATE OpenMP::OpenMP_CXX)
    endif()

    # Baseline objects are always linked BEFORE AVX2 and AVX-512 objects (ascending ISA order)
    # so any shared COMDAT template/inline instantiation (e.g. std::vector, SolverState) resolves
    # to the baseline SSE2 copy on both ELF and PE/COFF without rewriting COMDAT symbol bindings.
    list(APPEND XFOIL_CORE_OBJECTS
        $<TARGET_OBJECTS:xfoil_dispatch_obj>
        $<TARGET_OBJECTS:xfoil_k_base>
        $<TARGET_OBJECTS:xfoil_k_avx2>
        $<TARGET_OBJECTS:xfoil_k_avx512>
    )
endif()

# Strict mode: one source for every processor and compiler. Each operation is rounded on its
# own, as in XFOIL's default x86-64 build, so no fused multiply-add. Where the CPU is chosen
# at run time it is also compiled for AVX2, which changes the speed and not the results: there the
# fused operations that the math functions ask for are single instructions.
function(_xfoil_strict_copy tgt src)
    add_library(${tgt} OBJECT ${src})
    target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(${tgt} PRIVATE ${XFOIL_COMMON_DEFINES})
    set_target_properties(${tgt} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${tgt} PRIVATE -O3 -ffp-contract=off ${ARGN})
    elseif(MSVC)
        target_compile_options(${tgt} PRIVATE /O2 /fp:precise)
    endif()
    if(MINGW)
        target_compile_options(${tgt} PRIVATE -fopenmp)
    elseif(OpenMP_CXX_FOUND)
        target_link_libraries(${tgt} PRIVATE OpenMP::OpenMP_CXX)
    endif()
endfunction()
if(_XFOIL_CAN_DISPATCH)
    _xfoil_strict_copy(xfoil_k_strict src/xfoil_kernels_base_strict.cpp -march=x86-64 -mno-avx -mno-avx2 -mno-fma)
    _xfoil_strict_copy(xfoil_k_strict_avx2 src/xfoil_kernels_avx2_strict.cpp -fvisibility=hidden -fvisibility-inlines-hidden -march=x86-64 -mavx2 -mfma ${_MINGW_UNALIGNED_FLAG})
    list(APPEND XFOIL_CORE_OBJECTS $<TARGET_OBJECTS:xfoil_k_strict> $<TARGET_OBJECTS:xfoil_k_strict_avx2>) # the baseline first, as above
else()
    _xfoil_strict_copy(xfoil_k_strict src/xfoil_kernels_base_strict.cpp)
    list(APPEND XFOIL_CORE_OBJECTS $<TARGET_OBJECTS:xfoil_k_strict>)
endif()

if(_XFOIL_USE_EMBEDDED)
    add_library(xfoil_cuda_emb OBJECT src/xfoil_cuda_embedded.cpp)
    target_include_directories(xfoil_cuda_emb PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(xfoil_cuda_emb PRIVATE ${XFOIL_COMMON_DEFINES})
    set_target_properties(xfoil_cuda_emb PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(xfoil_cuda_emb PRIVATE -O2)
        if(_XFOIL_CAN_DISPATCH)
            target_compile_options(xfoil_cuda_emb PRIVATE -march=x86-64 -mno-avx -mno-avx2 -mno-fma)
        endif()
    endif()
    list(APPEND XFOIL_CORE_OBJECTS $<TARGET_OBJECTS:xfoil_cuda_emb>)
endif()

function(_xfoil_configure_target tgt)
    target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(${tgt} PRIVATE ${XFOIL_COMMON_DEFINES})
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${tgt} PRIVATE -O3)
        if(_XFOIL_CAN_DISPATCH)
            target_compile_options(${tgt} PRIVATE -march=x86-64 -mno-avx -mno-avx2 -mno-fma)
        endif()
    elseif(MSVC)
        target_compile_options(${tgt} PRIVATE /O2)
    endif()
    if(MINGW)
        # Avoid OpenMP::OpenMP_CXX / Threads::Threads importing libgomp.dll.a, libwinpthread-1.dll, or libdl.dll;
        # compile with -fopenmp and link GNU C++/OpenMP/pthread runtimes statically for portable wheels & CLI.
        target_compile_options(${tgt} PRIVATE -fopenmp)
        target_link_options(${tgt} PRIVATE -static -static-libgcc -static-libstdc++ -fopenmp)
        target_link_libraries(${tgt} PRIVATE stdc++ gomp pthread)
    else()
        if(OpenMP_CXX_FOUND)
            target_link_libraries(${tgt} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_link_libraries(${tgt} PRIVATE Threads::Threads)
        if(UNIX)
            target_link_libraries(${tgt} PRIVATE ${CMAKE_DL_LIBS})
        endif()
    endif()
endfunction()

# Shared library: build/libxfoil_turbo.so (Linux) or build/libxfoil_turbo.dll (Windows)
add_library(xfoil_turbo_lib SHARED src/xfoil_capi.cpp ${XFOIL_CORE_OBJECTS})
_xfoil_configure_target(xfoil_turbo_lib)
set_target_properties(xfoil_turbo_lib PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "xfoil_turbo"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# CLI executable: build/xfoil_turbo or build/xfoil_turbo.exe
add_executable(xfoil_turbo src/xfoil_cli.cpp ${XFOIL_CORE_OBJECTS})
_xfoil_configure_target(xfoil_turbo)
set_target_properties(xfoil_turbo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(XFOIL_BUILD_TESTS)
    # verify_core and verify_features are header-only C++ tests (no dispatch table needed;
    # compile purely at baseline x86-64 SSE2). verify_gpu links the dispatched CUDA/CPU core.
    foreach(_test verify_core verify_features)
        add_executable(${_test} tests/${_test}.cpp)
        _xfoil_configure_target(${_test})
        set_target_properties(${_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    endforeach()
    add_executable(verify_gpu tests/verify_gpu.cpp ${XFOIL_CORE_OBJECTS})
    _xfoil_configure_target(verify_gpu)
    set_target_properties(verify_gpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

# Strict mode's GPU kernels include the solver's own headers and are compiled on first use, like the original ones.
# The same list is in src/xfoil_cuda_strict.hpp.
set(XFOIL_STRICT_CUDA_FILES)
foreach(name cuda_strict.cuh cuda_std.hpp cuda_strict_abi.hpp types.hpp math_strict.hpp spline.hpp linalg.hpp panel.hpp bl.hpp
        closures_strict.hpp blsys_strict.hpp blsolv.hpp march_strict.hpp iterate_strict.hpp solver.hpp)
    list(APPEND XFOIL_STRICT_CUDA_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/xfoil_${name}")
endforeach()

# Install layout: wheel staging installs ONLY the shared library + .cuh into XFOIL_INSTALL_PYTHON_DIR;
# standard CMake installs lib, bin, and share/xfoil-turbo/src.
if(XFOIL_INSTALL_PYTHON_DIR)
    install(TARGETS xfoil_turbo_lib
        RUNTIME DESTINATION "${XFOIL_INSTALL_PYTHON_DIR}"
        LIBRARY DESTINATION "${XFOIL_INSTALL_PYTHON_DIR}"
    )
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/xfoil_cuda_kernels.cuh" ${XFOIL_STRICT_CUDA_FILES}
        DESTINATION "${XFOIL_INSTALL_PYTHON_DIR}"
    )
else()
    install(TARGETS xfoil_turbo_lib
        RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
    install(TARGETS xfoil_turbo
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/xfoil_cuda_kernels.cuh" ${XFOIL_STRICT_CUDA_FILES}
        DESTINATION "${CMAKE_INSTALL_DATADIR}/xfoil-turbo/src"
    )
endif()
