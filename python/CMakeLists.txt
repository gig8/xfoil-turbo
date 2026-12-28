cmake_minimum_required(VERSION 3.18)
project(xfoil_turbo_python LANGUAGES CXX)

# Use the same sources and target as a native install. Keep the destination
# relative to the isolated wheel prefix on every platform.
set(XFOIL_INSTALL_PYTHON_DIR "xfoil_turbo" CACHE STRING "Python package directory" FORCE)
set(XFOIL_BUILD_TESTS OFF CACHE BOOL "No test executables in a wheel" FORCE)
add_subdirectory(".." core)
install(FILES xfoil_turbo.py DESTINATION xfoil_turbo RENAME __init__.py)
