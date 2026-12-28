# Reporting a security issue

Use the repository's **Security → Report a vulnerability** control when available.
If it is unavailable, contact a maintainer privately through a verified project
profile and request a confidential reporting channel. Avoid posting an exploit,
contact details, confidential airfoils or access tokens in an issue.

Include the affected revision, platform, input type, observed impact and the
smallest synthetic example that reproduces it. Keep the example private until
the maintainers have agreed on a disclosure plan. There is no promised response
time or guaranteed support period for a particular release.

## Running locally

- The CLI, Python library and tests execute native code with your account's
  permissions. Build from a reviewed source tree and use an isolated project
  directory. The Python interpreter's isolated mode does not sandbox native code.
- Only load trusted libraries, GPU kernels and reference executables. Treat
  `XFOIL_TURBO_LIB`, `XFOIL_CUDA_KERNEL_PATH`, `XFOIL_MIT_BIN`, compiler
  search paths and `XFOIL_CACHE_DIR` as code inputs. Use a user-owned cache.
- Use synthetic coordinates when sharing a notebook. Remove outputs, local paths,
  machine names and environment dumps before sharing a reproduction.
