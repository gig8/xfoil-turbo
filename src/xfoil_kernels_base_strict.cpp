// Strict-mode copy of xfoil_kernels_base.cpp: the same source,
// following XFOIL step for step. See XFOIL_STRICT in xfoil_types.hpp.
#define XFOIL_STRICT_COPY
#define isa_base isa_base_strict
#define get_ops_base get_ops_base_strict
#include "xfoil_kernels_base.cpp"
#include "xfoil_gdes_strict.hpp"

namespace xfoil {
namespace dispatch {
const GeomOps& strict_geom() {
    namespace g = xfoil::isa_base_strict::gdes;
    static const GeomOps ops{&g::refresh, &g::pane, &g::naca, &g::exec, &g::hinge_y, &g::flap, &g::tgap, &g::lerad,
                             &g::tfac, &g::share_chord, &g::tset_factors, &g::high, &g::scal, &g::lins, &g::tran, &g::adeg, &g::arad,
                             &g::dero, &g::unit, &g::cadd_defaults, &g::cadd};
    return ops;
}
} // namespace dispatch
} // namespace xfoil
