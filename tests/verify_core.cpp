#include "../src/xfoil_solver.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <omp.h>

using namespace xfoil;

static void print_case(const std::string& name, const std::vector<PolarPoint>& pts) {
    std::cout << "CASE " << name << " " << pts.size() << "\n";
    std::cout << std::fixed;
    for (const auto& p : pts) {
        std::cout << (p.converged ? "1 " : "0 ")
                  << std::setprecision(4) << p.alpha_deg << " "
                  << std::setprecision(6) << p.cl << " "
                  << std::setprecision(6) << p.cd << " "
                  << std::setprecision(6) << p.cdp << " "
                  << std::setprecision(6) << p.cm << " "
                  << std::setprecision(6) << p.top_xtr << " "
                  << std::setprecision(6) << p.bot_xtr << " "
                  << p.iters << "\n";
    }
}

static std::vector<PolarPoint> run_pos_neg(AirfoilData& af, const PolarConfig& cfg,
                                           float a_pos_start, float a_pos_end, float a_pos_step,
                                           float a_neg_start, float a_neg_end, float a_neg_step) {
    ensure_airfoil_inviscid(af);
    std::vector<PolarPoint> res;
    {
        auto st = std::make_unique<SolverState>();
        init_solver_state(*st, af, cfg);
        for (float a = a_pos_start; a <= a_pos_end + 1e-4f; a += a_pos_step) {
            res.push_back(solve_alpha(*st, af, a, cfg.itmax));
        }
    }
    if (a_neg_step < 0.0f) {
        auto st = std::make_unique<SolverState>();
        init_solver_state(*st, af, cfg);
        for (float a = a_neg_start; a >= a_neg_end - 1e-4f; a += a_neg_step) {
            res.push_back(solve_alpha(*st, af, a, cfg.itmax));
        }
    }
    return res;
}

int main() {
#if defined(__SSE__) && defined(__SSE3__)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. NACA 0012 Re=1e6 M=0
    {
        AirfoilData af; generate_naca(af, 12);
        PolarConfig cfg; cfg.reinf1 = 1e6f; cfg.minf1 = 0.0f; cfg.itmax = 100;
        print_case("naca0012_re1e6_m0", run_pos_neg(af, cfg, 0, 14, 1, -1, -4, -1));
    }
    // 2. NACA 2412 Re=3e5 M=0
    {
        AirfoilData af; generate_naca(af, 2412);
        PolarConfig cfg; cfg.reinf1 = 3e5f; cfg.minf1 = 0.0f; cfg.itmax = 100;
        print_case("naca2412_re3e5_m0", run_pos_neg(af, cfg, 0, 14, 1, -1, -4, -1));
    }
    // 3. NACA 4415 Re=5e5 M=0.35
    {
        AirfoilData af; generate_naca(af, 4415);
        PolarConfig cfg; cfg.reinf1 = 5e5f; cfg.minf1 = 0.35f; cfg.itmax = 100;
        print_case("naca4415_re5e5_m035", run_pos_neg(af, cfg, 0, 12, 1, -1, -4, -1));
    }
    // 4. NACA 23012 Re=3e6 M=0.50
    {
        AirfoilData af; generate_naca(af, 23012);
        PolarConfig cfg; cfg.reinf1 = 3e6f; cfg.minf1 = 0.50f; cfg.itmax = 100;
        print_case("naca23012_re3e6_m050", run_pos_neg(af, cfg, 0, 10, 1, -1, -2, -1));
    }
    // 5. NACA 0012 forced XTR=0.1, Ncrit=5
    {
        AirfoilData af; generate_naca(af, 12);
        PolarConfig cfg; cfg.reinf1 = 5e5f; cfg.minf1 = 0.1f; cfg.itmax = 100;
        cfg.xstrip[0] = 0.1f; cfg.xstrip[1] = 0.1f;
        cfg.acrit[0] = 5.0f;  cfg.acrit[1] = 5.0f;
        print_case("naca0012_xtr01_ncrit5", run_pos_neg(af, cfg, 0, 10, 2, 0, 0, 0));
    }
    // 6. NACA 2412 Type 2 Re=5e5 M=0.2
    {
        AirfoilData af; generate_naca(af, 2412);
        PolarConfig cfg; cfg.reinf1 = 5e5f; cfg.minf1 = 0.2f; cfg.retyp = 2; cfg.matyp = 2; cfg.itmax = 100;
        print_case("naca2412_type2_m02", run_pos_neg(af, cfg, 2, 10, 2, 0, 0, 0));
    }
    // 7. NACA 2412 CSEQ 0.2..1.2 step 0.2
    {
        AirfoilData af; generate_naca(af, 2412);
        ensure_airfoil_inviscid(af);
        PolarConfig cfg; cfg.reinf1 = 1e6f; cfg.minf1 = 0.0f; cfg.itmax = 100;
        SolverState st; init_solver_state(st, af, cfg);
        std::vector<PolarPoint> pts;
        for (float cl = 0.2f; cl <= 1.201f; cl += 0.2f) {
            pts.push_back(solve_cl(st, af, cl, cfg.itmax));
        }
        print_case("naca2412_cseq_re1e6", pts);
    }
    // 8. NACA 0012 FLAP 0.75 0.0 10 deg
    {
        AirfoilData af; generate_naca(af, 12);
        gdes_flap(af, 0.75f, 0.0f, 10.0f, true);
        PolarConfig cfg; cfg.reinf1 = 1e6f; cfg.minf1 = 0.0f; cfg.itmax = 100;
        print_case("naca0012_flap10_re1e6", run_pos_neg(af, cfg, 0, 8, 2, -2, -2, -2));
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cerr << "All 8 gold cases (1-thread C++ AVX-512 BLSOLV) elapsed: " << ms << " ms\n";
    return 0;
}
