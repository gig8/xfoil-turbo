#include "../src/xfoil_inverse.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>
#include <string>

using namespace xfoil;

namespace fs = std::filesystem;

static std::string find_mit_binary() {
    std::error_code ec;
    if (const char* env_mit = std::getenv("XFOIL_MIT_BIN")) {
        if (env_mit[0] && fs::is_regular_file(env_mit, ec)) return std::string(env_mit);
    }
    fs::path def = fs::path("third_party") / "mit_win" / "xfoil.exe";
    if (fs::is_regular_file(def, ec)) return def.string();
    return "";
}

static int run_mit_script(const std::string& mit_exe, const fs::path& workdir,
                          const std::string& script, const std::string& out_log) {
    fs::path sc_path = workdir / "_mit_feat_in.txt";
    {
        std::ofstream f(sc_path);
        f << script;
    }
    fs::path prev = fs::current_path();
    std::error_code ec;
    fs::current_path(workdir, ec);
#ifdef _WIN32
    std::string cmd = "\"\"" + mit_exe + "\" < _mit_feat_in.txt > " + out_log + " 2>&1\"";
#else
    std::string cmd = "\"" + mit_exe + "\" < _mit_feat_in.txt > " + out_log + " 2>&1";
#endif
    int rc = std::system(cmd.c_str());
    fs::current_path(prev, ec);
    return rc;
}

static bool load_cp_file(const fs::path& path, std::vector<float>& xs, std::vector<float>& ys, std::vector<float>& cps) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    xs.clear(); ys.clear(); cps.clear();
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        float x, y, cp;
        if (iss >> x >> y >> cp) { xs.push_back(x); ys.push_back(y); cps.push_back(cp); }
    }
    return !xs.empty();
}

static bool load_dump_file(const fs::path& path, std::vector<std::vector<float>>& rows) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    rows.clear();
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::vector<float> r;
        float v;
        while (iss >> v) r.push_back(v);
        if (r.size() >= 8) rows.push_back(std::move(r));
    }
    return !rows.empty();
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mit_exe = find_mit_binary();
    const bool has_mit = !mit_exe.empty();
    fs::path workdir = fs::temp_directory_path() / "xfoil_turbo_verify_features";
    std::error_code ec;
    fs::create_directories(workdir, ec);
    int fails = 0;

    std::printf("verify_features mode: %s\n", has_mit ? "self-contained + live MIT xfoil diff" : "self-contained cross-platform");

    // 1. DUMP & CPWR verification (NACA 2412, Re=1e6, Ma=0.2, alpha=4)
    {
        auto afp = std::make_unique<AirfoilData>(); auto& af = *afp;
        generate_naca(af, 2412);
        ensure_airfoil_inviscid(af);
        PolarConfig cfg;
        cfg.reinf1 = 1e6f; cfg.minf1 = 0.2f; cfg.itmax = 100;
        auto stp = std::make_unique<SolverState>(); auto& st = *stp;
        init_solver_state(st, af, cfg);
        auto pt = solve_alpha(st, af, 4.0f, 100);
        fs::path turbo_cp = workdir / "_turbo_cp.dat";
        fs::path turbo_bl = workdir / "_turbo_bl.dat";
        write_cpwr_file(st, af, turbo_cp.string());
        write_dump_file(st, af, turbo_bl.string());

        std::vector<float> tx, ty, tcp;
        std::vector<std::vector<float>> trows;
        bool parsed_cp = load_cp_file(turbo_cp, tx, ty, tcp);
        bool parsed_bl = load_dump_file(turbo_bl, trows);

        float cp_max = -1e9f, cp_min = 1e9f;
        bool finite_bl = parsed_bl && trows.size() >= 170;
        for (float v : tcp) {
            if (!std::isfinite(v)) finite_bl = false;
            cp_max = std::max(cp_max, v);
            cp_min = std::min(cp_min, v);
        }
        for (const auto& r : trows) {
            if (!std::isfinite(r[3]) || !std::isfinite(r[4]) || !std::isfinite(r[5]) || r[4] < 0.0f || r[5] < 0.0f) {
                finite_bl = false;
            }
        }
        bool ok = pt.converged && parsed_cp && tcp.size() == static_cast<size_t>(af.n) && finite_bl &&
                  cp_max > 0.95f && cp_max < 1.10f && cp_min < -1.0f &&
                  std::fabs(pt.cl - 0.7313f) < 0.01f && std::fabs(pt.cd - 0.00707f) < 0.001f;

        if (has_mit) {
            fs::path mit_cp = workdir / "_mit_cp.dat";
            fs::path mit_bl = workdir / "_mit_bl.dat";
            fs::remove(mit_cp, ec);
            fs::remove(mit_bl, ec);
            std::string sc = "PLOP\nG\n\nNACA 2412\nOPER\nVISC 1e6\nMACH 0.2\nITER 100\nALFA 4.0\nCPWR _mit_cp.dat\nDUMP _mit_bl.dat\n\nQUIT\n";
            run_mit_script(mit_exe, workdir, sc, "_mit_log1.txt");
            std::vector<float> mx, my, mcp;
            std::vector<std::vector<float>> mrows;
            load_cp_file(mit_cp, mx, my, mcp);
            load_dump_file(mit_bl, mrows);
            float max_dcp = 999.0f, rms_dcp = 999.0f, max_due = 999.0f, max_dds = 999.0f, max_dth = 999.0f;
            if (tcp.size() == mcp.size() && !tcp.empty()) {
                max_dcp = 0.0f; rms_dcp = 0.0f;
                for (size_t i = 0; i < tcp.size(); ++i) {
                    float d = std::fabs(tcp[i] - mcp[i]);
                    max_dcp = std::max(max_dcp, d);
                    rms_dcp += d * d;
                }
                rms_dcp = std::sqrt(rms_dcp / tcp.size());
            }
            if (trows.size() == mrows.size() && !trows.empty()) {
                max_due = max_dds = max_dth = 0.0f;
                for (size_t i = 0; i < trows.size(); ++i) {
                    max_due = std::max(max_due, std::fabs(trows[i][3] - mrows[i][3]));
                    max_dds = std::max(max_dds, std::fabs(trows[i][4] - mrows[i][4]));
                    max_dth = std::max(max_dth, std::fabs(trows[i][5] - mrows[i][5]));
                }
            }
            ok = ok && max_dcp < 3e-3f && rms_dcp < 5e-4f && max_due < 1.5e-3f && max_dds < 1e-4f && max_dth < 1e-4f;
            std::printf("[1] DUMP & CPWR vs MIT (NACA 2412 Re=1e6 Ma=0.2 a=4): %s | pts=%zu/%zu rms|dCp|=%.6f max|dCp|=%.6f max|dUe|=%.6f max|dD*|=%.6f max|dTh|=%.6f\n",
                        ok ? "PASS" : "FAIL", trows.size(), mrows.size(), rms_dcp, max_dcp, max_due, max_dds, max_dth);
        } else {
            std::printf("[1] DUMP & CPWR self-check (NACA 2412 Re=1e6 Ma=0.2 a=4): %s | cp_pts=%zu bl_rows=%zu CL=%.4f CD=%.5f Cp=[%.3f, %.3f]\n",
                        ok ? "PASS" : "FAIL", tcp.size(), trows.size(), pt.cl, pt.cd, cp_min, cp_max);
        }
        if (!ok) ++fails;
    }

    // 2. Extended GDES (TSET thick/camber, LERA, TGAP, SCALE/NORM/ROTATE/DERO)
    {
        auto afp = std::make_unique<AirfoilData>(); auto& af = *afp;
        generate_naca(af, 2412);
        ensure_airfoil_inviscid(af);
        gdes_tset(af, 0.15f, 0.04f, true);
        ensure_airfoil_inviscid(af);
        auto gs = geopar_summary(af, false);
        PolarConfig cfg; cfg.reinf1 = 1e6f; cfg.minf1 = 0.0f;
        auto stp = std::make_unique<SolverState>(); auto& st = *stp;
        init_solver_state(st, af, cfg);
        auto pt = solve_alpha(st, af, 4.0f, 100);

        AirfoilData af2;
        generate_naca(af2, 2412);
        gdes_lerad(af2, 1.5f, 0.5f, true);
        gdes_tgap(af2, 0.005f, 0.8f, true);
        auto gs2 = geopar_summary(af2, false);

        AirfoilData af3;
        generate_naca(af3, 2412);
        auto gs0 = geopar_summary(af3, false);
        gdes_scale(af3, 2.5f, 2.5f, false);
        gdes_rotate(af3, 7.5f, false);
        gdes_dero(af3, false);
        gdes_norm(af3, true);
        auto gs3 = geopar_summary(af3, false);

        float err_rt = std::fabs(gs3.chord - 1.0f) + std::fabs(gs3.thick - gs0.thick) + std::fabs(gs3.cambr - gs0.cambr);
        bool ok = pt.converged && std::fabs(gs.thick - 0.15f) < 2e-3f && std::fabs(gs.cambr - 0.04f) < 2e-3f &&
                  gs2.radle > gs0.radle * 1.2f && err_rt < 2e-3f;
        std::printf("[2] GDES (TSET/LERA/TGAP/SCALE/ROT/DERO/NORM): %s | TSET thick=%.4f camb=%.4f CL=%.4f CD=%.5f | LERA rLE %.4f->%.4f | RT err=%.5f\n",
                    ok ? "PASS" : "FAIL", gs.thick, gs.cambr, pt.cl, pt.cd, gs0.radle, gs2.radle, err_rt);
        if (!ok) ++fails;
    }

    // 3. QDES Mixed-Inverse Design verification
    {
        AirfoilData af;
        generate_naca(af, 2412);
        ensure_airfoil_inviscid(af);
        float alpha_deg = 2.0f, alfa = alpha_deg * DTOR_F;
        std::vector<float> qspec(af.n + 2, 0.0f);
        for (int i = 1; i <= af.n; ++i)
            qspec[i] = std::cos(alfa) * af.gamu[i][0] + std::sin(alfa) * af.gamu[i][1];

        AirfoilData af_id = af;
        auto rid = qdes_mixed_inverse(af_id, alpha_deg, 0.0f, 25, 65, qspec, 10, false);
        float max_dxy_id = 0.0f;
        for (int i = 1; i <= af.n; ++i)
            max_dxy_id = std::max(max_dxy_id, std::hypot(af_id.x[i] - af.x[i], af_id.y[i] - af.y[i]));

        int iq1 = 25, iq2 = 65;
        std::vector<float> qmod = qspec;
        for (int i = iq1; i <= iq2; ++i) {
            float t = static_cast<float>(i - iq1) / static_cast<float>(iq2 - iq1);
            float bump = 0.04f * 0.5f * (1.0f - std::cos(2.0f * PI_F * t));
            qmod[i] *= (1.0f + bump);
        }
        AirfoilData af_q = af;
        auto rq = qdes_mixed_inverse(af_q, alpha_deg, 0.0f, iq1, iq2, qmod, 15, false);

        ensure_airfoil_inviscid(af_q);
        float max_qerr = 0.0f, max_disp = 0.0f;
        for (int i = iq1; i <= iq2; ++i) {
            float q_ach = std::cos(alfa) * af_q.gamu[i][0] + std::sin(alfa) * af_q.gamu[i][1];
            float fs = (af_q.s[i] - af_q.s[iq1]) / (af_q.s[iq2] - af_q.s[iq1]);
            float q_tgt = qmod[i] + rq.qdof[0] * (1.0f - fs) + rq.qdof[1] * fs;
            max_qerr = std::max(max_qerr, std::fabs(q_ach - q_tgt));
            max_disp = std::max(max_disp, std::hypot(af_q.x[i] - af.x[i], af_q.y[i] - af.y[i]));
        }
        bool ok = rid.converged && max_dxy_id < 1e-4f && rq.converged && max_qerr < 5e-4f && max_disp > 1e-3f;
        std::printf("[3] QDES Mixed-Inverse: %s | id max|dxy|=%.2e | bump conv=%d(it=%d) max|dN|=%.4f max|Q_ach-Q_tgt|=%.2e CL=%.4f\n",
                    ok ? "PASS" : "FAIL", max_dxy_id, rq.converged, rq.iters, max_disp, max_qerr, rq.cl);
        if (!ok) ++fails;
    }

    // 4. MDES Full-Inverse Conformal Mapping
    {
        AirfoilData af;
        generate_naca(af, 2412);
        ensure_airfoil_inviscid(af);
        MdesSession mdes;
        mdes.init(af, 2.0f, 0.0f);

        AirfoilData af_rt = af;
        bool rt_conv = mdes.mapgen(af_rt, 0.0, true);
        auto gs_orig = geopar_summary(af, false);
        auto gs_rt   = geopar_summary(af_rt, false);

        AirfoilData af_p = af;
        MdesSession mdes2;
        mdes2.init(af_p, 2.0f, 0.0f);
        mdes2.perturb_cn(2, 0.02, 0.01);
        bool p_conv = mdes2.mapgen(af_p, 0.0, true);
        fs::path turbo_mdes = workdir / "_turbo_mdes.dat";
        save_airfoil_file(af_p, turbo_mdes.string(), false);
        AirfoilData af_reload;
        bool reload_ok = load_airfoil_file(af_reload, turbo_mdes.string(), PanelParams{}, false);

        ensure_airfoil_inviscid(af_p);
        PolarConfig icfg; icfg.lvisc = false;
        auto st_tp = std::make_unique<SolverState>();
        init_solver_state(*st_tp, af_p, icfg);
        auto pt_t = solve_alpha(*st_tp, af_p, 2.0f, 20);

        AirfoilData af_q = af;
        MdesSession mdes3;
        mdes3.init(af_q, 2.0f, 0.0f);
        std::vector<float> qm = mdes3.qspec;
        for (int ic = 20; ic <= 100; ++ic) {
            float t = static_cast<float>(ic - 20) / 80.0f;
            qm[ic] *= (1.0f + 0.03f * 0.5f * (1.0f - std::cos(2.0f * PI_F * t)));
        }
        mdes3.cncalc(qm, false);
        bool q_conv = mdes3.mapgen(af_q, 0.1, true);
        auto gs_q = geopar_summary(af_q, false);

        bool ok = rt_conv && p_conv && q_conv && reload_ok && af_reload.n == af_p.n &&
                  std::fabs(gs_rt.thick - gs_orig.thick) < 5e-4f &&
                  std::fabs(pt_t.cl - 0.4761f) < 2e-3f &&
                  gs_q.thick > 0.08f && gs_q.thick < 0.20f;

        if (has_mit) {
            fs::path mit_mdes = workdir / "_mit_mdes.dat";
            fs::remove(mit_mdes, ec);
            std::string sc = "PLOP\nG\n\nNACA 2412\nMDES\nA 2.0\nPERT\n2 0.02 0.01\n\nPANE\nSAVE _mit_mdes.dat\nY\nQUIT\n";
            run_mit_script(mit_exe, workdir, sc, "_mit_log4.txt");
            AirfoilData af_mit;
            bool loaded_mit = load_airfoil_file(af_mit, mit_mdes.string(), PanelParams{}, false);
            float max_dxy_mit = 999.0f;
            PolarPoint pt_m{};
            if (loaded_mit && af_mit.n == af_p.n && af_mit.n > 0) {
                max_dxy_mit = 0.0f;
                for (int i = 1; i <= af_p.n; ++i)
                    max_dxy_mit = std::max(max_dxy_mit, std::hypot(af_p.x[i] - af_mit.x[i], af_p.y[i] - af_mit.y[i]));
                ensure_airfoil_inviscid(af_mit);
                auto st_mp = std::make_unique<SolverState>();
                init_solver_state(*st_mp, af_mit, icfg);
                pt_m = solve_alpha(*st_mp, af_mit, 2.0f, 20);
            }
            ok = ok && loaded_mit && max_dxy_mit < 5e-4f && std::fabs(pt_t.cl - pt_m.cl) < 1e-3f;
            std::printf("[4] MDES Conformal Full-Inverse vs MIT: %s | RT dThick=%.5f | PERT(2,0.02,0.01) vs MIT max|dxy|=%.6f CL=%.4f(MIT %.4f) | CNCALC thick=%.4f\n",
                        ok ? "PASS" : "FAIL", std::fabs(gs_rt.thick - gs_orig.thick), max_dxy_mit, pt_t.cl, pt_m.cl, gs_q.thick);
        } else {
            std::printf("[4] MDES Conformal Full-Inverse self-check: %s | RT dThick=%.5f | PERT(2,0.02,0.01) CL=%.4f | CNCALC thick=%.4f\n",
                        ok ? "PASS" : "FAIL", std::fabs(gs_rt.thick - gs_orig.thick), pt_t.cl, gs_q.thick);
        }
        if (!ok) ++fails;
    }

    std::printf("\nFeature Verification Summary: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails;
}
