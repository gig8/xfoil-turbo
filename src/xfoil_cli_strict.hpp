#pragma once
// The menus of MIT XFOIL 6.99 for "xfoil_turbo --strict", where its commands differ from the original ones:
// geometry (xgdes.f), top level (xfoil.f), OPER and VPAR (xoper.f). Included by xfoil_cli.cpp.

// Reads the numbers a command still needs, one line per prompt. An empty line keeps the present value.
struct Ask {
    std::istream& in;
    std::vector<float> given;
    void operator()(size_t k, float& v) {
        if (k < given.size()) { v = given[k]; return; }
        std::string line;
        if (!read_line(in, line)) return;
        auto a = parse_floats(line);
        if (!a.empty()) v = a[0];
    }
    // XFOIL's commands of n numbers take them all from the command line or prompt for every one
    void all_or_none(size_t n) { if (given.size() < n) given.clear(); }
};

void not_recognized(const std::string& cmd) {
    std::printf(" %-4s command not recognized.  Type a \"?\" for list\n", cmd.substr(0, 4).c_str());
}

struct StrictSession {
    const xfoil::dispatch::GeomOps& g = xfoil::dispatch::strict_geom();
    bool normalize = false; // NORM: normalize airfoils as they are loaded
    bool same = true;       // buffer and current airfoil agree
    PolarAccum polar;       // stays open between visits to OPER

    // EXEC. The boundary layers stay when the number of points does.
    void exec(AirfoilData& af, SolverState& st, bool& dirty) {
        const int n = af.n;
        if (!g.exec(af)) {
            std::printf(" Buffer airfoil has %d points, and at most %d can be set. Current airfoil is unchanged. Try PANE.\n", af.nb, IQX - 5);
            return;
        }
        af.ends_shared = af.chord_shared = false;
        if (n != af.nb) st.lblini = false;
        same = true;
        dirty = true;
        std::printf(" Current airfoil nodes set from buffer airfoil nodes (%4d )\n", af.n);
    }
    void pane(AirfoilData& af, const PanelParams& pp, SolverState& st, bool& dirty) {
        if (af.nb < 2) return;
        g.pane(af, pp);
        af.ends_shared = af.chord_shared = false;
        st.lblini = false;
        same = false;
        dirty = true;
    }

    void save(const AirfoilData& af, const std::string& file, bool with_name) {
        FILE* f = std::fopen(file.c_str(), "w");
        if (!f) { std::printf(" Bad filename.\n Current airfoil not saved.\n"); return; }
        if (with_name) std::fprintf(f, "%s\n", af.name.c_str());
        for (int k = 1; k <= af.n; ++k) {
            const int i = af.lclock ? af.n + 1 - k : k;
            std::fprintf(f, " %12.6f%12.6f\n", af.x[i], af.y[i]);
        }
        std::fclose(f);
    }

    // Top level. Returns false for a command that the common code handles.
    bool top(std::istream& in, const std::string& cmd, const std::string& rest, AirfoilData& af, PanelParams& pp,
             SolverState& st, bool& dirty) {
        const std::string c = cmd.substr(0, 4);
        std::string file = rest, line;
        if (!dirty && !af.ends_shared && st.n == af.n) { af.xte = st.xte; af.yte = st.yte; } // XYWAKE sets them again
        if ((c == "LOAD" || c == "SAVE" || c == "PSAV") && file.empty() && read_line(in, line)) file = trim(line);
        if (c == "LOAD") {
            auto t = std::make_unique<AirfoilData>();
            if (!load_airfoil_file(*t, file, pp, false)) {
                std::fprintf(stderr, "Failed to load: %s\n", file.c_str());
                return true;
            }
            af.name = t->name;
            af.nb = t->nb;
            std::copy(t->xb, t->xb + t->nb + 1, af.xb);
            std::copy(t->yb, t->yb + t->nb + 1, af.yb);
            af.lclock = t->lclock;
            af.naca = 0;
            af.xbf = af.ybf = 0.0f;
            af.lbflap = false;
            if (normalize) g.unit(af);
            g.refresh(af);
            exec(af, st, dirty);
            std::printf("Loaded %s (N=%d)\n", af.name.c_str(), af.nb);
        } else if (c == "NACA") {
            float id = 0.0f;
            Ask ask{in, parse_floats(rest)};
            ask(0, id);
            if (id <= 0.0f) { ask.given.clear(); ask(0, id); }
            const int digits = static_cast<int>(id);
            if (digits > 9999 && digits / 100 % 10 != 0) { // XFOIL has only the five series 210 to 250
                std::printf(" Illegal 5-digit designation\n First three digits must be 210, 220, ... 250\n");
            } else if (g.naca(af, digits, pp)) {
                af.ends_shared = af.chord_shared = false;
                st.lblini = false;
                same = false;
                dirty = true;
                af.lclock = false;
                std::printf("Generated %s (N=%d)\n", af.name.c_str(), af.n);
            } else {
                std::fprintf(stderr, "Invalid NACA code: %s\n", rest.c_str());
            }
        } else if (c == "SAVE" || c == "PSAV") {
            save(af, file, c == "SAVE");
        } else if (c == "NORM") {
            normalize = !normalize;
            std::printf(normalize ? " Loaded airfoil will  be normalized\n" : " Loaded airfoil won't be normalized\n");
        } else if (c == "PANE") {
            pane(af, pp, st, dirty);
        } else if (c == "PCOP") {
            exec(af, st, dirty);
        } else if (c == "PPAR") {
            ppar(in, af, pp, st, dirty);
        } else if (c == "XYCM") {
            Ask ask{in, parse_floats(rest)};
            ask.all_or_none(2);
            ask(0, af.xcmref);
            ask(1, af.ycmref);
            st.xcmref = af.xcmref;
            st.ycmref = af.ycmref;
        } else if (c == "GDES") {
            gdes(in, af, st, dirty);
        } else {
            return false;
        }
        return true;
    }

    void ppar(std::istream& in, AirfoilData& af, PanelParams& pp, SolverState& st, bool& dirty) {
        std::string line, cmd, rest;
        bool changed = false;
        if (af.nb <= 1) return;
        while (read_line(in, line)) {
            if (!split_cmd(line, cmd, rest)) {
                if (!changed) return;
                pane(af, pp, st, dirty); // the first empty line panels again, the next one leaves
                changed = false;
                continue;
            }
            Ask ask{in, parse_floats(rest)};
            auto two = [&](float& a, float& b) { ask.all_or_none(2); ask(0, a); ask(1, b); };
            if (cmd == "N") {
                float n = static_cast<float>(pp.npan);
                ask(0, n);
                pp.npan = std::min(static_cast<int>(n), IQX - 6);
            }
            else if (cmd == "P")  ask(0, pp.cvpar);
            else if (cmd == "T")  ask(0, pp.cterat);
            else if (cmd == "R")  ask(0, pp.ctrrat);
            else if (cmd == "XT") two(pp.xsref1, pp.xsref2);
            else if (cmd == "XB") two(pp.xpref1, pp.xpref2);
            else { std::printf(" ***  Input not recognized  ***\n"); continue; }
            changed = true;
        }
    }

    void gdes(std::istream& in, AirfoilData& af, SolverState& st, bool& dirty) {
        std::string line, cmd, rest;
        while (read_line(in, line)) {
            if (!split_cmd(line, cmd, rest)) {
                if (!same) std::printf("\n Buffer airfoil is not identical to current airfoil\n");
                return;
            }
            const std::string c = cmd.substr(0, 4);
            if (c == "EXEC" || c == "X") { exec(af, st, dirty); continue; }
            if (af.nb < 3) { std::printf(" No airfoil loaded.\n"); continue; }
            Ask ask{in, parse_floats(rest)};
            float a = 0.0f, b = 0.0f, d = 0.0f;
            bool edited = true;
            if (c == "FLAP" || c == "F") {
                if (ask.given.size() < 2) ask.given.clear();
                a = b = -999.0f;
                ask(0, a);
                ask(1, b);
                if (b == 999.0f) {
                    float rel = 0.5f;
                    ask(9, rel);
                    b = g.hinge_y(af, a, rel);
                }
                ask(2, d);
                if (!g.flap(af, a, b, d)) { std::printf(" Too many points. Airfoil unchanged.\n"); continue; }
            } else if (c == "TGAP") {
                b = 1.0f;
                ask(0, a); ask(1, b);
                g.tgap(af, a, b);
            } else if (c == "LERA") {
                a = b = 1.0f;
                ask(0, a); ask(1, b);
                g.lerad(af, a, b);
            } else if (c == "TFAC") {
                a = b = 1.0f;
                ask(0, a); ask(1, b);
                g.share_chord(af, true);
                g.tfac(af, a, b);
            } else if (c == "TSET" || c == "HIGH") {
                a = b = 999.0f;
                ask(0, a); ask(1, b);
                if (c == "HIGH") {
                    g.share_chord(af, false);
                    g.high(af, a, b);
                } else {
                    float tf, cf;
                    g.tset_factors(af, a, b, tf, cf);
                    if (std::fabs(tf) > 100.0f || std::fabs(cf) > 100.0f) { // camber asked of a symmetric airfoil, mostly
                        std::printf("\n Implied scaling factors are:%13.2f x thickness\n %40.2f x camber\n Apply scaling factors? y/n>\n", tf, cf);
                        char answer = 0;
                        while (answer != 'Y' && answer != 'N' && read_line(in, line)) answer = trim(line).empty() ? 0 : upper_str(trim(line))[0];
                        if (answer != 'Y') continue;
                    }
                    g.share_chord(af, true);
                    g.tfac(af, tf, cf);
                }
            } else if (c == "SCAL" || c == "S") {
                a = 1.0f;
                ask(0, a);
                float x = a, y = a;
                if (a == 0.0f) { // separate factors for x and y
                    x = y = 1.0f;
                    if (ask.given.size() < 3) ask.given.clear();
                    ask(1, x); ask(2, y);
                }
                g.scal(af, x, y);
            } else if (c == "LINS") {
                float v[4] = {0.0f, 1.0f, 1.0f, 1.0f};
                while (ask.given.size() < 4 && read_line(in, line)) {
                    auto more = parse_floats(line);
                    ask.given.insert(ask.given.end(), more.begin(), more.end());
                }
                for (int k = 0; k < 4 && k < static_cast<int>(ask.given.size()); ++k) v[k] = ask.given[k];
                if (std::fabs(v[0] - v[2]) < 1.0e-5f) { std::printf(" x/c locations 1 and 2 must be different\n"); continue; }
                g.share_chord(af, false);
                g.lins(af, v[0], v[1], v[2], v[3]);
            } else if (c == "TRAN" || c == "T") {
                ask(0, a); ask(1, b);
                g.tran(af, a, b);
            } else if (c == "ADEG" || c == "ARAD") {
                ask(0, a);
                if (c == "ADEG") g.adeg(af, a);
                else g.arad(af, a);
            } else if (c == "DERO") {
                g.share_chord(af, false);
                std::printf("\nRotating buffer airfoil by %8.3f deg.\n", g.dero(af));
            } else if (c == "UNIT") {
                g.unit(af);
            } else if (c == "CADD") {
                float ispl = 1.0f;
                g.cadd_defaults(af, a, b, d);
                ask(0, a); ask(1, ispl);
                // XFOIL reads the line once as whole numbers, and gets none when one of them has a fraction
                for (float v : ask.given) if (ask.given.size() >= 2 && v != std::trunc(v)) ispl = 0.0f;
                if (ask.given.size() >= 4) {
                    b = ask.given[2]; d = ask.given[3];
                } else if (read_line(in, line)) {
                    auto v = parse_floats(line);
                    if (v.size() > 0) b = v[0];
                    if (v.size() > 1) d = v[1];
                }
                std::printf(" Number of points added: %d\n", g.cadd(af, a, static_cast<int>(ispl), b, d));
            } else {
                not_recognized(cmd);
                edited = false;
            }
            if (edited) same = false;
        }
    }

    // VPAR
    void vpar(std::istream& in, PolarConfig& cfg, SolverState& st) {
        std::string line, cmd, rest;
        while (read_line(in, line)) {
            if (!split_cmd(line, cmd, rest)) return;
            const std::string c = cmd.substr(0, 4);
            Ask ask{in, parse_floats(rest)};
            auto two = [&](float& a, float& b) { ask.all_or_none(2); ask(0, a); ask(1, b); };
            auto& p = st.bl.par;
            const bool fixed = c == "XTR" || c == "N" || c == "LAG" || c == "GB" || c == "CTR" || c == "REST";
            if (fixed && polar.active && cfg.lvisc) { midstream(); continue; }
            if (c == "XTR") {
                two(cfg.xstrip[0], cfg.xstrip[1]);
                st.xstrip[0] = cfg.xstrip[0]; st.xstrip[1] = cfg.xstrip[1];
                st.lvconv = false;
            } else if (c == "N") {
                ask(0, cfg.acrit[0]);
                cfg.acrit[1] = st.acrit[0] = st.acrit[1] = cfg.acrit[0];
                st.lvconv = false;
            } else if (c == "VACC") {
                ask(0, cfg.vaccel);
                st.vaccel = cfg.vaccel;
            } else if (c == "INIT") {
                init(st);
            } else if (c == "LAG") {
                two(p.sccon, p.duxcon);
            } else if (c == "GB") {
                two(p.gacon, p.gbcon);
                p.ctcon = 0.5f / (p.gacon * p.gacon * p.gbcon);
            } else if (c == "CTR") {
                two(p.ctrcon, p.ctrcex);
            } else if (c == "REST") {
                p.reset();
            } else if (c == "SHOW" || c == "?") {
                std::printf(" Xtr/c = %8.4f top, %8.4f bottom\n Ncrit = %8.2f\n Vacc  = %8.4f\n"
                            " Klag  = %8.4f  Uxwt   = %8.2f\n A     = %8.4f  B      = %8.4f  KCt = %8.5f\n CtiniK= %8.4f  CtiniX = %8.4f\n",
                            st.xstrip[0], st.xstrip[1], st.acrit[0], st.vaccel, p.sccon, p.duxcon, p.gacon, p.gbcon, p.ctcon, p.ctrcon, p.ctrcex);
            } else {
                not_recognized(cmd);
            }
        }
    }

    static void init(SolverState& st) { // a toggle in XFOIL: on a fresh start it says the layers are already set
        st.lblini = !st.lblini;
        if (!st.lblini) st.lipan = false;
        std::printf(st.lblini ? " BLs are assumed to be initialized\n" : " BLs will be initialized on next point\n");
    }
    static void midstream() {
        std::printf("\n * Polar is being accumulated.\n * Cannot change its parameters in midstream.\n");
    }

    // OPER settings. Returns false for a command that the common code handles, with its full name in cmd.
    bool oper(std::istream& in, std::string& cmd, const std::string& rest, PolarConfig& cfg, SolverState& st) {
        std::string c = cmd.substr(0, 4);
        if (c == "V") c = "VISC";
        if (c == "R") c = "RE";
        if (c == "M") c = "MACH";
        if (c == "T") c = "TYPE";
        if (c == "A") c = "ALFA";
        if (c == "C") c = "CL";
        if (c == "AS") c = "ASEQ";
        if (c == "CS") c = "CSEQ";
        if (c == "P") c = "PACC";
        cmd = c;
        Ask ask{in, parse_floats(rest)};
        const bool fixed = c == "VISC" || c == "MACH" || c == "TYPE" || (c == "RE" && cfg.lvisc);
        if (fixed && polar.active) { midstream(); return true; }
        if (c == "VISC") { // a toggle, whatever number follows
            st.lvisc = cfg.lvisc = !cfg.lvisc;
            if (cfg.lvisc && (!ask.given.empty() || cfg.reinf1 == 0.0f)) ask(0, cfg.reinf1);
            st.reinf1 = cfg.reinf1;
        } else if (c == "RE") {
            ask(0, cfg.reinf1);
            st.reinf1 = cfg.reinf1;
        } else if (c == "MACH") {
            float m = cfg.minf1;
            ask(0, m);
            while (m >= 1.0f) {
                std::printf(" Supersonic freestream not allowed\n");
                ask.given.clear();
                m = cfg.minf1;
                ask(0, m);
            }
            st.minf1 = cfg.minf1 = m;
        } else if (c == "TYPE") {
            float t = 0.0f;
            while (t < 1.0f || t >= 4.0f) {
                if (ask.given.empty() && in.eof()) return true;
                ask(0, t);
                ask.given.clear();
            }
            st.retyp = cfg.retyp = static_cast<int>(t);
            st.matyp = cfg.matyp = cfg.retyp == 2 ? 2 : 1;
        } else if (c == "ITER") {
            float n = static_cast<float>(cfg.itmax);
            ask(0, n);
            while (n < 1.0f && !in.eof()) { // asks again until the limit makes sense
                ask.given.clear();
                ask(0, n);
            }
            if (n >= 1.0f) cfg.itmax = static_cast<int>(n);
            return true;
        } else if (c == "WAK") {
            ask(0, cfg.waklen);
            st.waklen = cfg.waklen;
            return true;
        } else if (c == "DAMP") {
            st.idamp = cfg.idamp = cfg.idamp == 0 ? 1 : 0;
            std::printf(cfg.idamp ? " Modified amplification used\n" : " Original amplification used\n");
            return true;
        } else if (c == "INIT") {
            init(st);
            return true;
        } else if (c == "VPAR") {
            vpar(in, cfg, st);
            return true;
        } else {
            return false;
        }
        st.lvconv = false;
        return true;
    }
};
