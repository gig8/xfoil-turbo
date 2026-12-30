#pragma once
// Strict mode on the GPU: the CPU side. It panels the airfoils and builds the wakes with the strict CPU code, sends
// them over, and runs the stages of xfoil_cuda_strict.cuh until every sweep is done. What the GPU cannot take (more
// than 256 stations, inviscid points) goes to the strict CPU code, which gives the same bits.
#include "xfoil_cuda.hpp"
#include "xfoil_cuda_strict_abi.hpp"
#include "xfoil_cuda_quick.hpp"
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <tuple>
#include <cstddef>
#include <memory>
#include <unordered_map>

namespace xfoil {
namespace cuda_strict {

using cuda::CudaRuntime;
using cuda::CUdeviceptr;
using cuda::CUfunction;
using Results = std::vector<std::vector<PolarPoint>>;

struct Module {
    cuda::CUmodule mod = nullptr;
    CUfunction info = nullptr, math = nullptr, start = nullptr, begin = nullptr, ue = nullptr, stations = nullptr,
               solve = nullptr, end = nullptr;
    cuda::CUresult (*mem_info)(size_t*, size_t*) = nullptr;
    size_t state_bytes = 0;
    bool ready = false;
    bool quick = false; // see xfoil_cuda_quick.hpp
    std::string error;

    static bool read(const std::filesystem::path& p, std::string& out) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        out = ss.str();
        return true;
    }

    // A kept file ends with a checksum of the rest, so that one cut short or changed is compiled again.
    static bool read_kept(const std::filesystem::path& p, std::vector<char>& bin) {
        std::string all;
        uint64_t sum = 0;
        if (!read(p, all) || all.size() <= sizeof sum) return false;
        std::memcpy(&sum, all.data() + all.size() - sizeof sum, sizeof sum);
        all.resize(all.size() - sizeof sum);
        if (sum != CudaRuntime::fnv1a64(all)) return false;
        bin.assign(all.begin(), all.end());
        return true;
    }

    // Written under another name first: a second process never sees half a file.
    static void keep(const std::filesystem::path& p, const std::vector<char>& bin) {
        namespace fs = std::filesystem;
        const uint64_t sum = CudaRuntime::fnv1a64(std::string(bin.begin(), bin.end()));
        fs::path part = p;
        part += "." + std::to_string(std::random_device{}()) + ".part";
        std::error_code ec;
        std::ofstream f(part, std::ios::binary);
        f.write(bin.data(), static_cast<std::streamsize>(bin.size()));
        f.write(reinterpret_cast<const char*>(&sum), sizeof sum);
        f.close();
        if (f) fs::rename(part, p, ec);
        if (!f || ec) fs::remove(part, ec);
    }

    static bool load_nvrtc(CudaRuntime& rt) {
        if (rt.nvrtcCreateProgram) return true;
        std::vector<std::string> names;
        if (const char* lib = std::getenv("XFOIL_NVRTC_LIB")) names.push_back(lib);
#ifdef _WIN32
        const std::vector<std::string> base = {"nvrtc64_120_0.dll", "nvrtc64_130_0.dll"};
        if (const char* dir = std::getenv("XFOIL_NVRTC_DIR")) for (const auto& b : base) names.push_back(std::string(dir) + "\\" + b);
#else
        const std::vector<std::string> base = {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"};
        std::vector<std::string> dirs = {"/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"};
        if (const char* dir = std::getenv("XFOIL_NVRTC_DIR")) dirs.insert(dirs.begin(), dir);
        for (const auto& d : dirs) for (const auto& b : base) names.push_back(d + "/" + b);
#endif
        names.insert(names.end(), base.begin(), base.end());
        for (const auto& n : names) if (!rt.h_nvrtc) rt.h_nvrtc = cuda::dyn_open(n.c_str());
        if (!rt.h_nvrtc) return false;
        return CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcCreateProgram", rt.nvrtcCreateProgram)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcDestroyProgram", rt.nvrtcDestroyProgram)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcCompileProgram", rt.nvrtcCompileProgram)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetProgramLogSize", rt.nvrtcGetProgramLogSize)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetProgramLog", rt.nvrtcGetProgramLog)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetCUBINSize", rt.nvrtcGetCUBINSize)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetCUBIN", rt.nvrtcGetCUBIN)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetPTXSize", rt.nvrtcGetPTXSize)
             & CudaRuntime::load_sym(rt.h_nvrtc, "nvrtcGetPTX", rt.nvrtcGetPTX);
    }

    // Compile the kernels with the solver's own headers, or take them from the cache. The cache goes by the text of
    // every file, so an edit to any header is compiled again.
    bool compile(CudaRuntime& rt, const std::string& root, std::vector<char>& bin) {
        namespace fs = std::filesystem;
        std::vector<fs::path> dirs;
        if (const char* env = std::getenv("XFOIL_CUDA_KERNEL_PATH")) {
            dirs.push_back(fs::path(env)); dirs.push_back(fs::path(env) / "src"); dirs.push_back(fs::path(env).parent_path());
        }
        const fs::path self = cuda::get_self_module_dir();
        for (const fs::path& d : {fs::path(root), self, self.parent_path(), self.parent_path() / "share" / "xfoil-turbo"}) {
            dirs.push_back(d / "src"); dirs.push_back(d);
        }
        const std::vector<std::string> own = {
            "xfoil_cuda_std.hpp", "xfoil_types.hpp", "xfoil_math_strict.hpp", "xfoil_spline.hpp", "xfoil_linalg.hpp",
            "xfoil_panel.hpp", "xfoil_bl.hpp", "xfoil_closures_strict.hpp", "xfoil_blsys_strict.hpp", "xfoil_blsolv.hpp",
            "xfoil_march_strict.hpp", "xfoil_iterate_strict.hpp", "xfoil_solver.hpp", "xfoil_cuda_strict_abi.hpp"};
        const std::vector<std::string> library = {
            "cmath", "cstdint", "cstring", "algorithm", "memory", "string", "vector", "map", "limits"};
        std::string main;
        fs::path dir;
        for (const auto& d : dirs) if (read(d / "xfoil_cuda_strict.cuh", main)) { dir = d; break; }
        if (main.empty()) { error = "xfoil_cuda_strict.cuh not found"; return false; }
        std::vector<std::string> text(own.size() + library.size());
        std::vector<const char*> names, texts;
        std::string all = main;
        for (size_t i = 0; i < own.size(); ++i) {
            if (!read(dir / own[i], text[i])) { error = own[i] + " not found"; return false; }
            all += own[i] + text[i];
        }
        for (const auto& n : own) names.push_back(n.c_str());
        for (const auto& n : library) names.push_back(n.c_str());
        for (const auto& t : text) texts.push_back(t.c_str());

        const std::string arch = "--gpu-architecture=sm_" + std::to_string(rt.cc_major) + std::to_string(rt.cc_minor);
        const std::string lanes = "-DXFOIL_LANES=" + std::to_string(LANES), turns = "-DXFOIL_TURNS=" + std::to_string(TURNS);
        const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device", "--fmad=false", "--ftz=false",
                              "--prec-div=true", "--prec-sqrt=true", lanes.c_str(), turns.c_str()};
        for (const char* o : opts) all += o;
        char name[64];
        if (quick) all += Quick("div.rn.f32 %a,%b,%c;\nrcp.rn.f32 %a,%b;\nsqrt.rn.f32 %a,%b;").ptx;
        std::snprintf(name, sizeof name, quick ? "xfoil_quick_%016llx.ptx" : "xfoil_strict_%016llx.cubin",
                      static_cast<unsigned long long>(CudaRuntime::fnv1a64(all)));
        const fs::path folder = cuda::resolve_cubin_cache_dir(dir.parent_path()), cached = folder / name;
        // The last choice is a folder that every user of the machine shares. Nothing there is trusted or kept.
        std::error_code ec;
        const bool ours = folder != fs::temp_directory_path(ec) / "xfoil-turbo-cache";
        if (ours && read_kept(cached, bin)) return true;

        if (!load_nvrtc(rt)) { error = "NVRTC not found"; return false; }
        cuda::nvrtcProgram prog = nullptr;
        if (rt.nvrtcCreateProgram(&prog, main.c_str(), "xfoil_cuda_strict.cuh", static_cast<int>(names.size()),
                                  texts.data(), names.data()) != 0) { error = "nvrtcCreateProgram failed"; return false; }
        if (rt.nvrtcCompileProgram(prog, static_cast<int>(std::size(opts)), opts) != 0) {
            size_t n = 0;
            rt.nvrtcGetProgramLogSize(prog, &n);
            error.assign(n, '\0');
            rt.nvrtcGetProgramLog(prog, error.data());
            rt.nvrtcDestroyProgram(&prog);
            return false;
        }
        size_t n = 0;
        if (quick) { // text, which the driver compiles when it loads it
            std::string ptx;
            rt.nvrtcGetPTXSize(prog, &n);
            ptx.resize(n);
            rt.nvrtcGetPTX(prog, ptx.data());
            ptx.resize(std::strlen(ptx.c_str()));
            const Quick q(ptx);
            if (q.changed == 0) { rt.nvrtcDestroyProgram(&prog); error = "no division found to replace"; return false; }
            bin.assign(q.ptx.begin(), q.ptx.end());
            bin.push_back('\0');
        } else {
            rt.nvrtcGetCUBINSize(prog, &n);
            bin.resize(n);
            rt.nvrtcGetCUBIN(prog, bin.data());
        }
        rt.nvrtcDestroyProgram(&prog);
        if (ours) keep(cached, bin);
        return true;
    }

    bool init(CudaRuntime& rt, const std::string& root) {
        if (ready) return true;
        std::vector<char> bin;
        if (!compile(rt, root, bin)) return false;
        rt.cuCtxSetCurrent(rt.ctx);
        if (rt.cuModuleLoadDataEx(&mod, bin.data(), 0, nullptr, nullptr) != 0) { error = "the strict kernels do not load"; return false; }
        const std::pair<CUfunction*, const char*> fns[] = {{&info, "k_info"}, {&math, "k_math"}, {&start, "k_start"},
            {&begin, "k_begin"}, {&ue, "k_ue"}, {&stations, "k_stations"}, {&solve, "k_solve"}, {&end, "k_end"}};
        for (const auto& [f, name] : fns)
            if (rt.cuModuleGetFunction(f, mod, name) != 0) { error = std::string(name) + " is missing"; return false; }
        if (!CudaRuntime::load_sym(rt.h_cuda, "cuMemGetInfo_v2", mem_info)) { error = "cuMemGetInfo is missing"; return false; }

        // Both compilers must lay the shared structures out alike.
        int size[6] = {};
        CUdeviceptr d = 0;
        if (rt.cuMemAlloc_v2(&d, sizeof size) != 0) { error = "no GPU memory"; return false; }
        void* args[] = {&d};
        const bool ok = rt.cuLaunchKernel(info, 1, 1, 1, 1, 1, 1, 0, rt.stream, args, nullptr) == 0
                     && rt.cuMemcpyDtoHAsync_v2(size, d, sizeof size, rt.stream) == 0 && rt.cuStreamSynchronize(rt.stream) == 0;
        rt.cuMemFree_v2(d);
        if (!ok || size[1] != sizeof(Airfoil) || size[2] != sizeof(Wake) || size[3] != sizeof(Job)
                || size[4] != sizeof(PolarPoint) || size[5] != sizeof(Batch)) {
            error = "the CPU and the GPU disagree on a structure"; return false;
        }
        state_bytes = (static_cast<size_t>(size[0]) + 255) / 256 * 256;
        return ready = true;
    }

    static Module& instance(CudaRuntime& rt, const std::string& root, bool quick = false) {
        static Module both[2];
        Module& m = both[quick];
        m.quick = quick;
        if (!m.ready) m.init(rt, root);
        return m;
    }
};

// GPU memory for one batch, freed at the end of it.
struct Memory {
    CudaRuntime& rt;
    std::vector<CUdeviceptr> held;
    bool ok = true;
    explicit Memory(CudaRuntime& r) : rt(r) {}
    ~Memory() { for (auto p : held) rt.cuMemFree_v2(p); }
    CUdeviceptr get(size_t bytes) {
        CUdeviceptr p = 0;
        if (ok && rt.cuMemAlloc_v2(&p, std::max<size_t>(bytes, 4)) == 0) held.push_back(p); else ok = false;
        return p;
    }
    template <class T> CUdeviceptr send(const std::vector<T>& v) {
        const CUdeviceptr p = get(v.size() * sizeof(T));
        if (ok && !v.empty()) ok = rt.cuMemcpyHtoDAsync_v2(p, v.data(), v.size() * sizeof(T), rt.stream) == 0;
        return p;
    }
};

constexpr int MATRICES = 1024;
#ifndef XFOIL_MAX_SLOTS
#define XFOIL_MAX_SLOTS 65536
#endif
constexpr int MAX_SLOTS = XFOIL_MAX_SLOTS; // sweeps in progress at once, if there is memory for them

inline int wake_points(int n) { return std::min(n / 8 + 2, 36); }

inline bool fits(const AirfoilData& af, const PolarConfig& cfg) {
    return cfg.lvisc && af.n <= PANEL_MAX && af.n + wake_points(af.n) <= MAX_ROWS;
}

inline Airfoil pack(const AirfoilData& a) {
    Airfoil g{};
    g.n = a.n;
    const auto copy = [](auto& to, const auto& from) { std::memcpy(to, from, std::min(sizeof to, sizeof from)); };
    copy(g.x, a.x); copy(g.y, a.y); copy(g.xp, a.xp); copy(g.yp, a.yp); copy(g.s, a.s);
    copy(g.nx, a.nx); copy(g.ny, a.ny); copy(g.apanel, a.apanel); copy(g.gamu, a.gamu); copy(g.qinvu_air, a.qinvu_air);
    g.sle = a.sle; g.xle = a.xle; g.yle = a.yle; g.xte = a.xte; g.yte = a.yte; g.chord = a.chord;
    g.dste = a.dste; g.ante = a.ante; g.aste = a.aste; g.xcmref = a.xcmref; g.ycmref = a.ycmref; g.sharp = a.sharp;
    return g;
}

inline Wake pack(const WakeCache& w) {
    Wake g{};
    g.alpha_rad = w.alpha_rad; g.nw = w.nw; g.ld_tot = w.ld_tot;
    const auto copy = [](auto& to, const auto& from) { static_assert(sizeof to == sizeof from); std::memcpy(to, from, sizeof to); };
    copy(g.wx, w.wx); copy(g.wy, w.wy); copy(g.ws, w.ws); copy(g.wnx, w.wnx); copy(g.wny, w.wny);
    copy(g.wapanel, w.wapanel); copy(g.qinvu_wake, w.qinvu_wake);
    return g;
}

// CPU threads that solve sweeps beside the GPU. Both give the same bits, so it does not matter which one takes a sweep.
class Helpers {
public:
    Helpers(int n, std::function<void(int)> job) : work(std::move(job)) {
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { loop(); });
    }
    ~Helpers() { finish(true); }
    Helpers(const Helpers&) = delete;
    Helpers& operator=(const Helpers&) = delete;
    int  size() const { return static_cast<int>(threads.size()); }
    void add(int job) {
        { std::lock_guard<std::mutex> l(lock); waiting.push_back(job); }
        wake.notify_one();
    }
    // Sweeps to add now so that no thread runs out before this is asked again: somewhat more than were done since the
    // last time, and no more than that, since the GPU waits at the end for those that are still in the queue.
    int wanted() {
        std::lock_guard<std::mutex> l(lock);
        const int least = 2 * size();
        target = idle ? 2 * std::max(target, done) : done + done / 4;
        target = std::max(target, least);
        idle = false;
        done = 0;
        return std::max(0, target - static_cast<int>(waiting.size()));
    }
    void finish(bool drop = false) {
        { std::lock_guard<std::mutex> l(lock); if (drop) waiting.clear(); closed = true; }
        wake.notify_all();
        for (auto& t : threads) if (t.joinable()) t.join();
    }

private:
    void loop() {
        std::unique_lock<std::mutex> l(lock);
        for (;;) {
            if (waiting.empty()) idle = true;
            wake.wait(l, [this] { return closed || !waiting.empty(); });
            if (waiting.empty()) return;
            const int job = waiting.front();
            waiting.pop_front();
            l.unlock();
            work(job);
            l.lock();
            ++done;
        }
    }
    std::function<void(int)> work;
    std::mutex lock;
    std::condition_variable wake;
    std::deque<int> waiting;
    std::vector<std::thread> threads;
    bool closed = false, idle = false;
    int  target = 32, done = 0;
};

struct Trace { // tests only
    int cap = 0; // iterations to keep, see Batch::trace
    std::vector<unsigned long long> marks;
    bool timed = false;
    int on_cpu = 0; // sweeps that the CPU did beside the GPU
    double stage_ms[5] = {}; // k_begin, k_ue, k_stations, k_solve, k_end
};

// Run some of the jobs, all of which fit. False when the GPU fails: nothing is returned then.
inline bool run(CudaRuntime& rt, Module& m, const std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs,
                const std::vector<int>& which, int max_slots, int threads, bool share, Results& results, cuda::GpuBenchStats& stats,
                Trace* trace) {
    using clk = std::chrono::steady_clock;
    const auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clk::now();

    std::vector<int> slot_of(airfoils.size(), -1);
    std::vector<Airfoil> foils;
    std::vector<Job> gjobs;
    std::vector<float> alphas;
    std::vector<int> wake_of;
    struct Spec { int airfoil; float alpha_deg, waklen; };
    std::vector<Spec> specs;
    std::map<std::tuple<int, uint32_t, uint32_t>, int> known;
    int rows = 0;
    for (int j : which) {
        const PolarJob& job = jobs[j];
        const AirfoilData& af = airfoils[job.airfoil_idx];
        if (slot_of[job.airfoil_idx] < 0) {
            slot_of[job.airfoil_idx] = static_cast<int>(foils.size());
            foils.push_back(pack(af));
            rows = std::max(rows, af.n + wake_points(af.n));
        }
        gjobs.push_back({job.cfg, slot_of[job.airfoil_idx], static_cast<int>(alphas.size()), static_cast<int>(job.alphas_deg.size())});
        for (float a : job.alphas_deg) { // a wake serves every point at exactly its angle
            const auto key = std::make_tuple(job.airfoil_idx, xm::bits(a), xm::bits(job.cfg.waklen));
            const auto [it, fresh] = known.emplace(key, static_cast<int>(specs.size()));
            if (fresh) specs.push_back({job.airfoil_idx, a, job.cfg.waklen});
            alphas.push_back(a);
            wake_of.push_back(it->second);
        }
    }

    std::vector<Wake> wakes(specs.size());
    std::vector<WakeCache> caches(share ? specs.size() : 0); // the same wakes, for the CPU threads
    std::vector<size_t> at(specs.size() + 1, 0);
    for (size_t w = 0; w < specs.size(); ++w) {
        const int n = airfoils[specs[w].airfoil].n, all = n + wake_points(n);
        at[w + 1] = at[w] + static_cast<size_t>(all) * pad16(all);
    }
    std::vector<float> dij(at.back());
    const auto* ops = &dispatch::strict_ops();
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
    for (int w = 0; w < static_cast<int>(specs.size()); ++w) {
        WakeCache wc;
        ops->build_wake_cache(airfoils[specs[w].airfoil], specs[w].alpha_deg * DTOR_F, specs[w].waklen, wc);
        wakes[w] = pack(wc);
        std::copy(wc.dij.begin(), wc.dij.end(), dij.begin() + at[w]);
        if (share) caches[w] = std::move(wc);
    }
    std::vector<std::vector<int>> job_wakes(share ? jobs.size() : 0);
    if (share) for (size_t k = 0; k < which.size(); ++k) {
        const auto first = wake_of.begin() + gjobs[k].first;
        job_wakes[which[k]].assign(first, first + gjobs[k].count);
    }
    std::vector<char> on_cpu(which.size(), 0);
    Helpers helpers(share ? std::max(1, threads) : 0, [&](int k) {
        results[which[k]].clear();
        ops->solve_cpu_subset(airfoils, jobs, {which[k]}, caches, job_wakes, results, 1);
    });
    const auto hand_over = [&](int k) { on_cpu[k] = 1; helpers.add(k); };
    const auto t1 = clk::now();
    stats.cpu_prep_ms += ms(t0, t1);

    rt.cuCtxSetCurrent(rt.ctx);
    Memory mem(rt);
    const CUdeviceptr d_dij = mem.send(dij);
    for (size_t w = 0; w < wakes.size(); ++w) wakes[w].dij.p = reinterpret_cast<const float*>(static_cast<uintptr_t>(d_dij + at[w] * sizeof(float)));
    const auto ptr = [](auto* like, CUdeviceptr p) { return reinterpret_cast<decltype(like)>(static_cast<uintptr_t>(p)); };
    Batch b{};
    b.airfoils = ptr(b.airfoils, mem.send(foils));
    b.wakes    = ptr(b.wakes, mem.send(wakes));
    b.jobs     = ptr(b.jobs, mem.send(gjobs));
    b.alphas   = ptr(b.alphas, mem.send(alphas));
    b.wake_of  = ptr(b.wake_of, mem.send(wake_of));
    const CUdeviceptr d_points = mem.get(alphas.size() * sizeof(PolarPoint));
    b.points   = ptr(b.points, d_points);
    CUdeviceptr d_trace = 0;
    if (trace && trace->cap) {
        trace->marks.assign(alphas.size() * trace->cap * 4, 0);
        d_trace = mem.send(trace->marks);
        b.trace = ptr(b.trace, d_trace);
        b.trace_cap = trace->cap;
    }
    b.n_jobs = static_cast<int>(gjobs.size());
    b.ld = (rows + 2 + 31) / 32 * 32;
    b.state_bytes = static_cast<long long>(m.state_bytes);
    b.vm_floats = std::max<long long>(3ll * rows, STATION_FLOATS) * b.ld; // k_stations keeps its stations there

    // As many sweeps at once as there is free memory for, leaving some for the stacks and for others on this GPU.
    size_t free_bytes = 0, total = 0;
    m.mem_info(&free_bytes, &total);
    // A sweep needs its matrix only while it is being solved, so a thousand matrices serve them all.
    const size_t each = m.state_bytes + sizeof(Slot) + sizeof(int), matrix = b.vm_floats * sizeof(float);
    const int matrices = std::min(b.n_jobs, MATRICES);
    const size_t spare = std::min<size_t>(free_bytes, (size_t{1536} << 20) + matrices * matrix);
    int slots = static_cast<int>(std::min<size_t>((free_bytes - spare) / each, max_slots > 0 ? max_slots : MAX_SLOTS));
    slots = std::min(slots, b.n_jobs);
    if (slots < 1) return false;
    const CUdeviceptr d_slots = mem.get(slots * sizeof(Slot));
    b.slots  = ptr(b.slots, d_slots);
    b.states = ptr(b.states, mem.get(slots * m.state_bytes));
    b.vm     = ptr(b.vm, mem.get(matrices * matrix));
    std::vector<int> list(slots);
    for (int i = 0; i < slots; ++i) list[i] = i;
    const CUdeviceptr d_list = mem.send(list);
    const CUdeviceptr d_count = mem.send(std::vector<int>{0, slots});
    b.next_job = ptr(b.next_job, d_count);
    b.n_active = ptr(b.n_active, d_count + sizeof(int));
    if (!mem.ok || rt.cuStreamSynchronize(rt.stream) != 0) return false;
    const auto t2 = clk::now();
    stats.h2d_ms += ms(t1, t2);

    int n = slots;
    bool ok = true;
    const auto serial = [&](CUfunction f) { // one thread a sweep
        void* args[] = {&b, const_cast<CUdeviceptr*>(&d_list), &n};
        ok = ok && rt.cuLaunchKernel(f, (n + 4 * LANES - 1) / (4 * LANES), 1, 1, 128, 1, 1, 0, rt.stream, args, nullptr) == 0;
    };
    const auto march = [&](CUfunction f) { // two threads a sweep, in blocks of two warps for each side
        int lanes = std::clamp((n + WARPS - 1) / WARPS, 1, LANES), turns = TURNS;
        void* args[] = {&b, const_cast<CUdeviceptr*>(&d_list), &n, &lanes, &turns};
        ok = ok && rt.cuLaunchKernel(f, (n + 2 * lanes - 1) / (2 * lanes), 1, 1, 128, 1, 1, 0, rt.stream, args, nullptr) == 0;
    };
    const auto wide = [&](CUfunction f, int most) { // one block a sweep, so many at a time
        for (int i = 0; i < n; i += most) {
            CUdeviceptr part = d_list + i * sizeof(int);
            void* args[] = {&b, &part};
            ok = ok && rt.cuLaunchKernel(f, std::min(most, n - i), 1, 1, MAX_ROWS, 1, 1, 0, rt.stream, args, nullptr) == 0;
        }
    };
    serial(m.start);
    std::vector<Slot> now(slots);
    for (;;) {
        int count[2] = {}; // next_job, n_active
        ok = ok && rt.cuMemcpyDtoHAsync_v2(count, d_count, sizeof count, rt.stream) == 0
                && rt.cuStreamSynchronize(rt.stream) == 0;
        if (!ok || count[1] == 0) break;
        int& active = count[1];
        // The GPU stands still here, so sweeps can change hands: first those that wait, from the end of the list,
        // then those the GPU has furthest to go with. At the end that leaves it none of the few that take long.
        int wanted = share ? helpers.wanted() : 0;
        for (; wanted > 0 && b.n_jobs > count[0]; --wanted) hand_over(--b.n_jobs);
        const bool take = wanted > 0;
        if (take || active <= n - std::max(8, n / 8)) { // leave out the slots that have finished
            ok = rt.cuMemcpyDtoHAsync_v2(now.data(), d_slots, slots * sizeof(Slot), rt.stream) == 0 && rt.cuStreamSynchronize(rt.stream) == 0;
            if (ok && take) {
                std::vector<int> running;
                for (int i = 0; i < slots; ++i) if (now[i].active) running.push_back(i);
                if (active <= helpers.size()) wanted = active;
                wanted = std::min(wanted, static_cast<int>(running.size()));
                const auto to_go = [&](int i) { return std::make_tuple(now[i].k - gjobs[now[i].job].count, now[i].iter, i); };
                std::partial_sort(running.begin(), running.begin() + wanted, running.end(), [&](int x, int y) { return to_go(x) < to_go(y); });
                for (int i = 0; i < wanted; ++i) {
                    now[running[i]].active = false;
                    hand_over(now[running[i]].job);
                }
                active -= wanted;
                ok = rt.cuMemcpyHtoDAsync_v2(d_slots, now.data(), slots * sizeof(Slot), rt.stream) == 0
                  && rt.cuMemcpyHtoDAsync_v2(d_count + sizeof(int), &active, sizeof active, rt.stream) == 0
                  && rt.cuStreamSynchronize(rt.stream) == 0;
                if (!ok || active == 0) break;
            }
            list.clear();
            for (int i = 0; i < slots; ++i) if (now[i].active) list.push_back(i);
            n = static_cast<int>(list.size());
            ok = ok && rt.cuMemcpyHtoDAsync_v2(d_list, list.data(), list.size() * sizeof(int), rt.stream) == 0;
        }
        for (int k = 0; k < 5; ++k) {
            const auto before = clk::now();
            if (k == 0) march(m.begin);
            else if (k == 1) wide(m.ue, n);
            else if (k == 2) wide(m.stations, matrices);
            else if (k == 3) wide(m.solve, matrices);
            else serial(m.end);
            if (trace && trace->timed) {
                rt.cuStreamSynchronize(rt.stream);
                trace->stage_ms[k] += ms(before, clk::now());
            }
        }
        ++stats.gpu_steps;
    }
    const auto t3 = clk::now();
    stats.gpu_exec_ms += ms(t2, t3);
    helpers.finish(!ok);
    if (share) stats.cpu_exec_ms += ms(t1, clk::now());
    if (trace) trace->on_cpu += static_cast<int>(std::count(on_cpu.begin(), on_cpu.end(), 1));

    std::vector<PolarPoint> points(alphas.size());
    ok = ok && rt.cuMemcpyDtoHAsync_v2(points.data(), d_points, points.size() * sizeof(PolarPoint), rt.stream) == 0
            && (!d_trace || rt.cuMemcpyDtoHAsync_v2(trace->marks.data(), d_trace, trace->marks.size() * 8, rt.stream) == 0)
            && rt.cuStreamSynchronize(rt.stream) == 0;
    if (!ok) return false;
    for (size_t k = 0; k < which.size(); ++k)
        if (!on_cpu[k]) results[which[k]].assign(points.begin() + gjobs[k].first, points.begin() + gjobs[k].first + gjobs[k].count);
    stats.d2h_ms += ms(t3, clk::now()); // with the wait for the CPU threads
    ++stats.waves;
    return true;
}

// With `share` the CPU's threads work beside the GPU. Without it the GPU solves everything that fits on it.
inline Results solve_batch(const std::vector<AirfoilData>& given, const std::vector<PolarJob>& jobs, cuda::GpuBenchStats* out,
                           int max_slots, int threads, const std::string& root, bool share = false, Trace* trace = nullptr, std::string* error = nullptr) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    cuda::GpuBenchStats stats{};
    Results results(jobs.size());
    if (threads <= 0) threads = cuda::cuda_default_threads();
    const auto same = [&](const PolarJob& j) { return j.cfg.quick == jobs[0].cfg.quick; };
    if (!std::all_of(jobs.begin(), jobs.end(), same)) { // two sets of kernels, one after the other
        for (const bool quick : {false, true}) {
            std::vector<int> index;
            std::vector<PolarJob> part;
            for (int j = 0; j < static_cast<int>(jobs.size()); ++j)
                if (jobs[j].cfg.quick == quick) { index.push_back(j); part.push_back(jobs[j]); }
            cuda::GpuBenchStats s{};
            Results r = solve_batch(given, part, &s, max_slots, threads, root, share, nullptr, error);
            for (size_t k = 0; k < index.size(); ++k) results[index[k]] = std::move(r[k]);
            stats.cpu_prep_ms += s.cpu_prep_ms; stats.h2d_ms += s.h2d_ms; stats.gpu_exec_ms += s.gpu_exec_ms;
            stats.cpu_exec_ms += s.cpu_exec_ms; stats.d2h_ms += s.d2h_ms; stats.total_ms += s.total_ms;
            stats.waves += s.waves; stats.gpu_steps += s.gpu_steps;
        }
        if (out) *out = stats;
        return results;
    }

    std::vector<AirfoilData> airfoils(given.size());
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
    for (int a = 0; a < static_cast<int>(given.size()); ++a) airfoils[a] = dispatch::strict_airfoil(given[a]);
    stats.cpu_prep_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    auto& rt = CudaRuntime::instance(root);
    Module* m = rt.ready ? &Module::instance(rt, root, !jobs.empty() && jobs[0].cfg.quick) : nullptr;
    const bool gpu = m && m->ready;
    if (error && !gpu) *error = m ? m->error : rt.last_error;
    if (m && !gpu) { // there is a GPU, so say why the CPU does the work
        static std::once_flag once;
        std::call_once(once, [&] { std::fprintf(stderr, "windows-6.99 on the GPU: %s. Using the CPU, with the same results.\n", m->error.c_str()); });
    }
    std::vector<int> cpu;
    size_t budget = 0;
    if (gpu) {
        size_t total = 0;
        rt.cuCtxSetCurrent(rt.ctx);
        m->mem_info(&budget, &total);
        budget = budget * 2 / 5; // for the wakes
    }
    std::vector<int> part;
    size_t bytes = 0;
    const auto flush = [&] {
        if (!part.empty() && !run(rt, *m, airfoils, jobs, part, max_slots, threads, share, results, stats, trace)) {
            if (error) *error = "the GPU stopped";
            cpu.insert(cpu.end(), part.begin(), part.end());
        }
        part.clear();
        bytes = 0;
    };
    for (int j = 0; j < static_cast<int>(jobs.size()); ++j) {
        const AirfoilData& af = airfoils[jobs[j].airfoil_idx];
        if (!gpu || !fits(af, jobs[j].cfg)) { cpu.push_back(j); continue; }
        const size_t all = af.n + wake_points(af.n), need = all * pad16(static_cast<int>(all)) * sizeof(float) * jobs[j].alphas_deg.size();
        if (bytes + need > budget) flush();
        bytes += need;
        part.push_back(j);
    }
    flush();
    if (!cpu.empty()) {
        const auto t = clk::now();
        std::vector<PolarJob> rest;
        for (int j : cpu) rest.push_back(jobs[j]);
        auto r = dispatch::strict_ops().solve_batch_cpu(airfoils, rest, threads, true);
        for (size_t k = 0; k < cpu.size(); ++k) results[cpu[k]] = std::move(r[k]);
        stats.cpu_exec_ms += std::chrono::duration<double, std::milli>(clk::now() - t).count();
    }
    stats.total_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (out) *out = stats;
    return results;
}

} // namespace cuda_strict
} // namespace xfoil
