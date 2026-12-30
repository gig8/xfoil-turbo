#pragma once
// The "windows-6.99-fast" mode. The kernels are compiled as for "windows-6.99", and then every division, reciprocal and
// square root in the compiler's output (PTX) is replaced by an approximate one with corrections. For numbers of ordinary
// size the result is the correctly rounded one. Where a divisor, a quotient or a remainder leaves the range of float,
// it can be NaN or off in the last digit, and nothing reports it. Such numbers come up in points that do not converge.
#include <cstring>
#include <string>

namespace xfoil {
namespace cuda_strict {

struct Quick {
    std::string ptx;
    int changed = 0;

    explicit Quick(const std::string& from) {
        ptx.reserve(from.size() + from.size() / 4);
        for (size_t at = 0; at < from.size();) {
            size_t end = from.find('\n', at);
            if (end == std::string::npos) end = from.size();
            line(from.substr(at, end - at));
            ptx += '\n';
            at = end + 1;
        }
    }

private:
    // `op %d, a, b;` with nothing before it but spaces
    static bool parse(const std::string& s, const char* op, int n, std::string* arg) {
        size_t at = s.find_first_not_of(" \t");
        const size_t len = std::strlen(op);
        if (at == std::string::npos || s.compare(at, len, op) != 0) return false;
        at += len;
        for (int i = 0; i < n; ++i) {
            at = s.find_first_not_of(" \t", at);
            const size_t to = at == std::string::npos ? at : s.find(i + 1 < n ? ',' : ';', at);
            if (to == std::string::npos) return false;
            arg[i] = s.substr(at, to - at);
            at = to + 1;
        }
        return s.find_first_not_of(" \t\r", at) == std::string::npos;
    }

    void line(const std::string& s) {
        std::string a[3];
        // y = 1/b, corrected once, is the rounded reciprocal
        const auto reciprocal = [](const std::string& b) {
            return " neg.f32 nb," + b + "; rcp.approx.ftz.f32 y0," + b + "; fma.rn.f32 e,nb,y0,0f3F800000; fma.rn.f32 y,y0,e,y0;";
        };
        if (parse(s, "div.rn.f32", 3, a) && a[2][0] == '%') {
            // q0 = a y, and then the remainder a - b q0, which is exact, corrects it
            ptx += "{ .reg .f32 nb,y0,e,y,q0,r,q;" + reciprocal(a[2]) + " mul.rn.f32 q0," + a[1] + ",y; fma.rn.f32 r,nb,q0,"
                 + a[1] + "; fma.rn.f32 q,r,y,q0; mov.f32 " + a[0] + ",q; }";
        } else if (parse(s, "rcp.rn.f32", 2, a) && a[1][0] == '%') {
            ptx += "{ .reg .f32 nb,y0,e,y;" + reciprocal(a[1]) + " mov.f32 " + a[0] + ",y; }";
        } else if (parse(s, "sqrt.rn.f32", 2, a) && a[1][0] == '%') {
            // g = x / sqrt(x), corrected by its remainder x - g g. Zero stays zero.
            ptx += "{ .reg .f32 y,g,h,ng,r,q; .reg .pred z; rsqrt.approx.ftz.f32 y," + a[1] + "; mul.rn.f32 g," + a[1]
                 + ",y; mul.rn.f32 h,y,0f3F000000; neg.f32 ng,g; fma.rn.f32 r,ng,g," + a[1] + "; fma.rn.f32 q,r,h,g; setp.eq.f32 z,"
                 + a[1] + ",0f00000000; selp.f32 " + a[0] + "," + a[1] + ",q,z; }";
        } else {
            ptx += s;
            return;
        }
        ++changed;
    }
};

} // namespace cuda_strict
} // namespace xfoil
