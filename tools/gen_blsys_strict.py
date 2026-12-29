#!/usr/bin/env python3
"""Write src/xfoil_blsys_strict.hpp from XFOIL's own xblsys.f, one statement at a time.

    python3 tools/gen_blsys_strict.py <XFOIL src folder> > src/xfoil_blsys_strict.hpp

Strict mode follows XFOIL in single precision, where the order of operations decides the last
digit. This program copies that order from the Fortran, so no line is retyped by hand.
"""
import os, re, sys

ROUTINES = ["AXSET", "BLPRV", "BLKIN", "BLVAR", "BLMID", "BLDIF", "TRDIF", "TRCHEK2", "BLSYS", "TESYS"]
SIGNATURE = {
    "AXSET": "inline void axset(float hk1, float t1, float rt1, float a1, float hk2, float t2, float rt2, float a2,\n"
             "                  float acrit, int idamp, bool /*strict*/,\n"
             "                  float& ax, float& ax_hk1, float& ax_t1, float& ax_rt1, float& ax_a1,\n"
             "                  float& ax_hk2, float& ax_t2, float& ax_rt2, float& ax_a2)",
    "BLPRV": "inline void blprv(BLContext& b, float xsi, float ami, float cti, float thi, float dsi, float dswaki, float uei)",
    "TESYS": "inline void tesys(BLContext& b, float cte, float tte, float dte)",
}
FUNC = {"MIN": "std::fmin", "MAX": "std::fmax", "SQRT": "std::sqrt", "EXP": "fm::exp", "ABS": "std::fabs",
        "LOG": "fm::log", "TANH": "fm::tanh"}
OPS = {".LE.": "<=", ".LT.": "<", ".GE.": ">=", ".GT.": ">", ".EQ.": "==", ".NE.": "!=", ".AND.": "&&", ".OR.": "||", ".NOT.": "!"}
TOKEN = re.compile(r"\s*(\.(?:LE|LT|GE|GT|EQ|NE|AND|OR|NOT)\.|(?:\d+\.\d*|\.\d+|\d+)(?:E[+-]?\d+)?|[A-Z]\w*|\*\*|[-+*/(),=])")


def read(path):
    """Join continuation lines, drop comments. Returns [(label, statement)]."""
    out = []
    for raw in open(path, encoding="latin-1"):
        line = raw.rstrip().replace("\t", " ").upper()
        if not line.strip() or line[0] in "C*!":
            continue
        if "FORMAT(" not in line and "WRITE(" not in line:
            line = line.split("!")[0].rstrip()
        if len(line) > 5 and line[5] not in " 0" and not line[:5].strip():
            out[-1][1] += line[6:]
        elif line.strip():
            out.append([line[:5].strip(), line[5:].strip()])
    return out


def common_names(include):
    """XBL.INC lists the station variables in the order BLStation declares them."""
    text = " ".join(l[6:] if l[5:6] == "&" else "\n" + l for l in
                    (x.rstrip().ljust(6) for x in open(include, encoding="latin-1")) if l[0] not in "Cc")
    blocks = {}
    for m in re.finditer(r"COMMON\s*/\s*(\w+)\s*/([^\n]*)", text):
        blocks[m[1]] = [n.strip() for n in re.split(r",(?![^(]*\))", m[2]) if n.strip()]
    return blocks


def station_fields(types_hpp):
    body = re.search(r"struct BLStation \{(.*?)\};", open(types_hpp).read(), re.S)[1]
    return [n.strip() for d in re.findall(r"float ([^;]*);", body) for n in d.split(",")]


class Writer:
    def __init__(self, names):
        self.names = names

    def var(self, name):
        if name in self.names:
            return self.names[name]
        if name.lower() not in self.args and name.lower() not in self.ints:
            self.locals.setdefault(name.lower(), None)
        return name.lower()

    def expr(self, text):
        self.t = TOKEN.findall(text)
        assert "".join(self.t) == re.sub(r"\s", "", text), text
        self.i = 0
        out = self.level(0)
        assert self.i == len(self.t), (text, self.t[self.i:])
        return out

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ""

    LEVELS = [(".OR.",), (".AND.",), (".LE.", ".LT.", ".GE.", ".GT.", ".EQ.", ".NE."), ("+", "-"), ("*", "/")]

    def level(self, n):
        if n == len(self.LEVELS):
            return self.power()
        sign = ""
        if n == 3 and self.peek() in "+-" and self.peek():
            sign = "-" if self.t[self.i] == "-" else ""
            self.i += 1
        if self.peek() == ".NOT.":
            self.i += 1
            return "!" + self.level(n)
        out = sign + self.level(n + 1)
        while self.peek() and self.peek() in self.LEVELS[n]:
            op = self.t[self.i]
            self.i += 1
            out += f" {OPS.get(op, op)} " + self.level(n + 1)
        return out

    def power(self):
        base = self.atom()
        if self.peek() != "**":
            return base
        self.i += 1
        e = self.atom()
        bare = base[1:-1] if base[0] == "(" else base
        if e == "2" or e == "3":
            return ("sq(" if e == "2" else "cube(") + bare + ")"
        return f"fm::pow({bare}, {e[1:-1] if e[0] == '(' else e})"

    def atom(self):
        tok = self.t[self.i]
        self.i += 1
        if tok == "(":
            inner = self.level(0)
            assert self.t[self.i] == ")"
            self.i += 1
            return f"({inner})"
        if tok[0].isdigit() or tok[0] == ".":
            if tok.isdigit():
                return tok
            m = re.fullmatch(r"(\d*)\.(\d*)(E[+-]?\d+)?", tok)
            return f"{m[1] or 0}.{m[2] or 0}{(m[3] or '').lower()}f"
        if self.peek() == "(":
            self.i += 1
            a = [self.level(0)]
            while self.t[self.i] == ",":
                self.i += 1
                a.append(self.level(0))
            assert self.t[self.i] == ")"
            self.i += 1
            if tok in FUNC:
                return f"{FUNC[tok]}({', '.join(a)})"
            name = self.names.get(tok, tok.lower())
            return name + "".join(f"[{x}]" for x in a)
        return self.var(tok)

    def call(self, text):
        m = re.fullmatch(r"CALL\s+(\w+)\s*(?:\((.*)\))?", text)
        name, args = m[1].lower(), [self.expr(a) for a in (m[2] or "").split(",") if a.strip()]
        if name in ("blkin", "blvar", "blmid", "bldif", "trdif"):
            args.insert(0, "b")
        elif name == "cft":
            args.insert(3, "p.cffac")
        elif name == "axset":
            args[9:9] = ["b.idampv", "true"]
        return f"{name}({', '.join(args)});"

    def routine(self, name, body):
        self.locals, self.ints, self.args, out = {}, {"ityp", "k", "l", "itam", "idamp"}, set(), []
        sig = SIGNATURE.get(name, f"inline void {name.lower()}(BLContext& b" + (", int ityp)" if "ITYP" in body[0][1] else ")"))
        self.args = set(re.findall(r"(\w+)[,)]", sig))
        if name == "AXSET":
            keep, self.names = self.names, {}
        depth, dos, arrays, copy = 1, [], [], None

        def put(s, d=None):
            out.append("    " * (depth if d is None else d) + s)

        def simple(s):
            if s.startswith("CALL"):
                return self.call(s)
            if s == "RETURN":
                return "return;"
            g = re.fullmatch(r"GO ?TO (\d+)", s)
            if g:
                return f"goto done{g[1]};"
            left, right = re.split(r"(?<![=<>])=(?!=)", s, maxsplit=1)
            return f"{self.expr(left.strip())} = {self.expr(right.strip())};"

        for label, s in body[1:]:
            if copy is not None:  # DO loop over a whole station: a struct copy
                m = re.fullmatch(r"(\w+)\(ICOM\)\s*=\s*(\w+)\(ICOM\)", s)
                if m:
                    part = {"COM1": "s1", "COM2": "s2", "C1SAV": "c1sav", "C2SAV": "c2sav"}
                    put(f"{part[m[1]]} = {part[m[2]]};")
                    continue
                assert label == copy and s == "CONTINUE", s
                copy = None
                continue
            if re.match(r"IMPLICIT|INCLUDE|COMMON|WRITE|FORMAT|END$", s):
                continue
            if s.startswith("REAL"):
                arrays += [f"{n.lower()}[{int(d.split(',')[0]) + 1}]" + (f"[{int(d.split(',')[1]) + 1}]" if "," in d else "")
                           for n, d in re.findall(r"(\w+)\(([\d,]+)\)", s)]
                continue
            m = re.fullmatch(r"DATA (\w+)\s*/\s*(\S+)\s*/", s)
            if m:
                self.args.add(m[1].lower())
                put(f"constexpr float {m[1].lower()} = {self.expr(m[2])};")
                continue
            m = re.fullmatch(r"DO (\d+) (\w+)\s*=\s*(\d+)\s*,\s*(\w+)", s)
            if m:
                if m[2] == "ICOM":
                    copy = m[1]
                    continue
                v = m[2].lower()
                put(f"for (int {v} = {m[3]}; {v} <= {m[4]}; ++{v}) {{")
                dos.append(m[1])
                depth += 1
                continue
            if label and s == "CONTINUE":
                if dos and dos[-1] == label:
                    dos.pop()
                    depth -= 1
                    put("}")
                else:
                    put(f"done{label}:")
                continue
            if s == "ELSE":
                put("} else {", depth - 1)
                continue
            if s in ("ENDIF", "END IF"):
                depth -= 1
                put("}")
                continue
            m = re.fullmatch(r"(ELSE ?)?IF\s*\((.*)\) ?THEN", s)
            if m:
                c = self.expr(m[2])
                put(f"}} else if ({c}) {{" if m[1] else f"if ({c}) {{", depth - 1 if m[1] else depth)
                depth += 0 if m[1] else 1
                continue
            if re.match(r"IF\s*\(", s):
                d = 0
                for q in range(s.index("("), len(s)):
                    d += (s[q] == "(") - (s[q] == ")")
                    if d == 0:
                        break
                put(f"if ({self.expr(s[s.index('(') + 1:q])}) {simple(s[q + 1:].strip())}")
                continue
            put(simple(s))
        assert depth == 1 and not dos
        while out and out[-1].strip() == "return;":
            out.pop()
        head = [sig + " {"]
        text = "\n".join(out)
        # Routines that call no other with b may hold the stations in registers on the GPU (see XFOIL_STATION).
        own = "XFOIL_STATION({0}, b.{0});" if name in ("BLKIN", "BLVAR", "BLMID", "BLDIF") else "auto& {0} = b.{0};"
        for use, line in ((r"\bs1\b", "    " + own.format("s1")), (r"\bs2\b", "    " + own.format("s2")),
                          (r"\bp\.", "    const auto& p = b.par;"), (r"\bc1sav\b", "    BLStation c1sav;"),
                          (r"\bc2sav\b", "    BLStation c2sav;")):
            if re.search(use, text):
                head.append(line)
        for group in (sorted(self.locals), [a + "{}" for a in arrays]):
            row = ""
            for v in group:
                v = v if v.endswith("}") else v + " = 0"
                if len(row) + len(v) > 105:
                    head.append(row + ";")
                    row = ""
                row = (row + ", " if row else "    float ") + v
            if row:
                head.append(row + ";")
        if name == "AXSET":
            self.names = keep
        return "\n".join(head + out + ["}", ""])


def once(text):
    """XBLSYS works two things out twice with the same arguments. The second time, take the first result."""
    def swap(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    power = "fm::pow(tr2, -1.0f / b.gm1bl)"
    swap(f"    s2.r = b.rstbl * {power};\n", f"    const float tr2_power = {power};\n    s2.r = b.rstbl * tr2_power;\n")
    swap(f"b.rstbl_ms * {power}", "b.rstbl_ms * tr2_power")
    first = "        cft(s2.hk, s2.rt, s2.m, p.cffac, s2.cf, cf2_hk2, cf2_rt2, cf2_m2);\n"
    swap(first, first + "        cf2t = s2.cf; cf2t_hk2 = cf2_hk2; cf2t_rt2 = cf2_rt2; cf2t_m2 = cf2_m2;\n")
    swap("        cft(s2.hk, s2.rt, s2.m, p.cffac, cf2t, cf2t_hk2, cf2t_rt2, cf2t_m2);\n", "")
    return text


def main():
    src = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    blocks = common_names(os.path.join(src, "XBL.INC"))
    fields = station_fields(os.path.join(here, "..", "src", "xfoil_types.hpp"))
    names = {}
    for block, who in (("VAR1", "s1"), ("VAR2", "s2")):
        assert len(blocks[block]) == len(fields) == 73
        names.update({n: f"{who}.{f}" for n, f in zip(blocks[block], fields)})
    names.update({n: "b." + n.lower() for blk in ("VARA", "VAR") for n in blocks[blk]})
    names.update({n: "b." + n.lower() for n in ("VS1", "VS2", "VSREZ", "VSR", "VSM", "VSX")})
    names.update({n: "p." + n.lower() for n in "SCCON GACON GBCON GCCON DLCON CTRCON CTRCEX DUXCON CTCON".split()})
    body, now = {}, None
    for label, s in read(os.path.join(src, "xblsys.f")):
        m = re.match(r"SUBROUTINE (\w+)", s)
        if m:
            now = m[1]
            body[now] = []
        if now:
            body[now].append((label, s))
    print("#pragma once\n// Generated by tools/gen_blsys_strict.py from XFOIL's xblsys.f. Do not edit by hand.\n"
          "// Strict mode only. Included inside the strict copy's namespace by xfoil_bl.hpp.\n\n"
          "inline float sq(float x) { return x * x; }\ninline float cube(float x) { return x * x * x; }\n")
    w = Writer(names)
    print(once("\n".join(w.routine(r, body[r]) for r in ROUTINES)), end="")


main()
