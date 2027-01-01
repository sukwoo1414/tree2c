#!/usr/bin/env python
"""Project-level checks: support scope, generated C, converter sources.
  scope: estimator/objective/loss lists of each library match the front-end tables. New entries in a new library
    release fail until classified. Out-of-scope estimators raise Unsupported.
  tl2cgen: one XGBoost model, metrics of benchmarks/compare_tl2cgen.py. Source size, object size,
    compile time, single-row latency (back-to-back, after cache flush).
  portability: compile per standard C99..C23 and C++11..C++23 with -pedantic-errors and strict warnings; external symbols
    libm only; no global state; #error under -ffast-math or x87 evaluation; 32-bit ARM clang does not vectorize header
    functions to NEON (NEON flushes float subnormals to zero).
    (Header ASCII and line length: test_engine checks every header.)
  source: docstring on every module, function and class; no unused names or imports.
  structure: module import rules (front ends -> IR <- back end); engine output independent of IR meta.
Run from the repo root: python -m tree2c.tests.test_project
  Last line: ALL PASS. Tests with a missing library or compiler show as skip.
  Compilers: TREE2C_TEST_COMPILERS="gcc,g++;clang,clang++" (C,C++ commands per pair; default: gcc and clang on PATH).
  32-bit ARM clang: TREE2C_TEST_ARM32_CC (default if zig is on PATH: "zig cc -target arm-linux-musleabihf -mcpu=cortex_a53").
  Same output on other architectures (aarch64, armv7, i386): run test_engine with that compiler/emulator.
"""
import ast
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(PKG))
from tree2c import engine, ir as I  # noqa: E402
from tree2c.tests import test_engine as T  # noqa: E402

RES = []
# Out-of-scope sklearn estimators (docs/COMPATIBILITY.md section 1: not listed there). All other tree/ensemble estimators must be in from_sklearn.SUPPORTED.
SK_OUT = ("RandomTreesEmbedding",
          "VotingRegressor", "VotingClassifier", "StackingRegressor", "StackingClassifier")
# External symbols generated C may use: C99 <math.h> functions, compiler-inserted calls (copy loop -> memcpy, stack protector).
EXTERN_OK = re.compile(r"(exp|expm1|log|log1p|pow|sqrt|fabs|floor|ceil|trunc|fmax|fmin)f?|mem(cpy|set|move)|__stack_chk_(fail|guard)")
STRICT = ["-Wall", "-Wextra", "-Werror", "-pedantic-errors", "-Wconversion", "-Wsign-conversion", "-Wshadow", "-Wundef", "-Wcast-qual"]
C_ONLY = ["-Wstrict-prototypes", "-Wmissing-prototypes"]
STDS = {"c": ("c99", "c11", "c17", "c23"), "c++": ("c++11", "c++14", "c++17", "c++20", "c++23")}


def ok(name, cond, info=""):
    RES.append((name, bool(cond), info))


def skip(name, why):
    RES.append((name, None, why))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def compilers():
    """[(name, C command, C++ command)]: TREE2C_TEST_COMPILERS or gcc/clang on PATH."""
    env = os.environ.get("TREE2C_TEST_COMPILERS")
    if env:
        pairs = [p.split(",") for p in env.split(";") if p.strip()]
        return [(" ".join(os.path.basename(w) for w in c.split()[:2]), c.split(), cx.split()) for c, cx in pairs]
    return [(c, [c], [cx]) for c, cx in (("gcc", "g++"), ("clang", "clang++")) if shutil.which(c) and shutil.which(cx)]


# ------------------------------------------------------------------ scope
def scope_sklearn():
    """sklearn tree/ensemble estimators = supported + out of scope; out of scope rejected; GB/HGB loss lists = front-end table."""
    try:
        import sklearn
        from sklearn.utils import all_estimators
        from tree2c import from_sklearn as FS
    except ImportError:
        return skip("scope: sklearn estimator/loss lists", "sklearn not installed")
    cls = {n: c for n, c in all_estimators() if c.__module__.split(".")[1] in ("tree", "ensemble")}
    new = sorted(set(cls) - set(FS.SUPPORTED) - set(SK_OUT))
    gone = sorted(set(FS.SUPPORTED) - set(cls))
    ok("scope: sklearn estimators = supported + out of scope", not new and not gone,
       "unclassified estimators %s, removed estimators %s" % (new, gone) if new or gone else "sklearn %s: %d estimators" % (sklearn.__version__, len(cls)))
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), np.arange(60) % 2
    bad = []
    for n in SK_OUT:
        if n not in cls:
            continue
        tree = DecisionTreeClassifier if n.endswith("Classifier") else DecisionTreeRegressor
        est = cls[n](estimators=[("t", tree(max_depth=2))]) if n.startswith(("Voting", "Stacking")) else cls[n]()
        est.fit(X, y)
        try:
            FS.load(est)
            bad.append(n)
        except I.Unsupported:
            pass
    ok("scope: sklearn out-of-scope estimators raise Unsupported", not bad, "not rejected %s" % bad if bad else "%d estimators" % len(SK_OUT))
    diff = []
    for n, table in FS.LOSS_TRANSFORM.items():
        names = set()
        for c in cls[n]._parameter_constraints["loss"]:
            names |= set(getattr(c, "options", ()))
        if names != set(table):
            diff.append("%s: sklearn %s, table %s" % (n, sorted(names), sorted(table)))
    ok("scope: sklearn GB/HGB losses = front-end table", not diff, "; ".join(diff))


def scope_xgboost():
    """Objectives registered in XGBoost (the error for an unknown name lists them) are a subset of the front-end objective table."""
    try:
        import xgboost as xgb
        from tree2c import from_xgboost as FX
    except ImportError:
        return skip("scope: XGBoost objective list", "xgboost not installed")
    try:
        xgb.train({"objective": "tree2c:none"}, xgb.DMatrix(np.zeros((4, 2)), label=np.zeros(4)), 1)
        reg = set()
    except xgb.core.XGBoostError as e:
        reg = set(re.findall(r"Objective candidate: (\S+)", str(e)))
    new = sorted(reg - set(FX.TRANSFORM))
    ok("scope: XGBoost objectives subset of front-end table", reg and not new,
       "could not read objective list" if not reg else "objectives missing from table %s" % new if new else "XGBoost %s: %d objectives" % (xgb.__version__, len(reg)))
    # LightGBM exposes no objective list. test_lightgbm trains every documented objective.


# ------------------------------------------------------------------ tl2cgen comparison
def vs_tl2cgen(d):
    """One small model of benchmarks/compare_tl2cgen.py (XGBoost, 300 trees, depth 6, 30 inputs): tree2c must be better on every metric."""
    if not (shutil.which("gcc") and shutil.which("size")):
        return skip("tl2cgen: comparison", "gcc or size not found")
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") and shutil.which("taskset") else [None]     # timing on one core
    sys.path.insert(0, os.path.join(os.path.dirname(PKG), "benchmarks"))
    try:
        import compare_tl2cgen as C
        C.MODELS["small"] = ("", C.xgb_model("reg:squarederror", 300, 6, 30))
        a, b = C.run_one("small", d, cores[-1])["results"]
    except ImportError as e:
        return skip("tl2cgen: comparison", "%s not found" % e.name)
    ok("tl2cgen: tree2c output = original", a["rows_differ"] == 0, "%d of %d rows differ" % (a["rows_differ"], a["rows"]))
    for r in (a, b):
        r["object_bytes"] = r["code_bytes"] + r["data_bytes"]
    for name, k in (("source size (bytes)", "c_bytes"), ("object size (bytes)", "object_bytes"), ("compile time (s)", "compile_s"),
                    ("back-to-back time (ns)", "hot_ns"), ("time after cache flush (ns)", "cold_ns")):
        ok("tl2cgen: smaller " + name, a[k] < b[k], "tree2c %s, tl2cgen %s" % (a[k], b[k]))


# ------------------------------------------------------------------ portability
def portable_headers(d):
    """Write headers covering IR features (40 random models, alternating f32/f64 input, + test_engine fixed cases); return their names."""
    rng = np.random.default_rng(4)
    names = []
    for k in range(40):
        nm = "r%d" % k
        with open(os.path.join(d, nm + ".h"), "w") as f:
            f.write(engine.gen_header(T.rand_model(rng), nm, api_input=("f32", "f64")[k % 2], model_id="abc"))
        names.append(nm)
    for k, (_, m, api, kw, _) in enumerate(T.fixed_cases(np.random.default_rng(5))):
        nm = "x%d" % k
        with open(os.path.join(d, nm + ".h"), "w") as f:
            f.write(engine.gen_header(m, nm, api_input=api, **kw))
        names.append(nm)
    return names


def strict_standards(d, names):
    """Per standard and compiler: compile a translation unit including all headers with -O2 -pedantic-errors and strict warnings (-Werror)."""
    src = os.path.join(d, "all.c")
    with open(src, "w") as f:
        f.write("".join('#include "%s.h"\n' % n for n in names) + "int main(void) { return 0; }\n")
    comps = compilers()
    if not comps:
        return skip("portability: strict compile per standard", "no compiler")
    for cn, cc, cxx in comps:
        for lang, cmd in (("c", cc), ("c++", cxx)):
            for std in STDS[lang]:
                probe = run(cmd + ["-std=" + std, "-x", lang, "-E", "-o", os.devnull, os.devnull], cwd=d)
                if probe.returncode:
                    skip("portability: strict compile %s %s" % (cn, std), "standard unknown to this compiler")
                    continue
                flags = ["-std=" + std, "-x", lang, "-O2", "-c", "-o", os.path.join(d, "all.o"), "-I", d] + STRICT + (C_ONLY if lang == "c" else [])
                r = run(cmd + flags + [src], cwd=d)
                ok("portability: strict compile %s %s" % (cn, std), r.returncode == 0, r.stderr[:400].replace("\n", " | "))


def probe_tu(d, names):
    """Translation unit including the headers, function addresses in a table (tree2c_probe_tbl) -> path. Keeps every function in the object file."""
    src = os.path.join(d, "sym.c")
    with open(src, "w") as f:
        f.write("".join('#include "%s.h"\n' % n for n in names))
        f.write("void (*const tree2c_probe_tbl[])(void) = {\n%s};\n"
                % "".join("  (void (*)(void))%s_margin, (void (*)(void))%s_predict,\n" % (n, n) for n in names))
    return src


def external_symbols(d, names):
    """Symbols of an object file using every header function: imports only libm functions (and compiler-inserted calls); no global symbols or writable data."""
    if not shutil.which("gcc") or not shutil.which("nm"):
        return skip("portability: external symbols, global state", "gcc or nm not found")
    src, obj = probe_tu(d, names), os.path.join(d, "sym.o")
    r = run(["gcc", "-std=c99", "-O2", "-c", "-o", obj, "-I", d, src])
    if r.returncode:
        return ok("portability: external symbols, global state", False, r.stderr[:300])
    with open(obj, "rb") as f:
        if f.read(4) != b"\x7fELF":                                     # symbol names and section letters below are ELF conventions
            return skip("portability: external symbols, global state", "object file is not ELF")
    und = sorted(set(run(["nm", "-u", obj]).stdout.split()) - {"U"})
    bad = [s for s in und if not EXTERN_OK.fullmatch(s)]
    glob_ = [ln.split()[-1] for ln in run(["nm", "-g", "--defined-only", obj]).stdout.splitlines()]
    data = [ln.split()[-1] for ln in run(["nm", obj]).stdout.splitlines() if ln.split()[-2] in "bBdD"]
    data = [s for s in data if s != "tree2c_probe_tbl"]                 # table from this test (in a data section under PIE, due to relocations)
    ok("portability: external symbols libm only", not bad, "other symbols %s" % bad if bad else "imported symbols %s" % und)
    ok("portability: no global symbols or writable data", glob_ == ["tree2c_probe_tbl"] and not data, "global %s, data %s" % (glob_, data))


def arm32_neon(d, names):
    """32-bit ARM NEON flushes float subnormals to zero. Checks in the assembly that clang did not vectorize header functions
    to NEON float instructions (NEON float = .f32 ops on q/d registers; VFP float uses s registers)."""
    cmd = os.environ.get("TREE2C_TEST_ARM32_CC")
    cmd = cmd.split() if cmd else ["zig", "cc", "-target", "arm-linux-musleabihf", "-mcpu=cortex_a53"] if shutil.which("zig") else None
    if not cmd:
        return skip("portability: no NEON vectorization on 32-bit ARM", "no 32-bit ARM clang (TREE2C_TEST_ARM32_CC)")
    # bait: model with an input stage comparing several float inputs to 0 (zero_band), several float accumulators/outputs. Unguarded, clang vectorizes it to NEON
    ni = 8
    bait = {"inputs": ["x%d" % i for i in range(ni)], "dtype": {"input": "f32", "acc": "f32"}, "zero_band": 0.0, "n_out": 4,
            "test_op": "<", "slots": [{"in": i} for i in range(ni)], "reduce": "sum", "base": [0.5, 0.25, 0.0, 1.0],
            "trees": [{"out": k, "slot": [k, k + 4], "test": [0.0, 1e-40], "miss_left": [0, 1], "left": [1, -1], "right": [-2, -3],
                       "leaf": [float(np.float32(1e-40)), -2.5, 3.0]} for k in range(4)], "transform": {"name": "sigmoid", "a": 1.0}}
    with open(os.path.join(d, "bait.h"), "w") as f:
        f.write(engine.gen_header(bait, "bait", api_input="f32"))
    asm = os.path.join(d, "arm32.s")
    r = run(cmd + ["-std=c99", "-O3", "-S", "-o", asm, "-I", d, probe_tu(d, names + ["bait"])])
    if r.returncode:
        return skip("portability: no NEON vectorization on 32-bit ARM", "compile failed: " + r.stderr[:200])
    with open(asm, encoding="latin-1") as f:
        neon = [ln.strip() for ln in f if re.match(r"\s*v(?!cvt)\w*\.f32\s+[qd]\d", ln)]
    ok("portability: no NEON vectorization on 32-bit ARM", not neon, "%d NEON float instructions, e.g. %s" % (len(neon), neon[:3]) if neon else "")


def guards(d):
    """#error under -ffast-math (TREE2C_ALLOW_FAST_MATH lifts it); #error if float/double are not evaluated at their own precision (x87),
    none with half-precision instructions (FLT_EVAL_METHOD 16: concerns _Float16 only)."""
    if not shutil.which("gcc"):
        return skip("portability: #error guards", "gcc not found")
    src = os.path.join(d, "guard.c")
    with open(src, "w") as f:
        f.write('#include "r0.h"\nint main(void) { return 0; }\n')

    def cc(*fl):
        return run(["gcc", "-std=c99", "-O2", "-c", "-o", os.devnull, "-I", d, *fl, src])
    r0, r1 = cc("-ffast-math"), cc("-ffast-math", "-DTREE2C_ALLOW_FAST_MATH")
    good = r0.returncode and "TREE2C_ALLOW_FAST_MATH" in r0.stderr and not r1.returncode
    ok("portability: -ffast-math #error, TREE2C_ALLOW_FAST_MATH lifts it", good, "" if good else (r0.stderr + r1.stderr)[:300])
    x86 = platform.machine() in ("x86_64", "AMD64")
    fp16 = ["-std=gnu11", "-mavx512fp16" if x86 else "-march=armv8.2-a+fp16"]
    if run(["gcc", *fp16, "-E", "-x", "c", os.devnull]).returncode:
        skip("portability: half-precision instructions", "gcc without %s" % fp16[1])
    else:
        r = cc(*fp16)
        ok("portability: half-precision instructions", not r.returncode, r.stderr[:300])
    if not x86:
        return skip("portability: x87 (FLT_EVAL_METHOD 2) #error", "not x86_64")
    r = cc("-mfpmath=387")
    good = r.returncode and "IEEE 754" in r.stderr
    ok("portability: x87 (FLT_EVAL_METHOD 2) #error", good, "" if good else r.stderr[:300])


# ------------------------------------------------------------------ converter sources
def sources():
    """Package modules (tests excluded) -> (source text, ast)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(PKG, "*.py"))):
        with open(p, encoding="utf-8") as f:
            s = f.read()
        out[os.path.basename(p)[:-3]] = (s, ast.parse(s))
    return out


def docstrings(src):
    """Docstring on every module, module-level function/class and class method (special methods such as __init__ excluded)."""
    miss = []
    for mod, (_, t) in src.items():
        if not ast.get_docstring(t):
            miss.append(mod)
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs = [n] + ([b for b in n.body if isinstance(b, ast.FunctionDef) and not b.name.startswith("__")]
                              if isinstance(n, ast.ClassDef) else [])
                miss += ["%s.%s" % (mod, f.name) for f in defs if not ast.get_docstring(f)]
    ok("source: module/function/class docstrings", not miss, "missing docstring %s" % miss if miss else "")


def unused(src):
    """Unused: module-level functions/classes/constants read nowhere in the package (public API excluded); unused imports (with pyflakes)."""
    loads = set()
    for _, t in src.values():
        for n in ast.walk(t):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                loads.add(n.id)
            elif isinstance(n, ast.Attribute):
                loads.add(n.attr)
            elif isinstance(n, ast.alias):
                loads.add(n.name)
    public = set(ast.literal_eval(re.search(r"__all__ = (\[.*?\])", src["__init__"][0], re.S).group(1))) | {"main"}
    dead = []
    for mod, (_, t) in src.items():
        for n in t.body:
            names = ([n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else
                     [e.id for tg in n.targets for e in ast.walk(tg) if isinstance(e, ast.Name)] if isinstance(n, ast.Assign) else [])
            dead += ["%s.%s" % (mod, x) for x in names if x not in loads and x not in public and not x.startswith("__")]
    ok("source: no unused functions/constants", not dead, "%s" % dead)
    try:
        from pyflakes.api import checkPath
        from pyflakes.reporter import Reporter
    except ImportError:
        return skip("source: pyflakes (unused imports/variables, undefined names)", "pyflakes not installed")
    import io
    out = io.StringIO()
    n = sum(checkPath(p, Reporter(out, out)) for p in sorted(glob.glob(os.path.join(PKG, "*.py")) + glob.glob(os.path.join(HERE, "*.py"))))
    ok("source: pyflakes (unused imports/variables, undefined names)", n == 0, out.getvalue()[:600].replace("\n", " | "))


# Package modules each module may import. Front ends output IR only (no back-end import); the back end (ctext, layouts, engine) takes IR only
# (no front-end import). The sklearn front end calls the XGBoost/LightGBM front ends to read models used as GB init.
IMPORTS = {"ir": set(), "ubjson": set(), "ctext": {"ir"}, "layouts": {"ir", "ctext"}, "engine": {"ir", "ctext", "layouts"},
           "from_xgboost": {"ir", "ubjson"}, "from_lightgbm": {"ir"}, "from_sklearn": {"ir", "from_xgboost", "from_lightgbm"},
           "selftest": {"ir", "ctext"}, "build": None, "__main__": {"build"}, "__init__": {"build", "ir"}}


def structure(src):
    """Import rules (IMPORTS; back end, IR and ubjson import only the standard library and numpy); engine output independent of IR meta."""
    bad = []
    for mod, (_, t) in src.items():
        pkg, ext = set(), set()
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom) and n.level:
                pkg |= {n.module.split(".")[0]} if n.module else {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                ext.add(n.module.split(".")[0])
            elif isinstance(n, ast.Import):
                ext |= {a.name.split(".")[0] for a in n.names}
        if mod not in IMPORTS:
            bad.append("%s: module missing from IMPORTS" % mod)
        elif IMPORTS[mod] is not None and not pkg <= IMPORTS[mod]:
            bad.append("%s -> %s" % (mod, sorted(pkg - IMPORTS[mod])))
        if mod in ("ir", "ctext", "layouts", "engine", "ubjson") and not ext <= set(sys.stdlib_module_names) | {"numpy"}:
            bad.append("%s -> %s" % (mod, sorted(ext - set(sys.stdlib_module_names) - {"numpy"})))
    ok("structure: import rules (front ends -> IR <- engine)", not bad, "; ".join(bad))
    rng = np.random.default_rng(6)
    diff = 0
    for k in range(20):
        m = T.rand_model(rng)
        h = engine.gen_header(m, "m", api_input="f64")
        for meta in ({"library": "xgboost", "objective": "binary:logistic"}, {"library": "sklearn", "category_values": {"x0": ["a"]}}):
            if engine.gen_header(dict(m, meta=meta), "m", api_input="f64") != h:
                diff += 1
    ok("structure: engine output independent of IR meta", diff == 0, "%d headers differ" % diff)


def main():
    t0 = time.time()
    scope_sklearn()
    scope_xgboost()
    src = sources()
    docstrings(src)
    unused(src)
    structure(src)
    with tempfile.TemporaryDirectory(prefix="tree2c_project_") as d:
        names = portable_headers(d)
        strict_standards(d, names)
        external_symbols(d, names)
        arm32_neon(d, names)
        guards(d)
    with tempfile.TemporaryDirectory(prefix="tree2c_tl2cgen_") as d:
        vs_tl2cgen(d)
    return T.summary(RES, "project checks, %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
