#!/usr/bin/env python
"""Engine tests (no training library needed): compiles IR -> C header as C99 and C++, runs it, compares bits with the reference interpreter
(tree2c.ir.predict).

Random models mixing all IR features, on inputs mixing thresholds, NaN, +-inf and category edge values: margin and output of C and the
interpreter are bit-identical (NaN equals NaN). Then fixed cases for branches random models miss (fixed_cases), the API contract
(rejected arguments, layout rule) and the assembly of the tree loops (asm_checks).
Run: python -m tree2c.tests.test_engine [--fuzz 400] [--seed 1]   (from the repository root); last line ALL PASS
"""
import argparse
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tree2c import engine, ir as I, layouts  # noqa: E402
from tree2c.ctext import C_TYPE  # noqa: E402

# Compiler, optimization flags and run command come from environment variables (space-separated commands): TREE2C_TEST_CC, TREE2C_TEST_CXX
# (default gcc, g++; e.g. "zig cc -target aarch64-linux-musl"), TREE2C_TEST_CFLAGS, TREE2C_TEST_RUN (prefix of the executable, e.g. qemu-aarch64).
# Default flags are the strictest setting: all instructions of this machine (FMA included), products and additions may fuse into FMA across statements.
# The driver compiles with the lowest standard the header supports (C99, C++11) and -pedantic.
CC = os.environ.get("TREE2C_TEST_CC", "gcc").split()
CXX = os.environ.get("TREE2C_TEST_CXX", "g++").split()
CFLAGS = os.environ.get("TREE2C_TEST_CFLAGS", "-O2 -march=native -ffp-contract=fast").split() + ["-Wall", "-Wextra", "-pedantic", "-Werror"]
RUN = os.environ.get("TREE2C_TEST_RUN", "").split()
# For a different libm (e.g. musl), when > 0: ulp tolerance for values after the output transform (ulps of the row's largest value); margin bit-identical.
# Models with a sub-model are not compared: libm differences enter margin (docs/IR.md section 1 exception). Same-libm runs check the same C paths bit for bit.
# Default 0: same machine and same libm, all bit-identical.
LIBM_ULP = int(os.environ.get("TREE2C_TEST_LIBM_ULP", "0"))
ROWS = 300                                     # input rows per model
NP = I.DT
U = {"f32": np.uint32, "f64": np.uint64}
SINT = {"f32": np.int32, "f64": np.int64}


# ------------------------------------------------------------------ compile and run (many models at once)
def write_c(items, d, hs=None):
    """items: [(model, X (float64 matrix), api type, gen_header options)]. Writes headers m0, m1, ..., input rows and driver drv.c to d.
    hs: header texts already built under those names (m0, m1, ...); built here if absent."""
    src = ["#include <stdio.h>", "#include <stdlib.h>"]
    body = []
    for k, (m, X, api, kw) in enumerate(items):
        nm = "m%d" % k
        with open(os.path.join(d, nm + ".h"), "w") as f:
            f.write(hs[k] if hs else engine.gen_header(m, nm, api_input=api, **kw))
        src.append('#include "%s.h"' % nm)
        T, A, P = C_TYPE[api], C_TYPE[m["dtype"]["acc"]], nm.upper()
        body += ["  {",
                 '    FILE *f = fopen("%s/x%d.bin", "rb"); long long nr;' % (d, k),
                 "    if (!f || fread(&nr, sizeof nr, 1, f) != 1) return 2;",
                 "    %s *x = (%s *)malloc(sizeof(%s) * (size_t)(nr * %s_NF + 1));" % (T, T, T, P),
                 "    %s *mg = (%s *)malloc(sizeof(%s) * (size_t)(nr * %s_NMARGIN + 1));" % (A, A, A, P),
                 "    %s *po = (%s *)malloc(sizeof(%s) * (size_t)(nr * %s_NOUT + 1));" % (A, A, A, P),
                 "    if (fread(x, sizeof(%s), (size_t)(nr * %s_NF), f) != (size_t)(nr * %s_NF)) return 3;" % (T, P, P),
                 "    fclose(f);",
                 "    for (long long r = 0; r < nr; r++) %s_both(x + r * %s_NF, mg + r * %s_NMARGIN, po + r * %s_NOUT);" % (nm, P, P, P),
                 '    f = fopen("%s/y%d.bin", "wb");' % (d, k),
                 "    fwrite(mg, sizeof(%s), (size_t)(nr * %s_NMARGIN), f); fwrite(po, sizeof(%s), (size_t)(nr * %s_NOUT), f);" % (A, P, A, P),
                 "    fclose(f); free(x); free(mg); free(po);",
                 "  }"]
        with open(os.path.join(d, "x%d.bin" % k), "wb") as f:
            f.write(np.int64(len(X)).tobytes())
            f.write(np.ascontiguousarray(X, NP[api]).tobytes())
    src += ["int main(void) {"] + body + ["  return 0;", "}"]
    with open(os.path.join(d, "drv.c"), "w") as f:
        f.write("\n".join(src) + "\n")


def run_c(items, d, lang, write=True):
    """Runs the headers of items (as in write_c) in one executable -> [(margin, output)]. write=False: only compiles what write_c wrote."""
    if write:
        write_c(items, d)
    exe = os.path.join(d, "drv_" + lang)
    if lang == "c":
        cmd = CC + ["-std=c99"] + CFLAGS + ["-o", exe, os.path.join(d, "drv.c"), "-lm"]
    else:
        cmd = CXX + ["-std=c++11", "-x", "c++"] + CFLAGS + ["-o", exe, os.path.join(d, "drv.c")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("compile failed (%s):\n%s" % (lang, r.stderr[-3000:]))
    r = subprocess.run(RUN + [exe], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("run failed (%s): code %d %s" % (lang, r.returncode, r.stderr[-500:]))
    res = []
    for k, (m, X, api, kw) in enumerate(items):
        raw = np.fromfile(os.path.join(d, "y%d.bin" % k), NP[m["dtype"]["acc"]])
        n, no = m["n_out"], I.out_len(m)
        res.append((raw[:len(X) * n].reshape(len(X), n), raw[len(X) * n:].reshape(len(X), no)))
    return res


def bits_ne(a, b, A):
    """Per row: whether any element differs in bits (NaN equals NaN)."""
    a, b = np.asarray(a, NP[A]), np.asarray(b, NP[A])
    ne = (a.view(U[A]) != b.view(U[A])) & ~(np.isnan(a) & np.isnan(b))
    return ne.any(axis=1)


def scaled_ulps(c, r, rm, A):
    """Per row: |c - r| in ulps of the row's largest value (finite absolute values of r and margin rm); very large on NaN/+-inf mismatch.
    In ulps of a single value, cancellation (cum_softplus accumulation etc.) inflates a 1 ulp libm difference."""
    c, r, rm = (np.asarray(v, np.float64) for v in (c, r, rm))
    both = np.concatenate([np.abs(r), np.abs(rm)], axis=1)
    scale = np.where(np.isfinite(both), both, 0).max(axis=1)
    unit = np.spacing(np.maximum(scale, np.finfo(NP[A]).tiny).astype(NP[A])).astype(np.float64)
    same = (c == r) | (np.isnan(c) & np.isnan(r))
    d = np.where(same, 0.0, np.abs(c - r) / unit[:, None])
    return np.where(np.isfinite(d), d, 1e300).max(axis=1)


def ulps(a, b, A):
    """Distance in ulps of type A between a and b (same order as the self-test's tree2c_ulp: -0 and +0 are 0 apart, x and -x far apart), uint64."""
    def order(v):
        i = np.asarray(v, NP[A]).view(SINT[A]).astype(np.int64)
        return np.where(i < 0, np.iinfo(SINT[A]).min - i, i)
    x, y = order(a), order(b)
    return np.where(x > y, x.astype(np.uint64) - y.astype(np.uint64), y.astype(np.uint64) - x.astype(np.uint64))


def diff_rows(cm, co, xm, xp, A, tol):
    """C (margin cm, output co) <-> expected values (xm, xp) -> (rows with differing margin, rows with output off by > tol ulp, max output ulp). NaN equals NaN."""
    du = ulps(co, xp, A)
    du[np.isnan(co) & np.isnan(xp)] = 0
    return int(bits_ne(cm, xm, A).sum()), int((du > tol).any(axis=1).sum()), int(du.max())


def summary(res, head):
    """Prints test results [(name, passed, info)] (passed None: skipped) as a table and a last line
    (<head> | N tests[ (k skipped)] | ALL PASS or FAIL); returns the exit code."""
    w = max(len(r[0]) for r in res)
    for name, ok, info in res:
        print("%-*s %s  %s" % (w, name, "skip" if ok is None else "ok  " if ok else "FAIL", info))
    allok = all(r[1] is None or bool(r[1]) for r in res)
    nskip = sum(r[1] is None for r in res)
    print("%s | %d tests%s | %s" % (head, len(res), " (%d skipped)" % nskip if nskip else "", "ALL PASS" if allok else "FAIL"))
    return 0 if allok else 1


def reference(m, X):
    ref = [I.predict(m, x) for x in X]
    return (np.array([[float(v) for v in r[0]] for r in ref], np.float64).reshape(len(X), m["n_out"]),
            np.array([[float(v) for v in r[1]] for r in ref], np.float64).reshape(len(X), I.out_len(m)))


# ------------------------------------------------------------------ random models
F32MAX, F64MAX = float(np.finfo(np.float32).max), float(np.finfo(np.float64).max)
EDGE = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 0.1, -0.1, 1 / 3, 2.5, 1e-40, -1e-40, 1e-45, 5e-324, 1e-35, -1e-35,
        F32MAX, -F32MAX, F64MAX, -F64MAX, 1e39, -1e39, 3.0, 7.0, 16777217.0, math.inf, -math.inf]


ENC_VALUES = [-1e12, -3.0, -0.5, -0.0, 0.1, 1.0, 2.0, 7.25, 16777217.0, 1e12, 0.3, 5.0]   # encode list candidates


def _near(v):
    """v and its f32/f64 neighbors."""
    out = [v]
    for T in (np.float32, np.float64):
        with np.errstate(over="ignore"):
            t = T(v)
            out += [float(t), float(np.nextafter(t, T(math.inf))), float(np.nextafter(t, T(-math.inf)))]
    return out


def rand_threshold(rng):
    r = rng.random()
    if r < 0.6:
        return float(rng.choice(EDGE))
    if r < 0.8:
        return float(np.round(rng.normal() * 3, int(rng.integers(0, 4))))
    return float(rng.normal() * 10)


def rand_value(rng, A, big=False):
    if big and rng.random() < 0.3:
        return float(A(rng.normal() * (1e37 if A is np.float32 else 1e300)))
    return float(A(np.round(rng.normal() * 2, int(rng.integers(0, 6)))))


def rand_tree(rng, nslot, depth, catp, leaf_fn, full=False):
    """Random tree of depth 0..depth: picks a root depth; nodes below become leaves early with probability 0.3. full: depth filled completely.
    Internal nodes numbered in preorder (root 0), leaves in order of appearance."""
    t = {"slot": [], "test": [], "miss_left": [], "left": [], "right": [], "leaf": []}

    def node(d):
        if d == 0 or (not full and d < depth and rng.random() < 0.3):
            t["leaf"].append(leaf_fn())
            return -len(t["leaf"])
        j = len(t["slot"])
        t["slot"].append(int(rng.integers(nslot)))
        if rng.random() < catp:                # small categories (bitset) or widely scattered large categories (sorted list)
            hi = 14 if rng.random() < 0.8 else 2 ** 32
            cs = set(int(c) for c in rng.integers(0, hi, size=int(rng.integers(0, 6))))
            if hi > 14 and rng.random() < 0.3:
                cs.add(2 ** 32 - 1)
            t["test"].append(sorted(cs))
        else:
            t["test"].append(rand_threshold(rng))
        t["miss_left"].append(int(rng.integers(2)))
        t["left"].append(0), t["right"].append(0)
        t["left"][j] = node(d - 1)
        t["right"][j] = node(d - 1)
        return j

    node(depth if full else int(rng.integers(0, depth + 1)))
    return t


def rand_model(rng, inputs=None, n_out=None, sub_depth=0):
    din, dacc = [("f32", "f32"), ("f32", "f64"), ("f64", "f64")][int(rng.integers(3))]
    A = NP[dacc]
    inputs = inputs or ["x%d" % i for i in range(int(rng.integers(1, 6)))]
    ni = len(inputs)
    n = n_out or int(rng.integers(1, 5))
    es = dacc == "f64" and sub_depth == 0 and rng.random() < 0.15
    slots = []
    for _ in range(ni + int(rng.integers(0, 3))):
        s = {"in": int(rng.integers(ni))}
        if rng.random() < 0.15:
            lo = float(rng.choice([0.0, 1.0, -1.0, 2.5, 3.0, -math.inf, 7.0]))
            s["nan_if"] = [lo, lo if rng.random() < 0.5 else max(lo, 0.0) + float(rng.integers(1, 4))]
        slots.append(s)
    catp = 0.25 if rng.random() < 0.5 else 0.0
    lin = dacc == "f64" and rng.random() < 0.3
    trees = []
    for i in range(int(rng.integers(1, 4)) * n if es else int(rng.integers(1, 9))):
        vector = not es and rng.random() < (0.3 if n > 1 else 0.1)     # also vector leaves with 1 output (one-class classifier)
        big = rng.random() < 0.05
        if vector:
            t = rand_tree(rng, len(slots), 5, catp, lambda: [rand_value(rng, A, big) for _ in range(n)])
        else:
            t = rand_tree(rng, len(slots), 5, catp, lambda: rand_value(rng, A, big))
            t["out"] = i % n if es else int(rng.integers(n))
            if lin and rng.random() < 0.7:
                t["lin"] = []
                for _ in t["leaf"]:
                    k = int(rng.integers(0, 4))
                    t["lin"].append([float(rng.normal()), [int(c) for c in rng.integers(0, ni, size=k)],
                                     [float(np.round(rng.normal(), 3)) for _ in range(k)]])
        trees.append(t)
    m = {"inputs": inputs, "dtype": {"input": din, "acc": dacc}, "n_out": n, "test_op": ["<", "<="][int(rng.integers(2))],
         "slots": slots, "trees": trees, "base": [rand_value(rng, A) for _ in range(n)], "reduce": "sum"}
    if rng.random() < 0.2:
        m["zero_band"] = float(rng.choice([0.0, float(np.float32(1e-35)), 0.5, 1.0]))
    if rng.random() < 0.25:                    # encode: category value (values inexact in f32, near -0, large values included) -> code
        m["encode"] = [{"in": int(i), "values": sorted(set(float(v) for v in rng.choice(ENC_VALUES, int(rng.integers(1, 9)), replace=False)))}
                       for i in rng.choice(ni, int(rng.integers(1, min(ni, 2) + 1)), replace=False)]
    if catp and rng.random() < 0.67:
        m["cat_int"] = str(rng.choice(I.CAT_INTS))
    if not es and rng.random() < 0.2:
        m["reduce"] = "mean"
        for k in range(n):                     # at least one tree per output
            if not any(t.get("out", k) == k for t in trees):
                trees.append({"slot": [], "test": [], "miss_left": [], "left": [], "right": [], "leaf": [rand_value(rng, A)], "out": k})
    if es:
        m["early_stop"] = {"period": int(rng.integers(1, 3)), "gap": float(rng.choice([0.0, 0.5, 1.0, 3.0]))}
    names = sorted(I.TRANSFORMS)
    if rng.random() < 0.8:
        nm = names[int(rng.integers(len(names)))]
        if not (sub_depth and nm == "argmax" and n > 1):
            tr = {"name": nm}
            need, opt = I.TRANSFORMS[nm]
            for q in sorted(need) + [q for q in sorted(opt) if rng.random() < 0.5]:
                if q in I.TEXT_PARAMS:
                    tr[q] = str(rng.choice(I.TEXT_PARAMS[q]))
                elif q == "div":                       # divisors before softmax (sklearn AdaBoost: weight sum, K - 1)
                    tr[q] = [float(A(v)) for v in rng.choice([3.0, 0.7, 1.0, 7.25, 1e-3], int(rng.integers(1, 3)))]
                elif q == "w":                         # weighted_median weights (zero and equal weights included)
                    tr[q] = [float(rng.choice([0.0, 1.0, 0.5, 0.3, 2.0, 1e-3])) for _ in range(n)]
                else:
                    tr[q] = float(A(rng.choice([1.0, 0.5, 2.0, 1e-15, 15.0]) if q not in ("cap", "d") else
                                    rng.choice([-1.0, 0.0, 3.0, 88.0]) if q == "cap" else rng.choice([0.0, 1.0, 7.5, 1e-15, 300.0])))
            m["transform"] = tr
    if sub_depth < 2 and rng.random() < 0.25:
        link = I.LINKS[int(rng.integers(len(I.LINKS)))]
        if link in ("logit", "half_logit") and n != 1:
            link = "identity"
        sub = rand_model(rng, inputs, None if link in ("logit", "half_logit") else n, sub_depth + 1)
        if link in ("identity", "multi_logit") and I.out_len(sub) != n:
            sub.pop("transform", None)
        m["base"] = {"model": sub, "link": link}
        if link == "multi_logit" and rng.random() < 0.5:
            m["base"]["sum"] = "sequential"
    I.verify(m)
    return m


def rand_rows(rng, m, nr):
    vals = set()
    for t in m["trees"]:
        for x in t["test"]:
            if isinstance(x, list):
                vals.update(float(c) for c in x)
                vals.update(c + d for c in x for d in (0.5, 0.99, -0.5))
            elif not math.isnan(x):
                vals.update(_near(x))
    for s in m["slots"]:
        for v in s.get("nan_if", []):
            vals.update(_near(v))
    vals.update([-0.0, -0.5, -0.99, -1.0, 4294967295.0, 4294967296.0, 5e9, math.nan, -math.nan] + list(range(14)))
    if "zero_band" in m:
        vals.update(_near(m["zero_band"]) + [-v for v in _near(m["zero_band"])])
    vals = np.array(sorted(vals, key=lambda v: (math.isnan(v), v)), np.float64)
    X = vals[rng.integers(len(vals), size=(nr, len(m["inputs"])))]
    mix = rng.random(X.shape) < 0.25
    X[mix] = rng.normal(size=int(mix.sum())) * 4
    for mm in I.models(m):                     # encoded columns: 70% list values and their neighbors
        for e in mm.get("encode", ()):
            V = np.array(e["values"])
            pool = np.concatenate([V, V, np.nextafter(V, -np.inf), np.nextafter(V, np.inf), V.astype(np.float32)])
            pick = rng.random(nr) < 0.7
            X[pick, e["in"]] = pool[rng.integers(len(pool), size=int(pick.sum()))]
    return X


def header_rules(h):
    """Portability rule violations in header text: non-ASCII characters (C99 basic source character set only), lines over 4095 characters (C99 guaranteed logical line length)."""
    bad = []
    if not h.isascii():
        bad.append("non-ASCII characters %r" % sorted(set(c for c in h if not c.isascii()))[:5])
    long = max(map(len, h.split("\n")))
    if long > 4095:
        bad.append("line length %d > 4095" % long)
    return bad


def prepare(m, X, api, kw, nm):
    """Builds the header (name nm); float-input functions get rows rounded to f32 first. -> (X, header)."""
    if api == "f32":
        with np.errstate(over="ignore"):
            X = X.astype(np.float32).astype(np.float64)
    h = engine.gen_header(m, nm, api_input=api, **kw)
    bad = header_rules(h)
    if bad:
        raise AssertionError("header %s: %s" % (nm, bad))
    return X, h


def run_batch(batch, args):
    """batch: [(name, model, X, api, gen_header options, header)] (k-th header named m<k>). Runs as C and C++, compares bits with the interpreter -> failure count."""
    items = [(m, X, api, kw) for _, m, X, api, kw, _ in batch]
    refs = [reference(m, X) for m, X, _, _ in items]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="tree2c_f_") as d:
        write_c(items, d, [b[5] for b in batch])
        for lang in ("c", "cxx"):
            for (name, m, X, api, kw, _), (cm, co), (rm, ro) in zip(batch, run_c(items, d, lang, write=False), refs):
                A = m["dtype"]["acc"]
                bm, bo = bits_ne(cm, rm, A), bits_ne(co, ro, A)
                if LIBM_ULP and isinstance(m["base"], dict):   # different libm: models with a sub-model not compared
                    args.libm_skip += lang == "c"
                    continue
                if LIBM_ULP and "transform" in m:     # different libm: ulp tolerance only after the output transform
                    uo = scaled_ulps(co, ro, rm, A)
                    args.libm_max = max(args.libm_max, float(uo.max()))
                    bo = uo > LIBM_ULP
                if bm.any() or bo.any():
                    bad += 1
                    r = int(np.flatnonzero(bm | bo)[0])
                    path = os.path.join(tempfile.gettempdir(), "fuzz_fail_%d_%s.json" % (args.seed, "".join(c if c.isalnum() else "_" for c in name)))
                    I.dump(m, path)
                    print("FAIL %s model %s (api %s %s): margin mismatch rows %d, output %d | e.g. x=%s C=%s/%s interpreter=%s/%s | saved %s"
                          % (lang, name, api, kw, int(bm.sum()), int(bo.sum()), X[r].tolist(), cm[r].tolist(), co[r].tolist(),
                             rm[r].tolist(), ro[r].tolist(), path), flush=True)
    return bad


def fixed_cases(rng):
    """Branches random models miss: [(name, model, api, gen_header options, text the header must contain)].
    {P}/{p} in the required text: header name (upper case / as is)."""
    def model(din, dacc, ni, trees, n=1, **more):
        m = {"inputs": ["x%d" % i for i in range(ni)], "dtype": {"input": din, "acc": dacc}, "n_out": n, "test_op": "<=",
             "slots": [{"in": i} for i in range(ni)], "trees": trees, "base": [0.5] * n, "reduce": "sum", **more}
        I.verify(m)
        return m

    def trees(k, nslot, depth, A, full=False):
        return [dict(rand_tree(rng, nslot, depth, 0.0, lambda: rand_value(rng, NP[A]), full), out=0) for _ in range(k)]
    out = []
    for acc, want in (("f32", "{p}_leaf(uint32_t b)"), ("f64", "static const double {P}_LV[")):   # leaf values in TH or in LV
        out.append(("flat f32/%s" % acc, model("f32", acc, 4, trees(5, 4, 12, acc, True)), "f32", {"layout": "flat", "chains": 4}, want))
    out.append(("flat, 64-bit node words", model("f32", "f32", 33000, trees(1, 33000, 16, "f32", True)), "f32", {"layout": "flat"}, "static const uint64_t {P}_N["))
    out.append(("cbt depth 12", out[0][1], "f64", {"layout": "cbt", "chains": 3}, "cbt depth 12, 3 chains"))
    wide = model("f64", "f64", 140, trees(6, 140, 5, "f64"))                         # 140 slots -> FE uint16
    out += [("FE uint16 cbt", wide, "f64", {"layout": "cbt", "chains": 4}, "uint16_t fe["),
            ("flat, 9-bit slot field", wide, "f32", {"layout": "flat", "chains": 4}, "n & 511u"),
            ("packed, 9-bit slot field", model("f64", "f64", 140, trees(5, 140, 8, "f64", True)), "f32", {"layout": "packed", "chains": 4}, "(n >> 8) & 511u")]
    many = trees(3, 1, 8, "f64", True)
    for i, t in enumerate(many):                                                     # 765 different boundaries in one slot -> 3 tables
        t["test"] = [(255 * i + j - 382) / 128 for j in range(255)]
    out.append(("packed, 765 boundaries in a slot", model("f64", "f64", 1, many), "f64", {"layout": "packed", "chains": 2}, "static const uint32_t {P}_TO[3]"))
    sub = model("f64", "f64", 2, trees(2, 2, 3, "f64"))
    out += [("0 trees", model("f32", "f32", 2, []), "f64", {}, "{P}_NTREES 0"),
            ("0 trees, early stopping", model("f64", "f64", 2, [], n=3, early_stop={"period": 1, "gap": 1.0}), "f64", {}, "{P}_NTREES 0"),
            ("0 outer trees, sub-model", model("f64", "f64", 2, [], zero_band=0.5, base={"model": sub, "link": "identity"}), "f32", {},
             "{p}_b_acc(xs, pm)"),
            ("sub-model with 0 trees", model("f64", "f64", 2, trees(2, 2, 3, "f64"), base={"model": model("f64", "f64", 2, []), "link": "logit"}),
             "f64", {}, "{P}_NTREES 2")]
    named = model("f32", "f32", 3, trees(2, 3, 3, "f32"))
    named["inputs"] = ["a*/b", "c/*d\\ ", "\uc904\n\ubc14\uafc8??/"]
    out.append(("comment escaping", named, "f32", {"model_id": "0123abcd", "about": ["\uc6d0\ubcf8 x*/y /* z", "\ud0ed\t\uc904\n\ubc14\uafc8"]}, '_MODEL_ID "0123abcd"'))
    return out


def api_checks(rng):
    """Invalid layout/model_id -> ValueError; layout rule (pick_layout). -> violations."""
    errs = []
    zero = {"inputs": ["x0", "x1"], "dtype": {"input": "f64", "acc": "f64"}, "n_out": 1, "test_op": "<=", "slots": [{"in": 0}, {"in": 1}],
            "trees": [], "base": [0.0], "reduce": "sum"}
    D = layouts.Cbt.MAX_DEPTH
    full = dict(zero, trees=[dict(rand_tree(rng, 2, D, 0.0, lambda: 0.5, True), out=0, test=[0.5] * (2 ** D - 1))])
    chain = dict(zero, trees=[{"slot": [0] * D, "test": [0.5] * D, "miss_left": [1] * D, "left": [-1 - j for j in range(D)],
                               "right": list(range(1, D)) + [-1 - D], "leaf": [0.5] * (D + 1), "out": 0}])      # one node per level: cbt pads it to 4095 nodes
    few, cat, big = [dict(zero, trees=[{"slot": [0], "test": [[1, c]], "miss_left": [0], "left": [-1], "right": [-2], "leaf": [1.0, 2.0], "out": 0}] * 4)
                     for c in (3, 70000, layouts.Packed.MAX_SET_BYTES)]
    for kw in ({"layout": "CBT"}, {"model_id": 'a"b'}, {"model_id": "a\\b"}, {"model_id": "a\nb"}, {"model_id": "a??/"}, {"model_id": "a b"}):
        try:
            engine.gen_header(full, "m", **kw)
            errs.append("no ValueError: %r" % (kw,))
        except ValueError:
            pass
    for name, m, layout, want in (("full tree", full, "auto", "cbt"), ("one node per level", chain, "auto", "flat"), ("one node per level", chain, "cbt", "cbt"),
                                  ("one node per level, above 512 KB", dict(chain, trees=chain["trees"] * 3000), "auto", "packed"),
                                  ("category 3", few, "auto", "packed"), ("category 70000", cat, "auto", "flat"), ("category 70000", cat, "packed", "packed"), ("category 2^22", big, "packed", "ValueError"),
                                  ("0 trees", zero, "auto", "flat"), ("0 trees", zero, "cbt", "ValueError"), ("0 trees", zero, "packed", "ValueError")):
        try:
            got = engine.pick_layout(m, layout)
        except ValueError:
            got = "ValueError"
        if got != want:
            errs.append("layout %s, %s: %s (expected %s)" % (layout, name, got, want))
    return errs


def asm_checks(rng):
    """Assembly at -O2: the tree loops have no branch that depends on the data (fewer conditional jumps than chains) and, on x86-64, no stack slot
    written narrower than it is read (the load waits until the store has left the store buffer). Both cost time but change no result. -> violations."""
    if len(CC) > 1 or RUN or platform.machine() not in ("x86_64", "AMD64", "aarch64", "arm64"):
        print("assembly not checked: cross compiler or other CPU")
        return []
    jump = re.compile(r"^\s*(?:j(?!mp)\w+|b\.?(?:eq|ne|cs|cc|hs|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)|cbn?z|tbn?z)\s", re.M)
    stack = re.compile(r"^\s*(mov|add|sub|cmp|and|or|xor|adc|sbb|test)(?:[zs]([bw]))?([bwlq])\s+(?:.*, *)?(-?\d*)\(%rsp\)(,?)", re.M)
    errs, width = [], {"b": 1, "w": 2, "l": 4, "q": 8}
    for t in ("f32", "f64"):
        trees = [dict(rand_tree(rng, 40, 7, 0.0, lambda: 0.5, True), out=0, test=rng.normal(size=127).astype(np.float32).tolist()) for _ in range(24)]
        m = {"inputs": ["x%d" % i for i in range(40)], "dtype": {"input": t, "acc": t}, "n_out": 1, "test_op": "<", "slots": [{"in": i} for i in range(40)],
             "trees": trees, "base": [0.0], "reduce": "sum"}
        for name in layouts.LAYOUTS:
            src = engine.gen_header(m, "m", layout=name) + "%s call(const %s *x) { return m_margin(x); }\n" % (C_TYPE[t], C_TYPE[t])
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "m.c"), "w") as f:
                    f.write(src)
                subprocess.run(CC + ["-std=c99", "-O2", "-S", "-o", "m.s", "m.c"], cwd=d, check=True)
                with open(os.path.join(d, "m.s")) as f:
                    s = f.read()
            jumps, wrote, read = len(jump.findall(s)), {}, {}
            for op, src_w, w, slot, is_load in stack.findall(s):
                by = wrote if op == "mov" and not is_load else read
                by[slot] = max(by.get(slot, 0), width[src_w or w])
            if not 0 < jumps < engine.CHAINS:            # 0: assembly not understood
                errs.append("%s %s: %d conditional jumps" % (name, t, jumps))
            errs += ["%s %s: stack slot %s written with %d bytes, read with %d" % (name, t, k or 0, wrote[k], w) for k, w in read.items() if wrote.get(k, w) < w]
    return errs


def fuzz(args):
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    bad = 0
    stats = {"models": 0, "rows": 0, **dict.fromkeys(layouts.LAYOUTS, 0), "sub-models": 0, "categorical": 0, "encode": 0, "linear leaves": 0, "early stopping": 0, "mean": 0}
    B = 20
    for start in range(0, args.fuzz, B):
        batch = []
        for k in range(start, min(start + B, args.fuzz)):
            m = rand_model(rng)
            api = ["f32", "f64"][int(rng.integers(2))]
            X = rand_rows(rng, m, ROWS)
            usable = ["auto"]
            for name in layouts.LAYOUTS:
                try:
                    usable.append(engine.pick_layout(m, name))
                except ValueError:
                    pass
            kw = {"layout": usable[int(rng.integers(len(usable)))], "chains": int(rng.integers(1, 17))}
            X, h = prepare(m, X, api, kw, "m%d" % len(batch))
            batch.append((str(k), m, X, api, kw, h))
            stats[engine.pick_layout(m, kw["layout"])] += 1
            stats["models"] += 1
            stats["rows"] += len(X)
            stats["sub-models"] += isinstance(m["base"], dict)
            stats["categorical"] += any(isinstance(x, list) for t in m["trees"] for x in t["test"])
            stats["encode"] += any("encode" in mm for mm in I.models(m))
            stats["linear leaves"] += any("lin" in t for t in m["trees"])
            stats["early stopping"] += "early_stop" in m
            stats["mean"] += m["reduce"] == "mean"
        bad += run_batch(batch, args)
    print("random %s | %.0f s" % (" | ".join("%s %d" % kv for kv in stats.items()), time.time() - t0))
    if LIBM_ULP:
        print("different libm: %d ulp tolerance after output transform (largest difference %.2g) | %d models with a sub-model not compared"
              % (LIBM_ULP, args.libm_max, args.libm_skip))
    # fixed cases and API contract: rng separate from random models (keeps the seed -> random model mapping)
    t0, rng = time.time(), np.random.default_rng([args.seed, 23])
    batch, errs = [], []
    for name, m, api, kw, want in fixed_cases(rng):
        nm = "m%d" % len(batch)
        X, h = prepare(m, rand_rows(rng, m, ROWS), api, kw, nm)
        if want.format(P=nm.upper(), p=nm) not in h:
            errs.append("%s: %r missing from header" % (name, want))
        batch.append((name, m, X, api, kw, h))
    bad += run_batch(batch, args)
    errs += api_checks(rng) + asm_checks(rng)
    for e in errs:
        print("FAIL", e, flush=True)
    print("%d fixed cases | API contract and assembly checked | %.0f s" % (len(batch), time.time() - t0))
    return bad == 0 and not errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz", type=int, default=400, help="number of random models")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    args.libm_max, args.libm_skip = 0, 0                 # different libm: largest output ulp difference, number of models not compared
    ok = fuzz(args)
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
