"""Compare tree2c with tl2cgen on synthetic models.

Metrics per model and tool:
- source size and compile time (gcc -std=c99 -O2, model sources only, one file at a time)
- object size, split into machine code (.text sections) and data (.rodata, .data, .bss sections)
- single-row latency: back-to-back calls, and one call after reading/writing 64 MB (cache flushed)
- rows whose prediction differs from the original library (bit comparison) and the largest difference in ulp

--scaling: XGBoost model with 10 to 3000 trees; machine code, data, object size, compile time per tree count.

Usage: python benchmarks/compare_tl2cgen.py [--out DIR] [--core N] [--models NAME,...] [--scaling]
Needs: xgboost, lightgbm, scikit-learn, tl2cgen, treelite, gcc, size (binutils); taskset for --core (Linux).
tl2cgen runs with parallel_comp=8: model split into 8 source files, as treelite advises for large models.
Prints a Markdown table and writes DIR/results.json.
"""
import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import tree2c  # noqa: E402
from tree2c.tests.test_engine import bits_ne, ulps  # noqa: E402

CFLAGS = ["-std=c99", "-O2"]
N_TEST = 2000                     # rows compared and timed
N_TRAIN = 20000
TL2CGEN_PARAMS = {"parallel_comp": 8}
COMPILE_LIMIT = 1800              # seconds per source file
SCALE_TREES = (10, 100, 1000, 3000)
CT = {"f32": "float", "f64": "double"}
NP = {"f32": np.float32, "f64": np.float64}

BENCH_C = r"""/* Reads rows.bin, writes out.bin, prints "<back-to-back ns> <after-flush ns>". T, A, NF, NOUT from -D. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void call(const T *x, A *out);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static int cmp(const void *a, const void *b) { double u = *(const double *)a, v = *(const double *)b; return (u > v) - (u < v); }
int main(int argc, char **argv) {
  int nr = atoi(argv[1]), nc = 301;
  T *X = malloc(sizeof(T) * NF * nr);
  A *O = malloc(sizeof(A) * NOUT * nr);
  FILE *f = fopen("rows.bin", "rb");
  if (!X || !O || !f || fread(X, sizeof(T) * NF, nr, f) != (size_t)nr) return 2;
  fclose(f);
  for (int i = 0; i < nr; i++) call(X + (size_t)i * NF, O + (size_t)i * NOUT);
  f = fopen("out.bin", "wb");
  if (!f || fwrite(O, sizeof(A) * NOUT, nr, f) != (size_t)nr) return 2;
  fclose(f);
  double hot = 1e30, *cold = malloc(sizeof(double) * nc);
  for (int r = 0; r < 30; r++) {                         /* back-to-back: per-row mean, fastest of 30 passes */
    double t0 = now();
    for (int i = 0; i < nr; i++) call(X + (size_t)i * NF, O);
    double t = (now() - t0) / nr;
    if (t < hot) hot = t;
  }
  size_t nb = (size_t)64 << 20;                          /* after flush: read/write 64 MB, then time one row; median */
  unsigned char *buf = malloc(nb);
  if (!buf || !cold) return 2;
  memset(buf, 1, nb);
  for (int c = 0; c < nc; c++) {
    for (size_t k = 0; k < nb; k += 64) buf[k] = (unsigned char)(buf[k] + 1);
    double t0 = now();
    call(X + (size_t)(c % nr) * NF, O);
    cold[c] = now() - t0;
  }
  qsort(cold, nc, sizeof(double), cmp);
  printf("%.2f %.2f\n", hot, cold[nc / 2]);
  return buf[0] == 0;
}
"""

CALL_TREE2C = """#include "m.h"
void call(const %(T)s *x, %(A)s *out) { %(body)s }
"""

CALL_TL2CGEN = """#include "header.h"
void call(const %(T)s *x, %(A)s *out) {
  union Entry d[%(NF)d];
  for (int i = 0; i < %(NF)d; i++) {
    if (x[i] != x[i]) d[i].missing = -1; else d[i].fvalue = x[i];
  }
  predict(d, 0, out);
}
"""


def synth(seed, nf, n_cat=0, nan=0.05):
    """Rows and target: n_cat integer columns (codes 0..19) first, then normal columns with NaN cells."""
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_TEST
    X = rng.normal(size=(n, nf))
    X[:, :n_cat] = rng.integers(0, 20, (n, n_cat))
    cell = rng.random(X.shape) < nan
    cell[:, :n_cat] = False
    X[cell] = np.nan
    z = np.nan_to_num(X[:, n_cat:])
    y = 2 * z[:, 0] + np.sin(3 * z[:, 1]) + z[:, 2] * z[:, 3] + 0.3 * rng.normal(size=n)
    if n_cat:
        y += 1.5 * (X[:, 0] % 3 == 0)
    return X.astype(np.float32), y


def classes(y, k):
    """Quantile bins 0..k-1."""
    return np.digitize(y, np.quantile(y, np.linspace(0, 1, k + 1)[1:-1]))


def xgb_model(objective, rounds, depth, nf, k=1):
    """XGBoost model file, treelite model, test rows, original predictions."""
    def make(d):
        import treelite
        import xgboost as xgb
        X, y = synth(1, nf)
        y = classes(y, max(k, 2)) if objective != "reg:squarederror" else y
        p = {"objective": objective, "max_depth": depth, "eta": 0.1, "nthread": 4, "seed": 0}
        if k > 1:
            p["num_class"] = k
        bst = xgb.train(p, xgb.DMatrix(X[N_TEST:], y[N_TEST:]), rounds)
        path = os.path.join(d, "model.json")
        bst.save_model(path)
        return path, treelite.frontend.load_xgboost_model(path), X[:N_TEST], bst.predict(xgb.DMatrix(X[:N_TEST]))
    return make


def lgb_model(objective, rounds, leaves, nf, n_cat=0):
    """LightGBM model file, treelite model, test rows, original predictions."""
    def make(d):
        import lightgbm as lgb
        import treelite
        X, y = synth(2, nf, n_cat)
        y = classes(y, 2) if objective == "binary" else y
        ds = lgb.Dataset(X[N_TEST:], y[N_TEST:], categorical_feature=list(range(n_cat)) if n_cat else "auto")
        b = lgb.train({"objective": objective, "num_leaves": leaves, "learning_rate": 0.1, "num_threads": 4, "verbose": -1,
                       "seed": 0}, ds, rounds)
        path = os.path.join(d, "model.txt")
        b.save_model(path)
        return path, treelite.frontend.load_lightgbm_model(path), X[:N_TEST], b.predict(X[:N_TEST])
    return make


def skl_model(cls, nf, **kw):
    """Fitted scikit-learn regressor, treelite model, test rows, original predictions."""
    def make(d):
        import sklearn.ensemble
        import treelite
        X, y = synth(3, nf)
        est = getattr(sklearn.ensemble, cls)(random_state=0, **kw).fit(X[N_TEST:], y[N_TEST:])
        if "n_jobs" in est.get_params():
            est.set_params(n_jobs=1)                     # reference: trees summed in order (n_jobs >= 2 sums in thread order)
        return est, treelite.sklearn.import_model(est), X[:N_TEST], est.predict(X[:N_TEST])
    return make


MODELS = {
    "xgb_reg": ("XGBoost regression, 500 trees, depth 6, 50 inputs", xgb_model("reg:squarederror", 500, 6, 50)),
    "xgb_bin": ("XGBoost binary:logistic, 300 trees, depth 8, 50 inputs", xgb_model("binary:logistic", 300, 8, 50)),
    "xgb_multi": ("XGBoost multi:softprob, 5 classes x 100 rounds, depth 6, 30 inputs", xgb_model("multi:softprob", 100, 6, 30, 5)),
    "lgb_bin": ("LightGBM binary, 500 trees, 63 leaves, 50 inputs", lgb_model("binary", 500, 63, 50)),
    "lgb_cat": ("LightGBM regression, 300 trees, 31 leaves, 30 inputs (2 categorical)", lgb_model("regression", 300, 31, 30, 2)),
    "skl_rf": ("scikit-learn RandomForestRegressor, 100 trees, depth 12, 20 inputs",
               skl_model("RandomForestRegressor", 20, n_estimators=100, max_depth=12, n_jobs=4)),
    "skl_hgb": ("scikit-learn HistGradientBoostingRegressor, 300 trees, 31 leaves, 30 inputs",
                skl_model("HistGradientBoostingRegressor", 30, max_iter=300, early_stopping=False)),
}


def sh(cmd, cwd, timeout=None):
    """Run, raise with output on failure."""
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError("%s\n%s%s" % (" ".join(cmd), r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout


def obj_size(paths, cwd):
    """Bytes of the objects: machine code (.text*) and data (.rodata*, .data*, .bss*)."""
    code = data = 0
    for ln in sh(["size", "-A"] + paths, cwd).split("\n"):
        if ln.startswith(".text"):
            code += int(ln.split()[1])
        elif ln.startswith((".rodata", ".data", ".bss")):
            data += int(ln.split()[1])
    return {"code_bytes": code, "data_bytes": data}


def prepare(tool, wd, model_srcs, call_src, T, A, nf, nout, X):
    """Compile model sources (timed) and the harness; write rows. Returns metrics."""
    with open(os.path.join(wd, "call.c"), "w") as f:
        f.write(call_src)
    with open(os.path.join(wd, "bench.c"), "w") as f:
        f.write(BENCH_C)
    X.astype(NP[T]).tofile(os.path.join(wd, "rows.bin"))
    r, objs = source_metrics(wd, model_srcs, "call.c")
    defs = ["-DT=" + CT[T], "-DA=" + CT[A], "-DNF=%d" % nf, "-DNOUT=%d" % nout]
    sh(["gcc"] + CFLAGS + defs + ["-c", "-o", "bench.o", "bench.c"], wd)
    sh(["gcc", "-o", "bench"] + objs + ["bench.o", "-lm"], wd)
    return dict(r, tool=tool)


def source_metrics(wd, model_srcs, unit):
    """Size of the model sources; compile time and object size of the .c files and unit (the file including the header).
    Returns (metrics, object files)."""
    objs, sec = [], 0.0
    for s in [p for p in model_srcs if p.endswith(".c")] + [unit]:
        o = s[:-2] + ".o"
        t0 = time.perf_counter()
        sh(["gcc"] + CFLAGS + ["-c", "-o", o, s], wd, COMPILE_LIMIT)
        sec += time.perf_counter() - t0
        objs.append(o)
    return dict(obj_size(objs, wd), c_bytes=sum(os.path.getsize(os.path.join(wd, p)) for p in model_srcs), compile_s=round(sec, 2)), objs


def compare(wd, A, ref, nout):
    """Rows differing from the original (any output bit) and largest difference in ulp."""
    out = np.fromfile(os.path.join(wd, "out.bin"), dtype=NP[A]).reshape(-1, nout)
    ref = np.asarray(ref, dtype=NP[A]).reshape(len(out), -1)
    return int(bits_ne(out, ref, A).sum()), int(ulps(out, ref, A).max())


def run_one(key, out, core):
    """One model: tree2c build, tl2cgen code generation, compile, compare, time."""
    import tl2cgen
    d = os.path.join(out, key)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    src, tl_model, X, ref = MODELS[key][1](d)
    nf = X.shape[1]

    xd = os.path.join(d, "tree2c")
    t0 = time.perf_counter()
    man = tree2c.build(src, os.path.join(xd, "m.h"), data=X, core=core)
    gen_x = time.perf_counter() - t0
    T, A, nout = man["api"], man["acc"], man["n_out"]
    body = "m_predict(x, out);" if nout > 1 else "*out = m_predict(x);"
    rx = prepare("tree2c", xd, ["m.h"], CALL_TREE2C % {"T": CT[T], "A": CT[A], "body": body}, T, A, nf, nout, X)
    rx.update(gen_s=round(gen_x, 1), layout="%s, %d chains" % (man["layout"], man["chains"]))

    td = os.path.join(d, "tl2cgen")
    t0 = time.perf_counter()
    tl2cgen.generate_c_code(tl_model, dirpath=td, params=TL2CGEN_PARAMS)
    gen_t = time.perf_counter() - t0
    hdr = open(os.path.join(td, "header.h")).read()
    Tt = "f64" if "double fvalue" in hdr else "f32"
    At = "f64" if "double* result" in hdr else "f32"
    srcs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(td, "*.[ch]")))
    rt = prepare("tl2cgen", td, srcs, CALL_TL2CGEN % {"T": CT[Tt], "A": CT[At], "NF": nf}, Tt, At, nf, nout, X)
    rt.update(gen_s=round(gen_t, 1), layout=json.dumps(TL2CGEN_PARAMS))

    pin = ["taskset", "-c", str(core)] if core is not None else []
    best = {}
    for _ in range(3):                                           # alternate tools, keep the minimum
        for wd, r in ((xd, rx), (td, rt)):
            hot, cold = map(float, sh(pin + ["./bench", str(len(X))], wd).split())
            b = best.setdefault(r["tool"], [hot, cold])
            b[0], b[1] = min(b[0], hot), min(b[1], cold)
    for wd, r, a in ((xd, rx, A), (td, rt, At)):
        r["hot_ns"], r["cold_ns"] = best[r["tool"]]
        r["rows_differ"], r["max_ulp"] = compare(wd, a, ref, nout)
        r["rows"] = len(X)
    return {"model": key, "desc": MODELS[key][0], "results": [rx, rt]}


def kb(n):
    """Bytes as KB text, one decimal below 10 KB."""
    return "%.1f" % (n / 1024) if n < 10240 else "{:,}".format(round(n / 1024))


def table(res):
    """Markdown table."""
    lines = ["| Model | Tool | Machine code (`.text`) | Data (`.rodata`, `.data`, `.bss`) | Source size | Compile | Back-to-back | After flush | Rows differing | Max ulp |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in res:
        for r in m["results"]:
            lines.append("| %s | %s | %s KB | %s KB | %s KB | %.2f s | %.1f ns | %.1f ns | %d / %d | %d |" % (
                m["model"], r["tool"], kb(r["code_bytes"]), kb(r["data_bytes"]), kb(r["c_bytes"]), r["compile_s"],
                r["hot_ns"], r["cold_ns"], r["rows_differ"], r["rows"], r["max_ulp"]))
    return "\n".join(lines)


def scaling(out):
    """XGBoost regression, depth 6, 50 inputs, first n rounds for n in SCALE_TREES: source metrics of both tools. tree2c header from
    engine.gen_header with default options (no timing). Returns a list of {trees, tree2c: metrics, tl2cgen: metrics}."""
    import tl2cgen
    import treelite
    import xgboost as xgb
    from tree2c import engine
    from tree2c.build import open_model
    X, y = synth(1, 50)
    bst = xgb.train({"max_depth": 6, "eta": 0.1, "nthread": 4, "seed": 0}, xgb.DMatrix(X[N_TEST:], y[N_TEST:]), max(SCALE_TREES))
    res = []
    for n in SCALE_TREES:
        d = os.path.join(out, "scale_%d" % n)
        shutil.rmtree(d, ignore_errors=True)
        xd, td = os.path.join(d, "tree2c"), os.path.join(d, "tl2cgen")
        os.makedirs(xd)
        path = os.path.join(d, "model.json")
        bst[:n].save_model(path)
        with open(os.path.join(xd, "m.h"), "w") as f:
            f.write(engine.gen_header(open_model(path, need_ref=False).m, "m"))
        with open(os.path.join(xd, "unit.c"), "w") as f:
            f.write('#include "m.h"\nfloat call(const float *x) { return m_predict(x); }\n')
        tl2cgen.generate_c_code(treelite.frontend.load_xgboost_model(path), dirpath=td, params=TL2CGEN_PARAMS)
        srcs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(td, "*.[ch]")))
        with open(os.path.join(td, "unit.c"), "w") as f:
            f.write('#include "header.h"\n')
        res.append({"trees": n, "tree2c": source_metrics(xd, ["m.h"], "unit.c")[0], "tl2cgen": source_metrics(td, srcs, "unit.c")[0]})
        print("trees %d: %s" % (n, res[-1]), flush=True)
    return res


def scaling_table(res):
    """Markdown table (tree2c / tl2cgen per cell)."""
    lines = ["| Trees | Machine code (`.text`) | Data (`.rodata`, `.data`, `.bss`) | Object size | Compile time |", "|---:|---:|---:|---:|---:|"]
    for r in res:
        x, t = r["tree2c"], r["tl2cgen"]
        lines.append("| {:,} | {} / {} KB | {} / {} KB | {} / {} KB | {:.2f} / {:.1f} s |".format(
            r["trees"], kb(x["code_bytes"]), kb(t["code_bytes"]), kb(x["data_bytes"]), kb(t["data_bytes"]),
            kb(x["code_bytes"] + x["data_bytes"]), kb(t["code_bytes"] + t["data_bytes"]), x["compile_s"], t["compile_s"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="bench_out", help="work and result directory (default bench_out)")
    ap.add_argument("--core", type=int, help="CPU core for timing runs")
    ap.add_argument("--models", default=",".join(MODELS), help="comma list of: " + ", ".join(MODELS))
    ap.add_argument("--scaling", action="store_true", help="only the tree count scaling table (writes DIR/scaling.json)")
    a = ap.parse_args()
    import lightgbm
    import sklearn
    import tl2cgen
    import xgboost
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.scaling:
        res = scaling(out)
        with open(os.path.join(out, "scaling.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(scaling_table(res))
        return
    env = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
           "gcc": sh(["gcc", "-dumpfullversion"], out).strip(), "cflags": " ".join(CFLAGS), "tree2c": tree2c.__version__,
           "tl2cgen": tl2cgen.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
           "scikit-learn": sklearn.__version__, "tl2cgen_params": TL2CGEN_PARAMS}
    try:
        env["cpu"] = [ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")][0]
    except (OSError, IndexError):
        pass
    res = []
    for key in a.models.split(","):
        try:
            res.append(run_one(key, out, a.core))
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print("%s: failed: %s" % (key, str(e)[:500]), flush=True)
            continue
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump({"env": env, "models": res}, f, indent=1)
    print(" | ".join("%s %s" % kv for kv in env.items()))
    for m in res:
        print("%s: %s" % (m["model"], m["desc"]))
    print(table(res))


if __name__ == "__main__":
    main()
