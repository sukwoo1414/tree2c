"""build, check, export: model loading, test rows, expected values, candidate headers, verification, output files (docs/DESIGN.md section 4, docs/USAGE.md section 5)."""
import datetime
import glob
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time

import numpy as np

from . import engine, from_lightgbm, from_sklearn, from_xgboost
from . import ir as I
from .selftest import BuildError, compile_only, compile_run, gen_selftest, pin, run_exe, write_testvec

DEFAULT_CFLAGS, DEFAULT_CC, DEFAULT_CXX = "-O2", "gcc", "g++"
FRONT_ENDS = {"xgboost": from_xgboost, "lightgbm": from_lightgbm, "sklearn": from_sklearn}
_OPTS = {"xgboost": ("rounds", "missing"), "lightgbm": ("rounds", "early_stop"), "sklearn": (), "ir": ()}
LAYOUTS = ("auto",) + engine.LAYOUTS
LANGS = {"cxx": "C++11", "c": "C99"}
UNFUSED = "IR reference interpreter, within FMA rounding of the original"
AUTO_CHAINS = (10, 12, 20)                                   # chain counts timed when chains="auto"


def log(msg):
    """Print a progress message immediately."""
    print(msg, flush=True)


def _write(path, text):
    """Write text to a UTF-8 file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---------------------------------------------------------------- original

class Source:
    """Loaded original model. m = IR, kind = "xgboost", "lightgbm", "sklearn" or "ir", ref = X -> (margin or None, output) computed by the original (None if unavailable),
    model_id = model ID (file: first 16 hex digits of the file sha256; object: first 16 hex digits of the sha256 of the canonical IR loaded without options),
    label = source name, opts = given options (non-None rounds, missing, early_stop; written to the header comment and manifest)."""

    def __init__(self, m, kind, ref, model_id, label, opts=None):
        self.m, self.kind, self.ref, self.model_id, self.label, self.opts = m, kind, ref, model_id, label, opts or {}


def _kind(src, raw):
    """Source kind ("ir", "xgboost", "lightgbm", "sklearn"). raw: file contents (None: src is a model object)."""
    if raw is not None:
        return "lightgbm" if raw.lstrip()[:4] == b"tree" else "ir" if I.FORMAT.encode() in raw else "xgboost"
    for c in type(src).__mro__:
        top = c.__module__.split(".")[0]
        if top in FRONT_ENDS:
            return top
    raise TypeError("unknown source: %r; must be a model file path or an XGBoost, LightGBM or sklearn model object" % type(src))


def numpy_simd_math(info=None):
    """Whether numpy computes f64 exp, log, power with its AVX512 (X86_V4) path, which can differ from libm (AVX2 and lower paths call libm).
    info: np.lib.introspect.opt_func_info() result, for tests."""
    if info is None:
        try:
            info = np.lib.introspect.opt_func_info()
        except AttributeError:                        # numpy < 2.0: no introspection API (not detected)
            return False
    cur = [info.get(f, {}).get(t, {}).get("current", "") for f, t in (("exp", "dd"), ("log", "dd"), ("power", "ddd"))]
    return any("X86_V4" in c or "AVX512" in c for c in cur)


def open_model(src, rounds=None, missing=None, early_stop=None, need_ref=True):
    """Original -> Source. rounds: number of leading rounds to use (XGBoost, LightGBM). missing: missing value other than NaN (XGBoost).
    early_stop: (freq, margin) LightGBM prediction early stopping. need_ref=False: do not require the original library or check
    (model summary; ref is None only when the library is missing)."""
    raw = None
    if isinstance(src, (str, os.PathLike)):
        with open(src, "rb") as f:
            raw = f.read()
    kind = _kind(src, raw)
    if rounds is not None and (int(rounds) != rounds or rounds < 1):   # 0 means "all" in the original
        raise BuildError("rounds must be an integer >= 1: %r" % rounds)
    opts = {"rounds": rounds, "missing": missing, "early_stop": early_stop}
    bad = sorted(k for k, v in opts.items() if v is not None and k not in _OPTS[kind])
    if bad:
        raise BuildError("%s source does not accept option %s" % (kind, ", ".join(bad)))
    if missing is not None and math.isnan(missing):  # NaN is the default missing value (no option)
        opts["missing"] = None
    if early_stop is not None:                        # LightGBM only (checked above). value check and normalization by the front end
        try:
            opts["early_stop"] = from_lightgbm.early_stop_arg(early_stop)
        except ValueError as e:
            raise BuildError(str(e)) from None
    given = {k: v for k, v in opts.items() if v is not None}
    if kind == "ir":
        m, ref = I.loads(raw.decode("utf-8")), None
        if need_ref and "check" not in m:
            raise BuildError("tree2c JSON has no check (expected values of the original); create it with tree2c.export")
    else:
        has_lib = kind == "sklearn" or importlib.util.find_spec(kind) is not None
        if need_ref and not has_lib:
            raise BuildError("%s is not installed (needed for expected values); install it, or build from a tree2c JSON made by tree2c.export where it is installed" % kind)
        F = FRONT_ENDS[kind]
        read = lambda **kw: I.loads(I.dumps(F.load(src, **kw)))   # noqa: E731  same canonical form and checks as tree2c JSON
        m = read(**{k: opts[k] for k in _OPTS[kind]})
        ref = (lambda X: F.expected(src, m, X)) if has_lib else None
    if raw is not None:                               # model ID from the file only (options in the header comment and manifest)
        mid = hashlib.sha256(raw).hexdigest()[:16]
    else:                                             # object: IR without options
        mid = hashlib.sha256(I.dumps(read() if given else m).encode()).hexdigest()[:16]
    label = os.path.abspath(src) if isinstance(src, (str, os.PathLike)) else type(src).__name__
    return Source(m, kind, ref, mid, label, given)


def _accepts(ref, x):
    """Whether the original predictor ref accepts row x without error."""
    try:
        ref(x)
        return True
    except Exception:  # noqa: BLE001  error types differ by library
        return False


def _cast(X, t):
    """X rounded to IR type t (f32, f64), as a double array (+-inf on overflow)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(X, np.float64).astype(I.DT[t]).astype(np.float64)


def _filter(X, inf_ok, nan_ok):
    """Drop rows with +-inf (unless inf_ok) or NaN (unless nan_ok) -> (remaining rows, number dropped)."""
    keep = np.ones(len(X), bool)
    if not inf_ok:
        keep &= ~np.isinf(X).any(1)
    if not nan_ok:
        keep &= ~np.isnan(X).any(1)
    return X[keep], int((~keep).sum())


def _reference(s, X, ulp=2):
    """Expected values from the original (margin or None, output or None, fused). Output None for an objective with unknown output transform (margin only).
    fused: see unfused."""
    mg, out = s.ref(X)
    if s.m.get("meta", {}).get("transform_unknown"):
        out = None
    mg, out, fused = unfused(s.m, X, mg, out, ulp)
    if fused:
        log("  note: the installed %s adds products with FMA on this CPU; its results are within rounding error of the header, not bit-identical "
            "(docs/COMPATIBILITY.md section 2)" % s.kind)
    return mg, out, fused


def _adds_products(m):
    """Whether the original adds products at prediction time: XGBoost DART (weight x leaf), LightGBM linear leaves, GradientBoosting (learning rate x leaf)."""
    meta = m.get("meta", {})
    return "dart" in meta or meta.get("estimator", "").startswith("Gradient") or any("lin" in t for x in I.models(m) for t in x["trees"])


def _fma_bound(m, X, margin):
    """Largest possible margin difference (rows, margins) between products added with one rounding (FMA) and with two."""
    size, ops, aX = np.abs(margin).astype(np.float64), 0, np.nan_to_num(np.abs(X), nan=0.0, posinf=np.inf)
    for x in I.models(m):
        for t in x["trees"]:
            big, k = np.max(np.abs(t["leaf"])), 0
            for c, ins, ws in t.get("lin", ()):
                big, k = np.maximum(big, abs(c) + sum(aX[:, f] * abs(w) for f, w in zip(ins, ws))), max(k, len(ins))
            col = [t["out"]] if x is m and "out" in t else slice(None)   # sub-model trees count for every margin
            size[:, col] += np.reshape(big, (-1, 1))
            ops += 1 + k
    return 2 * max(np.finfo(I.DT[x["dtype"]["acc"]]).eps for x in I.models(m)) * ops * size


def unfused(m, X, mg, out, ulp=2, arm64=platform.machine().lower() in ("arm64", "aarch64")):
    """Expected values without FMA -> (margin, output, fused). ARM64 builds of the libraries can round a product and a sum once; the IR rounds twice, as x86 builds do.
    ARM64, model that adds products, margin mg not bit-identical to ir.predict (fused): returns the values of ir.predict, after checking that
    mg is within the rounding error bound and that out follows from mg (ulp). Otherwise returns mg, out unchanged."""
    if not arm64 or mg is None or not _adds_products(m):
        return mg, out, False
    ref = [I.predict(m, r) for r in X]
    rm, ro = (np.array([r[k] for r in ref], np.float64) for k in (0, 1))
    if rm.shape != mg.shape or np.array_equal(rm, mg, equal_nan=True):
        return mg, out, False

    def off(a, b, tol):
        return ~((a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)).all(1)
    with np.errstate(all="ignore"):
        bad = off(mg, rm, _fma_bound(m, X, mg))
        if out is not None:
            bad |= off(np.array([I.output(m, r) for r in mg], np.float64), out, ulp * np.spacing(np.abs(out).astype(I.DT[m["dtype"]["acc"]])))
    if bad.any():
        raise BuildError("the original differs from the IR by more than FMA rounding in %d of %d rows" % (bad.sum(), len(X)))
    return rm, None if out is None else ro, True


def _accepted(s):
    """Whether the original accepts +-inf and NaN inputs -> (inf_ok, nan_ok).
    tree2c JSON: the check rows decide (export includes only values the original accepts)."""
    m = s.m
    if s.kind == "ir":
        Xc = np.array(m["check"]["x"], np.float64)
        return bool(np.isinf(Xc).any()), bool(np.isnan(Xc).any())
    probe = np.zeros((1, len(m["inputs"])))
    return _accepts(s.ref, probe + np.inf), _accepts(s.ref, probe + np.nan)


def export(src, path=None, data=None, *, n_real=2000, n_synth=2000, seed=0, **opts):
    """Original -> tree2c JSON (IR + check = expected values computed by the original). Writes to path if given; returns the IR (dict).
    For build on a machine without the original library (sklearn: always).
    data: real input rows (as build; up to n_real rows sampled). n_synth: synthetic boundary rows (f64 input: also a copy cast to f32).
    opts: rounds, missing, early_stop."""
    s = open_model(src, **opts)
    if s.kind == "ir":
        raise BuildError("already a tree2c JSON")
    m, t = s.m, s.m["dtype"]["input"]
    _warn_simd(s)
    inf_ok, nan_ok = _accepted(s)
    rows = [I.test_rows(m, n_synth, seed=seed, inf=inf_ok, nan=nan_ok)]
    if t == "f64":                                    # rows for build with f32 api (f64 boundary values are not exact in f32)
        rows.append(_cast(rows[0], "f32"))
    if data is not None:
        rows.append(_cast(_data_rows(data, m["inputs"], _auto_names(m["inputs"]), n_real, seed), t))
    Xc, _ = _filter(np.concatenate(rows), inf_ok, nan_ok)
    if not len(Xc):
        raise BuildError("no test rows; give real data (data) or synthetic rows (n_synth)")
    mg, out, fused = _reference(s, Xc)
    if out is None:
        if m["reduce"] != "sum" or "transform" in m:
            raise BuildError("objective with unknown output transform; cannot make check output")
        out = mg
    m["check"] = {"x": Xc.tolist(), "out": out.tolist()}
    if mg is not None:
        m["check"]["margin"] = mg.tolist()
    if fused:
        m["meta"]["check_unfused"] = True
    I.verify(m)
    if path is not None:
        I.dump(m, path)
    return m


# ---------------------------------------------------------------- test rows

def _columns(X, names, by_pos=False):
    """Select DataFrame columns in names order. by_pos (model trained without names): by name if all those columns exist, else by position.
    -> float64 (rows, len(names))."""
    if hasattr(X, "columns"):
        miss = [c for c in names if c not in X.columns]
        if miss and not by_pos:
            raise BuildError("columns missing from data: %s" % miss[:5])
        X = (X if miss else X[list(names)]).to_numpy(dtype=np.float64)
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise BuildError("data shape %s; expected %d inputs (column order = model input order)" % (X.shape, len(names)))
    return X


def _data_rows(data, inputs, by_pos, n_max, seed):
    """Real input rows (path, glob, array, DataFrame) -> float64 (up to n_max rows chosen by seed, input count).
    by_pos: model trained without names: if columns named inputs are missing, accept columns by position (_columns)."""
    X = read_data(data, inputs, by_pos) if isinstance(data, (str, os.PathLike)) else _columns(data, inputs, by_pos)
    if len(X) > n_max:                                # random sample, row order kept
        X = X[np.sort(np.random.default_rng(seed).choice(len(X), n_max, replace=False))]
    return X


def read_data(path, cols, by_pos=False):
    """Real input rows -> float64 (rows, input count). .npy (2-D), .parquet, .csv, .feather; glob pattern (e.g. 'data/*.parquet'): concatenated.
    cols = column names (model input order); non-.npy files: those columns in that order. by_pos: by position if those columns are missing (_columns)."""
    path = os.fspath(path)
    paths = sorted(glob.glob(path)) if any(ch in path for ch in "*?[") else [path]
    if not paths:
        raise BuildError("data file not found: %s" % path)
    parts = []
    for p in paths:
        if not os.path.isfile(p):
            raise BuildError("data file not found: %s" % p)
        ext = os.path.splitext(p)[1].lower()
        if ext == ".npy":
            parts.append(np.asarray(np.load(p), np.float64))
            continue
        import pandas as pd
        if ext == ".parquet":                         # read only the needed columns when all exist (else _columns reports or maps by position)
            import pyarrow.parquet as pq
            df = pd.read_parquet(p, columns=list(cols) if set(cols) <= set(pq.read_schema(p).names) else None)
        elif ext in (".csv", ".feather"):
            df = {".csv": pd.read_csv, ".feather": pd.read_feather}[ext](p)
        else:
            raise BuildError("unknown data format: %s" % p)
        parts.append(_columns(df, cols, by_pos))
    return _columns(np.concatenate(parts), cols)


def parse_names(s):
    """Input name list: sequence (list, pandas Index ...), 'a,b,c', '@file' (one per line / JSON list / {"cols": [...]}), '@file.json#key'
    (that key in the JSON, dots for nesting)."""
    if not isinstance(s, str):
        return [str(c) for c in s]
    if s.startswith("@"):
        path, _, key = s[1:].partition("#")
        with open(path, encoding="utf-8") as f:
            txt = f.read()
        try:
            v = json.loads(txt)
        except json.JSONDecodeError:
            if key:
                raise BuildError("'#key' is only for JSON files: %s" % s) from None
            return [ln.strip() for ln in txt.splitlines() if ln.strip()]
        for k in (key.split(".") if key else []):
            if not isinstance(v, dict) or k not in v:
                raise BuildError("key '%s' not in JSON: %s" % (k, s))
            v = v[k]
        if isinstance(v, dict):
            if "cols" not in v:
                raise BuildError("JSON value is not a list (and has no key 'cols'): %s; select one with '@file#key'" % s)
            v = v["cols"]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise BuildError("input names must be a list of strings: %s" % s)
        return list(v)
    return [c.strip() for c in s.split(",") if c.strip()]


def _auto_names(names):
    """Whether names are auto-assigned for a model trained without names (XGBoost and sklearn front ends f0 ..., LightGBM Column_0 ..., x0 ... common in hand-made IR)."""
    return any(all(nm == p % i for i, nm in enumerate(names)) for p in ("f%d", "Column_%d", "x%d"))


# ---------------------------------------------------------------- build

def describe(s):
    """Model summary (info command, manifest): kind, library, objective, tree count, depth, input/output counts, types, output transform, rounds."""
    m, meta = s.m, s.m.get("meta", {})
    subs = list(I.models(m))
    return dict(
        kind=s.kind, library=" ".join(x for x in (meta.get("library", s.kind), meta.get("library_version", "")) if x),
        **({"model_format": meta["model_format"]} if "model_format" in meta else {}),
        model=meta.get("objective") or meta.get("estimator") or "",
        trees=sum(len(x["trees"]) for x in subs), sub_models=len(subs) - 1,
        depth=max([0] + [engine.tree_depth(t) for x in subs for t in x["trees"]]),
        inputs=len(m["inputs"]), n_margin=m["n_out"], n_out=I.out_len(m), dtype="%s/%s" % (m["dtype"]["input"], m["dtype"]["acc"]),
        transform=(m.get("transform") or {}).get("name", "none"), reduce=m["reduce"],
        rounds="%s/%s" % (meta["rounds"], meta["total_rounds"]) if "rounds" in meta else None)


def _split(out):
    """Header path DIR/STEM.h -> (DIR, STEM)."""
    d, f = os.path.split(os.fspath(out))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.h", f):
        raise BuildError("header path must end in a file name like model.h: %r" % os.fspath(out))
    return d or ".", f[:-2]


def _check_args(name, api, layout, chains, ulp, core):
    """Check build arguments before reading the original. Returns the candidate chain counts."""
    pin(core)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise BuildError("name (default: header file name) must be a C identifier: %r" % name)
    if int(ulp) != ulp or ulp < 0:
        raise BuildError("ulp must be an integer >= 0: %r" % ulp)
    if api is not None and api not in engine.C_TYPE:
        raise BuildError("api must be f32 or f64: %r" % api)
    if layout not in LAYOUTS:
        raise BuildError("layout must be one of %s: %r" % (", ".join(LAYOUTS), layout))
    if chains == "auto":
        return AUTO_CHAINS
    if not re.fullmatch(r"0*[1-9][0-9]*", str(chains)):   # int, or text from the command line
        raise BuildError("chains must be auto or an integer >= 1: %r" % (chains,))
    return (int(chains),)


def _apply_names(m, names, unnamed):
    """Match expected input names and order (names) with the model. Model trained without names (unnamed): assign those names (no effect on computation).
    Also renames the keys of meta.category_values (keyed by input name)."""
    if len(names) != len(m["inputs"]):
        raise BuildError("%d input names != %d model inputs" % (len(names), len(m["inputs"])))
    if unnamed:
        clash = [(i, nm) for i, nm in enumerate(names) if nm in m["inputs"] and m["inputs"][i] != nm][:5]
        if clash:                                     # model may use f0, f1 ... as real names
            raise BuildError("given names %s are at other positions in the model inputs; input order may have changed" % clash)
        old, cv = m["inputs"], m.get("meta", {}).get("category_values")
        if cv:
            m["meta"]["category_values"] = {names[old.index(k)]: v for k, v in cv.items()}
        for x in I.models(m):
            x["inputs"] = list(names)
    elif m["inputs"] != names:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(m["inputs"], names)) if a != b][:5]
        raise BuildError("model input names or order differ from expected (first differences %s); actual input order may have changed" % diff)


def _warn_simd(s):
    """Warn when sklearn expected values come from numpy's AVX512 exp/log/power (numpy_simd_math)."""
    if s.kind == "sklearn" and numpy_simd_math():
        log("  warning: numpy on this machine computes f64 exp, log, power with AVX512, not libm; sklearn values that use them can differ from "
            "the C code (docs/COMPATIBILITY.md section 2). To avoid it: NPY_DISABLE_CPU_FEATURES=\"X86_V4 AVX512F AVX512_SKX\"")


def _log_model(s, d, rounds, api):
    """Log the model summary and warnings (api: input type the function takes)."""
    m, meta = s.m, s.m.get("meta", {})
    if meta.get("best_iteration") is not None and rounds is None and meta["best_iteration"] + 1 != meta["rounds"]:
        log("  warning: model has best_iteration=%d; using %d rounds. For the best rounds only: rounds=%d"
            % (meta["best_iteration"], meta["rounds"], meta["best_iteration"] + 1))
    log("model: %s, %s, %s, trees %d%s, max depth %d, inputs %d, margin %d, outputs %d (%s), types %s, ID %s"
        % (s.label, d["library"], d["model"], d["trees"], " (sub-models %d)" % d["sub_models"] if d["sub_models"] else "", d["depth"],
           d["inputs"], d["n_margin"], d["n_out"], d["transform"], d["dtype"], s.model_id))
    if meta.get("transform_unknown"):
        log("  warning: objective with unknown output transform; output = margin (verified on margin only)")
    _warn_simd(s)
    inexact = [m["inputs"][e["in"]] for e in m.get("encode", ()) if api == "f32" and any(float(np.float32(v)) != v for v in e["values"])]
    if inexact:
        log("  warning: inputs %s have category values not exact in float (0.1, 16777217, etc.). float input cannot reach those categories"
            " (same as sklearn given a float32 array). To accept the exact category values: api=f64" % inexact[:5])
    if meta.get("sort_differs"):
        log("  warning: quantile output sorting follows XGBoost %s that saved the model (%s). Installed %s: %s; Python predict in this environment "
            "can give a different output order for some rows (margin is the same)" % (meta["library_version"], "sorted" if "transform" in m else "unsorted",
                                                        meta["sort_differs"], "unsorted" if "transform" in m else "sorted"))


def _expected(s, d, api, real, n_synth, seed, inf_ok, nan_ok, ulp):
    """Test rows and expected values -> (X, row counts {name: count}, expected margin or None, expected output or None, description of expected values).
    Test rows = real rows (real, already sampled) + synthetic boundary rows for an original model, check rows for tree2c JSON (exact in the api type).
    Expected values = computed by the original. tree2c JSON: check rows use the check values, real rows the IR reference interpreter (ir.predict)."""
    m = s.m
    parts = {} if real is None else {"real": real}
    if s.kind == "ir":
        c = m["check"]
        Xc = np.array(c["x"], np.float64)
        keep = ((_cast(Xc, api) == Xc) | np.isnan(Xc)).all(1)
        if not keep.any():
            raise BuildError("no check rows exact in the api type (%s)" % api)
        parts["check"] = Xc[keep]
    else:                                             # drop +-inf from overflow in the api type cast if the original rejects +-inf
        parts["synthetic"] = _filter(_cast(I.test_rows(m, n_synth, seed, inf=inf_ok, nan=nan_ok), api), inf_ok, nan_ok)[0]
    X = np.concatenate(list(parts.values()))
    nrows = {k: len(v) for k, v in parts.items()}
    if not len(X):
        raise BuildError("no test rows; give real data (data) or synthetic rows (n_synth)")
    n_orig = nrows["check"] if s.kind == "ir" else len(X)   # rows compared with expected values from the original
    if n_orig < 1000:
        log("  warning: only %d rows compared with expected values from the original (recommended >= 1000)" % n_orig)
    log("test rows: %s (NaN slots %.1f%%, +-inf slots %.1f%%)" % (", ".join("%s %d" % kv for kv in nrows.items()), 100 * np.isnan(X).mean(),
                                                   100 * np.isinf(X).mean()))
    if s.kind == "ir":
        nr = nrows.get("real", 0)
        t0 = time.time()
        pr = [I.predict(m, r) for r in X[:nr]]
        em = (np.concatenate([np.array([p[0] for p in pr], np.float64).reshape(nr, d["n_margin"]), np.array(c["margin"], np.float64)[keep]])
              if "margin" in c else None)
        eo = np.concatenate([np.array([p[1] for p in pr], np.float64).reshape(nr, d["n_out"]), np.array(c["out"], np.float64)[keep]])
        expect = "check rows = %s (check in tree2c JSON)" % (UNFUSED if "check_unfused" in m.get("meta", {}) else "original")
        if nr:
            expect += ", real rows = IR reference interpreter (%.1fs)" % (time.time() - t0)
    else:
        em, eo, fused = _reference(s, X, ulp)
        lib = sys.modules.get(s.kind)                # library used for comparison (may differ from the version that saved the model)
        expect = "%s (%s %s)" % (UNFUSED if fused else "original", s.kind, getattr(lib, "__version__", "?"))
    for k, v, w in (("margin", em, d["n_margin"]), ("output", eo, d["n_out"])):
        if v is not None and v.shape != (len(X), w):
            raise BuildError("original %s shape %s != (%d, %d)" % (k, v.shape, len(X), w))
    return X, nrows, em, eo, expect


def _measure(cands, work, make, stem, tv, cxx, cflags, core):
    """Per candidate chain count: generate a header, compile as C++, run in rotation (3 times each if several candidates).
    Time = minimum, mismatch count = maximum."""
    reps = 3 if len(cands) > 1 else 1
    log("compile %d candidates -> run %d times each in rotation (%s %s, C++, minimum time)%s"
        % (len(cands), reps, cxx, cflags, ", pinned to core %s" % core if core is not None else ""))
    exes = []
    for g in cands:
        dd = os.path.join(work, "chains_%d" % g)
        make(dd, g)
        exes.append(compile_only(dd, stem, cxx, "cxx", cflags))
    runs = [[] for _ in cands]
    for _ in range(reps):
        for rr, (exe, _) in zip(runs, exes):
            rr.append(run_exe(exe, tv, core, "cxx"))
    results = []
    for g, rr, (_, warn) in zip(cands, runs, exes):
        r = dict(rr[0], chains=g, warnings=warn, passed=all(x["passed"] for x in rr))
        r.update({k: min(x[k] for x in rr) for k in ("hot_ns", "l2_ns")})
        r.update({k: max(x[k] for x in rr) for k in ("margin_bad", "out_bad", "both_bad")})
        results.append(r)
        log("  chains %2d | margin diff %d, output diff %d (max %d ulp) | hot %7.1f ns, l2 %7.1f ns"
            % (g, r["margin_bad"], r["out_bad"], r["out_max_ulp"], r["hot_ns"], r["l2_ns"]))
    return results


def _choose(ok):
    """l2 times within 3% (min 1 ns) of the best count as equal (measurement noise); among them the fastest hot, then fewer chains
    -> stable choice for the same model."""
    top = min(r["l2_ns"] for r in ok)
    tol = max(0.03 * abs(top), 1.0)
    return min((r for r in ok if r["l2_ns"] <= top + tol), key=lambda r: (r["hot_ns"], r["chains"]))


def _publish(src_dir, out_dir, stem, tv, manifest):
    """Write the manifest, copy the four output files into the output directory under temporary names, then rename them all
    (a failed copy leaves the directory as it was)."""
    _write(os.path.join(src_dir, stem + "_manifest.json"), json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    os.makedirs(out_dir, exist_ok=True)
    moves = []
    try:
        for suf in (".h", "_selftest.c", "_testvec.bin", "_manifest.json"):
            tmp = os.path.join(out_dir, "." + stem + suf + ".tmp")
            shutil.copy(tv if suf == "_testvec.bin" else os.path.join(src_dir, stem + suf), tmp)
            moves.append((tmp, os.path.join(out_dir, stem + suf)))
    except BaseException:
        for tmp, _ in moves:
            os.remove(tmp)
        raise
    for tmp, dst in moves:
        os.replace(tmp, dst)


def build(src, out, name=None, data=None, feature_names=None, rounds=None, *, missing=None, early_stop=None, api=None,
          layout="auto", chains="auto", cflags=DEFAULT_CFLAGS, cc=DEFAULT_CC, cxx=DEFAULT_CXX, core=None, n_real=20000, n_synth=20000, seed=0,
          ulp=2, work_dir=None):
    """Original -> header out (DIR/STEM.h) and STEM_selftest.c, STEM_testvec.bin, STEM_manifest.json next to it. Returns the manifest dict.
    On failure BuildError or Unsupported (output directory unchanged).
    name: C name prefix (default STEM); e.g. out 'gbm_model.h', name 'gbm' -> gbm_model.h defines gbm_predict.
    data: real input rows (path, glob, array, DataFrame). feature_names: expected input names and order (must match the model's names if it has them).
    api: input type the function takes, "f32" or "f64" (default = model input type). ulp: output ulp tolerance with an output transform (>= 0; margin always 0)."""
    out_dir, stem = _split(out)
    name = stem if name is None else name
    chains = _check_args(name, api, layout, chains, ulp, core)
    t_start = time.time()
    s = open_model(src, rounds=rounds, missing=missing, early_stop=early_stop)
    m, meta = s.m, s.m.get("meta", {})
    api, acc = api or m["dtype"]["input"], m["dtype"]["acc"]
    unnamed = _auto_names(m["inputs"])
    if feature_names is not None:
        _apply_names(m, parse_names(feature_names), unnamed)
    d = describe(s)
    _log_model(s, d, rounds, api)
    try:
        lay = engine.pick_layout(m, layout)
    except I.Unsupported:
        raise
    except ValueError as e:
        raise BuildError(str(e)) from None

    # test rows, expected values
    inf_ok, nan_ok = _accepted(s)
    real = None
    if data is not None:                              # trained without names and no names given: columns by position even if names differ
        real, drop = _filter(_cast(_data_rows(data, m["inputs"], unnamed and feature_names is None, n_real, seed), api), inf_ok, nan_ok)
        if drop:
            log("  dropped %d real rows with values the original rejects (+-inf, NaN)" % drop)
    X, nrows, em, eo, expect = _expected(s, d, api, real, n_synth, seed, inf_ok, nan_ok, ulp)
    tol = int(ulp) if "transform" in m else 0
    log("expected values: %s, margin %s, output %s" % (expect, "bit-identical" if em is not None else "not given by the original (checked via output)",
                                         "within %d ulp" % tol if eo is not None else "not checked"))

    # candidates (chain counts, at most the tree count) -> measure -> choose
    cands = sorted(set(max(1, min(g, len(m["trees"]))) for g in chains))
    keep = work_dir is not None                       # keep the work directory (given, or candidates disagree)
    work = work_dir or tempfile.mkdtemp(prefix="tree2c_%s_" % name)
    os.makedirs(work, exist_ok=True)
    tv = os.path.join(work, "%s_testvec.bin" % stem)
    write_testvec(tv, s.model_id, X, api, acc, em, eo, nrows.get("real", 0))
    about = ["Source: %s" % os.path.basename(s.label), "%s, %s, %d trees, model ID %s" % (d["library"], d["model"], d["trees"], s.model_id)]
    if s.opts or meta.get("rounds") != meta.get("total_rounds"):
        about.append("Build options: %s (not part of the model ID); boosting rounds used %s" % (
            ", ".join("%s=%s" % kv for kv in sorted(s.opts.items())) or "none", d["rounds"] or "-"))

    def make(dd, g):
        os.makedirs(dd, exist_ok=True)
        _write(os.path.join(dd, stem + ".h"), engine.gen_header(m, name, api, lay, g, s.model_id, about))
        _write(os.path.join(dd, stem + "_selftest.c"), gen_selftest(name, stem, api, acc, tol))

    results = _measure(cands, work, make, stem, tv, cxx, cflags, core)
    ok = [r for r in results if r["passed"]]
    if not ok:
        raise BuildError("all candidates differ from the original; work directory %s\n%s" % (work, results[0]["stdout"][-1500:]))
    failed = [r["chains"] for r in results if not r["passed"]]
    if failed:                                        # candidates from one IR must all agree: sign of an engine defect
        log("  warning: candidates with %s chains differ from the original; using the matching ones (possible engine defect). work directory %s"
            % (failed, work))
        keep = True
    best = _choose(ok)
    g = best["chains"]

    # the chosen header passed as C++; check it as C99 -> output files
    best_dir = os.path.join(work, "chains_%d" % g)
    verify = {"cxx": best, "c": compile_run(best_dir, stem, tv, cc, "c", cflags, core)}
    for lang, v in verify.items():
        log("chains %d (%s): margin diff %d, output diff %d (exact %d/%d, max %d ulp), warnings %s, %s"
            % (g, LANGS[lang], v["margin_bad"], v["out_bad"], v["out_exact"], v["rows"] * v["nout"],
               v["out_max_ulp"], "none" if not v["warnings"] else "yes", "PASS" if v["passed"] else "FAIL"))
    if not verify["c"]["passed"]:
        raise BuildError("C99 verification failed; work directory %s" % best_dir)
    with open(os.path.join(best_dir, stem + ".h"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = dict(
        name=name, stem=stem, model_id=s.model_id, source=s.label,
        options={k: I.num_out(v, k) if isinstance(v, float) else v for k, v in s.opts.items()}, **d, input_names=m["inputs"], api=api, acc=acc,
        inf_checked=inf_ok, nan_checked=nan_ok, layout=lay, chains=g, cflags=cflags, compilers=dict(c=cc, cxx=cxx),
        rows=nrows, expected=expect, out_ulp=tol, header_sha256=sha, failed_candidates=failed,
        verify={lang: {k: v[k] for k in ("margin_bad", "out_bad", "out_exact", "out_max_ulp", "hot_ns", "l2_ns", "warnings")}
                for lang, v in verify.items()},
        candidates=[{k: r[k] for k in ("chains", "margin_bad", "out_bad", "hot_ns", "l2_ns")} for r in results],
        created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), build_seconds=round(time.time() - t_start, 1),
        format=engine.FORMAT_VERSION)
    if meta.get("category_values"):                   # categorical columns taken as codes: C input code c = list[c]
        manifest["category_values"] = meta["category_values"]
    _publish(best_dir, out_dir, stem, tv, manifest)
    log("done: %s/%s.h (C names %s_*, layout %s, chains %d, model ID %s) | %.1fs" % (out_dir, stem, name, lay, g, s.model_id, time.time() - t_start))
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return manifest


# ---------------------------------------------------------------- check (target machine, original library not needed)

def check(header, cflags=DEFAULT_CFLAGS, cc=DEFAULT_CC, cxx=DEFAULT_CXX, core=None):
    """Recompile a built header (DIR/STEM.h) on the target machine as C++ and C99 and verify against the test vector next to it.
    Returns (passed, results per language)."""
    pin(core)
    src_dir, stem = _split(header)
    d = tempfile.mkdtemp(prefix="tree2c_check_")
    try:
        for suf in (".h", "_selftest.c"):
            shutil.copy(os.path.join(src_dir, stem + suf), d)
        tv = os.path.join(src_dir, stem + "_testvec.bin")
        res = {lang: compile_run(d, stem, tv, comp, lang, cflags, core) for lang, comp in (("cxx", cxx), ("c", cc))}
        for lang, r in res.items():
            log("%s: %s" % (LANGS[lang], r["stdout"].strip().splitlines()[-2]))
            log("  -> %s%s" % ("PASS" if r["passed"] else "FAIL", "  (warnings)" if r["warnings"] else ""))
        return all(r["passed"] for r in res.values()), res
    finally:
        shutil.rmtree(d, ignore_errors=True)
