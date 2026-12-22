"""LightGBM model -> IR (docs/IR.md section 4). Reads text model files (.txt from save_model) without the LightGBM library.

Accepts: file path; with the library installed, also lightgbm.Booster and sklearn wrapper (LGBMModel) objects
(objects give text via model_to_string(); LightGBM writes up to best_iteration if set).
"""
import importlib.metadata
import json
import math
import os
import re
import sys

import numpy as np

from .ir import FORMAT, VERSION, Unsupported, bitset

KZERO = float(np.float32(1e-35))                 # LightGBM kZeroThreshold: input with |x| <= this is treated as 0


# objective name -> output transform (docs/IR.md section 4.3). "sqrt" handled separately below.
_EXP = {"poisson", "gamma", "tweedie"}
_SQRT_OK = {"regression", "regression_l1", "fair", "quantile", "mape"}    # LightGBM disables sqrt for huber
_IDENTITY = _SQRT_OK | {"huber", "lambdarank", "rank_xendcg", "custom"}
_EARLY_STOP = {"binary", "multiclass", "multiclassova", "lambdarank", "rank_xendcg"}   # objectives where LightGBM uses prediction early stopping


def _atof(s):
    """Objective parameter as LightGBM Common::Atof reads it: integer and fraction digits accumulated separately, so it may differ from
    strtod. LightGBM writes 6 significant digits; exponents (value < 1e-4 or >= 1e6) are not supported."""
    g = re.fullmatch(r"(\d+)(?:\.(\d*))?", s.strip())
    if not g:
        raise Unsupported("cannot parse objective parameter %r" % s)
    value, right, frac = 0.0, 0.0, g[2] or ""
    for c in g[1]:
        value = value * 10.0 + int(c)
    for c in frac:
        right = right * 10.0 + int(c)
    return value + right / 10.0 ** len(frac)


def _lib_version():
    """LightGBM library version: imported lightgbm, else the installed one; None if neither.
    Model files hold no library version (header version=v4 is the file format version -> meta.model_format)."""
    mod = sys.modules.get("lightgbm")
    if getattr(mod, "__version__", None):
        return mod.__version__
    try:
        return importlib.metadata.version("lightgbm")
    except importlib.metadata.PackageNotFoundError:
        return None


def _read(src):
    """Path/Booster/wrapper -> model text."""
    if isinstance(src, (str, os.PathLike)):
        with open(src, encoding="utf-8") as f:
            return f.read()
    if hasattr(src, "booster_"):                  # sklearn wrapper
        src = src.booster_
    if hasattr(src, "model_to_string"):
        return src.model_to_string()
    raise TypeError("LightGBM model must be a file path, Booster or sklearn wrapper: %r" % type(src))


def _kv(lines):
    """"key=value" lines -> dict."""
    return dict(ln.split("=", 1) for ln in lines if "=" in ln)


def _tree(kv, k, K, nf, slot):
    """One tree block (dict of key=value lines) -> IR tree.
    k = tree index, K = trees per round, slot(feature, is Zero type) -> slot index.
    LightGBM child encoding (negative = ~leaf index) matches the IR, so internal node and leaf indices are kept as is."""
    def arr(key, f=float, n=None):
        v = [f(x) for x in kv.get(key, "").split()]
        if n is not None and len(v) != n:
            raise Unsupported("tree %d: %s length %d != %d" % (k, key, len(v), n))
        return v
    nl = int(kv["num_leaves"])
    o = {"out": k % K, "slot": [], "test": [], "miss_left": [], "left": [], "right": [], "leaf": arr("leaf_value", n=nl)}
    if nl > 1:
        sf, th, dt = arr("split_feature", int, nl - 1), arr("threshold", n=nl - 1), arr("decision_type", int, nl - 1)
        o["left"], o["right"] = arr("left_child", int, nl - 1), arr("right_child", int, nl - 1)
        cb, ct = arr("cat_boundaries", int), arr("cat_threshold", int)
        for j in range(nl - 1):
            cat, dleft, mt = dt[j] & 1, (dt[j] >> 1) & 1, (dt[j] >> 2) & 3    # mt: 0 None, 1 Zero, 2 NaN
            if not 0 <= sf[j] < nf:
                raise Unsupported("tree %d: feature index %d out of range" % (k, sf[j]))
            if cat:                               # categorical: in set -> left; NaN, negative -> right
                ci = int(th[j])
                o["slot"].append(slot(sf[j], False))
                o["test"].append(bitset(ct[cb[ci]:cb[ci + 1]]))
                o["miss_left"].append(0)
            else:
                o["slot"].append(slot(sf[j], mt == 1))
                o["test"].append(th[j])
                o["miss_left"].append(dleft if mt else int(0.0 <= th[j]))   # None type: NaN compared as 0
    if kv.get("is_linear", "0") == "1":
        cnt = arr("num_features", int, nl)
        fe, co, const, p, lin = arr("leaf_features", int), arr("leaf_coeff"), arr("leaf_const", n=nl), 0, []
        for li in range(nl):
            lin.append([const[li], fe[p:p + cnt[li]], co[p:p + cnt[li]]])
            p += cnt[li]
        o["lin"] = lin
    return o


def _transform(oname, opar):
    """Objective name and parameters -> output transform (None = identity, False = unknown objective)."""
    if oname in ("binary", "multiclassova"):
        sig = [_atof(s.split(":", 1)[1]) for s in opar if s.startswith("sigmoid:")]
        return {"name": "sigmoid", "a": sig[0] if sig else 1.0}
    if oname == "cross_entropy":
        return {"name": "sigmoid", "a": 1.0}
    if oname == "cross_entropy_lambda":
        return {"name": "softplus"}
    if oname == "multiclass":
        return {"name": "softmax"}
    if oname in _EXP:
        return {"name": "exp"}
    if oname in _SQRT_OK and "sqrt" in opar:
        return {"name": "signed_square"}
    return None if oname in _IDENTITY else False


def early_stop_arg(es):
    """Prediction early stopping (freq, margin) -> (int, float).
    freq: integer >= 1, margin: finite and >= 0 (else ValueError)."""
    try:
        freq, margin = (float(v) for v in es)
    except (TypeError, ValueError):
        raise ValueError("prediction early stopping takes two numbers (freq, margin): %r" % (es,)) from None
    if not (freq.is_integer() and freq >= 1 and math.isfinite(margin) and margin >= 0):
        raise ValueError("prediction early stopping: freq must be an integer >= 1, margin finite and >= 0: %r" % (es,))
    return int(freq), margin


def load(src, early_stop=None, rounds=None):
    """LightGBM model -> IR (dict).
    early_stop: (freq, margin) = prediction early stopping (LightGBM pred_early_stop, _freq, _margin). None = off.
    rounds: number of leading rounds to use (None = all in the file)."""
    txt = _read(src)
    head, sep, rest = txt.partition("\nTree=")
    if not sep:
        raise Unsupported("not a LightGBM text model, or no trees")
    hl = head.splitlines()
    if not hl or hl[0].strip() != "tree":
        raise Unsupported("not a LightGBM text model (first line is not 'tree')")
    hv = _kv(hl)
    nf = int(hv["max_feature_idx"]) + 1
    K = int(hv.get("num_tree_per_iteration", hv.get("num_class", 1)))
    names = hv.get("feature_names", "").split() or ["Column_%d" % i for i in range(nf)]
    if len(names) != nf:
        raise Unsupported("%d feature names != feature count %d" % (len(names), nf))
    avg = "average_output" in (ln.strip() for ln in hl)
    body, _, tail = rest.partition("\nend of trees")
    blocks = body.split("\nTree=")                # first line of each block is the tree index
    total = len(blocks) // K
    if total * K != len(blocks):
        raise Unsupported("%d trees is not a multiple of %d trees per round" % (len(blocks), K))
    use = total if rounds is None else int(rounds)
    if not 1 <= use <= total:
        raise ValueError("rounds=%d must be in 1..%d" % (use, total))

    slots, sid = [], {}

    def slot(f, zero):
        if (f, zero) not in sid:
            sid[(f, zero)] = len(slots)
            slots.append({"in": f, "nan_if": [-KZERO, KZERO]} if zero else {"in": f})
        return sid[(f, zero)]
    trees = [_tree(_kv(b.splitlines()[1:]), k, K, nf, slot) for k, b in enumerate(blocks[:use * K])]

    obj = hv.get("objective", "custom").split()
    oname, opar = (obj[0] if obj else "custom"), obj[1:]
    ir = {"format": FORMAT, "version": VERSION, "inputs": names, "dtype": {"input": "f64", "acc": "f64"}, "zero_band": KZERO,
          "n_out": K, "test_op": "<=", "slots": slots, "trees": trees, "base": [0.0] * K, "reduce": "mean" if avg else "sum"}
    if any(isinstance(x, list) for t in trees for x in t["test"]):
        ir["cat_int"] = "trunc"                   # categorical input: integer truncated toward 0 (static_cast<int>, -1 < x < 0 gives 0)
    meta, lv = {"library": "lightgbm"}, _lib_version()
    if lv:                                        # version used for conversion (not in the file)
        meta["library_version"] = lv
    if hv.get("version"):                         # file format version (LightGBM 2.3 and 3.x write v3, 4.x v4)
        meta["model_format"] = hv["version"]
    meta.update(objective=" ".join(obj), rounds=use, total_rounds=total)
    tr = _transform(oname, opar)
    if tr is False:
        meta["transform_unknown"] = True          # unknown objective: margin only (output = margin)
    elif tr:
        ir["transform"] = tr
    if early_stop is not None:
        freq, margin = early_stop_arg(early_stop)
        if oname in _EARLY_STOP:                  # LightGBM does not use it for other objectives either
            ir["early_stop"] = {"period": freq, "gap": margin}
            meta["pred_early_stop"] = [freq, margin]
    infos = hv.get("feature_infos", "").split()
    cats = [i for i, s in enumerate(infos) if s != "none" and not s.startswith("[")]
    if cats:
        meta["categorical_inputs"] = cats
    for ln in tail.splitlines():
        if ln.startswith("pandas_categorical:"):
            pc = json.loads(ln.split(":", 1)[1])
            if pc:
                meta["pandas_categorical"] = pc     # category values per DataFrame categorical column (code c = values[c]). C input is the code
    ir["meta"] = meta
    return ir


def expected(src, m, X):
    """(margin, output) computed by LightGBM, float64 (rows, cols).
    src = what was passed to load, m = IR from load (uses meta rounds and early stopping)."""
    import lightgbm as lgb
    if isinstance(src, (str, os.PathLike)):
        bst = lgb.Booster(model_file=os.fspath(src))
    else:
        bst = getattr(src, "booster_", src)
    meta = m["meta"]
    kw = {"num_iteration": meta["rounds"]}
    if "pred_early_stop" in meta:
        f, g = meta["pred_early_stop"]
        kw.update(pred_early_stop=True, pred_early_stop_freq=f, pred_early_stop_margin=g)
    X = np.ascontiguousarray(X, np.float64)
    mg, out = bst.predict(X, raw_score=True, **kw), bst.predict(X, **kw)
    return np.asarray(mg, np.float64).reshape(len(X), -1), np.asarray(out, np.float64).reshape(len(X), -1)
