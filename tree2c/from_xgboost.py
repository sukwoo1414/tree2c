"""XGBoost model -> IR (docs/IR.md section 4). Reads model files (JSON, UBJSON) without the XGBoost library.

Accepts: file path; with the library installed, also xgboost.Booster and sklearn wrapper (XGBModel) objects
(objects give UBJSON via save_raw; for wrappers the object's missing and best_iteration are used).
Boosters: gbtree and dart only. Tested with models saved by XGBoost 1.7.6 to 3.5.0.
"""
import json
import math
import os
import re

import numpy as np

from . import ubjson
from . import ir as I
from .ir import Unsupported

F32 = np.float32


# objective -> output transform (docs/IR.md section 4.3)
_SIGMOID = {"name": "sigmoid", "a": 1.0, "cap": float(F32(88.7))}
TRANSFORM = {
    **{o: None for o in ("reg:squarederror", "reg:squaredlogerror", "reg:pseudohubererror", "reg:absoluteerror", "reg:linear", "reg:normal",
                         "binary:logitraw", "rank:pairwise", "rank:ndcg", "rank:map")},
    "binary:logistic": _SIGMOID, "reg:logistic": _SIGMOID,
    **{o: {"name": "exp"} for o in ("count:poisson", "reg:gamma", "reg:tweedie", "survival:cox", "survival:aft")},
    "reg:squaredlog1perror": {"name": "expm1"},
    "binary:hinge": {"name": "step"},
    "multi:softprob": {"name": "softmax"}, "multi:softmax": {"name": "argmax"},
    "reg:quantileerror": {"name": "sort"},
    "reg:expectileerror": {"name": "cum_softplus", "eps": float(F32(1e-6))},
}
# base_score (output space) -> margin: XGBoost ProbToMargin in float32 (bit-identical on 1.7.6 to 3.5.0; expectile from 3.3)
_LOGIT = {"binary:logistic", "reg:logistic"}
_LOG = {"count:poisson", "reg:gamma", "reg:tweedie", "survival:cox", "survival:aft"}


def _libm(f, v):
    """libm float function f ("logf", "log1pf", "expm1f") of v (float32)."""
    return F32(getattr(I.libm(), f)(float(v)))


def base_margin(objective, bs):
    """Output-space base_score (f32 list, per output) -> margin-space base (f32 list)."""
    out = []
    for k, b in enumerate(F32(v) for v in bs):
        if objective in _LOGIT:
            with np.errstate(divide="ignore"):
                b = F32(-_libm("logf", F32(F32(1) / b - F32(1))))
        elif objective in _LOG:
            b = _libm("logf", b)
        elif objective == "reg:squaredlog1perror":
            b = _libm("log1pf", b)
        elif objective == "reg:expectileerror" and k > 0:   # output space is cumulative: inverse softplus of (b_k - b_(k-1) - eps)
            x = F32(F32(b - F32(bs[k - 1])) - F32(1e-6))
            b = F32(x + _libm("logf", -_libm("expm1f", -x)))
        out.append(b)
    return out


def _read(src):
    """Path/Booster/wrapper -> (JSON value, wrapper options). load checks that it is an XGBoost model."""
    opts = {}
    if isinstance(src, (str, os.PathLike)):
        with open(src, "rb") as f:
            b = f.read()
        try:
            return json.loads(b.decode("utf-8")), opts
        except ValueError:                                # UnicodeDecodeError and JSONDecodeError are both ValueError
            pass
        try:
            return ubjson.loads(b), opts
        except ubjson.UBJSONError as e:
            raise Unsupported("not XGBoost JSON/UBJSON (%s); for the old binary format, load with XGBoost <= 3.0 and save again as .ubj" % e) from None
    if hasattr(src, "get_booster"):                      # sklearn wrapper (load drops missing if NaN)
        if getattr(src, "missing", None) is not None:
            opts["missing"] = float(src.missing)
        bi = getattr(src, "best_iteration", None)        # absent without early stopping (1.7: last round)
        if bi is not None:
            opts["rounds"] = int(bi) + 1
        src = src.get_booster()
    if hasattr(src, "save_raw"):
        return ubjson.loads(bytes(src.save_raw(raw_format="ubj"))), opts
    raise TypeError("XGBoost model must be a file path, Booster or sklearn wrapper: %r" % type(src))


def _installed_version(saved):
    """xgboost version that build/export compare against (found by importing it); saved if it cannot be imported."""
    try:
        import xgboost
    except ImportError:
        return tuple(saved)
    return tuple(int(x) for x in re.findall(r"\d+", xgboost.__version__)[:3])


def _floats(s):
    """Number or number list ("[a,b]") written as text by XGBoost -> list of values rounded to float32."""
    s = str(s).strip()
    if s.startswith("["):
        s = s[1:-1]
    return [float(F32(float(v))) for v in s.split(",") if v.strip()]


def _int(v, default=0):
    """Parse as int; default on failure."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _leaf_len(t):
    """Leaf length of a tree (output count for vector leaves). Old versions write 0 for scalar leaves."""
    return max(_int(t["tree_param"].get("size_leaf_vector"), 1), 1)


def _tree(t, k, nf, weight):
    """One XGBoost tree -> IR tree (preorder numbering from the root).
    k = tree index (for error messages), weight = DART tree weight (None if absent)."""
    lc, rc = t["left_children"], t["right_children"]
    cond, si, dl = t["split_conditions"], t["split_indices"], t["default_left"]
    st = t.get("split_type") or [0] * len(lc)
    K = _leaf_len(t)
    cats = {}
    for nid, beg, sz in zip(t.get("categories_nodes", []), t.get("categories_segments", []), t.get("categories_sizes", [])):
        cats[int(nid)] = sorted(set(int(c) for c in t["categories"][beg:beg + sz]))
    o = {"slot": [], "test": [], "miss_left": [], "left": [], "right": [], "leaf": []}
    w = F32(1 if weight is None else weight)             # leaf <- f32(leaf * w); unchanged when w = 1

    lw = t.get("leaf_weights") if K > 1 else None    # 3.2+: vector leaves in leaf_weights (leaf index in right_children); before: base_weights

    def leaf(i):
        if K == 1:
            src = [cond[i]]
        elif lw:
            j = int(rc[i])
            src = lw[j * K:(j + 1) * K] if j >= 0 else []
        else:
            src = t["base_weights"][i * K:(i + 1) * K]
        v = [F32(e) * w for e in src]
        if len(v) != K:
            raise Unsupported("tree %d: vector leaf length is not %d" % (k, K))
        o["leaf"].append([float(e) for e in v] if K > 1 else float(v[0]))
        return -len(o["leaf"])

    # (XGBoost node, parent IR node, "left"/"right"). Left first = preorder.
    # Only nodes reachable from the root are copied, so deleted nodes (left in the arrays after pruning) are dropped
    seen, stack = set(), [(0, None, None)]
    while stack:
        i, p, side = stack.pop()
        if not (0 <= i < len(lc)) or i in seen:   # out-of-range child, node reached twice (cycle)
            raise Unsupported("tree %d: invalid child index" % k)
        seen.add(i)
        if lc[i] == -1:
            ref = leaf(i)
        else:
            f = int(si[i])
            if not 0 <= f < nf:
                raise Unsupported("tree %d: feature index %d out of range" % (k, f))
            ref = len(o["slot"])
            o["slot"].append(f)
            o["left"].append(0), o["right"].append(0)
            if int(st[i]) == 1:                   # categorical: XGBoost sends in-set right -> children swapped so in-set goes left
                o["test"].append(cats.get(i, []))
                o["miss_left"].append(0 if int(dl[i]) else 1)
                a, b = rc[i], lc[i]
            else:
                o["test"].append(float(F32(cond[i])))
                o["miss_left"].append(1 if int(dl[i]) else 0)
                a, b = lc[i], rc[i]
            stack += [(int(b), ref, "right"), (int(a), ref, "left")]
        if p is not None:
            o[side][p] = ref
    return o, K


def _category_values(mdl, cat_inputs, names, ver):
    """Training-time category values in XGBoost >= 3.1 models (cats.enc; one entry per feature, empty for non-categorical) -> {name: [value of code c]}.
    ver: version that saved the model. XGBoost < 3.4 cuts non-ASCII strings short: no list for such a column."""
    enc = (mdl.get("cats") or {}).get("enc") or []
    if len(enc) != len(names):
        return {}
    vals = {}
    for i in cat_inputs:
        e = enc[i]
        v = e.get("utf8_bytes") or e.get("values")   # strings: utf8_bytes from 3.5, values (int8) before
        if not v:
            continue
        if "offsets" in e:                        # UTF-8 bytes of all strings, split by offsets
            raw, off = bytes(int(b) & 0xFF for b in v), e["offsets"]
            if ver < (3, 4, 0) and not raw.isascii():
                continue
            v = [raw[a:b].decode("utf-8") for a, b in zip(off, off[1:])]
        vals[names[i]] = list(v)
    return vals


def load(src, missing=None, rounds=None):
    """XGBoost model -> IR (dict).
    missing: non-NaN missing value (nan_if on every slot; None = the sklearn wrapper object's missing).
    rounds: number of leading rounds to use (None = all; for an sklearn wrapper object, up to best_iteration)."""
    js, opts = _read(src)
    if not isinstance(js, dict) or not isinstance(js.get("learner"), dict):
        raise Unsupported("not an XGBoost model (no top-level learner)")
    missing = opts.get("missing") if missing is None else missing
    if missing is not None and math.isnan(missing):
        missing = None                            # NaN is missing by default
    rounds = opts.get("rounds") if rounds is None else rounds
    L = js["learner"]
    ver = tuple(int(v) for v in js.get("version", [0, 0, 0])[:3])
    gb = L["gradient_booster"]
    name = gb.get("name")
    if name not in ("gbtree", "dart"):
        raise Unsupported("XGBoost booster %r is not supported (gbtree, dart only)" % name)
    # DART tree weight location: <= 3.2 {"name": "dart", "gbtree": {"model"}, "weight_drop"},
    # 3.3 {"name": "gbtree", "model", "weight_drop"}, >= 3.4 {"name": "gbtree", "model": {..., "weight_drop"}}
    weights = gb.get("weight_drop")
    if "gbtree" in gb:
        gb = gb["gbtree"]
    mdl = gb["model"]
    if weights is None:
        weights = mdl.get("weight_drop")
    lp = L["learner_model_param"]
    nf = int(lp["num_feature"])
    obj = L["objective"]["name"]
    trees_js = mdl["trees"]
    info = [int(g) for g in mdl.get("tree_info", [0] * len(trees_js))]
    ncls = max(_int(lp.get("num_class")), _int(lp.get("num_target"), 1), 1)
    n_out = max([ncls] + [g + 1 for g in info])
    indptr = mdl.get("iteration_indptr")
    if indptr is None:                            # 1.x (no vector leaves): num_class * num_parallel_tree trees per round
        npt = _int(mdl["gbtree_model_param"].get("num_parallel_tree"), 1) or 1
        per = npt * ncls
        indptr = list(range(0, len(trees_js) + 1, per))
    total = len(indptr) - 1
    use = total if rounds is None else int(rounds)
    if not 1 <= use <= total:
        raise ValueError("rounds=%d must be in 1..%d" % (use, total))
    trees = []
    for k, t in enumerate(trees_js[:int(indptr[use])]):
        o, K = _tree(t, k, nf, weights[k] if weights is not None and k < len(weights) else None)
        if K == 1:
            o["out"] = info[k]
        elif K != n_out:
            raise Unsupported("tree %d: vector leaf length %d != output count %d" % (k, K, n_out))
        trees.append(o)
    bs = _floats(lp["base_score"])
    if len(bs) == 1:
        bs = bs * n_out
    if len(bs) != n_out:
        raise Unsupported("base_score length %d != output count %d" % (len(bs), n_out))
    names = L.get("feature_names") or ["f%d" % i for i in range(nf)]
    if len(names) != nf:
        raise Unsupported("%d feature names != feature count %d" % (len(names), nf))
    slots = [{"in": i} if missing is None else {"in": i, "nan_if": [float(F32(missing))] * 2} for i in range(nf)]
    ir = {"format": I.FORMAT, "version": I.VERSION, "inputs": list(names), "dtype": {"input": "f32", "acc": "f32"}, "n_out": n_out,
          "test_op": "<", "slots": slots, "trees": trees, "base": [float(b) for b in base_margin(obj, bs)], "reduce": "sum"}
    if any(isinstance(x, list) for t in trees for x in t["test"]):
        ir["cat_int"] = "floor"                   # categorical input: fractional part dropped if >= 0 (negative: not in set)
    if not all(math.isfinite(b) for b in ir["base"]):
        raise Unsupported("base_score %s is not finite as a margin (objective %s)" % (bs, obj))
    meta = {"library": "xgboost", "library_version": ".".join(map(str, ver)), "objective": obj, "rounds": use, "total_rounds": total}
    tr = TRANSFORM.get(obj, False)
    if obj == "reg:quantileerror":                # XGBoost >= 3.4.0 sorts quantile outputs at prediction; tree2c follows the version that saved the model
        if ver < (3, 4, 0):
            tr = None
        iv = _installed_version(ver)
        if n_out > 1 and (iv >= (3, 4, 0)) != (ver >= (3, 4, 0)):
            meta["sort_differs"] = ".".join(map(str, iv))   # installed version differs in sorting: expected applies the saving version's rule
    if tr is False:
        meta["transform_unknown"] = True          # unknown objective: margin only (output = margin)
    elif tr:
        ir["transform"] = dict(tr)
    if weights is not None:
        meta["dart"] = True
    best = (L.get("attributes") or {}).get("best_iteration")
    if best is not None:
        meta["best_iteration"] = int(best)
    if missing is not None:
        meta["missing"] = I.num_out(missing, "missing")     # +-inf as "inf"/"-inf" (valid JSON)
    ft = L.get("feature_types") or []
    if "c" in ft:
        meta["categorical_inputs"] = [i for i, x in enumerate(ft) if x == "c"]
        vals = _category_values(mdl, meta["categorical_inputs"], names, ver)
        if vals:
            meta["category_values"] = vals          # C input is the code (same as XGBoost with numpy input)
    ir["meta"] = meta
    return ir


def expected(src, m, X):
    """(margin, output) computed by XGBoost, float64 (rows, cols).
    src = what was passed to load, m = IR from load (uses meta rounds and missing).
    Uses inplace_predict (accepts +-inf); DMatrix for DART before 3.3 (rejects +-inf)."""
    import xgboost as xgb
    if isinstance(src, (str, os.PathLike)):
        bst = xgb.Booster(model_file=os.fspath(src))
    else:
        bst = src.get_booster() if hasattr(src, "get_booster") else src
    meta = m["meta"]
    kw = {"iteration_range": (0, meta["rounds"])}
    miss = float(meta.get("missing", "nan"))
    X = np.ascontiguousarray(X, F32)
    if meta.get("dart") and _installed_version([0, 0, 0]) < (3, 3, 0):   # inplace_predict computes DART trees as (leaf + base - base) * w (differs from Booster.predict)
        ft = bst.feature_types
        dm = xgb.DMatrix(X, missing=miss, feature_names=bst.feature_names, feature_types=ft, enable_categorical=bool(ft and "c" in ft))
        mg, out = bst.predict(dm, output_margin=True, **kw), bst.predict(dm, **kw)
    else:
        mg = bst.inplace_predict(X, predict_type="margin", missing=miss, **kw)
        out = bst.inplace_predict(X, predict_type="value", missing=miss, **kw)
    mg, out = np.asarray(mg, np.float64).reshape(len(X), -1), np.asarray(out, np.float64).reshape(len(X), -1)
    if "sort_differs" in meta:                    # apply the saving version's rule (sort transform in IR or not) to the XGBoost margin
        out = np.array([I.transform(m["transform"], r, F32) for r in mg], np.float64) if "transform" in m else mg.copy()
    return mg, out
