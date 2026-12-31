"""tree2c IR (version 1): read/write (tree2c JSON), verification, reference interpreter. Defined in docs/IR.md.

The IR is a Python dict (same shape as the JSON, numbers are float, "inf" is float('inf'), missing values in check.x are NaN).
  loads(s) / load(path)    tree2c JSON -> IR. Runs verify.
  dumps(ir) / dump(ir, p)  IR -> tree2c JSON (canonical form: read and write again gives identical bytes).
  verify(ir)               conditions of docs/IR.md section 6. Raises IRError on violation.
  predict(ir, x)           reference interpreter, direct port of docs/IR.md section 2 -> (margin, output). Slow (for tests and comparison).
  test_rows(ir, n)         synthetic test rows on split thresholds (for check expected values and build comparison).
Engine-generated C must give margins bit-identical to predict. Output transforms are bit-identical under the same libm.
"""
import bisect
import ctypes
import ctypes.util
import functools
import json
import math

import numpy as np

FORMAT, VERSION = "tree2c-ir", 1
DT = {"f32": np.float32, "f64": np.float64}
DTYPE_PAIRS = (("f32", "f32"), ("f32", "f64"), ("f64", "f64"))
TEST_OPS = ("<", "<=")
CAT_INTS = ("floor", "trunc")                       # categorical input -> integer category (docs/IR.md section 2 step 3). absent: integers only
# output transforms: name -> (required params, optional params)
TRANSFORMS = {"sigmoid": ({"a"}, {"cap"}), "exp": (set(), set()), "expm1": (set(), set()), "softmax": (set(), {"sum", "div"}),
              "argmax": (set(), set()), "step": (set(), set()), "signed_square": (set(), set()),
              "softplus": (set(), set()), "sort": (set(), set()), "cum_softplus": ({"eps"}, set()),
              "isolation": ({"d", "offset"}, set()), "weighted_median": ({"w"}, set())}
TEXT_PARAMS = {"sum": ("pairwise",)}                # text-valued output transform params -> allowed values
LIST_PARAMS = ("div", "w")                          # number-list output transform params
ONE_OUT = ("argmax", "weighted_median")             # output transforms with one output
LINKS = ("identity", "logit", "half_logit", "multi_logit")
LINK_SUMS = {"multi_logit": ("sequential",)}       # links that accept base.sum -> allowed values (absent: pairwise sum, docs/IR.md section 3.5)
MAX_CODES = 2 ** 24                                # max encode list length (codes exact in f32)
EPS = 2.0 ** -52                                   # link clip bound (docs/IR.md section 3.5)
_SUB = ("inputs", "dtype", "encode", "zero_band", "n_out", "test_op", "cat_int", "slots", "trees", "base", "reduce", "early_stop", "transform")
# object (named by the field that holds it) -> its fields in writing order. transform (fields by name) and meta (free) are not listed
FIELDS = {"top": ("format", "version") + _SUB + ("check", "meta"), "model": _SUB, "dtype": ("input", "acc"), "encode": ("in", "values"),
          "slots": ("in", "nan_if"), "trees": ("out", "slot", "test", "miss_left", "left", "right", "leaf", "lin"),
          "base": ("model", "link", "sum"), "early_stop": ("period", "gap"), "check": ("x", "margin", "out")}
_NEED = ("inputs", "dtype", "n_out", "test_op", "slots", "trees", "base", "reduce")   # required fields
_TREE_NEED = ("slot", "test", "miss_left", "left", "right", "leaf")


class IRError(ValueError):
    """IR violates a condition of docs/IR.md."""


class Unsupported(ValueError):
    """Model the IR cannot represent (outside docs/COMPATIBILITY.md). Shared by the front ends."""


def bitset(words):
    """32-bit word list (bitset, bit b of word w = value 32w + b) -> ascending list of set values. Front ends read category sets with it."""
    return [w * 32 + b for w, x in enumerate(words) for b in range(32) if (int(x) >> b) & 1]


def _need(cond, where, msg):
    """IRError("where: msg") if cond is false."""
    if not cond:
        raise IRError("%s: %s" % (where, msg))


# ------------------------------------------------------------------ number notation (docs/IR.md section 3.3)
def num_out(v, where):
    """Number -> tree2c JSON notation (+-inf as "inf"/"-inf", docs/IR.md section 3.3). NaN raises IRError (where: error location)."""
    v = float(v)
    if math.isnan(v):
        raise IRError("%s: NaN numbers are not allowed in the IR" % where)
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def _num_in(v, where, inf_ok=False):
    """JSON number -> float. With inf_ok, also accepts the strings "inf"/"-inf"."""
    if isinstance(v, str):
        _need(inf_ok and v in ("inf", "-inf"), where, "string %r in a number field (\"inf\"/\"-inf\" only in test, nan_if, check)" % v)
        return float(v)
    _need(isinstance(v, (int, float)) and not isinstance(v, bool), where, "not a number: %r" % (v,))
    try:
        return float(v)
    except OverflowError:
        raise IRError("%s: integer too large for a double: %d digits" % (where, len(str(abs(v))))) from None


def _int_in(v, where):
    """Check that v is a JSON integer and return it."""
    _need(isinstance(v, int) and not isinstance(v, bool), where, "not a JSON integer: %r" % (v,))
    return v


def _reject_constant(c):
    """Reject non-JSON number literals (NaN, Infinity) (parse_constant of json.loads)."""
    raise IRError("non-JSON number literal rejected: %s" % c)


# ------------------------------------------------------------------ writing
def _out(v, where, key):
    """Python value of field key -> JSON value: dicts in FIELDS order, integers (bool, numpy included) as int, other numbers by num_out,
    sequences and (sorted) sets as lists. Unknown fields raise IRError."""
    if isinstance(v, dict):
        if key == "meta":
            return v
        names = ["name"] + sorted(set(v) - {"name"}) if key == "transform" else FIELDS[key]
        _obj(v, where, names)
        return {k: _out(v[k], "%s.%s" % (where, k), k) for k in names if k in v}
    if isinstance(v, str):
        return v
    if isinstance(v, (float, np.floating)):
        return None if key == "x" and v != v else num_out(v, where)   # check.x: missing
    if isinstance(v, (int, np.integer, np.bool_)):
        return int(v)
    return [_out(x, where, key) for x in (sorted(v) if isinstance(v, (set, frozenset)) else v)]


def dumps(ir):
    """IR -> tree2c JSON string. Numbers in the shortest decimal form that round-trips f64, fields in docs/IR.md section 3 table order."""
    _need(ir.get("format", FORMAT) == FORMAT, "top", "format must be %r: %r" % (FORMAT, ir.get("format")))
    _need(ir.get("version", VERSION) == VERSION, "top", "unknown version %r (this tree2c writes version %d)" % (ir.get("version"), VERSION))
    o = _out({"format": FORMAT, "version": VERSION, **ir}, "top", "top")
    try:
        return json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:
        raise IRError("meta contains non-JSON numbers (NaN, +-inf)") from None


def dump(ir, path):
    """Write the IR to a tree2c JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(ir))


# ------------------------------------------------------------------ reading
def _obj(v, where, allowed):
    """Check that v is an object with no fields outside allowed."""
    _need(isinstance(v, dict), where, "not an object")
    extra = [k for k in v if k not in allowed]
    _need(not extra, where, "unknown fields %s" % extra)
    return v


def _list(v, where):
    """Check that v is a list."""
    _need(isinstance(v, list), where, "not a list")
    return v


def _parse_model(m, where, kind):
    """Read one JSON model with type checks (kind: "top" or "model" = sub-model)."""
    _obj(m, where, FIELDS[kind])
    for k in _NEED:
        _need(k in m, where, "missing field %s" % k)
    _need(all(isinstance(s, str) for s in _list(m["inputs"], where + ".inputs")), where + ".inputs", "not a list of strings")
    _obj(m["dtype"], where + ".dtype", FIELDS["dtype"])
    _int_in(m["n_out"], where + ".n_out")
    if "encode" in m:
        enc = []
        for i, e in enumerate(_list(m["encode"], where + ".encode")):
            w = "%s.encode[%d]" % (where, i)
            _obj(e, w, FIELDS["encode"])
            _need("in" in e and "values" in e, w, "missing in/values")
            enc.append({"in": _int_in(e["in"], w), "values": [_num_in(v, w + ".values") for v in _list(e["values"], w + ".values")]})
        m["encode"] = enc
    if "zero_band" in m:
        m["zero_band"] = _num_in(m["zero_band"], where + ".zero_band")
    slots = []
    for i, s in enumerate(_list(m["slots"], where + ".slots")):
        w = "%s.slots[%d]" % (where, i)
        _obj(s, w, FIELDS["slots"])
        _need("in" in s, w, "missing in")
        d = {"in": _int_in(s["in"], w)}
        if "nan_if" in s:
            r = _list(s["nan_if"], w + ".nan_if")
            _need(len(r) == 2, w, "nan_if must be [lo, hi]")
            d["nan_if"] = [_num_in(r[0], w, True), _num_in(r[1], w, True)]
        slots.append(d)
    m["slots"] = slots
    for i, t in enumerate(_list(m["trees"], where + ".trees")):
        w = "%s.trees[%d]" % (where, i)
        _obj(t, w, FIELDS["trees"])
        for k in _TREE_NEED:
            _need(k in t, w, "missing field %s" % k)
            _list(t[k], "%s.%s" % (w, k))
        if "out" in t:
            _int_in(t["out"], w + ".out")
        for k in ("slot", "miss_left", "left", "right"):
            for v in t[k]:
                _int_in(v, "%s.%s" % (w, k))
        t["test"] = [[_int_in(c, w + ".test") for c in x] if isinstance(x, list) else _num_in(x, w + ".test", True)
                     for x in t["test"]]
        t["leaf"] = [[_num_in(v, w + ".leaf") for v in x] if isinstance(x, list) else _num_in(x, w + ".leaf")
                     for x in t["leaf"]]
        if "lin" in t:
            lin = []
            for e in _list(t["lin"], w + ".lin"):
                _need(isinstance(e, list) and len(e) == 3 and isinstance(e[1], list) and isinstance(e[2], list),
                      w + ".lin", "not of the form [c, [i...], [w...]]")
                lin.append([_num_in(e[0], w + ".lin"), [_int_in(j, w + ".lin") for j in e[1]],
                            [_num_in(v, w + ".lin") for v in e[2]]])
            t["lin"] = lin
    b = m["base"]
    if isinstance(b, dict):
        _obj(b, where + ".base", FIELDS["base"])
        _need("model" in b and "link" in b, where + ".base", "missing model/link")
        _parse_model(b["model"], where + ".base.model", "model")
    else:
        m["base"] = [_num_in(v, where + ".base") for v in _list(b, where + ".base")]
    if "early_stop" in m:
        es = _obj(m["early_stop"], where + ".early_stop", FIELDS["early_stop"])
        _need("period" in es and "gap" in es, where + ".early_stop", "missing period/gap")
        _int_in(es["period"], where + ".early_stop.period")
        es["gap"] = _num_in(es["gap"], where + ".early_stop.gap")
    if "transform" in m:
        tr = m["transform"]
        _need(isinstance(tr, dict) and isinstance(tr.get("name"), str), where + ".transform", "not {\"name\": name, ...}")
        m["transform"] = {k: _param_in(k, v, where + ".transform." + k) for k, v in tr.items()}
    return m


def _param_in(k, v, where):
    """JSON output transform param -> IR value (name and text as is, number list, number)."""
    if k == "name" or (k in TEXT_PARAMS and isinstance(v, str)):
        return v
    if k in LIST_PARAMS:
        return [_num_in(e, where) for e in _list(v, where)]
    return _num_in(v, where)


def loads(s):
    """tree2c JSON string -> IR (verified)."""
    o = json.loads(s, parse_constant=_reject_constant)
    _need(isinstance(o, dict) and o.get("format") == FORMAT, "top", "not tree2c JSON (format != %r)" % FORMAT)
    _need(type(o.get("version")) is int, "top", "version must be an integer: %r" % (o.get("version"),))
    _need(o["version"] == VERSION, "top", "unknown version %d (this tree2c reads version %d)" % (o["version"], VERSION))
    _parse_model(o, "top", "top")
    _need(isinstance(o.get("meta", {}), dict), "meta", "not an object")
    if "check" in o:
        c = _obj(o["check"], "check", FIELDS["check"])
        for k in c:                                  # missing x values are null
            w = "check." + k
            c[k] = [[math.nan if v is None and k == "x" else _num_in(v, w, True) for v in _list(r, w)] for r in _list(c[k], w)]
    verify(o)
    return o


def load(path):
    """tree2c JSON file -> IR (verified)."""
    with open(path, encoding="utf-8") as f:
        return loads(f.read())


# ------------------------------------------------------------------ verification (docs/IR.md section 6)
def out_len(m):
    """Output length after the output transform."""
    return 1 if m.get("transform", {}).get("name") in ONE_OUT else m["n_out"]


def verify(m, _where="top", _kind="top"):
    """Check all conditions of docs/IR.md section 6, sub-models included. Raises IRError on violation.
    Expects the value types loads produces (section 3.3: integers as int, numbers as float); normalize a Python-built dict with loads(dumps(m))."""
    W = _where
    _obj(m, W, FIELDS[_kind])
    _need(all(k in m for k in _NEED), W, "missing fields %s" % [k for k in _NEED if k not in m])
    ni, n = len(m["inputs"]), m["n_out"]
    # 1. precision, inputs
    _need(isinstance(n, int) and n >= 1, W, "6.1 n_out must be an integer >= 1")
    _need(m["test_op"] in TEST_OPS, W, "6.1 test_op must be \"<\" or \"<=\"")
    _need((m["dtype"].get("input"), m["dtype"].get("acc")) in DTYPE_PAIRS, W, "6.1 dtype pair %r not allowed" % (m["dtype"],))
    A = DT[m["dtype"]["acc"]]
    fin = lambda v: isinstance(v, float) and math.isfinite(v)   # noqa: E731
    exact = lambda v: float(A(v)) == v                          # noqa: E731
    if "encode" in m:
        ins = [e["in"] for e in m["encode"]]
        _need(all(0 <= i < ni for i in ins) and len(set(ins)) == len(ins), W, "6.1 encode in values must be in input range and distinct")
        for e in m["encode"]:
            V = e["values"]
            _need(1 <= len(V) <= MAX_CODES and all(fin(v) for v in V) and all(a < b for a, b in zip(V, V[1:])), W,
                  "6.1 encode[in=%d].values must be a strictly increasing list of 1 to 2^24 finite numbers" % e["in"])
    if "zero_band" in m:
        _need(fin(m["zero_band"]) and m["zero_band"] >= 0, W, "6.1 zero_band must be a finite number >= 0")
    for i, s in enumerate(m["slots"]):
        _need(0 <= s["in"] < ni, W, "6.1 slots[%d].in out of input range" % i)
        if "nan_if" in s:
            lo, hi = s["nan_if"]
            _need(lo <= hi, W, "6.1 slots[%d].nan_if requires lo <= hi" % i)
    _need("cat_int" not in m or m["cat_int"] in CAT_INTS, W, "6.3 cat_int must be one of %s" % ", ".join('"%s"' % c for c in CAT_INTS))
    # 2-5. trees
    for ti, t in enumerate(m["trees"]):
        _verify_tree(m, t, "%s.trees[%d]" % (W, ti), fin, exact)
    # 5. value precision (base), 9. sub-model
    b = m["base"]
    if isinstance(b, dict):
        sm = b["model"]
        _need(b["link"] in LINKS, W, "6.9 unknown link %r" % b["link"])
        _need("sum" not in b or b["sum"] in LINK_SUMS.get(b["link"], ()), W, "6.9 %s link does not accept sum %r" % (b["link"], b.get("sum")))
        _need(sm["inputs"] == m["inputs"], W, "6.9 sub-model inputs differ from the outer model")
        _need("early_stop" not in sm, W, "6.9 sub-model must not have early_stop")
        verify(sm, W + ".base.model", "model")
        sn = out_len(sm)
        if b["link"] in ("identity", "multi_logit"):
            _need(sn == n, W, "6.9 %s link: sub-model output length %d != n_out %d" % (b["link"], sn, n))
        else:
            _need(n == 1, W, "6.9 %s link: outer n_out must be 1" % b["link"])
    else:
        _need(len(b) == n and all(fin(v) and exact(v) for v in b), W, "6.5 constant base must have length n_out, finite values exact in acc")
    # 6. early stopping
    if "early_stop" in m:
        es = m["early_stop"]
        _need(es["period"] >= 1 and fin(es["gap"]) and es["gap"] >= 0, W, "6.6 early_stop: period >= 1, gap finite and >= 0")
        _need(m["dtype"]["acc"] == "f64", W, "6.6 early_stop only with acc f64")
        _need(len(m["trees"]) % n == 0, W, "6.6 early_stop: tree count is not a multiple of n_out")
        _need(all(t.get("out") == i % n for i, t in enumerate(m["trees"])), W, "6.6 early_stop: tree i must have scalar leaves, out = i mod n_out")
    # 7. mean
    _need(m["reduce"] in ("sum", "mean"), W, "6.7 reduce must be \"sum\" or \"mean\"")
    if m["reduce"] == "mean":
        for k in range(n):
            _need(n_trees(m, k), W, "6.7 mean: no tree adds to output %d" % k)
    # 8. output transform
    if "transform" in m:
        tr = m["transform"]
        _need(tr["name"] in TRANSFORMS, W, "6.8 unknown output transform %r" % tr["name"])
        need, opt = TRANSFORMS[tr["name"]]
        ps = set(tr) - {"name"}
        _need(need <= ps <= need | opt, W, "6.8 %s params: %s (required) + %s (optional)" % (tr["name"], sorted(need), sorted(opt)))
        for q in sorted(ps & set(TEXT_PARAMS)):
            _need(tr[q] in TEXT_PARAMS[q], W, "6.8 %s must be one of %s" % (q, ", ".join(TEXT_PARAMS[q])))
        _need(all(fin(tr[q]) and exact(tr[q]) for q in ps if q not in TEXT_PARAMS and q not in LIST_PARAMS), W,
              "6.5 output transform param is not a finite value exact in acc")
        _need(tr["name"] != "isolation" or tr["d"] >= 0, W, "6.8 isolation d must be >= 0")
        _need("div" not in tr or (tr["div"] and all(fin(v) and exact(v) and v > 0 for v in tr["div"])), W,
              "6.8 softmax div must be 1 or more positive finite values exact in acc")
        _need("w" not in tr or (len(tr["w"]) == n and all(fin(v) and v >= 0 for v in tr["w"])), W,
              "6.8 weighted_median w must be n_out finite numbers >= 0")
    # 11. check expected values
    if "check" in m:
        c, D = m["check"], DT[m["dtype"]["input"]]
        _need("x" in c and "out" in c, "check", "6.11 x and out required")
        nr = len(c["x"])
        _need(nr >= 1 and all(len(c[k]) == nr for k in c), "check", "6.11 row counts must be >= 1 and equal")
        _need(all(len(r) == ni for r in c["x"]), "check", "6.11 x row length != input count")
        _need(all(math.isnan(v) or float(D(v)) == v for r in c["x"] for v in r), "check", "6.11 x value not exact in dtype.input")
        for k, wl in (("margin", n), ("out", out_len(m))):
            if k in c:
                _need(all(len(r) == wl for r in c[k]), "check", "6.11 %s row length != %d" % (k, wl))
                _need(all(not math.isnan(v) and float(A(v)) == v for r in c[k] for v in r), "check",
                      "6.11 %s value is NaN or not exact in acc" % k)


def _verify_tree(m, t, w, fin, exact):
    """docs/IR.md section 6.2-6.5 conditions for one tree."""
    ni, n, nslot = len(m["inputs"]), m["n_out"], len(m["slots"])
    _obj(t, w, FIELDS["trees"])
    _need(all(f in t for f in _TREE_NEED), w, "missing fields %s" % [f for f in _TREE_NEED if f not in t])
    # 2. tree shape
    k = len(t["slot"])
    _need(all(len(t[f]) == k for f in ("test", "miss_left", "left", "right")), w, "6.2 internal node list lengths differ")
    _need(len(t["leaf"]) == k + 1, w, "6.2 leaf count must be internal node count + 1")
    seen_n, seen_l = [0] * k, [0] * (k + 1)
    for d in list(t["left"]) + list(t["right"]):
        if d >= 0:
            _need(0 < d < k, w, "6.2 child index %d out of range (root 0 cannot be a child)" % d)
            seen_n[d] += 1
        else:
            _need(-1 - d <= k, w, "6.2 leaf index %d out of range" % (-1 - d))
            seen_l[-1 - d] += 1
    _need(all(v == 1 for v in seen_n[1:]), w, "6.2 internal node does not appear exactly once as a child")
    _need(all(v == (1 if k else 0) for v in seen_l), w, "6.2 leaf does not appear exactly once as a child")
    stack, got = ([0] if k else []), 0
    while stack:
        j = stack.pop()
        got += 1
        stack += [d for d in (t["left"][j], t["right"][j]) if d >= 0]
    _need(got == k, w, "6.2 node unreachable from root (cycle)")
    # 3. nodes
    for j, (s, x) in enumerate(zip(t["slot"], t["test"])):
        _need(0 <= s < nslot, w, "6.3 node %d slot index %d out of range" % (j, s))
        _need(t["miss_left"][j] in (0, 1), w, "6.3 miss_left must be 0 or 1")
        if isinstance(x, list):
            _need(all(0 <= c < 2 ** 32 for c in x) and x == sorted(set(x)), w,
                  "6.3 node %d category set must be ascending, unique integers in [0, 2^32)" % j)
        else:
            _need(not math.isnan(x), w, "6.3 node %d threshold is NaN" % j)
    # 4. leaves, 5. leaf value precision
    if "out" not in t:
        _need(all(isinstance(v, list) and len(v) == n for v in t["leaf"]), w, "6.4 vector leaf must be a list of length n_out")
        _need(all(fin(e) and exact(e) for v in t["leaf"] for e in v), w, "6.5 leaf value not exactly representable in acc")
        _need("lin" not in t, w, "6.4 vector leaf tree must not have lin")
    else:
        _need(0 <= t["out"] < n, w, "6.4 out index out of range")
        _need(all(not isinstance(v, list) for v in t["leaf"]), w, "6.4 scalar leaf tree leaves must be numbers")
        _need(all(fin(v) and exact(v) for v in t["leaf"]), w, "6.5 leaf value not exactly representable in acc")
    if "lin" in t:
        _need(m["dtype"]["acc"] == "f64", w, "6.4 lin only with acc f64")
        _need(len(t["lin"]) == k + 1, w, "6.4 lin length must equal leaf count")
        for c, ins, ws in t["lin"]:
            _need(fin(c) and all(fin(v) for v in ws), w, "6.4 lin values must be finite")
            _need(len(ins) == len(ws) and all(0 <= j < ni for j in ins), w, "6.4 lin input indices or lengths invalid")


def tree_depth(t):
    """Maximum number of internal nodes on a root-to-leaf path."""
    if not t["slot"]:
        return 0
    d, st = 0, [(0, 1)]
    while st:
        j, k = st.pop()
        d = max(d, k)
        st += [(c, k + 1) for c in (t["left"][j], t["right"][j]) if c >= 0]
    return d


def n_trees(m, k):
    """Number of trees adding to output k (vector leaf trees add to all outputs). Denominator of the mean."""
    return sum(1 for t in m["trees"] if t.get("out", k) == k)


# ------------------------------------------------------------------ reference interpreter (docs/IR.md section 2)
@functools.cache
def libm():
    """The libm the C code calls (ctypes). Shared by the reference interpreter and front ends (XGBoost base_score conversion)."""
    lib = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    for f, t in (("expf", ctypes.c_float), ("log1pf", ctypes.c_float), ("logf", ctypes.c_float), ("expm1f", ctypes.c_float),
                 ("exp", ctypes.c_double), ("expm1", ctypes.c_double), ("log1p", ctypes.c_double)):
        getattr(lib, f).restype, getattr(lib, f).argtypes = t, [t]
    for f, t in (("powf", ctypes.c_float), ("pow", ctypes.c_double)):
        getattr(lib, f).restype, getattr(lib, f).argtypes = t, [t, t]
    return lib


def _c(f, A, *args):
    """libm function f as the C engine calls it: f + "f" for float32 A, f for float64 (exp gives inf on overflow; Python math.exp raises)."""
    return A(getattr(libm(), f + "f" if A is np.float32 else f)(*map(float, args)))


def _cat_code(v, how):
    """Slot value v (not NaN) at a categorical node -> integer category (docs/IR.md section 2 step 3, how = cat_int; None: integers only). None if no category."""
    if not math.isfinite(v):
        return None
    if how == "floor":
        return math.floor(v)
    if how == "trunc":
        return math.trunc(v)
    return int(v) if v == int(v) else None


def _left(m, v, te, miss_left):
    """Whether slot value v goes left at test te (docs/IR.md section 2 step 3)."""
    if math.isnan(v):
        return miss_left == 1
    if isinstance(te, list):                         # left if the category is in the set (None, no category, is never in an integer set)
        return _cat_code(v, m.get("cat_int")) in te
    return v <= te if m["test_op"] == "<=" else v < te


def _code(v, values):
    """encode: position of v in the strictly increasing list values, NaN if absent (NaN included)."""
    k = bisect.bisect_left(values, v)
    return float(k) if k < len(values) and values[k] == v else math.nan


def _inputs(m, xs):
    """Step 1: encode (category value -> list position), round to dtype.input, 0 if within zero_band."""
    D, z = DT[m["dtype"]["input"]], m.get("zero_band")
    xs = [float(v) for v in xs]
    for e in m.get("encode", ()):
        xs[e["in"]] = _code(xs[e["in"]], e["values"])
    xs = [float(D(v)) for v in xs]
    return xs if z is None else [0.0 if abs(v) <= z else v for v in xs]


def _slot(s, v):
    """Step 2: value of slot s (NaN if within the nan_if range)."""
    r = s.get("nan_if")
    return math.nan if r is not None and r[0] <= v <= r[1] else v


def _leaf_index(m, t, sv):
    """Leaf index reached by walking tree t with slot values sv."""
    if not t["slot"]:
        return 0
    j = 0
    while True:
        left = _left(m, sv[t["slot"][j]], t["test"][j], t["miss_left"][j])
        c = t["left"][j] if left else t["right"][j]
        if c < 0:
            return -1 - c
        j = c


def _top2_gap(acc):
    """Early stopping h1 - h0 (docs/IR.md section 2 step 5, libstdc++ std::partial_sort order). f64."""
    p = [float(v) for v in acc]
    h0, h1 = (p[0], p[1]) if p[1] > p[0] else (p[1], p[0])
    for v in p[2:]:
        if v > h0:
            h0, h1 = (v, h1) if h1 > v else (h1, v)
    return h1 - h0


def _insertion_sort(x):
    """sort output transform (docs/IR.md section 3.4, libstdc++ __insertion_sort order)."""
    a = list(x)
    for i in range(1, len(a)):
        v = a[i]
        if v < a[0]:
            a[1:i + 1] = a[0:i]
            a[0] = v
        else:
            j = i
            while v < a[j - 1]:
                a[j] = a[j - 1]
                j -= 1
            a[j] = v
    return a


def sequential_sum(a):
    """f64 sequential sum from 0. sum() is avoided (Python 3.12+ uses compensated summation, values differ)."""
    r = 0.0
    for v in a:
        r += float(v)
    return r


def pairwise_sum(a):
    """numpy pairwise sum order (docs/IR.md section 3.5)."""
    n = len(a)
    if n < 8:
        return sequential_sum(a)
    if n <= 128:
        r, i = list(a[:8]), 8
        while i + 8 <= n:
            for j in range(8):
                r[j] += a[i + j]
            i += 8
        s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for v in a[i:]:
            s += v
        return s
    h = n // 2
    h -= h % 8
    return pairwise_sum(a[:h]) + pairwise_sum(a[h:])


def _clip(v):
    """Clip a probability to [eps, 1-eps] (link clip, docs/IR.md section 3.5)."""
    return min(max(v, EPS), 1.0 - EPS)


def _logit(q):
    """log(q / (1 - q)). For 0.3 <= q <= 0.65, a difference of two log1p (docs/IR.md section 3.5)."""
    if q < 0.3 or q > 0.65:
        return math.log(q / (1.0 - q))
    s = 2.0 * (q - 0.5)
    return math.log1p(s) - math.log1p(-s)


def link(name, p, sum_=None):
    """Sub-model output p -> base (f64, docs/IR.md section 3.5). sum_: multi_logit log sum order ("sequential"; None: pairwise sum).
    math.log/exp/log1p call libm directly (values in [eps, 1-eps] do not overflow)."""
    p = [float(v) for v in p]
    if name == "identity":
        return p
    if name in ("logit", "half_logit"):
        r = _logit(_clip(p[-1]))
        return [r * 0.5 if name == "half_logit" else r]
    if name == "multi_logit":
        q = [_clip(v) for v in p]
        L = [math.log(v) for v in q]
        g = math.exp((sequential_sum(L) if sum_ == "sequential" else pairwise_sum(L)) / len(q))
        return [math.log(v / g) for v in q]
    raise IRError("unknown link %r" % name)


def transform(tr, acc, A):
    """Output transform (docs/IR.md section 3.4). acc: list of dtype.acc values."""
    nm, x = tr["name"], [A(v) for v in acc]
    one = A(1)
    if nm == "sigmoid":
        a, out = A(tr["a"]), []
        for v in x:
            z = A(-a * v)
            if "cap" in tr:
                z = min(z, A(tr["cap"]))
            out.append(A(one / A(one + _c("exp", A, z))))
        return out
    if nm == "exp":
        return [_c("exp", A, v) for v in x]
    if nm == "expm1":
        return [_c("expm1", A, v) for v in x]
    if nm == "softmax":
        for d in tr.get("div", ()):                  # divide first, in order
            x = [A(v / A(d)) for v in x]
        mx = max(x)
        e = [_c("exp", A, A(v - mx)) for v in x]
        if tr.get("sum") == "pairwise":              # sum: f64 pairwise sum (section 3.5)
            s = pairwise_sum([float(v) for v in e])
        else:
            s = sequential_sum(e)
        return [A(v / A(s)) for v in e]
    if nm == "argmax":
        return [A(max(range(len(x)), key=lambda k: x[k]))]
    if nm == "weighted_median":                      # f64 sequential weight sum in value order (NaN last, ties by index)
        order = sorted(range(len(x)), key=lambda k: (math.isnan(x[k]), 0.0 if math.isnan(x[k]) else float(x[k]), k))
        cum, c = [], 0.0
        for k in order:
            c += tr["w"][k]
            cum.append(c)
        half = 0.5 * cum[-1]
        return [x[order[next(j for j, v in enumerate(cum) if v >= half)]]]
    if nm == "step":
        return [one if v > 0 else A(0) for v in x]
    if nm == "signed_square":
        return [A(A(np.sign(v) * v) * v) for v in x]
    if nm == "softplus":
        return [_c("log1p", A, _c("exp", A, v)) for v in x]
    if nm == "sort":
        return _insertion_sort(x)
    if nm == "isolation":                            # sklearn IsolationForest decision_function; 2 ** v as pow(2, v) (matches numpy; exp2 may differ)
        d, off = A(tr["d"]), A(tr["offset"])
        return [A(A(-_c("pow", A, 2.0, A(-(A(v / d) if d != 0 else one)))) - off) for v in x]
    if nm == "cum_softplus":
        eps, out = A(tr["eps"]), [x[0]]
        for v in x[1:]:
            sp = A(v + _c("log1p", A, _c("exp", A, -v))) if v > 0 else _c("log1p", A, _c("exp", A, v))
            out.append(A(out[-1] + A(eps + sp)))
        return out
    raise IRError("unknown output transform %r" % nm)


def predict(m, x):
    """One input row (length = number of inputs, missing = NaN) -> (margin list, output list). Follows docs/IR.md section 2 exactly."""
    A = DT[m["dtype"]["acc"]]
    xs = _inputs(m, x)                               # 1. (sub-model re-rounds values after the outer step 1)
    sv = [_slot(s, xs[s["in"]]) for s in m["slots"]]  # 2. slots
    n = m["n_out"]
    b = m["base"]
    if isinstance(b, dict):                          # sub-model: its own steps 1-8 -> link (f64) -> round to acc
        acc = [A(v) for v in link(b["link"], predict(b["model"], xs)[1], b.get("sum"))]
    else:
        acc = [A(v) for v in b]
    es = m.get("early_stop")
    for i, t in enumerate(m["trees"]):              # 3-5. accumulate in tree order
        j = _leaf_index(m, t, sv)
        val = t["leaf"][j]
        if "lin" in t:
            c, ins, ws = t["lin"][j]
            if not any(math.isnan(xs[f]) for f in ins):  # leaf value if any input is NaN
                val = c
                for f, w in zip(ins, ws):
                    val = val + w * xs[f]            # f64 rounding after each multiply and add
        if "out" in t:
            acc[t["out"]] = A(acc[t["out"]] + A(val))
        else:
            for k in range(n):
                acc[k] = A(acc[k] + A(val[k]))
        if es and (i + 1) % (es["period"] * n) == 0:
            if n == 1:
                hit = 2.0 * abs(float(acc[0])) > es["gap"]
            else:
                hit = _top2_gap(acc) > es["gap"]
            if hit:
                break
    return acc, output(m, acc)                       # 6.


def output(m, margin):
    """Margin of one row -> output list (docs/IR.md section 2, steps 7 and 8)."""
    A = DT[m["dtype"]["acc"]]
    acc = [A(v) for v in margin]
    if m["reduce"] == "mean":                        # 7. denominator: tree count over the whole model
        acc = [A(v / A(n_trees(m, k))) for k, v in enumerate(acc)]
    return transform(m["transform"], acc, A) if "transform" in m else acc   # 8.


def models(m):
    """m and its sub-models (outermost first)."""
    while True:
        yield m
        if not isinstance(m["base"], dict):
            return
        m = m["base"]["model"]


def test_rows(m, n, seed=0, inf=True, nan=True):
    """Synthetic rows, shape (n, number of inputs), float64, values exact in the top model's input type: split thresholds and their
    neighbors, nan_if ends, zero_band edges, NaN and +-inf (unless nan/inf is false), random values in and around the threshold range;
    categorical columns: set values, unseen integers, non-integers (where cat_int rules differ); encoded columns: list and off-list values."""
    rng = np.random.default_rng(seed)
    D = DT[m["dtype"]["input"]]
    ni = len(m["inputs"])
    num, cat, numcol = [set() for _ in range(ni)], [set() for _ in range(ni)], set()
    enc = {}                                         # column -> outermost encode list for it (inputs are these category values)
    for mm in models(m):
        for e in mm.get("encode", ()):
            enc.setdefault(e["in"], np.array(e["values"], np.float64))

    def outer(f, v):
        """Value v compared in a sub-model type wider than the outer input type D: v rounded to D and its D neighbors (inputs arrive as D)."""
        w = D(v)
        num[f].update((float(w), float(np.nextafter(w, D(-np.inf))), float(np.nextafter(w, D(np.inf)))))
    for mm in models(m):
        ct = DT[mm["dtype"]["input"]]
        wide = np.dtype(ct).itemsize > np.dtype(D).itemsize
        z = mm.get("zero_band")
        for s in mm["slots"]:
            f = s["in"]
            if "nan_if" in s:
                for v in s["nan_if"]:
                    num[f].update((v, np.nextafter(ct(v), ct(-np.inf)), np.nextafter(ct(v), ct(np.inf))))
                    if wide:
                        outer(f, v)
            if z is not None:
                num[f].update((z, -z, 0.0, float(np.nextafter(ct(z), ct(np.inf)))))
        for t in mm["trees"]:
            for sl, te in zip(t["slot"], t["test"]):
                f = mm["slots"][sl]["in"]
                if isinstance(te, list):
                    cat[f].update(te)
                else:
                    v = ct(te)
                    num[f].update((float(v), float(np.nextafter(v, ct(-np.inf))), float(np.nextafter(v, ct(np.inf)))))
                    if wide:
                        outer(f, te)
                    numcol.add(f)
    X = np.empty((n, ni))
    for f in range(ni):
        pool = np.array(sorted(v for v in (float(D(v)) for v in num[f]) if math.isfinite(v)), np.float64)
        cats = sorted(cat[f])
        u = rng.random(n)
        if len(pool):
            core = pool[np.abs(pool) < 1e30]             # random range from normal-magnitude candidates (thresholds near max only as candidates)
            lo, hi = (core.min(), core.max()) if len(core) else (-1.0, 1.0)
            span = max(hi - lo, abs(lo), abs(hi), 1.0)
            col = rng.uniform(lo - 0.5 * span, hi + 0.5 * span, n)
            col = np.where(u < 0.45, pool[rng.integers(0, len(pool), n)], col)
        else:
            col = rng.standard_normal(n)
        only = bool(cats) and f not in numcol
        if f in enc:                                 # list values (exact in input type), off-list values
            V = enc[f]
            known = V[V.astype(D).astype(np.float64) == V]
            out = np.concatenate([(V[:-1] + V[1:]) / 2, [V[0] - 1, V[-1] + 1, 0.0], V + 0.5]).astype(D).astype(np.float64)
            out = out[np.isfinite(out) & ~np.isin(out, V)]
            pick = lambda a: a[rng.integers(0, len(a), n)] if len(a) else np.full(n, np.nan)   # noqa: E731
            col = np.where((rng.random(n) < 0.85) & (len(known) > 0) | (len(out) == 0), pick(known), pick(out))
        elif cats:                                     # categorical column: set values, unseen integers (max + 1, set gaps, 0), non-integers
            unseen = np.array([cats[-1] + 1, 0] + [c + 1 for c in cats if c + 1 not in cat[f]][:3], np.float64)
            some = rng.choice(cats, min(len(cats), 8), replace=False)
            frac = np.array([c + d for c in some for d in (0.5, 0.99)] + [-0.5, -0.99, -1.0, -2.0, 1e10], np.float64)
            p = rng.random(n)
            cv = np.where(p < 0.75, np.array(cats, np.float64)[rng.integers(0, len(cats), n)],
                          np.where(p < 0.87, unseen[rng.integers(0, len(unseen), n)], frac[rng.integers(0, len(frac), n)]))
            col = np.where((u < 0.8) | only, cv, col)
        if nan:
            col = np.where((u >= 0.80) & (u < 0.90), np.nan, col)
        if inf:
            col = np.where((u >= 0.90) & (u < 0.95), np.where(rng.random(n) < 0.5, np.inf, -np.inf), col)
        X[:, f] = col.astype(D).astype(np.float64)
    if not inf:
        X[np.isinf(X)] = 0.0                          # values that overflowed on conversion to input type
    return X
