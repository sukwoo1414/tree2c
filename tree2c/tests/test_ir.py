#!/usr/bin/env python
"""tree2c.ir unit tests (no training library needed): serialization round trip, reference interpreter semantics (docs/IR.md section 2), verification rules (section 6), pairwise sum, link.
Run: python -m tree2c.tests.test_ir; last line ALL PASS
"""
import copy
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tree2c import ir as I  # noqa: E402
from tree2c.tests.test_engine import summary  # noqa: E402

RES = []
F32, NAN, INF = np.float32, math.nan, math.inf


def ok(name, cond, info=""):
    RES.append((name, bool(cond), info))


def raises(name, f):
    """f must raise IRError. A name starting with "6.x " requires rejection by that rule (no pass via another rule)."""
    rule = re.match(r"(6\.\d+) ", name)
    try:
        f()
        ok(name, False, "no IRError raised")
    except I.IRError as e:
        ok(name, rule is None or rule.group(1) + " " in str(e), str(e)[:90])


def tree(slot, test, miss_left, left, right, leaf, out=0, **kw):
    t = {"slot": slot, "test": test, "miss_left": miss_left, "left": left, "right": right, "leaf": leaf}
    if out is not None:
        t["out"] = out
    t.update(kw)
    return t


def model(trees, n_out=1, dtype=("f32", "f32"), op="<", slots=None, base=None, ni=2, **kw):
    m = {"inputs": ["a", "b", "c"][:ni], "dtype": {"input": dtype[0], "acc": dtype[1]}, "n_out": n_out, "test_op": op,
         "slots": slots if slots is not None else [{"in": i} for i in range(ni)], "trees": trees,
         "base": base if base is not None else [0.0] * n_out, "reduce": "sum"}
    m.update(kw)
    return m


# root: slot 0 < 0.5 -> leaf 0 (1.0), else node 1: slot 1 in {1, 3} -> leaf 1 (2.0) / leaf 2 (4.0). NaN: node 0 left, node 1 right
T1 = tree([0, 1], [0.5, [1, 3]], [1, 0], [-1, -2], [1, -3], [1.0, 2.0, 4.0])


def p(m, x):
    return I.predict(m, x)


def semantics():
    m = model([T1])
    ok("numeric test <", p(m, [0.25, 0])[0] == [1.0] and p(m, [0.5, 1])[0] == [2.0])
    ok("numeric test <=", p(dict(m, test_op="<="), [0.5, 7])[0] == [1.0])
    ok("NaN -> miss_left", p(m, [NAN, 9])[0] == [1.0] and p(m, [1, NAN])[0] == [4.0])
    ok("category set: fraction, out of range, negative", [p(m, [1, v])[0][0] for v in (3, 3.5, 2, -1, 1e30)] == [2.0, 4.0, 4.0, 4.0, 4.0])
    ok("input f32 rounding", p(model([tree([0], [0.1], [0], [-1], [-2], [1.0, 2.0])], op="<="), [0.1, 0])[0] == [2.0],
       "f32(0.1) > 0.1, so <= 0.1 is false")
    ok("input f64 unchanged", p(model([tree([0], [0.1], [0], [-1], [-2], [1.0, 2.0])], dtype=("f64", "f64"), op="<="), [0.1, 0])[0] == [1.0])
    mz = model([tree([0], [-1e-35], [0], [-1], [-2], [1.0, 2.0])], dtype=("f64", "f64"), op="<=", zero_band=float(F32(1e-35)))
    ok("zero_band: |x| <= z -> 0", [p(mz, [v, 0])[0][0] for v in (-1e-35, -5e-36, -2e-35)] == [2.0, 2.0, 1.0])
    mn = model([T1], slots=[{"in": 0, "nan_if": [5.0, 5.0]}, {"in": 1}])
    ok("nan_if: value is missing", p(mn, [5, 9])[0] == [1.0] and p(mn, [6, 9])[0] == [4.0] and p(m, [5, 9])[0] == [4.0])
    leaf_only = model([tree([], [], [], [], [], [5.0])])
    ok("single-leaf tree", p(leaf_only, [0, 0])[0] == [5.0])
    # f32 accumulator: rounding after each add
    mf = model([tree([], [], [], [], [], [1.0]), tree([], [], [], [], [], [float(F32(2 ** -24))])], base=[0.0])
    ok("f32 accumulator rounding", p(mf, [0, 0])[0] == [1.0])
    mv = model([tree([0], [0.5], [1], [-1], [-2], [[1.0, 2.0], [3.0, 4.0]], out=None)], n_out=2)
    ok("vector leaf", p(mv, [0, 0])[0] == [1.0, 2.0] and p(mv, [1, 0])[0] == [3.0, 4.0])
    lin = [[0.5, [1], [2.0]], [1.0, [0, 1], [1.0, -1.0]]]
    ml = model([tree([0], [0.5], [1], [-1], [-2], [7.0, 8.0], lin=lin)], dtype=("f64", "f64"))
    ok("linear leaf", p(ml, [0, 3])[0] == [6.5] and p(ml, [1, 3])[0] == [-1.0])
    ok("linear leaf: NaN input -> leaf", p(ml, [0, NAN])[0] == [7.0])
    # early stopping: 1 output, period 1: stop when 2|acc| > gap
    st = [tree([], [], [], [], [], [v]) for v in (1.0, 10.0, 100.0)]
    me = model(st, dtype=("f64", "f64"), early_stop={"period": 1, "gap": 2.5})
    ok("early stopping (1 output)", p(me, [0, 0])[0] == [11.0], "1 -> 2*1 <= 2.5 continue, 11 -> stop")
    mm = model([tree([], [], [], [], [], [v], out=i % 2) for i, v in enumerate((3.0, 1.0, 5.0, 0.0))], n_out=2,
               dtype=("f64", "f64"), early_stop={"period": 1, "gap": 1.5})
    ok("early stopping (multi-output: top-2 gap)", p(mm, [0, 0])[0] == [3.0, 1.0])
    mme = model([tree([], [], [], [], [], [v]) for v in (1.0, 2.0, 4.0)], dtype=("f64", "f64"), reduce="mean")
    ok("mean = sum / tree count, margin before mean", p(mme, [0, 0]) == ([7.0], [7.0 / 3]))
    # sub-model base + link
    sub = model([tree([], [], [], [], [], [0.25])], dtype=("f32", "f64"))
    mb = model([], dtype=("f32", "f64"), base={"model": sub, "link": "logit"})
    ok("sub-model base (logit)", p(mb, [0, 0])[0] == [math.log(0.25 / 0.75)])
    # cat_int: fraction, negative, +-inf to integer category (section 2 step 3). set {0, 3}
    mc = model([tree([0], [[0, 3]], [0], [-1], [-2], [1.0, 2.0])])
    left = lambda m, vs: [p(m, [v, 0])[0][0] == 1.0 for v in vs]   # noqa: E731
    vs = (3.0, 3.5, -0.5, 0.5, INF)
    ok("cat_int absent: integers only", left(mc, vs) == [True, False, False, False, False])
    ok("cat_int floor: floor(v), negatives out", left(dict(mc, cat_int="floor"), vs) == [True, True, False, True, False])
    ok("cat_int trunc: toward 0", left(dict(mc, cat_int="trunc"), vs) == [True, True, True, True, False])
    # encode (step 1): category value -> list position (exact match before rounding only, else NaN) -> dtype.input rounding -> zero_band
    me = model([tree([0], [[1, 2]], [0], [-1], [-2], [1.0, 2.0])], encode=[{"in": 0, "values": [-3.0, 0.1, 16777217.0]}])
    got = [p(me, [v, 0])[0][0] for v in (0.1, float(F32(0.1)), -3.0, 16777217.0, 16777216.0, NAN, INF, -0.0)]
    ok("encode: codes for exact values only (before f32 rounding), absent values, NaN, +-inf missing", got == [1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0], str(got))
    mz = model([tree([0], [[0]], [0], [-1], [-2], [1.0, 2.0])], encode=[{"in": 0, "values": [5.0, 6.0, 7.0]}], zero_band=1.0)
    ok("zero_band after encode (code 1 -> 0)", [p(mz, [v, 0])[0][0] for v in (5.0, 6.0, 7.0)] == [1.0, 1.0, 2.0])
    sub = model([tree([0], [[1]], [0], [-1], [-2], [5.0, 7.0])], dtype=("f32", "f64"))
    mo = model([], dtype=("f32", "f64"), encode=[{"in": 0, "values": [10.0, 20.0]}], base={"model": sub, "link": "identity"})
    ok("encode: sub-model gets codes from the outer model", [p(mo, [v, 0])[0][0] for v in (20.0, 10.0, 1.0)] == [5.0, 7.0, 7.0])


def transforms():
    t = lambda tr, v, A=np.float64: [float(x) for x in I.transform(tr, v, A)]   # noqa: E731
    ok("sigmoid cap", t({"name": "sigmoid", "a": 1.0, "cap": float(F32(88.7))}, [-200.0], F32)[0] == float(F32(1) / (F32(1) + F32(np.exp(F32(88.7))))))
    ok("softmax sum near 1", abs(sum(t({"name": "softmax"}, [1.0, 2.0, 3.0])) - 1) < 1e-15)
    v9 = [0.3 * k - 1.1 for k in range(9)]
    e9 = np.exp(np.array(v9) - max(v9))
    ok("softmax sum=pairwise = numpy pairwise sum (9 values)", t({"name": "softmax", "sum": "pairwise"}, v9) == list(e9 / np.sum(e9)))
    v3 = [0.7, -1.3, 2.9]
    z3 = np.array(v3) / 3.3 / 2.0
    ok("softmax div: divide first, in order (sklearn AdaBoost)", t({"name": "softmax", "div": [3.3, 2.0]}, v3)
       == list(np.exp(z3 - z3.max()) / np.exp(z3 - z3.max()).sum()))
    ok("argmax ties: first", t({"name": "argmax"}, [1.0, 3.0, 3.0]) == [1.0])
    wm = lambda x, w: float(I.transform({"name": "weighted_median", "w": w}, x, np.float64)[0])   # noqa: E731
    ok("weighted_median: value order (ties by index: +0 then -0), first value with cumulative weight >= half",
       math.copysign(1, wm([0.0, -0.0, 5.0], [1.0, 1.0, 1.0])) == -1 and wm([3.0, 1.0, 2.0], [1.0, 1.0, 3.0]) == 2.0)
    ok("weighted_median: NaN last", math.isnan(wm([NAN, 1.0], [3.0, 1.0])) and wm([NAN, 1.0], [1.0, 3.0]) == 1.0)
    ok("step", t({"name": "step"}, [0.0, 1e-300, -1.0]) == [0.0, 1.0, 0.0])
    ok("signed_square", t({"name": "signed_square"}, [-3.0, 0.0, 2.0]) == [-9.0, 0.0, 4.0])
    ok("softplus small x (log1p)", t({"name": "softplus"}, [-50.0])[0] == math.log1p(math.exp(-50.0)) > 0)
    s = I.transform({"name": "sort"}, [0.0, -0.0, -1.0], np.float64)
    ok("sort stable (-0/+0 order kept)", [float(v) for v in s] == [-1.0, 0.0, 0.0] and math.copysign(1, s[1]) == 1 and math.copysign(1, s[2]) == -1)
    iso = t({"name": "isolation", "d": 7.5, "offset": -0.5}, [0.0, 15.0, 3.3])
    ok("isolation = -2^(-x/d) - offset (matches numpy 2 **)", iso == [float(-(2 ** -(np.float64(v) / 7.5)) + 0.5) for v in (0.0, 15.0, 3.3)])
    ok("isolation d = 0: -2^(-1) - offset", t({"name": "isolation", "d": 0.0, "offset": 0.25}, [9.0]) == [-0.75])
    c = t({"name": "cum_softplus", "eps": 1e-6}, [1.0, 0.0, -1.0])
    ok("cum_softplus ascending", c[0] == 1.0 and c[0] < c[1] < c[2])


def links():
    rng = np.random.default_rng(0)
    bad = 0
    for n in list(range(1, 40)) + [127, 128, 129, 200, 256, 300, 1000]:
        a = rng.standard_normal(n)
        bad += I.pairwise_sum(list(a)) != float(np.sum(a))
    ok("pairwise sum = numpy sum (n 1-1000)", bad == 0, "%d n differ" % bad)
    try:
        from scipy.special import logit
        q = np.concatenate([rng.random(3000), [0.3, 0.65, 0.5, 1e-300, 1 - 1e-16]])
        d = sum(I._logit(I._clip(v)) != float(logit(np.clip(v, I.EPS, 1 - I.EPS))) for v in q)
        ok("logit = scipy logit (piecewise formula)", d == 0, "%d values differ" % d)
    except ImportError:
        RES.append(("logit = scipy logit", None, "scipy not installed"))
    ok("half_logit = logit * 0.5", I.link("half_logit", [0.8]) == [I.link("logit", [0.8])[0] * 0.5])
    q = [0.1, 0.2, 0.7]
    ok("multi_logit sum ~ 0", abs(sum(I.link("multi_logit", q))) < 1e-12)
    # numpy log mean: row-major (C) arrays use pairwise sum, column-major (F) arrays (2+ rows) sequential sum; sum "sequential" is the latter
    bad, differ = [0, 0], 0
    for _ in range(300):
        q = list(rng.random(int(rng.integers(8, 40))) * 0.9 + 0.05)
        for k, order in enumerate("CF"):
            g = float(np.exp(np.mean(np.log(np.array([q, q], order=order)), axis=1))[0])
            bad[k] += I.link("multi_logit", q, None if order == "C" else "sequential") != [math.log(v / g) for v in q]
        differ += I.link("multi_logit", q) != I.link("multi_logit", q, "sequential")
    ok("multi_logit pairwise = numpy row-major, sequential = column-major (8-39 classes)", bad == [0, 0] and differ > 0, "differ %s | orders differ in %d"
       % (bad, differ))


def full_ir():
    sub = model([tree([0], [0.5], [1], [-1], [-2], [0.2, 0.9])], dtype=("f32", "f64"), ni=3,
                transform={"name": "sigmoid", "a": 1.0})
    m = model([tree([0, 1], [-INF, [0, 2, 9]], [0, 1], [1, -1], [-3, -2], [1.5, -2.25, 3.0]),
               tree([2], [INF], [0], [-1], [-2], [0.0, -0.0], lin=[[1.0, [0], [0.5]], [2.0, [], []]])],
              dtype=("f32", "f64"), op="<=", ni=3, zero_band=1e-35, encode=[{"in": 1, "values": [-0.0, 2.0, 9.0, 1e12]}],
              slots=[{"in": 0, "nan_if": [-INF, -1e30]}, {"in": 1}, {"in": 2}],
              base={"model": sub, "link": "logit"}, early_stop={"period": 2, "gap": 0.0},
              transform={"name": "sigmoid", "a": 2.0, "cap": 88.0}, meta={"source": "by hand \u00e9", "n": [1, 2]})
    xs = [[0.25, 2.0, NAN], [NAN, 9.0, 1.0], [float(F32(-5e30)), 0.0, INF]]
    m["check"] = {"x": xs, "margin": [p(m, x)[0] for x in xs], "out": [[float(v) for v in p(m, x)[1]] for x in xs]}
    I.verify(m)
    s = I.dumps(m)
    m2 = I.loads(s)
    ok("round trip: dumps(loads(s)) == s", I.dumps(m2) == s, "%d B" % len(s))
    ok("same predictions after round trip", all(p(m, x) == p(m2, x) for x in xs))
    ok("-0.0 leaf preserved", '-0.0' in s and math.copysign(1, m2["trees"][1]["leaf"][1]) == -1)
    ok("inf as string, null as missing check.x", '"-inf"' in s and '"inf"' in s and 'null' in s and 'NaN' not in s)
    loose = model([tree([0, 1], [0.5, {3, 1}], [True, False], [-1, -2], [1, -3], [1.0, 2.0, 4.0])])   # set/bool from Python callers
    vec = model([tree([0], [0.5], [1], [-1], [-2], [np.array([1.0, 2.0]), (3.0, 4.0)], out=None)], n_out=2)
    ok("dumps: category set sorted, bool to int, tuple/ndarray to lists", I.dumps(loose) == I.dumps(model([T1]))
       and I.loads(I.dumps(vec))["trees"][0]["leaf"] == [[1.0, 2.0], [3.0, 4.0]])
    ml = model([], n_out=3, dtype=("f32", "f64"), base={"model": model([tree([], [], [], [], [], [[0.2, 0.3, 0.5]], out=None)], n_out=3,
                                                                     dtype=("f32", "f64")), "link": "multi_logit", "sum": "sequential"})
    s = I.dumps(ml)
    ok("round trip: base.sum", '"sum":"sequential"' in s and I.dumps(I.loads(s)) == s)
    return m


def rejects(m):
    s = I.dumps(m)

    def mut(f):
        d = copy.deepcopy(m)
        f(d)
        return lambda: I.verify(d)

    def mut_json(old, new):
        assert old in s
        return lambda: I.loads(s.replace(old, new, 1))

    raises("reject: unknown version", mut_json('"version":1', '"version":2'))
    raises("reject: version 1.0 (not an integer)", mut_json('"version":1', '"version":1.0'))
    raises("reject: version true", mut_json('"version":1', '"version":true'))
    raises("reject: meta not an object", mut_json('"meta":{', '"meta":5,"x":{'))
    raises("reject: missing required field", mut(lambda d: d.pop("reduce")))
    raises("reject: missing required tree field", mut(lambda d: d["trees"][0].pop("leaf")))
    raises("reject: NaN in meta not written", lambda: I.dumps(dict(m, meta={"missing": NAN})))
    raises("reject: unknown top-level field", mut_json('"n_out":1', '"n_out":1,"what":1'))
    raises("reject: unknown version in a Python dict (dumps)", lambda: I.dumps(dict(m, version=2)))
    raises("reject: unknown slot field in a Python dict (dumps)", lambda: I.dumps({**m, "slots": [dict(m["slots"][0], typo=1)] + m["slots"][1:]}))
    raises("reject: NaN literal", mut_json('"gap":0.0', '"gap":NaN'))
    raises("reject: \"inf\" in a leaf", mut_json('"leaf":[1.5', '"leaf":["inf"'))
    raises("reject: 0.0 in an integer field", mut_json('"out":0', '"out":0.0'))
    raises("6.1 dtype pair (f64, f32)", mut(lambda d: d["dtype"].update(input="f64", acc="f32")))
    raises("6.1 zero_band negative", mut(lambda d: d.update(zero_band=-1.0)))
    raises("6.1 slots.in out of range", mut(lambda d: d["slots"][0].update({"in": 3})))
    raises("6.1 nan_if lo > hi", mut(lambda d: d["slots"][0].update(nan_if=[1.0, 0.0])))
    raises("6.1 n_out 0", mut(lambda d: d.update(n_out=0)))
    raises("6.1 encode in out of range", mut(lambda d: d["encode"][0].update({"in": 3})))
    raises("6.1 encode in duplicated", mut(lambda d: d["encode"].append(dict(d["encode"][0]))))
    raises("6.1 encode list not strictly increasing", mut(lambda d: d["encode"][0].update(values=[2.0, 0.0])))
    raises("6.1 encode with -0 and 0", mut(lambda d: d["encode"][0].update(values=[-0.0, 0.0])))
    raises("6.1 encode empty list", mut(lambda d: d["encode"][0].update(values=[])))
    raises("reject: \"inf\" in encode", mut_json('"values":[-0.0', '"values":["-inf"'))
    raises("6.1 test_op", mut(lambda d: d.update(test_op=">")))
    raises("6.2 list lengths differ", mut(lambda d: d["trees"][0]["miss_left"].append(0)))
    raises("6.2 leaf twice", mut(lambda d: d["trees"][0]["right"].__setitem__(1, -1)))
    raises("6.2 root as child", mut(lambda d: d["trees"][0]["left"].__setitem__(1, 0)))
    raises("6.2 cycle (unreachable from root)", lambda: I.verify(model([tree([0, 0, 0], [0.5] * 3, [0] * 3, [-1, 2, 1], [-2, -3, -4], [1.0] * 4)])))
    raises("6.3 cat_int value", mut(lambda d: d.update(cat_int="round")))
    raises("6.3 slot index out of range", mut(lambda d: d["trees"][0]["slot"].__setitem__(0, 5)))
    raises("6.3 category set unsorted", mut(lambda d: d["trees"][0]["test"].__setitem__(1, [2, 0])))
    raises("6.3 negative category", mut(lambda d: d["trees"][0]["test"].__setitem__(1, [-1, 2])))
    raises("6.3 category >= 2^32", mut(lambda d: d["trees"][0]["test"].__setitem__(1, [2, 2 ** 32])))
    raises("6.4 out index out of range", mut(lambda d: d["trees"][0].update(out=1)))
    raises("6.4 lin only with acc f64", mut(lambda d: d["dtype"].update(acc="f32")))
    raises("6.5 leaf value inexact in acc", mut(lambda d: (d["dtype"].update(acc="f32"), d["trees"][1].pop("lin"), d.pop("early_stop"),
                                                     d["trees"][0]["leaf"].__setitem__(0, 0.1))))
    raises("6.6 early_stop + acc f32", mut(lambda d: (d["dtype"].update(acc="f32"), d["trees"][1].pop("lin"))))
    raises("6.6 early_stop: tree count not a multiple of n_out", lambda: I.verify(model([tree([], [], [], [], [], [1.0], out=0)] * 3, n_out=2,
                                                                         dtype=("f64", "f64"), early_stop={"period": 1, "gap": 0.0})))
    raises("6.6 early_stop: out != i mod n_out", lambda: I.verify(model([tree([], [], [], [], [], [1.0], out=o) for o in (1, 0)], n_out=2,
                                                                     dtype=("f64", "f64"), early_stop={"period": 1, "gap": 0.0})))
    raises("6.7 reduce value", mut(lambda d: d.update(reduce="max")))
    raises("6.7 mean: output with no trees", lambda: I.verify(model([tree([], [], [], [], [], [1.0], out=0)], n_out=2, reduce="mean")))
    raises("6.8 unknown transform", mut(lambda d: d["transform"].update(name="tanh")))
    raises("6.8 sigmoid without a", mut(lambda d: d["transform"].pop("a")))
    raises("6.8 extra parameter", mut(lambda d: d["transform"].update(eps=1.0)))
    raises("6.8 softmax sum value", mut(lambda d: d.__setitem__("transform", {"name": "softmax", "sum": "kahan"})))
    raises("6.8 non-text sum", mut(lambda d: d.__setitem__("transform", {"name": "softmax", "sum": 1.0})))
    raises("6.8 isolation d < 0", mut(lambda d: d.__setitem__("transform", {"name": "isolation", "d": -1.0, "offset": 0.0})))
    raises("6.8 isolation without offset", mut(lambda d: d.__setitem__("transform", {"name": "isolation", "d": 1.0})))
    raises("6.8 softmax div must be positive", mut(lambda d: d.__setitem__("transform", {"name": "softmax", "div": [2.0, 0.0]})))
    raises("6.8 weighted_median w length != n_out", mut(lambda d: d.__setitem__("transform", {"name": "weighted_median", "w": [1.0, 1.0]})))
    raises("6.9 unknown link", mut(lambda d: d["base"].update(link="probit")))
    raises("6.9 sum only with multi_logit", mut(lambda d: d["base"].update(sum="sequential")))
    sub3 = model([tree([], [], [], [], [], [0.5])], n_out=3, dtype=("f32", "f64"))
    raises("6.9 multi_logit sum value", lambda: I.verify(model([], n_out=3, dtype=("f32", "f64"),
                                                          base={"model": sub3, "link": "multi_logit", "sum": "pairwise"})))
    raises("6.9 sub-model inputs differ", mut(lambda d: d["base"]["model"].update(inputs=["x", "y", "z"])))
    raises("reject: check in sub-model", mut(lambda d: d["base"]["model"].update(check=d["check"])))
    raises("6.9 early_stop in sub-model", mut(lambda d: d["base"]["model"].update(early_stop={"period": 1, "gap": 0.0})))
    sub2 = model([tree([], [], [], [], [], [0.5])], n_out=2, dtype=("f32", "f64"))
    raises("6.9 identity: sub-model output length != n_out", lambda: I.verify(model([], dtype=("f32", "f64"), base={"model": sub2, "link": "identity"})))
    sub1 = model([tree([], [], [], [], [], [0.5])], dtype=("f32", "f64"))
    raises("6.9 logit: outer n_out must be 1", lambda: I.verify(model([], n_out=2, dtype=("f32", "f64"), base={"model": sub1, "link": "logit"})))
    raises("6.11 x row length", mut(lambda d: d["check"]["x"][0].pop()))
    raises("6.11 x inexact in f32", mut(lambda d: d["check"]["x"][0].__setitem__(0, 0.1)))
    raises("6.11 out missing", mut(lambda d: d["check"].pop("out")))
    raises("6.11 row counts differ", mut(lambda d: d["check"]["out"].pop()))
    raises("6.11 NaN in margin", mut(lambda d: d["check"]["margin"][0].__setitem__(0, NAN)))


def rows():
    """Synthetic boundary rows: f64 sub-model threshold 0.1 under an f32 outer model yields its f32 rounding and the f32 value below (< 0.1)."""
    sub = model([tree([0], [0.1], [0], [-1], [-2], [0.0, 1.0])], dtype=("f64", "f64"), ni=1)
    m = model([tree([0], [0.5], [0], [-1], [-2], [0.0, 1.0])], dtype=("f32", "f64"), ni=1, base={"model": sub, "link": "identity"})
    I.verify(m)
    col = set(I.test_rows(m, 3000, inf=False, nan=False)[:, 0].tolist())
    w = F32(0.1)
    below = float(np.nextafter(w, F32(-INF)))
    ok("synthetic rows: f32 values on both sides of f64 sub-model threshold", float(w) in col and below in col and below < 0.1 < float(w), "%r | %r" % (below, float(w)))
    me = model([tree([0], [[0, 2]], [0], [-1], [-2], [0.0, 1.0])], dtype=("f32", "f64"), ni=1,
               encode=[{"in": 0, "values": [-3.0, 0.1, 7.25, 16777217.0]}])
    x = I.test_rows(me, 3000, inf=False, nan=False)[:, 0]
    known = set(x.tolist()) & {-3.0, 7.25}
    ok("synthetic rows: encode column has list values (exact in f32) and off-list values", known == {-3.0, 7.25} and np.mean(np.isin(x, [-3.0, 7.25])) > 0.7
       and (~np.isin(x, [-3.0, 7.25])).any() and all(float(F32(v)) == v for v in x), "list values %.2f" % np.mean(np.isin(x, [-3.0, 7.25])))


def main():
    semantics()
    rows()
    transforms()
    links()
    rejects(full_ir())
    return summary(RES, "IR")


if __name__ == "__main__":
    sys.exit(main())
