#!/usr/bin/env python
"""XGBoost front end tests (needs XGBoost): trains several models, builds IR with from_xgboost, compares engine C margin and output with XGBoost.
  - IR built from JSON, UBJSON and Booster object is byte-identical.
  - margin bit-identical, output bit-identical (same machine and libm; exceptions: ulp argument).
Run: python -m tree2c.tests.test_xgboost; last line ALL PASS (another installed version: PYTHONPATH=DIR)
"""
import os
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tree2c import from_xgboost as FX, ir as I  # noqa: E402
from tree2c.build import unfused  # noqa: E402
from tree2c.tests.test_engine import bits_ne, diff_rows, run_c, summary  # noqa: E402

warnings.filterwarnings("ignore")
VER = tuple(int(v) for v in xgb.__version__.split(".")[:2])
CUDA = bool(xgb.build_info().get("USE_CUDA"))
if VER < (2, 1) and not hasattr(np, "NaN"):
    np.NaN = np.nan                             # XGBoost < 2.1 pandas path uses a name removed in numpy 2 (patched in tests only)
RES = []
F32 = np.float32


def data(n, nf=8, seed=0, nan=0.05):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, nf)).astype(F32)
    y = X[:, 0] * 1.5 + np.sin(X[:, 1] * 2) + X[:, 2] * X[:, 3] + 0.3 * rng.standard_normal(n)
    X[rng.random((n, nf)) < nan] = np.nan
    return X, y.astype(np.float64)


def check(name, bst, X, dm_kw=None, load_kw=None, ref=None, obj=None, ulp=0):
    """obj: wrapper object (if given, checks IR from the object equals IR from file + load_kw). ulp: output ulp tolerance for this test."""
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="tree2c_x_") as d:
            pj, pu = os.path.join(d, "m.json"), os.path.join(d, "m.ubj")
            bst.save_model(pj)
            bst.save_model(pu)
            kw = load_kw or {}
            m = FX.load(pj, **kw)
            same = I.dumps(m) == I.dumps(FX.load(pu, **kw)) == I.dumps(FX.load(obj if obj is not None else bst, **({} if obj is not None else kw)))
            I.verify(m)
            if ref is not None:
                xm, xp = ref
            else:
                dm = xgb.DMatrix(X, **(dm_kw or {}))
                xm = np.asarray(bst.predict(dm, output_margin=True), F32).reshape(len(X), -1)
                xp = np.asarray(bst.predict(dm), F32).reshape(len(X), -1)
            if "transform" not in m:
                xp = xm
            xm, xp, fused = unfused(m, X.astype(np.float64), xm, xp, ulp)   # ARM64: DART computed with FMA (docs/COMPATIBILITY.md section 2)
            cm, co = run_c([(m, X.astype(np.float64), "f32", {})], d, "c")[0]
            if xp.shape[1] == I.out_len(m):
                bm, bo, mu = diff_rows(cm, co, xm, xp, "f32", ulp)
            else:                                      # output shape mismatch recorded as failure (-1) (direct comparison would broadcast)
                bm, bo, mu = int(bits_ne(cm, xm, "f32").sum()), -1, -1
            ok = same and bm == 0 and bo == 0
            RES.append((name, ok, "IR same %s, margin diff rows %d, output diff rows %d (max %d ulp), trees %d, transform %s%s, %.1fs"
                        % (same, bm, bo, mu, len(m["trees"]), (m.get("transform") or {}).get("name"), ", library uses FMA" if fused else "", time.time() - t0)))
    except Exception:  # noqa: BLE001
        RES.append((name, False, traceback.format_exc()[-1500:]))


def train(params, X, y, rounds=20, dm_kw=None):
    dm = xgb.DMatrix(X, label=y, **(dm_kw or {}))
    return xgb.train(dict({"nthread": 4, "seed": 0}, **params), dm, rounds)


def main():
    n = 2000
    X, y = data(n)
    yb = (y > 0).astype(float)
    yp = np.floor(np.abs(y))
    ypos = np.abs(y) + 0.1
    yc = np.digitize(y, [-1, 1]).astype(float)
    base = {"max_depth": 5}
    for obj, lab in (("reg:squarederror", y), ("reg:pseudohubererror", y), ("reg:absoluteerror", y), ("reg:squaredlogerror", ypos),
                     ("binary:logistic", yb), ("reg:logistic", yb), ("binary:logitraw", yb), ("binary:hinge", yb),
                     ("count:poisson", yp), ("reg:gamma", ypos), ("reg:tweedie", ypos), ("survival:cox", ypos)):
        check(obj, train(dict(base, objective=obj), X, lab), X)
    check("binary:logistic base_score 0.5 (-0 base)", train(dict(base, objective="binary:logistic", base_score=0.5, eta=0.0), X, yb, 2), X)
    check("multi:softprob", train(dict(base, objective="multi:softprob", num_class=3), X, yc), X)
    check("multi:softmax", train(dict(base, objective="multi:softmax", num_class=3), X, yc), X)
    dm = xgb.DMatrix(X)
    dm.set_float_info("label_lower_bound", ypos)
    dm.set_float_info("label_upper_bound", ypos + 1)
    b = xgb.train({"objective": "survival:aft", "max_depth": 4, "nthread": 4}, dm, 20)
    if CUDA or VER >= (3, 5):
        check("survival:aft", b, X)
    else:                                          # CPU-only builds before 3.5 compute exp in double (docs/COMPATIBILITY.md section 2)
        check("survival:aft (CPU-only build, output 1 ulp tolerance)", b, X, ulp=1)
    rng = np.random.default_rng(1)
    b = train(dict(base, objective="rank:ndcg"), X, rng.integers(0, 4, n).astype(float), dm_kw={"group": [100] * (n // 100)})
    check("rank:ndcg", b, X)
    check("DART", train(dict(base, objective="reg:squarederror", booster="dart", rate_drop=0.3, skip_drop=0.0), X, y, 15), X)
    bd = train(dict(base, objective="multi:softprob", num_class=3, booster="dart", rate_drop=0.3, skip_drop=0.0), X, yc, 10)
    check("DART 3-class (compared with build expected values FX.expected)", bd, X,
          ref=tuple(np.asarray(v, F32) for v in FX.expected(bd, FX.load(bd), X)))
    check("num_parallel_tree 3, 3-class", train(dict(base, objective="multi:softprob", num_class=3, num_parallel_tree=3), X, yc, 8), X)
    check("depth 12 lossguide", train({"objective": "reg:squarederror", "grow_policy": "lossguide", "max_leaves": 200, "max_depth": 0,
                                       "tree_method": "hist"}, X, y, 30), X)
    b0 = train(dict(base, max_depth=6), X, y, 8)
    bp = xgb.train({"process_type": "update", "updater": "prune", "gamma": 30.0, "max_depth": 6, "nthread": 4}, xgb.DMatrix(X, y), 8,
                   xgb_model=b0)
    check("pruning (deleted nodes left in arrays)", bp, X)
    Xi = X.copy()
    Xi[rng.random(Xi.shape) < 0.05] = np.inf
    Xi[rng.random(Xi.shape) < 0.05] = -np.inf
    bi = train(dict(base, objective="binary:logistic"), X, yb)
    check("+-inf input (compared with inplace_predict)", bi, Xi,
          ref=(np.asarray(bi.inplace_predict(Xi, predict_type="margin"), F32).reshape(n, -1),
               np.asarray(bi.inplace_predict(Xi, predict_type="value"), F32).reshape(n, -1)))
    Xm = np.where(np.isnan(X), F32(-999), X)
    b = train(dict(base, objective="binary:logistic"), Xm, yb, dm_kw={"missing": -999.0})
    check("missing -999", b, Xm, dm_kw={"missing": -999.0}, load_kw={"missing": -999.0})
    check("first 7 rounds only", b, Xm, load_kw={"missing": -999.0, "rounds": 7},
          ref=(np.asarray(b.predict(xgb.DMatrix(Xm, missing=-999.0), output_margin=True, iteration_range=(0, 7)), F32).reshape(n, -1),
               np.asarray(b.predict(xgb.DMatrix(Xm, missing=-999.0), iteration_range=(0, 7)), F32).reshape(n, -1)))
    bt = train(dict(base, objective="reg:squarederror"), X, np.stack([y, -y], 1), 10)
    check("2 targets (tree per target), first 6 rounds", bt, X, load_kw={"rounds": 6},
          ref=tuple(np.asarray(v, F32) for v in FX.expected(bt, FX.load(bt, rounds=6), X)))
    if VER >= (2, 0):
        check("reg:quantileerror 3 quantiles", train(dict(base, objective="reg:quantileerror", quantile_alpha=np.array([0.2, 0.5, 0.8]), eta=1.0),
                                                     X, y), X)
        check("vector leaf, 2 outputs", train({"objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "tree_method": "hist",
                                    "max_depth": 4}, X, np.stack([y, -y], 1)), X)
    if VER >= (3, 5):
        check("reg:normal (2 outputs)", train(dict(base, objective="reg:normal"), X, ypos), X)
        check("reg:squaredlog1perror", train(dict(base, objective="reg:squaredlog1perror"), X, ypos), X)
    if VER >= (3, 3):
        check("reg:expectileerror 2 expectiles", train(dict(base, objective="reg:expectileerror", expectile_alpha=np.array([0.3, 0.7])), X, y), X)
    import pandas as pd
    df = pd.DataFrame({"c%d" % i: X[:, i] for i in range(X.shape[1])})
    names = ["%c%s" % (122 - i, "\u00e9" if VER >= (3, 4) else "z") for i in range(15)]   # XGBoost < 3.4 mixes up non-ASCII category strings
    df["c0"] = pd.Categorical.from_codes(rng.integers(0, 15, n), categories=names)
    v5 = rng.choice([2, 5, 9, 11], n).astype(object)
    v5[rng.random(n) < 0.1] = None
    df["c5"] = pd.Categorical(v5, categories=[2, 5, 9, 11])
    b = train({"objective": "multi:softprob", "num_class": 3, "tree_method": "hist", "max_cat_to_onehot": 1, "max_depth": 5},
              df, yc, dm_kw={"enable_categorical": True})
    codes = df.copy()
    for c in ("c0", "c5"):
        codes[c] = df[c].cat.codes.astype(F32).where(df[c].cat.codes >= 0, np.nan)
    Xcode = codes.to_numpy(F32)
    if VER >= (3, 1):
        cv = FX.load(b)["meta"].get("category_values")
        RES.append(("category values in the model file -> meta", cv == {"c0": names, "c5": [2, 5, 9, 11]}, str(cv)[:120]))
    dmc = xgb.DMatrix(df, enable_categorical=True)
    check("categorical (bitset) + NaN, 3-class", b, Xcode,
          ref=(np.asarray(b.predict(dmc, output_margin=True), F32).reshape(n, -1), np.asarray(b.predict(dmc), F32).reshape(n, -1)))
    Xf = Xcode.copy()                       # fractional, negative, large values in categorical columns (cat_int "floor": fractional part dropped if >= 0)
    for c in (0, 5):
        sel = rng.random(n) < 0.4
        Xf[sel, c] = Xf[sel, c] + rng.choice(np.array([0.5, 0.99, -0.5], F32), int(sel.sum()))
        sel = rng.random(n) < 0.1
        Xf[sel, c] = rng.choice(np.array([-0.5, -0.99, -1.0, -1.5, 1e10, 2.0 ** 31, 3e9], F32), int(sel.sum()))
    dmf = xgb.DMatrix(Xf, feature_names=list(df.columns), feature_types=["c" if c in ("c0", "c5") else "q" for c in df.columns],
                      enable_categorical=True)
    check("categorical fractional/negative/large values (fraction dropped)", b, Xf,
          ref=(np.asarray(b.predict(dmf, output_margin=True), F32).reshape(n, -1), np.asarray(b.predict(dmf), F32).reshape(n, -1)))
    from xgboost import XGBClassifier
    w = XGBClassifier(n_estimators=200, max_depth=4, early_stopping_rounds=5, missing=-999.0, n_jobs=4)
    w.fit(Xm[: n // 2], yb[: n // 2], eval_set=[(Xm[n // 2:], yb[n // 2:])], verbose=False)
    check("sklearn wrapper (best_iteration %d, missing)" % w.best_iteration, w.get_booster(), Xm, obj=w,
          load_kw={"missing": -999.0, "rounds": w.best_iteration + 1},
          ref=(np.asarray(w.predict(Xm, output_margin=True), F32).reshape(n, -1), np.asarray(w.predict_proba(Xm)[:, 1:], F32).reshape(n, -1)))
    return summary(RES, "XGBoost %s (%s)" % (xgb.__version__, "CUDA build" if CUDA else "CPU-only build"))


if __name__ == "__main__":
    sys.exit(main())
