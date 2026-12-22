#!/usr/bin/env python
"""LightGBM front end tests (needs LightGBM): trains several models, builds IR with from_lightgbm, compares engine C margin and output with LightGBM.
  - IR built from file and object is byte-identical.
  - Reference: predictions of a Booster reloaded from the model file. A mismatch with the in-memory Booster is reported separately.
  - margin bit-identical, output bit-identical (same machine and libm; exceptions: ulp argument).
Run: python -m tree2c.tests.test_lightgbm; last line ALL PASS (another installed version: PYTHONPATH=DIR)
"""
import os
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tree2c import from_lightgbm as FL, ir as I  # noqa: E402
from tree2c.build import unfused  # noqa: E402
from tree2c.tests.test_engine import bits_ne, diff_rows, run_c, summary  # noqa: E402

warnings.filterwarnings("ignore")
VER = tuple(int(v) for v in lgb.__version__.split(".")[:2])
RES = []
BASE = {"verbose": -1, "num_threads": 4, "seed": 0, "deterministic": True, "num_leaves": 15}


def data(n, nf=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, nf))
    y = X[:, 0] * 1.5 + np.sin(X[:, 1] * 2) + X[:, 2] * X[:, 3] + 0.3 * rng.standard_normal(n)
    X[rng.random((n, nf)) < 0.05] = np.nan
    X[rng.random((n, nf)) < 0.03] = 0.0
    X[rng.random((n, nf)) < 0.01] = 1e-36                # |x| <= kZeroThreshold -> LightGBM treats as 0
    return X, y


def pred(b, X, kw, raw):
    return np.asarray(b.predict(X, raw_score=raw, **kw), np.float64).reshape(len(X), -1)


def check(name, bst, X, pkw=None, lkw=None, obj=None, api="f64", ulp=0):
    """bst: trained Booster. pkw: predict options (early stopping, rounds). lkw: load options. obj: wrapper object (IR also built from it).
    ulp: output ulp tolerance for this test."""
    t0 = time.time()
    pkw, lkw = pkw or {}, lkw or {}
    try:
        with tempfile.TemporaryDirectory(prefix="tree2c_l_") as d:
            p = os.path.join(d, "m.txt")
            bst.save_model(p)
            m = FL.load(p, **lkw)
            same = I.dumps(m) == I.dumps(FL.load(obj if obj is not None else bst, **lkw))
            I.verify(m)
            fb = lgb.Booster(model_file=p)
            xm, xp = pred(fb, X, pkw, True), pred(fb, X, pkw, False)
            mem = bool((bits_ne(pred(bst, X, pkw, True), xm, "f64") == 0).all() and (bits_ne(pred(bst, X, pkw, False), xp, "f64") == 0).all())
            xm, xp, fused = unfused(m, X, xm, xp, ulp)      # ARM64: linear leaves computed with FMA (docs/COMPATIBILITY.md section 2)
            cm, co = run_c([(m, X, api, {})], d, "c")[0]
            bm, bo, mu = diff_rows(cm, co, xm, xp, "f64", ulp)
            ok = same and bm == 0 and bo == 0
            RES.append((name, ok, "IR same %s, margin diff rows %d, output diff rows %d (max %d ulp), trees %d, transform %s%s, %.1fs"
                        % (same, bm, bo, mu, len(m["trees"]), (m.get("transform") or {}).get("name"),
                           ("" if mem else ", in-memory Booster != file") + (", library uses FMA" if fused else ""), time.time() - t0)))
    except Exception:  # noqa: BLE001
        RES.append((name, False, traceback.format_exc()[-1500:]))


def train(params, X, y, rounds=20, dkw=None):
    return lgb.train(dict(BASE, **params), lgb.Dataset(X, y, **(dkw or {})), rounds)


def main():
    n = 2000
    X, y = data(n)
    rng = np.random.default_rng(1)
    yb = (y > 0).astype(float)
    ypos = np.abs(y) + 0.1
    yc = np.digitize(y, [-1, 1]).astype(float)
    for obj, lab, extra in (("regression", y, {}), ("regression", y, {"reg_sqrt": True}), ("regression_l1", y, {}),
                            ("huber", y, {}), ("fair", y, {}), ("quantile", y, {"alpha": 0.3}), ("mape", ypos, {}),
                            ("poisson", ypos, {}), ("gamma", ypos, {}), ("tweedie", ypos, {}),
                            ("binary", yb, {}), ("binary", yb, {"sigmoid": 0.7}), ("binary", yb, {"sigmoid": 2.52945}), ("cross_entropy", yb * 0.8 + 0.1, {}),
                            ("cross_entropy_lambda", yb * 0.8 + 0.1, {}),
                            ("multiclass", yc, {"num_class": 3}), ("multiclassova", yc, {"num_class": 3})):
        name = " ".join([obj] + ["%s=%s" % kv for kv in extra.items()])
        if obj == "cross_entropy_lambda" and VER < (3, 3):   # computes log(1 + exp(x)) (docs/COMPATIBILITY.md section 2)
            check(name + " (before 3.3, output 4 ulp tolerance)", train(dict(objective=obj, **extra), X, lab), X, ulp=4)
        else:
            check(name, train(dict(objective=obj, **extra), X, lab), X)
    g = {"group": np.full(n // 100, 100, np.int32)}             # old LightGBM crashes on a list with numpy 2
    lab = rng.integers(0, 4, n).astype(float)
    check("lambdarank", train({"objective": "lambdarank"}, X, lab, dkw=g), X)
    if VER >= (3, 0):
        check("rank_xendcg", train({"objective": "rank_xendcg"}, X, lab, dkw=g), X)
    check("missing Zero type (zero_as_missing)", train({"objective": "binary", "zero_as_missing": True}, X, yb), X)
    check("missing None type (use_missing=False)", train({"objective": "binary", "use_missing": False}, X, yb), X)
    Xc = X.copy()
    Xc[:, 0] = rng.integers(0, 12, n)
    Xc[:, 5] = rng.choice([0, 3, 7, 40], n).astype(float)
    Xc[rng.random(n) < 0.08, 0] = np.nan
    b = train({"objective": "multiclass", "num_class": 3, "max_cat_to_onehot": 2, "min_data_per_group": 5, "cat_smooth": 1},
              Xc, yc, dkw={"categorical_feature": [0, 5]})
    Xt = Xc.copy()
    Xt[rng.random(n) < 0.05, 0] = 99                     # unseen category
    Xt[rng.random(n) < 0.03, 5] = -3                     # negative category (LightGBM: right)
    check("2 categorical columns (NaN, unseen, negative), 3-class", b, Xt)
    Xf = Xc.copy()                                       # fractional, negative, large values in categorical columns (cat_int "trunc": truncated toward 0)
    for c in (0, 5):
        sel = rng.random(n) < 0.4
        Xf[sel, c] = Xf[sel, c] + rng.choice([0.5, 0.99, -0.5], int(sel.sum()))
        sel = rng.random(n) < 0.1
        Xf[sel, c] = rng.choice([-0.5, -0.99, -1.0, -1.5, 1e10, 2.0 ** 31, 3e9, np.inf, -np.inf], int(sel.sum()))
    check("categorical fractional/negative/large/+-inf (truncated toward 0), 3-class", b, Xf)
    for nm, extra in (("None type", {"use_missing": False}), ("Zero type", {"zero_as_missing": True})):
        b = train(dict({"objective": "binary", "max_cat_to_onehot": 2, "min_data_per_group": 5, "cat_smooth": 1}, **extra),
                  Xc, yb, dkw={"categorical_feature": [0, 5]})
        hit = sum(0 in t for tr in FL.load(b)["trees"] for t in tr["test"] if isinstance(t, list))
        check("categorical + missing %s (NaN rows, %d sets containing 0)" % (nm, hit), b, Xt)
    if VER >= (3, 2):
        check("linear leaf (with NaN)", train({"objective": "regression", "linear_tree": True, "linear_lambda": 0.1}, X, y), X)
    rf = {"boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.7, "feature_fraction": 0.8}
    check("rf regression", train(dict(rf, objective="regression"), X, y), X)
    brf = train(dict(rf, objective="binary"), X, yb, 30)
    check("rf binary", brf, X)
    check("dart", train({"objective": "regression", "boosting": "dart", "drop_rate": 0.3}, X, y), X)
    gp = {"data_sample_strategy": "goss"} if VER >= (4, 0) else {"boosting": "goss"}
    check("goss", train(dict(gp, objective="regression"), X, y), X)
    es = {"pred_early_stop": True, "pred_early_stop_freq": 3, "pred_early_stop_margin": 1.5}
    bb = train({"objective": "binary"}, X, yb, 40)
    check("prediction early stopping binary", bb, X, pkw=es, lkw={"early_stop": (3, 1.5)})
    bmc = train({"objective": "multiclass", "num_class": 3}, X, yc, 40)
    check("prediction early stopping multiclass", bmc, X, pkw=es, lkw={"early_stop": (3, 1.5)})
    check("prediction early stopping rf binary", brf, X, pkw=dict(es, pred_early_stop_margin=0.2), lkw={"early_stop": (3, 0.2)})
    check("prediction early stopping regression (unused by LightGBM too)", train({"objective": "regression"}, X, y), X, pkw=es, lkw={"early_stop": (3, 1.5)})
    check("single-leaf tree", train({"objective": "regression", "min_data_in_leaf": n}, X, y, 3), X)
    check("255 leaves", train({"objective": "regression", "num_leaves": 255, "min_data_in_leaf": 2}, X, y, 10), X)
    check("first 7 rounds only", bb, X, pkw={"num_iteration": 7}, lkw={"rounds": 7})
    Xi = X.copy()
    Xi[rng.random(Xi.shape) < 0.05] = np.inf
    Xi[rng.random(Xi.shape) < 0.05] = -np.inf
    check("+-inf input", bb, Xi)
    X32 = X.astype(np.float32).astype(np.float64)
    check("float input API", train({"objective": "binary"}, X32, yb), X32, api="f32")
    from lightgbm import LGBMClassifier
    w = LGBMClassifier(n_estimators=200, num_leaves=15, verbose=-1, n_jobs=4)
    try:
        w.fit(X[: n // 2], yb[: n // 2], eval_set=[(X[n // 2:], yb[n // 2:])], callbacks=[lgb.early_stopping(5, verbose=False)])
    except TypeError as e:                       # old LightGBM wrapper is incompatible with new sklearn (force_all_finite etc.)
        RES.append(("sklearn wrapper", None, "incompatible with installed sklearn (%s)" % str(e)[:60]))
    else:
        check("sklearn wrapper (best_iteration %d)" % w.best_iteration_, w.booster_, X, obj=w)
    try:
        import pandas as pd
        df = pd.DataFrame(Xc, columns=["c%d" % i for i in range(Xc.shape[1])])
        df["c0"] = pd.Categorical.from_codes(np.where(np.isnan(Xc[:, 0]), -1, Xc[:, 0]).astype(int), categories=list("abcdefghijkl"))
        bp = lgb.train(dict(BASE, objective="binary"), lgb.Dataset(df, yb), 10)
    except (ImportError, AttributeError) as e:  # 4.0 pandas path uses a function removed in numpy 2
        RES.append(("pandas category values -> meta", None, str(e)[:60]))
    else:
        pc = FL.load(bp)["meta"].get("pandas_categorical")
        RES.append(("pandas category values -> meta", pc == [list("abcdefghijkl")], "meta.pandas_categorical = %s" % pc))
    return summary(RES, "LightGBM %s" % lgb.__version__)


if __name__ == "__main__":
    sys.exit(main())
