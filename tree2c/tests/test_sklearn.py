#!/usr/bin/env python
"""sklearn front end test (needs sklearn): fits estimators, writes tree2c JSON (with expected values) via tree2c.export,
compares engine C output with the expected values.
  - IR written and read back is byte-identical.
  - margin bit-identical. Output bit-identical without transform, within ULP with one (sklearn computes softmax with numpy).
  - unsupported models are rejected with Unsupported.
Run: python -m tree2c.tests.test_sklearn; last line ALL PASS (another installed version: PYTHONPATH=DIR)
"""
import os
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import sklearn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tree2c import from_sklearn as FS, ir as I  # noqa: E402
from tree2c.build import export  # noqa: E402
from tree2c.tests.test_engine import diff_rows, run_c, summary  # noqa: E402

warnings.filterwarnings("ignore")
V = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
RES = []
N = 1500                                       # rows
ULP = 4                                        # output tolerance with a transform
rng = np.random.default_rng(11)
RAW = np.array([2, 5, 11, 40, 300, 1000, 4097, 77777], np.float64)     # sparse category values (some >= 256)


def data(nf=6, nan=0.08):
    X = rng.standard_normal((N, nf))
    X[rng.random((N, nf)) < nan] = np.nan
    return X


def target(X, kind):
    Z = np.nan_to_num(X)
    y = Z[:, 0] * 1.5 + np.sin(Z[:, 1] * 2) + Z[:, 2] * 0.5 + 0.3 * rng.standard_normal(len(X))
    if kind == "reg":
        return y
    if kind == "pos":
        return np.exp(y * 0.5)
    if kind == "bin":
        return (y > 0).astype(int)
    return np.digitize(y, np.quantile(y, np.linspace(0, 1, kind + 1)[1:-1]) if isinstance(kind, int) else [-1, 1])


def cat_data(cat=(3, 4), ncat=8, nan=0.08):
    X = data(nan=nan)
    for c in cat:
        codes = rng.integers(0, ncat, N)
        X[:, c] = RAW[codes] if ncat <= len(RAW) else codes * 3 + 1
        X[rng.random(N) < nan, c] = np.nan
    return X


def y_cat(X, kind, cat=(3, 4)):
    y = target(X, "reg") + 2.0 * (np.nan_to_num(X[:, cat[0]]) % 3)
    if kind == "reg":
        return y
    k = 2 if kind == "bin" else 3
    return (np.floor(y).astype(int) % k)


def with_unseen(X, cat=(3, 4)):
    """Puts unseen integers, a fraction (5.5) and a negative into categorical columns; sklearn treats all as unseen (missing direction)."""
    Xt = X.copy()
    for c in cat:
        Xt[:40, c] = 6.0
        Xt[40:60, c] = 777.0
        Xt[60:75, c] = 5.5
        Xt[75:90, c] = -2.0
    return Xt


ANY32 = np.array([-3.0, -0.125, 0.5, 7.25, 2.0 ** 40, 1000.0, 3.0, 12.0])          # category values (exact in float32)
ANY64 = np.array([-3.0, 0.1, 1e-300, 16777217.0, 0.3, 7.25, -1e12, 5.0])          # category values (some inexact in float32)


def any_values(Xc, vals, cat=(3, 4)):
    """Categorical column value RAW[k] -> vals[k] (NaN kept)."""
    X = Xc.copy()
    for c in cat:
        k = np.searchsorted(RAW, np.nan_to_num(Xc[:, c], nan=RAW[0]))
        X[:, c] = np.where(np.isnan(Xc[:, c]), np.nan, vals[np.minimum(k, len(vals) - 1)])
    return X


def str_cats(Xc, cat=(3, 4)):
    """Categorical columns to strings: value v -> 'k<v>'. Missing: NaN in the first column, None in the second (sklearn treats None as a category)."""
    S = Xc.astype(object)
    for i, c in enumerate(cat):
        S[:, c] = ["k%d" % v if v == v else (np.nan if i == 0 else None) for v in Xc[:, c]]
    return S


def check(name, est, X, ulp=None, api=None):
    """ulp: output ulp tolerance (default: ULP with a transform, else 0). X: real rows (C input; None: synthetic rows only).
    api: input type of the C function (default = model input type). "f64": X category values need not be exact in float32 (expected values from sklearn)."""
    t0 = time.time()
    try:
        m = export(est, data=X, n_synth=N)
        s = I.dumps(m)
        same = I.dumps(I.loads(s)) == s
        c = m["check"]
        Xc = np.array(c["x"], np.float64)
        if api == "f64" and X is not None:           # check.x holds only rows exact in the model input type: double input compares X directly
            em, eo = FS.expected(est, m, X)
            Xc, c = X, {"out": eo, **({"margin": em} if em is not None else {})}
        with tempfile.TemporaryDirectory(prefix="tree2c_s_") as d:
            cm, co = run_c([(m, Xc, api or m["dtype"]["input"], {})], d, "c")[0]
        xm = np.array(c["margin"]) if "margin" in c else cm      # no margin (single tree, forest, Bagging): compare output only
        tol = ulp if ulp is not None else ULP if "transform" in m else 0
        bm, bo, mu = diff_rows(cm, co, xm, np.array(c["out"]), "f64", tol)
        bm = bm if "margin" in c else -1
        ok = same and bm <= 0 and bo == 0
        RES.append((name, ok, "IR reread %s | margin diff rows %s | output diff rows %d (max %d ulp) | rows %d | trees %d | %.1fs"
                    % (same, "n/a" if bm < 0 else bm, bo, mu, len(Xc), len(m["trees"]), time.time() - t0)))
    except Exception:  # noqa: BLE001
        RES.append((name, False, traceback.format_exc()[-1500:]))


def reject(name, fn):
    try:
        FS.load(fn())
        RES.append((name, False, "not rejected"))
    except FS.Unsupported as e:
        RES.append((name, True, "rejected: %s" % str(e)[:90]))
    except Exception:  # noqa: BLE001
        RES.append((name, False, traceback.format_exc()[-800:]))


def main():
    from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor, ExtraTreesClassifier,
                                  ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
                                  HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor
    X = data()
    nan_gb = V >= (1, 11)                                   # GB accepts NaN from sklearn 1.11
    Xg = X if nan_gb else np.nan_to_num(X, nan=0.25)
    yr, yb, y3 = target(X, "reg"), target(X, "bin"), target(X, "mc")
    check("DT regression+NaN", DecisionTreeRegressor(max_depth=8, random_state=0).fit(X, yr), X)
    check("DT 3-class", DecisionTreeClassifier(max_depth=7, random_state=0).fit(X, y3), X)
    check("DT multi-output classification (2 outputs)", DecisionTreeClassifier(max_depth=6, random_state=0).fit(X, np.stack([yb, y3], 1)), X)
    check("ExtraTree regression", ExtraTreeRegressor(max_depth=8, random_state=0).fit(X, yr), X)
    check("RF multi-output classification (2/3 classes)", RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0)
          .fit(X, np.stack([yb, y3], 1)), X)
    check("RF 3-class (mean)", RandomForestClassifier(n_estimators=30, max_depth=7, random_state=0).fit(X, y3), X)
    check("RF regression", RandomForestRegressor(n_estimators=20, max_depth=8, random_state=0).fit(X, yr), X)
    check("ExtraTrees regression 2 outputs", ExtraTreesRegressor(n_estimators=20, max_depth=7, random_state=0).fit(X, np.stack([yr, yr ** 2], 1)), X)
    check("Bagging regression (DT, 60% features)", BaggingRegressor(DecisionTreeRegressor(max_depth=7), n_estimators=20, max_features=0.6,
                                                     random_state=0).fit(X, yr), X)
    check("Bagging classification (ExtraTree, bootstrap features, 6 samples)",
          BaggingClassifier(ExtraTreeClassifier(max_depth=7), n_estimators=25, max_samples=6, bootstrap_features=True,
                            random_state=3).fit(X, y3), X)
    # IsolationForest: output (decision_function) uses libm pow, bit-identical
    check("IsolationForest(NaN)", IsolationForest(n_estimators=40, random_state=0).fit(X), X, ulp=0)
    check("IsolationForest(50% features, bootstrap samples, contamination 0.1)",
          IsolationForest(n_estimators=30, max_features=0.5, bootstrap=True, contamination=0.1, random_state=1).fit(X), X, ulp=0)
    check("IsolationForest(1 sample: constant score)", IsolationForest(n_estimators=5, max_samples=1, random_state=0).fit(X), X, ulp=0)
    # AdaBoost: rejects NaN/+-inf input (also dropped from export's synthetic rows). Regression output (weighted median) uses no libm: bit-identical
    X0 = np.nan_to_num(X)
    yr0, y90 = target(X0, "reg"), target(X0, 9)
    check("AdaBoost binary (default stump)", AdaBoostClassifier(n_estimators=50, random_state=0).fit(X0, target(X0, "bin")), X0)
    check("AdaBoost 3-class (ExtraTree base, learning rate 0.5)", AdaBoostClassifier(ExtraTreeClassifier(max_depth=3), n_estimators=40,
                                                                        learning_rate=0.5, random_state=0).fit(X0, target(X0, "mc")), X0)
    check("AdaBoost 9-class (column-major decision function array: sequential softmax sum)", AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=3), n_estimators=40, random_state=0).fit(X0, y90), X0)
    check("AdaBoost one class (probability 1)", AdaBoostClassifier(n_estimators=5).fit(X0, np.zeros(len(X0), int)), X0)
    check("AdaBoost regression (weighted median)", AdaBoostRegressor(n_estimators=50, random_state=0).fit(X0, yr0), X0, ulp=0)
    check("AdaBoost regression integer target (frequent tied tree predictions: ties by tree order)", AdaBoostRegressor(
        DecisionTreeRegressor(max_depth=8), n_estimators=100, learning_rate=0.1, loss="square", random_state=0)
          .fit(X0, np.round(yr0).clip(-2, 2)), X0, ulp=0)
    check("GB regression init=AdaBoost regression (sub-model is weighted median)", GradientBoostingRegressor(
        n_estimators=20, max_depth=3, random_state=0, init=AdaBoostRegressor(n_estimators=20, random_state=0)).fit(X0, yr0), X0)
    check("GB 9-class init=AdaBoost(column-major proba: sequential log sum)", GradientBoostingClassifier(
        n_estimators=5, max_depth=2, random_state=0, init=AdaBoostClassifier(n_estimators=20, random_state=0)).fit(X0, y90), X0)
    reject("AdaBoost base is not a tree", lambda: AdaBoostRegressor(LinearRegression(), n_estimators=3).fit(X0, yr0))
    check("GB regression (Dummy init, learning rate 0.137)", GradientBoostingRegressor(n_estimators=60, max_depth=4, learning_rate=0.137,
                                                                     random_state=0).fit(Xg, yr), Xg)
    for loss in ("absolute_error", "huber", "quantile"):
        check("GB regression loss=%s" % loss, GradientBoostingRegressor(n_estimators=30, max_depth=3, loss=loss, random_state=0).fit(Xg, yr), Xg)
    check("GB regression init='zero'", GradientBoostingRegressor(n_estimators=30, max_depth=3, init="zero", random_state=0).fit(Xg, yr), Xg)
    check("GB binary (Dummy prior)", GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=0).fit(Xg, yb), Xg)
    check("GB binary exponential", GradientBoostingClassifier(n_estimators=40, max_depth=3, loss="exponential", random_state=0).fit(Xg, yb), Xg)
    check("GB 3-class (Dummy)", GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0).fit(Xg, y3), Xg)
    check("GB binary init=RF(logit)", GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=0,
                                                                init=RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0))
          .fit(Xg, yb), Xg)
    check("GB exponential init=DT(half_logit)", GradientBoostingClassifier(n_estimators=40, max_depth=3, loss="exponential",
                                                                           init=DecisionTreeClassifier(max_depth=4, random_state=0),
                                                                           random_state=0).fit(Xg, yb), Xg)
    y9 = target(X, 9)
    check("GB 9-class init=DT(multi_logit pairwise sum)", GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=0,
                                                                              init=DecisionTreeClassifier(max_depth=6, random_state=0))
          .fit(Xg, y9), Xg)
    check("GB regression init=GB regression (sub-sub-model Dummy)", GradientBoostingRegressor(
        n_estimators=30, max_depth=3, random_state=0, init=GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=1))
          .fit(Xg, yr), Xg)
    check("GB binary init=HGB classifier (logit)", GradientBoostingClassifier(
        n_estimators=30, max_depth=3, random_state=0, init=HistGradientBoostingClassifier(max_iter=20, random_state=0)).fit(Xg, yb), Xg)
    try:
        import xgboost as xgb
        check("GB regression init=XGBRegressor", GradientBoostingRegressor(
            n_estimators=30, max_depth=3, random_state=0, init=xgb.XGBRegressor(n_estimators=20, max_depth=4, n_jobs=1)).fit(Xg, yr), Xg)
        check("GB binary init=XGBClassifier", GradientBoostingClassifier(
            n_estimators=30, max_depth=3, random_state=0, init=xgb.XGBClassifier(n_estimators=20, max_depth=4, n_jobs=1)).fit(Xg, yb), Xg)
    except ImportError:
        RES.append(("GB init=XGBoost", None, "xgboost not installed"))
    try:
        import lightgbm as lgb
        check("GB binary init=LGBMClassifier", GradientBoostingClassifier(
            n_estimators=30, max_depth=3, random_state=0, init=lgb.LGBMClassifier(n_estimators=20, num_leaves=15, verbose=-1))
              .fit(Xg, yb), Xg)
        check("GB 3-class init=LGBMClassifier(multi_logit)", GradientBoostingClassifier(
            n_estimators=20, max_depth=3, random_state=0, init=lgb.LGBMClassifier(n_estimators=20, num_leaves=15, verbose=-1))
              .fit(Xg, y3), Xg)
    except ImportError:
        RES.append(("GB init=LightGBM", None, "lightgbm not installed"))
    check("HGB regression", HistGradientBoostingRegressor(max_iter=40, random_state=0).fit(X, yr), X)
    check("HGB poisson(exp)", HistGradientBoostingRegressor(loss="poisson", max_iter=40, random_state=0).fit(X, target(X, "pos")), X)
    check("HGB gamma(exp)", HistGradientBoostingRegressor(loss="gamma", max_iter=40, random_state=0).fit(X, target(X, "pos")), X)
    check("HGB 3-class (softmax)", HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X, y3), X)
    check("HGB regression quantile (identity)", HistGradientBoostingRegressor(loss="quantile", quantile=0.8, max_iter=30, random_state=0)
          .fit(X, yr), X)
    check("HGB binary early stopping", HistGradientBoostingClassifier(max_iter=200, early_stopping=True, random_state=0).fit(X, yb), X)
    Xc = cat_data()
    CAT, Xt = {"categorical_features": [3, 4]}, with_unseen(Xc)
    for kind in ("bin", "mc"):
        e = HistGradientBoostingClassifier(max_iter=40, random_state=0, **CAT).fit(Xc, y_cat(Xc, kind))
        check("HGB %s 2 categorical columns+NaN+unseen values" % kind, e, Xt)
    try:
        import pandas as pd
        df = pd.DataFrame(Xc, columns=list("abcdef"))
        df["d"] = pd.Categorical(np.nan_to_num(Xc[:, 3], nan=2).astype(int))
        e = HistGradientBoostingRegressor(max_iter=30, categorical_features="from_dtype", random_state=0).fit(df, y_cat(Xc, "reg"))
        check("HGB pandas categorical column (column order restored)", e, df)
        # string categories: C input is the index in meta.category_values (sklearn order = sorted, None last)
        S = str_cats(Xc)
        dfs, lv = pd.DataFrame(Xc, columns=list("abcdef")), sorted(set(S[:, 3][S[:, 3] == S[:, 3]]))
        dfs["d"] = pd.Categorical(S[:, 3], categories=lv[::-1])          # pandas category order (reversed) does not affect codes
        e = HistGradientBoostingRegressor(max_iter=30, categorical_features="from_dtype", random_state=0).fit(dfs, y_cat(Xc, "reg"))
        check("HGB string categories (pandas categorical column)", e, None)
        cv = FS.load(e)["meta"].get("category_values")
        RES.append(("string category list = sorted order (pandas order ignored)", cv == {"d": lv}, str(cv)[:120]))
        e = HistGradientBoostingClassifier(max_iter=30, random_state=0, **CAT).fit(S, y_cat(Xc, "mc"))
        check("HGB 3-class string categories 2 columns (object array, None category)", e, None)
        cv = FS.load(e)["meta"].get("category_values", {})
        RES.append(("None is the last category in the list", list(cv) == ["f3", "f4"] and cv["f4"][-1] is None and None not in cv["f4"][:-1], str(cv)[:120]))
        if V >= (1, 10):
            check("DT binary string categories (DataFrame)", DecisionTreeClassifier(max_depth=9, random_state=0, **CAT)
                  .fit(pd.DataFrame(S, columns=list("abcdef")), y_cat(Xc, "bin")), None)
            check("RF regression string categories", RandomForestRegressor(n_estimators=15, max_depth=8, random_state=0, **CAT).fit(S, y_cat(Xc, "reg")), None)
            check("Bagging regression (categorical DT) string categories", BaggingRegressor(DecisionTreeRegressor(max_depth=7, **CAT), n_estimators=10,
                                                              random_state=0).fit(S, y_cat(Xc, "reg")), None)
        if V >= (1, 11):
            check("GB binary string categories + init=DT", GradientBoostingClassifier(
                n_estimators=20, max_depth=3, random_state=0, init=DecisionTreeClassifier(max_depth=6, random_state=0), **CAT)
                  .fit(S, y_cat(Xc, "bin")), None)
    except ImportError:
        RES.append(("HGB pandas categories", None, "pandas not installed"))
    if V >= (1, 10):
        check("DT binary categorical (bitset)+NaN+unseen values", DecisionTreeClassifier(max_depth=9, random_state=0, **CAT).fit(Xc, y_cat(Xc, "bin")), Xt)
        check("DT regression splitter=random categorical (hash)",
              DecisionTreeRegressor(max_depth=9, splitter="random", random_state=0, **CAT).fit(Xc, y_cat(Xc, "reg")), Xt)
        check("ExtraTree classification categorical (hash)", ExtraTreeClassifier(max_depth=9, random_state=1, **CAT).fit(Xc, y_cat(Xc, "bin")), Xt)
        check("RF regression categorical (bitset)", RandomForestRegressor(n_estimators=25, max_depth=8, random_state=0, **CAT).fit(Xc, y_cat(Xc, "reg")), Xt)
        Xb = cat_data(cat=(3,), ncat=600)
        check("ExtraTrees classification 600 categories (hash)", ExtraTreesClassifier(n_estimators=20, max_depth=9, random_state=0, categorical_features=[3])
              .fit(Xb, y_cat(Xb, "mc", cat=(3,))), Xb)
        Xh = Xc.copy()           # category value 2 -> 16777217 (inexact in float32): matches on float32-exact input (16777216 is unseen)
        Xh[:, 3] = np.where(Xc[:, 3] == 2, 16777217.0, Xc[:, 3])
        Xh32 = Xh.copy()
        Xh32[:, 3] = np.where(Xh[:, 3] == 16777217.0, 16777216.0, Xh[:, 3])
        eh = DecisionTreeRegressor(max_depth=5, random_state=0, **CAT).fit(Xh, y_cat(Xc, "reg"))
        check("DT category value 16777217 (float32-exact input only)", eh, Xh32)
        # category values: any number (negative, fractional, large). float32-exact values match with float input, others (0.1 etc.) with double input
        Xn, Xn_t = any_values(Xc, ANY32), with_unseen(any_values(Xc, ANY32))
        check("DT category values -3/-0.125/0.5/7.25/2^40 (any number)", DecisionTreeRegressor(max_depth=8, random_state=0, **CAT)
              .fit(Xn, y_cat(Xc, "reg")), Xn_t)
        check("RF classification any category values", RandomForestClassifier(n_estimators=10, max_depth=7, random_state=0, **CAT)
              .fit(Xn, y_cat(Xc, "bin")), Xn_t)
        check("Bagging regression (categorical DT) any category values (categories seen differ per tree)", BaggingRegressor(
            DecisionTreeRegressor(max_depth=7, **CAT), n_estimators=10, max_samples=0.3, random_state=0).fit(Xn, y_cat(Xc, "reg")), Xn_t)
        Xa = np.nan_to_num(Xn, nan=-3.0)            # AdaBoost rejects NaN. Regression fits each tree on a bootstrap sample
        check("AdaBoost regression (categorical DT) any category values", AdaBoostRegressor(DecisionTreeRegressor(max_depth=6, **CAT), n_estimators=20,
                                                                  random_state=0).fit(Xa, y_cat(Xc, "reg")), with_unseen(Xa), ulp=0)
        Xd = any_values(Xc, ANY64)
        check("DT category values 0.1/1e-300/16777217 (double input)", DecisionTreeRegressor(max_depth=8, random_state=0, **CAT)
              .fit(Xd, y_cat(Xc, "reg")), Xd, api="f64")
    Xd = any_values(Xc, ANY64)
    check("HGB category values 0.1/1e-300/16777217/negative (double input)", HistGradientBoostingRegressor(max_iter=30, random_state=0, **CAT)
          .fit(Xd, y_cat(Xc, "reg")), with_unseen(Xd))
    if V >= (1, 11):
        check("GB regression categorical+NaN+unseen values", GradientBoostingRegressor(n_estimators=40, max_depth=4, learning_rate=0.2, random_state=0, **CAT)
              .fit(Xc, y_cat(Xc, "reg")), Xt)
        check("GB binary categorical+NaN", GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=0, **CAT).fit(Xc, y_cat(Xc, "bin")), Xt)
        check("GB 3-class categorical+NaN", GradientBoostingClassifier(n_estimators=25, max_depth=3, random_state=0, **CAT).fit(Xc, y_cat(Xc, "mc")), Xt)
        # tree init gets codes -> front end converts categorical column nodes to sets of original values
        yr_c, yb_c, ym_c = y_cat(Xc, "reg"), y_cat(Xc, "bin"), y_cat(Xc, "mc")
        check("GB regression categorical + init=DT", GradientBoostingRegressor(
            n_estimators=30, max_depth=3, random_state=0, init=DecisionTreeRegressor(max_depth=7, random_state=0), **CAT).fit(Xc, yr_c), Xt)
        check("GB binary categorical + init=RF", GradientBoostingClassifier(
            n_estimators=20, max_depth=3, random_state=0, init=RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0), **CAT)
              .fit(Xc, yb_c), Xt)
        check("GB 3-class categorical + init=DT", GradientBoostingClassifier(
            n_estimators=15, max_depth=3, random_state=0, init=DecisionTreeClassifier(max_depth=6, random_state=0), **CAT).fit(Xc, ym_c), Xt)
        check("GB regression categorical + init=GB(its init=DT)", GradientBoostingRegressor(
            n_estimators=20, max_depth=3, random_state=0, init=GradientBoostingRegressor(
                n_estimators=10, max_depth=3, random_state=1, init=DecisionTreeRegressor(max_depth=5, random_state=0)), **CAT).fit(Xc, yr_c), Xt)
        check("GB regression categorical + init=categorical DT (codes back to categories)", GradientBoostingRegressor(
            n_estimators=20, max_depth=3, random_state=0, init=DecisionTreeRegressor(max_depth=7, random_state=0, **CAT), **CAT)
              .fit(Xc, yr_c), Xt)
        try:
            import xgboost as xgb
            check("GB regression categorical + init=XGBRegressor", GradientBoostingRegressor(
                n_estimators=20, max_depth=3, random_state=0, init=xgb.XGBRegressor(n_estimators=20, max_depth=5, n_jobs=1), **CAT)
                  .fit(Xc, yr_c), Xt)
            check("GB regression categorical + init=XGBoost categorical splits (codes as categories)", GradientBoostingRegressor(
                n_estimators=10, max_depth=3, random_state=0, init=xgb.XGBRegressor(
                    n_estimators=15, max_depth=4, n_jobs=1, enable_categorical=True, feature_types=["q", "q", "q", "c", "c", "q"]),
                **CAT).fit(Xc, yr_c), Xt)
        except ImportError:
            RES.append(("GB categorical + init=XGBoost", None, "xgboost not installed"))
        try:
            import lightgbm as lgb
            check("GB binary categorical + init=LGBMClassifier", GradientBoostingClassifier(
                n_estimators=20, max_depth=3, random_state=0, init=lgb.LGBMClassifier(n_estimators=20, num_leaves=15, verbose=-1), **CAT)
                  .fit(Xc, yb_c), Xt)
            check("GB regression categorical + init=LGBMRegressor(zero as missing)", GradientBoostingRegressor(
                n_estimators=20, max_depth=3, random_state=0,
                init=lgb.LGBMRegressor(n_estimators=20, num_leaves=15, zero_as_missing=True, verbose=-1), **CAT).fit(Xc, yr_c), Xt)
            check("GB regression categorical + init=LightGBM linear leaves (multiplies codes, as sklearn does)", GradientBoostingRegressor(
                n_estimators=10, max_depth=3, random_state=0,
                init=lgb.LGBMRegressor(n_estimators=10, num_leaves=7, linear_tree=True, verbose=-1), **CAT).fit(Xc, yr_c), Xt)
            check("GB binary categorical + init=LightGBM categorical splits (codes as categories)", GradientBoostingClassifier(
                n_estimators=10, max_depth=3, random_state=0,
                init=lgb.LGBMClassifier(n_estimators=15, num_leaves=15, categorical_feature=[3, 4], min_data_per_group=5, verbose=-1),
                **CAT).fit(Xc, yb_c), Xt)
        except ImportError:
            RES.append(("GB categorical + init=LightGBM", None, "lightgbm not installed"))
    check("RF classification one class (vector leaf, 1 output)", RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0)
          .fit(X, np.zeros(len(X), int)), X)
    check("GB regression init=RF(n_jobs 4, expected values in tree order)", GradientBoostingRegressor(
        n_estimators=20, max_depth=3, random_state=0, init=RandomForestRegressor(n_estimators=60, max_depth=6, n_jobs=4, random_state=0))
          .fit(Xg, yr), Xg)
    check("GB binary init=Bagging", GradientBoostingClassifier(
        n_estimators=20, max_depth=3, random_state=0, init=BaggingClassifier(DecisionTreeClassifier(max_depth=5), n_estimators=8,
                                                                             random_state=0)).fit(Xg, yb), Xg)
    # HGB predict_proba is column-major: sequential log sum (docs/IR.md section 4.2)
    check("GB 3-class init=HGB(column-major proba)", GradientBoostingClassifier(
        n_estimators=15, max_depth=3, random_state=0, init=HistGradientBoostingClassifier(max_iter=15, random_state=0)).fit(Xg, y3), Xg)
    check("GB 9-class init=HGB(column-major proba: sequential log sum)", GradientBoostingClassifier(
        n_estimators=5, max_depth=2, random_state=0, init=HistGradientBoostingClassifier(max_iter=5, random_state=0)).fit(Xg, y9), Xg)
    reject("GB regression init=IsolationForest(predict is +-1)", lambda: GradientBoostingRegressor(n_estimators=5, init=IsolationForest(n_estimators=5))
           .fit(np.nan_to_num(X), yr))
    reject("GB regression init=classification tree (predict is a class)", lambda: GradientBoostingRegressor(
        n_estimators=5, init=DecisionTreeClassifier(max_depth=3)).fit(Xg, yb))
    reject("GB init=LinearRegression", lambda: GradientBoostingRegressor(n_estimators=5, init=LinearRegression()).fit(np.nan_to_num(X), yr))
    return summary(RES, "sklearn %s" % sklearn.__version__)


if __name__ == "__main__":
    sys.exit(main())
