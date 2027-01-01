#!/usr/bin/env python
"""tree2c build end-to-end tests: per source kind (XGBoost and LightGBM files, sklearn objects, tree2c JSON) build passes (margin bit-identical, output within ulp tolerance),
unsupported models and bad input are rejected, changed input order is blocked, the self-test (check) catches a corrupted header.
Run: python -m tree2c.tests.test_build   (from the repository root; needs xgboost, lightgbm, sklearn, pandas, pyarrow (parquet)); last line ALL PASS
Temporary files go under TMPDIR (default /tmp), removed per test (kept for failed tests)."""
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import tree2c  # noqa: E402
from tree2c import BuildError, Unsupported  # noqa: E402
from tree2c.__main__ import main as cli  # noqa: E402
from tree2c import from_sklearn, from_xgboost, ir  # noqa: E402
from tree2c.build import numpy_simd_math, read_data, unfused  # noqa: E402
from tree2c.tests.test_engine import summary  # noqa: E402

RES = []
FAST = dict(n_synth=3000, n_real=3000)


def _header(m):
    """Header path written by build (source file in the test directory)."""
    return os.path.join(os.path.dirname(m["source"]), "out", m["stem"] + ".h")


def data(n=6000, nf=12, seed=0, nan=0.05):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, nf)).astype(np.float32)
    y = (X[:, 0] * 1.5 + np.sin(X[:, 1] * 2) + X[:, 2] * X[:, 3] + 0.3 * rng.standard_normal(n)).astype(np.float32)
    m = rng.random((n, nf)) < nan
    m[:, 0] &= rng.random(n) < 0.5          # NaN rate differs per feature -> both left and right missing directions occur
    X[m] = np.nan
    return X, y


def case(name, make, expect="pass", keep=False, post=None, **kw):
    """make(d) -> build source (path or object), or (source, extra build options). kw = build options (on top of FAST).
    keep=True: keep and return the directory on success. post(manifest) -> problem (string) or None."""
    t0 = time.time()
    d = tempfile.mkdtemp(prefix="tree2c_t_")
    ok = False
    try:
        src = make(d)
        if isinstance(src, tuple):
            src, more = src
            kw = dict(kw, **more)
        try:
            m = tree2c.build(src, os.path.join(d, "out", "t_%s.h" % name), **dict(FAST, work_dir=os.path.join(d, "work"), **kw))
            got = "pass"
            v = m["verify"]["c"]
            info = "%s %s, layout %s, chains %d, trees %d, depth %d, margin %d, outputs %d, output max %d ulp, rows %s" % (
                m["kind"], m["model"], m["layout"], m["chains"], m["trees"], m["depth"], m["n_margin"], m["n_out"], v["out_max_ulp"],
                "/".join("%s %d" % kv for kv in m["rows"].items()))
        except Unsupported as e:
            got, info = "unsupported", str(e)
        except BuildError as e:
            got, info = "builderror", str(e).splitlines()[0]
        ok = got == expect
        if ok and got == "pass" and post is not None:
            bad = post(m)
            if bad:
                ok, info = False, bad + " | " + info
        RES.append((name, ok, "%s (expected %s) | %s | %.1fs" % (got, expect, info, time.time() - t0)))
        return d if keep and ok else None
    except Exception:  # noqa: BLE001
        RES.append((name, False, traceback.format_exc()[-1200:]))
    finally:
        if ok and not keep:
            shutil.rmtree(d, ignore_errors=True)
        elif not ok:
            print("  (failed artifacts: %s)" % d, flush=True)


def xgb_file(params, rounds, X, y, fmt="json", dm_kw=None):
    import xgboost as xgb

    def make(d):
        b = xgb.train(dict(params, nthread=4, seed=0), xgb.DMatrix(X, label=y, **(dm_kw or {})), rounds)
        p = os.path.join(d, "m." + fmt)
        b.save_model(p)
        return p
    return make


def fma_expected(dart, gbtree, gb):
    """unfused on any CPU (arm64=True): margins 1 ulp off count as FMA rounding for a DART model only; a larger difference is an error.
    gb: GradientBoosting with a sub-model that has more margins than the outer model."""
    with tempfile.TemporaryDirectory(prefix="tree2c_t_") as d:
        m, g = (from_xgboost.load(f(d)) for f in (dart, gbtree))
    X = ir.test_rows(m, 300)
    ref, gref = (np.array([ir.predict(k, r)[0] for r in X], np.float64) for k in (m, g))
    near = np.nextafter(ref.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    far = near.copy()
    far[7] += 0.01
    mg, out, fused = unfused(m, X, near, near, arm64=True)
    ok = fused and np.array_equal(mg, ref) and np.array_equal(out, ref)
    ok &= not unfused(m, X, near, near, arm64=False)[2] and not unfused(m, X, ref, ref, arm64=True)[2] and not unfused(g, X, gref + 1, gref + 1, arm64=True)[2]
    for a, b in ((far, far), (near, far)):                    # margin beyond the bound; output that does not follow from the margin
        try:
            unfused(m, X, a, b, arm64=True)
            ok = False
        except BuildError:
            pass
    s = from_sklearn.load(gb)
    ref = np.array([ir.predict(s, r)[0] for r in X], np.float64)
    near = np.nextafter(ref, np.inf)
    mg, _, fused = unfused(s, X, near, near, arm64=True)
    ok &= fused and np.array_equal(mg, ref)
    RES.append(("fma_expected_values", bool(ok), "1 ulp accepted for DART, larger differences rejected"))


def main():
    import lightgbm as lgb
    import sklearn
    import xgboost as xgb
    from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                                  IsolationForest, RandomForestClassifier)
    from sklearn.linear_model import LinearRegression

    X, y = data()
    yb = (y > np.nanmedian(y)).astype(np.float32)
    y3 = np.digitize(y, np.nanquantile(y, [0.33, 0.66])).astype(np.float32)
    X0 = np.nan_to_num(X)
    base = dict(eta=0.1)
    reg = dict(base, objective="reg:squarederror", max_depth=4)
    print("XGBoost %s | LightGBM %s | sklearn %s" % (xgb.__version__, lgb.__version__, sklearn.__version__), flush=True)

    # XGBoost files
    kept = case("xgb_reg_cbt", xgb_file(reg, 120, X, y), keep=True, layout="cbt", data=X)
    case("xgb_ubj", xgb_file(reg, 30, X, y, "ubj"), data=X)
    case("xgb_binary_logistic", xgb_file(dict(base, objective="binary:logistic", max_depth=5), 60, X, yb), data=X)
    case("xgb_softprob_3", xgb_file(dict(base, objective="multi:softprob", num_class=3, max_depth=4), 30, X, y3), data=X)
    case("xgb_softmax_argmax", xgb_file(dict(base, objective="multi:softmax", num_class=3, max_depth=4), 30, X, y3))
    case("xgb_d14_flat", xgb_file(dict(reg, max_depth=14, min_child_weight=0), 20, X, y),
         post=lambda m: None if m["layout"] == "flat" else "layout %s" % m["layout"])
    case("xgb_api_f64", xgb_file(reg, 30, X, y), api="f64", data=X)
    Xw = np.random.default_rng(3).standard_normal((3000, 300)).astype(np.float32)
    case("xgb_wide_300", xgb_file(dict(reg, max_depth=5), 30, Xw, Xw[:, :20].sum(1)), data=Xw)
    Xm = np.where(np.isnan(X), np.float32(-999), X)
    case("xgb_missing_m999", xgb_file(reg, 30, Xm, y, dm_kw={"missing": -999.0}), missing=-999.0, data=Xm)
    dart = dict(reg, booster="dart", rate_drop=0.3)
    case("xgb_dart", xgb_file(dart, 20, X, y))               # ARM64: expected values without FMA (unfused)
    fma_expected(xgb_file(dart, 20, X, y), xgb_file(reg, 20, X, y),
                 GradientBoostingRegressor(n_estimators=10, init=AdaBoostRegressor(n_estimators=5, random_state=0), random_state=0).fit(X0, y))
    names = ["feat_%d" % i for i in range(X.shape[1])]
    swapped = names[:3] + [names[4], names[3]] + names[5:]
    case("xgb_names_ok", xgb_file(reg, 30, X, y, dm_kw={"feature_names": names}), feature_names=",".join(names))

    def names_file(d):                                         # names from a key of a JSON file
        with open(os.path.join(d, "cols.json"), "w") as f:
            json.dump({"model": {"cols": names}}, f)
        return xgb_file(reg, 10, X, y, dm_kw={"feature_names": names})(d), {"feature_names": "@%s#model" % os.path.join(d, "cols.json")}
    case("xgb_names_from_json_key", names_file)
    case("xgb_names_swapped_rejected", xgb_file(reg, 30, X, y, dm_kw={"feature_names": names}), expect="builderror", feature_names=swapped)
    case("xgb_unnamed_gets_names", xgb_file(reg, 30, X, y), feature_names=names)
    Xc = X.copy()
    cat = np.random.default_rng(5).integers(0, 6, len(Xc))
    Xc[:, 4] = cat
    yc = y + np.array([3.0, -2.0, 0.5, 4.0, -3.0, 1.0], np.float32)[cat]
    case("xgb_categorical", xgb_file(dict(reg, max_depth=3, tree_method="hist", max_cat_to_onehot=1), 10, Xc, yc,
                                     dm_kw=dict(feature_types=["q"] * 4 + ["c"] + ["q"] * 7, enable_categorical=True)), data=Xc)
    case("xgb_gblinear_rejected", xgb_file(dict(booster="gblinear"), 10, X0, y), expect="unsupported")
    case("xgb_early_stop_option_rejected", xgb_file(reg, 10, X, y), expect="builderror", early_stop=(5, 1.0))
    case("xgb_rounds_0_rejected", xgb_file(reg, 10, X, y), expect="builderror", rounds=0)
    case("ulp_negative_rejected", xgb_file(dict(base, objective="binary:logistic", max_depth=3), 10, X, yb), expect="builderror", ulp=-1)
    case("no_rows_rejected", xgb_file(reg, 10, X, y), expect="builderror", n_synth=0)
    fnames = ["f%d" % i for i in range(X.shape[1])]           # model using f0 ... as real names: swapped names are blocked
    case("xgb_f_names_swapped_rejected", xgb_file(reg, 10, X, y, dm_kw={"feature_names": fnames}), expect="builderror",
         feature_names=[fnames[1], fnames[0]] + fnames[2:])

    def options_in_header(m):                                  # model ID from the file only, options in the header comment and manifest
        with open(m["source"], "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()[:16]
        with open(_header(m), encoding="utf-8") as f:
            h = f.read()
        return (None if m["model_id"] == sha and "Build options: rounds=20 (not part of the model ID); boosting rounds used 20/30" in h and m["options"] == {"rounds": 20}
                and "FEATURE_NAMES" not in h else "model ID %s (file %s), options %s" % (m["model_id"], sha, m["options"]))
    case("xgb_options_in_header_not_id", xgb_file(reg, 30, X, y), rounds=20, post=options_in_header)

    def quantile_saved(ver):                                   # file with only the saved version changed: quantile output sorting follows the saved version (sorted from 3.4.0)
        def make(d):
            p = xgb_file(dict(base, objective="reg:quantileerror", quantile_alpha=np.array([0.2, 0.5, 0.8]), eta=1.0, max_depth=4),
                         8, X, y)(d)
            with open(p) as f:
                js = json.load(f)
            js["version"] = ver
            with open(p, "w") as f:
                json.dump(js, f)
            return p
        return make
    for ver in ([3, 3, 0], [3, 4, 1]):
        sort = ver >= [3, 4, 0]
        case("xgb_quantile_saved_%d%d%d" % tuple(ver), quantile_saved(ver), data=X,
             post=lambda m, sort=sort: None if (m["transform"] == "sort") == sort else "output transform %s (must follow the saved version)" % m["transform"])

    # real data file (parquet): columns selected by name in model input order
    def parquet_src(d):
        import pandas as pd
        cols = ["c%d" % i for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=cols)
        df["extra"] = 1.0
        pq = os.path.join(d, "rows.parquet")
        df[cols[::-1] + ["extra"]].to_parquet(pq)
        df[::-1].reset_index(drop=True).to_feather(os.path.join(d, "rows.feather"))
        df.to_csv(os.path.join(d, "rows.csv"), index=False)
        for ext, order in (("parquet", 1), ("feather", -1), ("csv", 1)):
            got = read_data(os.path.join(d, "rows." + ext), cols)
            assert np.array_equal(got.astype(np.float32), X[::order], equal_nan=True), "read_data " + ext
        return xgb_file(reg, 30, X, y, dm_kw={"feature_names": cols})(d), {"data": pq}
    case("xgb_data_parquet_cols", parquet_src)

    def parquet_unnamed(d):                                   # model trained without names + data with other column names: taken by position
        import pandas as pd
        pq = os.path.join(d, "rows.parquet")
        pd.DataFrame(X, columns=["a%d" % i for i in range(X.shape[1])]).to_parquet(pq)
        return xgb_file(reg, 20, X, y)(d), {"data": pq}
    case("xgb_unnamed_data_by_position", parquet_unnamed, post=lambda m: None if m["rows"]["real"] == 3000 else "real rows %s" % m["rows"])
    def npy_pathlib(d):                                       # path also given as pathlib.Path
        p = os.path.join(d, "rows.npy")
        np.save(p, X)
        return xgb_file(reg, 20, X, y)(d), {"data": pathlib.Path(p)}
    case("xgb_data_pathlib", npy_pathlib, post=lambda m: None if m["rows"]["real"] == 3000 else "real rows %s" % m["rows"])
    case("xgb_data_missing_file", lambda d: (xgb_file(reg, 10, X, y)(d), {"data": os.path.join(d, "none.parquet")}), expect="builderror")

    # LightGBM files
    def lgb_file(params, rounds, X_, y_):
        def make(d):
            b = lgb.train(dict({"verbose": -1, "num_threads": 4, "seed": 0}, **params), lgb.Dataset(X_, y_), rounds)
            p = os.path.join(d, "m.txt")
            b.save_model(p)
            return p
        return make
    case("lgb_binary", lgb_file({"objective": "binary"}, 40, X, yb), data=X)
    case("lgb_binary_api_f32", lgb_file({"objective": "binary"}, 40, X, yb), api="f32", data=X)
    case("lgb_multiclass_early_stop", lgb_file({"objective": "multiclass", "num_class": 3}, 40, X, y3), early_stop=(5, 1.5), data=X)
    case("lgb_missing_option_rejected", lgb_file({"objective": "regression"}, 10, X, y), expect="builderror", missing=-999.0)

    def lgb_export(d):                                        # tree2c JSON of an f64-input model, built with f32 api
        p = lgb_file({"objective": "binary"}, 30, X, yb)(d)
        q = os.path.join(d, "l.tree2c.json")
        tree2c.export(p, q)
        return q
    case("lgb_export_then_build_f32", lgb_export, api="f32", post=lambda m: None if m["rows"]["check"] >= 1000 else "check rows %s" % m["rows"])

    # sklearn objects, tree2c JSON
    case("sk_rf_object", lambda d: RandomForestClassifier(20, max_depth=6, random_state=0).fit(X, y3), data=X)
    case("sk_hgb_object", lambda d: HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X, y3), data=X)
    case("sk_rf_one_class_cbt", lambda d: RandomForestClassifier(10, max_depth=5, random_state=0).fit(X, np.zeros(len(X), int)),
         layout="cbt", data=X)
    case("sk_iforest_object", lambda d: IsolationForest(n_estimators=40, random_state=0).fit(X), data=X)

    def hgb_strcat(d):                                        # string-category model trained without names + names given: list keys get the new names
        S = X0.astype(object)
        S[:, 3] = np.array(["a", "b", "zz", "c"], object)[(np.abs(X0[:, 3]) * 2).astype(int) % 4]
        return HistGradientBoostingClassifier(max_iter=20, random_state=0, categorical_features=[3]).fit(S, y3), {"feature_names": names}
    case("sk_hgb_string_cats_named", hgb_strcat, post=lambda m: None if m.get("category_values") == {names[3]: ["a", "b", "c", "zz"]}
         and m["input_names"] == names else "category_values %s, inputs %s" % (m.get("category_values"), m["input_names"][:4]))
    case("sk_adaboost_median", lambda d: AdaBoostRegressor(n_estimators=30, random_state=0).fit(X0, y), data=X0)   # margin 30, output 1
    case("sk_nontree_rejected", lambda d: AdaBoostRegressor(LinearRegression(), n_estimators=3, random_state=0).fit(X0, y),
         expect="unsupported")

    def gb_json(d, tamper=None):
        gb = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0).fit(X0, y3)
        p = os.path.join(d, "gb.tree2c.json")
        tree2c.export(gb, p, X0)
        if tamper:
            with open(p) as f:
                m = json.load(f)
            tamper(m)
            with open(p, "w") as f:
                json.dump(m, f)
        return p
    case("sk_gb_tree2c_json", gb_json, data=X0)

    def rf_json_inf(d):                                       # sklearn rejects +-inf -> IR build also drops real rows with +-inf
        p = os.path.join(d, "rf.tree2c.json")
        tree2c.export(RandomForestClassifier(10, max_depth=5, random_state=0).fit(X, y3), p, X)
        Xi = X[:3000].copy()                                  # FAST n_real 3000 -> all used
        Xi[:500, 2] = np.inf
        return p, {"data": Xi}
    case("sk_json_inf_rows_dropped", rf_json_inf, post=lambda m: None if m["rows"]["real"] == 2500 and not m["inf_checked"]
         else "real rows %s, inf_checked %s" % (m["rows"], m["inf_checked"]))
    case("ir_without_check_rejected", lambda d: gb_json(d, lambda m: m.pop("check")), expect="builderror")

    def bump(m):
        m["check"]["margin"][7][0] = float(np.nextafter(m["check"]["margin"][7][0], np.inf))
    case("ir_wrong_check_rejected", lambda d: gb_json(d, bump), expect="builderror", chains=1, layout="flat")
    d = tempfile.mkdtemp(prefix="tree2c_t_")                  # failed build: existing header unchanged, also with the output directory as work_dir
    hp = os.path.join(d, "m.h")
    tree2c.build(gb_json(d), hp, **FAST)
    with open(hp, "rb") as f:
        before = f.read()
    try:
        tree2c.build(gb_json(d, bump), hp, **dict(FAST, work_dir=d, layout="flat"))
        msg = "no error"
    except BuildError as e:
        msg = str(e).splitlines()[0]
    with open(hp, "rb") as f:
        RES.append(("failed_build_keeps_header", msg != "no error" and f.read() == before, msg))
    shutil.rmtree(d, ignore_errors=True)

    def xgb_export(d):
        p = xgb_file(dict(base, objective="binary:logistic", max_depth=4), 30, X, yb)(d)
        q = os.path.join(d, "x.tree2c.json")
        tree2c.export(p, q, X)
        return q
    case("xgb_export_then_build", xgb_export, data=X)

    # self-test (check) must catch a corrupted header: change the boundary of the first root (th[1])
    if kept:
        out = os.path.join(kept, "out")
        hp = os.path.join(out, "t_xgb_reg_cbt.h")
        ok0, _ = tree2c.check(hp)
        with open(hp, encoding="utf-8") as f:
            h = f.read()
        i = h.index("static const T_XGB_REG_CBT_TB T_XGB_REG_CBT_M[")
        j = h.index(",", h.index("{{", i)) + 1
        k = h.index(",", j)
        with open(hp, "w", encoding="utf-8") as f:
            f.write(h[:j] + "0u" + h[k:])
        ok1, _ = tree2c.check(hp)
        RES.append(("check_detects_corruption", ok0 and not ok1, "check before %s, check after changing one threshold %s"
                    % ("PASS" if ok0 else "FAIL", "PASS" if ok1 else "FAIL")))
        tv = os.path.join(out, "t_xgb_reg_cbt_testvec.bin")    # test vector of another model: must report a different model ID
        with open(tv, "r+b") as f:
            f.seek(8 + 9 * 4)
            f.write(b"0123456789abcdef")
        try:
            tree2c.check(hp)
            msg = "no error"
        except BuildError as e:
            msg = str(e).splitlines()[0]
        RES.append(("check_other_model_testvec", "model ID" in msg, msg))
        shutil.rmtree(kept, ignore_errors=True)

    # CLI: info (original library not needed), build (default temporary work directory removed on success), check, export,
    # bad options (--early-stop for XGBoost, chains 0, file name that is no C identifier without --name, LightGBM --early-stop inf) exit with code 1
    d = tempfile.mkdtemp(prefix="tree2c_t_")
    tmp0 = tempfile.tempdir
    try:
        p = xgb_file(reg, 20, X, y)(d)
        out = os.path.join(d, "out", "cli_model.h")
        tempfile.tempdir = os.path.join(d, "tmp")
        os.makedirs(tempfile.tempdir)
        rc = [cli(["info", p]),
              cli(["build", p, out, "--name", "t_cli", "--chains", "4", "--synth", "2000"]),
              cli(["check", out]),
              cli(["export", p, os.path.join(d, "x.tree2c.json"), "--synth", "500"]),
              cli(["build", p, out, "--name", "t_cli", "--early-stop", "5", "1"]),
              cli(["build", p, out, "--name", "t_cli", "--chains", "0"]),
              cli(["build", p, os.path.join(d, "out", "a-b.h")]),
              cli(["info", lgb_file({"objective": "binary"}, 10, X, yb)(d), "--early-stop", "inf", "0"])]
        left = os.listdir(tempfile.tempdir)
        RES.append(("cli_info_build_check", rc == [0, 0, 0, 0, 1, 1, 1, 1] and not left,
                    "exit codes info, build, check, export, four bad options = %s (expected [0, 0, 0, 0, 1, 1, 1, 1]) | temp files left %s" % (rc, left)))
    except Exception:  # noqa: BLE001
        RES.append(("cli_info_build_check", False, traceback.format_exc()[-1200:]))
    finally:
        tempfile.tempdir = tmp0
        shutil.rmtree(d, ignore_errors=True)

    # build warns when numpy computes f64 exp, log with AVX512 (tests the detection function only)
    got = [numpy_simd_math({"exp": {"dd": {"current": c}}}) for c in ("X86_V4", "AVX512_SKX", "X86_V3", "baseline(X86_V2)")]
    RES.append(("numpy_avx512_math_note", got == [True, True, False, False], "X86_V4, AVX512_SKX, X86_V3, baseline -> %s | this machine %s"
                % (got, numpy_simd_math())))

    print()
    return summary(RES, "build")


if __name__ == "__main__":
    sys.exit(main())
