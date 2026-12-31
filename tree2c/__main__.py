"""python -m tree2c {build,check,info,export}. See docs/USAGE.md."""
import argparse
import sys

from .build import AUTO_CHAINS, DEFAULT_CC, DEFAULT_CFLAGS, DEFAULT_CXX, LAYOUTS, BuildError, build, check, describe, export, open_model


def _opts(p):
    """Add the model loading options (build, info, export) to p."""
    p.add_argument("--rounds", type=int, help="number of leading boosting rounds to use (XGBoost, LightGBM; default all)")
    p.add_argument("--missing", type=float, help="value treated as missing besides NaN (XGBoost, e.g. -999)")
    p.add_argument("--early-stop", nargs=2, type=float, metavar=("FREQ", "MARGIN"), help="LightGBM prediction early stopping (pred_early_stop_freq, _margin)")


def _load_kw(a):
    """Command-line arguments -> loading options for open_model."""
    return dict(rounds=a.rounds, missing=a.missing, early_stop=None if a.early_stop is None else tuple(a.early_stop))


def main(argv=None):
    """Command-line entry point -> exit code (0 = success)."""
    ap = argparse.ArgumentParser(prog="python -m tree2c", description="tree models (XGBoost, LightGBM, sklearn) -> optimized C header, verified against the original")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="model -> C header + self-test, test vector, manifest next to it (written only if verification passes)")
    b.add_argument("model", help="XGBoost (.json, .ubj), LightGBM (.txt) or tree2c JSON (with check) file")
    b.add_argument("out", help="output header path, e.g. out/gbm_model.h")
    b.add_argument("--name", help="C name prefix: function <name>_predict, macro <NAME>_NF ... (default: header file name without .h)")
    b.add_argument("--data", help="real input rows (.npy, .parquet, .csv, .feather, glob); used for verification and timing if given (recommended)")
    b.add_argument("--feature-names", help="expected input names and order: comma list, @file (one per line / JSON list / {\"cols\": [...]}), @file.json#key. Must match the model's names if it has them")
    _opts(b)
    b.add_argument("--api", choices=["f32", "f64"], help="input type the function takes (default = model input type: XGBoost, sklearn tree/forest/GB f32; sklearn HGB, LightGBM f64)")
    b.add_argument("--layout", default="auto", choices=LAYOUTS, help="code layout (auto = by data size and tree count)")
    b.add_argument("--chains", default="auto", help="chain count = trees traversed together (auto = time %s and choose)" % ", ".join(map(str, AUTO_CHAINS)))
    b.add_argument("--cflags", default=DEFAULT_CFLAGS)
    b.add_argument("--cc", default=DEFAULT_CC, help="C compiler command (may hold arguments, e.g. \"gcc -m32\")")
    b.add_argument("--cxx", default=DEFAULT_CXX, help="C++ compiler command")
    b.add_argument("--core", type=int, help="CPU core to pin during timing (taskset, Linux)")
    b.add_argument("--rows", type=int, default=20000, help="max rows to use from real data (random sample by --seed, row order kept)")
    b.add_argument("--synth", type=int, default=20000, help="number of synthetic boundary rows")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--ulp", type=int, default=2, help="output ulp tolerance with an output transform (margin always 0)")
    b.add_argument("--work", help="work directory (default temporary, removed on success)")

    c = sub.add_parser("check", help="recompile a built header on this machine and verify against the test vector next to it (original library not needed)")
    c.add_argument("header", help="header path written by build, e.g. out/gbm_model.h")
    c.add_argument("--cflags", default=DEFAULT_CFLAGS)
    c.add_argument("--cc", default=DEFAULT_CC)
    c.add_argument("--cxx", default=DEFAULT_CXX)
    c.add_argument("--core", type=int, help="CPU core to pin (taskset, Linux)")

    i = sub.add_parser("info", help="model summary")
    i.add_argument("model")
    _opts(i)

    e = sub.add_parser("export", help="XGBoost or LightGBM model -> tree2c JSON (with check = expected values from the original; for build on a machine without the original library)")
    e.add_argument("model")
    e.add_argument("out", help="output tree2c JSON path")
    _opts(e)
    e.add_argument("--data", help="real input rows to add to check (same format as build --data)")
    e.add_argument("--rows", type=int, default=2000, help="max rows to add from real data")
    e.add_argument("--synth", type=int, default=2000, help="number of synthetic boundary rows (f64 input: also a copy cast to f32)")
    e.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            build(a.model, a.out, a.name, data=a.data, feature_names=a.feature_names, api=a.api, layout=a.layout,
                  chains=a.chains, cflags=a.cflags, cc=a.cc, cxx=a.cxx, core=a.core, n_real=a.rows, n_synth=a.synth, seed=a.seed,
                  ulp=a.ulp, work_dir=a.work, **_load_kw(a))
            print("PASS")
            return 0
        if a.cmd == "check":
            ok, _ = check(a.header, a.cflags, a.cc, a.cxx, a.core)
            print("PASS" if ok else "FAIL")
            return 0 if ok else 1
        if a.cmd == "export":
            m = export(a.model, a.out, a.data, n_real=a.rows, n_synth=a.synth, seed=a.seed, **_load_kw(a))
            print("%s: %d test rows" % (a.out, len(m["check"]["x"])))
            return 0
        if a.cmd == "info":
            s = open_model(a.model, need_ref=False, **_load_kw(a))
            meta = s.m.get("meta", {})
            rows = [(k, v) for k, v in describe(s).items() if v is not None] + [("model_id", s.model_id), ("input_names", ", ".join(s.m["inputs"]))]
            rows += [(k, meta[k]) for k in ("best_iteration", "categorical_inputs", "missing") if k in meta]
            if s.m.get("encode"):                     # inputs mapping category values to codes (IR encode)
                rows.append(("encode", ", ".join("%s: %d values" % (s.m["inputs"][e["in"]], len(e["values"])) for e in s.m["encode"])))
            if meta.get("category_values"):          # categorical columns taken as codes (lists in IR meta and manifest)
                rows.append(("category_values", ", ".join("%s: %d values" % (k, len(v)) for k, v in meta["category_values"].items())))
            w = max(len(k) for k, _ in rows)
            for k, v in rows:
                print("%-*s %s" % (w, k, v))
            return 0
    except Exception as ex:   # known errors (Unsupported, IRError, XGBoostError are ValueError): BuildError in full, others first line; the rest raised
        if not isinstance(ex, (BuildError, ValueError, OSError, ImportError)) and type(ex).__name__ != "LightGBMError":
            raise
        lines = str(ex).strip().splitlines() or [type(ex).__name__]
        print("error: %s" % ("\n".join(lines) if isinstance(ex, BuildError) else lines[0]), file=sys.stderr)
        print("FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
