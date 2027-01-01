# tree2c usage

Command line, Python API, generated C API, output files and verification. Quick start: [README](../README.md).

## 1. Command line

```
python -m tree2c build  MODEL OUT.h [options]
python -m tree2c check  OUT.h [--cc --cxx --cflags --core]
python -m tree2c info   MODEL [--rounds --missing --early-stop]
python -m tree2c export MODEL OUT.json [options]
```

`MODEL`: XGBoost `.json` / `.ubj`, LightGBM `.txt`, or tree2c JSON (IR + expected values, written by `export`).

The last line of `build` and `check` is `PASS` (exit 0) or `FAIL` (exit 1).

### build

Converts MODEL to the header OUT.h, verifies it against the original library and writes the output files (§4) next to it. Files are written only after all checks pass; on failure the directory is left as it was.

Model and data:

| Option | Meaning |
|---|---|
| `--name NAME` | C name prefix: functions `<name>_*`, macros `<NAME>_*`. Default: file name of OUT.h without `.h`. `build model.json out/gbm_model.h --name gbm` writes `gbm_model.h` defining `gbm_predict` |
| `--data PATH` | real input rows: `.npy`, `.parquet`, `.csv`, `.feather`, glob patterns allowed (files concatenated). `.npy`: columns in model input order. Other formats: columns selected by model input names; for models trained without names, columns by position. Rows with values the original rejects are dropped. Timing uses these rows when given. Recommended: rows that represent the real input |
| `--feature-names NAMES` | expected input names and order: `a,b,c`, `@file` (one per line, JSON list, or `{"cols": [...]}`), `@file.json#key`. Must equal the names stored in the model; for unnamed models they are written to the header |
| `--rounds N` | use the first N rounds (XGBoost, LightGBM). Default: the rounds the original `predict` uses |
| `--missing V` | value treated as missing in addition to NaN (XGBoost `DMatrix(missing=V)`) |
| `--early-stop F M` | LightGBM prediction early stopping (`pred_early_stop_freq=F`, `pred_early_stop_margin=M`) |
| `--api f32\|f64` | input type of the C functions. Default: model input type |

Verification:

| Option | Meaning |
|---|---|
| `--rows N` | maximum real rows (default 20000; random sample by `--seed` when more, row order kept) |
| `--synth N` | synthetic boundary rows (default 20000) |
| `--seed N` | seed for sampling and synthetic rows (default 0) |
| `--ulp N` | output tolerance in ulp when the model has an output transform (default 2). The margin tolerance is always 0 |

Code layout ([DESIGN.md](DESIGN.md) §3) and compilers:

| Option | Meaning |
|---|---|
| `--layout auto\|cbt\|packed\|flat` | layout. `auto`: by data size, node kinds and tree count |
| `--chains N` | number of trees walked together (default 12) |
| `--cflags`, `--cc`, `--cxx` | compilers and flags for verification and timing (default `-O2`, `gcc`, `g++`). Compiler commands may hold arguments (`--cc "gcc -m32"`) |
| `--core N` | pin the self-test runs to CPU core N, for steadier times (`taskset`, Linux only) |
| `--work DIR` | header, test vector and executables of the run go to `DIR/STEM_build` and are kept. Default: a temporary directory, removed on success, kept on failure |

- The defaults favor back-to-back calls. For single calls with cold caches (long pauses between calls), try `--layout packed` on LightGBM and HistGradientBoosting models with 200 trees or more: cold calls up to 20% faster, back-to-back calls 5 to 15% slower.

### check

Recompiles a header written by `build` and its self-test on this machine (as C++ and C99) and runs the test vector next to it. The original library is not needed.

`--cc`, `--cxx`, `--cflags`, `--core`: as in build.

### info

Prints library, objective, trees, depth, inputs, outputs, transform, model ID, input names and category inputs.

### export

Writes a tree2c JSON file for building on a machine without the original library.

| Option | Meaning |
|---|---|
| `--data PATH` | real rows to include (as in build) |
| `--rows N` | maximum real rows (default 2000; sampled as in build) |
| `--synth N` | synthetic boundary rows (default 2000; f64-input models also get a float32-rounded copy) |
| `--seed N` | seed |
| `--rounds`, `--missing`, `--early-stop` | as in build |

## 2. Python API

```python
import tree2c

manifest = tree2c.build(src, out, name=None, data=None, feature_names=None, rounds=None, *,
                       missing=None, early_stop=None, api=None, layout="auto", chains=12, cflags="-O2",
                       cc="gcc", cxx="g++", core=None, n_real=20000, n_synth=20000, seed=0, ulp=2, work_dir=None)

ir = tree2c.export(src, path=None, data=None, *, n_real=2000, n_synth=2000, seed=0, **opts)

ok, results = tree2c.check(header, cflags="-O2", cc="gcc", cxx="g++", core=None)
```

- `src`: file path (XGBoost `.json`/`.ubj`, LightGBM `.txt`, tree2c JSON), XGBoost or LightGBM `Booster` or sklearn wrapper, or fitted scikit-learn estimator. XGBoost wrappers: their `missing` and `best_iteration` are used.
- `out`, `header`: header path (`DIR/STEM.h`).
- `data`: array, pandas DataFrame, or file path / glob. `feature_names`: list (or pandas Index) or the command line forms.
- Arguments map to the command line options: `n_real` = `--rows`, `n_synth` = `--synth`, `work_dir` = `--work`, `early_stop` = `(freq, margin)`.
- `export` `opts`: `rounds`, `missing`, `early_stop`.
- `build` returns the manifest `dict` (same content as `STEM_manifest.json`). `export` returns the IR `dict` and writes it to `path` when given.
- Errors: `tree2c.Unsupported` (model outside the scope, with the reason), `tree2c.IRError` (malformed IR), `tree2c.BuildError` (invalid argument, missing library or data, compilation or verification failure). `Unsupported` and `IRError` are `ValueError` subclasses.

## 3. Generated C API

`<name>` is the C name prefix (`--name`), `<NAME>` its upper case. `T` is the input type, `A` the accumulator type; both are stated in the header comment.

| Model | `T` (default) | `A` |
|---|---|---|
| XGBoost | `float` | `float` |
| LightGBM, scikit-learn HGB | `double` | `double` |
| other scikit-learn models | `float` | `double` |

`--api f32` / `--api f64` changes `T`. Models that compare in double give identical comparison results for float input.

Functions (`static inline`):

| Function | Returns |
|---|---|
| `A <name>_margin(const T *x)` | raw output of the original: XGBoost `predict(output_margin=True)`, LightGBM `predict(raw_score=True)`, scikit-learn GB/HGB `decision_function` / `_raw_predict`. Bit-identical |
| `A <name>_predict(const T *x)` | prediction of the original: XGBoost/LightGBM `predict()`, scikit-learn `predict_proba` (classifiers) or `predict` (regressors), IsolationForest `decision_function` |
| `void <name>_both(const T *x, A *margin, A *out)` | both in one call |

With several margins or outputs, the function writes to an array: `void <name>_margin(const T *x, A margin[<NAME>_NMARGIN])`, `void <name>_predict(const T *x, A out[<NAME>_NOUT])`.

Macros:

| Macro | Meaning |
|---|---|
| `<NAME>_NF` | number of inputs |
| `<NAME>_NMARGIN` | margin length |
| `<NAME>_NOUT` | output length |
| `<NAME>_NTREES` | number of trees |
| `<NAME>_MODEL_ID` | model ID string (§4) |
| `<NAME>_TREE2C_FORMAT` | header format version |

Input:
- Order: listed in the header comment (model input names). `--feature-names` checks the order at build time.
- Missing: `NAN`. XGBoost models trained with `missing=v`: both `v` and `NAN` are missing (`--missing v` for model files).
- ±inf: takes the same branches as in the original.
- Categorical inputs, passed as numbers:
  - XGBoost, LightGBM: integer category code from training. Models saved by XGBoost ≥ 3.1 from a DataFrame hold the category list: manifest `category_values` (not for non-ASCII strings saved by XGBoost < 3.4, which cuts them short).
  - scikit-learn: the category value used at training time; string categories: index in the category list (manifest `category_values`, sorted, `None` last). With float input, category values not exact in float32 (0.1, 16777217, ...) cannot be passed: use `--api f64`.
  - Values outside the list, fractional and negative values go the same way as in the original.

Compilation:
- C99 or later, or C++11 or later. Link with `-lm` (C on glibc) when the model has an output transform (sigmoid, softmax, exp, ...).
- The header holds static data: include it in one translation unit per program to avoid duplicate tables.
- Thread-safe: only constant static data and local variables, no allocation. Threads can call the functions at the same time.
- C11, C++11 or later: the arrays of the `cbt` layout are aligned to cache lines (a few percent faster). C99 works without it.
- `-ffast-math` and `-Ofast` stop compilation with `#error` (they change NaN handling and summation order). Define `TREE2C_ALLOW_FAST_MATH` to compile anyway; results are then not guaranteed to match.
- Compilers that do not evaluate float and double in their own precision (x87; `FLT_EVAL_METHOD` other than 0 and 16) stop with `#error`. On 32-bit x86 use `-msse2 -mfpmath=sse`.
- FMA contraction (`-ffp-contract=fast`, the GCC default without an ISO `-std=`) does not change results.
- On 32-bit ARM with clang, the header functions are compiled without NEON (NEON flushes float denormals to zero).

## 4. Output files

| File | Content |
|---|---|
| `STEM.h` | the model |
| `STEM_selftest.c` | standalone self-test (compiles as C and C++): checks the test vector and times the functions; last line `PASS` or `FAIL` |
| `STEM_testvec.bin` | test rows with the expected margin and output of the original |
| `STEM_manifest.json` | model ID, source, library version, build options (`options`), input names, layout and chains, compiler flags, verification results and times, creation time |

`STEM`: file name of the header without `.h`.

Model ID:
- Source is a file: first 16 hex digits of the file's SHA-256 (compare with `sha256sum model.json`).
- Source is an object: first 16 hex digits of the SHA-256 of the canonical IR (read without options).
- `--rounds`, `--missing`, `--early-stop` are not part of the ID; they are written to the header comment and to manifest `options`.

## 5. Verification

- Expected values: computed by the original library on the build machine, or the `check` values of a tree2c JSON file (real rows given with `--data` then use the IR reference interpreter `tree2c.ir.predict`).
  - ARM64, models that add a product (XGBoost DART, LightGBM linear leaves, GradientBoosting): from `tree2c.ir.predict` when the library uses FMA; the library must agree within the rounding error bound ([COMPATIBILITY.md](COMPATIBILITY.md) §2).
- Test rows: real rows (`--data`) plus synthetic boundary rows (tree2c JSON: its `check` rows).
  - Synthetic rows per column: thresholds and their neighbors (45%), NaN (10%), ±inf (5%), random values inside and outside the range. Categorical columns: values from the sets, unseen integers, non-integers.
  - Rows with values the original rejects are dropped. Fewer than 1000 compared rows prints a warning; zero rows fails.
- Pass criteria: margin bit-identical; output within `--ulp`.
- Steps:
  1. The header is compiled as C++, run on all rows and compared (including `<name>_both` against `<name>_margin` and `<name>_predict`).
  2. The same as C99. Compiler warnings are recorded. Any difference: build fails, work directory kept.
- The self-test also prints times of `<name>_margin` on the real rows (without `--data`: all test rows):
  - `hot`: back-to-back calls over up to 2000 rows, mean per row, best of 5 passes.
  - `l2`: one call after reading 1 MB (L2 cache flushed); mean of up to 3000 calls without the top and bottom 10%.
- Writing: all files are written under temporary names and renamed into place after every check passes.
