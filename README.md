# tree2c

Converts trained tree ensembles (XGBoost, LightGBM, scikit-learn) into one C header for low-latency, single-row prediction in C and C++ programs.

- **Bit-identical to the original library**, across CPUs, operating systems and compilers:
  - x86_64, i386, ARM64 and ARMv7; Linux and macOS; gcc and clang; C99 and C++11 or later.
  - `build` compares the header with the original library before writing any file. A generated self-test repeats the check on the target machine.
  - Exceptions, limited to rounding error: output transforms such as sigmoid, and three model kinds on ARM64 ([details](https://github.com/sukwoo1414/tree2c/blob/main/docs/COMPATIBILITY.md#2-results-compared-with-the-original)).
- **Up to 13× lower latency and up to 6.5× smaller object files than tl2cgen** ([comparison with 7 tools](#comparison-with-other-open-source-tools)).
- **One self-contained header**: standard C headers only, no allocation, no global state, thread-safe.

## Install

```bash
pip install tree2c                              # numpy only
pip install "tree2c[xgboost,lightgbm,data]"     # with optional extras
```

- A C and a C++ compiler on the build machine (default `gcc` and `g++`; clang works).
- Building from an XGBoost or LightGBM model file needs that library: the expected values come from it. Without it, build from a tree2c JSON file made by `export` on a machine that has the library.
- Extras: `xgboost`, `lightgbm`, `sklearn` (scikit-learn), `data` (pandas and pyarrow, for `.parquet`, `.csv`, `.feather` data files), `test` (pyflakes).
- From source: `git clone https://github.com/sukwoo1414/tree2c`, then `pip install .` or run `python -m tree2c ...` from the repository root.

## Supported versions

| Component | Supported | Tested |
|---|---|---|
| CPython | 3.10 to 3.14 | 3.10.22, 3.11.18, 3.12.16, 3.13.18, 3.14.4 |
| numpy | 1.26, 2.x | 1.26.4, 2.0.2, 2.4.6, 2.5.5 |
| XGBoost | 1.7.6 to 3.5.0 | 1.7.6, 2.0.3, 2.1.4, 3.0.5, 3.1.3, 3.2.0, 3.3.0, 3.4.0, 3.4.1, 3.5.0 (CUDA and CPU-only builds) |
| LightGBM | 2.3.1 to 4.7.0 | 2.3.1, 3.3.5, 4.0.0, 4.3.0, 4.6.0, 4.7.0 |
| scikit-learn | 1.8 to 1.11 | 1.8.0, 1.9.1, 1.10.0, 1.11 development build |
| C compiler for the header | C99 or later, C++11 or later | gcc 15.2, clang 22.1; strict compile with C99, C11, C17, C23, C++11, C++14, C++17, C++20, C++23 |
| Target CPU | IEEE 754 float and double | x86_64, aarch64, armv7, i386 (SSE2) |

- XGBoost and LightGBM model files: the version that saved the file sets the format and rules; the installed library computes the expected values at build time.
- scikit-learn 1.8 and later need Python ≥ 3.11.
- Versions outside the table are not rejected. build verifies every result against the original library and fails on any difference.

Models: XGBoost gbtree and DART; LightGBM gbdt, DART, GOSS and rf; scikit-learn GradientBoosting, HistGradientBoosting, decision trees, random forests, extra trees, Bagging and AdaBoost of decision trees, IsolationForest. Details: [docs/COMPATIBILITY.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/COMPATIBILITY.md).

## Quick start

### XGBoost

```python
import xgboost as xgb
bst = xgb.train(params, dtrain, num_boost_round=200)
bst.save_model("model.json")              # .json or .ubj
```

```bash
python -m tree2c build model.json out/gbm_model.h --name gbm --data rows.parquet
# last line PASS -> out/gbm_model.h, gbm_model_selftest.c, gbm_model_testvec.bin, gbm_model_manifest.json
```

### LightGBM

```python
booster.save_model("model.txt")
```

```bash
python -m tree2c build model.txt out/gbm_model.h --name gbm --data rows.npy
```

### scikit-learn

scikit-learn models have no portable file format. Pass the fitted estimator to the Python API:

```python
import tree2c
tree2c.build(est, "out/gbm_model.h", "gbm", data=X_valid)       # convert and verify in one call

tree2c.export(est, "model.tree2c.json", X_valid)                # or: write a tree2c JSON file with expected values
```

```bash
python -m tree2c build model.tree2c.json out/gbm_model.h --name gbm  # build from it on any machine, no scikit-learn needed
```

### Use the header

```c
#include "gbm_model.h"

float x[GBM_NF] = {...};          /* input order: see the comment at the top of the header; missing = NAN */
float p = gbm_predict(x);         /* model with one output; gbm_margin(x): raw output */
```

```bash
cc -O2 app.c -lm
```

Functions, macros, input rules and compiler flags: [docs/USAGE.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/USAGE.md) §3.

### Check on the target machine

Copy `gbm_model.h`, `gbm_model_selftest.c`, `gbm_model_testvec.bin` to the target machine, then either:

```bash
python -m tree2c check out/gbm_model.h             # needs tree2c, a C and a C++ compiler; not the original library
```

or without Python:

```bash
cc -O2 -o gbm_model_selftest gbm_model_selftest.c -lm
./gbm_model_selftest gbm_model_testvec.bin         # last line PASS (exit 0) or FAIL (exit 1)
```

## Command line

| Command | Action |
|---|---|
| `python -m tree2c build MODEL OUT.h` | converts the model, verifies the header against the original library, writes the header, self-test, test vector and manifest |
| `python -m tree2c check OUT.h` | recompiles the header and self-test on this machine and runs the test vector |
| `python -m tree2c info MODEL` | prints a model summary: library, objective, trees, depth, inputs, outputs, model ID |
| `python -m tree2c export MODEL OUT.json` | writes a tree2c JSON file (model and expected values) for building on a machine without the original library |

Common build options:

| Option | Meaning |
|---|---|
| `--name NAME` | C name prefix: `NAME_predict`, `NAME_NF`, ... (default: file name of OUT.h without `.h`) |
| `--data PATH` | real input rows (`.npy`, `.parquet`, `.csv`, `.feather`) for verification and timing |
| `--feature-names NAMES` | expected input names and order, checked against the model |

- Other options can stay at their defaults.
- Give `--data` rows that represent the real input. Without them, verification and timing run on synthetic boundary rows.

All options and the Python API: [docs/USAGE.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/USAGE.md).

## Comparison with other open-source tools

7 synthetic XGBoost, LightGBM and scikit-learn models with 100 to 500 trees, single-row calls on one core (AMD Ryzen 5 PRO 4650G, gcc 15.2 `-O2`).

Summary. Latency and size: range of tool ÷ tree2c over the models the tool supports; above 1, tree2c is faster or smaller.

| Tool | Form | Bit-identical to the original | Back-to-back latency | Latency after cache flush | Size |
|---|---|---:|---:|---:|---:|
| tree2c | C header | 7 of 7 models | 1 | 1 | 1 |
| [lignum](https://github.com/misterekkk/lignum) | library, loads the model | 5 of 5 models | 2.5 to 3.4× | 1.7 to 2.2× | 9.4 to 20.8× |
| [TreeWalker](https://github.com/Shopify/treewalker) | library, loads the model | 0 of 6 models | 1.6 to 4.7× | 1.4 to 2.3× | 5.5 to 17.5× |
| [lleaves](https://github.com/siboehm/lleaves) | compiled model (LLVM) | 2 of 2 models | 0.99 to 2.5× | 1.4 to 2.4× | 2.1 to 2.4× |
| [lgbmjit](https://github.com/markkvdb/lgbmjit) | library, compiles the model at load time | 2 of 2 models | 1.3 to 2.7× | 1.6 to 2.4× | 13.9 to 27.9× |
| [quickforest](https://github.com/PabloMedinaBetancor/quickforest) | compiled model | 3 of 6 models | 2.1 to 6.8× | 2.6 to 4.7× | 1.1 to 4.4× |
| [FastForest](https://github.com/guitargeek/XGBoost-FastForest) | library, loads the model | 0 of 3 models | 7.3 to 9.5× | 1.8 to 2.1× | 1.8 to 2.1× |
| [tl2cgen](https://github.com/dmlc/tl2cgen) | generated C, one `if`/`else` per node | 2 of 7 models | 2.0 to 13.9× | 2.0 to 5.9× | 1.5 to 6.5× |

Back-to-back latency (µs). Bold: fastest; –: model not supported.

| Tool | xgb_reg | xgb_bin | xgb_multi | lgb_bin | lgb_cat | skl_rf | skl_hgb |
|---|---:|---:|---:|---:|---:|---:|---:|
| tree2c | **1.63** | **1.69** | **1.94** | **4.35** | 2.01 | **1.40** | **1.59** |
| lignum | 5.56 | 5.83 | 5.54 | 10.96 | 5.34 | – | – |
| TreeWalker | 7.68 | 6.01 | – | 8.46 | 3.26 | 6.50 | 3.13 |
| lleaves | – | – | – | 10.79 | **1.99** | – | – |
| lgbmjit | – | – | – | 11.56 | 2.67 | – | – |
| quickforest | 10.73 | 8.99 | 11.80 | 13.62 | 4.11 | 9.48 | – |
| FastForest | 15.58 | 12.35 | 15.59 | – | – | – | – |
| tl2cgen | 16.84 | 15.81 | 18.52 | 23.52 | 4.07 | 19.48 | 3.87 |

Latency after cache flush (µs):

| Tool | xgb_reg | xgb_bin | xgb_multi | lgb_bin | lgb_cat | skl_rf | skl_hgb |
|---|---:|---:|---:|---:|---:|---:|---:|
| tree2c | **25.8** | **28.1** | **27.2** | **42.0** | **20.1** | **21.0** | **20.7** |
| lignum | 56.7 | 51.5 | 53.9 | 72.9 | 36.8 | – | – |
| TreeWalker | 58.3 | 51.1 | – | 64.3 | 29.1 | 46.2 | 28.1 |
| lleaves | – | – | – | 101.7 | 29.1 | – | – |
| lgbmjit | – | – | – | 101.5 | 33.2 | – | – |
| quickforest | 122.1 | 91.1 | 117.8 | 133.1 | 52.6 | 80.5 | – |
| FastForest | 54.5 | 53.4 | 48.3 | – | – | – | – |
| tl2cgen | 152.8 | 137.6 | 159.0 | 164.6 | 46.7 | 90.5 | 42.3 |

- Bit-identical: no difference in any of 2000 rows; last-digit differences count.
- Size: machine code and data of the object files, or library and model file.
- tree2c stores tree nodes as data, read by the same code for any number of trees: 2 to 4 KB of machine code for 10 to 3,000 trees. tl2cgen: 28 KB to 9.6 MB.
- Compile time of the generated C: tree2c 0.1 to 1.6 s, tl2cgen 7 to 200 s.
- Models, sizes, rows differing, versions and settings: [docs/BENCHMARK.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/BENCHMARK.md).

## Documentation

| File | Content |
|---|---|
| [docs/USAGE.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/USAGE.md) | command line options, Python API, generated C API, output files, verification |
| [docs/COMPATIBILITY.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/COMPATIBILITY.md) | supported models and files, results compared with the original |
| [docs/DESIGN.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/DESIGN.md) | structure and implementation: pipeline, generated code, layouts, tests |
| [docs/IR.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/IR.md) | IR (intermediate representation) definition, conversion rules per library |
| [docs/BENCHMARK.md](https://github.com/sukwoo1414/tree2c/blob/main/docs/BENCHMARK.md) | comparison with other tools (absolute numbers, models, setup), default options against the fastest header, layout choice |
| [CHANGELOG.md](https://github.com/sukwoo1414/tree2c/blob/main/CHANGELOG.md) | release notes |

## License

MIT. See [LICENSE](https://github.com/sukwoo1414/tree2c/blob/main/LICENSE). Generated headers, self-tests and test vectors are output of the program and are not covered by the license of tree2c.
