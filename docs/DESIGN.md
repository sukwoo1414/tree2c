# tree2c design

Structure and implementation. Usage: [USAGE.md](USAGE.md). IR definition: [IR.md](IR.md).

## 1. Pipeline

original model → front end → IR → engine → candidate headers → build (verification, timing) → output files

| Module | Role |
|---|---|
| `tree2c/from_xgboost.py`, `tree2c/ubjson.py` | XGBoost JSON/UBJSON, Booster, wrappers → IR; XGBoost expected values |
| `tree2c/from_lightgbm.py` | LightGBM text model, Booster, wrappers → IR; LightGBM expected values |
| `tree2c/from_sklearn.py` | scikit-learn estimators → IR; scikit-learn expected values |
| `tree2c/ir.py` | IR read/write (tree2c JSON), validation, reference interpreter (`predict`), synthetic boundary rows (`test_rows`) |
| `tree2c/engine.py` | IR → C header (`cbt`, `flat` layouts) |
| `tree2c/build.py` | build, check, export: model loading, test rows, expected values, candidate selection, output files |
| `tree2c/selftest.py` | self-test: C source, test vector, compile and run |
| `tree2c/__main__.py` | command line |
| `tree2c/tests/` | tests (§5) |

- Front ends read model files without the original library. The library is used only for expected values.
- The IR holds every rule the generated code follows: comparison operators, missing directions, category rules, sums, output transforms ([IR.md](IR.md)).
- The engine implements the IR computation (IR.md §2) and nothing else. `ir.predict` is the reference for the same computation in Python.

## 2. Generated code

One header per model. Each function call runs three steps.

1. Input → slots:
   - A slot holds the value of one input ([IR.md](IR.md) §2). XGBoost and scikit-learn: one slot per input; LightGBM: one per input used by a split, two if its nodes differ in the treatment of 0.
   - Two copies per slot: for NaN the left copy is −inf, the right copy +inf. Each node reads the copy of its missing direction, so nodes have no NaN test.
   - Missing values other than NaN (`nan_if` range), scikit-learn category encoding (value → code) and input clamping are applied here, once per call.
2. Trees: one fixed loop over constant arrays per layout (§3). Tree nodes are array data.
3. Sum of leaf values in tree order, then the output transform.

- Every numeric comparison is written as "right if x ≥ b". b is computed from the original operator, threshold and comparison type and gives the same result as the original comparison for every finite x.
- Categorical nodes: slot value NaN → missing direction; otherwise integer category by the model's rule, then a set test. Sets are bitsets; sparse sets are sorted lists (binary search).
- The amount of code depends on the layout and the chain count, not on the tree count. More trees make the arrays larger.
- Sub-models (scikit-learn GB init with a model) get their own arrays and code, with the same chain count as the outer model.

## 3. Layouts

`cbt` (complete binary tree):
- Each tree padded to a complete binary tree of depth D. Padding nodes have threshold +inf on a constant-zero slot and always go left.
- Branch-free walk: `j = 2j + 1 + (x >= threshold)`, D steps.
- Per tree one block: boundaries `2^D − 1`, slots `2^D − 1`, leaves `2^D` (× outputs).
- Usable when: the model has trees, no categorical nodes, no linear leaves, no mix of scalar and vector leaves, depth ≤ 12.

`flat` (compact): accepts every IR.
- Per tree a node array, siblings adjacent (left = child index, right = child index + 1). No padding.
- Scalar leaves of the comparison type are stored in the threshold array at the leaf position; other leaves in a separate array.
- Child indices are int16 when all fit, else int32.
- G trees walked together until all reach a leaf; leaf values added in tree order afterwards.

Layout choice (`--layout auto`, also for sub-models): `cbt` when usable and its data is at most 4 × the `flat` data of the same model, else `flat`.
- The ratio measures padding: low for full trees, high for unbalanced trees. Measurements: [BENCHMARK.md](BENCHMARK.md) §3.

Chains (both layouts): G trees are walked together as G independent dependency chains, so the CPU overlaps their loads and comparisons. The trees are processed in blocks of G; a last block with fewer trees gets its own code.

## 4. Candidate selection

- Candidates: the layout of §3 with 6, 10 and 16 chains (at most the tree count).
- Each candidate header is compiled with the build compiler and flags (default `g++ -O2`), verified ([USAGE.md](USAGE.md) §5) and timed.
- Timing in the self-test program, on the timing rows (real rows given with `--data`; otherwise all test rows):
  - `hot`: back-to-back calls over up to 2000 timing rows (evenly spaced), mean per row, best of 5 passes.
  - `l2`: one call after reading 1 MB (L2 cache flushed); mean of up to 3000 calls without the top and bottom 10%.
- With several candidates, each runs 3 times in rotation; the minimum per metric is kept.
- Choice: among candidates within 3% (at least 1 ns) of the best `l2`, the fastest in `hot`; ties: fewer chains.
- Synthetic test rows hold split boundary values, NaN and ±inf. Their paths through the trees differ from real input, so the choice can differ from the best on real input. Real rows given with `--data` avoid this.
- Timing is on the build machine. For another target machine, build there, or set `--layout` and `--chains`.

## 5. Tests

Run from the repository root. Each suite prints one line per check (`ok`, `FAIL`, or `skip` when an optional library or compiler is missing) and ends with a line containing `ALL PASS` or `FAIL`.

| Command | Checks |
|---|---|
| `python -m tree2c.tests.test_ir` | IR reading, writing, validation, reference interpreter |
| `python -m tree2c.tests.test_engine` | generated C = reference interpreter on fixed and random IRs (`--fuzz N --seed S`) |
| `python -m tree2c.tests.test_xgboost` | XGBoost front end: C = XGBoost |
| `python -m tree2c.tests.test_lightgbm` | LightGBM front end: C = LightGBM |
| `python -m tree2c.tests.test_sklearn` | scikit-learn front end: C = scikit-learn |
| `python -m tree2c.tests.test_build` | build end to end: every source kind, command line, rejections, `check` |
| `python -m tree2c.tests.test_project` | scope lists against library contents, size and speed against tl2cgen, strict compilation C99 to C23 and C++11 to C++23, external symbols, docstrings, module structure |

Another version of a library, installed with `pip install --target DIR`: `PYTHONPATH=DIR python -m ...`.

Environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `TREE2C_TEST_CC`, `TREE2C_TEST_CXX`, `TREE2C_TEST_CFLAGS` | test_engine, test_xgboost, test_lightgbm, test_sklearn | compilers and flags (default `gcc`, `g++`, `-O2 -march=native -ffp-contract=fast`) |
| `TREE2C_TEST_RUN` | test_engine, test_xgboost, test_lightgbm, test_sklearn | runner prefix for cross-compiled binaries (e.g. `qemu-aarch64`) |
| `TREE2C_TEST_LIBM_ULP` | test_engine | output tolerance when the target libm differs from the host |
| `TREE2C_TEST_COMPILERS` | test_project | compiler pairs `"gcc,g++;clang,clang++"` |
| `TREE2C_TEST_ARM32_CC` | test_project | 32-bit ARM clang command for the NEON check |

CI (`.github/workflows/ci.yml`):
- Linux x86_64, Linux ARM64, macOS; Python 3.11 to 3.14; all suites.
- Skipped when only `.md` files or `LICENSE` change.
- tl2cgen comparison in test_project: Linux x86_64, Python 3.12. The 32-bit ARM NEON check needs zig (local only).
- x86_64 jobs set `NPY_DISABLE_CPU_FEATURES` so numpy uses libm for f64 `exp`, `log`, `power` on AVX512 runners ([COMPATIBILITY.md](COMPATIBILITY.md) §2).
- Linux x86_64 with clang and `-march=x86-64-v3` (FMA contraction): test_engine, test_sklearn.
- 32-bit x86 (`-m32 -msse2 -mfpmath=sse`): test_engine.
