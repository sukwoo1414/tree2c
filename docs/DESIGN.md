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
| `tree2c/engine.py` | IR → C header: input conversion, sum, output transform, API functions |
| `tree2c/layouts.py` | tree layouts, one class each (`Cbt`, `Packed`, `Flat`): arrays, slot reading, tree walk, `auto` rule |
| `tree2c/ctext.py` | C literals and array declarations |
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

- `packed` replaces the slot values by their ranks (§3).
- Every numeric comparison is written as "right if x ≥ b". b is computed from the original operator, threshold and comparison type and gives the same result as the original comparison for every finite x.
- Categorical nodes: slot value NaN → missing direction; otherwise integer category by the model's rule, then a set test. `flat`: sets are bitsets; sparse sets are sorted lists (binary search). `packed`: one table lookup per categorical slot and call.
- The amount of code depends on the layout, the chain count and (`cbt`) the depth, not on the tree count. More trees make the arrays larger.
- Sub-models (scikit-learn GB init with a model) get their own arrays and code, with the same chain count as the outer model.

## 3. Layouts

One class per layout in `layouts.py`, with the interface of the base class `Layout`. The engine calls a layout only through this interface, and layouts do not refer to each other. Adding a layout: a subclass of `Layout` and an entry in `LAYOUTS`.

`cbt` (complete binary tree):
- Each tree padded to a complete binary tree of depth D. Padding nodes have threshold +inf on a constant-zero slot and always go left.
- Branch-free walk: `j = 2j + 1 + (x >= threshold)`, D steps from j = 0. The step is a macro with one form for clang and one for other compilers (same value): each compiler gets the form it compiles to fewer instructions.
- Per tree one block: boundaries `2^D − 1`, slots `2^D − 1`, leaves `2^D` (× outputs).
- Usable when: the model has trees, no categorical nodes, no linear leaves, no mix of scalar and vector leaves, depth ≤ 12.

`packed` (32-bit nodes): numeric comparisons on ranks instead of values.
- Threshold tables: the different boundaries of a slot in ascending order, up to 255 per table. A slot with more boundaries gets several tables.
- Once per call, each table gives the rank of the slot value: the number of boundaries ≤ x (0 to 255, one byte). `x >= b[q]` ⇔ `rank > q`. Missing values: rank 0 in the left copy, all boundaries in the right copy.
- Table search: the ends of the blocks of 16 (at most 15, padded to a multiple of 4), then the 16 values of one block; no data-dependent branch. The fixed counts let `gcc -O2` use SIMD. Padding is +inf; the count is limited to the table length.
- Categorical slots: a table with one row per category (plus one for other values and one for missing) and one byte per category set (1 = right). A call copies one row next to the ranks; such a node has q = 0.
- Node word: distance to the left child, rank index, q (8 bits). Siblings adjacent, trees breadth-first. Step: `i += distance + (rank[index] > q)`.
- Leaf: distance 0 and q = 255, so a tree at a leaf stays there. Leaves are numbered in node order over all trees. The index field holds the low 8 bits of the leaf number; a table with the number of leaves before each block of 256 nodes gives the rest.
- Cache lines: a tree starts on a multiple of 16 nodes (64 bytes) when the padding is at most 1/8 of the tree. The node array is aligned to 64 bytes with `alignas` (C++11) or `_Alignas` (C11); in C99 the compiler default applies.
- G trees walked together: two steps, then two steps per exit test until all trees are at a leaf; leaf values added in tree order afterwards.
- Usable when: the model has splits, no mix of scalar and vector leaves, category tables of at most 4 MB, and every tree fits the distance field (24 bits shared with the rank index).

`flat` (compact): accepts every IR.
- Per tree a node array, siblings adjacent (left = child index, right = child index + 1). No padding.
- Scalar leaves of the comparison type are stored in the threshold array at the leaf position; other leaves in a separate array.
- Child indices are int16 when all fit, else int32.
- G trees walked together until all reach a leaf; leaf values added in tree order afterwards.

Layout choice (`--layout auto`, also for sub-models), first match:
1. `cbt` when usable and its data is at most 4 × the `flat` data of the same model. The ratio measures padding: low for full trees, high for unbalanced trees.
2. `packed` when usable, the model has at least 1.5 trees per threshold table, and its data is at most 4 × the `flat` data. The tables are searched once per call, whatever the number of trees.
3. `flat`.

Measurements: [BENCHMARK.md](BENCHMARK.md) §3.

Chains (all layouts): G trees are walked together as G independent dependency chains, so the CPU overlaps their loads and comparisons. The trees are processed in blocks of G; a last block with fewer trees gets its own code.

## 4. Candidate selection

- Candidates: the layout of §3 with 10, 12 and 20 chains (at most the tree count).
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
