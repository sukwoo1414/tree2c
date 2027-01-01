# tree2c design

Structure and implementation. Usage: [USAGE.md](USAGE.md). IR definition: [IR.md](IR.md).

## 1. Pipeline

original model → front end → IR → engine → header → build (verification) → output files

| Module | Role |
|---|---|
| `tree2c/from_xgboost.py`, `tree2c/ubjson.py` | XGBoost JSON/UBJSON, Booster, wrappers → IR; XGBoost expected values |
| `tree2c/from_lightgbm.py` | LightGBM text model, Booster, wrappers → IR; LightGBM expected values |
| `tree2c/from_sklearn.py` | scikit-learn estimators → IR; scikit-learn expected values |
| `tree2c/ir.py` | IR read/write (tree2c JSON), validation, reference interpreter (`predict`), synthetic boundary rows (`test_rows`) |
| `tree2c/engine.py` | IR → C header: input conversion, sum, output transform, API functions |
| `tree2c/layouts.py` | tree layouts, one class each (`Cbt`, `Packed`, `Flat`): arrays, slot reading, tree walk, `auto` rule |
| `tree2c/ctext.py` | C literals and array declarations |
| `tree2c/build.py` | build, check, export: model loading, test rows, expected values, verification, output files |
| `tree2c/selftest.py` | self-test: C source, test vector, compile and run |
| `tree2c/__main__.py` | command line |
| `tree2c/tests/` | tests (§4) |

- Front ends read model files without the original library. The library is used only for expected values.
- The IR holds every rule the generated code follows: comparison operators, missing directions, category rules, sums, output transforms ([IR.md](IR.md)).
- The engine implements the IR computation (IR.md §2) and nothing else. `ir.predict` is the reference for the same computation in Python.

## 2. Generated code

One header per model. Each function call runs three steps.

1. Input → slots:
   - A slot holds the value of one input ([IR.md](IR.md) §2). XGBoost and scikit-learn: one slot per input; LightGBM: one per input used by a split, two if its nodes differ in the treatment of 0.
   - Each slot value is replaced by an integer that keeps the order: its key (`cbt`, `flat`) or its ranks (`packed`).
   - Two copies per slot: for NaN the left copy is below, the right copy above every boundary. Each node reads the copy of its missing direction, so nodes have no NaN test.
   - Missing values other than NaN (`nan_if` range), scikit-learn category encoding (value → code) and the zero band (small values → 0) are applied here, once per call.
2. Trees: one fixed loop over constant arrays per layout (§3). Tree nodes are array data.
3. Sum of leaf values in tree order, then the output transform.

- Numeric comparisons keep the operator of the original: `x < t` goes right if `x ≥ t`, `x ≤ t` goes right if `x > t`. A threshold that the comparison type cannot hold is rounded to the neighbor that gives the same result for every x (up for `<`, down for `≤`). The comparison type is the input type of the model, or float when the function takes float.
- Key of a float value: its bits as an unsigned integer of the same size, all inverted if negative, otherwise only the sign bit. `a < b` ⇔ `key(a) < key(b)`; −0 and +0 have the same key. The arrays hold TH = the largest key that goes left: `key(t) − 1` for `<`, `key(t)` for `≤`.
- Integer comparison instead of float comparison: shorter latency, and compilers add the result as a carry. Key 0 (missing, left copy) is above no boundary.
- Categorical nodes: slot value NaN → missing direction; otherwise integer category by the model's rule, then a set test. `flat`: sets are bitsets; sparse sets are sorted lists (binary search). `packed`: one table lookup per categorical slot and call.
- The amount of code depends on the layout, the chain count and (`cbt`) the depth, not on the tree count. More trees make the arrays larger.
- Sub-models (scikit-learn GB init with a model) get their own arrays and code. The chain count applies to both (at most the number of trees of each).

## 3. Layouts

One class per layout in `layouts.py`, with the interface of the base class `Layout`. The engine calls a layout only through this interface, and layouts do not refer to each other. Adding a layout: a subclass of `Layout` and an entry in `LAYOUTS`.

`cbt` (complete binary tree):
- Each tree padded to a complete binary tree of depth D. Padding nodes read a slot copy with key 0 and always go left.
- Nodes numbered from 1, children of j: 2j and 2j + 1. Branch-free walk: D steps `j = 2j + (TH < key)` from j = 1. The step is a macro with one form for clang and one for other compilers (same value): each compiler gets the form it compiles to fewer instructions.
- Per tree one block: boundaries `2^D` (the first one unused), leaves `2^D` (× outputs), slots `2^D`. The array of blocks is aligned to 64 bytes with `alignas` (C++11) or `_Alignas` (C11), in C99 as the compiler does by default.
- Prefetch (`__builtin_prefetch` of gcc and clang, nothing for other compilers): the 2^k descendants k levels below node j are next to each other, for the k of 64 bytes the tree will read one of them (from depth 6 on they are exactly one cache line). So each step from the second level on fetches the boundaries k levels ahead and, k levels above the leaves, the leaf line. Shallow trees (depth ≤ k) get no prefetch, vector leaves neither.
- Blocks of 4 KB or more are one cache line (64 bytes) longer. Without it, block sizes at high depth are close to multiples of 4096, and the same node of every tree falls into one L1 cache set.
- Usable when: the model has trees, no categorical nodes, no linear leaves, no mix of scalar and vector leaves, depth ≤ 12.

`packed` (32-bit nodes): numeric comparisons on ranks instead of values.
- Threshold tables: the different boundaries of a slot in ascending order, up to 255 per table. A slot with more boundaries gets several tables.
- Once per call, each table gives the rank of the slot value: the number of boundaries that send x right (0 to 255, one byte). x goes right at boundary q ⇔ `rank > q`. Missing values: rank 0 in the left copy, 255 in the right copy.
- Table search: the ends of the blocks of 16 (at most 15, padded to a multiple of 4), then the 16 values of one block; no data-dependent branch. Each part is a loop of its own over all tables: the searches of several tables overlap in the CPU. The fixed counts let `gcc -O2` use SIMD. Padding is +inf. With `≥` (original operator `<`) a value of +inf also counts padding, so the count is limited to the table length.
- Categorical slots: a table with one row per category (plus one for other values and one for missing) and one byte per category set (1 = right). A call copies one row next to the ranks; such a node has q = 0.
- Node word: distance to the left child, rank index, q (8 bits). Step: `i += distance + (rank[index] > q)`.
- Leaf: distance 0 and q = 255, so a tree at a leaf stays there. Leaves are numbered in node order over all trees. The index field holds the low 8 bits of the leaf number; a table with the number of leaves before each block of 256 nodes gives the rest.
- G trees walked together: two steps, then two steps per exit test until all trees are at a leaf; leaf values added in tree order afterwards.
- Usable when: the model has splits, no mix of scalar and vector leaves, category tables of at most 4 MB, at most 65,536 ranks, and every tree fits the distance field (24 bits shared with the rank index).

`flat` (compact): accepts every IR.
- Two arrays: boundaries TH, and node words N with the distance to the left child and the slot index (the smallest of 8, 16, 32 and 64 bits that holds both). Step: `i += distance + (TH[i] < key)`.
- Leaf: distance 0 and the slot copy with key 0, so a tree at a leaf stays there. TH holds the bits of the leaf value if it is scalar and of the comparison type, otherwise its position in a separate leaf array.
- G trees walked together: two steps, then one step per exit test until all trees are at a leaf; leaf values added in tree order afterwards.
- gcc compile time grows with the square of the number of different 64-bit boundaries with equal low 32 bits (double inputs with integer values): 20,000 take 0.2 s, 80,000 take 3 s. This also applies to `cbt`.

Node order of `packed` and `flat`:
- Siblings are adjacent, the right one after the left one.
- Each cache line (counted from the start of the array) is filled with pairs from one subtree, children with more leaves first. The next line continues below its node with most leaves. A path through the tree crosses fewer lines than in breadth-first order, and they are often neighbors.
- The trees follow each other without gaps.

Layout choice (`--layout auto`, also for sub-models): of `cbt` and `packed`, those that are usable and meet their condition; if both do, the one with less data; if none does, `flat`.
- `cbt`: its data is at most 2 × the `flat` data of the same model. The ratio measures padding: low for full trees, high for unbalanced trees.
- `packed`, one of:
  - The model has categorical nodes and the `packed` data is at most 4 × the `flat` data: one table lookup per slot replaces the set tests at the nodes.
  - The `flat` data is above 512 KB (typical L2 cache) and the model has at least 1.5 trees per threshold table: smaller nodes cause fewer cache misses. The tables are searched once per call, whatever the number of trees.

Measurements: [BENCHMARK.md](BENCHMARK.md) §3.

Chains (all layouts): G trees are walked together as G independent dependency chains, so the CPU overlaps their loads and comparisons. The trees are processed in blocks of G; a last block with fewer trees gets its own code. G = 12 by default (`--chains`): more chains need more registers than x86-64 has, fewer leave the CPU idle.

## 4. Tests

Run from the repository root. Each suite prints one line per check (`ok`, `FAIL`, or `skip` when an optional library or compiler is missing; test_engine: failures and totals) and ends with a line containing `ALL PASS` or `FAIL`.

| Command | Checks |
|---|---|
| `python -m tree2c.tests.test_ir` | IR reading, writing, validation, reference interpreter |
| `python -m tree2c.tests.test_engine` | generated C = reference interpreter on fixed and random IRs (`--fuzz N --seed S`); no data-dependent branches in the tree loops (assembly) |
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
