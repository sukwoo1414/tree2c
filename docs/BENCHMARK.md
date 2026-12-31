# tree2c benchmarks

Ratios and the size-by-tree-count table: [README](../README.md#comparison-with-tl2cgen).

## 1. Comparison with tl2cgen

- Same models, same compiler and flags (`gcc -std=c11 -O2`), single-row calls. 7 synthetic models, 2000 test rows each.
- tree2c: one fixed loop over constant arrays; tree nodes are array data ([DESIGN.md](DESIGN.md) §2).
- tl2cgen: one `if`/`else` per tree node.
- Object size in the README: machine code and data together.
- Source size: size of the generated source files.

Models:

| Name | Model |
|---|---|
| xgb_reg | XGBoost `reg:squarederror`, 500 trees, depth 6, 50 inputs |
| xgb_bin | XGBoost `binary:logistic`, 300 trees, depth 8, 50 inputs |
| xgb_multi | XGBoost `multi:softprob`, 5 classes × 100 rounds, depth 6, 30 inputs |
| lgb_bin | LightGBM `binary`, 500 trees, 63 leaves, 50 inputs |
| lgb_cat | LightGBM `regression`, 300 trees, 31 leaves, 30 inputs (2 categorical) |
| skl_rf | scikit-learn `RandomForestRegressor`, 100 trees, depth 12, 20 inputs |
| skl_hgb | scikit-learn `HistGradientBoostingRegressor`, 300 trees, 31 leaves, 30 inputs |

Results:

| Model | Tool | Machine code (`.text`) | Data (`.rodata`, `.data`, `.bss`) | Source size | Compile | Back-to-back | After flush | Rows differing from original |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| xgb_reg | tree2c | 5.0 KB | 279 KB | 914 KB | 0.39 s | 2.09 µs | 28.0 µs | 0 / 2000 |
| xgb_reg | tl2cgen | 1,561 KB | 304 KB | 4,345 KB | 29.31 s | 17.04 µs | 151.4 µs | 1300 / 2000 |
| xgb_bin | tree2c | 6.6 KB | 674 KB | 2,095 KB | 0.63 s | 2.06 µs | 29.5 µs | 0 / 2000 |
| xgb_bin | tl2cgen | 1,501 KB | 287 KB | 4,461 KB | 30.41 s | 16.27 µs | 135.1 µs | 601 / 2000 |
| xgb_multi | tree2c | 6.3 KB | 280 KB | 882 KB | 0.43 s | 2.35 µs | 30.0 µs | 0 / 2000 |
| xgb_multi | tl2cgen | 1,376 KB | 241 KB | 3,611 KB | 26.47 s | 18.47 µs | 156.6 µs | 1727 / 2000 |
| lgb_bin | tree2c | 2.5 KB | 585 KB | 1,366 KB | 0.28 s | 4.79 µs | 46.4 µs | 0 / 2000 |
| lgb_bin | tl2cgen | 1,353 KB | 416 KB | 6,379 KB | 33.28 s | 23.38 µs | 160.3 µs | 0 / 2000 |
| lgb_cat | tree2c | 2.8 KB | 199 KB | 473 KB | 0.15 s | 2.07 µs | 19.4 µs | 0 / 2000 |
| lgb_cat | tl2cgen | 422 KB | 120 KB | 1,838 KB | 9.36 s | 4.00 µs | 45.9 µs | 0 / 2000 |
| skl_rf | tree2c | 7.0 KB | 5,200 KB | 13,179 KB | 2.45 s | 3.57 µs | 24.2 µs | 0 / 2000 |
| skl_rf | tl2cgen | 5,741 KB | 1,910 KB | 34,732 KB | 199.97 s | 19.19 µs | 88.3 µs | 1212 / 2000 |
| skl_hgb | tree2c | 2.2 KB | 185 KB | 437 KB | 0.14 s | 1.97 µs | 19.6 µs | 0 / 2000 |
| skl_hgb | tl2cgen | 378 KB | 124 KB | 1,745 KB | 7.37 s | 3.89 µs | 43.9 µs | 1401 / 2000 |

- tl2cgen differences from the original: XGBoost models up to 393 ulp; skl_hgb up to 110 ulp; skl_rf on 1212 of the 1262 rows with a NaN input (rows without NaN match).

Size by tree count: XGBoost regression, depth 6, 50 inputs, first n trees of one model (table in the README). Header from `engine.gen_header` with default options (no timing).

Setup:
- Script: `python benchmarks/compare_tl2cgen.py --core N`. Prints the results and writes `results.json`. `--scaling`: size by tree count (writes `scaling.json`). Numbers depend on the machine.
- Machine: AMD Ryzen 5 PRO 4650G, Linux, gcc 15.2.0. Timing pinned to one core, no other load on that core's L3 cache.
- Versions: tree2c 1.1.0, tl2cgen 1.0.0 with `parallel_comp=8` (8 source files), treelite 4.6.1, XGBoost 3.5.0, LightGBM 4.7.0, scikit-learn 1.10.0, Python 3.14.
- tree2c header from `tree2c.build` with the test rows as `data` and `core` set; other options default.
- Test rows: 5% NaN cells. The tl2cgen call includes filling its `union Entry` input array.
- Back-to-back: mean per row over the 2000 rows, best of 30 passes. After flush: median of 301 single calls, each after reading and writing 64 MB.
- Compile time: sum over the model's source files, compiled one at a time. Section sizes: `size -A`.
- Rows differing from original: rows with any output bit different from the original library's prediction (scikit-learn forests with `n_jobs=1`).

## 2. Default options

- Question: is the header chosen by `tree2c build` with default options close to the fastest possible one?
- Models: the 7 models of §1, plus xgb_small (XGBoost `reg:squarederror`, 100 trees, depth 4, 20 inputs) and xgb_deep (XGBoost `reg:squarederror`, 1000 trees, depth 10, 50 inputs).
- Reference: every usable layout, each with 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32 chains, compiled with `gcc -std=c11 -O2`. Timed by a separate program on the 2000 test rows, pinned to one core, minimum of several rounds per metric.
- Metrics `hot` and `l2` as in [DESIGN.md](DESIGN.md) §4 (build selects by `l2`); here `l2` is a median. Values: % slower than the fastest reference header for that metric.
- Default: no options. `--data`: the test rows as `data`. Build: wall time of `tree2c build`. Machine and library versions as in §1.

| Model | Default: choice | hot / l2 | Build | `--data`: choice | hot / l2 | Build |
|---|---|---|---:|---|---|---:|
| xgb_small | cbt 12 | 0 / 0 | 2 s | cbt 12 | 0 / 0 | 2 s |
| xgb_reg | cbt 20 | 15 / 0 | 6 s | cbt 20 | 15 / 0 | 6 s |
| xgb_bin | cbt 20 | 9 / 2 | 7 s | cbt 20 | 9 / 2 | 7 s |
| xgb_multi | cbt 20 | 32 / 2 | 6 s | cbt 20 | 32 / 2 | 6 s |
| xgb_deep | cbt 20 | 2 / 4 | 74 s | cbt 20 | 2 / 4 | 73 s |
| lgb_bin | packed 10 | 0 / 0 | 9 s | packed 10 | 0 / 0 | 9 s |
| lgb_cat | packed 10 | 0 / 2 | 5 s | packed 10 | 0 / 2 | 5 s |
| skl_rf | cbt 12 | 41 / 0 | 27 s | cbt 12 | 41 / 0 | 27 s |
| skl_hgb | packed 10 | 0 / 0 | 4 s | packed 10 | 0 / 0 | 4 s |

- `l2`: within 4% of the fastest on every model. `hot`: within 10% except on xgb_reg, xgb_multi and skl_rf.
- xgb_reg, xgb_multi: 12 chains are the fastest or within 2% in `hot` and within 4% in `l2`. For back-to-back calls, time `--chains 12` too.
- skl_rf: fastest in `hot` with `flat`, in `l2` with `cbt`. For back-to-back calls on such a model, time `--layout flat` too.
- Repeated builds of the same model can choose another of the three chain counts.
- `--cflags "-O3 -march=native"`: no consistent gain over the default.
- Chain counts above 20: at most 4% (`l2`) and 8% (`hot`, xgb_multi) faster than the default choice.

## 3. Layout choice

Measure behind `--layout auto` ([DESIGN.md](DESIGN.md) §3). 84 models: XGBoost, LightGBM and scikit-learn (random forest, extra trees, IsolationForest, HistGradientBoosting), 10 to 300 trees, 10 to 60 inputs, trained with different depth and leaf limits. Each layout: best of 6, 10 and 16 chains.

`cbt` against `flat` by data size ratio (`cbt` ÷ `flat`), models where `cbt` is usable. Values: time of `cbt` relative to `flat`.

| Ratio | Models | `l2` range | `l2` median | `hot` range | `hot` median |
|---|---:|---:|---:|---:|---:|
| below 1.5 | 8 | −46% to −29% | −38% | −61% to −18% | −47% |
| 1.5 to 2.5 | 9 | −40% to −18% | −25% | −45% to −32% | −39% |
| 2.5 to 4 | 17 | −37% to +67% | −19% | −52% to +77% | −39% |
| 4 to 6.5 | 13 | −35% to +68% | −8% | −38% to +59% | −24% |
| above 6.5 | 19 | −33% to +145% | −3% | −51% to +174% | −18% |

`packed` against `flat` by trees per threshold table. Values: time of `packed` relative to `flat`.

| Trees per table | Models | `l2` range | `l2` median | `hot` range | `hot` median |
|---|---:|---:|---:|---:|---:|
| below 1 | 11 | +11% to +152% | +33% | −14% to +150% | +16% |
| 1 to 1.5 | 9 | −2% to +45% | +16% | −10% to +15% | −1% |
| 1.5 to 2.5 | 10 | −25% to −8% | −14% | −34% to −13% | −24% |
| 2.5 to 4 | 5 | −26% to −8% | −12% | −38% to −21% | −21% |
| 4 to 8 | 20 | −42% to −7% | −30% | −51% to −15% | −38% |
| above 8 | 28 | −36% to −3% | −25% | −46% to −13% | −33% |

`auto` against the fastest of the three layouts: within 10% on 78 (`l2`) and 73 (`hot`) of the 84 models; mean 3% and 5%, at most 67% and 77%. The two largest losses: a random forest and extra trees with at least 20 rows per leaf, where `flat` is faster than the chosen `cbt`.

## 4. Comparison with other tools

Models, test rows, machine and metrics as in §1. Latency tables: [README](../README.md#comparison-with-other-tools). Each value: minimum of 5 runs, tools in rotation, separate from the runs of §1.

Rows differing from original, of 2000:

| Tool | xgb_reg | xgb_bin | xgb_multi | lgb_bin | lgb_cat | skl_rf | skl_hgb |
|---|---:|---:|---:|---:|---:|---:|---:|
| tree2c | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lignum | 0 | 0 | 0 | 0 | 0 | – | – |
| TreeWalker | 1,861 | 1,507 | – | 986 | 1,821 | 1,792 | 1,817 |
| lleaves | – | – | – | 0 | 0 | – | – |
| lgbmjit | – | – | – | 0 | 0 | – | – |
| quickforest | 0 | 0 | 0 | 1,940 | 2,000 | 2,000 | – |
| FastForest | 1,872 | 1,896 | 1,593 | – | – | – | – |
| tl2cgen | 1,300 | 601 | 1,727 | 0 | 0 | 1,212 | 1,401 |

Size (KB): machine code and data of the generated object files; for libraries that load a model: library + model file.

| Tool | xgb_reg | xgb_bin | xgb_multi | lgb_bin | lgb_cat | skl_rf | skl_hgb |
|---|---:|---:|---:|---:|---:|---:|---:|
| tree2c | 284 | 680 | 286 | 589 | 202 | 5,207 | 187 |
| lignum | 3,543 + 1,203 | 3,543 + 1,558 | 3,543 + 1,037 | 3,543 + 1,955 | 3,543 + 584 | – | – |
| TreeWalker | 815 + 4,181 | 815 + 3,995 | – | 815 + 5,097 | 815 + 1,547 | 815 + 27,747 | 815 + 1,521 |
| lleaves | – | – | – | 1,426 | 414 | – | – |
| lgbmjit | – | – | – | 4,693 + 3,418 | 4,693 + 850 | – | – |
| quickforest | 1,267 | 1,180 | 1,086 | 1,462 | 698 | 5,910 | – |
| FastForest | 39 + 554 | 39 + 533 | 39 + 466 | – | – | – | – |
| tl2cgen | 1,865 | 1,788 | 1,617 | 1,768 | 542 | 7,651 | 502 |

| Tool | Version | Settings |
|---|---|---|
| tree2c | 1.1.0 | as in §1 |
| [lignum](https://github.com/misterekkk/lignum) | 0.5.2 | interpreter, serial strategy; its compiled mode is slower on 4 of the 5 models and takes 3.0 µs on lgb_cat |
| [TreeWalker](https://github.com/Shopify/treewalker) | 3.5.2 | Rust, `target-cpu=native` |
| [lleaves](https://github.com/siboehm/lleaves) | commit 9ef0721, llvmlite 0.46.0 | `fblocksize` = number of trees, `fcodemodel="small"` |
| [lgbmjit](https://github.com/markkvdb/lgbmjit) | commit 618816f | default; its tuning on the test rows gave slower code |
| [quickforest](https://github.com/PabloMedinaBetancor/quickforest) | commit 3dc9fcb | compiled model, training rows as profile data |
| [FastForest](https://github.com/guitargeek/XGBoost-FastForest) | commit 00b5e60 | xgb_bin: base score converted to a raw output by hand |
| tl2cgen | 1.0.0 | as in §1 |

- `gcc -std=c11 -O2` for generated C and for the calling program. Input arrays in the type each tool takes (float or double).
- Rows differing include last-digit differences. Differences beyond rounding error, on rows with NaN inputs: FastForest (all models), TreeWalker and tl2cgen (skl_rf).
- TreeWalker: models converted by treelite 4.6.1.
