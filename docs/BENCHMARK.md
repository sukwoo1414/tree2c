# tree2c benchmarks

Summary of all tools: [README](../README.md#comparison-with-other-open-source-tools).

## 1. Comparison with tl2cgen

- Same models, same compiler and flags (`gcc -std=c11 -O2`), single-row calls. 7 synthetic models, 2000 test rows each.
- tree2c: one fixed loop over constant arrays; tree nodes are array data ([DESIGN.md](DESIGN.md) §2).
- tl2cgen: one `if`/`else` per tree node.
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
| xgb_reg | tree2c | 4.9 KB | 281 KB | 876 KB | 0.28 s | 1.73 µs | 25.8 µs | 0 / 2000 |
| xgb_reg | tl2cgen | 1,561 KB | 304 KB | 4,345 KB | 29.29 s | 16.86 µs | 154.0 µs | 1300 / 2000 |
| xgb_bin | tree2c | 2.1 KB | 321 KB | 952 KB | 0.19 s | 1.72 µs | 28.1 µs | 0 / 2000 |
| xgb_bin | tl2cgen | 1,501 KB | 287 KB | 4,461 KB | 30.42 s | 15.65 µs | 137.7 µs | 601 / 2000 |
| xgb_multi | tree2c | 5.8 KB | 282 KB | 779 KB | 0.30 s | 1.97 µs | 27.2 µs | 0 / 2000 |
| xgb_multi | tl2cgen | 1,376 KB | 241 KB | 3,611 KB | 26.57 s | 18.54 µs | 158.6 µs | 1727 / 2000 |
| lgb_bin | tree2c | 3.9 KB | 579 KB | 1,351 KB | 0.32 s | 4.33 µs | 41.6 µs | 0 / 2000 |
| lgb_bin | tl2cgen | 1,353 KB | 416 KB | 6,379 KB | 33.15 s | 23.89 µs | 162.2 µs | 0 / 2000 |
| lgb_cat | tree2c | 3.2 KB | 195 KB | 466 KB | 0.17 s | 2.09 µs | 20.0 µs | 0 / 2000 |
| lgb_cat | tl2cgen | 422 KB | 120 KB | 1,838 KB | 9.32 s | 4.09 µs | 46.3 µs | 0 / 2000 |
| skl_rf | tree2c | 8.6 KB | 5,206 KB | 7,897 KB | 1.61 s | 1.39 µs | 21.0 µs | 0 / 2000 |
| skl_rf | tl2cgen | 5,741 KB | 1,910 KB | 34,732 KB | 199.50 s | 18.55 µs | 88.3 µs | 1212 / 2000 |
| skl_hgb | tree2c | 2.0 KB | 180 KB | 525 KB | 0.12 s | 1.70 µs | 21.4 µs | 0 / 2000 |
| skl_hgb | tl2cgen | 378 KB | 124 KB | 1,745 KB | 7.29 s | 3.86 µs | 42.4 µs | 1401 / 2000 |

- tl2cgen differences from the original: XGBoost models up to 393 ulp; skl_hgb up to 110 ulp; skl_rf on 1212 of the 1262 rows with a NaN input (rows without NaN match).

Size by tree count: XGBoost regression, depth 6, 50 inputs, first n trees of one model. Header from `engine.gen_header` with default options. Cells: tree2c / tl2cgen; object size: machine code and data together.

| Trees | Machine code (`.text`) | Data (`.rodata`, `.data`, `.bss`) | Object size | Compile time |
|---:|---:|---:|---:|---:|
| 10 | 2.4 / 28 KB | 5.6 / 6.9 KB | 8.0 / 34 KB | 0.09 / 0.4 s |
| 100 | 4.0 / 278 KB | 56 / 60 KB | 60 / 338 KB | 0.16 / 4.2 s |
| 1,000 | 4.0 / 3,179 KB | 563 / 601 KB | 566 / 3,779 KB | 0.38 / 56.2 s |
| 3,000 | 3.1 / 9,610 KB | 1,688 / 1,662 KB | 1,691 / 11,272 KB | 0.86 / 210.8 s |

Setup:
- Script: `python benchmarks/compare_tl2cgen.py --core N`. Prints the results and writes `results.json`. `--scaling`: size by tree count (writes `scaling.json`). Numbers depend on the machine.
- Machine: AMD Ryzen 5 PRO 4650G, Linux, gcc 15.2.0. Timing pinned to one core, no other load on that core's L3 cache.
- Versions: tree2c 1.1.0, tl2cgen 1.0.0 with `parallel_comp=8` (8 source files), treelite 4.6.1, XGBoost 3.5.0, LightGBM 4.7.0, scikit-learn 1.10.0, Python 3.14.
- tree2c header from `tree2c.build` with the test rows as `data` and `core` set; other options default.
- Test rows: 5% NaN cells. The tl2cgen call includes filling its `union Entry` input array.
- Back-to-back: mean per row over the 2000 rows, best of 30 passes. After flush: median of 301 single calls, each after reading and writing 64 MB. Both: minimum of 3 runs, tools in turn.
- Compile time: sum over the model's source files, compiled one at a time. Section sizes: `size -A`.
- Rows differing from original: rows with any output bit different from the original library's prediction (scikit-learn forests with `n_jobs=1`).

## 2. Default options

- Question: is the header chosen by `tree2c build` with default options close to the fastest possible one?
- Models: the 7 models of §1, plus xgb_small (XGBoost `reg:squarederror`, 100 trees, depth 4, 20 inputs) and xgb_deep (XGBoost `reg:squarederror`, 1000 trees, depth 10, 50 inputs).
- Reference: every usable layout, each with 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32 chains, compiled with `gcc -std=c11 -O2`. Timed by a separate program on the 2000 test rows, pinned to one core, minimum of several rounds per metric.
- Metrics `hot` and `l2` as in [USAGE.md](USAGE.md) §5; here `l2` is a median. Values: % slower than the fastest reference header for that metric.
- Default: `auto` layout, 12 chains. With `--data`, layout and chains are the same. Build: wall time of `tree2c build`. Machine and library versions as in §1.

| Model | Default: layout | `hot` / `l2` | Fastest in `hot` | Fastest in `l2` | Build |
|---|---|---:|---|---|---:|
| xgb_small | cbt | 1 / 0 | cbt 8 | cbt 4 | 0.7 s |
| xgb_reg | cbt | 0 / 0 | cbt 12 | cbt 8 | 2.7 s |
| xgb_bin | flat | 7 / 2 | cbt 10 | cbt 16 | 2.4 s |
| xgb_multi | cbt | 8 / 0 | cbt 10 | cbt 8 | 2.6 s |
| xgb_deep | packed | 27 / 31 | cbt 20 | cbt 20 | 28.0 s |
| lgb_bin | packed | 8 / 5 | flat 12 | packed 10 | 3.3 s |
| lgb_cat | packed | 11 / 9 | packed 10 | packed 8 | 1.8 s |
| skl_rf | cbt | 2 / 12 | cbt 20 | cbt 20 | 11.1 s |
| skl_hgb | flat | 5 / 10 | flat 10 | flat 10 | 1.4 s |

- xgb_deep: slowest default against the reference. `cbt` with 12 chains: 17% / 13%; `cbt` with 20 chains: fastest. `auto` takes `packed` for its smaller data; `--layout cbt --chains 20` selects the fastest header.
- Other models: within 13% in both metrics.

## 3. Layout choice

Measurements for `--layout auto` ([DESIGN.md](DESIGN.md) §3). 84 models: XGBoost, LightGBM and scikit-learn (random forest, extra trees, IsolationForest, HistGradientBoosting), 10 to 300 trees, 10 to 60 inputs, trained with different depth and leaf limits. Each layout with 12 chains, reference program of §2.

`cbt` against `flat` by data size ratio (`cbt` ÷ `flat`), models where `cbt` is usable and at most 40 × the `flat` data. Values: time of `cbt` relative to `flat`. `auto` allows `cbt` up to ratio 2.

| Ratio | Models | `hot` range | `hot` median | `l2` range | `l2` median |
|---|---:|---:|---:|---:|---:|
| below 1.5 | 6 | −64% to +16% | −19% | −46% to 0% | −14% |
| 1.5 to 2 | 4 | −18% to −5% | −13% | −2% to 0% | −1% |
| 2 to 3 | 5 | −16% to 0% | −14% | −3% to +18% | 0% |
| 3 to 4 | 13 | −13% to +23% | +6% | 0% to +18% | +4% |
| 4 to 8 | 19 | −4% to +63% | +6% | 0% to +51% | +15% |
| above 8 | 19 | +12% to +88% | +33% | +4% to +83% | +29% |

`packed` against `flat`, models of §2 and §3 where `auto` takes `packed`. Values: time of `packed` relative to `flat`.

| Model | `flat` data | Trees per threshold table | `hot` | `l2` |
|---|---:|---:|---:|---:|
| lgb_bin | 612 KB | 10.0 | +4% | +3% |
| lgb_cat | 263 KB | categorical | −40% | −27% |
| xgb_deep | 6,966 KB | 10.0 | −36% | −27% |
| LightGBM, 200 trees, 255 leaves, 30 inputs | 995 KB | 6.7 | +1% | 0% |
| XGBoost, 200 trees, depth 10 | 526 KB | 6.7 | +16% | +12% |

- Gains of `packed`: the categorical model, and the model with data several times larger than the L2 cache (512 KB on this machine). The other three: equal or slower.
- `flat` data up to 512 KB, no categorical nodes: `packed` is slower than `flat` in `hot` on all 74 models (median +22%).
- `auto` against the fastest of the three layouts: within 10% on 77 (`hot`) and 83 (`l2`) of the 84 models; mean 1.8% and 0.2%, at most 19% and 13%.

## 4. Comparison with other tools

Models, test rows, machine and metrics as in §1. Latency tables: [README](../README.md#comparison-with-other-open-source-tools). Each value: minimum of 5 runs, tools in rotation, separate from the runs of §1.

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
| tree2c | 286 | 323 | 288 | 583 | 199 | 5,215 | 182 |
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
| [lleaves](https://github.com/siboehm/lleaves) | commit 9ef0721, llvmlite 0.46.0 | `fblocksize` = number of trees, `fcodemodel="small"`; with its defaults slower and not bit-identical |
| [lgbmjit](https://github.com/markkvdb/lgbmjit) | commit 618816f | default; its tuning on the test rows gave slower code |
| [quickforest](https://github.com/PabloMedinaBetancor/quickforest) | commit 3dc9fcb | compiled model, training rows as profile data |
| [FastForest](https://github.com/guitargeek/XGBoost-FastForest) | commit 00b5e60 | xgb_bin: base score converted to a raw output by hand |
| tl2cgen | 1.0.0 | as in §1 |

- `gcc -std=c11 -O2` for generated C and for the calling program. Input arrays in the type each tool takes (float or double).
- Rows differing include last-digit differences. Differences beyond rounding error, on rows with NaN inputs: FastForest (all models), TreeWalker and tl2cgen (skl_rf).
- TreeWalker: models converted by treelite 4.6.1.
