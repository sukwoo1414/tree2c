# tree2c benchmarks

Ratios and the size-by-tree-count table: [README](../README.md#comparison-with-tl2cgen).

## 1. Comparison with tl2cgen

- Same models, same compiler and flags (`gcc -std=c99 -O2`), single-row calls. 7 synthetic models, 2000 test rows each.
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
| xgb_reg | tree2c | 3.1 KB | 279 KB | 913 KB | 0.26 s | 2.77 µs | 34.4 µs | 0 / 2000 |
| xgb_reg | tl2cgen | 1,561 KB | 304 KB | 4,344 KB | 29.38 s | 17.40 µs | 162.7 µs | 1300 / 2000 |
| xgb_bin | tree2c | 12 KB | 674 KB | 2,103 KB | 0.73 s | 2.60 µs | 34.9 µs | 0 / 2000 |
| xgb_bin | tl2cgen | 1,501 KB | 287 KB | 4,461 KB | 30.41 s | 16.16 µs | 138.4 µs | 601 / 2000 |
| xgb_multi | tree2c | 2.7 KB | 280 KB | 881 KB | 0.25 s | 2.74 µs | 38.3 µs | 0 / 2000 |
| xgb_multi | tl2cgen | 1,376 KB | 241 KB | 3,611 KB | 26.55 s | 18.50 µs | 161.3 µs | 1727 / 2000 |
| lgb_bin | tree2c | 1.1 KB | 796 KB | 1,708 KB | 0.32 s | 9.04 µs | 81.1 µs | 0 / 2000 |
| lgb_bin | tl2cgen | 1,353 KB | 416 KB | 6,379 KB | 33.06 s | 23.50 µs | 166.5 µs | 0 / 2000 |
| lgb_cat | tree2c | 2.4 KB | 281 KB | 559 KB | 0.16 s | 4.31 µs | 31.0 µs | 0 / 2000 |
| lgb_cat | tl2cgen | 422 KB | 120 KB | 1,838 KB | 9.35 s | 4.10 µs | 46.9 µs | 0 / 2000 |
| skl_rf | tree2c | 11 KB | 5,200 KB | 13,188 KB | 2.54 s | 4.36 µs | 22.3 µs | 0 / 2000 |
| skl_rf | tl2cgen | 5,741 KB | 1,910 KB | 34,731 KB | 199.70 s | 19.85 µs | 90.7 µs | 1212 / 2000 |
| skl_hgb | tree2c | 0.9 KB | 198 KB | 505 KB | 0.12 s | 3.18 µs | 23.7 µs | 0 / 2000 |
| skl_hgb | tl2cgen | 378 KB | 124 KB | 1,744 KB | 7.36 s | 3.84 µs | 44.0 µs | 1401 / 2000 |

- tl2cgen differences from the original: XGBoost models up to 393 ulp; skl_hgb up to 110 ulp; skl_rf on 1212 of the 1262 rows with a NaN input (rows without NaN match).

Size by tree count: XGBoost regression, depth 6, 50 inputs, first n trees of one model (table in the README). Header from `engine.gen_header` with default options (no timing).

Setup:
- Script: `python benchmarks/compare_tl2cgen.py --core N`. Prints the results and writes `results.json`. `--scaling`: size by tree count (writes `scaling.json`). Numbers depend on the machine.
- Machine: AMD Ryzen 5 PRO 4650G, Linux, gcc 15.2.0. Timing pinned to one core, no other load on that core's L3 cache.
- Versions: tree2c 1.0.0, tl2cgen 1.0.0 with `parallel_comp=8` (8 source files), treelite 4.6.1, XGBoost 3.5.0, LightGBM 4.7.0, scikit-learn 1.10.0, Python 3.14.
- tree2c header from `tree2c.build` with the test rows as `data` and `core` set; other options default.
- Test rows: 5% NaN cells. The tl2cgen call includes filling its `union Entry` input array.
- Back-to-back: mean per row over the 2000 rows, best of 30 passes. After flush: median of 301 single calls, each after reading and writing 64 MB.
- Compile time: sum over the model's source files, compiled one at a time. Section sizes: `size -A`.
- Rows differing from original: rows with any output bit different from the original library's prediction (scikit-learn forests with `n_jobs=1`).

## 2. Default options

- Question: is the header chosen by `tree2c build` with default options close to the fastest possible one?
- Models: the 7 models of §1, plus xgb_small (XGBoost `reg:squarederror`, 100 trees, depth 4, 20 inputs) and xgb_deep (XGBoost `reg:squarederror`, 1000 trees, depth 10, 50 inputs).
- Reference: `cbt` (when usable) and `flat`, each with 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32 chains, compiled with `gcc -std=c99 -O2`. Timed by a separate program on the 2000 test rows, pinned to one core, 3 rounds in rotation, minimum per metric.
- Metrics `hot` and `l2` as in [DESIGN.md](DESIGN.md) §4 (build selects by `l2`). Values: % slower than the fastest reference header for that metric.
- Default: no options. `--data`: the test rows as `data`. Build: wall time of `tree2c build`. Machine and versions as in §1.

| Model | Default: choice | hot / l2 | Build | `--data`: choice | hot / l2 | Build |
|---|---|---|---:|---|---|---:|
| xgb_small | cbt 6 | 2 / 0 | 2 s | cbt 6 | 2 / 0 | 2 s |
| xgb_reg | cbt 10 | 7 / 1 | 7 s | cbt 16 | 21 / 0 | 6 s |
| xgb_bin | cbt 16 | 7 / 10 | 8 s | cbt 16 | 7 / 10 | 8 s |
| xgb_multi | cbt 10 | 6 / 0 | 6 s | cbt 6 | 7 / 0 | 6 s |
| xgb_deep | cbt 16 | 3 / 4 | 78 s | cbt 16 | 3 / 4 | 77 s |
| lgb_bin | flat 6 | 0 / 1 | 10 s | flat 6 | 0 / 1 | 10 s |
| lgb_cat | flat 6 | 0 / 4 | 6 s | flat 6 | 0 / 4 | 6 s |
| skl_rf | cbt 10 | 43 / 1 | 27 s | cbt 10 | 43 / 1 | 27 s |
| skl_hgb | flat 6 | 2 / 1 | 5 s | flat 6 | 2 / 1 | 5 s |

- `l2`: within 10% of the fastest on every model.
- `hot`: within 7%, except xgb_reg with 16 chains (21%) and skl_rf (43%; fastest in `hot` with `flat`, in `l2` with `cbt`). For back-to-back calls on such a model, time `--layout flat` too.
- Repeated builds of the same model can choose a neighboring chain count.
- `--cflags "-O3 -march=native"`: no consistent gain over the default.
- Chain counts above 16: up to 9% faster (xgb_bin `l2`, skl_rf `hot` 7%); other models within 4%.

## 3. Layout choice

`cbt` against `flat` by data size ratio (`cbt` ÷ `flat`), the measure behind `--layout auto` ([DESIGN.md](DESIGN.md) §3). 42 models: XGBoost, LightGBM and scikit-learn (random forest, extra trees, IsolationForest, HistGradientBoosting), 37 to 300 trees, depth 5 to 12, trained with different leaf limits to vary the padding. Each layout: best of 6, 10 and 16 chains. Values: time of `cbt` relative to `flat`.

| Ratio | Models | `l2` range | `l2` median | `hot` range | `hot` median |
|---|---:|---:|---:|---:|---:|
| 1.1 to 2.5 | 9 | −29% to 0% | −9% | −36% to −16% | −31% |
| 2.5 to 4 | 11 | −13% to +4% | −4% | −37% to −10% | −27% |
| 4 to 6.5 | 11 | −17% to +65% | +9% | −29% to +112% | −8% |
| 6.5 to 26 | 11 | −10% to +79% | +21% | −10% to +60% | −1% |
