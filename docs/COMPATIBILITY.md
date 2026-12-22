# tree2c compatibility

Supported models, and results that can differ from the original. Conversion rules per library: [IR.md](IR.md) §4.

- ulp: gap between adjacent floating-point values.
- libm: the C standard math library (`exp`, `log`, ...).

## 1. Models

| Library | Models | Files | Python objects |
|---|---|---|---|
| XGBoost | gbtree, dart; scalar and vector leaves (`multi_strategy=multi_output_tree`); `num_parallel_tree`; categorical splits | JSON (`.json`), UBJSON (`.ubj`) | Booster, sklearn wrappers |
| LightGBM | gbdt, dart, goss, rf (random forest mode); linear leaves; categorical splits | text model (`.txt`) | Booster, sklearn wrappers |
| scikit-learn | GradientBoosting, HistGradientBoosting, DecisionTree, ExtraTree, RandomForest, ExtraTrees (Regressor and Classifier); Bagging and AdaBoost (Regressor and Classifier) with a DecisionTree or ExtraTree base; IsolationForest | tree2c JSON (written by `tree2c.export`) | fitted estimators |

- GradientBoosting `init`: `'zero'`, DummyRegressor (all strategies), DummyClassifier (`prior`, `most_frequent`, `constant`), or a model from this table solving the same task.
- Objectives and losses: listed in [IR.md](IR.md) §4.3. Others (custom objectives, objectives newer than the tested versions): margin only; output = margin.
- Library versions: [README](../README.md#supported-versions).
- Anything not listed here is rejected with the reason.

## 2. Results compared with the original

Identical:
- Margin (raw output, before averaging and output transform): bit-identical.
- Averages (forests, LightGBM rf): bit-identical.
- Outputs after an output transform: within the ulp tolerance of build (`--ulp`, default 2). 0 on the build machine in the usual case; libm versions can differ by a few ulp.

ARM64 (Linux, macOS), models that add a product at prediction time:
- XGBoost dart (tree weight × leaf), LightGBM linear leaves (coefficient × input), GradientBoosting (learning rate × leaf).
- The library's ARM64 build can compute the product and the sum with FMA (one rounding). x86 builds round twice. The same model then gives slightly different values on the two CPUs.
- Seen in XGBoost and LightGBM on Linux and macOS, and in scikit-learn on macOS.
- The header rounds twice on every CPU: bit-identical to the x86 library.
- build and export on such a machine take the expected values from the reference interpreter (`tree2c.ir.predict`) and check that the library is within the rounding error bound. They print a note.

XGBoost, margin identical except as above:
- dart: the reference is `Booster.predict`. With XGBoost ≤ 3.2 the sklearn wrapper `predict` gives different values.
- `reg:quantileerror`: XGBoost ≥ 3.4.0 sorts the outputs of a row. XGBoost follows the predicting version, tree2c the version that saved the model. With 17 or more quantiles, the order of NaN values and of −0 and 0 in the margin can differ.
- Categorical columns with non-ASCII strings: XGBoost < 3.4 can mix up the categories when it predicts from a DataFrame. tree2c equals XGBoost called with the integer codes.
- `survival:aft`: tree2c uses float `expf`, as XGBoost builds with CUDA and CPU-only builds from 3.5. CPU-only builds (`xgboost-cpu`) before 3.5 use double `exp` and can differ by 1 ulp.

LightGBM:
- `cross_entropy_lambda`: LightGBM before 3.3 computes log(1 + exp(x)), tree2c log1p(exp(x)). For negative margins the outputs differ beyond the ulp tolerance (margin identical).

scikit-learn:
- The reference is multi-row prediction, for forests and Bagging with `n_jobs=1`. With 8 or more classes, single-row scikit-learn output can differ by a few ulp (HistGradientBoosting, AdaBoost, GradientBoosting with an init model that has column-major probabilities, such as HistGradientBoosting; there also the margin).
- GradientBoosting classifiers with a model as `init`: the margin contains libm `log`. build checks it against scikit-learn on the build machine.
- AdaBoost regressor: equal tree predictions are taken in tree order. scikit-learn leaves their order undefined; the output can differ in rare ties.
- AdaBoost: scikit-learn rejects NaN and ±inf; the C function returns a value.
- numpy f64 `exp`, `log`, `power`:
  - Used by scikit-learn for: GradientBoosting multiclass init, HistGradientBoosting `poisson` and `gamma`, IsolationForest, AdaBoost classifier.
  - On x86 with AVX512 numpy uses its own SIMD code; tree2c uses libm (the values numpy gives without AVX512). build prints a warning on such machines (numpy ≥ 2.0; numpy 1.26 cannot report it).
  - To use the libm values as reference there: `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512F AVX512_SKX"`.
