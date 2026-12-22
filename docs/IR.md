# tree2c IR (version 1)

The IR (intermediate representation) describes the prediction function of one tree ensemble model, independent of the library that trained it.

- Front end: reads a library model and produces IR.
- Engine: reads IR only and produces C code.
- tree2c JSON: the IR written to a file.

Abbreviations:
- GB: scikit-learn `GradientBoosting*`. HGB: scikit-learn `HistGradientBoosting*`.
- rf: LightGBM random forest mode. DART: boosting with per-tree weights (trees dropped at random during training).
- libm: the C standard math library. ulp: gap between adjacent floating-point values.
- FMA: fused multiply-add (one rounding for a product and a sum).
- f32 / f64: IEEE 754 binary32 / binary64.

## 1. Principles

- One IR defines the whole prediction function.
  - Prediction options stored outside the model file are part of the IR (XGBoost `missing`, LightGBM prediction early stopping).
  - Following §2 gives the margin (base plus leaf values, before averaging and output transform) to the bit.
  - Every multiplication and addition is rounded separately (no FMA), as in x86 builds of the original libraries. ARM64 builds: [COMPATIBILITY.md](COMPATIBILITY.md) §2.
  - Exception: when `base` is a sub-model, the margin contains libm `log`, `log1p`, `exp` (§3.4, §3.5) and can depend on the libm.
- The IR defines what is computed. Layout and speed decisions belong to the engine: complete-tree padding, bitset layout, slot arrays, rewriting `<=` as `>=`.
- Numbers are kept as stored in the original model (thresholds, leaf values, comparison operators). Two changes only:
  - Normalizations that keep meaning and lose no information (§4).
  - Products computed ahead of time when bit-identical: learning rate and DART weight multiplied into leaf values.
- Closed lists: only the fields and atoms (smallest units of computation) in §2 and §3. Unknown versions, fields and atoms are rejected.

## 2. Computation

From one input row x (length = number of `inputs`) to the output. All comparisons use exact real values; no rounding when precisions differ.

1. **Input**
   - If `encode` has `{"in": i, "values": V}`: x_i becomes its position in V. x_i equal to V_k (before rounding) gives k; no match or NaN gives NaN. This maps category values to codes 0, 1, ...
   - Round x_i to `dtype.input`.
   - If `zero_band` z is present: x_i with |x_i| ≤ z becomes 0. NaN stays NaN.
2. **Slot**: slot s holds x[s.in]. If s has `nan_if: [lo, hi]` and lo ≤ value ≤ hi, the value becomes NaN (missing). NaN is always missing.
3. **Tree walk**: start at the root (internal node 0 if the tree has internal nodes, else leaf 0). At internal node j, v = slot[slot[j]].
   - v is NaN: left if `miss_left[j]` is 1, right if 0.
   - `test[j]` is a number t: left if `v test_op t` holds.
   - `test[j]` is an integer list S: left if c ∈ S, where c is v converted by the `cat_int` rule.
     - No `cat_int`: c = v if v is an integer; otherwise no category.
     - `"floor"`: c = ⌊v⌋ (negative values are in no set).
     - `"trunc"`: c = v truncated toward 0 (−1 < v < 0 gives 0).
     - ±inf: no category.
   - Otherwise right.
   - Child index d ≥ 0: internal node d. d < 0: leaf −1−d.
4. **Leaf value**
   - Scalar leaf: one number. Vector leaf: list of `n_out` numbers.
   - Linear leaf (`lin`) `[c, [i...], [w...]]`: start from c, add w_k·x[i_k] in k order, each product and sum rounded to f64. x is the input after step 1. If any of those x is NaN, use the `leaf` value.
5. **Accumulation**
   - acc (length `n_out`, precision `dtype.acc`) starts at `base`.
   - Walk trees in list order. Scalar leaf: acc[out] ← acc[out] + leaf. Vector leaf: acc[k] ← acc[k] + leaf[k] for all k. Each addition rounded to `dtype.acc`.
   - `early_stop`: check every `period` rounds (1 round = `n_out` consecutive trees). Skip the remaining trees if 2·|acc_0| > `gap` (`n_out` = 1) or h1 − h0 > `gap` (otherwise). Computed in f64.
     - h1, h0: largest and second largest acc, selected in this order: start with (h0, h1) = (acc_0, acc_1) if acc_1 > acc_0, else (acc_1, acc_0). For k = 2, 3, ...: if acc_k > h0, then h0 ← acc_k if h1 > acc_k, else (h0, h1) ← (h1, acc_k).
     - Same order as libstdc++ `std::partial_sort` used by LightGBM, so the result matches the original when acc holds NaN.
6. **Margin**: acc after step 5. Equals the raw output of the original library.
   - XGBoost `predict(output_margin=True)`, LightGBM `predict(raw_score=True)`.
   - GB, HGB: `_raw_predict` (equals `decision_function` for classifiers).
   - scikit-learn single trees, forests, Bagging, AdaBoost classifier: no raw output. AdaBoost regressor: margin = per-tree predictions (before the weighted median).
7. **Average**: if `reduce` is `"mean"`, acc[k] ← acc[k] / N_k rounded to `dtype.acc`. N_k = number of trees in the model that add to output k (trees skipped by early stopping included).
8. **Output transform**: if `transform` is present, apply the §3.4 formula in `dtype.acc` (the `softmax` sum and the `weighted_median` weight sum in f64). Otherwise identity. Values after the output transform may differ by a few ulp because of libm differences (docs/COMPATIBILITY.md §2).

If `base` is a sub-model:
- The sub-model receives x after step 1 of the outer model (encoded columns as codes) and runs its own steps 1-8. Its output is p.
- Apply `link` (§3.5) to p in f64, then round to `dtype.acc`. The result is the base.

## 3. File format (JSON)

### 3.1 Top level

| Field | Value | Meaning |
|---|---|---|
| `format` | `"tree2c-ir"` | |
| `version` | `1` | §5 |
| `inputs` | list of strings | input names; length = number of inputs. Unnamed models get names from the front end: `f0`, `f1`, ... (XGBoost, scikit-learn), `Column_0`, `Column_1`, ... (LightGBM default) |
| `dtype` | `{"input": "f32"\|"f64", "acc": "f32"\|"f64"}` | input precision, accumulator precision |
| `encode` | list of `{"in": i, "values": [numbers]}` | optional. Category value → code for input i (§2 step 1). `values` strictly increasing |
| `zero_band` | number ≥ 0 | optional. §2 step 1 |
| `n_out` | integer ≥ 1 | margin length |
| `test_op` | `"<"` \| `"<="` | operator of numeric nodes; true goes left |
| `cat_int` | `"floor"` \| `"trunc"` | optional. Input → integer category rule of categorical nodes (§2 step 3). Absent: integers only |
| `slots` | list of `{"in": i}` or `{"in": i, "nan_if": [lo, hi]}` | slots |
| `trees` | list of trees (§3.2) | in addition order |
| `base` | list of numbers (length `n_out`) or `{"model": sub-model, "link": name}` | initial acc. With `multi_logit`, `"sum": "sequential"` is allowed (§3.5) |
| `reduce` | `"sum"` \| `"mean"` | §2 step 7 |
| `early_stop` | `{"period": integer ≥ 1, "gap": number ≥ 0}` | optional. §2 step 5 |
| `transform` | `{"name": name, ...parameters}` | optional. Absent: identity |
| `check` | `{"x": rows, "margin": rows, "out": rows}` | optional. Expected values (§3.6) |
| `meta` | object | optional. Information only (library, version, objective, rounds, ...). Not used in computation |

A sub-model is an object of the same shape without `format`, `version`, `check`, `meta`. A sub-model can have a sub-model as its `base`.

### 3.2 Tree

| Field | Value | Meaning |
|---|---|---|
| `out` | integer | output index a scalar-leaf tree adds to. Absent for vector-leaf trees |
| `slot` | list of integers | slot read by each internal node |
| `test` | list | per internal node: number (threshold) or integer list (category set) |
| `miss_left` | list of 0/1 | per internal node: 1 if NaN goes left |
| `left`, `right` | lists of integers | per internal node: child d (d ≥ 0: internal node d, d < 0: leaf −1−d) |
| `leaf` | list | per leaf: number (scalar leaf) or list of `n_out` numbers (vector leaf) |
| `lin` | list of `[c, [i...], [w...]]` | optional. Linear leaf per leaf; `leaf` is then the value used when an input is NaN |

With K internal nodes: `slot`, `test`, `miss_left`, `left`, `right` have length K; `leaf` and `lin` have length K + 1.

### 3.3 Numbers

- JSON numbers in the shortest decimal form that reads back to the exact f64 value.
- f32 values are exact in f64 and use the same form.
- Infinity: strings `"inf"`, `"-inf"`. Allowed only in numeric thresholds (`test`), `nan_if`, and `check` values. `meta` uses the same notation (e.g. XGBoost `meta.missing`).
- No NaN, except missing values in `check.x`, written as `null`. Non-JSON tokens (`NaN`, `Infinity`) and numeric strings other than `"inf"`, `"-inf"` are rejected.
- Category set elements and integer fields are JSON integers (e.g. `1`).

### 3.4 Output transform (`transform`)

Computed in `dtype.acc`. `exp`, `expm1`, `log1p`, `pow` are libm functions.

| Name | Parameters | Formula (per output) |
|---|---|---|
| `sigmoid` | `a`, `cap` (optional) | z = −a·x. With `cap`: z ← min(z, cap). Value = 1 / (1 + exp(z)) |
| `exp` | | exp(x) |
| `expm1` | | expm1(x) |
| `softmax` | `sum`, `div` (optional) | With `div` (positive numbers d_1, d_2, ...): first x_k ← (x_k / d_1) / d_2 ... for all k. m = max_k x_k, e_k = exp(x_k − m). S = Σ e_k in f64: sequential in k without `sum`, pairwise sum (§3.5) with `"pairwise"`. Value_k = e_k / S, S rounded to `dtype.acc` before the division |
| `argmax` | | index of the largest value (first on ties). One output |
| `weighted_median` | `w` (length `n_out`, ≥ 0) | weighted median. One output. Order indices k by x_k ascending (NaN last; equal values, −0 and +0 included, in index order). Add w_k in that order in f64 starting from 0. Value = x_k at the first position where the running sum ≥ (total) × 0.5 |
| `step` | | 1 if x > 0, else 0 |
| `signed_square` | | sign(x)·x·x (sign(0) = 0) |
| `softplus` | | log1p(exp(x)) |
| `sort` | | sort outputs ascending. For i = 1, 2, ...: v = out[i]; if v < out[0], move to the front; else shift left while the previous value is greater than v. Insertion sort as done by libstdc++ `std::sort` for ≤ 16 elements. Equal values (−0, +0 included) keep their order; the result is defined with NaN present |
| `cum_softplus` | `eps` | value_0 = x_0. For k ≥ 1: value_k = value_(k−1) + (eps + sp(x_k)). sp(v) = v + log1p(exp(−v)) if v > 0, else log1p(exp(v)) |
| `isolation` | `d`, `offset` | u = x / d if d > 0, 1 if d = 0. Value = (−pow(2, −u)) − offset. `pow(2, ·)` is kept (`exp2` can give a different value) |

### 3.5 Sub-model link (`link`)

Computed in f64. p = sub-model output. ε = 2^−52. clip(p, ε, 1−ε) clamps p to [ε, 1−ε]. `log`, `log1p`, `exp` are libm functions.

| Name | base |
|---|---|
| `identity` | base_k = p_k |
| `logit` | q = clip(last element of p, ε, 1−ε). If q < 0.3 or q > 0.65: base_0 = log(q / (1 − q)). Else s = 2·(q − 0.5), base_0 = log1p(s) − log1p(−s) |
| `half_logit` | `logit` value × 0.5 |
| `multi_logit` | q_k = clip(p_k, ε, 1−ε), L_k = log(q_k). g = exp(sum(L) / K), K = length of p. base_k = log(q_k / g). sum is a pairwise sum; with `"sum": "sequential"` in `base`, start at 0 and add L_0, L_1, ... in order |

Pairwise sum: the order in which numpy adds an array (used by `multi_logit` and by `softmax` with `sum: "pairwise"`). L = list of f64 values, n = length.
- n < 8: start at 0, add L_0, L_1, ... in order.
- 8 ≤ n ≤ 128:
  - r_j = L_j for j = 0..7.
  - For i = 8, 16, ... while i + 8 ≤ n: r_j ← r_j + L_(i+j).
  - S = ((r_0 + r_1) + (r_2 + r_3)) + ((r_4 + r_5) + (r_6 + r_7)).
  - Add the remaining L_i to S in order.
- n > 128: h = ⌊n/2⌋ − (⌊n/2⌋ mod 8). Pairwise sum = pairwise(L_0..L_(h−1)) + pairwise(L_h..L_(n−1)).

- `logit` uses the last element: for a binary classifier sub-model the last output is the positive-class probability, both for two outputs (class probabilities) and one output (sigmoid).
- These formulas follow scikit-learn GB `_init_raw_predictions` (`_gb.py`), including scipy `logit` (scipy 1.17, 1.18) and `gmean` (numpy 2.x `mean`). A version that computes differently fails build verification.

### 3.6 Expected values (`check`)

Predictions computed by the original library, stored in the IR file so that build can verify without the library. Written by `tree2c.export`. `meta.check_unfused` = true: computed by `tree2c.ir.predict` on ARM64 ([COMPATIBILITY.md](COMPATIBILITY.md) §2).

| Field | Value | Meaning |
|---|---|---|
| `x` | rows; row length = number of inputs | test inputs; missing = `null` |
| `margin` | rows; row length `n_out` | optional. Raw output of the original (§2 step 6) |
| `out` | rows; row length = output length (1 for `argmax` and `weighted_median`, else `n_out`) | final output of the original |

- build predicts each row with the §2 computation and compares:
  - `margin`: bit-identical.
  - `out`: bit-identical without an output transform; within the build ulp tolerance with one.
  - Any violation fails the build.

## 4. Front-end rules: library → IR

### 4.1 Defaults per library

| Source | `dtype.input` | `dtype.acc` | `test_op` | `zero_band` |
|---|---|---|---|---|
| XGBoost | f32 | f32 | `<` | none |
| LightGBM | f64 | f64 | `<=` | z = f64(1e-35f) = 1.0000000180025095e-35 |
| scikit-learn GB, single trees, forests, Bagging, AdaBoost, IsolationForest | f32 | f64 | `<=` | none |
| HGB | f64 | f64 | `<=` | none |

### 4.2 Rules

| Library rule | IR |
|---|---|
| XGBoost thresholds, leaves, `base_score` (JSON and UBJSON values) | read rounded to f32. JSON holds short decimal forms of f32 values; reading them as f64 gives different values |
| XGBoost categorical split (in set: right) | same set, children swapped, `miss_left` inverted |
| XGBoost categorical input (≥ 0: fractional part dropped; negative or ≥ 2^24: outside every set) | `cat_int` = `"floor"` (when categorical nodes exist) |
| XGBoost `missing=v` | `nan_if: [v, v]` on every slot (v as f32). From the build option for model files, from `missing` of the sklearn wrapper object |
| XGBoost rounds used | model file: all (`Booster.predict` default). sklearn wrapper object: up to `best_iteration` if present (wrapper `predict` default) |
| XGBoost trees with scalar leaves | `out` = output index of the tree (`tree_info`) |
| XGBoost deleted nodes (left in the arrays after pruning) | only nodes reachable from the root are converted |
| XGBoost DART tree weight w | leaf ← f32(w × leaf) |
| XGBoost `base_score` (output-space value b_k; one value applies to all outputs) | `base`_k from the formulas below, each step in f32; `logf`, `log1pf`, `expm1f` from libm. A non-finite result is rejected.<br>`binary:logistic`, `reg:logistic`: −logf(1/b_k − 1)<br>`count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox`, `survival:aft`: logf(b_k)<br>`reg:squaredlog1perror`: log1pf(b_k)<br>`reg:expectileerror`: k = 0: b_0. k ≥ 1: x = (b_k − b_(k−1)) − f32(1e-6), x + logf(−expm1f(−x))<br>other: b_k |
| XGBoost sigmoid transform | `sigmoid`, a = 1, cap = f32(88.7) = 88.69999694824219 |
| XGBoost `reg:quantileerror` | `sort` if the version that saved the file is ≥ 3.4.0, no transform if ≤ 3.3 (identical with one quantile). XGBoost sorts at prediction time from 3.4.0, so predicting with a version on the other side of 3.4.0 can give a different output order |
| XGBoost `reg:expectileerror` | `cum_softplus`, eps = f32(1e-6) = 9.999999974752427e-07 |
| Category values stored in the model file (XGBoost ≥ 3.1 `cats`, LightGBM `pandas_categorical`) | `meta.category_values`, `meta.pandas_categorical`. The input is the category code |
| LightGBM input (all models) | `zero_band` = z. LightGBM maps inputs with \|x\| ≤ z to 0 before prediction |
| LightGBM missing type NaN (NaN → default direction) | slot `{"in": i}`, `miss_left` = default direction |
| LightGBM missing type Zero (0 and NaN → default direction) | slot `{"in": i, "nan_if": [−z, z]}`, `miss_left` = default direction |
| LightGBM missing type None (NaN compared as 0) | slot `{"in": i}`, `miss_left` = 1 if 0 ≤ t |
| LightGBM categorical split | slot `{"in": i}`, set = categories of the bitset, `miss_left` = 0 |
| LightGBM categorical input (`static_cast<int>` truncates toward 0; negative goes right) | `cat_int` = `"trunc"` (when categorical nodes exist) |
| LightGBM linear leaf | `leaf` = `leaf_value`, `lin` = [`leaf_const`, `leaf_features`, `leaf_coeff`] |
| LightGBM objective parameter (`sigmoid:a`) | parsed as LightGBM `Common::Atof` does: integer part digit by digit v·10 + d, n fractional digits collected as integer r and added as r / 10^n. Can differ from the correctly rounded value. Exponent notation (value < 1e-4 or ≥ 1e6) is rejected |
| LightGBM rf (`average_output`) | `reduce: "mean"`. The base is inside each tree's leaves |
| LightGBM prediction early stopping (build options `freq`, `margin`) | `early_stop: {"period": freq, "gap": margin}` for objectives `binary`, `multiclass`, `multiclassova`, `lambdarank`, `rank_xendcg` (rf included). Other objectives: absent (LightGBM does not apply it) |
| scikit-learn numeric split | `miss_left` = `missing_go_to_left` |
| scikit-learn GB learning rate η | leaf ← f64(η × leaf) |
| scikit-learn GB multiclass | `softmax`. numpy adds classes in array order: raw array row-major (constant init, or row-major init probabilities): pairwise, `sum` = `"pairwise"`. Column-major init probabilities (HGB and others): raw also column-major, sequential sum, no `sum`. HGB itself is column-major: no `sum` |
| scikit-learn GB init | Dummy (constant strategies), `'zero'`: `base` = constant computed by scikit-learn. Model: `{"model": sub-model, "link": ...}`. The init solves the same task as the GB (GB regression uses the init `predict`, so classifiers and IsolationForest are rejected). `multi_logit` with column-major init probabilities (probed with 2 rows): `"sum": "sequential"` (numpy adds the log mean sequentially). The init of a GB with categorical features receives the input encoded by scikit-learn, equal to the sub-model receiving x after the outer `encode` (§2) |
| scikit-learn single tree | one tree, `reduce: "sum"`. Leaves: regression values, class fractions; vectors for several outputs or classes |
| scikit-learn forest | `reduce: "mean"`. Classifier: class-fraction vector leaves. Multi-output classifier: per-output vectors concatenated |
| scikit-learn Bagging (tree base) | as forest. Per-tree column indices (`estimators_features_`) mapped back to original columns for slots |
| scikit-learn AdaBoost classifier (SAMME) | per tree, leaf = vector of length K (classes): tree weight w at the leaf's predicted class (largest `tree_.value`, first on ties), f64(−1/(K−1) × w) elsewhere. `base` = 0, `reduce: "sum"`. `softmax` with `div` = [`estimator_weights_.sum()` (value computed by numpy), K − 1] ([weight sum] if K ≤ 2), no `sum` (the decision array is column-major; numpy adds sequentially) |
| scikit-learn AdaBoost regressor (R2) | tree t: scalar leaves, `out` = t, `n_out` = number of trees, `base` = −0 (−0 + v = v). `weighted_median` with `w` = `estimator_weights_` (one per tree) |
| scikit-learn IsolationForest (`decision_function`) | leaf value of tree i = f64((leaf depth + average path length of the leaf sample count) − 1), the per-leaf values of `_decision_path_lengths` and `_average_path_length_per_tree`. `reduce: "sum"`, `base` = [0], `n_out` = 1. `isolation` with d = number of trees × average path length (`_max_samples`), offset = `offset_`. Column indices mapped back to original columns only when `_max_features` < number of inputs (scikit-learn subsets columns at scoring time only then) |
| scikit-learn categorical preprocessing (internal OrdinalEncoder maps category values to codes 0, 1, ... and unseen values to NaN; HGB moves categorical columns to the front with ColumnTransformer) | per categorical column, category list L in OrdinalEncoder order (values sorted, None last, NaN excluded). Bagging and AdaBoost merge the per-tree lists. `encode.values`: L for numeric category columns (C input = category value); 0, 1, ..., \|L\|−1 for columns with strings or None (C input = index in L), with L written to `meta.category_values` (input name → L). Slot `in` = original column index. No `cat_int` |
| scikit-learn categorical split (HGB; single trees and forests from 1.10; GB from 1.11) | 1) Build the tree's code set going left: bitsets read directly; hash splits expanded by hashing each code 0..n−1 seen in training. 2) Map tree codes to positions in L (IR codes): set S. 3) `missing_go_to_left` = 0: set = S. 1: set = (IR codes seen by the tree in training) − S, children swapped. `miss_left` = 0 in both cases, so categories unknown to the tree (mapped to NaN by the encoder) take the missing direction |

### 4.3 Objectives and losses

| `transform` | Library | Objective or loss |
|---|---|---|
| none | XGBoost | `reg:squarederror`, `reg:squaredlogerror`, `reg:pseudohubererror`, `reg:absoluteerror`, `reg:linear`, `reg:normal` (2 outputs), `binary:logitraw`, `rank:pairwise`, `rank:ndcg`, `rank:map` |
| | LightGBM | `regression`, `regression_l1`, `huber`, `fair`, `quantile`, `mape`, `lambdarank`, `rank_xendcg`, `custom` |
| | GB regression | `squared_error`, `absolute_error`, `huber`, `quantile` |
| | HGB | `squared_error`, `absolute_error`, `quantile` |
| `sigmoid` | XGBoost | `binary:logistic`, `reg:logistic` |
| | LightGBM | `binary`, `multiclassova` (a = objective parameter `sigmoid`); `cross_entropy` (a = 1) |
| | GB, HGB | binary `log_loss` (a = 1); GB `exponential` (a = 2) |
| `softmax` | XGBoost | `multi:softprob` |
| | LightGBM | `multiclass` |
| | GB, HGB | multiclass `log_loss` |
| `argmax` | XGBoost | `multi:softmax` |
| `exp` | XGBoost | `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox`, `survival:aft` |
| | LightGBM | `poisson`, `gamma`, `tweedie` |
| | HGB | `poisson`, `gamma` |
| `expm1` | XGBoost | `reg:squaredlog1perror` |
| `step` | XGBoost | `binary:hinge` |
| `sort` | XGBoost | `reg:quantileerror` (§4.2) |
| `cum_softplus` | XGBoost | `reg:expectileerror` |
| `signed_square` | LightGBM | `regression`, `regression_l1`, `fair`, `quantile`, `mape` with `reg_sqrt=true` |
| `softplus` | LightGBM | `cross_entropy_lambda` |

Other objectives: no `transform`, `meta.transform_unknown` = true (build checks the margin only).

## 5. Versioning

- `version` is an integer, incremented by one.
- The meaning of a field or atom never changes once defined. A changed meaning gets a new name.
- Adding a field or atom increments the version.
- Readers reject unknown versions, fields and atom names.

## 6. Well-formed IR

The engine checks all of the following after reading an IR and rejects the IR on any violation.

1. **Precision and input**
   - All §3.1 fields not marked optional are present. `n_out` is an integer ≥ 1. `test_op` is `"<"` or `"<="`.
   - (`dtype.input`, `dtype.acc`) is one of (f32, f32), (f32, f64), (f64, f64).
   - `zero_band` is a finite number ≥ 0.
   - `encode`: `in` within the input range and distinct; `values` a strictly increasing list of 1 to 2^24 finite numbers (−0 and 0 not both).
   - `slots[*].in` in [0, number of inputs). `nan_if` has lo ≤ hi.
2. **Tree shape**: the §3.2 length relations hold.
   - With internal nodes: every internal node except node 0 (root) and every leaf appears exactly once as a child. Every internal node is reachable from the root (no cycles).
   - Without internal nodes: exactly one leaf (leaf 0).
3. **Nodes**: `slot[j]` within the slot range. Category sets: integers in [0, 2^32), ascending, no duplicates. `cat_int` is `"floor"` or `"trunc"`.
4. **Leaves**
   - Scalar-leaf tree: `out` in [0, `n_out`), leaves are numbers.
   - Vector-leaf tree: no `out`, leaves are lists of length `n_out`, no `lin`.
   - `lin` only with `dtype.acc` = f64. Input indices in range; `i` and `w` of equal length.
5. **Value precision**: leaf values, constant `base` and output transform parameters (except `weighted_median` `w`, which is f64) are exact in `dtype.acc`. A constant `base` has length `n_out`.
6. **Early stopping**: with `early_stop`:
   - `dtype.acc` is f64.
   - The number of trees is a multiple of `n_out`.
   - Tree i is a scalar-leaf tree with `out` = i mod `n_out`.
   - `gap` is a finite number ≥ 0.
7. **Average**: `reduce` is `"sum"` or `"mean"`. With `"mean"`, every output k has at least one tree adding to it.
8. **Output transform**: the name is in the §3.4 table; only the listed parameters appear. Required: `a` for `sigmoid`, `eps` for `cum_softplus`, `d` and `offset` for `isolation`, `w` for `weighted_median`. `softmax` `sum` is the string `"pairwise"`. `softmax` `div` is a list of one or more positive numbers. `weighted_median` `w` is a list of `n_out` finite numbers ≥ 0. Other parameters are numbers. `isolation` `d` ≥ 0.
9. **Sub-model**
   - `link` is in the §3.5 table. `sum` only with `multi_logit`, value `"sequential"`. `inputs` equal to the outer model. The sub-model satisfies all of these conditions and has no `early_stop`.
   - Sub-model output length is `n_out` (1 for `argmax` and `weighted_median`).
   - `identity`, `multi_logit`: that length equals the outer `n_out`. `logit`, `half_logit`: the outer `n_out` is 1.
10. **Numbers**: §3.3 holds.
11. **Expected values**: with `check`:
    - `x` and `out` present, `margin` optional. Equal row counts, at least 1.
    - Row lengths as in the §3.6 table.
    - `x` values are `null` or exact in `dtype.input`. `margin` and `out` values are exact in `dtype.acc` and not NaN.

The engine also rejects (`tree2c.Unsupported`) numeric thresholds that hold both an infinity and a finite value of magnitude ≥ the largest finite value of `dtype.input` on the same side.
