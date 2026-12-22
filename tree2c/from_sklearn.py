"""scikit-learn estimator -> IR (docs/IR.md section 4). Needs sklearn; imported only for sklearn sources.

  load(est)            fitted estimator in SUPPORTED -> IR (dict). Scope: docs/COMPATIBILITY.md section 1.
  expected(est, m, X)  (margin or None, output) computed by sklearn (m = IR from load).
"""
import contextlib
import math

import numpy as np

from . import ir as I
from .ir import Unsupported

# loss -> output transform (docs/IR.md section 4.3). Losses absent from the table (custom loss objects etc.): transform unknown, margin only.
# GB regression: predict = raw for any loss, so no table. "logistic": sigmoid (a = 1) for 2 classes, softmax for 3+;
# "logistic2" (exponential loss): sigmoid with a = 2.
LOSS_TRANSFORM = {
    "GradientBoostingClassifier": {"log_loss": "logistic", "exponential": "logistic2"},
    "HistGradientBoostingRegressor": {"squared_error": None, "absolute_error": None, "quantile": None, "poisson": "exp", "gamma": "exp"},
    "HistGradientBoostingClassifier": {"log_loss": "logistic"},
}


def _mix32(x):
    """sklearn tree/_utils.pxd mix_uint32 (lowbias32): hashed categorical split."""
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def _isnan(c):
    """Whether category value c is NaN (missing)."""
    return isinstance(c, (float, np.floating)) and math.isnan(c)


def _hgb_cols(pre):
    """Column j after HGB preprocessing (ColumnTransformer) -> original column (categorical columns first)."""
    col = []
    for nm, _, mask in pre.transformers_:
        if nm != "remainder":
            mask = np.asarray(mask)
            col += [int(i) for i in (np.flatnonzero(mask) if mask.dtype == bool else mask)]
    return col


def _encoders(holder, fmap=None):
    """OrdinalEncoder in holder -> [(holder feature index, original column, category list)]. HGB: preprocessor; trees, forests
    (sklearn >= 1.10), GB (>= 1.11): _categorical_encoder. fmap: holder feature -> original column (Bagging trees)."""
    pre = getattr(holder, "_preprocessor", None) if hasattr(holder, "_bin_mapper") else None
    if pre is not None:
        col = _hgb_cols(pre)
        return [(j, col[j], c) for j, c in enumerate(pre.named_transformers_["encoder"].categories_)]
    enc = getattr(holder, "_categorical_encoder", None)
    if enc is None:
        return []
    return [(int(f), int(fmap[f]) if fmap is not None else int(f), c) for f, c in zip(np.flatnonzero(holder.is_categorical_), enc.categories_)]


def _categories(est):
    """Categorical column -> category list (OrdinalEncoder order: sorted values, None last, NaN (missing) category dropped). Bagging,
    AdaBoost: one encoder per tree, all merged. Columns with strings or None in the list (_coded): C input is the list index; others: the value."""
    nm = type(est).__name__
    hs = (list(zip(est.estimators_, est.estimators_features_)) if nm.startswith("Bagging") else
          [(e, None) for e in est.estimators_] if nm.startswith("AdaBoost") else [(est, None)])
    got = {}
    for h, fm in hs:
        for _, col, cats in _encoders(h, fm):
            got.setdefault(col, set()).update(c for c in cats if not _isnan(c))
    try:
        return {col: sorted(c for c in s if c is not None) + [None] * (None in s) for col, s in sorted(got.items())}
    except TypeError:
        raise Unsupported("category values mix strings and numbers") from None


def _coded(vals):
    """Whether the category list holds strings or None (then C input is the list index)."""
    return any(c is None or isinstance(c, str) for c in vals)


def _cats(holder, L, fmap=None):
    """OrdinalEncoder in holder (tree, forest, GB, HGB) -> {holder feature index: [IR code of holder code c]}. IR code is the position
    in category list L (_categories); IR encode maps C input to this position."""
    pos = {col: {c: i for i, c in enumerate(v)} for col, v in L.items()}
    return {f: [pos[col][c] for c in cats if not _isnan(c)] for f, col, cats in _encoders(holder, fmap)}


def _cat_test(left, known, mgl, lr):
    """IR codes going left -> (set, left, right). Missing goes left: set = (codes known to this tree - left), children swapped
    (categories unseen by this tree and NaN then take the missing direction, as the sklearn encoder maps unseen values to NaN; miss_left always 0)."""
    left = set(left)
    if mgl:
        return sorted(set(known) - left), lr[1], lr[0]
    return sorted(left), lr[0], lr[1]


def _names(est):
    """Input names: column names at fit, else f0, f1, ..."""
    return [str(s) for s in getattr(est, "feature_names_in_", ["f%d" % i for i in range(est.n_features_in_)])]


def _ref(is_leaf):
    """Internal nodes and leaves numbered separately in sklearn array order -> IR reference of child c (internal node index; leaf: -1 - leaf index)."""
    num, lnum = np.cumsum(~is_leaf) - 1, np.cumsum(is_leaf) - 1
    return lambda c: int(num[c]) if not is_leaf[c] else -1 - int(lnum[c])


def _node(o, slot, te, mgl, lr, known=None):
    """Append one internal node to IR tree o. mgl: missing goes left, lr: (left, right) children.
    known given: categorical node; te = IR codes going left, known = IR codes this tree saw at fit (converted by _cat_test)."""
    if known is not None:
        te, *lr = _cat_test(te, known, mgl, lr)
        mgl = 0
    o["slot"].append(slot)
    o["test"].append(te)
    o["miss_left"].append(int(bool(mgl)))
    o["left"].append(lr[0])
    o["right"].append(lr[1])


def _widths(est):
    """Multi-output classification: class count per output (tree_.value is padded to the largest class count). Otherwise None."""
    nc = getattr(est, "n_classes_", None)
    return [int(c) for c in nc] if isinstance(nc, (list, np.ndarray)) and np.ndim(nc) == 1 and len(nc) > 1 else None


def _tree(tr, out=0, scale=None, vector=False, cats=None, fmap=None, widths=None):
    """sklearn tree_ -> IR tree (internal node and leaf indices in original order). out: output a scalar leaf tree adds to. scale: leaf = f64(scale * value).
    vector: vector leaf (classification, multi-output). cats: {tree feature: [IR code of tree code c]} (_cats). fmap: tree feature -> original column.
    widths: class count per output for multi-output classification (leaf = first widths[q] values of each output, concatenated)."""
    cats = cats or {}
    lc, rc = tr.children_left, tr.children_right
    is_leaf = lc == -1
    ref = _ref(is_leaf)
    mgl = tr.missing_go_to_left
    kind = getattr(tr, "split_kind", np.zeros(tr.node_count, np.int8))           # categorical splits: sklearn >= 1.10
    bits = getattr(tr, "_left_cat_bitset", None)
    o = {"slot": [], "test": [], "miss_left": [], "left": [], "right": []}
    for i in np.flatnonzero(~is_leaf):
        f = int(tr.feature[i])
        slot, lr = int(fmap[f]) if fmap is not None else f, (ref(lc[i]), ref(rc[i]))
        if kind[i] == 0:                                   # numeric: x <= t
            _node(o, slot, float(tr.threshold[i]), mgl[i], lr)
            continue
        raw = cats[f]
        if kind[i] == 1:                                   # bitset: codes going left
            Lc = [c for c in I.bitset(bits[i]) if c < len(raw)]
        elif kind[i] == 2:                                 # hash: left if mix(seed ^ code) & 1. Expanded over codes seen at fit
            seed = int(bits[i][0])
            Lc = [c for c in range(len(raw)) if _mix32(seed ^ c) & 1]
        else:
            raise Unsupported("unknown split_kind %d" % kind[i])
        _node(o, slot, [raw[c] for c in Lc], mgl[i], lr, raw)
    leaves = np.flatnonzero(is_leaf)
    if vector and widths:
        o["leaf"] = [[float(v) for q, w in enumerate(widths) for v in tr.value[i, q, :w]] for i in leaves]
    elif vector:
        o["leaf"] = [[float(v) for v in tr.value[i].ravel()] for i in leaves]
    else:
        o["out"] = out
        o["leaf"] = [float(scale * tr.value[i, 0, 0]) if scale is not None else float(tr.value[i, 0, 0]) for i in leaves]
    return o


def _frame(est, trees, n_out, base, reduce, transform=None, input_dt="f32", L=None):
    """IR outer frame and meta. L: category lists (_categories) -> encode (numeric categorical column: category values; string
    categorical column: indices 0, 1, ...) and meta.category_values {input name: list} (string categorical columns; C input index c = list[c])."""
    nf, L = est.n_features_in_, L or {}
    m = {"format": I.FORMAT, "version": I.VERSION, "inputs": _names(est), "dtype": {"input": input_dt, "acc": "f64"}, "n_out": n_out,
         "test_op": "<=", "slots": [{"in": i} for i in range(nf)], "trees": trees, "base": base, "reduce": reduce}
    if L:
        m["encode"] = [{"in": col, "values": [float(i) for i in range(len(v))] if _coded(v) else [float(c) for c in v]}
                       for col, v in L.items()]
    if transform:
        m["transform"] = transform
    import sklearn
    m["meta"] = {"library": "sklearn", "library_version": sklearn.__version__, "estimator": type(est).__name__}
    if transform is False:
        m["meta"]["transform_unknown"] = True       # unknown loss: margin only (output = margin)
    if any(_coded(v) for v in L.values()):
        m["meta"]["category_values"] = {m["inputs"][col]: list(v) for col, v in L.items() if _coded(v)}
    return m


def _sub(init, names):
    """GB init -> sub-model (IR without format, version, check, meta). Input names from the outer model (same columns, by position)."""
    mod = type(init).__module__
    try:
        if mod.startswith("xgboost"):
            from . import from_xgboost
            m = from_xgboost.load(init)
        elif mod.startswith("lightgbm"):
            from . import from_lightgbm
            m = from_lightgbm.load(init)
        else:
            m = load(init)
    except Unsupported as e:                     # no second prefix on messages from a nested init
        raise Unsupported(str(e) if str(e).startswith("GB init: ") else "GB init: %s" % e) from None
    return {k: list(names) if k == "inputs" else v for k, v in m.items() if k in I.FIELDS["model"]}


def _is_clf(e):
    """Whether e is a classifier: sklearn tags, or a fitted classes_ (wrappers whose tags sklearn does not read, e.g. XGBoost 1.7)."""
    from sklearn.base import is_classifier
    try:
        if is_classifier(e):
            return True
    except Exception:  # noqa: BLE001  wrappers without sklearn tags
        pass
    return hasattr(e, "classes_")


@contextlib.contextmanager
def _serial(est):
    """with _serial(est): n_jobs = 1 on the estimator and its GB inits (nested), so forests and Bagging sum in tree order. Restored on exit."""
    saved, e = [], est
    while e is not None and not isinstance(e, str):
        if hasattr(e, "n_jobs") and type(e).__module__.startswith("sklearn"):
            saved.append((e, e.n_jobs))
        e = getattr(e, "init_", None)
    for e, _ in saved:
        e.n_jobs = 1
    try:
        yield
    finally:
        for e, v in saved:
            e.n_jobs = v


def _forest(est):
    """Single tree (sum) or forest (mean). Classification and multi-output: vector leaves."""
    single = hasattr(est, "tree_")
    tl = [est.tree_] if single else [e.tree_ for e in est.estimators_]
    v, wd = tl[0].value, _widths(est)
    n_out = sum(wd) if wd else v.shape[1] * v.shape[2]
    L = _categories(est)
    vec, cats = _is_clf(est) or n_out > 1, _cats(est, L)
    return _frame(est, [_tree(t, vector=vec, cats=cats, widths=wd) for t in tl], n_out, [0.0] * n_out, "sum" if single else "mean", L=L)


def _bagging(est):
    """BaggingRegressor/Classifier -> IR. Maps each tree's features back to original columns; averages tree outputs."""
    clf, L = _is_clf(est), _categories(est)
    trees = []
    for e, feats in zip(est.estimators_, est.estimators_features_):
        if not hasattr(e, "tree_"):
            raise Unsupported("Bagging base estimator must be a decision tree (DecisionTree, ExtraTree): %s" % type(e).__name__)
        v = e.tree_.value
        if clf and len(e.classes_) != len(est.classes_):
            raise Unsupported("a Bagging tree saw only some classes (rows drawn by indexing: metadata routing without a sample_weight request)")
        trees.append(_tree(e.tree_, vector=clf or v.shape[1] > 1, cats=_cats(e, L, feats), fmap=feats))
    n_out = len(est.classes_) if clf else est.estimators_[0].tree_.value.shape[1]
    return _frame(est, trees, n_out, [0.0] * n_out, "mean", L=L)


def _adaboost(est):
    """AdaBoostClassifier (SAMME), AdaBoostRegressor (R2) -> IR. Base estimator: decision tree.
    Classification: leaf of each tree = vote vector (weight w at the leaf's predicted class, f64(-1/(K-1) * w) elsewhere). Same as
    sklearn decision_function summing trees in order from 0. Sum -> softmax(sum / weight sum / (K-1)) (binary: K-1 = 1, no division).
    Regression: one output slot per tree (margin = per-tree prediction) -> weighted_median (weights = estimator_weights_)."""
    for e in est.estimators_:
        if not hasattr(e, "tree_"):
            raise Unsupported("AdaBoost base estimator must be a decision tree (DecisionTree, ExtraTree): %s" % type(e).__name__)
    L, T = _categories(est), len(est.estimators_)
    w = [float(v) for v in est.estimator_weights_[:T]]
    if not _is_clf(est):                         # base -0: -0 + v = v (keeps a -0 leaf value)
        trees = [_tree(e.tree_, out=t, cats=_cats(e, L)) for t, e in enumerate(est.estimators_)]
        return _frame(est, trees, T, [-0.0] * T, "sum", {"name": "weighted_median", "w": w}, L=L)
    cls, K = list(est.classes_), len(est.classes_)
    trees = []
    for e, wt in zip(est.estimators_, w):
        o = _tree(e.tree_, vector=True, cats=_cats(e, L))
        # tree predict = class with the largest leaf value (class fraction; first on ties). sklearn puts w at that class's position
        pred = [e.classes_[int(np.argmax(e.tree_.value[i, 0]))] for i in np.flatnonzero(e.tree_.children_left == -1)]
        other = -1 / (K - 1) * wt if K > 1 else 0.0
        o["leaf"] = [[wt if c == p else other for c in cls] for p in pred]
        trees.append(o)
    div = [float(est.estimator_weights_.sum())] + ([float(K - 1)] if K > 2 else [])   # weight sum: the value numpy computes
    return _frame(est, trees, K, [0.0] * K, "sum", {"name": "softmax", "div": div}, L=L)


def _iforest(est):
    """IsolationForest -> decision_function. Leaf value per tree = leaf depth + average path length of the leaf sample count - 1 (the
    value sklearn adds per row, f64, same order). Sum -> isolation transform (-2^(-sum/d) - offset). Feature selection follows sklearn scoring."""
    from sklearn.ensemble._iforest import _average_path_length
    sub = est._max_features != est.n_features_in_
    trees = []
    for e, feats, dpl, apl in zip(est.estimators_, est.estimators_features_, est._decision_path_lengths,
                                  est._average_path_length_per_tree):
        o = _tree(e.tree_, fmap=feats if sub else None)
        o["leaf"] = [float(dpl[i] + apl[i] - 1.0) for i in np.flatnonzero(e.tree_.children_left == -1)]
        trees.append(o)
    d = float(len(est.estimators_) * _average_path_length([est._max_samples])[0])
    return _frame(est, trees, 1, [0.0], "sum", {"name": "isolation", "d": d, "offset": float(est.offset_)})


def _gb(est):
    """GradientBoostingRegressor/Classifier -> IR. init: constant base or sub-model (docs/IR.md section 4.2)."""
    K, L = est.estimators_.shape[1], _categories(est)
    cats = _cats(est, L)
    trees = [_tree(est.estimators_[s, k].tree_, out=k, scale=est.learning_rate, cats=cats)
             for s in range(est.estimators_.shape[0]) for k in range(K)]
    init, clf, expo = est.init_, _is_clf(est), est.loss == "exponential"   # expo: half_logit link
    rows = True                                  # raw array row-major (numpy sums classes pairwise)
    if isinstance(init, str):                    # 'zero' (the only string init sklearn accepts)
        base = [0.0] * K
    elif type(init).__name__ in ("DummyRegressor", "DummyClassifier"):
        if type(init).__name__ == "DummyClassifier" and init.strategy in ("uniform", "stratified"):
            raise Unsupported("DummyClassifier strategy=%r is random: no constant base" % init.strategy)
        base = [float(v) for v in np.asarray(est._raw_predict_init(np.zeros((1, est.n_features_in_), np.float32))).ravel()]
    else:                                        # model init: sub-model (load rejects other estimators). With categorical columns,
        # init gets sklearn-encoded input, same as a sub-model getting values after outer step 1 (encode) (docs/IR.md section 2)
        if not clf and (_is_clf(init) or type(init).__name__ == "IsolationForest"):
            raise Unsupported("GB init: GB regression init must be a regression model (%s predict, used by GB, gives classes/outlier flags)"
                              % type(init).__name__)
        ln = "identity" if not clf else "multi_logit" if K > 1 else "half_logit" if expo else "logit"
        base = {"model": _sub(init, _names(est)), "link": ln}
        if ln == "multi_logit":                  # numpy sums in array order (docs/IR.md section 4.2). 2 rows: 1 row is both C- and F-contiguous
            with _serial(init):
                pp = np.asarray(init.predict_proba(np.zeros((2, est.n_features_in_), np.float32)))
            if not pp.flags.c_contiguous:        # column-major proba -> log mean and softmax sum of raw (same layout) both sequential
                base["sum"], rows = "sequential", False
    tr = _loss_transform(est, K, rows) if clf else None
    return _frame(est, trees, K, base, "sum", tr, L=L)


def _loss_transform(est, K, rows):
    """GB classification/HGB loss -> output transform (LOSS_TRANSFORM), None without one. rows: raw array row-major (pairwise softmax sum).
    Unknown loss: False."""
    kind = LOSS_TRANSFORM[type(est).__name__].get(est.loss, False) if isinstance(est.loss, str) else False
    if kind in ("logistic", "logistic2"):
        return ({"name": "softmax", **({"sum": "pairwise"} if rows else {})} if K > 1 else
                {"name": "sigmoid", "a": 2.0 if kind == "logistic2" else 1.0})
    return {"name": "exp"} if kind == "exp" else kind


def _hgb(est):
    """HistGradientBoostingRegressor/Classifier -> IR."""
    nf = est.n_features_in_
    known, fidx = est._bin_mapper.make_known_categories_bitsets()
    pre, L = getattr(est, "_preprocessor", None), _categories(est)   # preprocessor: transformed column -> original column, code -> IR code
    col = _hgb_cols(pre) if pre is not None else list(range(nf))
    raw = _cats(est, L)

    def tocat(f, cs):                            # tree codes of transformed column f -> IR codes
        return [raw[f][c] for c in cs if c < len(raw[f])]
    trees = []
    for it in est._predictors:
        for k, p in enumerate(it):
            nd = p.nodes
            leaf = nd["is_leaf"].astype(bool)
            ref = _ref(leaf)
            o = {"out": k, "slot": [], "test": [], "miss_left": [], "left": [], "right": [],
                 "leaf": [float(nd["value"][i]) for i in np.flatnonzero(leaf)]}
            for i in np.flatnonzero(~leaf):
                f, mgl, lr = int(nd["feature_idx"][i]), nd["missing_go_to_left"][i], (ref(nd["left"][i]), ref(nd["right"][i]))
                if nd["is_categorical"][i]:
                    _node(o, col[f], tocat(f, I.bitset(p.raw_left_cat_bitsets[nd["bitset_idx"][i]])), mgl, lr,
                          tocat(f, I.bitset(known[fidx[f]])))
                else:
                    _node(o, col[f], float(nd["num_threshold"][i]), mgl, lr)
            trees.append(o)
    K = len(est._predictors[0]) if est._predictors else est._baseline_prediction.size
    tr = _loss_transform(est, K, False)             # HGB raw is column-major: numpy sums classes sequentially
    return _frame(est, trees, K, [float(v) for v in np.asarray(est._baseline_prediction).ravel()], "sum", tr, "f64", L=L)


def load(est):
    """Trained sklearn estimator -> IR (dict). Unsupported if out of scope."""
    name = type(est).__name__
    if not hasattr(est, "n_features_in_"):
        raise Unsupported("%s: not a fitted sklearn estimator" % name)
    if name not in SUPPORTED:
        raise Unsupported("%s is not supported (docs/COMPATIBILITY.md section 1)" % name)
    return _LOADERS[name](est)


# estimator class name -> loader (docs/COMPATIBILITY.md section 1)
_LOADERS = {**{a + b: _forest for a in ("DecisionTree", "ExtraTree", "RandomForest", "ExtraTrees") for b in ("Regressor", "Classifier")},
            "BaggingRegressor": _bagging, "BaggingClassifier": _bagging, "AdaBoostRegressor": _adaboost, "AdaBoostClassifier": _adaboost,
            "IsolationForest": _iforest, "GradientBoostingRegressor": _gb, "GradientBoostingClassifier": _gb,
            "HistGradientBoostingRegressor": _hgb, "HistGradientBoostingClassifier": _hgb}
SUPPORTED = tuple(_LOADERS)                      # estimators load accepts


_UNSEEN = "\x00tree2c:unseen category"


def _input(est, m, X):
    """Test rows X (C input) -> sklearn input. Columns in meta.category_values: code c -> list[c], number outside the list -> unseen
    category, NaN -> NaN (missing). No such columns: X unchanged."""
    cv = m.get("meta", {}).get("category_values")
    if not cv:
        return X
    cols = {}
    for j, nm in enumerate(m["inputs"]):
        v = X[:, j]
        if nm not in cv:
            cols[nm] = v
            continue
        L = cv[nm]
        ok = np.isfinite(v) & (v == np.floor(v)) & (v >= 0) & (v < len(L))
        c = np.full(len(v), _UNSEEN, object)
        c[np.isnan(v)] = np.nan
        c[ok] = [L[int(k)] for k in v[ok]]
        cols[nm] = c
    if hasattr(est, "feature_names_in_"):
        import pandas as pd
        return pd.DataFrame(cols, columns=list(m["inputs"]))
    out = np.empty(X.shape, object)
    for j, nm in enumerate(m["inputs"]):
        out[:, j] = cols[nm]
    return out


def expected(est, m, X):
    """(margin or None, output) computed by sklearn. m: IR from load (maps coded categorical columns back to original values).
    Forests and Bagging (also inside GB init) run with n_jobs=1 (sum in tree order)."""
    n, X = len(X), _input(est, m, X)
    with _serial(est):
        clf = _is_clf(est)
        margin, nm = None, type(est).__name__
        if nm.startswith("HistGradient"):
            margin = est._raw_predict(X)                 # does its own input checks and categorical preprocessing
        elif nm.startswith("Gradient"):
            margin = est.decision_function(X) if clf else est.predict(X)   # GB regression predict = raw (identity)
        elif nm == "AdaBoostRegressor":                  # margin = per-tree predictions (before sklearn picks the median)
            Xv = est._check_X(X)                         # same input sklearn passes to the trees
            margin = np.array([e.predict(Xv) for e in est.estimators_]).T
        if margin is not None:
            margin = np.asarray(margin, np.float64).reshape(n, -1)
        if clf:
            out = est.predict_proba(X)
            out = np.concatenate([np.asarray(o) for o in out], 1) if isinstance(out, list) else np.asarray(out)
            if margin is not None and margin.shape[1] == 1:            # binary GB/HGB: IR output is the positive class probability only
                out = out[:, 1:]
        else:
            out = est.decision_function(X) if nm == "IsolationForest" else est.predict(X)
        return margin, np.asarray(out, np.float64).reshape(n, -1)
