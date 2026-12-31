"""tree2c: converts trained tree models (XGBoost, LightGBM, scikit-learn) into an optimized C header (C99, C++) and checks it is bit-identical to the original.

    import tree2c
    tree2c.build("model.json", "out/gbm_model.h", name="gbm", data="rows.parquet", feature_names="@cols.json")
    tree2c.export(sklearn_estimator, "model.tree2c.json", data=rows)  # sklearn -> tree2c JSON (then build)

CLI: python -m tree2c {build,check,info,export} ...   (docs/USAGE.md)
Structure: original -> front end (from_xgboost, from_lightgbm, from_sklearn) -> IR (ir.py, docs/IR.md) -> back end (engine.py, layouts.py) -> C header.
"""
from .build import BuildError, build, check, export
from .ir import IRError, Unsupported

__all__ = ["build", "check", "export", "BuildError", "IRError", "Unsupported"]

__version__ = "1.1.0"
