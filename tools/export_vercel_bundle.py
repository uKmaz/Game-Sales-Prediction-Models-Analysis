"""Export the trained models into a numpy-only bundle for the Vercel deployment.

Vercel's Python functions are limited to 250 MB, and PyTorch alone is larger than that,
so the deployed site cannot load the .pt / .joblib files directly. This script converts
every model into plain numpy arrays (web/bundle/models.npz); web/predictor.py then runs the
exact same computations with numpy only:

  - Linear Regression  -> coefficients + intercepts            (y = X @ W.T + b)
  - Decision Tree / RF -> node arrays (children, feature, threshold, leaf values)
  - MLP                -> StandardScaler mean/scale + Linear layer weights (ReLU between)

Run it from a checkout that has the full training environment (torch, scikit-learn) and the
original models/ and data/ folders, e.g. from the master branch:

    git checkout master -- models data
    .venv/Scripts/python tools/export_vercel_bundle.py
    git rm -r --cached models data -q; rm -rf models data      # keep the vercel branch slim
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_MODELS = ROOT / "models"
SRC_DATA = ROOT / "data"
OUT = ROOT / "web" / "bundle"


def tree_arrays(estimators):
    """Concatenate the node arrays of one or more fitted sklearn trees (child ids made global)."""
    left, right, feature, threshold, value, roots = [], [], [], [], [], []
    offset = 0
    for est in estimators:
        t = est.tree_
        l, r = t.children_left.astype(np.int64), t.children_right.astype(np.int64)
        left.append(np.where(l == -1, -1, l + offset))
        right.append(np.where(r == -1, -1, r + offset))
        feature.append(t.feature.astype(np.int64))
        threshold.append(t.threshold.astype(np.float64))
        value.append(t.value[:, :, 0].astype(np.float64))          # (nodes, 4 outputs)
        roots.append(offset)
        offset += t.node_count
    return {
        "left": np.concatenate(left).astype(np.int32),
        "right": np.concatenate(right).astype(np.int32),
        "feature": np.concatenate(feature).astype(np.int16),
        "threshold": np.concatenate(threshold),
        "value": np.concatenate(value),
        "roots": np.array(roots, dtype=np.int32),
    }


def main():
    if not (SRC_MODELS / "preprocess.joblib").exists():
        sys.exit(f"{SRC_MODELS} not found: check out models/ and data/ from master first (see docstring).")
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {}

    # ---- preprocessing (one-hot categories in the encoder's own column order)
    pre = joblib.load(SRC_MODELS / "preprocess.joblib")
    ohe = pre["ohe"]
    categories = [list(map(str, c)) for c in ohe.categories_]
    expected = ["Year"] + list(ohe.get_feature_names_out())
    assert list(pre["feature_names"]) == expected, "feature order differs from the encoder"
    preprocess = {k: pre[k] for k in ("top_publishers", "feature_names", "regions", "platforms", "genres")}
    preprocess.update({k: int(pre[k]) for k in ("year_min", "year_max", "year_median")})
    preprocess["ohe_columns"] = ["Platform", "Genre", "Publisher_Top"]
    preprocess["ohe_categories"] = categories
    preprocess = json.loads(json.dumps(preprocess, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    # ---- linear regressions
    regions = pre["regions"]
    lr_multi = joblib.load(SRC_MODELS / "lr_multi.joblib")
    arrays["lr_multi_W"], arrays["lr_multi_b"] = lr_multi.coef_, np.atleast_1d(lr_multi.intercept_)
    lr_single = joblib.load(SRC_MODELS / "lr_single.joblib")
    arrays["lr_single_W"] = np.vstack([np.ravel(lr_single[r].coef_) for r in regions])
    arrays["lr_single_b"] = np.array([float(np.ravel([lr_single[r].intercept_])[0]) for r in regions])
    lr_global = joblib.load(SRC_MODELS / "lr_global.joblib")
    arrays["lr_global_W"] = np.ravel(lr_global.coef_)
    arrays["lr_global_b"] = np.array([float(np.ravel([lr_global.intercept_])[0])])

    # ---- trees
    for key, fname in [("dt", "decision_tree"), ("dt_tuned", "decision_tree_tuned"),
                       ("rf", "random_forest"), ("rf_tuned", "random_forest_tuned")]:
        model = joblib.load(SRC_MODELS / f"{fname}.joblib")
        for name, arr in tree_arrays(getattr(model, "estimators_", [model])).items():
            arrays[f"{key}_{name}"] = arr

    # ---- neural networks
    scaler = joblib.load(SRC_MODELS / "nn_scaler.joblib")
    arrays["nn_scaler_mean"], arrays["nn_scaler_scale"] = scaler.mean_, scaler.scale_
    cfg = json.loads((SRC_MODELS / "nn_config.json").read_text())
    for key in ("nn_baseline", "nn_tuned"):
        sd = torch.load(SRC_MODELS / f"{key}.pt", map_location="cpu")
        layer_ids = sorted({int(k.split(".")[1]) for k in sd})        # model.<i>.weight
        for j, i in enumerate(layer_ids):
            arrays[f"{key}_W{j}"] = sd[f"model.{i}.weight"].numpy().astype(np.float32)
            arrays[f"{key}_b{j}"] = sd[f"model.{i}.bias"].numpy().astype(np.float32)
        cfg[key]["n_layers"] = len(layer_ids)

    np.savez_compressed(OUT / "models.npz", **arrays)
    (OUT / "preprocess.json").write_text(json.dumps(preprocess, indent=1))
    (OUT / "nn_config.json").write_text(json.dumps(cfg, indent=2))
    shutil.copy(SRC_MODELS / "metrics.json", OUT / "metrics.json")
    shutil.copy(SRC_DATA / "vgsales_processed.csv", OUT / "vgsales_processed.csv")
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e6
    print(f"Bundle written to {OUT} ({size:.1f} MB): {', '.join(sorted(f.name for f in OUT.iterdir()))}")


if __name__ == "__main__":
    main()
