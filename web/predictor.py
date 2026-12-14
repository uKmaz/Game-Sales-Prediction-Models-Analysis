"""Loads every model and turns (Year, Platform, Genre, Publisher) into sales predictions.

Vercel version: numpy only (no scikit-learn / PyTorch, which do not fit in a serverless
function). The models are read from web/bundle/models.npz, written by
tools/export_vercel_bundle.py from the original trained models, and evaluated with the
same formulas:
    Linear Regression   y = X @ W.T + b
    Decision Tree / RF  walk each tree (x[feature] <= threshold -> left), RF = mean of trees
    MLP                 standardise, then [Linear -> ReLU] x n -> Linear

The models were trained on log1p(sales). Every prediction is transformed back with
    sales = e^y - 1   (clipped at 0)
and Global sales = NA + EU + JP + Other.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE_DIR = Path(__file__).resolve().parent / "bundle"

# Display order + short descriptions of the models shown in the app
MODEL_INFO = {
    "lr_multi": {"label": "Linear Regression · multivariate", "short": "LR multivariate",
                 "desc": "One LinearRegression with 4 outputs (NA, EU, JP, Other)."},
    "lr_single": {"label": "Linear Regression · per-region ×4", "short": "LR per-region ×4",
                  "desc": "Four separate single-output LinearRegression models, one per region."},
    "dt": {"label": "Decision Tree · default", "short": "DT default",
           "desc": "DecisionTreeRegressor with default settings (multi-output, fully grown)."},
    "dt_tuned": {"label": "Decision Tree · tuned", "short": "DT tuned",
                 "desc": "DecisionTreeRegressor tuned with GridSearchCV (5-fold CV): max_depth, min_samples_leaf."},
    "rf": {"label": "Random Forest · default", "short": "RF default",
           "desc": "RandomForestRegressor, 100 trees, default settings (multi-output)."},
    "rf_tuned": {"label": "Random Forest · tuned", "short": "RF tuned",
                 "desc": "RandomForestRegressor, 100 trees, tuned with GridSearchCV (5-fold CV): "
                         "max_depth, min_samples_leaf, max_features."},
    "nn_baseline": {"label": "Neural Network · baseline MLP", "short": "MLP baseline",
                    "desc": "MLP 60→128→64→4, dropout 0.2, Adam lr=0.005, 100 epochs."},
    "nn_tuned": {"label": "Neural Network · tuned MLP", "short": "MLP tuned",
                 "desc": "Best MLP from a 16-combination grid search (validation R²)."},
}
REFERENCE_MODEL = "lr_global"
REFERENCE_INFO = {"label": "Linear Regression · direct Global (reference)", "short": "LR direct Global",
                  "desc": "Single-output LinearRegression trained on log1p(Global_Sales) directly; "
                          "shown only to compare against the sum of the regions."}

TREE_KEYS = ("dt", "dt_tuned", "rf", "rf_tuned")
NN_KEYS = ("nn_baseline", "nn_tuned")


def to_sales(y_log):
    """Inverse of log1p: sales (millions) = e^y - 1, clipped at 0."""
    return np.clip(np.expm1(y_log), 0, None)


class Forest:
    """A decision tree or random forest stored as flat node arrays (all trees concatenated)."""

    def __init__(self, z, key):
        self.left = z[f"{key}_left"].astype(np.int64)
        self.right = z[f"{key}_right"].astype(np.int64)
        self.feature = z[f"{key}_feature"].astype(np.int64)
        self.threshold = z[f"{key}_threshold"]
        self.value = z[f"{key}_value"]
        self.roots = z[f"{key}_roots"].astype(np.int64)

    def predict(self, X):
        # like scikit-learn: features as float32, compared with the float64 thresholds
        X = np.asarray(X, dtype=np.float32)
        node = np.tile(self.roots, (X.shape[0], 1))                 # (samples, trees)
        rows = np.arange(X.shape[0])[:, None]
        while True:
            inner = self.left[node] != -1
            if not inner.any():
                break
            go_left = X[rows, self.feature[node]] <= self.threshold[node]
            node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
        return self.value[node].mean(axis=1)                        # average over the trees


class MLP:
    """[Linear -> ReLU] x n -> Linear, in float32 like the PyTorch model (dropout is off at inference)."""

    def __init__(self, z, key, n_layers):
        self.layers = [(z[f"{key}_W{i}"], z[f"{key}_b{i}"]) for i in range(n_layers)]

    def predict(self, X_scaled):
        h = np.asarray(X_scaled, dtype=np.float32)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return h


class Predictor:
    def __init__(self):
        missing = [f for f in ("models.npz", "preprocess.json", "metrics.json", "nn_config.json",
                               "vgsales_processed.csv") if not (BUNDLE_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Model bundle not found in {BUNDLE_DIR}: {missing}. Run tools/export_vercel_bundle.py first.")

        self.pre = json.loads((BUNDLE_DIR / "preprocess.json").read_text())
        self.regions = self.pre["regions"]
        self.top_publishers = self.pre["top_publishers"]
        self.metrics = json.loads((BUNDLE_DIR / "metrics.json").read_text())
        self.nn_config = json.loads((BUNDLE_DIR / "nn_config.json").read_text())
        self._ohe_index = [{c: i for i, c in enumerate(cats)} for cats in self.pre["ohe_categories"]]

        with np.load(BUNDLE_DIR / "models.npz") as z:
            self.lr = {k: (z[f"{k}_W"], z[f"{k}_b"]) for k in ("lr_multi", "lr_single", "lr_global")}
            self.trees = {k: Forest(z, k) for k in TREE_KEYS}
            self.nn_mean, self.nn_scale = z["nn_scaler_mean"], z["nn_scaler_scale"]
            self.nets = {k: MLP(z, k, self.nn_config[k]["n_layers"]) for k in NN_KEYS}

        # show the tuned settings in the model descriptions
        for key, tuning in self.metrics.get("tree_tuning", {}).items():
            params = ", ".join(f"{k}={v}" for k, v in tuning["best_params"].items())
            info = MODEL_INFO[f"{key}_tuned"]
            info["desc"] = info["desc"].split(" Best:")[0] + f" Best: {params} (CV R² {tuning['cv_r2']:.3f})."

        self.games = pd.read_csv(BUNDLE_DIR / "vgsales_processed.csv", index_col="Id")
        self.games["name_lower"] = self.games["Name"].str.lower()

    # ------------------------------------------------------------------ features
    def publisher_group(self, publisher):
        return publisher if publisher in self.top_publishers else "Other"

    def build_features(self, rows):
        """rows: DataFrame with Year, Platform, Genre, Publisher -> (n, 60) feature matrix.

        Column order = Year, then the one-hot columns of Platform, Genre and Publisher_Top
        (same order as the original OneHotEncoder; unknown categories -> all zeros).
        """
        columns = [rows["Platform"].to_numpy(), rows["Genre"].to_numpy(),
                   [self.publisher_group(p) for p in rows["Publisher"]]]
        blocks = []
        for values, index in zip(columns, self._ohe_index):
            block = np.zeros((len(rows), len(index)))
            for r, v in enumerate(values):
                if v in index:
                    block[r, index[v]] = 1.0
            blocks.append(block)
        year = rows["Year"].to_numpy(dtype=float).reshape(-1, 1)
        return np.hstack([year] + blocks)

    # ------------------------------------------------------------------ predict
    def predict_log(self, X):
        """Raw model outputs in log1p space: {model_key: (n, 4)}, plus the reference (n,)."""
        out = {k: X @ self.lr[k][0].T + self.lr[k][1] for k in ("lr_multi", "lr_single")}
        for k, forest in self.trees.items():
            out[k] = forest.predict(X)
        X_scaled = (X - self.nn_mean) / self.nn_scale
        for k, net in self.nets.items():
            out[k] = net.predict(X_scaled)
        W, b = self.lr["lr_global"]
        ref = X @ W + b[0]
        return out, ref

    def predict_rows(self, rows):
        """Predictions for every row: list of {model_key: {...}} dicts."""
        X = self.build_features(rows)
        logs, ref = self.predict_log(X)
        results = []
        for i in range(len(rows)):
            per_model = {}
            for key in MODEL_INFO:
                y_log = np.asarray(logs[key][i], dtype=float)
                sales = to_sales(y_log)
                per_model[key] = {
                    "log": dict(zip(self.regions, y_log.tolist())),
                    "regions": dict(zip(self.regions, sales.tolist())),
                    "global": float(sales.sum()),
                }
            per_model[REFERENCE_MODEL] = {
                "log": {"Global": float(ref[i])},
                "regions": None,
                "global": float(to_sales(ref[i])),
            }
            results.append(per_model)
        return results

    # ------------------------------------------------------------------ games
    def game_record(self, game_id):
        g = self.games.loc[game_id]
        return {
            "id": int(game_id), "name": g["Name"], "platform": g["Platform"], "year": int(g["Year"]),
            "genre": g["Genre"], "publisher": g["Publisher"], "publisher_group": g["Publisher_Top"],
            "split": g["Split"], "rank": int(g["Rank"]),
            "actual": {"regions": {r: float(g[f"{r}_Sales"]) for r in self.regions},
                       "global": float(g["Global_Sales"])},
        }

    def search(self, query, limit=15):
        q = query.strip().lower()
        if not q:
            return []
        hits = self.games[self.games["name_lower"].str.contains(q, regex=False)]
        # names that start with the query first, then by sales rank
        hits = hits.assign(_starts=~hits["name_lower"].str.startswith(q)).sort_values(["_starts", "Rank"])
        return [self.game_record(i) for i in hits.index[:limit]]

    def sample_ids(self, n, split="test", seed=None):
        pool = self.games if split == "all" else self.games[self.games["Split"] == split]
        return pool.sample(n=min(n, len(pool)), random_state=seed).index.tolist()
