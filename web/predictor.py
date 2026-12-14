"""Loads every saved model and turns (Year, Platform, Genre, Publisher) into sales predictions.

The models were trained on log1p(sales). Every prediction is transformed back with
    sales = e^y - 1   (clipped at 0)
and Global sales = NA + EU + JP + Other.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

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


class SalesMLP(nn.Module):
    """Same architecture as in the notebook: [Linear -> ReLU -> Dropout] x n -> Linear."""

    def __init__(self, input_dim, hidden_layers, output_dim, dropout_p):
        super().__init__()
        layers, prev_dim = [], input_dim
        for h_dim in hidden_layers:
            layers += [nn.Linear(prev_dim, h_dim), nn.ReLU(), nn.Dropout(dropout_p)]
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def to_sales(y_log):
    """Inverse of log1p: sales (millions) = e^y - 1, clipped at 0."""
    return np.clip(np.expm1(y_log), 0, None)


class Predictor:
    def __init__(self):
        missing = [f for f in ("preprocess.joblib", "metrics.json") if not (MODELS_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Model files not found in {MODELS_DIR}: {missing}. "
                "Run the notebook first (section 12 saves the models).")

        self.pre = joblib.load(MODELS_DIR / "preprocess.joblib")
        self.regions = self.pre["regions"]
        self.top_publishers = self.pre["top_publishers"]
        self.metrics = json.loads((MODELS_DIR / "metrics.json").read_text())

        self.lr_multi = joblib.load(MODELS_DIR / "lr_multi.joblib")
        self.lr_single = joblib.load(MODELS_DIR / "lr_single.joblib")
        self.lr_global = joblib.load(MODELS_DIR / "lr_global.joblib")
        self.dt = joblib.load(MODELS_DIR / "decision_tree.joblib")
        self.rf = joblib.load(MODELS_DIR / "random_forest.joblib")
        self.dt_tuned = joblib.load(MODELS_DIR / "decision_tree_tuned.joblib")
        self.rf_tuned = joblib.load(MODELS_DIR / "random_forest_tuned.joblib")
        for forest in (self.rf, self.rf_tuned):
            forest.n_jobs = 1  # small batches: avoid thread start-up cost

        # show the tuned settings in the model descriptions
        for key, tuning in self.metrics.get("tree_tuning", {}).items():
            params = ", ".join(f"{k}={v}" for k, v in tuning["best_params"].items())
            info = MODEL_INFO[f"{key}_tuned"]
            info["desc"] = info["desc"].split(" Best:")[0] + f" Best: {params} (CV R² {tuning['cv_r2']:.3f})."

        self.nn_scaler = joblib.load(MODELS_DIR / "nn_scaler.joblib")
        cfg = json.loads((MODELS_DIR / "nn_config.json").read_text())
        self.nn_config = cfg
        self.nets = {}
        for key in ("nn_baseline", "nn_tuned"):
            net = SalesMLP(cfg["input_dim"], cfg[key]["hidden_layers"], cfg["output_dim"], cfg[key]["dropout"])
            net.load_state_dict(torch.load(MODELS_DIR / f"{key}.pt", map_location="cpu"))
            net.eval()
            self.nets[key] = net

        self.games = pd.read_csv(DATA_DIR / "vgsales_processed.csv", index_col="Id")
        self.games["name_lower"] = self.games["Name"].str.lower()

    # ------------------------------------------------------------------ features
    def publisher_group(self, publisher):
        return publisher if publisher in self.top_publishers else "Other"

    def build_features(self, rows):
        """rows: DataFrame with Year, Platform, Genre, Publisher -> (n, 60) feature matrix."""
        cat = pd.DataFrame({
            "Platform": rows["Platform"].to_numpy(),
            "Genre": rows["Genre"].to_numpy(),
            "Publisher_Top": [self.publisher_group(p) for p in rows["Publisher"]],
        })
        ohe = self.pre["ohe"].transform(cat)
        year = rows["Year"].to_numpy(dtype=float).reshape(-1, 1)
        return np.hstack([year, ohe])

    # ------------------------------------------------------------------ predict
    def predict_log(self, X):
        """Raw model outputs in log1p space: {model_key: (n, 4)}, plus the reference (n,)."""
        out = {
            "lr_multi": self.lr_multi.predict(X),
            "lr_single": np.column_stack([self.lr_single[r].predict(X) for r in self.regions]),
            "dt": self.dt.predict(X),
            "dt_tuned": self.dt_tuned.predict(X),
            "rf": self.rf.predict(X),
            "rf_tuned": self.rf_tuned.predict(X),
        }
        X_scaled = torch.tensor(self.nn_scaler.transform(X), dtype=torch.float32)
        with torch.no_grad():
            for key, net in self.nets.items():
                out[key] = net(X_scaled).numpy()
        ref = self.lr_global.predict(X)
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
