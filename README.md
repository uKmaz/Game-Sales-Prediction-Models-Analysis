# Video Game Sales – ML Project (CME4403)

Predicts the regional sales (NA, EU, JP, Other) of a video game from its **Year, Platform, Genre and Publisher**.
**Global sales = sum of the four regional predictions.** Includes a web app for the presentation.

## Project structure

```
ML_Project/
├── CME4403_2022510123_2023510067_Code.ipynb   # the full pipeline: EDA → preprocessing → models → saving
├── data/
│   ├── vgsales.csv                             # raw Kaggle dataset (downloaded by the notebook)
│   └── vgsales_processed.csv                   # cleaned data + train/test split (used by the web app)
├── models/                                     # saved models, preprocessing objects, metrics.json
├── web/
│   ├── app.py                                  # Flask server (API + page)
│   ├── predictor.py                            # loads the models, builds features, inverse transform
│   ├── templates/index.html
│   └── static/  css/ js/ plots/                # plots/ = every chart saved by the notebook
├── requirements.txt
├── run_app.bat                                 # double-click: opens the analysis dashboard
└── run_product.bat                             # double-click: opens the product page
```

## Setup (once, after cloning)

`.venv/` is not in the repository, so everyone creates their own environment:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name ml_project_venv --display-name "Python (ML_Project .venv)"
```

The trained models (`models/`), the data (`data/`) and the charts (`web/static/plots/`) are in the repository,
so the web app works right away. Re-running the notebook is only needed if you change the models.

## 1. Train the models (run the notebook)

Open the notebook in VS Code / Jupyter with the **"Python (ML_Project .venv)"** kernel and choose *Run All*, or run it from the command line:

```bat
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace CME4403_2022510123_2023510067_Code.ipynb
```

Section 12 of the notebook writes everything the web app needs to `models/`, `data/` and `web/static/plots/`.

A full run takes about 10 minutes on a CPU. Two slow steps are skipped by default:

| Flag | Section | Default behaviour | Set to `True` to… |
|------|---------|-------------------|-------------------|
| `RUN_GRID_SEARCH` | 10.7 | uses the results of our earlier full grid search (Google Colab) and trains only the best combination | try all 16 neural-network combinations (~20 extra minutes) |
| `RUN_NN_CV` | 11.2 | loads the neural networks' 5-fold CV results from `models/cv_nn.json` | recompute them (~15 extra minutes) |

The models included: Linear Regression (multivariate and per-region), Decision Tree and Random Forest (each default and
tuned with `GridSearchCV`, 5-fold CV), and two neural networks (baseline and grid-search tuned). Section 11 compares them on the
test set, with 5-fold cross-validation and with feature importance.

## 2. Start the web app

Double-click **`run_product.bat`** (product page) or **`run_app.bat`** (analysis dashboard), or:

```bat
.venv\Scripts\python web\app.py
```

The same server serves two pages:

| Page | URL | What it is for |
|------|-----|----------------|
| **Product** | <http://127.0.0.1:5000/product> | Retro late-90s style page. **Forecast-O-Matic**: enter year, platform, genre and publisher (optional title for the box art) → worldwide forecast with a regional breakdown and every model's forecast, **ranked from the most accurate model to the least accurate** (test-set Global R², log scale). **Game Library**: real games (best sellers, random test games, search) with generated box art, real sales vs forecast; click a box for its data sheet with every model per region. Real covers are optional: put `<id>.jpg` or `<name-slug>.jpg` (e.g. `wii-sports.jpg`) in `web/static/posters/`. `/product#demo` opens with a forecast already shown. |
| **Analysis dashboard** | <http://127.0.0.1:5000/> | The presentation tool described below |

### Analysis dashboard

| Tab | What it does |
|-----|--------------|
| 1 · Overview | Dataset size, the pipeline, the formulas, and the best model for each metric |
| 2 · Predict | Enter an input, or search / pick a random **real game**. Shows the prediction of **every model** next to the **actual** sales, and the step-by-step inverse transform for each model |
| 3 · Multivariate vs Per-region | Multivariate LR vs 4 separate LRs (and a direct-Global reference model): metrics, size of the difference, live comparison |
| 4 · Models | Sortable leaderboard, metric charts, model descriptions, 5-fold cross-validation table, neural network grid-search results |
| 5 · Batch test | Runs all models on 10–250 random games (test / train set) and compares them with the real values |
| 6 · Charts | Every chart from the notebook. Press a button to open it, or start a slideshow (← → Esc) |

Keyboard shortcuts: **1–6** switch tabs.

## The formulas

The targets were transformed with `log1p` (section 7.1), so every model predicts in log space:

```
target            ỹ = ln(1 + y)
back to millions  ŷ = e^(ŷ_log) − 1          (negative values clipped to 0)
Global            Ĝ = ŷ_NA + ŷ_EU + ŷ_JP + ŷ_Other
MLP inputs only   x′ = (x − μ) / σ            (StandardScaler fitted on the training set)
```

## Note: multivariate vs per-region Linear Regression

Least squares gives `B = (XᵀX)⁻¹XᵀY`. Column *j* of `B` depends only on column *j* of `Y`, so one multivariate
LinearRegression and four separate LinearRegressions learn **the same coefficients** and give **the same predictions**.
The two only differ by floating-point rounding (about 1e-15), as tab 3 shows. Models that share parameters between the outputs
(Random Forest splits, the neural network's hidden layers) are where "together" vs "separately" can give different results.
