# Video Game Sales – ML Project (CME4403) · Vercel deployment branch

This **`vercel`** branch contains **only the website** (product page + analysis dashboard), ready to deploy on
[Vercel](https://vercel.com). The notebook, the raw data and the original model files are on **`master`**.

The site works exactly like the local version on `master`. The only difference is how the models run:
Vercel's Python functions are limited to 250 MB and PyTorch alone is larger, so the trained models were exported to
plain numpy arrays (`web/bundle/models.npz`) and are evaluated with numpy. The predictions are the same as with the original
scikit-learn / PyTorch models: identical for Linear Regression, Decision Trees and Random Forests, and within
float32 rounding (< 1e-6 on the log scale) for the neural networks (checked on all 16,598 games).

## Structure

```
├── api/index.py               # Vercel entry point: imports the Flask app from web/
├── vercel.json                # routes every request to api/index.py, bundles web/
├── requirements.txt           # flask, numpy, pandas (no scikit-learn / torch)
├── .python-version            # Python 3.12
├── tools/export_vercel_bundle.py   # rebuilds web/bundle/ from master's models/ (not deployed)
└── web/
    ├── app.py                 # Flask server (API + pages), same as on master
    ├── predictor.py           # numpy-only predictor (same interface as master's)
    ├── bundle/                # models.npz, preprocess.json, metrics.json, nn_config.json, vgsales_processed.csv
    ├── templates/             # product.html, index.html
    └── static/                # css/ js/ plots/
```

## Deploy on Vercel

1. Push this branch: `git push -u origin vercel`
2. On vercel.com: **Add New… → Project**, import the GitHub repository.
3. Framework preset: **Other**. Leave the build and output settings empty (`vercel.json` configures everything).
4. After the project is created: **Settings → Git → Production Branch** = `vercel` (or deploy the branch as a preview).
5. Deploy. The pages are at `https://<project>.vercel.app/product` (product page) and `/` (analysis dashboard).

Or with the CLI from this branch: `npm i -g vercel`, then `vercel` (preview) / `vercel --prod`.

The first request after a while takes a few seconds (cold start: loading pandas and the 23 MB model bundle).

## Run locally

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python web\app.py
```

Open <http://127.0.0.1:5000/product> and <http://127.0.0.1:5000/>.

## Updating the models

If the notebook on `master` is re-run, rebuild the bundle (needs the full training environment from `master`'s README):

```bat
git checkout master -- models data
.venv\Scripts\python tools\export_vercel_bundle.py
git rm -r -q --cached models data
rmdir /s /q models data
```

Also copy any changed charts from `master`: `git checkout master -- web/static/plots`.

## The formulas

```
target            ỹ = ln(1 + y)
back to millions  ŷ = e^(ŷ_log) − 1          (negative values clipped to 0)
Global            Ĝ = ŷ_NA + ŷ_EU + ŷ_JP + ŷ_Other
MLP inputs only   x′ = (x − μ) / σ            (StandardScaler fitted on the training set)
```
