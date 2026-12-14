# Project information for writing the report

**Course:** CME4403 – Machine Learning · **Student IDs:** 2022510123, 2023510067
**Notebook:** `CME4403_2022510123_2023510067_Code.ipynb` (Python 3.12, scikit-learn 1.10, PyTorch 2.15 CPU)

> **Instructions for the writer (Claude):** every number in this file comes from the final, executed notebook (`SEED = 42`, fully reproducible). Use these numbers exactly and do not invent new ones. If the report template asks for something that is not here, say that it is missing; do not guess. Figures are PNG files in `web/static/plots/` (list in section 13). Section 16 suggests how the content maps onto a typical report structure.

---

## 1. Problem definition

* **Task:** supervised **regression** (multi-output).
* **Goal:** predict how many copies (millions) a video game sells in each of 4 regions (**NA** = North America, **EU** = Europe, **JP** = Japan, **Other** = rest of the world) from four facts known *before release*: **Year, Platform, Genre, Publisher**.
* **Global sales** are not predicted directly. They are the **sum of the four regional predictions** (justified in 3.3: in the data Global = NA + EU + JP + Other within 0.02 M rounding).
* **Research questions answered:**
  1. Which algorithm predicts sales best? (Linear Regression, Decision Tree, Random Forest, Neural Network)
  2. Does a **multivariate** Linear Regression (one model, 4 outputs) differ from **4 separate single-output** regressions? (Answer: no, mathematically identical; see 7.2.)
  3. Is "sum of regional predictions" worse than predicting Global directly? (Answer: practically the same.)
  4. How much does hyper-parameter tuning help? (Answer: a lot, for every model family.)
  5. Which inputs drive sales? (Answer: publisher, then platform.)
* **Why it is useful:** a publisher could estimate the market potential of a planned game per region (for example how big the Japanese market is for an RPG).

## 2. Dataset

* **Source:** Kaggle "Video Game Sales" by gregorut: https://www.kaggle.com/datasets/gregorut/videogamesales (scraped from VGChartz; games with sales > 100,000 copies). Downloaded with `kagglehub`; a local copy is stored in `data/vgsales.csv`.
* **Size:** **16,598 rows × 11 columns.** Each row = one game on one platform (the same game on PS3 and X360 = 2 rows).
* **Columns:** `Rank` (by global sales), `Name`, `Platform`, `Year`, `Genre`, `Publisher`, `NA_Sales`, `EU_Sales`, `JP_Sales`, `Other_Sales`, `Global_Sales` (all sales in millions of copies).
* **Cardinality:** 11,493 unique names (5,105 repeated names = multi-platform releases), **31 platforms**, **12 genres**, **578 publishers**, 39 distinct years (1980–2020).
* **Platforms (31):** 2600, 3DO, 3DS, DC, DS, GB, GBA, GC, GEN, GG, N64, NES, NG, PC, PCFX, PS, PS2, PS3, PS4, PSP, PSV, SAT, SCD, SNES, TG16, WS, Wii, WiiU, X360, XB, XOne.
* **Genres (12):** Action, Adventure, Fighting, Misc, Platform, Puzzle, Racing, Role-Playing, Shooter, Simulation, Sports, Strategy.
* **Most frequent:** platform DS (2,163 games), genre Action (3,316), publisher Electronic Arts (1,351), name "Need for Speed: Most Wanted" (12 rows).

### Summary statistics (raw data)

| | Year | NA | EU | JP | Other | Global |
|---|---|---|---|---|---|---|
| count | 16,327 | 16,598 | 16,598 | 16,598 | 16,598 | 16,598 |
| mean | 2006.41 | 0.265 | 0.147 | 0.078 | 0.048 | 0.537 |
| std | 5.83 | 0.817 | 0.505 | 0.309 | 0.189 | 1.555 |
| min | 1980 | 0 | 0 | 0 | 0 | 0.01 |
| median | 2007 | 0.08 | 0.02 | 0.00 | 0.01 | 0.17 |
| max | 2020 | 41.49 | 29.02 | 10.22 | 10.57 | 82.74 |

* Mean Global 0.54 M vs median 0.17 M → strongly **right-skewed**.
* Share of zero values: NA 27.1%, EU 34.5%, **JP 63.0%**, Other 39.0%, Global 0%.
* Top 10 best sellers: Wii Sports (82.74 M, Wii, 2006), Super Mario Bros. (40.24, NES, 1985), Mario Kart Wii (35.82), Wii Sports Resort (33.00), Pokemon Red/Blue (31.37, GB, 1996), Tetris (30.26, GB, 1989), New Super Mario Bros. (30.01, DS), Wii Play (29.02), New Super Mario Bros. Wii (28.62), Duck Hunt (28.31, NES, 1984). All are Nintendo platforms; all are real, not errors.

## 3. Data quality and preprocessing

### 3.1 Data-quality checks
* **Duplicate rows:** 0.
* **Missing values:** `Year` 271 (1.63%), `Publisher` 58 (0.35%), others 0.
* **Incomplete recent years:** 2016 has 344 games, 2017 only 3, 2020 only 1 → data collection ended in 2016.
* **Consistency:** |NA+EU+JP+Other − Global| has mean 0.0027, max 0.02 M (rounding); 0 rows differ by > 0.1. → **Global can be computed as the sum of the regions.**

### 3.2 Missing values
* `Year` → filled with the **median (2007)** using `SimpleImputer(strategy="median")` (robust to extremes; side effect: a small bump of 271 games at 2007).
* `Publisher` → filled with the label **"Unknown"** (keeps rows that have valid sales). "Unknown" then has 261 games (58 filled + existing "Unknown" labels) and is one of the top-15 publisher groups.

### 3.3 Sampling (technique demonstration)
* **Simple random sample:** 1,000 games (used only for the pairplot).
* **Stratified sample (10%, by Genre):** keeps the genre shares almost exactly (e.g. Misc 10.48% → 10.49%; random sample drifts to 8.8%).

### 3.4 Distribution, skewness, kurtosis
* Skewness: NA 18.8, EU 18.9, JP 11.2, Other 24.2, Global 17.4; Year −1.0.
* Kurtosis: NA 649, EU 756, JP 194, Other 1,025, Global 604 (normal = 0).
* After `log1p` the histogram is close to a bell curve and the Q-Q plot is much closer to the line → **models are trained on log1p(sales).**

### 3.5 Correlation (numeric columns)
* Global vs NA 0.94, vs EU 0.90, vs JP 0.61. Year vs Global −0.07 (almost none).
* These are correlations between *targets*. Using regional sales as inputs would be **data leakage**, so the inputs are only Year, Platform, Genre and Publisher.

### 3.6 Visual EDA findings
* Most games are from 2000–2015, peak 2007–2009. Action and Sports are the largest genres; DS and PS2 the largest platforms.
* Total sales peak in **2007 (711 M copies)** and decline after 2009 (2016 incomplete).
* **PS2 has the highest total sales (1,256 M)**, followed by X360, PS3, Wii, DS.
* Regional share by genre: **NA is the largest market in every genre except Role-Playing, where Japan has the largest share (38%)**. Japan also buys relatively many Strategy (28%) and Puzzle (23%) games and very few Shooters (4%). → Genre/platform carry regional information, which supports separate outputs per region.

### 3.7 Outliers (IQR rule, [Q1 − 1.5·IQR, Q3 + 1.5·IQR])

| Column | Outliers (raw) | % | Outliers after log1p |
|---|---|---|---|
| NA_Sales | 1,681 | 10.1 | 1,397 |
| EU_Sales | 2,081 | 12.5 | 1,968 |
| JP_Sales | 2,425 | 14.6 | 2,425 |
| Other_Sales | 1,665 | 10.0 | 1,665 |
| Global_Sales | 1,893 | 11.4 | 1,379 |

* JP has 63% zeros → Q1 = 0, IQR tiny → the IQR rule is unreliable for zero-heavy columns (JP and Other do not change after log).
* The largest outliers are real blockbusters → **kept**; their influence is reduced by the log transformation instead of deletion.

### 3.8 Transformations
* **Log:** `y_log = log1p(y) = ln(1 + y)` (keeps zeros valid: log1p(0) = 0). Inverse: **`y = e^ŷ − 1`** (`np.expm1`, clipped at 0).
* **Winsorizing** (cap at 99th percentile, `_capped` columns): shown as an alternative; not used by the models.
* **Min-Max scaling** of Year (`Year_scaled`): shown as a technique. Linear/tree models do not need scaling; the neural network uses its own `StandardScaler` on all 60 inputs.
* **Binning** (exploration only, not model inputs):
  * Equal width (5 bins of Year): 1980–88: 188, 1988–96: 780, 1996–2004: 4,204, 2004–12: 9,336, 2012–20: 2,090 (very uneven).
  * Equal frequency (5 quantile bins): ≤2002: 3,634, 2002–06: 3,487, 2006–08: 2,901, 2008–11: 3,829, 2011–20: 2,747.
  * Custom `Sales_Level` of Global: Low < 0.1 M: 6,181; Medium 0.1–0.5: 6,470; High 0.5–2: 3,101; Blockbuster > 2 M: 846.
* **Under/over-sampling** (demonstration on Genre and Sales_Level, function `balance_classes`):
  * Genre: undersampled to 12 × 582 = 6,984 rows; oversampled to 12 × 3,316 = 39,792 rows.
  * Sales_Level: undersampled to 4 × 846 = 3,384; oversampled to 4 × 6,470 = 25,880.
  * Not used for training: re-sampling would distort the real sales distribution that a regression model should learn.

### 3.9 Encoding
* **One-hot encoding** (`OneHotEncoder(handle_unknown="ignore")`) of Platform (31), Genre (12) and **Publisher_Top** (16).
* **Publisher_Top:** the 15 largest publishers are kept, all others become "Other" (**41.3% of games**). Reason: 578 publishers would create 578 sparse columns with very few games each.
  * Top 15 (game counts): Electronic Arts 1,351; Activision 975; Namco Bandai Games 932; Ubisoft 921; Konami Digital Entertainment 832; THQ 715; Nintendo 703; Sony Computer Entertainment 683; Sega 639; Take-Two Interactive 413; Capcom 381; Atari 363; Tecmo Koei 338; Unknown 261; Square Enix 233.
* **Feature matrix:** `Year` (raw integer) + 59 one-hot columns = **60 features**.
* **Targets:** 4 columns `log1p(NA_Sales)`, `log1p(EU_Sales)`, `log1p(JP_Sales)`, `log1p(Other_Sales)`.

### 3.10 Train/test split
* `train_test_split(test_size=0.2, random_state=42)` → **13,278 train / 3,320 test**.
* The test set is used **only once per model** for the final evaluation. All hyper-parameter tuning uses the training set only (CV or a validation split).
* Train mean Global 0.529 M, test mean 0.572 M; median 0.17 M in both.

## 4. Evaluation methodology

* **Every model is evaluated by the same function `evaluate()`:**
  1. log-space metrics (what the models optimize): **MSE** and **R²** averaged over the 4 regional log targets, plus R² per region;
  2. predictions converted back: **ŷ_r = e^(ŷ_log,r) − 1** (clipped at 0);
  3. **Global = ŷ_NA + ŷ_EU + ŷ_JP + ŷ_Other**;
  4. real-scale metrics: MAE per region, and **Global MAE, Global RMSE, Global R²** (millions), plus **Global R² in log space** (`R²(log1p(actual), log1p(predicted))`).
* **Why also log-space Global R²:** raw-scale R² is dominated by a few blockbusters (Wii Sports 82.7 M); the log version is the fairest single summary. **The product page ranks models by Global R² (log).**
* Accuracy/recall are classification metrics and are not used; regression metrics MSE, MAE, RMSE, R² are used.
* **R² interpretation:** 1 = perfect, 0 = as good as always predicting the mean, < 0 = worse than the mean.
* **5-fold cross-validation** (section 9): `KFold(n_splits=5, shuffle=True, random_state=42)` on the **training set**; mean ± std over folds.

Formulas:
* MSE = (1/n) Σ (y − ŷ)², MAE = (1/n) Σ |y − ŷ|, RMSE = √MSE, R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)².
* Inverse transform: ŷ = e^ŷ_log − 1.

## 5. Models (8 + 1 reference)

| Key | Model | Settings |
|---|---|---|
| lr_multi | Linear Regression, multivariate | one `LinearRegression`, 4 outputs: ŷ = XB + b, B is 60×4 |
| lr_single | Linear Regression, per-region ×4 | 4 separate single-output `LinearRegression` models, results summed |
| lr_global | **Reference only:** Linear Regression on log1p(Global_Sales) directly | single output |
| dt | Decision Tree, default | `DecisionTreeRegressor(random_state=42)`, multi-output, fully grown |
| dt_tuned | Decision Tree, tuned | GridSearchCV best: `max_depth=None, min_samples_leaf=20` |
| rf | Random Forest, default | `RandomForestRegressor(random_state=42)`, 100 trees, max_features=1.0 |
| rf_tuned | Random Forest, tuned | GridSearchCV best: `max_depth=None, min_samples_leaf=5, max_features=0.33`, 100 trees |
| nn_baseline | MLP, baseline (PyTorch) | 60 → 128 → 64 → 4, ReLU, dropout 0.2, Adam lr 0.005, MSE loss, batch 64, 100 epochs |
| nn_tuned | MLP, tuned by grid search | 60 → 256 → 128 → 4, ReLU, dropout 0.1, Adam lr 0.001, weight decay 1e-4, batch 64, 40 epochs |

* MLP architecture class `SalesMLP`: [Linear → ReLU → Dropout] × hidden layers → Linear. Inputs standardized with `StandardScaler` (x' = (x − μ)/σ), fitted on training data only. The MLP needs scaling because Year ≈ 2000 vs one-hot 0/1.
* Other algorithms considered but not used: Polynomial, Ridge, Lasso, Elastic Net, Gradient Boosting (XGBoost / LightGBM / CatBoost), SVR, KNN.

## 6. Hyper-parameter tuning

### 6.1 Decision Tree (GridSearchCV, 5-fold CV on training set, scoring R² log)
* Grid: `max_depth` ∈ {4, 6, 8, 10, 12, 15, None} × `min_samples_leaf` ∈ {1, 5, 10, 20, 50, 100} → **42 combinations × 5 folds**.
* **Best: max_depth=None, min_samples_leaf=20, mean CV R² 0.2018.**
* Mean CV R² heatmap (rows = min_samples_leaf, columns = max_depth):

| leaf \ depth | 4 | 6 | 8 | 10 | 12 | 15 | None |
|---|---|---|---|---|---|---|---|
| 1 | 0.096 | 0.098 | 0.093 | 0.046 | 0.002 | −0.046 | −0.148 |
| 5 | 0.100 | 0.125 | 0.147 | 0.147 | 0.157 | 0.160 | 0.158 |
| 10 | 0.101 | 0.131 | 0.147 | 0.159 | 0.166 | 0.174 | 0.183 |
| 20 | 0.111 | 0.138 | 0.159 | 0.173 | 0.181 | 0.193 | **0.202** |
| 50 | 0.114 | 0.140 | 0.160 | 0.168 | 0.176 | 0.185 | 0.192 |
| 100 | 0.112 | 0.131 | 0.142 | 0.148 | 0.155 | 0.161 | 0.166 |

* Interpretation: with 1 game per leaf, deeper trees get worse (overfitting, down to −0.148). The minimum leaf size is the key regulariser; depth then helps. Too large leaves (100) underfit.

### 6.2 Random Forest (GridSearchCV, 5-fold CV)
* Grid: `max_depth` ∈ {12, None} × `min_samples_leaf` ∈ {1, 5, 10, 20} × `max_features` ∈ {1.0, 0.33} → **16 combinations × 5 folds = 80 forests** (100 trees each).
* **Best: max_depth=None, min_samples_leaf=5, max_features=0.33, mean CV R² 0.2542.**
* Top 5 combinations:

| max_depth | min_samples_leaf | max_features | mean CV R² | std |
|---|---|---|---|---|
| None | 5 | 0.33 | 0.2542 | 0.0160 |
| None | 10 | 0.33 | 0.2472 | 0.0097 |
| None | 10 | 1.00 | 0.2408 | 0.0158 |
| None | 5 | 1.00 | 0.2359 | 0.0234 |
| 12 | 5 | 0.33 | 0.2293 | 0.0142 |

* Interpretation: unlimited depth is best when leaves are not tiny; `max_features=0.33` beats 1.0 at the same leaf size (more diverse trees → better average). The tuned forest is also ~4× smaller on disk (7.3 MB vs 27.9 MB).
* 0.33 was the smallest `max_features` tried; smaller values could be explored (future work).

### 6.3 Neural network (grid search with validation split)
* Validation: 15% of the **training** data (`train_test_split(test_size=0.15, random_state=42)` on the scaled training set). Test set not used.
* Grid: learning rate {0.001, 0.005} × hidden layers {[128, 64], [256, 128]} × dropout {0.1, 0.3} × weight decay {1e-5, 1e-4} → **16 combinations, 40 epochs each**.
* The full grid search (~20 min on CPU) was run earlier in Google Colab. The notebook uses those stored results by default (`RUN_GRID_SEARCH = False`) and retrains only the best combination. Set the flag to `True` to rerun all combinations.
* Validation R² of all 16 combinations (Colab run):

| lr | hidden | dropout | weight decay | val R² |
|---|---|---|---|---|
| 0.001 | [256,128] | 0.1 | 1e-4 | **0.2834** (best) |
| 0.001 | [128,64] | 0.3 | 1e-4 | 0.2788 |
| 0.001 | [256,128] | 0.3 | 1e-4 | 0.2775 |
| 0.001 | [128,64] | 0.1 | 1e-5 | 0.2763 |
| 0.001 | [128,64] | 0.1 | 1e-4 | 0.2763 |
| 0.001 | [256,128] | 0.1 | 1e-5 | 0.2710 |
| 0.001 | [256,128] | 0.3 | 1e-5 | 0.2649 |
| 0.001 | [128,64] | 0.3 | 1e-5 | 0.2587 |
| 0.005 | [128,64] | 0.1 | 1e-4 | 0.2373 |
| 0.005 | [256,128] | 0.1 | 1e-5 | 0.2302 |
| 0.005 | [128,64] | 0.3 | 1e-5 | 0.2177 |
| 0.005 | [256,128] | 0.1 | 1e-4 | 0.2161 |
| 0.005 | [128,64] | 0.1 | 1e-5 | 0.2004 |
| 0.005 | [256,128] | 0.3 | 1e-4 | 0.1709 |
| 0.005 | [128,64] | 0.3 | 1e-4 | 0.1599 |
| 0.005 | [256,128] | 0.3 | 1e-5 | 0.1432 |

* **lr 0.001 beats 0.005 in every combination** (all top 8 use 0.001).
* Retraining the best combination in the final run gives validation R² **0.2798**.
* Baseline training loss (MSE, log space): epoch 1 0.0340 → epoch 10 0.0311 → epoch 50 0.0294 → epoch 100 0.0294. It drops fast, then fluctuates around 0.029; the large lr 0.005 causes the fluctuation.

## 7. Results on the test set (3,320 games)

### 7.1 Main table

| Model | MSE (log) | R² (log) | R² NA | R² EU | R² JP | R² Other | Global MAE (M) | Global RMSE (M) | Global R² (raw) | Global R² (log) |
|---|---|---|---|---|---|---|---|---|---|---|
| LR multivariate | 0.0349 | 0.2061 | 0.2063 | 0.1382 | 0.3610 | 0.1189 | 0.4995 | 1.9828 | 0.0642 | 0.2107 |
| LR per-region ×4 | 0.0349 | 0.2061 | 0.2063 | 0.1382 | 0.3610 | 0.1189 | 0.4995 | 1.9828 | 0.0642 | 0.2107 |
| Decision Tree (default) | 0.0478 | −0.0896 | −0.0901 | −0.1946 | 0.1863 | −0.2601 | 0.5764 | 2.1719 | −0.1227 | −0.0847 |
| Decision Tree (tuned) | 0.0351 | 0.1995 | 0.1998 | 0.1400 | 0.3452 | 0.1131 | 0.4990 | 1.9704 | 0.0759 | 0.2042 |
| Random Forest (default) | 0.0385 | 0.1178 | 0.1233 | 0.0410 | 0.3286 | −0.0216 | 0.5168 | 2.0036 | 0.0445 | 0.1179 |
| **Random Forest (tuned)** | **0.0330** | **0.2471** | **0.2522** | **0.1807** | **0.4066** | 0.1489 | 0.4853 | 1.9657 | 0.0803 | **0.2577** |
| MLP baseline | 0.0344 | 0.2154 | 0.2150 | 0.1584 | 0.3753 | 0.1128 | 0.4989 | **1.9454** | **0.0992** | 0.2341 |
| **MLP tuned** | 0.0331 | 0.2468 | 0.2497 | 0.1786 | 0.3992 | **0.1598** | **0.4762** | 1.9548 | 0.0905 | 0.2570 |
| LR direct Global (reference) | 0.1307* | 0.2167* | – | – | – | – | 0.4863 | 1.9938 | 0.0539 | 0.2170 |

\* The reference model's MSE/R² (log) are on log1p(Global), a different target. They are not comparable with the 4-region values.

**Per-region MAE (millions, real scale):**

| Model | NA | EU | JP | Other |
|---|---|---|---|---|
| LR (both) | 0.2557 | 0.1652 | 0.0772 | 0.0530 |
| DT default | 0.2922 | 0.1899 | 0.0808 | 0.0603 |
| DT tuned | 0.2548 | 0.1642 | 0.0758 | 0.0529 |
| RF default | 0.2638 | 0.1688 | 0.0739 | 0.0545 |
| RF tuned | 0.2484 | 0.1601 | 0.0722 | 0.0509 |
| MLP baseline | 0.2644 | 0.1645 | 0.0872 | 0.0502 |
| MLP tuned | **0.2433** | **0.1581** | **0.0717** | **0.0481** |

**Ranking by Global R² (log), as used on the product page:** 1. RF tuned 0.2577 · 2. MLP tuned 0.2570 · 3. MLP baseline 0.2341 · 4–5. LR multivariate = LR per-region 0.2107 · 6. DT tuned 0.2042 · 7. RF default 0.1179 · 8. DT default −0.0847.

### 7.2 Multivariate vs per-region Linear Regression
* OLS: B = (XᵀX)⁻¹XᵀY. **Column j of B depends only on column j of Y**, so fitting 4 targets together = fitting them one by one.
* Measured: max |difference| of predictions (log) **7.11e-15**, of Global predictions **1.15e-14 M**, of coefficients **1.68e-15**. These are floating-point noise, so the two are **identical**.
* Per-region LR MSE: NA 0.0679, EU 0.0442, JP 0.0170, Other 0.0105; mean = 0.0349 = the multivariate MSE.
* Per-region LR R²: NA 0.2063, EU 0.1382, **JP 0.3610 (easiest)**, **Other 0.1189 (hardest)**.
* Note: this equivalence holds for ordinary least squares. For models that share structure across outputs (multi-output trees/forests, MLP hidden layers) "together vs separately" can differ.

### 7.3 Sum of regions vs direct Global
* Direct Global LR: Global R² (log) 0.2170, MAE 0.486, RMSE 1.994.
* Sum of regions LR: 0.2107, MAE 0.4995, RMSE 1.983.
* Direct is very slightly better in log R² and MAE, slightly worse in RMSE, so the two are **practically tied**. Summing costs almost nothing and also gives the regional breakdown.

### 7.4 Key interpretations
* **Best models:** tuned RF and tuned MLP are **tied on the test set** (R² 0.247 for both; Global R² log 0.2577 vs 0.2570). The tuned MLP has the lowest Global MAE (0.476 M); the tuned RF is best in NA, EU, JP; the tuned MLP is best in Other.
* **Tuning gains (R² log):** DT −0.090 → 0.200; RF 0.118 → 0.247; MLP 0.215 → 0.247.
* **Default DT overfits** (fully grown, memorizes training games) and is worse than predicting the mean. The default RF is better than the DT, because averaging removes part of the overfitting, but it is still below LR. Its trees are fully grown and use all features, so they are similar to each other.
* **JP is the best-predicted region and Other the worst, for every model.** JP purchases depend strongly on genre/platform/publisher (Role-Playing, Japanese publishers).
* **Raw-scale Global R² < 0.10 for all models:** a few blockbusters dominate squared errors.
* **Systematic bias:**
  * Games that actually sold < 0.1 M (mean 0.045 M) are predicted at 0.23–0.30 M by every model.
  * Games that sold > 2 M (mean 5.32 M) are predicted at only 0.89–1.50 M.
  * The models over-predict small games and strongly under-predict hits. From the four inputs alone, a hit looks like an average game of its kind.

## 8. Short answers to the research questions (useful for the abstract)
1. **Best algorithm:** the tuned Random Forest (test R² log 0.247, Global R² log 0.258, best 5-fold CV 0.254 ± 0.016), practically tied with the tuned MLP (0.247 / 0.257 / 0.238 ± 0.040). Linear Regression reaches 0.206; the untuned Decision Tree overfits (−0.090).
2. **Multivariate vs separate LR:** identical. OLS solves each output column independently; the measured differences are ~1e-15.
3. **Sum of regions vs direct Global:** practically equal (Global R² log 0.211 vs 0.217); summing also yields the regional forecast.
4. **Effect of tuning:** large for every family. DT +0.29, RF +0.13, MLP +0.03 R² (log).
5. **Drivers of sales:** publisher (Nintendo strongest everywhere) > platform > genre ≈ year. There are clear regional patterns: Western publishers sell more in NA/EU, Japanese publishers and RPGs more in Japan.
6. **Overall:** with only four pre-release attributes, about a quarter of the variance of (log) sales can be explained. Hits cannot be told apart from average games of the same kind.

## 9. 5-fold cross-validation (training set, 13,278 games)

| Model | CV R² (log) mean ± std | CV Global R² (log) mean ± std | CV Global MAE (M) | Test R² (log) |
|---|---|---|---|---|
| **Random Forest (tuned)** | **0.2542 ± 0.0160** | **0.2640 ± 0.0173** | **0.4414** | 0.2471 |
| MLP tuned | 0.2382 ± 0.0400 | 0.2427 ± 0.0474 | 0.4500 | 0.2468 |
| Linear Regression | 0.2145 ± 0.0036 | 0.2210 ± 0.0088 | 0.4563 | 0.2061 |
| Decision Tree (tuned) | 0.2018 ± 0.0212 | 0.2059 ± 0.0156 | 0.4563 | 0.1995 |
| MLP baseline | 0.1804 ± 0.0152 | 0.2196 ± 0.0159 | 0.4498 | 0.2154 |
| Random Forest (default) | 0.1068 ± 0.0407 | 0.1093 ± 0.0404 | 0.4760 | 0.1178 |
| Decision Tree (default) | −0.1484 ± 0.0689 | −0.1274 ± 0.0527 | 0.5442 | −0.0896 |

Per-fold R² (log):
* LR: 0.2210, 0.2132, 0.2155, 0.2109, 0.2118
* DT default: −0.0734, −0.1778, −0.2154, −0.0586, −0.2168
* DT tuned: 0.2194, 0.2278, 0.2071, 0.1820, 0.1727
* RF default: 0.1542, 0.1048, 0.0885, 0.1448, 0.0416
* RF tuned: 0.2698, 0.2554, 0.2669, 0.2540, 0.2246
* MLP baseline: 0.2039, 0.1760, 0.1711, 0.1905, 0.1603
* MLP tuned: 0.2678, 0.2370, 0.2577, 0.2673, 0.1615

Interpretation:
* For 5 of 7 models the CV mean is within ≈ 0.01 of the test score, so **the test results are not a lucky split**. Exceptions: default DT (−0.15 vs −0.09, large fold variance) and baseline MLP (0.180 vs 0.215; its high lr 0.005 makes its result depend on the training data).
* **LR is the most stable** (std 0.004). **The tuned MLP is the least stable** (std 0.040; one fold drops to 0.16).
* **The tuned RF has the best mean and a low std**, which makes it the **most reliable model overall**. That is the tie-breaker between RF tuned and MLP tuned.
* Protocol:
  * Linear Regression is shown once (the two variants are identical).
  * Tuned models use the hyper-parameters found earlier.
  * In every fold the MLP scaler is fitted on the training folds only.
  * The NN folds take ~15 min, so they are cached in `models/cv_nn.json` (`RUN_NN_CV = False` loads the cache).
* Caveat: the tree hyper-parameters were selected with the same 5 folds, so their CV scores are slightly optimistic. The independent test set confirms them (0.247 / 0.200).

## 10. Feature importance

### 10.1 Permutation importance per feature group (test set, 5 repeats)
Drop of test R² (log) when all columns of one group are shuffled together:

| Group | LR multivariate | RF tuned | MLP tuned |
|---|---|---|---|
| Year | 0.0294 | 0.0463 | 0.0846 |
| Platform | 0.1314 | 0.0927 | 0.2024 |
| Genre | 0.0250 | 0.0788 | 0.1066 |
| **Publisher** | **0.2023** | **0.2699** | **0.3076** |

* **Publisher is the most important input for all three models.** Platform is second for LR and the MLP; for the RF, Platform and Genre are close.
* Year matters least for RF and MLP; for LR, Year (0.029) and Genre (0.025) are both small.
* Genre matters little for LR but more for RF/MLP. Genre is useful mainly through interactions (e.g. a genre selling well only on certain platforms), which only non-linear models can learn.

### 10.2 Linear Regression coefficients (log space, relative to the average category of each group)
Publisher effects (NA / EU / JP / Other):
* **Nintendo +0.28 / +0.20 / +0.25 / +0.06**: by far the strongest, in every region.
* Take-Two +0.13 / +0.06 / −0.04 / +0.04; Electronic Arts +0.12 / +0.08 / −0.05 / +0.04; Activision +0.06 / +0.02 / −0.05 / +0.01; Sony CE +0.04 / +0.05 / −0.00 / +0.03.
* Japanese publishers: Square Enix −0.02 / −0.01 / **+0.06** / −0.00; Capcom −0.06 / −0.05 / **+0.03** / −0.02; Namco Bandai −0.12 / −0.07 / +0.02 / −0.03; Konami −0.10 / −0.04 / +0.01 / −0.01; Tecmo Koei −0.15 / −0.11 / −0.01 / −0.05.
* "Other" publishers −0.07 / −0.04 / −0.04 / −0.02; Unknown −0.08 / −0.05 / −0.03 / −0.02.
* → Western publishers do better in NA/EU and worse in JP; Japanese publishers show the opposite pattern.

Genre effects (smaller, at most ±0.07):
* **Role-Playing JP +0.07** (strongest genre in Japan).
* **Platform NA +0.07, Shooter NA +0.06.**
* Strategy NA −0.05, Adventure NA −0.05, Puzzle NA −0.04.

Platform effects on NA (vs average platform):
* Highest: XOne +0.220, X360 +0.193, PS4 +0.173.
* Lowest: SCD (Sega CD) −0.196, NG (Neo Geo) −0.221, GG (Game Gear) −0.301.

Interpretation: +0.10 in log space ≈ 10% more in (1 + sales).

### 10.3 Random Forest impurity importance (tuned RF, top features)
* Year 0.214, Publisher_Top_Nintendo 0.155, Publisher_Top_Electronic Arts 0.044, Publisher_Top_Other 0.044, Genre_Action 0.030, Platform_X360 0.027, Genre_Shooter 0.026, Genre_Platform 0.024, Platform_PS3 0.024, Genre_Role-Playing 0.024.
* **Year is first here but last in permutation importance (for the same model).** Impurity importance is biased towards features with many split points (Year has 39 values, one-hot columns only 2). This is a known bias, so **permutation importance is the more reliable measure**.
* Nintendo is clearly the most important single one-hot feature, consistent with the LR coefficients.

## 11. Conclusions (from the notebook)
1. **Best model:**
   * The tuned Random Forest and the tuned MLP are tied on the test set (R² 0.247).
   * Cross-validation favours the RF (0.254 ± 0.016 vs 0.238 ± 0.040): better on average and much more stable, so it is the most reliable.
   * The MLP has the lowest Global MAE (0.476 M).
2. **Tuning matters for every family:** DT −0.09 → 0.20, RF 0.12 → 0.25, MLP 0.215 → 0.247. All tuning was done on training data only; the test set was used once per model.
3. **Multivariate = per-region Linear Regression** (identical coefficients and predictions, max diff ≈ 1e-14) because OLS solves each output column independently.
4. **Sum of regions ≈ direct Global** (0.211 vs 0.217 log R²). Summing gives the regional breakdown for free.
5. **What drives sales:**
   * Publisher matters most (Nintendo above all), then platform.
   * Western publishers do better in NA/EU; Japanese publishers and RPGs do better in Japan.
   * Year and genre matter much less.
6. **Limitations:**
   * All R² values are low (≈ 0.20–0.26). The four inputs explain only part of the sales: quality, reviews, marketing and franchise strength are missing.
   * Every model over-predicts small games and under-predicts blockbusters.
7. **Future work:**
   * Gradient boosting (XGBoost/LightGBM).
   * A wider RF search (`max_features` < 0.33).
   * Extra features, e.g. critic/user scores from other datasets.

## 12. Additional limitations and discussion points (for the report)
* **Retransformation bias:**
  * The models minimise squared error in log space, so they predict roughly E[log(1+y)]. Transforming back with e^ŷ − 1 gives something like a geometric mean or median, which is **lower than the arithmetic mean** for right-skewed data.
  * This adds to the under-prediction of hits and to the low raw-scale R².
  * A smearing correction (Duan's smearing estimator) could be a future improvement.
* **Data limitations:**
  * Only games with > 100k sales (selection bias: flops are missing).
  * Data ends in 2016; 2017–2020 have only 4 games.
  * Sales are estimates from VGChartz.
  * The same game on several platforms counts as several rows. A random split can put the same game title in both train and test, which may slightly flatter the scores.
* **Imputation:** the 271 missing years all become 2007, which is a small artificial peak.
* **Publisher grouping:** 41% of games are "Other", so the models cannot distinguish small publishers.
* **New categories:** the encoder uses `handle_unknown="ignore"`. In the web app, a publisher outside the top 15 maps to "Other".
* **Reproducibility:** `SEED = 42` for numpy, torch, sampling, splits, trees and network initialisation. The final numbers differ slightly from an earlier un-seeded Colab run (e.g. RF default 0.1266 → 0.1178, DT default −0.0956 → −0.0896, MLP baseline 0.1949 → 0.2154, MLP tuned 0.2432 → 0.2468). The conclusions are unchanged.

## 13. Figures (all in `web/static/plots/`, saved by the notebook)

| # | File | Notebook section | What it shows |
|---|---|---|---|
| 1 | sales_distribution.png | 5.1 | Global sales: raw histogram, log1p histogram, Q-Q plot of log values |
| 2 | correlation_heatmap.png | 5.2 | Correlation matrix of Year and sales columns |
| 3 | pairplot.png | 5.2 | Pairplot of Year and sales (random sample n = 1000) |
| 4 | year_histogram.png | 5.3 | Number of games per release year |
| 5 | categorical_counts.png | 5.3 | Game counts by platform, genre, top 10 publishers |
| 6 | top10_regional_sales.png | 5.4 | Regional sales of the 10 best-selling games |
| 7 | regional_boxplots.png | 5.4 | Regional sales box plots (zoomed to 1 M / symlog scale) |
| 8 | genre_boxplot.png | 5.4 | Global sales by genre (log scale) |
| 9 | platform_total_sales.png | 5.4 | Total global sales per platform |
| 10 | sales_by_year.png | 5.4 | Total sales per year and region |
| 11 | genre_region_share.png | 5.4 | Regional share of sales within each genre (heatmap) |
| 12 | outliers_raw_vs_log.png | 7.1 | Box plots before vs after log1p |
| 13 | year_binning.png | 7.2 | Equal-width vs equal-frequency binning of Year |
| 14 | sales_level.png | 7.2 | Custom Sales_Level bins |
| 15 | class_balancing.png | 7.3 | Under/over-sampling of Genre and Sales_Level |
| 16 | lr_multivariate_vs_single.png | 10.3 | Multivariate vs per-region LR scatter (y = x) + Global R² and MAE vs direct Global |
| 17 | dt_tuning.png | 10.4 | Decision Tree CV R² heatmap (max_depth × min_samples_leaf) |
| 18 | nn_training_loss.png | 10.6 | Baseline MLP training loss per epoch |
| 19 | nn_grid_search.png | 10.7 | Validation R² of the 16 MLP combinations (best in green) |
| 20 | model_comparison.png | 11.1 | Test R² (log), Global R² (log), Global MAE for all 8 models |
| 21 | region_r2_heatmap.png | 11.1 | Test R² per region and model |
| 22 | predicted_vs_actual.png | 11.1 | Predicted vs actual Global sales (log axes), 8 panels |
| 23 | cross_validation.png | 11.2 | 5-fold CV mean ± std per model, with test score as dots |
| 24 | feature_group_importance.png | 11.3 | Permutation importance per feature group (LR, RF tuned, MLP tuned) |
| 25 | lr_coefficients.png | 11.3 | LR coefficients: genre and publisher effect per region (heatmaps) |
| 26 | rf_feature_importance.png | 11.3 | Tuned RF impurity importance, top 15 features |

**Most important figures for a short report:** 1, 11, 16, 17, 20, 21, 22, 23, 24, 25.

## 14. Web application (deliverable beyond the notebook)

* **Stack:** Flask backend (`web/app.py`, `web/predictor.py`), vanilla JavaScript with hand-drawn SVG charts (no external libraries, works offline), light/dark theme.
* **Run:** `run_product.bat` (product page) or `run_app.bat` (dashboard), or `python web/app.py` → http://127.0.0.1:5000.
* **How a prediction is made:**
  1. User input (Year, Platform, Genre, Publisher) is turned into the same 60 features with the saved encoder (`models/preprocess.joblib`). A publisher outside the top 15 maps to "Other".
  2. All 8 saved models are run.
  3. Each regional log output is converted back with e^ŷ − 1 and the 4 regions are summed into Global.
* **Product page (`/product`, "Game Sales Forecaster"):**
  * A form plus example chips.
  * A big worldwide forecast from the top-ranked model (currently the tuned Random Forest), with a regional breakdown bar.
  * A bar chart of **all 8 models ranked from most to least accurate** (by test Global R² log).
* **Analysis dashboard (`/`), 6 tabs:**
  1. **Overview:** dataset, pipeline, formulas, best model per metric.
  2. **Predict:** pick a real game (search or random from the test set) or type inputs. Shows every model's prediction next to the **actual** sales, plus a step-by-step inverse-transformation formula panel (log output → e^ŷ − 1 → sum).
  3. **Multivariate vs per-region:** live proof that both LR variants give identical numbers.
  4. **Models:** sortable leaderboard, metric charts, model descriptions with tuned parameters, the 5-fold CV table, NN grid-search results.
  5. **Batch test:** evaluates all models on N random test games (MAE, median error, bias, how often each model was closest).
  6. **Charts:** gallery and slideshow of all 26 notebook figures.
* **API:** `/api/meta`, `POST /api/predict`, `/api/search`, `/api/random`, `/api/batch`.
* **Saved artifacts (`models/`):**
  * Linear models: lr_multi, lr_single, lr_global (.joblib).
  * Trees: decision_tree, decision_tree_tuned, random_forest (27.9 MB), random_forest_tuned (7.3 MB).
  * Neural networks: nn_baseline.pt, nn_tuned.pt, nn_config.json, nn_scaler.joblib.
  * preprocess.joblib.
  * metrics.json: all metrics, CV, feature importance, tuning, grid search, chart list.
  * cv_nn.json.
* Example forecast (tuned RF, 2015 · PS4 · Action · Ubisoft): **≈ 542K copies**, of which NA 187K, EU 244K, JP 25K, Other 86K. The 8 models range from 54K (default DT) to 824K (tuned MLP).

## 15. Project structure
```
CME4403_2022510123_2023510067_Code.ipynb   main notebook (118 cells, English, with What/Why + Observations notes)
data/vgsales.csv                           raw Kaggle data
data/vgsales_processed.csv                 cleaned data + train/test label (used by the web app)
models/                                    saved models and metrics (section 14)
web/app.py, web/predictor.py               Flask server and model loading/prediction
web/templates/, web/static/                dashboard and product page (HTML/CSS/JS), plots/
README.md, requirements.txt, run_app.bat, run_product.bat
```
* Runtime: the full notebook takes ~10 min on CPU.
  * `RUN_GRID_SEARCH = False` reuses the Colab NN grid search (set to True: +20 min).
  * `RUN_NN_CV = False` reuses the cached NN CV folds (set to True: +15 min).

## 16. Suggested mapping onto a typical report structure
(Follow the instructor's template if it differs.)
1. **Introduction / problem definition:** section 1.
2. **Dataset description:** section 2 (+ figures 4, 5, 6).
3. **Data preprocessing:** sections 3.1–3.10 (+ figures 1, 7, 12; mention 13–15 briefly as techniques demonstrated).
4. **Exploratory analysis:** sections 3.4–3.6 (+ figures 2, 9, 10, 11).
5. **Methods:** sections 4, 5, 6 (+ figures 17, 19, 18).
6. **Results:** section 7 (+ figures 20, 21, 22, 16).
7. **Validation:** section 9 (+ figure 23).
8. **Feature importance / interpretation:** section 10 (+ figures 24, 25, 26).
9. **Discussion and limitations:** sections 7.4, 12.
10. **Conclusion and future work:** section 11.
11. **Appendix (optional):** web application (section 14), full grid-search table (6.3).
