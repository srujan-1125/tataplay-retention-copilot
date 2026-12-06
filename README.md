# Tata Play Subscriber Retention & Support Copilot

## Overview
Capstone project for Tata Play Subscriber Retention & Support Copilot, covering **Part A (Data Foundation)**, **Part B (Churn Prediction You Can Trust)**, **Part C (Subscriber Segmentation & Revenue at Risk)**, and **Part D (Support Copilot: Prompts, Validation, Retrieval, Retention Briefs)**.

## Reproduce
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate the synthetic raw dataset and policy files:
   ```bash
   python generate_data.py
   ```
4. Run Part A (audit, clean, store in SQLite, and execute SQL queries):
   ```bash
   python part_a.py
   ```
5. Run Part B (feature engineering, leakage experiment, model tuning, threshold selection, test scoring):
   ```bash
   python part_b.py
   ```
6. Run Part C (K-means clustering, collinearity/Ridge/Lasso spend models, stability experiment, revenue at risk):
   ```bash
   python part_c.py
   ```
7. Run Part D Tasks 1–4 (LLM client demonstrations, ticket classification, Pydantic extraction, RAG evaluation):
   ```bash
   python part_d.py
   ```
8. Run Part D Task 5 (Retention Copilot brief generation for top-15 priority subscribers):
   ```bash
   python copilot.py
   ```

## Part A

### Missing Values Policy
**No missing values were filled in Part A.** Imputation belongs inside the Part B pipeline after the train/test split so that no test row can influence imputation statistics (preventing data leakage).

### Raw Data Audit (`data/raw/subscribers.csv` & `data/raw/recharges.csv`)

| Table | Metric | Value |
| --- | --- | --- |
| `subscribers.csv` | Shape | `(2415, 17)` |
| `subscribers.csv` | Exact duplicate rows | `15` |
| `subscribers.csv` | Distinct `subscriber_id` | `2,400` |
| `subscribers.csv` | Blank `age` | `99` (`4.10%`) |
| `subscribers.csv` | `age` values outside `10–100` | `6` |
| `subscribers.csv` | Blank `payment_mode` | `116` (`4.80%`) |
| `subscribers.csv` | Distinct raw `city` spellings | `22` |
| `subscribers.csv` | Distinct raw `auto_renew` spellings | `6` |
| `subscribers.csv` | Blank `next_cycle_recharge_inr` | `516` (`21.37%`) |
| `recharges.csv` | Shape | `(13055, 6)` |
| `recharges.csv` | Missing values (all columns) | `0` (`0.00%`) |
| `recharges.csv` | Exact duplicate rows | `60` |
| `recharges.csv` | Distinct `recharge_id` | `12,995` |
| `recharges.csv` | Non-numeric `amount_inr` values | `366` |
| `recharges.csv` | Distinct raw `status` spellings | `6` |
| `recharges.csv` | Rows with `subscriber_id` not in `subscribers.csv` | `10` |

### Cleaning Rules & Counts Changed

#### `subscribers` (`data/clean/subscribers.csv`)
| Rule | Values / Rows Changed |
| --- | --- |
| Remove exact duplicate rows (`drop_duplicates()`) | `15` rows removed (`2,400` remain) |
| Standardise `city` (trim spaces, ignore case, map `Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`, `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`) | `892` values standardised |
| Map `auto_renew` (`yes`/`y` → `Yes`, `no`/`n` → `No`) | `695` values standardised |
| Turn `age` values outside `10–100` into missing (`NA`) without imputing | `6` values set to missing |

- **Cleaned city counts:** Mumbai `524`, Delhi `436`, Chennai `391`, Bengaluru `386`, Hyderabad `262`, Pune `245`, Kolkata `156`
- **Cleaned `auto_renew` counts:** No `1,355` / Yes `1,045`
- **Remaining missing values:** `104` missing `age`, `114` missing `payment_mode`, `514` missing `next_cycle_recharge_inr`
- **Churned subscribers:** `514` (`21.42%`)

#### `recharges` (`data/clean/recharges.csv`) & `plans` (`data/clean/plans.csv`)
| Rule | Values / Rows Changed |
| --- | --- |
| Remove exact duplicate rows (`drop_duplicates()`) | `60` rows removed (`12,995` remain) |
| Remove rows whose `subscriber_id` does not exist in cleaned `subscribers` | `10` rows removed (`12,985` remain) |
| Lower-case `status` | `5,099` values changed |
| Convert `amount_inr` to integer; rebuild non-numeric values from subscriber's `monthly_recharge_inr` | `364` amounts rebuilt |
| Parse `recharge_date` as `YYYY-MM-DD` date | `12,985` rows parsed |
| Copy `plans.csv` unchanged | `6` plan rows copied verbatim |

- **Cleaned `status` counts:** `success` `11,442`, `failed` `1,422`, `pending` `121`
- **Total successful recharge amount:** `INR 6,457,573`

### SQLite Storage & Query Results (`data/tataplay.db`, `sql/queries.sql`)

#### Q1 — Revenue by plan (successful recharges only)
| plan_name | total_revenue_inr | avg_recharge_inr | distinct_subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

- Confirmed `Premium` row via pandas `groupby`: `total_revenue_inr = 1,471,199`, `avg_recharge_inr = 860.35`, `distinct_subscribers = 339`.

#### Q2 — Subscribers who never successfully recharged
- **Result:** `76` subscribers, of whom `68` have `tenure_months = 0`.
- **Why `INNER JOIN` would hide these 76:** An `INNER JOIN` only keeps rows where a subscriber has at least one matching row in `recharges` with `status = 'success'`. Because these 76 subscribers have zero successful recharge rows to match against, `INNER JOIN` drops them completely instead of returning `NULL` recharge columns.

#### Q3 — Ranking within a city
- **Subscribers with `RANK() = 1` per city:** Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4`.
- **Subscribers with `ROW_NUMBER() = 1` per city:** Always `1` per city.
- **Kolkata first four rows:**
  - `TP00074`: total `6,876` (RANK `1` / DENSE_RANK `1` / ROW_NUMBER `1`)
  - `TP00917`: total `6,876` (RANK `1` / DENSE_RANK `1` / ROW_NUMBER `2`)
  - `TP00143`: total `6,582` (RANK `3` / DENSE_RANK `2` / ROW_NUMBER `3`)
  - `TP01355`: total `6,582` (RANK `3` / DENSE_RANK `2` / ROW_NUMBER `4`)
- **Which function to use for "the top spender per city":** Use `ROW_NUMBER()` when you need strictly one top spender row per city (breaking ties by `subscriber_id`), because the other two (`RANK()` and `DENSE_RANK()`) return all tied top spenders per city (such as 10 rows in Bengaluru and 2 in Kolkata) rather than a single row per city.

#### Q4 — Running total for subscriber `TP00010`
| recharge_id | subscriber_id | recharge_date | amount_inr | running_total |
| --- | --- | --- | ---: | ---: |
| R000053 | TP00010 | 2025-10-15 | 498 | 498 |
| R000055 | TP00010 | 2025-12-15 | 498 | 996 |
| R000056 | TP00010 | 2026-01-15 | 498 | 1,494 |
| R000057 | TP00010 | 2026-02-15 | 498 | 1,992 |
| R000058 | TP00010 | 2026-03-13 | 498 | 2,490 |

- **Row count:** `5` rows; running total ends at `2,490`.

## Part B

### Data Hygiene & Split Usage Order
**No imputer, scaler, encoder, or threshold search ever saw test rows.** The three splits were strictly used in this order:
1. **Training set (`1,440` rows):** Fit preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`), fit baseline/overfitting models, and run 5-fold stratified cross-validation (`GridSearchCV`).
2. **Validation set (`480` rows):** Run the leakage proof, compare default/swept models, and select the cost-optimal probability threshold and winning model.
3. **Test set (`480` rows):** Held untouched until Task 6 and evaluated **once** with the chosen model and validation-picked threshold to produce final unbiased metrics and `outputs/test_scores.csv`.

### 1. Problem Framing & Class Balance
| Question | Answer |
| --- | --- |
| Decision the prediction drives | Which active subscribers should receive proactive retention outreach before April 2026 churn |
| Who acts and what they do differently | The retention desk targets flagged subscribers with retention offers/calls instead of taking no action or blanket-offering everyone |
| Exact target column | `churned` |
| Target type | Binary category (`1` = churned, `0` = stayed) |
| Cost of a wrong prediction | Missing a churner (FN) costs **INR 1,200** in lost revenue; offering a deal to a stayer (FP) costs **INR 300** |

- **Class balance:** `514` of `2,400` subscribers churned (`21.42%`).

### 2. Modelling Table, Split, and Leakage
- **Recharge features (as of `2026-03-31`):** `n_success_6m`, `n_failed_6m` (`0` when no recharge exists), and `recency_days` (`76` missing values for subscribers with no successful recharge).
- **Feature sets:** `12` numeric features (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and `4` categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`).
- **Three-way stratified split:** `1,440` train / `480` validation / `480` test rows, with `308 / 103 / 103` churners respectively.
- **Role of each split:** The training set fits model parameters and preprocessing statistics, the validation set compares models and chooses hyperparameters/thresholds, and the test set may be used only once at the very end for an unbiased final estimate.
- **Leakage columns excluded:** `closure_request_logged` (logged only while a subscriber is already leaving) and `next_cycle_recharge_inr` (known only after the next billing cycle).

| Experiment (`RandomForestClassifier(n_estimators=100, random_state=42)`) | Validation Accuracy | Validation Churn F1 |
| --- | ---: | ---: |
| With leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | `0.983` | `0.961` |
| Without leakage (`16` valid features only) | `0.823` | `0.514` |

- **Why the leaky score cannot be shipped:** Neither `closure_request_logged` nor `next_cycle_recharge_inr` exists at the prediction time before the subscriber leaves or completes the next cycle, so the leaky model relies on hindsight proxies that will be absent or uninformative in live deployment. Shipping it would dramatically overpromise performance (`0.961` F1) while failing in production when trying to catch churners early.

### 3. Preprocessing Without Leakage
- `ColumnTransformer` (`SimpleImputer(strategy="median")` + `StandardScaler()` for numeric; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for categorical) fit on **training rows only**:
  - **Output columns:** `31`
  - **Learned median `age` (train imputer):** `38.0`
  - **Scaler mean `tenure_months` (train):** `22.65` vs full-data mean `22.46`
  - **Why they differ:** The scaler was fit strictly on the 1,440 training rows rather than all 2,400 rows, so its sample mean reflects only the training subset and prevents validation/test rows from leaking into scaling statistics.
  - **Missing values after transform:** `0` in train and `0` in validation.

### 4. Baseline, Simple Models, and Overfitting (Validation Set)
- **Majority-class baseline (always stays):** accuracy `0.785`, churn F1 `0.000`.
- **`LogisticRegression(max_iter=1000)` pipeline:** accuracy `0.833`, precision `0.646`, recall `0.495`, churn F1 `0.560`.
- **Unrestricted `DecisionTreeClassifier(random_state=42)`:** train accuracy `1.000`, validation F1 `0.459`.
- **Default `RandomForestClassifier(n_estimators=100, random_state=42)`:** train accuracy `1.000`, validation F1 `0.514`.

| `max_depth` | Train Accuracy | Validation Churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

- **Why the gap widens:** The rising gap between training accuracy (`0.815` to `0.957`) and validation F1 (peaking at depth `6` at `0.545` then falling to `0.440` at depth `10`) shows classic overfitting as model complexity grows. A greedy decision tree keeps splitting to isolate training-set noise and rare outliers into pure leaves that do not generalise to unseen validation subscribers.

### 5. Cross-Validated Tuning (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, Train Only)
| Model | Combinations | Total Fits | Best Parameters | Mean CV F1 | Std CV F1 |
| --- | ---: | ---: | --- | ---: | ---: |
| `LogisticRegression(max_iter=1000)` | `5` | `25` | `C=100` | `0.507` | `0.035` |
| `RandomForestClassifier(random_state=42)` | `45` | `225` | `max_depth=8, max_features=5, n_estimators=100` | `0.439` | `0.061` |

- **Consistency across folds:** `LogisticRegression` is more consistent across folds (std `0.035` vs `0.061`, with every `C >= 0.1` within `0.01` of the best score), which matters because lower variance across folds gives higher confidence that performance will hold steady on new monthly cohorts.

### 6. Cost-Based Threshold Selection & Single Test Evaluation
- **Validation cost search (`0.10` to `0.90` step `0.05`):**
  - `RandomForest`: best threshold `0.30` (validation cost `INR 53,100`)
  - `LogisticRegression`: best threshold `0.20` (validation cost `INR 56,400`)
- **Test-set comparison (`480` rows, `103` churners, `377` non-churners):**

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No action | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| `RandomForest` (selected) | `0.30` | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| `LogisticRegression` | `0.20` | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Model selection & justification:** `RandomForest` was selected strictly from the validation set because it achieved the lower validation cost (`INR 53,100` vs `INR 56,400`), and on the test set it achieves `44.4%` of the no-action cost (`INR 54,900 <= INR 74,160`), recall `0.718 >= 0.55`, and F1 `0.607 >= 0.50`. Compared with `LogisticRegression`, the tuned `RandomForest` cuts needless offers to happy subscribers by more than a third on test (`67` vs `102` FP) while reaching higher precision (`0.525` vs `0.457`) and F1 (`0.607` vs `0.591`). While a logistic regression has simpler global linear weights to explain to the retention desk, `RandomForest` feature importances still highlight clear operational drivers (`support_calls_90d`, `recency_days`, `tenure_months`) that agents can act on immediately.

### 7. Explanations, Saved Model & Test Scores
- **Top 5 `RandomForest` features (`feature_importances_`):**
  - `num__support_calls_90d` (`0.196`): Frequent recent support calls strongly signal unresolved frustration and elevated churn risk.
  - `num__recency_days` (`0.091`): Longer gaps since the last successful recharge indicate lapsing payment engagement.
  - `num__tenure_months` (`0.082`): Newer subscribers churn at much higher rates than established long-tenure customers.
  - `num__n_success_6m` (`0.079`): Fewer completed recharges over the past 6 months reflect weaker billing continuity.
  - `num__hd_hours_per_week` (`0.067`): Lower weekly HD viewing hours point to declining product engagement.
- **`LogisticRegression` coefficient signs:**
  - `num__support_calls_90d` (`+1.075`, positive): More support calls increase churn probability.
  - `num__tenure_months` (`-0.511`, negative): Longer tenure lowers churn probability.
  - `num__n_failed_6m` (`+0.211`, positive): More failed recharge attempts raise churn probability.
- **Persistence & scoring:** Saved the selected `RandomForest` pipeline to `outputs/churn_model.joblib` (verified reloaded `predict_proba` and thresholded predictions match the original test predictions identically) and wrote `outputs/test_scores.csv` (`480` rows with `subscriber_id`, `churn_probability`, `churned`).

## Part C

### 1. K-Means Clustering (`tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr`)
Standardised all `2,400` clean subscribers with `StandardScaler` and fit `KMeans(n_clusters=K, n_init=10, random_state=42)` for `K = 2..8`:

| `K` | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Chosen `K = 4`:** The largest inertia drops occur from `K=2` to `K=3` (`-915.2`) and `K=3` to `K=4` (`-619.1`), after which the elbow flattens (`-412.8` at `K=5` and smaller thereafter), while `K=4` preserves clean business separation between high-spend, high-churn new, engaged mid-tier, and low-usage budget subscribers.
- **Why `K=8` has lower inertia, `K=2` has the highest silhouette, and neither picks `K` alone:** Adding more centroids strictly shrinks within-cluster squared distances because points can always sit closer to 8 centres than 2, so inertia always decreases with `K`. Meanwhile, `K=2` achieves the highest silhouette (`0.420`) simply by splitting the data into two coarse halves (high-usage vs. low-usage), which hides distinct actionable sub-groups; therefore neither lowest inertia nor peak silhouette alone selects `K` without checking the elbow and business interpretability.

### 2. Segment Profiles, Naming & Hand Assignment (`K = 4`)
> Note: Cluster IDs (`0`–`3`) are arbitrary labels with no inherent order; segments are described using `churned` only after clustering, never during fitting.

| `segment_id` | Segment Name | Size | Mean Tenure (mo) | Mean Hours/wk | Mean Recharge (INR) | Churn Rate | Recommended Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.62% | Priority support SLA & loyalty perks |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Proactive onboarding check-ins & retention offers |
| 1 | **Loyal Engaged** | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Cross-sell HD / add-on channel packs |
| 0 | **Established Budget** | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Auto-renew reminder & low-cost pack nudge |

- **New subscriber assignment (`tenure_months = 4`, `hours_watched_per_week = 15`, `monthly_recharge_inr = 520`):**
  - Scaled vector `z` via fitted `StandardScaler`: `[-1.2063, -0.3226, -0.1429]`.
  - Euclidean distance to each centroid: segment `3` (**At-Risk**) = `0.1529`, segment `0` (**Established Budget**) = `1.7083`, segment `1` (**Loyal Engaged**) = `2.0937`, segment `2` (**Premium**) = `3.1170`.
  - Nearest centroid by hand is **At-Risk** (`segment_id = 3`, distance `0.1529`), which agrees with `kmeans.predict(...) == 3`.
- Saved all `2,400` rows to `outputs/segments.csv` (`subscriber_id`, `segment_id`, `segment_name`).

### 3. Collinearity, Ridge & Lasso Spend Models, and Stability

#### (a) Correlation Matrix (`hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`)
| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| --- | ---: | ---: | ---: | ---: |
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

- **Pairs with `|corr| > 0.9`:** `hours_watched_per_week`–`hd_hours_per_week` (`0.979`), `hours_watched_per_week`–`sports_hours_per_week` (`0.947`), `hours_watched_per_week`–`channels_watched` (`0.938`), `hd_hours_per_week`–`sports_hours_per_week` (`0.927`), and `hd_hours_per_week`–`channels_watched` (`0.921`). (`sports_hours_per_week`–`channels_watched` is `0.891`, below `0.9`.)

#### (b) Spend Model (`churned == 0`; `1,508` train / `378` test rows)
| Pipeline (`StandardScaler` + Model) | Best `alpha` | 5-Fold CV `R²` | Test `R²` | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LinearRegression` | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Ridge` | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Lasso(max_iter=10000)` | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

#### (c) Lasso Feature Removal
- **Coefficients shrunk to exactly zero (`alpha = 0.1`):** `tenure_months`, `hours_watched_per_week`, `channels_watched`.
- **Why Lasso drops correlated, redundant features:** Under an L1 penalty, shrinking an extra feature's weight to zero reduces the penalty while its strongly correlated partners (`hd_hours_per_week` and `sports_hours_per_week`) already carry the shared viewing signal needed to explain `next_cycle_recharge_inr`. Since `hours_watched_per_week` and `channels_watched` add little unique signal beyond HD and sports hours (and `tenure_months` does not drive next-cycle spend), Lasso zeroes them out without hurting predictive `R²`.

#### (d) Stability Experiment (5 × 80% Training Subsamples)
- **Population standard deviation (`np.std(..., ddof=0)`) of standardised `hours_watched_per_week` coefficient:**
  - `LinearRegression`: `1.95` (coefficients: `-5.731, -1.712, -4.839, -7.736, -4.733`)
  - `Ridge(alpha=30)`: `0.90` (coefficients: `13.260, 15.554, 13.581, 13.024, 13.786`)
- **What this implies:** With strong collinearity, unregularised linear regression can assign wildly varying—even negative—weights to individual correlated features across subsamples, whereas Ridge's L2 penalty stabilises the coefficient estimate; therefore individual OLS coefficients cannot be trusted as standalone causal effects when features are tightly correlated.

### 4. Revenue at Risk & Retention Priority (`outputs/retention_priority.csv`)
Scored all `480` Part B test subscribers using `best_ridge` (`alpha=0.01`) and ranked by `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`:

| `subscriber_id` | `churn_probability` | `predicted_next_recharge_inr` | `revenue_at_risk_inr` | `segment_name` | `churned` |
| --- | ---: | ---: | ---: | --- | ---: |
| TP00798 | 0.817617 | 973.55 | 795.99 | Premium | 1 |
| TP02346 | 0.727023 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.582773 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.531902 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.704551 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.575806 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.688686 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.653276 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.657227 | 784.09 | 515.33 | Loyal Engaged | 1 |
| TP02317 | 0.442878 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.366243 | 1320.75 | 483.72 | Premium | 1 |
| TP01015 | 0.402137 | 1195.13 | 480.61 | Premium | 0 |
| TP00834 | 0.651290 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.443485 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.745417 | 621.59 | 463.34 | Loyal Engaged | 1 |

- **Top-15 total revenue at risk:** `INR 8,716.53`
- **Actual churners in top 15:** `12` of `15` (`80.0%`, vs. `21.4%` base rate)
- **Method note:** This priority list is built from test-set subscribers whose churn outcome is already known, so it illustrates the prioritisation method rather than serving as a forward-looking production evaluation.

## Part D

### 1. Reliable Chat API Client (`llm_client.py`)
- **`call_llm(messages, temperature=0.0, max_tokens=300)`** builds `Authorization: Bearer ...` and `Content-Type: application/json` headers and sends `{"model": "openai/gpt-4o-mini", "messages": ..., "temperature": ..., "max_tokens": ...}` to `mock_llm.post(mock_llm.URL, ...)` by default.
- Retries **only HTTP 429** up to `3` times with exponential backoff (`BASE_DELAY * 2**n` for `n = 0, 1, 2`, `BASE_DELAY = 0.05s`), raises a `RuntimeError` immediately without retrying on `400`, `401`, and `404`, returns text only on `200`, and prints a note when `finish_reason == "length"`.
- **Live-mode configuration switch:** Setting `LLM_MODE=live` routes requests through `requests.post` against `LLM_URL` (defaulting to `mock_llm.URL`) using `OPENROUTER_API_KEY` or `OPENAI_API_KEY` read strictly from environment variables (no key is stored in code).

| Demonstration (each preceded by `mock_llm.reset()`) | Observed Output |
| --- | --- |
| (a) Missing `Authorization` header / Wrong URL | HTTP `401` / HTTP `404` (non-retryable) |
| (b) `max_tokens=3` | `finish_reason = 'length'`, truncated text `'I am'` |
| (c) Statelessness: `"What is my name?"` alone vs. with `"My name is Asha."` + reply | `'I do not know your name.'` vs. `'Your name is Asha.'` |
| (d) 30 simple calls in a loop | `3` rate-limited responses recovered, `33` `post` calls in total |

### 2. Prompt Design & Few-Shot Classification (`outputs/ticket_classification.csv`)
Built `prompt | lc_call_llm | StrOutputParser()` using `ChatPromptTemplate.from_messages` across the `146` readable tickets (excluding the 4 `"..."` tickets):

| Prompt | Valid Labels | Correct vs `true_category` | Accuracy | Rate Limits Recovered |
| --- | ---: | ---: | ---: | ---: |
| Weak | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong Zero-Shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-Shot (13 examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

- **Four tickets misclassified by few-shot (`MIXED` dual-intent tickets):**
  - `T0041` (`true=plan_change`, `pred=billing`): `"Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan."`
  - `T0094` (`true=cancellation`, `pred=signal`): `"I want to cancel my subscription because the picture keeps freezing."`
  - `T0110` (`true=signal`, `pred=cancellation`): `"Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night."`
  - `T0136` (`true=signal`, `pred=cancellation`): `"Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help."`
- **Common pattern & fix:** All four tickets mention two intents in the same message (such as a passing comment or negated intent alongside the real request), causing simple keyword/token weighting to fire on the secondary topic. Adding few-shot mixed-intent examples that explicitly contrast primary action vs. background/negated mentions—and instructing the model to classify by the subscriber's primary requested action—would resolve these four cases.
- **Chain-of-thought trade-off:** Chain-of-thought prompting is worth its extra token cost on multi-step reasoning, arithmetic, or policy-rule deduction where intermediate steps prevent logic errors. Here, ticket triage is short single-label classification into four fixed categories, so a direct label instruction plus few-shot examples achieves `97.26%` accuracy without paying extra reasoning tokens.

### 3. Validated Structured Extraction with Retry (`outputs/ticket_extractions.jsonl`)
- **Pydantic validation demos (`TicketRecord`):**
  - `urgency="3"` coerced to integer `3` (`int`).
  - `urgency=9` raised `ValidationError` on field `urgency` (`less_than_equal`).
  - `category="refund"` raised `ValidationError` on field `category` (`literal_error`).
- **Full `150`-ticket extraction run (file order, max 2 retries with `VALIDATION ERROR:` feedback):**

| Metric | Count |
| --- | ---: |
| Valid on attempt 1 | 118 |
| Valid after 1 retry | 28 |
| Recorded as `manual_review` (the 4 `"..."` tickets) | 4 |
| Total first-attempt failures | 32 |
| — Non-JSON replies (`12` chatty prose + `4` unreadable `"..."`) | 16 |
| — Valid JSON breaking schema (`6` `urgency=7` + `10` invalid `category`) | 16 |
| Rate-limited (`429`) responses recovered | 23 |
| Valid records (`146`) with `wants_refund=True` | 31 |
| Valid records (`146`) with `subscriber_id=None` | 75 |

- **Production handling for `manual_review` tickets:** In production, `manual_review` tickets are routed to a human triage queue (or flagged for follow-up with the customer) rather than silently dropped or crashing the batch pipeline.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)
- **Embedding function used:** `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2()` (runs `all-MiniLM-L6-v2` locally via ONNX without PyTorch) with cosine distance (`hnsw:space: cosine`, `similarity = 1 - distance`).
- **Chunk counts (`size=400, overlap=60`):** `13` total (`cancellation_policy.txt`: `2`, `plan_change_policy.txt`: `3`, `recharge_and_refund_policy.txt`: `3`, `retention_offers_policy.txt`: `3`, `technical_support_policy.txt`: `2`).
- **Retrieval evaluation (`16` questions in `policy_eval.csv`):**
  - Answerable (`12`): top-3 file hits `12/12`, top-1 file correct `12/12`, top-1 similarity range `0.334` to `0.637` (mean `0.514`).
  - Unanswerable (`4`): top-1 similarities `0.069` (cricket world cup), `-0.047` (paneer butter masala), `0.295` (student discount), `0.304` (international roaming).
  - Keyword baseline (`mock_llm.STOP` removed): `9/12` top-1 correct.
- **Why semantic search beats keywords & closest unanswerable match:** Meaning-based embeddings match paraphrased user queries (e.g., *"top-up money"* vs. *"recharge amount"*, *"cheaper pack"* vs. *"downgrade"*) even when exact words do not overlap, whereas the keyword counter relies solely on literal word matches. The closest unanswerable question is `"Is international roaming available on the mobile app?"` (`0.304` similarity against `plan_change_policy.txt`) because `"mobile app"` and service-plan phrasing overlap with Tata Play's telecom/app terminology.
- **Calibration & grounding:** Rejection threshold `0.319` (midpoint between `0.334` and `0.304`), leaving a thin margin of `0.030`. With this threshold and the grounded `POLICY ASSISTANT` prompt, `12/12` answerable questions contain the expected fact and `4/4` unanswerable questions return `"I don't have enough information to answer that."` without calling the model; without grounding (`"POLICY ASSISTANT. Answer the question."`), every question receives the same confident invented answer.
- **Smaller-chunk comparison (`size=200, overlap=30`):** `25` chunks; the expected fact appears in top-3 chunks for `11/12` answerable questions, and `8/12` grounded answers contain the expected fact. Smaller chunks cut across multi-sentence conditions and separate the question's trigger terms from the corresponding policy numbers (e.g., days or INR amounts), so the retriever misses relevant spans or gives the generator incomplete context.

### 5. The Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)
- Shared `build_subscriber_features` in `features.py` (imported by both `part_b.py` and `copilot.py`), reading subscriber and recharge history from `data/tataplay.db` via SQL, converting `None` to `NaN`, asserting re-scored probabilities match `outputs/retention_priority.csv` to 4 decimal places, and validating every `RetentionBrief` via Pydantic + consistency checks (`subscriber_id`, `risk_band`, and real policy filename).
- **Counts across the `15` priority subscribers (`15/15` valid):**
  - **`risk_band`:** `High`: `14`, `Medium`: `1` (`TP01015` sits at `0.4021 >= 0.40`, classifying as `High`).
  - **`recommended_action`:**
    - `"Offer a free add-on pack for 2 months."`: `6`
    - `"Offer an auto-renew setup call and a 7 day grace extension."`: `4`
    - `"Offer a loyalty discount of 15 percent on the next three recharges."`: `4`
    - `"No retention offer applies; keep monitoring the account."`: `1`
  - **`policy_source`:** `retention_offers_policy.txt`: `15`.

| Condition | Expected Retention Action (`retention_offers_policy.txt`) | Observed Count |
| --- | --- | ---: |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Auto-renew setup call and 7 day grace extension | 4 |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months >= 12` | Loyalty discount of 15% on next 3 recharges | 4 |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months < 12` | Free add-on pack for 2 months | 6 |
| `risk_band` is `Medium` or `Low` | No retention offer applies; keep monitoring | 1 |

## Limitations and Next Steps
- **Synthetic data:** All subscribers, recharges, tickets, and policies come from `generate_data.py`, so model behaviour reflects simulated rules rather than real customer noise and edge cases.
- **Single observation window:** Features and churn outcomes come from one snapshot (`2026-03-31` predicting April 2026), without out-of-time multi-month backtesting.
- **Offline deterministic mock LLM:** Part D runs against `mock_llm.py` instead of a live LLM endpoint; real API runs may show different failure modes, latencies, and phrasing variance (`LLM_MODE=live` is wired via environment variables for live testing).
- **Retrospective priority list:** `outputs/retention_priority.csv` and `outputs/retention_briefs.jsonl` are built on Part B's held-out test subscribers whose churn labels are already known, illustrating the workflow rather than serving as a forward-looking live evaluation.
- **Thin retrieval rejection margin:** The gap between the lowest answerable (`0.334`) and highest unanswerable (`0.304`) cosine similarity is only `0.030`, so borderline out-of-scope queries could flip across threshold with a different embedding model.
