# Tata Play Subscriber Retention & Support Copilot

## Overview
Capstone project for Tata Play Subscriber Retention & Support Copilot. Currently implements **Part A (Data Foundation)** and **Part B (Churn Prediction You Can Trust)**; Parts C and D will be added subsequently.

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
_Not yet implemented._

## Part D
_Not yet implemented._

## Limitations and Next Steps
- Parts A (data foundation) and B (churn prediction, thresholding, and test scoring) are completed.
- Next steps: implement Parts C and D to produce the remaining `outputs/*` deliverables.
