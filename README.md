# Tata Play Subscriber Retention & Support Copilot

## Overview
Capstone project for Tata Play Subscriber Retention & Support Copilot. Currently implements **Part A (Data Foundation: Audit, Clean, Store, Query)**; Parts B, C, and D will be added subsequently.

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
_Not yet implemented._

## Part C
_Not yet implemented._

## Part D
_Not yet implemented._

## Limitations and Next Steps
- Only Part A (data foundation: audit, cleaning, SQLite storage, and SQL verification) is currently completed.
- Next steps: implement Parts B, C, and D to produce `outputs/*`.
