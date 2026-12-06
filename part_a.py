"""Part A: Data Foundation — Audit, Clean, Store, Query."""

import os
import shutil
import sqlite3
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

CITY_MAP = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def report_table_overview(name: str, df: pd.DataFrame) -> None:
    """Print shape, data types, and missing-value count and percentage per column."""
    print(f"\n--- {name} Overview ---")
    print(f"Shape: {df.shape}")
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": missing_count,
        "missing_pct": missing_pct,
    })
    print(summary.to_string())


def audit_raw(subs_raw: pd.DataFrame, rech_raw: pd.DataFrame) -> None:
    """Task 2: Audit raw subscribers and recharges tables."""
    print("=" * 60)
    print("TASK 2: AUDIT RAW TABLES")
    print("=" * 60)

    report_table_overview("subscribers.csv (raw)", subs_raw)
    report_table_overview("recharges.csv (raw)", rech_raw)

    subs_dups = int(subs_raw.duplicated().sum())
    subs_distinct_id = int(subs_raw["subscriber_id"].nunique())
    subs_blank_age = int(subs_raw["age"].isna().sum())
    subs_invalid_age = int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
    subs_blank_pay = int(subs_raw["payment_mode"].isna().sum())
    subs_city_spellings = int(subs_raw["city"].nunique())
    subs_autorenew_spellings = int(subs_raw["auto_renew"].nunique())
    subs_blank_next = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    print("\nSubscribers audit figures:")
    print(f"  Rows: {len(subs_raw)}")
    print(f"  Exact duplicate rows: {subs_dups}")
    print(f"  Distinct subscriber_id: {subs_distinct_id}")
    print(f"  Blank age: {subs_blank_age}")
    print(f"  Age values outside 10-100: {subs_invalid_age}")
    print(f"  Blank payment_mode: {subs_blank_pay}")
    print(f"  Distinct raw city spellings: {subs_city_spellings}")
    print(f"  Distinct raw auto_renew spellings: {subs_autorenew_spellings}")
    print(f"  Blank next_cycle_recharge_inr: {subs_blank_next}")

    rech_dups = int(rech_raw.duplicated().sum())
    rech_distinct_id = int(rech_raw["recharge_id"].nunique())
    rech_non_numeric = int(pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum())
    rech_status_spellings = int(rech_raw["status"].nunique())
    rech_orphan_subs = int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())

    print("\nRecharges audit figures:")
    print(f"  Rows: {len(rech_raw)}")
    print(f"  Exact duplicate rows: {rech_dups}")
    print(f"  Distinct recharge_id: {rech_distinct_id}")
    print(f"  Non-numeric amount_inr values: {rech_non_numeric}")
    print(f"  Distinct raw status spellings: {rech_status_spellings}")
    print(f"  Rows with subscriber_id not in subscribers.csv: {rech_orphan_subs}")


def clean_subscribers(subs_raw: pd.DataFrame) -> pd.DataFrame:
    """Task 3: Clean subscribers without filling missing values."""
    print("\n" + "=" * 60)
    print("TASK 3: CLEAN SUBSCRIBERS")
    print("=" * 60)

    df = subs_raw.drop_duplicates().copy()
    dups_removed = len(subs_raw) - len(df)

    # Standardise city: trim spaces, ignore case, map variants to 7 canonical cities
    raw_city = df["city"].copy()
    df["city"] = df["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    city_changed = int((raw_city != df["city"]).sum())

    # Map auto_renew to Yes / No
    raw_auto = df["auto_renew"].copy()
    df["auto_renew"] = df["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)
    auto_changed = int((raw_auto != df["auto_renew"]).sum())

    # Turn every age outside 10-100 into a missing value (do not impute)
    out_of_range_mask = (df["age"] < 10) | (df["age"] > 100)
    ages_nulled = int(out_of_range_mask.sum())
    df.loc[out_of_range_mask, "age"] = pd.NA
    df["age"] = df["age"].astype("Int64")

    print(f"  Exact duplicate rows removed: {dups_removed} ({len(df)} remain)")
    print(f"  city values standardized: {city_changed}")
    print(f"  auto_renew values standardized: {auto_changed}")
    print(f"  Out-of-range age values set to missing: {ages_nulled}")

    print("\nCleaned city counts:")
    print(df["city"].value_counts().to_string())
    print("\nCleaned auto_renew counts:")
    print(df["auto_renew"].value_counts().to_string())
    print(f"\nRemaining missing age: {int(df['age'].isna().sum())}")
    print(f"Remaining missing payment_mode: {int(df['payment_mode'].isna().sum())}")
    churned_count = int(df["churned"].sum())
    churned_pct = churned_count / len(df) * 100
    print(f"Churned subscribers: {churned_count} ({churned_pct:.2f}%)")

    return df


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> pd.DataFrame:
    """Task 4: Clean recharges without filling unrelated missing values."""
    print("\n" + "=" * 60)
    print("TASK 4: CLEAN RECHARGES")
    print("=" * 60)

    df = rech_raw.drop_duplicates().copy()
    dups_removed = len(rech_raw) - len(df)

    valid_subs = set(subs_clean["subscriber_id"])
    orphan_mask = ~df["subscriber_id"].isin(valid_subs)
    orphans_removed = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].copy()

    # Lower-case status
    raw_status = df["status"].copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status != df["status"]).sum())

    # Convert amount_inr to numbers; rebuild unconvertible entries from monthly_recharge_inr
    numeric_amt = pd.to_numeric(df["amount_inr"], errors="coerce")
    bad_amt_mask = numeric_amt.isna()
    rebuilt_count = int(bad_amt_mask.sum())
    monthly_lookup = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    numeric_amt.loc[bad_amt_mask] = df.loc[bad_amt_mask, "subscriber_id"].map(monthly_lookup)
    df["amount_inr"] = numeric_amt.astype(int)

    # Parse recharge_date as a date
    df["recharge_date"] = pd.to_datetime(df["recharge_date"]).dt.strftime("%Y-%m-%d")

    print(f"  Exact duplicate rows removed: {dups_removed}")
    print(f"  Orphan subscriber rows removed: {orphans_removed} ({len(df)} remain)")
    print(f"  status values lower-cased/changed: {status_changed}")
    print(f"  amount_inr values rebuilt from monthly_recharge_inr: {rebuilt_count}")
    print(f"  recharge_date values parsed as YYYY-MM-DD dates: {len(df)}")

    print("\nCleaned status counts:")
    print(df["status"].value_counts().to_string())
    total_success_amt = int(df.loc[df["status"] == "success", "amount_inr"].sum())
    print(f"\nTotal successful recharge amount: INR {total_success_amt:,}")

    return df


def save_clean_tables(
    subs_clean: pd.DataFrame, rech_clean: pd.DataFrame
) -> None:
    """Save clean CSVs to data/clean/."""
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subs_clean.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech_clean.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(
        os.path.join(RAW_DIR, "plans.csv"),
        os.path.join(CLEAN_DIR, "plans.csv"),
    )
    print(f"\nSaved clean CSVs to {CLEAN_DIR}/")


def store_and_query(
    subs_clean: pd.DataFrame, rech_clean: pd.DataFrame, plans_df: pd.DataFrame
) -> None:
    """Task 5: Write clean tables to SQLite and run the 4 queries from sql/queries.sql."""
    print("\n" + "=" * 60)
    print("TASK 5: STORE IN SQLITE AND RUN QUERIES")
    print("=" * 60)

    with sqlite3.connect(DB_PATH) as conn:
        subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)
        print(f"Wrote tables (subscribers, recharges, plans) to {DB_PATH}")

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()

        queries = [q.strip() for q in raw_sql.split(";") if q.strip()]
        if len(queries) != 4:
            raise ValueError(f"Expected 4 SQL queries in {SQL_PATH}, found {len(queries)}")

        q1 = pd.read_sql_query(queries[0], conn)
        q2 = pd.read_sql_query(queries[1], conn)
        q3 = pd.read_sql_query(queries[2], conn)
        q4 = pd.read_sql_query(queries[3], conn)

    print("\n--- Q1: Revenue by plan ---")
    print(q1.to_string(index=False))

    # Confirm one row of Q1 with pandas groupby
    merged = (
        rech_clean.loc[rech_clean["status"] == "success"]
        .merge(subs_clean[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
        .merge(plans_df[["plan_id", "plan_name"]], on="plan_id", how="inner")
    )
    gb = (
        merged.groupby("plan_name")
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", lambda s: round(s.mean(), 2)),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .loc[["Premium"]]
    )
    print("\nPandas groupby confirmation (Premium row):")
    print(gb.to_string())

    print("\n--- Q2: Subscribers who never successfully recharged ---")
    print(f"Total subscribers with no successful recharge: {len(q2)}")
    print(f"Of whom tenure_months = 0: {int((q2['tenure_months'] == 0).sum())}")

    print("\n--- Q3: Ranking within a city ---")
    rank1_counts = (
        q3.loc[q3["rank_num"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .sort_index()
    )
    rownum1_counts = (
        q3.loc[q3["row_num"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .sort_index()
    )
    print("Subscribers with RANK() = 1 per city:")
    print(rank1_counts.to_string())
    print("\nSubscribers with ROW_NUMBER() = 1 per city:")
    print(rownum1_counts.to_string())
    print("\nKolkata first four rows:")
    print(q3.loc[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n--- Q4: Running total for subscriber TP00010 ---")
    print(q4.to_string(index=False))
    print(f"Row count: {len(q4)}, final running_total: {int(q4['running_total'].iloc[-1])}")


def main() -> None:
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))
    plans_df = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_raw(subs_raw, rech_raw)
    subs_clean = clean_subscribers(subs_raw)
    rech_clean = clean_recharges(rech_raw, subs_clean)
    save_clean_tables(subs_clean, rech_clean)
    store_and_query(subs_clean, rech_clean, plans_df)


if __name__ == "__main__":
    main()
