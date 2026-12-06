"""Shared feature engineering for Part B churn model and Part D copilot."""

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUM_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]
CAT_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURE_COLS = NUM_FEATURES + CAT_FEATURES


def build_subscriber_features(
    subs: pd.DataFrame,
    rech: pd.DataFrame,
    snapshot_date: pd.Timestamp = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Join recharge features (n_success_6m, n_failed_6m, recency_days) as of snapshot_date."""
    df = subs.copy().replace({None: np.nan})
    rech_df = rech.copy()
    if not rech_df.empty:
        rech_df["recharge_date"] = pd.to_datetime(rech_df["recharge_date"])
        rech_df = rech_df.loc[rech_df["recharge_date"] <= snapshot_date]

    success = rech_df.loc[rech_df["status"] == "success"] if not rech_df.empty else rech_df
    failed = rech_df.loc[rech_df["status"] == "failed"] if not rech_df.empty else rech_df

    n_success = success.groupby("subscriber_id").size().rename("n_success_6m")
    n_failed = failed.groupby("subscriber_id").size().rename("n_failed_6m")
    if not success.empty:
        last_success = success.groupby("subscriber_id")["recharge_date"].max()
        recency = (snapshot_date - last_success).dt.days.rename("recency_days")
    else:
        recency = pd.Series(
            dtype="float64",
            index=pd.Index([], name="subscriber_id"),
            name="recency_days",
        )

    df = df.merge(n_success, on="subscriber_id", how="left")
    df = df.merge(n_failed, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = pd.to_numeric(df["recency_days"], errors="coerce")
    return df
