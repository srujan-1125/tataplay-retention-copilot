"""Part C: Subscriber Segmentation & Revenue at Risk."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
COLLINEAR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

    # ------------------------------------------------------------------
    # Task 1: Cluster with K-means (K = 2..8)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("TASK 1: K-MEANS CLUSTERING (K = 2..8)")
    print("=" * 60)

    X_clust = subs[CLUSTER_COLS].copy()
    clust_scaler = StandardScaler()
    X_clust_scaled = clust_scaler.fit_transform(X_clust)

    print("  K |   inertia | silhouette")
    models_by_k = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust_scaled)
        sil = silhouette_score(X_clust_scaled, labels)
        models_by_k[k] = (km, labels)
        print(f"  {k} | {km.inertia_:9.1f} | {sil:10.3f}")

    chosen_k = 4
    km4, labels4 = models_by_k[chosen_k]
    print(f"\nChosen K = {chosen_k}")

    # ------------------------------------------------------------------
    # Task 2: Profile, name, and assign new subscriber by hand vs predict
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TASK 2: PROFILE, NAME AND ASSIGN (K = 4)")
    print("=" * 60)

    prof_df = subs[CLUSTER_COLS + ["churned"]].copy()
    prof_df["segment_id"] = labels4
    profile = (
        prof_df.groupby("segment_id")
        .agg(
            size=("churned", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .sort_index()
    )
    print("Cluster profiles (raw cluster numbers):")
    print(profile.to_string())

    # Identify segments strictly from data characteristics:
    # - highest mean_recharge -> Premium
    # - highest churn_rate -> At-Risk
    # - remaining two: higher mean_tenure / moderate recharge vs low hours / budget
    premium_id = int(profile["mean_recharge"].idxmax())
    at_risk_id = int(profile["churn_rate"].idxmax())
    remaining_ids = [i for i in profile.index if i not in (premium_id, at_risk_id)]
    # Distinguish remaining by mean_hours (engaged family/regular vs low-usage budget)
    remaining_sorted = sorted(
        remaining_ids, key=lambda i: profile.loc[i, "mean_hours"], reverse=True
    )
    engaged_id = int(remaining_sorted[0])
    budget_id = int(remaining_sorted[1])

    segment_names = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        engaged_id: "Loyal Engaged",
        budget_id: "Established Budget",
    }
    print("\nAssigned segment names:")
    for sid, name in sorted(segment_names.items()):
        row = profile.loc[sid]
        print(
            f"  segment_id={sid} -> {name:18s} | size={int(row['size'])}, "
            f"tenure={row['mean_tenure']:.2f}, hours={row['mean_hours']:.2f}, "
            f"recharge={row['mean_recharge']:.2f}, churn={row['churn_rate']*100:.2f}%"
        )

    # Hand assignment for new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_sub = np.array([[4.0, 15.0, 520.0]])
    new_sub_df = pd.DataFrame(new_sub, columns=CLUSTER_COLS)
    z_hand = (new_sub[0] - clust_scaler.mean_) / clust_scaler.scale_
    dists = np.linalg.norm(km4.cluster_centers_ - z_hand, axis=1)
    hand_cid = int(np.argmin(dists))
    predict_cid = int(km4.predict(clust_scaler.transform(new_sub_df))[0])

    print("\nNew subscriber hand assignment (tenure=4, hours=15, monthly_recharge=520):")
    print(f"  Standardised vector z: {np.round(z_hand, 4)}")
    for cid, d in enumerate(dists):
        print(f"  Distance to segment {cid} ({segment_names[cid]}): {d:.4f}")
    print(
        f"  Nearest by hand: segment {hand_cid} ({segment_names[hand_cid]}, dist={dists[hand_cid]:.4f}) "
        f"| kmeans.predict: {predict_cid} | Agrees: {hand_cid == predict_cid}"
    )

    segments_out = pd.DataFrame({
        "subscriber_id": subs["subscriber_id"],
        "segment_id": labels4,
        "segment_name": [segment_names[c] for c in labels4],
    })
    segments_path = os.path.join(OUT_DIR, "segments.csv")
    segments_out.to_csv(segments_path, index=False)
    print(f"\nWrote {segments_path} with {len(segments_out)} rows")

    # ------------------------------------------------------------------
    # Task 3: Collinearity, and a spend model with Ridge and Lasso
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TASK 3: COLLINEARITY, RIDGE & LASSO SPEND MODEL")
    print("=" * 60)

    corr_mat = subs[COLLINEAR_COLS].corr()
    print("Correlation matrix:")
    print(corr_mat.round(3).to_string())

    print("\nPairs with |corr| > 0.9:")
    for i in range(len(COLLINEAR_COLS)):
        for j in range(i + 1, len(COLLINEAR_COLS)):
            c1, c2 = COLLINEAR_COLS[i], COLLINEAR_COLS[j]
            val = corr_mat.loc[c1, c2]
            if abs(val) > 0.9:
                print(f"  {c1} -- {c2}: {val:.3f}")

    # Task 3b: Predict next_cycle_recharge_inr for churned == 0
    stayers = subs.loc[subs["churned"] == 0].copy()
    X_spend = stayers[SPEND_FEATURES]
    y_spend = stayers["next_cycle_recharge_inr"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_spend, y_spend, test_size=0.2, random_state=42
    )
    print(f"\nSpend model split (churned == 0): train={len(X_tr)}, test={len(X_te)}")

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    ols_cv_r2 = float(cross_val_score(ols_pipe, X_tr, y_tr, cv=5, scoring="r2").mean())
    ols_pipe.fit(X_tr, y_tr)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        param_grid={"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_tr, y_tr)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        param_grid={"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_tr, y_tr)

    models_eval = [
        ("LinearRegression", "-", ols_cv_r2, ols_pipe),
        (
            "Ridge",
            ridge_grid.best_params_["model__alpha"],
            float(ridge_grid.best_score_),
            ridge_grid.best_estimator_,
        ),
        (
            "Lasso",
            lasso_grid.best_params_["model__alpha"],
            float(lasso_grid.best_score_),
            lasso_grid.best_estimator_,
        ),
    ]
    print("\nRegression comparison:")
    for name, alpha, cv_r2, est in models_eval:
        preds = est.predict(X_te)
        te_r2 = r2_score(y_te, preds)
        te_mae = mean_absolute_error(y_te, preds)
        te_rmse = root_mean_squared_error(y_te, preds)
        print(
            f"  {name:16s} | best_alpha={str(alpha):5s} | CV_R2={cv_r2:.4f} | "
            f"test_R2={te_r2:.4f} | MAE={te_mae:.2f} | RMSE={te_rmse:.2f}"
        )

    # Task 3c: Lasso zero coefficients
    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["model"].coef_,
        index=SPEND_FEATURES,
    )
    print("\nLasso coefficients (standardised features):")
    print(lasso_coefs.round(4).to_string())
    zero_feats = list(lasso_coefs[lasso_coefs == 0].index)
    print(f"Exactly zero coefficients: {zero_feats}")

    # Task 3d: Stability experiment (5 x 80% subsamples of training rows)
    hw_idx = SPEND_FEATURES.index("hours_watched_per_week")
    ols_hw_coefs, ridge_hw_coefs = [], []
    for k in range(5):
        X_sub = X_tr.sample(frac=0.8, random_state=k)
        y_sub = y_tr.loc[X_sub.index]

        p_ols = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        p_ols.fit(X_sub, y_sub)
        ols_hw_coefs.append(p_ols.named_steps["model"].coef_[hw_idx])

        p_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        p_ridge.fit(X_sub, y_sub)
        ridge_hw_coefs.append(p_ridge.named_steps["model"].coef_[hw_idx])

    ols_pop_std = float(np.std(ols_hw_coefs, ddof=0))
    ridge_pop_std = float(np.std(ridge_hw_coefs, ddof=0))
    print("\nStability experiment (hours_watched_per_week standardised coef across 5 subsamples):")
    print(f"  LinearRegression coefs: {[round(float(c), 3) for c in ols_hw_coefs]} -> pop std (ddof=0) = {ols_pop_std:.2f}")
    print(f"  Ridge(alpha=30)  coefs: {[round(float(c), 3) for c in ridge_hw_coefs]} -> pop std (ddof=0) = {ridge_pop_std:.2f}")

    # ------------------------------------------------------------------
    # Task 4: Revenue at risk (480 test subscribers from Part B)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TASK 4: REVENUE AT RISK & RETENTION PRIORITY (TOP 15)")
    print("=" * 60)

    best_ridge = ridge_grid.best_estimator_
    test_merged = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
    test_merged = test_merged.merge(
        segments_out[["subscriber_id", "segment_name"]], on="subscriber_id", how="left"
    )
    test_merged["predicted_next_recharge_inr"] = np.round(
        best_ridge.predict(test_merged[SPEND_FEATURES]), 2
    )
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[priority_cols]
        .reset_index(drop=True)
    )
    priority_path = os.path.join(OUT_DIR, "retention_priority.csv")
    top15.to_csv(priority_path, index=False)

    total_rar = float(top15["revenue_at_risk_inr"].sum())
    churned_top15 = int(top15["churned"].sum())
    print(top15.to_string(index=False))
    print(f"\nWrote {priority_path} with {len(top15)} rows")
    print(f"Sum of revenue_at_risk_inr (top 15): INR {total_rar:,.2f}")
    print(f"Actually churned in top 15: {churned_top15} of 15")


if __name__ == "__main__":
    main()
