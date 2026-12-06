"""Part B: Churn Prediction You Can Trust."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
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
LEAKAGE_FEATURES = ["closure_request_logged", "next_cycle_recharge_inr"]
TARGET = "churned"

FN_COST = 1200
FP_COST = 300


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer with median+scaler for numeric and mode+OHE for categorical."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def build_modelling_table() -> pd.DataFrame:
    """Task 2a: Join recharge features as of 2026-03-31 onto clean subscribers."""
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech = rech.loc[rech["recharge_date"] <= SNAPSHOT_DATE].copy()

    success = rech.loc[rech["status"] == "success"]
    failed = rech.loc[rech["status"] == "failed"]

    n_success = success.groupby("subscriber_id").size().rename("n_success_6m")
    n_failed = failed.groupby("subscriber_id").size().rename("n_failed_6m")
    last_success = success.groupby("subscriber_id")["recharge_date"].max()
    recency = (SNAPSHOT_DATE - last_success).dt.days.rename("recency_days")

    df = subs.merge(n_success, on="subscriber_id", how="left")
    df = df.merge(n_failed, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    return df


def eval_threshold(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    """Compute confusion counts, metrics, and cost at a given probability threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = int(FN_COST * fn + FP_COST * fp)
    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "cost": cost,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = build_modelling_table()

    # Task 1: Class balance
    print("=" * 60)
    print("TASK 1 & 2: MODELLING TABLE, SPLIT, AND LEAKAGE")
    print("=" * 60)
    n_total = len(df)
    n_churn = int(df[TARGET].sum())
    print(f"Class balance: {n_churn} of {n_total} ({n_churn / n_total * 100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")
    print(f"Numeric features ({len(NUM_FEATURES)}): {NUM_FEATURES}")
    print(f"Categorical features ({len(CAT_FEATURES)}): {CAT_FEATURES}")

    # Task 2b: Three-way stratified split (60% train / 20% val / 20% test)
    y = df[TARGET]
    trainval_idx, test_idx = train_test_split(
        df.index, test_size=0.2, stratify=y, random_state=42
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.25, stratify=y.loc[trainval_idx], random_state=42
    )

    df_train = df.loc[train_idx].copy()
    df_val = df.loc[val_idx].copy()
    df_test = df.loc[test_idx].copy()

    print(
        f"Split sizes (train/val/test): {len(df_train)} / {len(df_val)} / {len(df_test)}"
    )
    print(
        f"Churners (train/val/test): {int(df_train[TARGET].sum())} / "
        f"{int(df_val[TARGET].sum())} / {int(df_test[TARGET].sum())}"
    )

    # Task 2c: Leakage proof on validation set
    leaky_prep = make_preprocessor(
        NUM_FEATURES + ["next_cycle_recharge_inr"],
        CAT_FEATURES + ["closure_request_logged"],
    )
    leaky_pipe = Pipeline([
        ("prep", leaky_prep),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_cols = NUM_FEATURES + CAT_FEATURES + LEAKAGE_FEATURES
    leaky_pipe.fit(df_train[leaky_cols], df_train[TARGET])
    leaky_preds = leaky_pipe.predict(df_val[leaky_cols])

    clean_cols = NUM_FEATURES + CAT_FEATURES
    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(df_train[clean_cols], df_train[TARGET])
    clean_preds = clean_rf_pipe.predict(df_val[clean_cols])

    print("\nLeakage experiment (validation set):")
    print(
        f"  With leakage    -> accuracy={accuracy_score(df_val[TARGET], leaky_preds):.3f}, "
        f"F1={f1_score(df_val[TARGET], leaky_preds):.3f}"
    )
    print(
        f"  Without leakage -> accuracy={accuracy_score(df_val[TARGET], clean_preds):.3f}, "
        f"F1={f1_score(df_val[TARGET], clean_preds):.3f}"
    )

    # Task 3: Preprocess without leakage (fit on training rows only)
    print("\n" + "=" * 60)
    print("TASK 3: PREPROCESS WITHOUT LEAKAGE")
    print("=" * 60)
    X_train = df_train[clean_cols]
    y_train = df_train[TARGET]
    X_val = df_val[clean_cols]
    y_val = df_val[TARGET]
    X_test = df_test[clean_cols]
    y_test = df_test[TARGET]

    preprocessor = make_preprocessor(NUM_FEATURES, CAT_FEATURES)
    X_train_tx = preprocessor.fit_transform(X_train)
    X_val_tx = preprocessor.transform(X_val)

    num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    num_scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    age_idx = NUM_FEATURES.index("age")
    tenure_idx = NUM_FEATURES.index("tenure_months")

    print(f"Transformed output columns: {X_train_tx.shape[1]}")
    print(f"Learned median age (train imputer): {num_imputer.statistics_[age_idx]:.1f}")
    print(
        f"Scaler mean tenure_months (train): {num_scaler.mean_[tenure_idx]:.2f} "
        f"vs full-data mean: {df['tenure_months'].mean():.2f}"
    )
    print(
        f"Missing values remaining (train/val): "
        f"{int(np.isnan(X_train_tx).sum())} / {int(np.isnan(X_val_tx).sum())}"
    )

    # Task 4: Baseline, simple models, and overfitting
    print("\n" + "=" * 60)
    print("TASK 4: BASELINE, SIMPLE MODELS, AND OVERFITTING")
    print("=" * 60)

    maj_preds = np.zeros(len(y_val), dtype=int)
    print(
        f"Majority-class baseline (always stays): "
        f"val accuracy={accuracy_score(y_val, maj_preds):.3f}, "
        f"val F1={f1_score(y_val, maj_preds, zero_division=0):.3f}"
    )

    lr_pipe = Pipeline([
        ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_val_preds = lr_pipe.predict(X_val)
    print(
        f"LogisticRegression(max_iter=1000): "
        f"accuracy={accuracy_score(y_val, lr_val_preds):.3f}, "
        f"precision={precision_score(y_val, lr_val_preds):.3f}, "
        f"recall={recall_score(y_val, lr_val_preds):.3f}, "
        f"F1={f1_score(y_val, lr_val_preds):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    print(
        f"Unrestricted DecisionTree: "
        f"train accuracy={accuracy_score(y_train, dt_unres.predict(X_train)):.3f}, "
        f"val F1={f1_score(y_val, dt_unres.predict(X_val)):.3f}"
    )
    print(
        f"Default RandomForest(100): "
        f"train accuracy={accuracy_score(y_train, clean_rf_pipe.predict(X_train)):.3f}, "
        f"val F1={f1_score(y_val, clean_preds):.3f}"
    )

    print("\nDecisionTree max_depth sweep (1..10):")
    print("  depth | train_acc | val_f1")
    for depth in range(1, 11):
        dt_d = Pipeline([
            ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ])
        dt_d.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(X_train))
        va_f1 = f1_score(y_val, dt_d.predict(X_val))
        print(f"  {depth:5d} | {tr_acc:9.3f} | {va_f1:6.3f}")

    # Task 5: Tune with cross-validation (training rows only)
    print("\n" + "=" * 60)
    print("TASK 5: TUNE WITH CROSS-VALIDATION (TRAIN ONLY)")
    print("=" * 60)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    lr_std = lr_grid.cv_results_["std_test_score"][lr_best_idx]
    print(
        f"LogisticRegression GridSearch: combinations={len(lr_grid.cv_results_['params'])}, "
        f"fits={len(lr_grid.cv_results_['params']) * 5}"
    )
    print(
        f"  Best params: {lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std {lr_std:.3f})"
    )
    for p, m, s in zip(
        lr_grid.cv_results_["params"],
        lr_grid.cv_results_["mean_test_score"],
        lr_grid.cv_results_["std_test_score"],
    ):
        print(f"    {p}: mean F1={m:.3f}, std={s:.3f}")

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUM_FEATURES, CAT_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    rf_std = rf_grid.cv_results_["std_test_score"][rf_best_idx]
    print(
        f"\nRandomForest GridSearch: combinations={len(rf_grid.cv_results_['params'])}, "
        f"fits={len(rf_grid.cv_results_['params']) * 5}"
    )
    print(
        f"  Best params: {rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std {rf_std:.3f})"
    )

    # Task 6: Choose alert threshold by cost on validation set, then evaluate once on test set
    print("\n" + "=" * 60)
    print("TASK 6: COST-BASED THRESHOLD (VAL) & SINGLE TEST EVALUATION")
    print("=" * 60)
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    best_rf = rf_grid.best_estimator_
    best_lr = lr_grid.best_estimator_

    rf_val_probs = best_rf.predict_proba(X_val)[:, 1]
    lr_val_probs = best_lr.predict_proba(X_val)[:, 1]

    rf_val_curve = [eval_threshold(y_val, rf_val_probs, t) for t in thresholds]
    lr_val_curve = [eval_threshold(y_val, lr_val_probs, t) for t in thresholds]

    rf_best_val = min(rf_val_curve, key=lambda r: r["cost"])
    lr_best_val = min(lr_val_curve, key=lambda r: r["cost"])

    print(
        f"Validation best threshold -> RandomForest: {rf_best_val['threshold']:.2f} "
        f"(val cost INR {rf_best_val['cost']:,})"
    )
    print(
        f"Validation best threshold -> LogisticRegression: {lr_best_val['threshold']:.2f} "
        f"(val cost INR {lr_best_val['cost']:,})"
    )

    rf_test_probs = best_rf.predict_proba(X_test)[:, 1]
    lr_test_probs = best_lr.predict_proba(X_test)[:, 1]

    rf_test_res = eval_threshold(y_test, rf_test_probs, rf_best_val["threshold"])
    lr_test_res = eval_threshold(y_test, lr_test_probs, lr_best_val["threshold"])

    no_action_cost = int(FN_COST * y_test.sum())
    offer_all_cost = int(FP_COST * (len(y_test) - y_test.sum()))
    print(f"\nTest reference policies:")
    print(f"  No action cost: INR {no_action_cost:,}")
    print(f"  Offer everybody cost: INR {offer_all_cost:,}")

    for label, res in [("RandomForest", rf_test_res), ("LogisticRegression", lr_test_res)]:
        print(
            f"\nTest result ({label} @ threshold {res['threshold']:.2f}): "
            f"TN={res['tn']} / FP={res['fp']} / FN={res['fn']} / TP={res['tp']}, "
            f"precision={res['precision']:.3f}, recall={res['recall']:.3f}, "
            f"F1={res['f1']:.3f}, cost=INR {res['cost']:,} "
            f"({res['cost'] / no_action_cost * 100:.1f}% of no-action)"
        )

    # Select model using validation cost (not test result)
    if rf_best_val["cost"] <= lr_best_val["cost"]:
        selected_name = "RandomForest"
        selected_model = best_rf
        selected_threshold = rf_best_val["threshold"]
        selected_test_probs = rf_test_probs
    else:
        selected_name = "LogisticRegression"
        selected_model = best_lr
        selected_threshold = lr_best_val["threshold"]
        selected_test_probs = lr_test_probs

    print(f"\nSelected model (by lowest validation cost): {selected_name}")

    # Task 7: Explain, persist, and score
    print("\n" + "=" * 60)
    print("TASK 7: EXPLAIN, PERSIST AND SCORE")
    print("=" * 60)

    rf_feat_names = best_rf.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.Series(
        best_rf.named_steps["clf"].feature_importances_, index=rf_feat_names
    ).sort_values(ascending=False)
    print("Top 5 RandomForest feature importances:")
    print(rf_importances.head(5).to_string())

    lr_feat_names = best_lr.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(
        best_lr.named_steps["clf"].coef_[0], index=lr_feat_names
    )
    print("\nSelected LogisticRegression coefficients:")
    for feat in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"  {feat}: {lr_coefs[feat]:+.3f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded_model = joblib.load(model_path)
    orig_preds = (selected_test_probs >= selected_threshold).astype(int)
    reloaded_probs = reloaded_model.predict_proba(X_test)[:, 1]
    reloaded_preds = (reloaded_probs >= selected_threshold).astype(int)
    exact_match = bool(
        np.array_equal(orig_preds, reloaded_preds)
        and np.allclose(selected_test_probs, reloaded_probs)
    )
    print(f"\nSaved {model_path}; reloaded predictions match exactly: {exact_match}")

    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    test_scores = pd.DataFrame({
        "subscriber_id": df_test["subscriber_id"].values,
        "churn_probability": np.round(selected_test_probs, 6),
        "churned": y_test.values,
    })
    test_scores.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} with {len(test_scores)} rows")


if __name__ == "__main__":
    main()
