import os
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "food_sample.parquet"
MODEL_PATH = ROOT / "src" / "model.bin"
METRICS_PATH = ROOT / "src" / "metrics.json"

NUMERIC_FEATURES = [
    "energy_kcal_100g",
    "fat_100g",
    "saturated_fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "proteins_100g",
    "fiber_100g",
    "salt_100g",
    "additives_n",
]
CATEGORICAL_FEATURES = ["main_category"]
TARGET = "nova_group"


def build_preprocessor():
    numeric = Pipeline(
        [
            ("scaler", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    macro_f1 = f1_score(y_test, preds, average="macro")
    print(f"[{name}] macro-F1 on test set: {macro_f1:.4f}")
    return macro_f1


def main():
    df = pd.read_parquet(DATA_PATH)
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["main_category"] = df["main_category"].fillna("unknown").astype(str)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    # Encode NOVA groups 1..4 as 0..3 so that XGBoost can train directly.
    y = df[TARGET].astype(int) - 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced"),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 12, 20],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        ),
        "xgboost": (
            XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
            ),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [4, 6, 8],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
        ),
    }

    results = {}
    best_name, best_model, best_score = None, None, -1.0

    for name, (estimator, param_grid) in candidates.items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_grid,
            n_iter=6,
            scoring="f1_macro",
            cv=cv,
            random_state=42,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        score = evaluate(name, search.best_estimator_, X_test, y_test)
        results[name] = {
            "best_cv_macro_f1": float(search.best_score_),
            "test_macro_f1": float(score),
            "best_params": {
                k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                for k, v in search.best_params_.items()
            },
        }
        print(f"  best params: {search.best_params_}")
        if score > best_score:
            best_name, best_model, best_score = name, search.best_estimator_, score

    print("\nSelected model:", best_name)
    print(classification_report(y_test, best_model.predict(X_test), digits=3))

    joblib.dump(best_model, MODEL_PATH, compress=3)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_model": best_name,
                "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
                "target_mapping": {"0": 1, "1": 2, "2": 3, "3": 4},
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
