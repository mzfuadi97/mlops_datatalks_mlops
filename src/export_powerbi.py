"""Export NOVA prediction results and descriptive analysis for Power BI."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "food_sample.parquet"
MODEL_PATH = ROOT / "src" / "model.bin"
METRICS_PATH = ROOT / "src" / "metrics.json"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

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

NOVA_LABELS = {
    1: "Unprocessed or minimally processed foods",
    2: "Processed culinary ingredients",
    3: "Processed foods",
    4: "Ultra-processed food and drink products",
}


def load_and_clean():
    df = pd.read_parquet(DATA_PATH).dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    df = df.drop_duplicates(subset=["code"]).reset_index(drop=True)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0)
    df["main_category"] = df["main_category"].fillna("unknown").astype(str)
    return df


def build_predictions(df, model):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET] - 1
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=y, random_state=42
    )
    split = np.full(len(df), "train", dtype=object)
    split[idx_test] = "test"

    encoded_pred = model.predict(X).astype(int)
    probs = model.predict_proba(X)
    classes = [int(c) + 1 for c in model.classes_]
    class_pos = {c: i for i, c in enumerate(classes)}

    out = df.copy()
    out["dataset_split"] = split
    out["actual_nova_group"] = df[TARGET]
    out["predicted_nova_group"] = encoded_pred + 1
    out["actual_label"] = out["actual_nova_group"].map(NOVA_LABELS)
    out["predicted_label"] = out["predicted_nova_group"].map(NOVA_LABELS)
    out["is_correct"] = (out["actual_nova_group"] == out["predicted_nova_group"]).astype(int)
    out["error_type"] = np.select(
        [
            out["is_correct"] == 1,
            out["predicted_nova_group"] < out["actual_nova_group"],
            out["predicted_nova_group"] > out["actual_nova_group"],
        ],
        ["Correct", "Under-predicted", "Over-predicted"],
        default="Unknown",
    )
    for c in [1, 2, 3, 4]:
        out[f"prob_nova_{c}"] = probs[:, class_pos[c]]
    out["prediction_confidence"] = out[
        [f"prob_nova_{c}" for c in [1, 2, 3, 4]]
    ].max(axis=1)
    out["confidence_band"] = pd.cut(
        out["prediction_confidence"],
        bins=[0, 0.5, 0.75, 0.9, 1.0],
        labels=["<50%", "50-75%", "75-90%", ">90%"],
        include_lowest=True,
    ).astype(str)
    out["product_code"] = out["code"].astype(str)

    ordered = [
        "product_code",
        "dataset_split",
        "main_category",
        *NUMERIC_FEATURES,
        "actual_nova_group",
        "actual_label",
        "predicted_nova_group",
        "predicted_label",
        "is_correct",
        "error_type",
        "prob_nova_1",
        "prob_nova_2",
        "prob_nova_3",
        "prob_nova_4",
        "prediction_confidence",
        "confidence_band",
    ]
    return out[ordered], out.iloc[idx_test]


def descriptive_tables(pred, test_pred):
    overall_rows = []
    for col in NUMERIC_FEATURES:
        s = pred[col]
        overall_rows.append(
            {
                "feature": col,
                "count": int(s.count()),
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "q25": s.quantile(0.25),
                "median": s.median(),
                "q75": s.quantile(0.75),
                "max": s.max(),
            }
        )
    overall = pd.DataFrame(overall_rows)

    by_group = (
        pred.groupby("actual_nova_group")[NUMERIC_FEATURES]
        .agg(["mean", "median", "std"])
        .round(3)
    )
    by_group.columns = [f"{a}_{b}" for a, b in by_group.columns]
    by_group = by_group.reset_index()

    summary_rows = []
    total = len(pred)
    for g in [1, 2, 3, 4]:
        sub = pred[pred["actual_nova_group"] == g]
        tsub = test_pred[test_pred["actual_nova_group"] == g]
        summary_rows.append(
            {
                "nova_group": g,
                "label": NOVA_LABELS[g],
                "products": len(sub),
                "share_pct": round(100 * len(sub) / total, 2),
                "mean_energy_kcal": round(sub["energy_kcal_100g"].mean(), 2),
                "mean_fat_g": round(sub["fat_100g"].mean(), 2),
                "mean_saturated_fat_g": round(sub["saturated_fat_100g"].mean(), 2),
                "mean_carbohydrates_g": round(sub["carbohydrates_100g"].mean(), 2),
                "mean_sugars_g": round(sub["sugars_100g"].mean(), 2),
                "mean_proteins_g": round(sub["proteins_100g"].mean(), 2),
                "mean_fiber_g": round(sub["fiber_100g"].mean(), 2),
                "mean_salt_g": round(sub["salt_100g"].mean(), 2),
                "mean_additives_n": round(sub["additives_n"].mean(), 2),
                "median_additives_n": sub["additives_n"].median(),
                "pct_with_additives": round(100 * (sub["additives_n"] > 0).mean(), 2),
                "test_accuracy": round(tsub["is_correct"].mean(), 4) if len(tsub) else 0,
                "mean_confidence": round(sub["prediction_confidence"].mean(), 4),
            }
        )
    nova_summary = pd.DataFrame(summary_rows)

    cat_summary = (
        pred.groupby("main_category")
        .agg(
            products=("product_code", "count"),
            mean_additives_n=("additives_n", "mean"),
            mean_energy_kcal=("energy_kcal_100g", "mean"),
            mean_sugars_g=("sugars_100g", "mean"),
            mean_salt_g=("salt_100g", "mean"),
            share_nova_4_pct=("actual_nova_group", lambda s: round(100 * (s == 4).mean(), 2)),
            accuracy=("is_correct", "mean"),
        )
        .reset_index()
        .sort_values("products", ascending=False)
    )
    cat_summary["accuracy"] = cat_summary["accuracy"].round(4)
    for c in ["mean_additives_n", "mean_energy_kcal", "mean_sugars_g", "mean_salt_g"]:
        cat_summary[c] = cat_summary[c].round(2)

    labels = [f"NOVA {g}" for g in [1, 2, 3, 4]]
    cm = confusion_matrix(
        test_pred["actual_nova_group"], test_pred["predicted_nova_group"], labels=[1, 2, 3, 4]
    )
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.index.name = "actual"
    cm_df = cm_df.reset_index()

    report = classification_report(
        test_pred["actual_nova_group"],
        test_pred["predicted_nova_group"],
        labels=[1, 2, 3, 4],
        target_names=labels,
        output_dict=True,
        digits=4,
    )
    class_metrics = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})

    corr = (
        pred[NUMERIC_FEATURES + ["actual_nova_group"]]
        .corr()["actual_nova_group"]
        .drop("actual_nova_group")
        .rename("pearson_corr_with_nova")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    corr["pearson_corr_with_nova"] = corr["pearson_corr_with_nova"].round(4)

    errors = (
        pred.groupby(["actual_nova_group", "predicted_nova_group"])
        .size()
        .reset_index(name="products")
        .sort_values("products", ascending=False)
    )

    return overall, by_group, nova_summary, cat_summary, cm_df, class_metrics, corr, errors


def make_figures(pred, test_pred, cm_df):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

    counts = pred["actual_nova_group"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([f"NOVA {g}" for g in counts.index], counts.values, color="#2a9d8f")
    ax.bar_label(bars)
    ax.set_title("Products per NOVA Group")
    ax.set_ylabel("Number of products")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "nova_distribution.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_df.drop(columns=["actual"]).values, cmap="Blues")
    labels = [f"NOVA {g}" for g in [1, 2, 3, 4]]
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm_df.drop(columns=["actual"]).values[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png")
    plt.close(fig)

    means = pred.groupby("actual_nova_group")["additives_n"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([f"NOVA {g}" for g in means.index], means.values, color="#e76f51")
    ax.bar_label(bars, fmt="%.2f")
    ax.set_title("Average Number of Additives per NOVA Group")
    ax.set_ylabel("Mean additives_n")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "additives_by_nova.png")
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean()
    model = joblib.load(MODEL_PATH)
    pred, test_pred = build_predictions(df, model)

    overall, by_group, nova_summary, cat_summary, cm_df, class_metrics, corr, errors = descriptive_tables(pred, test_pred)

    pred.to_csv(REPORT_DIR / "predictions_powerbi.csv", index=False)
    overall.to_csv(REPORT_DIR / "descriptive_overall.csv", index=False)
    by_group.to_csv(REPORT_DIR / "descriptive_by_nova_group.csv", index=False)
    nova_summary.to_csv(REPORT_DIR / "nova_summary.csv", index=False)
    cat_summary.to_csv(REPORT_DIR / "category_summary.csv", index=False)
    cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv", index=False)
    class_metrics.to_csv(REPORT_DIR / "class_metrics_test.csv", index=False)
    corr.to_csv(REPORT_DIR / "correlations.csv", index=False)
    errors.to_csv(REPORT_DIR / "error_pairs.csv", index=False)

    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    model_info = pd.DataFrame(
        [
            {"key": "selected_model", "value": metrics.get("selected_model")},
            {"key": "dataset_rows", "value": len(pred)},
            {"key": "train_rows", "value": int((pred["dataset_split"] == "train").sum())},
            {"key": "test_rows", "value": int((pred["dataset_split"] == "test").sum())},
            {"key": "test_accuracy", "value": round(test_pred["is_correct"].mean(), 4)},
            {"key": "test_macro_f1", "value": metrics.get("results", {}).get("random_forest", {}).get("test_macro_f1")},
            {"key": "random_state", "value": 42},
            {"key": "test_size", "value": 0.2},
        ]
    )
    model_info.to_csv(REPORT_DIR / "model_info.csv", index=False)

    xlsx = REPORT_DIR / "nova_powerbi.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pred.to_excel(writer, sheet_name="Predictions", index=False)
        nova_summary.to_excel(writer, sheet_name="Nova_Summary", index=False)
        cat_summary.to_excel(writer, sheet_name="Category_Summary", index=False)
        cm_df.to_excel(writer, sheet_name="Confusion_Matrix", index=False)
        class_metrics.to_excel(writer, sheet_name="Class_Metrics", index=False)
        by_group.to_excel(writer, sheet_name="Descriptive_By_Nova", index=False)
        corr.to_excel(writer, sheet_name="Correlations", index=False)
        errors.to_excel(writer, sheet_name="Error_Pairs", index=False)
        model_info.to_excel(writer, sheet_name="Model_Info", index=False)

    make_figures(pred, test_pred, cm_df)

    test_acc = test_pred["is_correct"].mean()
    print(f"Rows exported: {len(pred)} (train={int((pred['dataset_split']=='train').sum())}, test={len(test_pred)})")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Overall accuracy (all rows): {pred['is_correct'].mean():.4f}")
    print(f"Files written to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
