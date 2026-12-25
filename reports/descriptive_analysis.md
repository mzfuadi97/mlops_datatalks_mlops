# NOVA Group Prediction — Descriptive Analysis & Power BI Guide

Generated from `data/food_sample.parquet` (11,819 products) using the trained
Random Forest pipeline (`src/model.bin`) via `python src/export_powerbi.py`.

---

## 1. Dataset Overview

| Item | Value |
|---|---|
| Products | 11,819 |
| Features used by the model | 9 numeric + 1 categorical (`main_category`) |
| Target | `nova_group` (1–4) |
| Train / Test split | 9,455 / 2,364 (80/20, stratified, `random_state=42`) |
| Missing values in model features | 0 (missing nutrients were filled with 0 during curation) |

### Target distribution

| NOVA group | Label | Products | Share |
|---|---|---:|---:|
| 1 | Unprocessed or minimally processed foods | 1,450 | 12.27% |
| 2 | Processed culinary ingredients | 328 | 2.78% |
| 3 | Processed foods | 2,587 | 21.89% |
| 4 | Ultra-processed food and drink products | 7,454 | 63.07% |

**Insight:** the dataset is imbalanced — NOVA 4 dominates (~63%), while NOVA 2
is a small minority (~2.8%). This is why macro-F1 and `class_weight="balanced"`
are used instead of relying on accuracy alone.

---

## 2. Descriptive Statistics — Numeric Features (All Products)

| Feature | Mean | Std | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| energy_kcal_100g | 245.16 | 183.51 | 0 | 96.00 | 215.00 | 377.19 | 906.00 |
| fat_100g | 13.65 | 16.56 | 0 | 1.00 | 7.11 | 23.00 | 100.00 |
| saturated_fat_100g | 5.61 | 7.88 | 0 | 0.20 | 2.10 | 8.40 | 100.00 |
| carbohydrates_100g | 20.91 | 25.72 | 0 | 1.00 | 8.80 | 39.30 | 105.00 |
| sugars_100g | 11.08 | 18.08 | 0 | 0.50 | 2.40 | 13.30 | 105.00 |
| proteins_100g | 9.33 | 9.19 | 0 | 1.70 | 6.20 | 16.00 | 94.00 |
| fiber_100g | 1.20 | 2.87 | 0 | 0.00 | 0.00 | 1.30 | 41.40 |
| salt_100g | 1.15 | 4.00 | 0 | 0.08 | 0.60 | 1.40 | 106.68 |
| additives_n | 1.83 | 2.40 | 0 | 0.00 | 1.00 | 3.00 | 32 |

**Insight:** most nutritional variables are strongly right-skewed (mean > median,
large max values). The median product has 0 additives, while the upper quartile
has 3.

---

## 3. Nutrient Profile by NOVA Group (Means)

| NOVA | Products | Energy (kcal) | Fat (g) | Sat. fat (g) | Carbs (g) | Sugars (g) | Protein (g) | Fiber (g) | Salt (g) | Additives (mean) | Additives (median) | % with additives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,450 | 155.08 | 6.03 | 1.50 | 15.44 | 4.65 | 8.42 | 2.59 | 0.16 | 0.06 | 0.0 | 5.66% |
| 2 | 328 | 499.42 | 45.19 | 12.33 | 23.48 | 21.14 | 0.53 | 0.10 | 3.38 | 0.05 | 0.0 | 3.96% |
| 3 | 2,587 | 256.98 | 16.98 | 7.90 | 11.89 | 4.44 | 13.10 | 1.23 | 1.47 | 0.38 | 0.0 | 26.52% |
| 4 | 7,454 | 247.40 | 12.59 | 5.33 | 24.98 | 14.19 | 8.58 | 0.97 | 1.14 | 2.75 | 2.0 | 86.02% |

**Key findings:**

- **Additives are the clearest signal:** NOVA 4 averages **2.75 additives** and
  **86% of NOVA 4 products contain at least one additive**, versus **0.06**
  additives for NOVA 1 and **~5.7%** of products with additives. NOVA 2 and
  NOVA 3 average **0.05** and **0.38**.
- **NOVA 2 is a distinct "ingredient" profile:** very high energy (499 kcal),
  fat (45.2 g), saturated fat (12.3 g), and low protein (0.53 g) — consistent
  with oils, sugars, butter, and similar processed culinary ingredients.
- **NOVA 1 is the most natural profile:** lowest energy, low fat/salt/sugar,
  highest fiber (2.59 g) and protein (8.42 g).
- **NOVA 4 has the highest carbohydrate (24.98 g) and sugar (14.19 g) content**
  and the highest average additive count, matching ultra-processed formulas.
- **NOVA 3** sits in between: moderate fat (16.98 g), highest protein (13.10 g),
  and salt (1.47 g) — e.g., processed meats, cheeses, canned foods.

---

## 4. Correlation with Target (Pearson, all products)

| Feature | Pearson r with `nova_group` |
|---|---:|
| additives_n | **+0.4379** |
| sugars_100g | +0.1785 |
| carbohydrates_100g | +0.1478 |
| energy_kcal_100g | +0.0887 |
| saturated_fat_100g | +0.0806 |
| salt_100g | +0.0426 |
| fat_100g | +0.0194 |
| proteins_100g | -0.0007 |
| fiber_100g | **-0.1569** |

**Mutual information** (from the notebook) confirms the same ranking:
`additives_n` (0.294), `energy_kcal_100g` (0.200), `fat_100g` (0.190),
`salt_100g` (0.185), `saturated_fat_100g` (0.157), `proteins_100g` (0.155),
`sugars_100g` (0.139), `carbohydrates_100g` (0.138), `fiber_100g` (0.054).

**Insight:** no single nutrient is linearly dominant; the additive count is the
strongest univariate predictor, and fiber is negatively associated with NOVA
level (less processed foods contain more fiber). Non-linear models (RF/XGBoost)
capture the interaction between nutrients and category much better than a linear
baseline (macro-F1 0.73 → 0.86).

---

## 5. Category Insights (Top 10 by product count)

| Category | Products | Mean additives | Mean energy (kcal) | Mean sugars (g) | Mean salt (g) | Share NOVA 4 | Model accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| plant-based-foods-and-beverages | 2,864 | 0.97 | 238.42 | 9.28 | 0.91 | 42.07% | 0.9295 |
| dairies | 1,884 | 1.31 | 248.60 | 5.09 | 1.08 | 45.12% | 0.9666 |
| meats-and-their-products | 1,747 | 2.01 | 185.74 | 0.86 | 1.77 | 76.82% | 0.9662 |
| snacks | 1,476 | 3.30 | 420.87 | 33.04 | 0.57 | 90.79% | 0.9810 |
| unknown | 859 | 2.55 | 279.67 | 14.85 | 1.37 | 100.00% | 1.0000 |
| beverages-and-beverages-preparations | 693 | 1.00 | 71.44 | 8.32 | 0.10 | 49.93% | 0.8687 |
| seafood | 480 | 0.99 | 182.60 | 0.88 | 1.24 | 40.00% | 0.9438 |
| meals | 340 | 2.79 | 161.88 | 2.72 | 1.18 | 85.59% | 0.9853 |
| condiments | 293 | 1.85 | 208.17 | 9.64 | 5.69 | 61.43% | 0.9386 |
| desserts | 233 | 4.49 | 236.14 | 23.20 | 0.51 | 97.85% | 0.9914 |

**Insight:** desserts (4.49), snacks (3.30), and meals (2.79) have the highest
average additive counts, and almost all desserts (97.85%) and snacks (90.79%)
are NOVA 4. `unknown` category products in this sample are all NOVA 4. The model
is most accurate on desserts/snacks/meals and least accurate on beverages and
plant-based foods, where processed and unprocessed products look similar.

---

## 6. Model Performance (Test Set, n = 2,364)

**Selected model:** Random Forest (`n_estimators=400`, `max_depth=20`,
`min_samples_leaf=1`, `class_weight="balanced"`).

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NOVA 1 | 0.7933 | 0.9000 | 0.8433 | 290 |
| NOVA 2 | 0.9333 | 0.8485 | 0.8889 | 66 |
| NOVA 3 | 0.7859 | 0.7524 | 0.7688 | 517 |
| NOVA 4 | 0.9257 | 0.9188 | 0.9222 | 1,491 |
| **Macro avg** | 0.8595 | 0.8549 | **0.8558** | 2,364 |
| **Accuracy** | | | **0.8782** | 2,364 |

> Note: `overall accuracy` over all 11,819 rows is 95.56% because it includes
> training predictions. For reporting use **`dataset_split = "test"`** →
> **87.82% accuracy / 0.8558 macro-F1**.

### Confusion matrix (test set, counts)

| Actual \ Predicted | NOVA 1 | NOVA 2 | NOVA 3 | NOVA 4 |
|---|---:|---:|---:|---:|
| NOVA 1 | 261 | 0 | 14 | 15 |
| NOVA 2 | 5 | 56 | 3 | 2 |
| NOVA 3 | 34 | 1 | 389 | 93 |
| NOVA 4 | 29 | 3 | 89 | 1,370 |

**Error analysis (all rows):**

- 11,294 correct predictions (95.56% overall; 87.82% on test).
- 357 under-predictions (model predicts a lower NOVA group) vs 168
  over-predictions. Most under-predictions are NOVA 4 → NOVA 3 (142), and most
  over-predictions are NOVA 3 → NOVA 4 (122).
- NOVA 3 is the hardest class (recall 0.752): it overlaps with NOVA 4
  (93 test products) and NOVA 1 (34).
- Prediction confidence: 6,049 rows >90%, 3,173 at 75–90%, 2,221 at 50–75%,
  376 at <50% — low-confidence rows are good candidates for manual review in a
  dashboard.

---

## 7. Power BI — Data Files & Suggested Report

### Files in `reports/`

| File | Rows | Purpose |
|---|---:|---|
| `nova_powerbi.xlsx` | multi-sheet | One-file import: Predictions, Nova_Summary, Category_Summary, Confusion_Matrix, Class_Metrics, Descriptive_By_Nova, Correlations, Error_Pairs, Model_Info |
| `predictions_powerbi.csv` | 11,819 | Row-level predictions (fact table) |
| `nova_summary.csv` | 4 | Descriptive + accuracy per actual NOVA group |
| `category_summary.csv` | 180 | Descriptive + accuracy per main category |
| `confusion_matrix.csv` | 4 | Confusion matrix (test set) |
| `class_metrics_test.csv` | 7 | Precision/recall/F1 per class (test set) |
| `descriptive_overall.csv` | 9 | Overall numeric descriptive statistics |
| `descriptive_by_nova_group.csv` | 4 | Mean/median/std per feature per group |
| `correlations.csv` | 9 | Pearson correlation with NOVA group |
| `error_pairs.csv` | 15 | Counts of actual → predicted pairs |
| `model_info.csv` | 8 | Key model metadata |
| `figures/*.png` | — | Charts (distribution, confusion matrix, additives) |

### Data dictionary — `predictions_powerbi.csv` / sheet `Predictions`

| Column | Type | Description |
|---|---|---|
| `product_code` | text | Open Food Facts product code |
| `dataset_split` | text | `train` or `test` (same split as `src/train.py`) |
| `main_category` | text | Product main category |
| 9 numeric columns | decimal | Nutrients per 100 g + `additives_n` |
| `actual_nova_group` | integer | True NOVA group (1–4) |
| `actual_label` | text | Human-readable NOVA label |
| `predicted_nova_group` | integer | Model prediction (1–4) |
| `predicted_label` | text | Human-readable predicted label |
| `is_correct` | 0/1 | 1 if prediction matches actual |
| `error_type` | text | `Correct`, `Under-predicted`, `Over-predicted` |
| `prob_nova_1` … `prob_nova_4` | decimal | Model probabilities per class |
| `prediction_confidence` | decimal | Max probability |
| `confidence_band` | text | `<50%`, `50-75%`, `75-90%`, `>90%` |

### Steps in Power BI Desktop

1. **Get Data → Excel workbook** → `reports/nova_powerbi.xlsx` (or CSV
   `reports/predictions_powerbi.csv`). Load `Predictions` and the summary sheets.
2. If loading CSVs separately, create one-to-many relation:
   `Predictions[main_category]` → `Category_Summary[main_category]`; and
   `Predictions[actual_nova_group]` → `Nova_Summary[nova_group]`.
3. Set `actual_nova_group`, `predicted_nova_group` as whole numbers; category and
   label columns as text.
4. Add DAX measures:

```dax
Total Products = COUNTROWS(Predictions)

Accuracy = AVERAGE(Predictions[is_correct])

Test Accuracy =
CALCULATE(AVERAGE(Predictions[is_correct]), Predictions[dataset_split] = "test")

Under-Predicted = CALCULATE(COUNTROWS(Predictions), Predictions[error_type] = "Under-predicted")

Over-Predicted = CALCULATE(COUNTROWS(Predictions), Predictions[error_type] = "Over-predicted")

High Confidence Share =
DIVIDE(
    CALCULATE(COUNTROWS(Predictions), Predictions[confidence_band] = ">90%"),
    COUNTROWS(Predictions)
)

NOVA 4 Share = DIVIDE(CALCULATE(COUNTROWS(Predictions), Predictions[actual_nova_group] = 4), COUNTROWS(Predictions))
```

5. **Suggested report layout — “NOVA Overview”**
   - KPI cards: Total Products, Test Accuracy (0.878), Macro-F1 (0.856 via
     `Model_Info`), High Confidence Share, NOVA 4 Share.
   - **Clustered bar chart:** Products by `actual_nova_group` (use `Nova_Summary`).
   - **Donut chart:** Share of NOVA groups (`Nova_Summary[share_pct]`).
   - **Line/column combo or scatter:** Mean additives, energy, and sugars by NOVA
     group (`Nova_Summary`).
   - **Stacked bar:** Products by `main_category` split by `actual_nova_group`
     (top 10 categories by products).
   - **Heatmap / matrix:** `Confusion_Matrix` sheet (actual rows × predicted
     columns) or a matrix visual on `Predictions` with
     `actual_nova_group` rows and `predicted_nova_group` columns.
   - **Bar chart:** `error_type` counts (Correct / Under-predicted /
     Over-predicted), filter `dataset_split = "test"`.
   - **Scatter plot:** X = `additives_n`, Y = `prediction_confidence`,
     color = `predicted_label` (use `Predictions`).

6. **Slicers:** `main_category`, `dataset_split`, `confidence_band`,
   `error_type`.

7. **Extra page — “Model & Data Quality”:** `Class_Metrics` table, `Model_Info`
   key/value cards, `Correlations` bar chart, and a table of low-confidence
   products (`prediction_confidence < 0.5`) for review.

### Power BI-specific notes

- Use **`dataset_split = "test"`** when reporting accuracy/F1 so the metric is
  honest (87.82% test accuracy vs 95.56% including training rows).
- NOVA 2 has only 66 test products; avoid drawing conclusions from small slices
  without showing sample sizes.
- Categories are long strings (180 distinct values); use Top-N filter (Top 10 by
  `products`) on charts.
- The workbook `nova_powerbi.xlsx` is self-contained; the CSV files are provided
  for incremental refresh or custom modeling.

---

## 8. How to Regenerate Everything

```bash
pip install -r requirements.txt
python src/train.py          # retrains model.bin + metrics.json (optional)
python src/export_powerbi.py # regenerates all reports/ files and figures
```
