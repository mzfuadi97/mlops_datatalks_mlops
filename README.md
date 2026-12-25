# NOVA Group Prediction — Food Processing Classification

Capstone project for the DataTalks.Club ML Zoomcamp: predict the **NOVA group**
(level of food processing) from the nutritional profile per 100 g, additive
count, and main product category.

- **Dataset:** [Open Food Facts Product Database](https://huggingface.co/datasets/openfoodfacts/product-database)
- **Original data source:** [Open Food Facts](https://world.openfoodfacts.org/data) (ODbL database, DbCL contents)
- **Model:** tuned Random Forest — macro-F1 **0.856**, accuracy **0.878** on the test set
- **Serving:** FastAPI, containerized with Docker
- **Live API:** https://nova-group-predictor.onrender.com
- **Interactive docs:** https://nova-group-predictor.onrender.com/docs
- **Power BI output:** `reports/nova_powerbi.xlsx` + `reports/descriptive_analysis.md`

---

## 1. Problem Description

NOVA classifies foods into 4 groups based on the extent and purpose of
industrial processing:

| Class | Label |
|---|---|
| 1 | Unprocessed or minimally processed foods |
| 2 | Processed culinary ingredients |
| 3 | Processed foods |
| 4 | Ultra-processed food and drink products |

Many products do not state their NOVA class on the label. Regular consumption of
ultra-processed foods (NOVA 4) is associated with an increased risk of chronic
disease, so consumers and product-scanning apps need a fast way to estimate the
processing level.

**Solution:** a multiclass machine learning model that predicts the NOVA group
from nutrition facts that are easy to read on a label: energy, fat, saturated
fat, carbohydrates, sugars, proteins, fiber, salt (per 100 g), number of
additives, and the product category. The model is served as a REST API so it can
be used by consumer apps, barcode scanners, or food analysts.

**API output example:**

```json
{
  "nova_group": 4,
  "label": "Ultra-processed food and drink products",
  "probabilities": {"1": 0.0017, "2": 0.0008, "3": 0.0644, "4": 0.9332}
}
```

---

## 2. Data

The raw dataset contains ~4.88 million products (`food.parquet`, ~7.9 GB). For
this project a curated subset of **11,819 products** is stored in
`data/food_sample.parquet` with gzip compression (~0.5 MB), so it can be
committed and reproduced quickly.

Curation criteria:
- valid `nova_group` (1–4)
- read from 30 row groups (row groups 200–229) of the source parquet
- `completeness` is kept as metadata and is not used as a model feature

Final features:

| Column | Type | Description |
|---|---|---|
| `energy_kcal_100g` | float | Energy (kcal/100 g) |
| `fat_100g` | float | Total fat (g/100 g) |
| `saturated_fat_100g` | float | Saturated fat (g/100 g) |
| `carbohydrates_100g` | float | Carbohydrates (g/100 g) |
| `sugars_100g` | float | Sugars (g/100 g) |
| `proteins_100g` | float | Proteins (g/100 g) |
| `fiber_100g` | float | Fiber (g/100 g) |
| `salt_100g` | float | Salt (g/100 g) |
| `additives_n` | int | Number of additives |
| `main_category` | string | Main product category |
| `nova_group` | int | **Target** (1–4) |

Target distribution: NOVA 1 = 1,450, NOVA 2 = 328, NOVA 3 = 2,587, NOVA 4 = 7,454
(imbalanced dataset; NOVA 2 is the minority class).

### Re-downloading the data

The curated dataset is already included in the repo
(`data/food_sample.parquet`). To regenerate the subset:

```bash
python data/download_data.py
```

The script reads only the needed row groups directly from HuggingFace via HTTP
range requests (it does not download the full 7.9 GB file) and writes
`data/food_sample.parquet`.

---

## 3. EDA & Feature Importance (Summary)

Full analysis with charts is in [`notebooks/notebook.ipynb`](notebooks/notebook.ipynb)
(executed) and [`reports/descriptive_analysis.md`](reports/descriptive_analysis.md).

- **Missing values:** 0 in the curated subset (missing nutrients were filled
  with 0 during curation; duplicate product codes: 0).
- **Target distribution:** imbalanced — NOVA 4 dominates (~63%), NOVA 2 is the
  smallest (~2.8%).
- **Nutritional profile:** NOVA 4 has higher energy, sugars, saturated fat, and
  additives; NOVA 1 has more fiber and protein. NOVA 2 is dominated by fats/oils
  and sugars (mean energy 499 kcal, fat 45 g). NOVA 4 averages 2.75 additives
  with 86% of products containing at least one additive.
- **Correlation & Mutual Information:** the most informative features are
  `additives_n` (Pearson r 0.438, MI 0.294), `energy_kcal_100g` (MI 0.200),
  `fat_100g` (0.190), `salt_100g` (0.185), `saturated_fat_100g` (0.157),
  `proteins_100g` (0.155). `fiber_100g` is negatively correlated (-0.157).
- **Feature importance of the best model:** numeric features (especially
  additives, energy/fat/sugars) plus one-hot `main_category` contribute most.

---

## 4. Model Selection & Tuning

Split: 80% train / 20% test (stratified, `random_state=42`).
Preprocessing: `StandardScaler` for numeric features + `OneHotEncoder` for
`main_category`. Tuning: `RandomizedSearchCV` (3-fold stratified CV,
`f1_macro` scoring).

| Model | Best CV macro-F1 | Test macro-F1 |
|---|---|---|
| Logistic Regression (baseline) | 0.7246 | 0.7279 |
| XGBoost | 0.8432 | 0.8545 |
| **Random Forest (selected)** | **0.8429** | **0.8558** |

Best Random Forest parameters: `n_estimators=400`, `max_depth=20`,
`min_samples_leaf=1`, `class_weight="balanced"`.

Test-set classification report:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NOVA 1 | 0.793 | 0.900 | 0.843 | 290 |
| NOVA 2 | 0.933 | 0.848 | 0.889 | 66 |
| NOVA 3 | 0.786 | 0.752 | 0.769 | 517 |
| NOVA 4 | 0.926 | 0.919 | 0.922 | 1,491 |
| **Macro avg** | 0.860 | 0.855 | **0.856** | 2,364 |
| **Accuracy** | | | 0.878 | |

Note: NOVA 3 is the hardest class (F1 0.769) because its nutrient profile
overlaps NOVA 1/2/4. Macro-F1 is the primary metric so minority classes still
count. Full metrics are stored in `src/metrics.json`.

---

## 5. Running the Project

### 5.1 Environment (virtual environment)

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

### 5.2 Notebook (EDA & model selection)

```bash
pip install jupyter   # if not installed yet
jupyter notebook notebooks/notebook.ipynb
```

Or execute headless:

```bash
jupyter nbconvert --to notebook --execute notebooks/notebook.ipynb --inplace
```

### 5.3 Training script

```bash
python src/train.py
```

The script reads `data/food_sample.parquet`, tunes the three models, selects the
best one, and saves the final pipeline to `src/model.bin` and `src/metrics.json`.

### 5.4 Running the API locally

```bash
uvicorn src.predict:app --host 127.0.0.1 --port 9696
```

Test from another terminal:

```bash
python test_service.py http://127.0.0.1:9696
```

Manual request with curl:

```bash
curl -X POST http://127.0.0.1:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"energy_kcal_100g":250,"fat_100g":10,"saturated_fat_100g":4,"carbohydrates_100g":30,"sugars_100g":12,"proteins_100g":7,"fiber_100g":2,"salt_100g":0.8,"additives_n":2,"main_category":"snacks"}'
```

Interactive docs: `http://127.0.0.1:9696/docs`.

### 5.5 Docker

Build the image:

```bash
docker build -t nova-predictor .
```

Run the container (it listens on 7860, mapped to 9696 on the host):

```bash
docker run -it -p 9696:7860 nova-predictor
```

Test from the host:

```bash
python test_service.py http://127.0.0.1:9696
```

The Docker image installs only serving dependencies
(`requirements-docker.txt`) to keep it small; `requirements.txt` is for local
training, notebook, and reporting.

### 5.6 Power BI export & descriptive analysis

```bash
python src/export_powerbi.py
```

This generates all files in `reports/`:
- `nova_powerbi.xlsx` — multi-sheet workbook (Predictions, summaries, confusion
  matrix, class metrics, correlations, error pairs, model info)
- `predictions_powerbi.csv` — 11,819 row-level predictions with actual/predicted
  NOVA group, probabilities, confidence, error type, and train/test split
- summary CSVs (`nova_summary.csv`, `category_summary.csv`, …)
- `figures/*.png` charts
- narrative: [`reports/descriptive_analysis.md`](reports/descriptive_analysis.md)

The descriptive report includes the data dictionary, suggested Power BI report
pages, DAX measures, and interpretation notes (e.g., use
`dataset_split = "test"` for the honest 87.82% accuracy).

---

## 6. Project Structure

```text
.
├── data/
│   ├── download_data.py          # Curate dataset from HuggingFace
│   └── food_sample.parquet       # Curated dataset (11,819 rows)
├── notebooks/
│   └── notebook.ipynb            # EDA, feature importance, model tuning (executed)
├── src/
│   ├── train.py                  # Final training + model.bin export
│   ├── model.bin                 # Trained pipeline (joblib)
│   ├── metrics.json              # Evaluation results & best params
│   ├── predict.py                # FastAPI service
│   └── export_powerbi.py         # Power BI exports + descriptive reports
├── reports/
│   ├── nova_powerbi.xlsx         # Power BI workbook
│   ├── predictions_powerbi.csv   # Row-level predictions
│   ├── *_summary.csv, *.csv      # Descriptive tables
│   ├── figures/                  # PNG charts
│   └── descriptive_analysis.md   # Written analysis + Power BI guide
├── test_service.py               # API test script
├── Dockerfile
├── render.yaml                   # Render Blueprint (free Docker web service)
├── requirements.txt              # Full local env (training, notebook, reports)
├── requirements-docker.txt       # Serving-only deps for the Docker image
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 7. Cloud Deployment

The app is containerized and deployed to **Render** as a free Docker web service
(no credit card required: 750 instance-hours/month, 512 MB RAM, sleeps after
15 minutes idle). `Dockerfile` uses `${PORT:-7860}`, so it follows the port
assigned by Render.

**Live:** https://nova-group-predictor.onrender.com

- `GET /health` → `200 {"status":"ok"}`
- `POST /predict` → `200` (verified with `python test_service.py https://nova-group-predictor.onrender.com`)
- Swagger docs: https://nova-group-predictor.onrender.com/docs

### 7.1 Deploy to Render

1. Push the project to GitHub:
   ```bash
   git remote add origin https://github.com/<username>/nova-group-predictor.git
   git push -u origin main
   ```
2. Open [dashboard.render.com](https://dashboard.render.com) → **New → Web Service**
   → connect the GitHub repository (sign up with GitHub; no card needed).
3. Configuration:
   - **Runtime / Language:** Docker (detected from `Dockerfile`)
   - **Instance Type:** Free
   - **Region:** closest (e.g., Singapore)
4. Click **Deploy Web Service**. Render builds the image and runs
   `uvicorn src.predict:app --host 0.0.0.0 --port $PORT`.
5. Once status is *Live*, test from your machine:
   ```bash
   python test_service.py https://<service-name>.onrender.com
   ```
   The first request after idle may take ~1 minute to wake up.
6. Interactive docs: `https://<service-name>.onrender.com/docs`.

`render.yaml` in the repo can be used for Blueprint deployments with the same
settings.

### 7.2 Redeploying after a push (manual trigger)

Auto-deploy webhook is not connected for this service, so after `git push`
trigger a deploy manually — either with the Render CLI (logged in via
`render login`):

```bash
render deploys create srv-dcmsot6c6qcc73bcgvv0 --wait --confirm
```

or in the Render Dashboard: service **nova-group-predictor** → **Manual Deploy**
→ **Deploy latest commit**. Then verify with:

```bash
python test_service.py https://nova-group-predictor.onrender.com
```

> Note: **Hugging Face Spaces** now requires the PRO plan to create Docker or
> Gradio Spaces (free accounts only get Static Spaces), so it is no longer used
> for this project. **Koyeb / Fly.io / Google Cloud Run** require a credit card
> or billing account.

---

## 8. Data License & Attribution

- Database: **Open Database License (ODbL) 1.0**
- Database contents: **Database Contents License (DbCL) 1.0**
- Product images: CC-BY-SA

Attribution: *Contains data from Open Food Facts, available under the Open
Database License (ODbL).*
