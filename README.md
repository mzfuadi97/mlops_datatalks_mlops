# NOVA Group Prediction — Food Processing Classification

Capstone project untuk DataTalks.Club ML Zoomcamp: memprediksi **NOVA group**
(tingkat pemrosesan makanan) dari profil nutrisi per 100 g, jumlah aditif, dan
kategori utama produk.

- **Dataset:** [Open Food Facts Product Database](https://huggingface.co/datasets/openfoodfacts/product-database)
- **Data source asli:** [Open Food Facts](https://world.openfoodfacts.org/data) (lisensi database ODbL, konten DbCL)
- **Model:** Random Forest (hasil tuning) — macro-F1 **0.856** pada test set
- **Framework serving:** FastAPI, dikemas dengan Docker

---

## 1. Problem Description

NOVA adalah sistem klasifikasi yang membagi makanan menjadi 4 grup berdasarkan
tingkat dan tujuan pemrosesan industri:

| Kelas | Label |
|---|---|
| 1 | Unprocessed or minimally processed foods |
| 2 | Processed culinary ingredients |
| 3 | Processed foods |
| 4 | Ultra-processed food and drink products |

Banyak produk di pasar tidak mencantumkan klasifikasi NOVA pada labelnya.
Konsumsi makanan ultra-proses (NOVA 4) dikaitkan dengan peningkatan risiko
penyakit kronis, sehingga konsumen dan aplikasi pemindai produk membutuhkan cara
cepat untuk mengidentifikasi tingkat pemrosesan.

**Solusi:** model machine learning multiclass yang memprediksi NOVA group dari
input yang mudah dibaca dari label gizi: energi, lemak, lemak jenuh,
karbohidrat, gula, protein, serat, garam (per 100 g), jumlah aditif, dan kategori
produk. Model di-*serve* sebagai REST API sehingga dapat dipakai oleh aplikasi
konsumen, aplikasi pemindai barcode, atau analis pangan.

**Output API:**
```json
{
  "nova_group": 4,
  "label": "Ultra-processed food and drink products",
  "probabilities": {"1": 0.0017, "2": 0.0008, "3": 0.0644, "4": 0.9332}
}
```

---

## 2. Data

Dataset mentah berisi ~4,88 juta produk (parquet `food.parquet`, ~7,9 GB).
Untuk proyek ini dibuat subset terkurasi sebanyak **11.819 produk** dengan
kompresi gzip, tersimpan di `data/food_sample.parquet` (~0,5 MB) sehingga dapat
di-commit dan direproduksi dengan cepat.

Kriteria kurasi:
- `nova_group` valid (1–4)
- Diambil dari 30 row group (row group 200–229) pada parquet sumber
- Kolom `completeness` dipertahankan sebagai metadata, tidak dipakai sebagai fitur model

Fitur final:

| Kolom | Tipe | Keterangan |
|---|---|---|
| `energy_kcal_100g` | float | Energi (kcal/100 g) |
| `fat_100g` | float | Lemak total (g/100 g) |
| `saturated_fat_100g` | float | Lemak jenuh (g/100 g) |
| `carbohydrates_100g` | float | Karbohidrat (g/100 g) |
| `sugars_100g` | float | Gula (g/100 g) |
| `proteins_100g` | float | Protein (g/100 g) |
| `fiber_100g` | float | Serat (g/100 g) |
| `salt_100g` | float | Garam (g/100 g) |
| `additives_n` | int | Jumlah aditif |
| `main_category` | string | Kategori utama produk |
| `nova_group` | int | **Target** (1–4) |

Distribusi target: NOVA 1 = 1.450, NOVA 2 = 328, NOVA 3 = 2.587, NOVA 4 = 7.454
(dataset tidak seimbang; minoritas NOVA 2).

### Cara mendapatkan data

Dataset sudah tersedia di repo (`data/food_sample.parquet`). Jika ingin
mengunduh ulang / meregenerasi subset:

```bash
python data/download_data.py
```

Script akan membaca row group yang dibutuhkan langsung dari HuggingFace melalui
HTTP range request (tidak mengunduh file 7,9 GB penuh) lalu menulis
`data/food_sample.parquet`.

---

## 3. EDA & Feature Importance (Ringkasan)

Detail lengkap beserta grafik ada di [`notebooks/notebook.ipynb`](notebooks/notebook.ipynb).

- **Missing values:** 0 pada subset terkurasi (nutrisi yang tidak tersedia
  diisi 0 saat kurasi; duplikasi kode produk 0).
- **Distribusi target:** tidak seimbang — NOVA 4 dominan (~63%), NOVA 2 paling
  sedikit (~2,8%).
- **Profil nutrisi:** NOVA 4 cenderung memiliki energi, gula, lemak jenuh, dan
  aditif yang lebih tinggi; NOVA 1 lebih tinggi serat dan protein.
- **Korelasi & Mutual Information:** fitur paling informatif adalah
  `additives_n` (MI 0,294), `energy_kcal_100g` (0,200), `fat_100g` (0,190),
  `salt_100g` (0,185), `saturated_fat_100g` (0,157), `proteins_100g` (0,155).
- **Feature importance model terbaik:** fitur numerik (terutama aditif dan
  energi/lemak/gula) serta `main_category` (one-hot) memberi kontribusi utama.

---

## 4. Model Selection & Tuning

Split: 80% train / 20% test (stratified, `random_state=42`).
Preprocessing: `StandardScaler` untuk fitur numerik + `OneHotEncoder` untuk
`main_category`. Tuning dengan `RandomizedSearchCV` (3-fold stratified CV,
metrik macro-F1).

| Model | Best CV macro-F1 | Test macro-F1 |
|---|---|---|
| Logistic Regression (baseline) | 0.7246 | 0.7279 |
| XGBoost | 0.8432 | 0.8545 |
| **Random Forest (terpilih)** | **0.8429** | **0.8558** |

Parameter terbaik Random Forest: `n_estimators=400`, `max_depth=20`,
`min_samples_leaf=1`, `class_weight="balanced"`.

Laporan klasifikasi test set:

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NOVA 1 | 0.793 | 0.900 | 0.843 | 290 |
| NOVA 2 | 0.933 | 0.848 | 0.889 | 66 |
| NOVA 3 | 0.786 | 0.752 | 0.769 | 517 |
| NOVA 4 | 0.926 | 0.919 | 0.922 | 1491 |
| **Macro avg** | 0.860 | 0.855 | **0.856** | 2364 |
| **Accuracy** | | | 0.878 | |

Catatan: NOVA 3 paling sulit dibedakan (F1 0.769) karena mirip NOVA 1/2 secara
profil nutrisi. Metrik utama adalah macro-F1 agar kelas minoritas tetap
diperhitungkan. Metrik lengkap tersimpan di `src/metrics.json`.

---

## 5. Cara Menjalankan Proyek

### 5.1 Environment (virtual environment)

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

### 5.2 Notebook EDA

```bash
jupyter notebook notebooks/notebook.ipynb
```

Atau jalankan ulang headless:

```bash
jupyter nbconvert --to notebook --execute notebooks/notebook.ipynb --inplace
```

### 5.3 Training script

```bash
python src/train.py
```

Script akan membaca `data/food_sample.parquet`, men-tuning tiga model,
memilih model terbaik, dan menyimpan pipeline final ke `src/model.bin` serta
`src/metrics.json`.

### 5.4 Menjalankan API lokal

```bash
uvicorn src.predict:app --host 127.0.0.1 --port 9696
```

Uji dari terminal lain:

```bash
python test_service.py http://127.0.0.1:9696
```

Contoh manual dengan curl:

```bash
curl -X POST http://127.0.0.1:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"energy_kcal_100g":250,"fat_100g":10,"saturated_fat_100g":4,"carbohydrates_100g":30,"sugars_100g":12,"proteins_100g":7,"fiber_100g":2,"salt_100g":0.8,"additives_n":2,"main_category":"snacks"}'
```

Dokumentasi interaktif: `http://127.0.0.1:9696/docs`.

### 5.5 Docker

Build image:

```bash
docker build -t nova-predictor .
```

Run container (container listen di port 7860, dipetakan ke 9696 di host):

```bash
docker run -it -p 9696:7860 nova-predictor
```

Uji dari host (terminal terpisah):

```bash
python test_service.py http://127.0.0.1:9696
```

---

## 6. Struktur Proyek

```text
.
├── data/
│   ├── download_data.py        # Script kurasi dataset dari HuggingFace
│   └── food_sample.parquet     # Dataset terkurasi (11.819 baris)
├── notebooks/
│   └── notebook.ipynb          # EDA, feature importance, tuning model (sudah dieksekusi)
├── src/
│   ├── train.py                # Training final model + export model.bin
│   ├── model.bin               # Pipeline model terlatih (joblib)
│   ├── metrics.json            # Hasil evaluasi & best params
│   └── predict.py              # FastAPI service
├── test_service.py             # Script pengujian API
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 7. Deployment ke Cloud

Aplikasi ini containerized dan siap di-deploy ke **Render** (Web Service →
Docker) memakai free instance — **gratis dan tidak memerlukan kartu kredit**
(kuota 750 instance-hours/bulan, 512 MB RAM, sleep setelah 15 menit idle).
`Dockerfile` memakai `${PORT:-7860}`, sehingga otomatis mengikuti port yang
diberikan Render.

**Status: LIVE** — https://nova-group-predictor.onrender.com

- `GET /health` → `200 {"status":"ok"}`
- `POST /predict` → `200` (sudah diuji dengan `test_service.py`)
- Dokumen Swagger: https://nova-group-predictor.onrender.com/docs

> Free instance tidur setelah 15 menit tanpa traffic; request pertama bisa
> memakan ~1 menit untuk bangun. Request/response memakai `render.yaml` di root.

### 7.1 Deploy ke Render

1. Push proyek ke GitHub (repo bisa public):
   ```bash
   git remote add origin https://github.com/<username>/nova-group-predictor.git
   git push -u origin main
   ```
2. Buka [dashboard.render.com](https://dashboard.render.com) → **New → Web Service**
   → hubungkan repo GitHub tersebut (jika belum ada, sign up dengan akun GitHub;
   tidak perlu kartu kredit).
3. Isi konfigurasi:
   - **Runtime / Language:** Docker (otomatis terdeteksi dari `Dockerfile`)
   - **Instance Type:** Free
   - **Region:** pilih terdekat (mis. Singapore)
4. Klik **Deploy Web Service**. Render akan build image dan menjalankan
   `uvicorn src.predict:app --host 0.0.0.0 --port $PORT`.
5. Setelah status *Live*, uji dari lokal:
   ```bash
   python test_service.py https://<nama-service>.onrender.com
   ```
   Request pertama setelah idle bisa memakan ~1 menit untuk wake-up.
6. Dokumentasi interaktif tersedia di `https://<nama-service>.onrender.com/docs`.

> Catatan: **Hugging Face Spaces** kini mewajibkan paket PRO untuk membuat
> Docker/Gradio Space (free account hanya bisa Static Space), sehingga tidak
> dipakai lagi untuk proyek ini.

### 7.2 Alternatif lain

- **SnapDeploy / Back4app Containers** — free tier tanpa kartu, tetapi batas
  image/RAM kecil (256 MB) sehingga perlu image yang jauh lebih ringan.
- **Railway** — free plan tanpa kartu ($5 kredit/bulan), service tidur saat idle.
- **Koyeb / Fly.io / Google Cloud Run** — butuh kartu kredit / billing account.

Contoh uji via curl ke URL cloud:

```bash
curl -X POST https://<url-service>/predict \
  -H "Content-Type: application/json" \
  -d '{"energy_kcal_100g":250,"fat_100g":10,"saturated_fat_100g":4,"carbohydrates_100g":30,"sugars_100g":12,"proteins_100g":7,"fiber_100g":2,"salt_100g":0.8,"additives_n":2,"main_category":"snacks"}'
```

---

## 8. Lisensi Data & Atribusi

- Database: **Open Database License (ODbL) 1.0**
- Isi database: **Database Contents License (DbCL) 1.0**
- Gambar produk: CC-BY-SA

Atribusi: *Contains data from Open Food Facts, available under the Open
Database License (ODbL).*
