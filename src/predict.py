from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "src" / "model.bin"

model = joblib.load(MODEL_PATH)

NOVA_LABELS = {
    1: "Unprocessed or minimally processed foods",
    2: "Processed culinary ingredients",
    3: "Processed foods",
    4: "Ultra-processed food and drink products",
}

app = FastAPI(
    title="NOVA Group Predictor",
    description="Predicts the NOVA food processing group from nutritional values per 100g.",
    version="1.0.0",
)


class FoodProductInput(BaseModel):
    energy_kcal_100g: float = Field(..., ge=0, le=1000, example=250.0)
    fat_100g: float = Field(..., ge=0, le=100, example=10.0)
    saturated_fat_100g: float = Field(..., ge=0, le=100, example=4.0)
    carbohydrates_100g: float = Field(..., ge=0, le=100, example=30.0)
    sugars_100g: float = Field(..., ge=0, le=100, example=12.0)
    proteins_100g: float = Field(..., ge=0, le=100, example=7.0)
    fiber_100g: float = Field(..., ge=0, le=100, example=2.0)
    salt_100g: float = Field(..., ge=0, le=100, example=0.8)
    additives_n: int = Field(..., ge=0, example=2)
    main_category: Optional[str] = Field(default="unknown", example="snacks")


class PredictionOutput(BaseModel):
    nova_group: int
    label: str
    probabilities: dict


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: FoodProductInput):
    row = data.model_dump()
    row["main_category"] = row["main_category"] or "unknown"
    df = pd.DataFrame([row])

    encoded = int(model.predict(df)[0])
    probs = model.predict_proba(df)[0]
    classes = [int(c) + 1 for c in model.classes_]

    return PredictionOutput(
        nova_group=encoded + 1,
        label=NOVA_LABELS.get(encoded + 1, "unknown"),
        probabilities={str(c): round(float(p), 4) for c, p in zip(classes, probs)},
    )
