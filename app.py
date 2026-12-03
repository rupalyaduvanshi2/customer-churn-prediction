
from pathlib import Path
import logging
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load saved artifacts
try:
    pipeline = joblib.load(ARTIFACT_DIR / "customer_churn_pipeline.joblib")
    threshold = float(joblib.load(ARTIFACT_DIR / "churn_threshold.joblib"))
    feature_names = list(joblib.load(ARTIFACT_DIR / "feature_names.joblib"))
    logger.info("Model artifacts loaded successfully.")
except Exception:
    logger.exception("Could not load model artifacts.")
    raise

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn.",
    version="1.0.0"
)

class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_churn: str
    threshold: float

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    try:
        input_data = pd.DataFrame([customer.model_dump()])
        input_data = input_data[feature_names]

        probability = float(pipeline.predict_proba(input_data)[0, 1])
        prediction = "Yes" if probability >= threshold else "No"

        return PredictionResponse(
            churn_probability=round(probability, 4),
            predicted_churn=prediction,
            threshold=round(threshold, 4)
        )

    except Exception:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=503,
            detail="Prediction service temporarily unavailable."
        )
