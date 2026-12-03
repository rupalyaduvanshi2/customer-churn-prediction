import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "customer_churn_pipeline.joblib"
THRESHOLD_PATH = ARTIFACT_DIR / "churn_threshold.joblib"
FEATURES_PATH = ARTIFACT_DIR / "feature_names.joblib"


def predict_batch(input_file, output_file):

    logger.info("Batch prediction started")

    try:
        # Load input CSV
        data = pd.read_csv(input_file)

        # Check record ID
        if "record_id" not in data.columns:
            data.insert(0, "record_id", range(1, len(data) + 1))

        record_ids = data["record_id"].copy()

        # Load production artifacts
        pipeline = joblib.load(MODEL_PATH)
        threshold = joblib.load(THRESHOLD_PATH)
        features = joblib.load(FEATURES_PATH)

        # Validate input features
        missing_features = [
            col for col in features if col not in data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        # Prepare input data
        X = data[features]

        # Vectorized prediction
        probabilities = pipeline.predict_proba(X)[:, 1]

        predictions = [
            "Yes" if p >= threshold else "No"
            for p in probabilities
        ]

        # Prepare output
        results = pd.DataFrame({
            "record_id": record_ids,
            "churn_probability": probabilities.round(4),
            "predicted_churn": predictions
        })

        # Save output CSV
        results.to_csv(output_file, index=False)

        logger.info("Successfully processed %d records", len(results))
        logger.info("Output saved to %s", output_file)

        return results

    except Exception:
        logger.exception("Batch prediction failed")
        raise


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Batch Prediction CLI"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    predict_batch(args.input, args.output)