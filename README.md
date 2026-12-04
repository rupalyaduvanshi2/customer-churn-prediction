# Customer Churn Prediction

## Project Overview
This project develops a machine learning system to predict customer churn using the Telco Customer Churn dataset.

The objective is to identify customers who are likely to discontinue their services and support proactive customer retention strategies.

## Problem Statement
Customer churn affects business revenue and customer retention. This project uses supervised machine learning to predict whether a customer is likely to churn.

## Dataset
- Dataset: Telco Customer Churn
- File: data/Telco-Customer-Churn.csv
- Target variable: Churn

## Project Workflow
1. Data ingestion and validation
2. Exploratory Data Analysis
3. Data preprocessing and feature engineering
4. Train, validation and test splitting
5. Baseline model development
6. Model comparison and evaluation
7. Threshold optimization
8. Model serialization
9. FastAPI prediction service
10. Batch inference CLI
11. Performance benchmarking
12. Data drift monitoring

## Selected Model
Logistic Regression with class balancing.

The model was selected based on validation Precision-Recall AUC.

## Model Performance
- Accuracy: 0.7625
- Precision: 0.5385
- Recall: 0.7473
- ROC-AUC: 0.8446
- PR-AUC: 0.6586

## Project Structure
- artifacts/: Saved model, threshold and feature files
- data/: Dataset and batch prediction files
- serving/: API and batch inference scripts
- Customer_Churn_Prediction.ipynb: Complete project notebook

## Batch Inference
The batch inference CLI accepts an input CSV file and generates churn probabilities and predictions.

Example:

```bash
python serving/predict_batch.py --input data/batch_input.csv --output data/batch_predictions.csv
## API
The FastAPI service provides customer churn prediction and health-check functionality.

## Monitoring
The project includes API performance benchmarking and data drift monitoring using Population Stability Index (PSI).

## Limitations
The project uses an offline dataset. Production monitoring and live deployment would require additional infrastructure.

## Future Improvements
- Real-time production monitoring
- Model retraining automation
- Cloud deployment
- Additional model experimentation
