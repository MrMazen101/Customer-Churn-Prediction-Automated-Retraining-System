# 📊 Bank Customer Churn Prediction - Automated Retraining System

An end-to-end Machine Learning Operations (MLOps) pipeline designed to predict customer churn in the banking sector. This project goes beyond a simple predictive model by implementing a fully automated retraining system, a robust API, and an interactive dashboard.

## 🚀 Key Features

* **Advanced Feature Engineering:** Automated data cleaning and dynamic feature creation.
* **The "Magnificent 7" Ensemble Model:** A soft-voting ensemble combining the power of XGBoost, LightGBM, CatBoost, Random Forest, Extra Trees, AdaBoost, and Logistic Regression with balanced class weights and probability calibration.
* **MLflow Tracking:** Full experiment tracking, logging parameters, metrics (ROC-AUC), and model artifacts automatically.
* **Production-Ready API:** Built with FastAPI, featuring dynamic path resolution and robust error handling for seamless deployment.
* **Interactive UI:** A real-time Streamlit dashboard providing churn probability gauges and an AI-driven GenAI Retention Assistant strategy based on customer profiles.
* **Automated Pipeline:** Decoupled architecture (`data_loader.py` -> `train.py` -> `api.py`) allowing for continuous data ingestion and automated model retraining.

## 🏗️ System Architecture

1. **Data Ingestion (`data_loader.py`):** Loads raw bank data, drops irrelevant columns, performs one-hot encoding, and saves clean data.
2. **Model Training (`train.py`):** Reads the processed data, runs the Advanced Feature Engineering pipeline, trains the Voting Classifier, evaluates using Cross-Validation, logs to MLflow, and saves the calibrated model locally.
3. **Model Serving (`api.py`):** A FastAPI service that dynamically loads the latest trained `.pkl` model and exposes a `/predict` endpoint.
4. **Client Interface (`dashboard.py`):** A Streamlit app that takes user input, hits the FastAPI endpoint, and visualizes the churn risk meter and retention strategies.

## 📁 Project Structure

```text
├── data/
│   ├── raw/                 # Raw dataset (Bank_Churn.csv)
│   └── processed/           # Cleaned dataset ready for training
├── models/                  # Saved model pipelines (.pkl)
├── src/
│   ├── __init__.py
│   ├── api.py               # FastAPI application
│   ├── config.yaml          # Centralized configurations
│   ├── data_loader.py       # Data preprocessing script
│   ├── features.py          # Custom feature engineering classes
│   └── train.py             # Model training and MLflow tracking script
├── dashboard.py             # Streamlit interactive UI
├── requirements.txt         # Project dependencies
└── README.md