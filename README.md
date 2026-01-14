# Retail Rocket Clickstream Intent Pipeline

An end-to-end Machine Learning Engineering project focused on predicting e-commerce purchase intent from behavioral sequences. This repository demonstrates the transition from raw event data to a production-grade inference API.

## 🚀 Key Results
* **Task 2 Anomaly Detection:** Identified ~70k "abnormal" visitors (bots/crawlers) using an **Isolation Forest**. Removing this noise resulted in a **+16.22% lift** in baseline prediction accuracy.
* **Task 1 Intent Prediction:** Engineered high-dimensional behavioral features to train an **XGBoost classifier**. The model predicts the specific category a user will "add-to-cart" across **537 unique categories** with **60.19% accuracy**.
* **Deployment:** Implemented a **FastAPI microservice** for real-time inference, capable of serving predictions in <50ms.

## 🛠️ Tech Stack
* **Language:** Python 3.14+ (managed via `uv`)
* **Modeling:** XGBoost, Scikit-Learn
* **Deployment:** FastAPI, Uvicorn, Pydantic
* **Data Processing:** Pandas, Joblib

## 📂 Project Structure
* `src/processor.py`: Modular data ingestion and memory-optimized cleaning.
* `src/app.py`: FastAPI implementation for real-time model serving.
* `notebooks/01_sequence_eda.ipynb`: Discovery of abnormal traffic and baseline logic.
* `notebooks/02_feature_engineering.ipynb`: Advanced feature engineering and model tuning.
* `models/`: Serialized model artifacts and label encoders.

## 🚦 How to Run the API

1. **Install Dependencies:**
   ```bash
   uv sync

Once the server is running, visit /docs to access the interactive Swagger UI. See docs/api_documentation.png for a preview of the interface.