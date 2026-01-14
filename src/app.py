"""
PRODUCTION INFERENCE API
-------------------------
This service serves the XGBoost intent model. 
Input: Real-time user session behavior.
Output: Predicted category ID for the 'add-to-cart' event.

Design Decisions:
- Pydantic models for strict type validation.
- Error handling for 'Cold Start' categories not seen during training.
- Low-latency response times for real-time retail integration.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

# 1. Initialize FastAPI
app = FastAPI(title="Retail Rocket Intent API")

# 2. Load the model artifacts
# Note: Adjust path if you run from root or src/
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/intent_model.joblib")

try:
    artifacts = joblib.load(MODEL_PATH)
    model = artifacts['model']
    le_target = artifacts['le_target']
    le_feature = artifacts['le_feature']
    feature_cols = artifacts['feature_cols']
    print("Model and encoders loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

# 3. Define the Request Schema
# This ensures the API only accepts the exact features the model needs
class UserSession(BaseModel):
    session_length: int
    unique_items: int
    session_duration_sec: float
    view_velocity: float
    cat_focus_score: float
    max_revisit_count: int
    start_hour: int
    is_weekend: bool
    last_cat: str  # We will encode this inside the API

@app.get("/")
def home():
    return {"message": "Retail Rocket Intent API is Live!"}

@app.post("/predict")
def predict_intent(session: UserSession):
    try:
        # Convert request to DataFrame
        input_data = pd.DataFrame([session.dict()])
        
        # Encode the 'last_cat' using the fitted encoder
        # Use a try/except or default to handle categories not seen during training
        try:
            input_data['last_cat_encoded'] = le_feature.transform([session.last_cat])
        except ValueError:
            # Fallback for "Cold Start" or unknown categories
            input_data['last_cat_encoded'] = 0 

        # Select only the features the model was trained on
        X = input_data[['session_length', 'unique_items', 'session_duration_sec', 
                        'view_velocity', 'cat_focus_score', 'max_revisit_count', 
                        'start_hour', 'is_weekend', 'last_cat_encoded']]

        # Run Prediction
        prediction_encoded = model.predict(X)[0]
        
        # Decode back to original Hashed Category ID
        predicted_cat = le_target.inverse_transform([prediction_encoded])[0]

        return {
            "predicted_category": str(predicted_cat),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))