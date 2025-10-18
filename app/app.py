from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib, os

class Features(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveOccup: float
    Latitude: float
    Longitude: float

app = FastAPI(title='House Price Predictor')

MODEL_PATH = os.environ.get('MODEL_PATH', 'house_model.pkl')
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': model is not None}

@app.post('/predict')
def predict(features: Features):
    if not model:
        raise HTTPException(status_code=500, detail='Model not loaded')
    data = np.array([[features.MedInc, features.HouseAge, features.AveRooms,
                  features.AveOccup, features.Latitude, features.Longitude]])
    pred = model.predict(data)[0]
    return {'predicted_price': float(pred)}
