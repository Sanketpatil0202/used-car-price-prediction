from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd

from src.predict import load_model, predict_price
from src.preprocessing import feature_engineering

app=FastAPI(title="Car Price Prediction API")

model=load_model()

@app.get("/")
def home():
    return{"Message":"car price prediction API"}

@app.get("/health")
def health():
    return {"status": "healthy"}

class Car(BaseModel):
    name: str
    year: int = Field(ge=1980, le=2020)
    km_driven: int = Field(ge=0)
    fuel: str
    seller_type: str
    transmission: str
    owner: str
    engine: str
    mileage: str
    max_power: str
    torque: str
    seats: int = Field(ge=2, le=10)

@app.post("/predict")
def predict(car: Car):

    df = pd.DataFrame([car.model_dump()])

    df = feature_engineering(df)

    pred = predict_price(model, df)

    return {"predicted_price": round(float(pred[0]), 2)}