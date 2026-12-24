import joblib

def load_model():
    model = joblib.load("models/car_price_model.pkl")
    return model


def predict_price(model, data):
    prediction = model.predict(data)
    return prediction