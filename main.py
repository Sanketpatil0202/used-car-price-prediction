from src.data_loader import data_loader
from src.preprocessing import clean_data, feature_engineering
from src.train import train_model
from src.evaluate import evaluate_model

from sklearn.model_selection import train_test_split
from pathlib import Path
import joblib


def main():

    data = data_loader("data/car_details.csv")

    cleaned_data = clean_data(data)

    df = feature_engineering(cleaned_data)

    df = df.dropna().drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["selling_price"])
    y = df["selling_price"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(x_train, y_train)

    metrics = evaluate_model(model, x_test, y_test)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    
    Path("models").mkdir(exist_ok=True)

    
    joblib.dump(model, "models/car_price_model.pkl")

    print("Model saved successfully!")


if __name__ == "__main__":
    main()