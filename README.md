# 🚗 Used Car Price Prediction

An end-to-end machine learning application that estimates used car selling prices based on vehicle specifications, ownership history, manufacturing year and performance characteristics.

The project uses a modular Python architecture, a tuned Random Forest regression model, FastAPI for backend services and Streamlit for an interactive frontend.

## Project Overview

The objective is to build a machine learning solution that can assist used car marketplaces, dealerships and customers in estimating historical vehicle selling prices using data-driven techniques.

## Technology Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** Streamlit
- **Model Serialization:** Joblib
- **API Communication:** Requests
- **Environment Management:** uv
- **Version Control:** Git and GitHub

## Dataset

CarDekho Used Vehicle Dataset (Car details v3.csv)

- Original records: 8,128
- Original columns: 13
- Records after preprocessing: 6,698
- Engineered input features: 13
- Target variable: selling_price

Dataset source:
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

## Machine Learning Workflow

1. Data collection and exploration
2. Missing value and duplicate handling
3. Exploratory data analysis
4. Outlier detection using IQR
5. Feature engineering
6. Categorical encoding and numerical scaling
7. Model training and comparison
8. Five-fold cross-validation
9. Hyperparameter tuning using GridSearchCV
10. Model evaluation and feature importance
11. Model serialization and API integration

## Feature Engineering

- Extracted vehicle brand from car names.
- Calculated vehicle age using 2020 as the reference year.
- Extracted numerical values from engine, mileage, power and torque.
- Standardized torque measurements to Nm.
- Preserved mileage unit information.
- Applied logarithmic transformation to selling prices.
- Used ColumnTransformer and Scikit-learn Pipeline.
- Used TransformedTargetRegressor to automatically reverse the target transformation during prediction.

## Model Comparison

| Model | R² Score |
|---|---:|
| Random Forest | 0.9198 |
| Gradient Boosting | 0.8911 |
| Decision Tree | 0.8766 |
| Linear Regression | 0.8647 |
| Ridge Regression | 0.8606 |
| Lasso Regression | 0.8138 |
| K-Nearest Neighbors | 0.7535 |

## Final Model Performance

Tuned Random Forest Regressor:

| Metric | Value |
|---|---:|
| R² Score | 0.9195 |
| MAE | ₹73,345.05 |
| RMSE | ₹143,615.55 |
| Mean Cross-Validation R² | 0.8912 |

Hyperparameter tuning was performed using GridSearchCV with 24 parameter combinations and five-fold cross-validation.

### Best Hyperparameters

- n_estimators: 200
- max_depth: 20
- min_samples_split: 2
- min_samples_leaf: 1
- random_state: 42

### Top Feature Importances

| Feature | Importance |
|---|---:|
| Car Age | 46.74% |
| Maximum Power | 25.17% |
| Torque | 15.62% |

## System Architecture

```text
Streamlit Frontend
        |
        | HTTP POST / JSON
        v
FastAPI Backend
        |
        v
Pydantic Input Validation
        |
        v
Feature Engineering
        |
        v
Scikit-learn Pipeline
        |
        v
Random Forest Regressor
        |
        v
Predicted Vehicle Price
```

## Project Structure

```text
car_price_pred/
├── data/
│   └── car_details.csv
├── models/
│   └── car_price_model.pkl
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── api.py
├── app.py
├── main.py
├── pyproject.toml
├── requirements.txt
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd car_price_pred
```

### 2. Install dependencies

Make sure Python and uv are installed.

```bash
uv sync
```

### 3. Prepare the dataset

Download Car details v3.csv from the Kaggle dataset link.

Create a `data` directory, rename the CSV file to `car_details.csv` and place it inside that directory.

### 4. Train the model

```bash
uv run python main.py
```

The trained model will be generated inside the `models` directory.

### 5. Start the FastAPI backend

```bash
uv run uvicorn api:app --reload
```

API Base URL: http://127.0.0.1:8000

Swagger Documentation: http://127.0.0.1:8000/docs

### 6. Start the Streamlit frontend

Open a separate terminal:

```bash
uv run streamlit run app.py
```

Application URL: http://localhost:8501

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API welcome message |
| GET | /health | Server health check |
| POST | /predict | Predict vehicle selling price |

### Example API Request

```json
{
    "name": "Maruti Swift VXI",
    "year": 2016,
    "km_driven": 50000,
    "fuel": "Petrol",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "engine": "1197 CC",
    "mileage": "20.4 kmpl",
    "max_power": "83 bhp",
    "torque": "115Nm@4000rpm",
    "seats": 5
}
```

### Example API Response

```json
{
    "predicted_price": 549041.8
}
```

## Key Highlights

- End-to-end machine learning implementation
- Modular and reusable Python code
- Automated preprocessing and prediction pipeline
- Comparison of seven regression algorithms
- Hyperparameter optimization
- REST API development with input validation
- Interactive Streamlit user interface
- Reproducible dependency management using uv

## Limitations

- The dataset represents historical vehicle market conditions.
- Predictions may not reflect current market prices.
- Simplifying vehicle names to brands removes some model and variant information.
- The test set was used for exploratory model comparison; an independent holdout dataset would provide a stronger final evaluation.
- Dataset and trained model files are excluded from the repository and must be obtained or generated locally.

## Future Improvements

- Docker containerization
- Cloud deployment
- Automated unit and integration testing
- MLflow experiment tracking
- Model explainability using SHAP
- Integration with updated vehicle market data

## Author

Sanket Patil

B.Tech in Artificial Intelligence and Machine Learning

Machine Learning | Generative AI | Agentic AI