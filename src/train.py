import numpy as np

from src.preprocessing import build_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor

def train_model(x_train, y_train):

    preprocessor = build_preprocessor()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42
        ))
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log,
        inverse_func=np.exp
    )

    model.fit(x_train, y_train)

    return model